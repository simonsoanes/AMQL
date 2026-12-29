using System.Runtime.InteropServices;

namespace Amql.Inference;

// ── the last hidden state of each row, on the host ──────────────────────────
//
// A memory pack (Memory/MemoryPack.cs) looks up the model's own state as it decodes, and a probe
// will want to read it too. The state read is the one the head reads: the last residual through
// the final norm. With KeepHidden on, the head block of every pass also writes that row (or rows:
// one per sequence of a batch step, one per row of a verify) to a small device buffer through the
// final norm, and copies it to pinned host memory beside the logits copy. A prefill's last row goes
// to a buffer of its own, as its logits do, so admitting a prompt does not overwrite the rows the
// running replies have yet to read.
// Both are inside the captured decode graph, so a step costs one norm over at most 8 rows and a
// copy of 8 × width floats more; off (the default), nothing is captured and nothing is paid.

public sealed partial class GpuEngine
{
    /// <summary>The most rows a pass keeps: a batch step's sequences or a verify's rows.</summary>
    public const int KeptRowsMax = MaxBatch > MaxDrafts + 1 ? MaxBatch : MaxDrafts + 1;

    private bool _keepHidden;
    private IntPtr _keptDevice, _keptHost, _keptPrefillHost;
    private int _keptRows;
    private bool _inPrefill, _prefillKept;

    // PrefillHidden: every row of every chunk, normed and downloaded into this array.
    private float[]? _allHidden;
    private int _allHiddenAt;
    private IntPtr _allHiddenDevice;

    /// <summary>The width of a hidden row (<see cref="HostHidden"/>).</summary>
    public int HiddenWidth => _hidden;

    /// <summary>
    /// When true, every <see cref="StepInPlace"/>, <see cref="Verify"/> and <see cref="Prefill(GpuSequence, ReadOnlySpan{int})"/>
    /// also brings the final-normed hidden state of each row the head reads to the host
    /// (<see cref="HostHidden"/>). Off by default. Changing it drops the captured graphs. Not on the
    /// visit path (a looped model).
    /// </summary>
    public bool KeepHidden
    {
        get => _keepHidden;
        set
        {
            if (value == _keepHidden)
            {
                return;
            }
            if (value)
            {
                if (_visits is not null)
                {
                    throw NotOnVisits("keeping the hidden state");
                }
                if (_keptDevice == IntPtr.Zero)
                {
                    _keptDevice = Alloc((long)KeptRowsMax * _hidden * 4);
                    Check(Native.amqe_host_alloc(out _keptHost, (nuint)((long)KeptRowsMax * _hidden * 4)), "host alloc");
                    Check(Native.amqe_host_alloc(out _keptPrefillHost, (nuint)((long)_hidden * 4)), "host alloc");
                }
            }
            _keepHidden = value;
            _keptRows = 0;
            _prefillKept = false;
            _graphReady = false;
        }
    }

    /// <summary>Row <paramref name="row"/>'s final-normed hidden state after the last step or verify
    /// (<see cref="KeepHidden"/>): row i of a batch step, row i of a verify. In pinned host memory
    /// the device wrote; valid until the next step or verify (a prefill writes elsewhere:
    /// <see cref="HostPrefillHidden"/>).</summary>
    public unsafe ReadOnlySpan<float> HostHidden(int row)
    {
        if ((uint)row >= (uint)_keptRows)
        {
            throw new ArgumentOutOfRangeException(nameof(row), _keepHidden ? $"the last pass kept {_keptRows} rows" : "KeepHidden is off");
        }
        return new ReadOnlySpan<float>((float*)(_keptHost + (nint)((long)(_rowMap?[row] ?? row) * _hidden * 4)), _hidden);
    }

    /// <summary>The last prefill's last row (the state after the prompt), with <see cref="KeepHidden"/>
    /// on; valid until the next prefill. Empty when none was kept.</summary>
    public unsafe ReadOnlySpan<float> HostPrefillHidden() =>
        _prefillKept ? new ReadOnlySpan<float>((float*)_keptPrefillHost, _hidden) : default;

    /// <summary>How many rows the last step or verify kept (0 with <see cref="KeepHidden"/> off).</summary>
    public int KeptRows => _keptRows;

    /// <summary>
    /// Prefills <paramref name="tokens"/> on <paramref name="seq"/> and returns every position's
    /// final-normed hidden state, row i after reading tokens[i] (the state that predicts
    /// tokens[i + 1]), tokens.Length × <see cref="HiddenWidth"/>. For building a memory pack: each
    /// chunk is normed into a scratch buffer and downloaded as it is read.
    /// </summary>
    public float[] PrefillHidden(GpuSequence seq, ReadOnlySpan<int> tokens)
    {
        if (_visits is not null)
        {
            throw NotOnVisits("reading every row's hidden state");
        }
        if (_allHiddenDevice == IntPtr.Zero)
        {
            _allHiddenDevice = Alloc((long)_chunkRows * _hidden * 4);
        }
        _allHidden = new float[(long)tokens.Length * _hidden];
        _allHiddenAt = 0;
        try
        {
            Prefill(seq, tokens);
            if (_allHiddenAt != tokens.Length)
            {
                throw new InvalidOperationException($"the prefill gave {_allHiddenAt} hidden rows for {tokens.Length} tokens");
            }
            return _allHidden;
        }
        finally
        {
            _allHidden = null;
        }
    }

    /// <summary>In <see cref="Forward"/>'s head block: the rows the head reads, through the final
    /// norm, to the kept buffer and on to the host (captured with the step when it is).</summary>
    private void KeepHeadRows(IntPtr first, int headRows)
    {
        if (!_keepHidden || headRows > KeptRowsMax)
        {
            return;
        }
        if (_finalMixer is not null)
        {
            HyperRead(_finalMixer, first, headRows, _keptDevice, _hyInj);
        }
        else
        {
            ApplyNorm((_finalNormW, _finalNormB, _finalNormOff, _finalNormEps, _finalNormKind), first, _keptDevice, headRows);
        }
        if (_inPrefill)
        {
            // Not captured: the prefill syncs before it returns.
            Check(Native.amqe_copy_async(_engine, _keptPrefillHost, _keptDevice, (nuint)((long)_hidden * 4), 2), "hidden");
            _prefillKept = headRows == 1;
            return;
        }
        Check(Native.amqe_copy_async(_engine, _keptHost, _keptDevice, (nuint)((long)headRows * _hidden * 4), 2), "hidden");
    }

    /// <summary>For the length of a prefill: its kept row goes to its own buffer.</summary>
    private PrefillScope KeepingPrefill()
    {
        _inPrefill = true;
        _prefillKept = false;
        return new PrefillScope(this);
    }

    private readonly struct PrefillScope(GpuEngine engine) : IDisposable
    {
        public void Dispose() => engine._inPrefill = false;
    }

    /// <summary>After a pass's host work: how many rows it kept.</summary>
    private void Kept(int rows) => _keptRows = _keepHidden && rows <= KeptRowsMax ? rows : 0;

    /// <summary>In <see cref="Forward"/> after the layers, during <see cref="PrefillHidden"/>:
    /// every row of the chunk, normed, downloaded at once.</summary>
    private void KeepAllRows(int rows)
    {
        if (_allHidden is not { } sink)
        {
            return;
        }
        if (_finalMixer is not null)
        {
            HyperRead(_finalMixer, _x, rows, _allHiddenDevice, _hyInj);
        }
        else
        {
            ApplyNorm((_finalNormW, _finalNormB, _finalNormOff, _finalNormEps, _finalNormKind), _x, _allHiddenDevice, rows);
        }
        Check(Native.amqe_sync(_engine), "hidden rows");
        var handle = GCHandle.Alloc(sink, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_download(_engine, handle.AddrOfPinnedObject() + (nint)((long)_allHiddenAt * _hidden * 4), _allHiddenDevice,
                (nuint)((long)rows * _hidden * 4)), "hidden rows");
        }
        finally
        {
            handle.Free();
        }
        _allHiddenAt += rows;
    }

    /// <summary>
    /// When set, every chunk a prefill reads hands its rows' residual entering layer
    /// <see cref="PrefillResidualLayer"/> (0: the embeddings, as placed: an image's or a clip's rows are
    /// there) to this sink, with the chunk's first position: rows × <see cref="HiddenWidth"/>, raw, not
    /// normed. For a module that reads the text model's state part way up (a speech generator beside
    /// it). Decode steps hand nothing; off (null), nothing is copied.
    /// </summary>
    public Action<int, float[]>? PrefillResidualSink { get; set; }

    /// <summary>The layer whose entering residual <see cref="PrefillResidualSink"/> receives.</summary>
    public int PrefillResidualLayer { get; set; }

    /// <summary>With <see cref="PrefillResidualSink"/>: a multi-stream residual is handed whole, rows ×
    /// <see cref="ResidualWidth"/> (every stream, as the layers read it), instead of being refused. Off by default.</summary>
    public bool PrefillResidualStreams { get; set; }

    /// <summary>In <see cref="Forward"/> after layer <paramref name="leaving"/> (−1: after the embedding).</summary>
    private void HandResidualRows(int leaving, GpuSequence[] seqs, int rows)
    {
        if (PrefillResidualSink is not { } sink || !_inPrefill || leaving != PrefillResidualLayer - 1)
        {
            return;
        }
        if (_streams > 1 && !PrefillResidualStreams)
        {
            throw new UnsupportedOperatorException("reading a multi-stream residual part way up");
        }
        Check(Native.amqe_sync(_engine), "residual rows");
        var host = new float[(long)rows * (_streams > 1 ? _resWidth : _hidden)];
        Download(host, _x);
        sink(seqs[0].Position, host);
    }

    private DeviceMatrix[] _sideHeads = [];
    private IntPtr _sideLogits;
    private float[] _sideHost = [];

    /// <summary>Heads of their own beside the engine's (row-major, <paramref name="rows"/> × the hidden width each),
    /// read from a prefill's kept row by <see cref="PrefillSideHead"/>: a decoder whose next output comes from a
    /// different head at each step keeps them on the device instead of reading the row back and multiplying on the host.</summary>
    public void UseSideHeads(IReadOnlyList<float[]> heads, int rows)
    {
        if (_sideHeads.Length > 0)
        {
            if (_sideHeads.Length != heads.Count || _sideHeads[0].Rows != rows)
            {
                throw new InvalidOperationException("other side heads are already on the device");
            }
            return;   // a second decoder on the same engine (the same plan's heads)
        }
        _sideHeads = heads.Select(h =>
        {
            if (h.Length != (long)rows * _hidden)
            {
                throw new ArgumentException($"a side head of {h.Length} values, not {rows} x {_hidden}", nameof(heads));
            }
            var ptr = Alloc(h.Length * 4L);
            Upload(ptr, h);
            return new DeviceMatrix { Ptr = ptr, Type = F32, Rows = rows, Cols = _hidden };
        }).ToArray();
        _sideLogits = Alloc(rows * 4L);
        _sideHost = new float[rows];
    }

    /// <summary>Side head <paramref name="k"/> (<see cref="UseSideHeads"/>) over the row the last one-row pass kept
    /// (<see cref="KeepHidden"/> on: a prefill's last row, or a one-row step's); the array is reused by the next call.</summary>
    public float[] SideHead(int k)
    {
        if (!_prefillKept && _keptRows != 1)
        {
            throw new InvalidOperationException("no row was kept");
        }
        var head = _sideHeads[k];
        Linear(head, _keptDevice, _hidden, 1, _sideLogits, head.Rows, IntPtr.Zero, what: "side head");
        Download(_sideHost, _sideLogits);
        return _sideHost;
    }

    private void FreeKeptHidden()
    {
        if (_keptHost != IntPtr.Zero)
        {
            Native.amqe_host_free(_keptHost);
            _keptHost = IntPtr.Zero;
        }
        if (_keptPrefillHost != IntPtr.Zero)
        {
            Native.amqe_host_free(_keptPrefillHost);
            _keptPrefillHost = IntPtr.Zero;
        }
    }
}
