using System.Runtime.InteropServices;

namespace Amql.Inference;

// A decode step whose input is a given row of the model's input space instead of a token's embedding: a decoder
// fed vectors (a speech generator's decoders) one at a time. The step is captured once per sequence as a pass and
// replayed, as a verify is (GpuEngine.Drafter.cs): the row is copied from pinned host memory over the embedding
// inside the pass, so a replay costs one launch where a one-row prefill costs every kernel's.

public sealed partial class GpuEngine
{
    private const int RowStepKey = 1000;
    private IntPtr _hostRow;
    private bool _rowStep;

    /// <summary>Whether <see cref="StepRow"/> runs on this engine (one residual stream, the layers on this device).</summary>
    public bool StepsRows => _streams == 1 && _visits is null && _shard is null && _embed is not null && _lowerFrom == IntPtr.Zero;

    /// <summary>Reads <paramref name="row"/> (the model's input width) at <paramref name="seq"/>'s next position and gives
    /// that position's logits; with <see cref="KeepHidden"/> on, its normed state is <see cref="HostHidden"/>(0).</summary>
    public float[] StepRow(GpuSequence seq, ReadOnlySpan<float> row)
    {
        if (!StepsRows)
        {
            throw new UnsupportedOperatorException("a row step on this engine (more than one residual stream, or layers elsewhere)");
        }
        if (row.Length != _hidden)
        {
            throw new ArgumentException($"a row of {row.Length} values where the model takes {_hidden}", nameof(row));
        }
        Live(seq);
        if (EnsureKv(seq, seq.Position + 1))
        {
            _graphReady = false;   // the caches moved: every captured pass is dropped with the step's graph
        }
        Slide(seq, 1);
        if (PrepareRopeAxes(seq) && ReferenceEquals(_passesFor, seq))
        {
            DropPasses();
        }
        if (_hostRow == IntPtr.Zero)
        {
            Check(Native.amqe_host_alloc(out _hostRow, (nuint)((long)_hidden * 4)), "host alloc");
        }
        unsafe
        {
            row.CopyTo(new Span<float>((void*)_hostRow, _hidden));
        }
        Marshal.WriteInt32(_hostToken, 0);
        Pass(seq, RowStepKey, () =>
        {
            _rowStep = true;
            try
            {
                Check(Native.amqe_copy_async(_engine, _tokens, _hostToken, 4, 1), "token");
                Forward([seq], 1, head: true);
                Check(Native.amqe_copy_async(_engine, _hostLogits, _logits, (nuint)((long)_vocab * 4), 2), "logits");
            }
            finally
            {
                _rowStep = false;
            }
        });
        Check(Native.amqe_sync(_engine), "row step");
        seq.Position++;
        seq.MtpValid = false;
        seq.VerifyRows = 0;
        _lastRows = 1;
        Kept(1);
        return HostLogits(0).ToArray();
    }

    /// <summary>In <see cref="Forward"/> after the embedding: a row step's row over it.</summary>
    private void PlaceRow()
    {
        if (_rowStep)
        {
            Check(Native.amqe_copy_async(_engine, _x, _hostRow, (nuint)((long)_hidden * 4), 1), "row");
        }
    }

    private void FreeRowStep()
    {
        if (_hostRow != IntPtr.Zero)
        {
            Native.amqe_host_free(_hostRow);
            _hostRow = IntPtr.Zero;
        }
    }
}
