using System.Runtime.InteropServices;

namespace Amql.Inference;

// ── a prompt read by two engines, half the layers each ──────────────────────
//
// Two servers hold the same model whole. One reads a prompt's chunks through the layers below L and passes on the
// residual that leaves them; the other reads those rows through L and up, while the first is at the next chunk. A
// layer reads the residual, the token ids, the rotary tables and its own state, nothing of another layer's
// (GpuEngine.LoraLower.cs has the argument), so each half computes the bits one engine reading the same chunks does.
// At the end the first engine's state for its layers goes to the second, whose sequence then is the one a read alone
// makes. The transport is the caller's: rows and state are bytes in host memory.

/// <summary>Which of a prompt chunk's NVFP4 products round their inputs to four bits as well.</summary>
[Flags]
public enum FourBitPrompts
{
    None = 0,
    Experts = 1,
    Dense = 2,
}

public sealed partial class GpuEngine
{
    // The layers a pass runs: all, but for a half of a split read.
    private int _fromLayer, _toLayer = int.MaxValue;

    /// <summary>The first layer of a split read's upper half: the middle of the stack, or the first layer the block
    /// drafter taps when that comes sooner (its rows must be read where the reply is written).</summary>
    public int SplitLayer
    {
        get
        {
            int half = _layers.Length / 2;
            for (int i = 0; i < half && _block is not null; i++)
            {
                if (_block.TapSlot[i] >= 0)
                {
                    return i;
                }
            }
            return half;
        }
    }

    /// <summary>Why this engine takes no part in split reads, or null.</summary>
    public string? SplitRefusal =>
        SplitLayer < Math.Max(1, _layers.Length / 4) ? "no layer to split at below the drafter's taps"
        : _embed is null ? "no embedding on the device"
        : _keepHidden ? "a reply reads hidden states"
        : _exactPrefill ? "exact prompts"
        : LowerLayersRefusal(SplitLayer);

    /// <summary>Bytes of the residual between two layers for this many rows.</summary>
    public long SplitRowBytes(int rows) => (long)rows * _resWidth * 4;

    /// <summary>The lower half of a prompt chunk: the sequence's layers below <paramref name="layer"/> read the tokens
    /// and what leaves them is written to <paramref name="rows"/>. The layers from there on are not run, and the
    /// sequence is of no other use until its lower state has gone to another (<see cref="SaveLower"/>).</summary>
    public void ReadLower(GpuSequence seq, ReadOnlySpan<int> tokens, int layer, byte[] rows)
    {
        SplitCheck(tokens.Length, layer, rows, 0);
        seq.MtpValid = false;
        _toLayer = layer;
        try
        {
            using var four = FourBit(PromptFourBit);
            PrefillCore(seq, tokens, false, null);
        }
        finally
        {
            _toLayer = int.MaxValue;
        }
        var handle = GCHandle.Alloc(rows, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_download(_engine, handle.AddrOfPinnedObject(), _x, (nuint)SplitRowBytes(tokens.Length)), "split rows");
        }
        finally
        {
            handle.Free();
        }
    }

    /// <summary>The upper half of a prompt chunk, from the rows the lower half left (those of these tokens begin at row
    /// <paramref name="skip"/>).</summary>
    public void ReadUpper(GpuSequence seq, ReadOnlySpan<int> tokens, int layer, byte[] rows, int skip = 0)
    {
        SplitCheck(tokens.Length, layer, rows, skip);
        var handle = GCHandle.Alloc(rows, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, _x, handle.AddrOfPinnedObject() + (nint)SplitRowBytes(skip), (nuint)SplitRowBytes(tokens.Length)), "split rows");
        }
        finally
        {
            handle.Free();
        }
        _fromLayer = layer;
        try
        {
            using var four = FourBit(PromptFourBit);
            PrefillCore(seq, tokens, false, null);
        }
        finally
        {
            _fromLayer = 0;
        }
    }

    /// <summary>For a sequence whose upper layers have read further than its lower ones, the other engine having gone:
    /// its layers below <paramref name="layer"/> read these tokens, which begin at position <paramref name="at"/>. Given
    /// all the tokens the upper layers read, in the same chunks, the sequence is the one a read alone makes; so nothing
    /// the upper layers did is lost.</summary>
    public void ReadLowerAgain(GpuSequence seq, ReadOnlySpan<int> tokens, int layer, int at)
    {
        if (LowerLayersRefusal(layer) is { } why)
        {
            throw new InvalidOperationException($"a split read at layer {layer}: {why}");
        }
        Live(seq);
        UploadPos(seq.Pos, at, ExactSpec(seq), ropeDelta: seq.RopeDelta);
        seq.Position = at;
        _toLayer = layer;
        try
        {
            using var four = FourBit(PromptFourBit);
            PrefillCore(seq, tokens, false, null);
        }
        finally
        {
            _toLayer = int.MaxValue;
        }
    }

    private void SplitCheck(int tokens, int layer, byte[] rows, int skip)
    {
        if (LowerLayersRefusal(layer) is { } why)
        {
            throw new InvalidOperationException($"a split read at layer {layer}: {why}");
        }
        if (tokens < 1 || tokens > _chunkRows || skip < 0 || rows.LongLength < SplitRowBytes(skip + tokens))
        {
            throw new ArgumentException($"{tokens} rows of a split read (a chunk is {_chunkRows})");
        }
    }

    /// <summary>Writes the state of the layers below <paramref name="layer"/> where the sequence stands, the cache rows
    /// from position <paramref name="from"/> on. The sequence's mark is moved here if it is elsewhere.</summary>
    public void SaveLower(GpuSequence seq, Stream to, int layer, int from = 0)
    {
        if (LowerLayersRefusal(layer) is { } why)
        {
            throw new InvalidOperationException($"a split read at layer {layer}: {why}");
        }
        Live(seq);
        if (seq.MarkedAt != seq.Position)
        {
            Mark(seq);
        }
        SaveMarkCore(seq, to, from, layer);
    }

    /// <summary>Takes what <see cref="SaveLower"/> wrote for the layers below <paramref name="layer"/>: into a sequence
    /// whose upper layers have read as far, or, with <paramref name="begin"/>, into an empty one that then stands
    /// there. Refused (<see cref="InvalidDataException"/>) when it does not fit; a failure part way leaves the lower
    /// layers of no use until the sequence is rewound or reset.</summary>
    public void TakeLower(GpuSequence seq, Stream state, int layer, bool begin = false)
    {
        if (LowerLayersRefusal(layer) is { } why)
        {
            throw new InvalidOperationException($"a split read at layer {layer}: {why}");
        }
        Live(seq);
        int from = MarkFrom(state);
        var head = new byte[MarkHeader + (from > 0 ? 4 : 0)];
        state.ReadExactly(head);
        int at = BitConverter.ToInt32(head, 0);
        int layout = BitConverter.ToInt32(head, 8) | (head[5] != 0 ? 1 << 30 : 0);
        if (at <= from || (begin ? seq.Position != 0 || from != 0 : seq.Position != at) || head[6] != 0 != seq.Extended ||
            !SameLayout(layout, ExactSpec(seq), at))
        {
            throw new InvalidDataException($"lower layers from {from} to {at} do not fit a sequence at {seq.Position}");
        }
        if (EnsureKv(seq, at + 1))
        {
            _graphReady = false;
        }
        Check(Native.amqe_sync(_engine), "split state");
        var buffer = new byte[16 << 20];
        var handle = GCHandle.Alloc(buffer, GCHandleType.Pinned);
        try
        {
            void In(IntPtr device, long bytes)
            {
                for (long done = 0; done < bytes;)
                {
                    int n = (int)Math.Min(buffer.Length, bytes - done);
                    state.ReadExactly(buffer, 0, n);
                    Check(Native.amqe_upload(_engine, device + (nint)done, handle.AddrOfPinnedObject(), (nuint)n), "split state");
                    done += n;
                }
            }
            for (int i = 0; i < layer; i++)
            {
                if (_layers[i].Plan.Attention is not null)
                {
                    long skip = KvBytes(i, from, seq), rows = KvBytes(i, at, seq) - skip;
                    In(seq.K[i] + (nint)skip, rows);
                    In(seq.V[i] + (nint)skip, rows);
                }
                IndexMarkRows(seq, i, from, at, In);
                if (seq.State[i] != IntPtr.Zero)
                {
                    In(seq.State[i], _layers[i].StateBytes);
                    if (_layers[i].ConvHistoryBytes > 0)
                    {
                        In(seq.Conv[i], _layers[i].ConvHistoryBytes);
                    }
                }
                if (seq.NgramTok[i] != IntPtr.Zero)
                {
                    var ng = _layers[i].Ngram!;
                    In(seq.NgramTok[i], ng.TokBytes);
                    In(seq.NgramConv[i], ng.ConvBytes);
                }
            }
        }
        finally
        {
            handle.Free();
        }
        if (begin)
        {
            UploadPos(seq.Pos, at, ExactSpec(seq), ropeDelta: seq.RopeDelta);
            seq.Position = at;
            seq.VerifyRows = 0;
        }
        Check(Native.amqe_sync(_engine), "split state");
    }

    // ── prompt products at four bits both sides ─────────────────────────────

    /// <summary>What <see cref="PrefillSlice"/>, <see cref="PrefillMany"/> and the halves of a split read run with NVFP4
    /// inputs beside NVFP4 weights, in chunks of 1,024 rows or more: faster, and the inputs are rounded. Null: as the
    /// process was started (<c>AMQE_MOE_W4A4</c>, <c>AMQE_DENSE_W4A4</c>; off). Other passes are never changed.</summary>
    public FourBitPrompts? PromptFourBit { get; set; }

    /// <summary>Whether the device and the build have the products <see cref="PromptFourBit"/> asks for.</summary>
    public static bool FourBitPromptsRun
    {
        get
        {
            try
            {
                return CudaShim.Enabled && Native.amqe_moe_w4a4(-1) >= 0;
            }
            catch (EntryPointNotFoundException)
            {
                return false;
            }
        }
    }

    // The switches are the process's: set for a pass, inside its device turn, and put back after it.
    private static FourBitScope FourBit(FourBitPrompts? want)
    {
        if (want is not { } four || !FourBitPromptsRun)
        {
            return default;
        }
        return new FourBitScope(Native.amqe_moe_w4a4((four & FourBitPrompts.Experts) != 0 ? 1 : 0),
            Native.amqe_dense_w4a4((four & FourBitPrompts.Dense) != 0 ? 1 : 0), true);
    }

    private readonly record struct FourBitScope(int Experts, int Dense, bool Set) : IDisposable
    {
        public void Dispose()
        {
            if (Set)
            {
                Native.amqe_moe_w4a4(Experts);
                Native.amqe_dense_w4a4(Dense);
            }
        }
    }
}
