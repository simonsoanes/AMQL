namespace Amql.Inference;

// ── a head over a few tokens ─────────────────────────────────────────────────
//
// A model asked to choose between labels needs their logits, not the vocabulary's: the full head
// reads every one of its rows for each prompt (1.3 GB for 248,000 x 2,560 in BF16).

public sealed partial class GpuEngine
{
    private DeviceMatrix? _scoredHead;

    private DeviceMatrix ScoredHead => _scoredHead ?? _head;

    /// <summary>Logits a scored row holds: the vocabulary, or the tokens <see cref="ScoreOnly"/> named.</summary>
    public int Scored => _scoredHead?.Rows ?? _vocab;

    /// <summary>From here on a prompt's logits are those of <paramref name="tokens"/> alone, in their order. For an
    /// engine that only reads prompts: nothing is decoded or drafted from it afterwards. False, and nothing changed,
    /// where the head is divided between devices or the model has a pass of its own.</summary>
    public bool ScoreOnly(IReadOnlyList<int> tokens)
    {
        if (_scoredHead is not null)
        {
            throw new InvalidOperationException("the scored tokens are chosen already");
        }
        if (_visits is not null || _shard is not null || _head is null || tokens.Count == 0)
        {
            return false;
        }
        if (tokens.Any(t => (uint)t >= (uint)_vocab))
        {
            throw new ArgumentOutOfRangeException(nameof(tokens));
        }
        // A row's bytes of elements, and of block scales where the form has them (amql_engine.h).
        long k = _head.Cols;
        (long elements, long scales) = _head.Type switch
        {
            0 => (k * 2, 0L),
            1 => (k * 4, 0L),
            NVFP4 => (k / 2, k / 16),
            MXFP4 => (k / 2, k / 32),
            MXFP8 => (k, k / 32),
            INT8ROWS => (k, 0L),
            _ => (0L, 0L),
        };
        if (elements == 0)
        {
            return false;
        }
        IntPtr Rows(IntPtr from, long bytes, string what)
        {
            if (from == IntPtr.Zero || bytes == 0)
            {
                return IntPtr.Zero;
            }
            IntPtr to = Alloc(tokens.Count * bytes);
            for (int i = 0; i < tokens.Count; i++)
            {
                Check(Native.amqe_copy_async(_engine, to + (nint)(i * bytes), from + (nint)(tokens[i] * bytes), (nuint)bytes, 3), what);
            }
            return to;
        }
        var head = new DeviceMatrix
        {
            Ptr = Rows(_head.Ptr, elements, "scored head"),
            Type = _head.Type,
            Rows = tokens.Count,
            Cols = _head.Cols,
            Scales = Rows(_head.Scales, scales, "scored head scales"),
            RowScale = Rows(_head.RowScale, 4, "scored head row scales"),
        };
        Check(Native.amqe_sync(_engine), "scored head");
        _scoredHead = head;
        return true;
    }
}
