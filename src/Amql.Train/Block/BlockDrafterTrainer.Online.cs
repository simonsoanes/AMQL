using Amql.Inference;

namespace Amql.Train.Block;

/// <summary>The engine owns both tables. Each callback fills only the requested rows, in order.</summary>
public sealed record BlockTeacher(int TileRows, Action<int, int, Tensor> Head, Action<int[], Tensor> Embed)
{
    public static BlockTeacher FromEngine(GpuEngine engine, IBackend backend, int vocab, int hidden)
    {
        if (backend is not CudaBackend || engine.TeacherHead is not { } shape || shape.Rows < vocab || shape.Cols != hidden ||
            engine.TeacherEmbedding is not { } embedding || embedding.Cols != hidden || embedding.Rows < vocab)
            throw new ArgumentException("Online training requires a matching resident CUDA head and embedding tables.");
        // A single tile is reused across streams. Finish its previous GEMM before overwriting it.
        return new BlockTeacher(Math.Max(1, (32 << 20) / sizeof(float) / hidden), (first, count, tile) =>
        {
            backend.Synchronize();
            engine.TeacherHeadRows(first, count, tile.Device);
        }, (tokens, rows) =>
        {
            if (tokens.Any(id => (uint)id >= (uint)embedding.Rows)) throw new ArgumentOutOfRangeException(nameof(tokens));
            using var ids = backend.Indices(tokens);
            backend.Synchronize();
            engine.TeacherEmbedRows(ids.Device, tokens.Length, rows.Device);
        });
    }
}

public sealed partial class BlockDrafterTrainer
{
    private readonly BlockTeacher? _teacher;

    // Split only the vocabulary dimension. Softmax still sees the entire vocabulary.
    private void Project(Tensor hidden, int start, int count, Tensor logits)
    {
        for (int first = 0; first < _vocab; first += _head.Rows)
        {
            int width = Math.Min(_head.Rows, _vocab - first);
            _teacher?.Head(first, width, _head);
            _b.Gemm(false, true, count, width, _h, _headMultiplier, hidden, (long)start * _h, _h,
                _head, 0, _h, 0f, logits, first, _vocab);
        }
    }

    private void ProjectGradient(Tensor logits, Tensor dy, int start, int count, float scale)
    {
        for (int first = 0; first < _vocab; first += _head.Rows)
        {
            int width = Math.Min(_head.Rows, _vocab - first);
            _teacher?.Head(first, width, _head);
            _b.Gemm(false, false, count, _h, width, scale, logits, first, _vocab,
                _head, 0, _h, 1f, dy, (long)start * _h, _h);
        }
    }

    public int OnlinePromptLength { get; set; }

    /// <summary>Floats a position of taps holds (tap layers × hidden width): the row width of the buffer
    /// <see cref="RunOnline"/> hands its generator.</summary>
    public int TapWidth => _tapWidth;

    /// <summary>Generate into one bounded device buffer and consume it before returning. Only the
    /// generated answer supplies targets. The caller owns the engine turn and applies Update.</summary>
    public (double Loss, int Tokens, int Anchors) RunOnline(Func<IntPtr, int[]> generate, int capacityRows, int maxAnchors)
    {
        if (_b is not CudaBackend || _teacher is null || ForwardOnly || TokenLoss != BlockTokenLoss.CrossEntropy)
            throw new InvalidOperationException("Online training requires CUDA, the served teacher and cross-entropy.");
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacityRows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxAnchors);
        using var storage = _b.Alloc(capacityRows, _tapWidth);
        _b.Synchronize();
        OnlinePromptLength = 0;
        int[] tokens = generate(storage.Device);
        if (tokens.Length > capacityRows || OnlinePromptLength < 1 || OnlinePromptLength > tokens.Length)
            throw new ArgumentException("Generated sequence does not match the supplied prompt and tap capacity.");
        int answer = tokens.Length - OnlinePromptLength;
        int[] anchors = AnswerAnchors(OnlinePromptLength, answer, _p.Block, maxAnchors);
        if (anchors.Length == 0) return (0, answer, 0);
        using var taps = storage.PrefixRows(tokens.Length);
        var example = new BlockExample { Tokens = tokens, Anchors = anchors, Taps = [], ResidentTaps = taps };
        return (Run(example, backward: true), answer, anchors.Length);
    }

    internal static int[] AnswerAnchors(int prompt, int answer, int block, int limit)
    {
        int available = Math.Max(0, answer - block + 1);
        int count = Math.Min(limit, available);
        var result = new int[count];
        for (int i = 0; i < count; i++)
            result[i] = prompt + (int)((long)i * available / count);
        return result;
    }
}
