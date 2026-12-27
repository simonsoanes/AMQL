using Amql.Vindex3;

namespace Amql.Inference;

public sealed partial class GpuEngine
{
    // The norm of each looked-up embedding row (HeadSurface.EmbeddingNorm): its weight on the
    // device (ones for the weightless norm) and its epsilon. Zero when the plan has none.
    private IntPtr _embedNormW;
    private float _embedNormEps;

    // Vectors of ones by width, for a norm without a weight run by a kernel that takes one.
    private readonly Dictionary<int, IntPtr> _unitVectors = new();

    private IntPtr UnitVector(int width)
    {
        if (!_unitVectors.TryGetValue(width, out var ptr))
        {
            var ones = new float[width];
            Array.Fill(ones, 1f);
            ptr = UploadFloats(ones);
            _unitVectors[width] = ptr;
        }
        return ptr;
    }

    /// <summary>Why an embedding norm is not one the layer-major path runs, or null when it is
    /// (or there is none): an RMS norm, with nothing scaling the row before it.</summary>
    private static string? EmbedNormRefusal(EmbeddingOp embed) => embed.Norm switch
    {
        null => null,
        { Kind: not NormType.RmsNorm } => "an embedding norm that is not an RMS norm",
        _ when embed.Scale is not null => "an embedding norm beside an embedding scale",
        _ => null,
    };

    private void BindEmbedNorm(WeightLoader weights, EmbeddingOp embed)
    {
        if (embed.Norm is not { } norm)
        {
            return;
        }
        _embedNormW = embed.NormWeight is { } learned ? Vector(weights, learned, embed.HiddenSize) : UnitVector(embed.HiddenSize);
        _embedNormEps = (float)norm.Eps;
    }

    /// <summary>Normalises <paramref name="rows"/> embedded rows at <paramref name="x"/> in place, when the plan says so.</summary>
    private void EmbedNorm(IntPtr x, int rows)
    {
        if (_embedNormW != IntPtr.Zero)
        {
            Check(Native.amqe_norm(_engine, x, _hidden, x, _hidden, rows, _hidden, _embedNormW, 0f, IntPtr.Zero, _embedNormEps, 0), "embedding norm");
        }
    }

    /// <summary>A lookup that is not the pass's own (a drafter's, a divided table's) is not taught the norm.</summary>
    private void NoEmbedNorm(string what)
    {
        if (_embedNormW != IntPtr.Zero)
        {
            throw new UnsupportedOperatorException($"{what} beside an embedding norm");
        }
    }
}
