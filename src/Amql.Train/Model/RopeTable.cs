using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>
/// A layer's rotary position embedding as the fixed linear map it is at each
/// position: for dim i, y[i] = Self[p, i]·x[i] + Other[p, i]·x[Partner[i]].
/// The table is read off the inference runtime's own <see cref="Rope.Apply"/> by
/// rotating unit vectors, so every policy it serves (plain, partial, scaled,
/// zero-tail, interleaved) trains exactly as it runs, with no second copy of the
/// arithmetic to drift.
/// </summary>
public sealed class RopeTable : IDisposable
{
    public required int HeadDim { get; init; }
    public required int Positions { get; init; }
    public required IndexTensor Partner { get; init; }
    public required Tensor Self { get; init; }
    public required Tensor Other { get; init; }

    public static RopeTable Build(IBackend backend, PositionPolicy policy, int headDim, bool interleaved, int positions)
    {
        var self = new float[(long)positions * headDim];
        var other = new float[(long)positions * headDim];
        var partner = Enumerable.Repeat(-1, headDim).ToArray();
        // headDim unit rows at position p, plus one row at the last position so the
        // sequence length the policy sees (dynamic scalings read it) is the
        // training sequence's, as in a prefill of that length.
        var rows = new int[headDim + 1];
        for (int p = 0; p < positions; p++)
        {
            var probe = new Tensor2D(new float[(headDim + 1) * headDim], headDim + 1, headDim);
            for (int j = 0; j < headDim; j++)
            {
                probe.Data[j * headDim + j] = 1f;
                rows[j] = p;
            }
            rows[headDim] = positions - 1;
            Rope.Apply(probe, 1, headDim, policy, rows, interleaved);
            // Row j is column j of the map: R[i, j] for every output i.
            for (int j = 0; j < headDim; j++)
            {
                for (int i = 0; i < headDim; i++)
                {
                    float value = probe.Data[j * headDim + i];
                    if (i == j)
                    {
                        self[(long)p * headDim + i] = value;
                    }
                    else if (value != 0f)
                    {
                        if (partner[i] >= 0 && partner[i] != j)
                        {
                            throw new UnsupportedOperatorException(
                                $"rotary dim {i} mixes with more than one other dim (position {p}): not a pairwise rotation");
                        }
                        partner[i] = j;
                        other[(long)p * headDim + i] = value;
                    }
                }
            }
        }
        for (int i = 0; i < headDim; i++)
        {
            if (partner[i] < 0)
            {
                partner[i] = i;     // never rotated: the coefficient on "other" is zero
            }
        }
        for (int i = 0; i < headDim; i++)
        {
            if (partner[partner[i]] != i)
            {
                throw new UnsupportedOperatorException($"rotary pairs are not symmetric at dim {i}");
            }
        }
        var selfT = backend.Alloc(positions, headDim);
        backend.Upload(selfT, self);
        var otherT = backend.Alloc(positions, headDim);
        backend.Upload(otherT, other);
        return new RopeTable
        {
            HeadDim = headDim,
            Positions = positions,
            Partner = backend.Indices(partner),
            Self = selfT,
            Other = otherT,
        };
    }

    public void Dispose()
    {
        Partner.Dispose();
        Self.Dispose();
        Other.Dispose();
    }
}
