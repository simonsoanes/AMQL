namespace Amql.Train;

/// <summary>
/// <c>train --train-rows</c>: the update of the token-indexed weights (the embedding table and an untied head)
/// limited to listed rows, so a tokenizer change re-trains only its new tokens' rows
/// (docs/tokenizer-generator.md, "Re-training what changed").
///
/// <para><b>Why the other rows come out bit-identical.</b> Before the optimiser step the gradient of every
/// unlisted row is multiplied by 0 (<see cref="MaskGradients"/>), so the clip norm is the norm of what is applied.
/// Rowan steps only the listed ranges, leaving even persisted momentum and trust norms untouched elsewhere.
/// An AdamW run starts with both AdamW moments at 0 and a masked row's gradient is 0 at every step, so its moments stay
/// 0 and its Adam update is <c>lr · (0 / (√0 + ε))</c> = 0 exactly; <c>p − 0</c> is <c>p</c> bit for bit (−0 included).
/// What would still move it is decoupled weight decay (<c>p −= lr · wd · p</c>), which the backend's AdamW applies
/// to the whole tensor. So for a masked weight AdamW is called with no decay, and the decay is applied first, to the
/// listed rows only, as a multiplication by <c>1 − lr · wd</c> there and by exactly 1 elsewhere
/// (<see cref="DecayBeforeStep"/>): <c>p · 1</c> is <c>p</c> bit for bit, and on a listed row the two together are
/// <c>p − lr·wd·p − lr·u</c>, the fused update's value (rounded in another order). With weight decay 0 (the default)
/// the decay pass is skipped and the listed rows' update is the unmasked one exactly.</para>
///
/// <para>A tied head is the embedding parameter itself: one mask covers both uses. Rows are matched by the weight's
/// first dimension (a token id per row).</para>
/// </summary>
public sealed class RowUpdateMask : IDisposable
{
    private readonly Dictionary<Parameter, Tensor> _masks = [];
    private readonly IBackend _b;
    private readonly Dictionary<Parameter, List<Range>> _ranges = [];

    internal IReadOnlyList<Range>? RangesFor(Parameter p) => _ranges.GetValueOrDefault(p);
    private readonly Dictionary<Parameter, Tensor> _scratch = [];

    private RowUpdateMask(IBackend backend) => _b = backend;

    /// <summary>The keys of the weights the mask applies to (the trainable token-indexed ones).</summary>
    public IReadOnlyList<string> Keys => _masks.Keys.Select(p => p.Key).ToList();

    /// <summary>The row count of the masked weights (their stored vocabulary).</summary>
    public int Rows { get; private set; }

    /// <summary>The listed rows that exist in the weights.</summary>
    public int Listed { get; private set; }

    /// <summary>The weight keys of a model's embedding table and output projection (one key when tied).</summary>
    public static IReadOnlyList<string> TokenWeightKeys(Amql.Inference.ComponentOpPlan plan)
    {
        var keys = new List<string>();
        if (plan.Embedding is { } e) keys.Add(e.Table.ObjectId + "/" + e.Table.TensorName);
        if (plan.Output is { } o) keys.Add(o.Projection.ObjectId + "/" + o.Projection.TensorName);
        return keys.Distinct(StringComparer.Ordinal).ToList();
    }

    /// <summary>A mask over the model's trainable token-indexed weights letting only <paramref name="rows"/> move.</summary>
    public static RowUpdateMask For(TrainableModel model, IReadOnlyCollection<int> rows)
    {
        var mask = Of(model, TokenWeightKeys(model.Plan).Select(k => (k, rows)));
        if (mask._masks.Count == 0)
        {
            mask.Dispose();
            throw new ArgumentException("no trainable embedding or output head to limit to rows");
        }
        return mask;
    }

    /// <summary>
    /// A mask letting only the listed rows of each named weight move (<c>--train-expert-routes</c>: a chosen expert's row
    /// of its layer's router); a weight not trainable in the model is passed over. Throws when none is trainable.
    /// </summary>
    public static RowUpdateMask ForRows(TrainableModel model, IEnumerable<(string Key, IReadOnlyCollection<int> Rows)> rows)
    {
        var mask = Of(model, rows);
        if (mask._masks.Count == 0)
        {
            mask.Dispose();
            throw new ArgumentException("none of the weights to limit to rows is trainable");
        }
        return mask;
    }

    private static RowUpdateMask Of(TrainableModel model, IEnumerable<(string Key, IReadOnlyCollection<int> Rows)> weights)
    {
        var mask = new RowUpdateMask(model.Backend);
        foreach (var (key, rows) in weights)
        {
            if (model.Parameters.Find(key) is not { Trainable: true } p)
            {
                continue;
            }
            int r = p.Updated.Rows, c = p.Updated.Cols;
            var values = new float[(long)r * c];
            int listed = 0;
            // Appended tokens normally form one range, hence one Rowan kernel launch.
            var ranges = mask._ranges[p] = new List<Range>();
            foreach (int row in rows.Distinct().Order())
            {
                if (row < 0 || row >= r)
                {
                    continue;
                }
                if (ranges.Count > 0 && ranges[^1].End.Value == row)
                    ranges[^1] = ranges[^1].Start..(row + 1);
                else
                    ranges.Add(row..(row + 1));
                listed++;
                Array.Fill(values, 1f, row * c, c);
            }
            var t = model.Backend.Alloc(r, c);
            model.Backend.Upload(t, values);
            mask._masks[p] = t;
            mask.Rows = Math.Max(mask.Rows, r);
            mask.Listed = Math.Max(mask.Listed, listed);
        }
        return mask;
    }

    /// <summary>Zeroes the gradient of every unlisted row (grad ⊙ mask).</summary>
    public void MaskGradients()
    {
        foreach (var (p, m) in _masks)
        {
            _b.Mul(p.Grad!, m, p.Grad!, accumulate: false);
        }
    }

    /// <summary>For a masked weight: applies the decoupled weight decay to the listed rows only and returns 0 (the
    /// decay to give AdamW); for any other weight returns <paramref name="weightDecay"/> unchanged.</summary>
    public float DecayBeforeStep(Parameter p, float lr, float weightDecay)
    {
        if (!_masks.TryGetValue(p, out var m))
        {
            return weightDecay;
        }
        if (weightDecay != 0f)
        {
            // scale = 1 − lr·wd·mask: exactly 1 where the mask is 0 (1 + (−0) = 1).
            var target = p.Updated;
            if (!_scratch.TryGetValue(p, out var scale))
            {
                scale = _b.Alloc(target.Rows, target.Cols);
                _scratch[p] = scale;
            }
            _b.Fill(scale, 1f);
            _b.Axpby(-lr * weightDecay, m, 1f, scale);
            _b.Mul(target, scale, target, accumulate: false);
        }
        return 0f;
    }

    public void Dispose()
    {
        foreach (var t in _masks.Values) t.Dispose();
        _masks.Clear();
        _ranges.Clear();
        foreach (var t in _scratch.Values) t.Dispose();
        _scratch.Clear();
    }
}
