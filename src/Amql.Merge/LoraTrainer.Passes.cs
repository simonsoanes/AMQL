using System.Diagnostics;
using Amql.Inference;

namespace Amql.Merge;

// ── What runs a training run's passes: the managed runtime, or a device engine (LoraTrainer.Lease.cs) ─────────
//
// RunTraining is the same over both: it asks for an example's loss and gradient, an evaluation of a set, and a
// greedy decode. The managed passes are the trainer's exact path (the layers below the first LoRA layer cached
// per example, the backward pass on the host); the device passes are the engine's.

public static partial class LoraTrainer
{
    private abstract class Passes
    {
        /// <summary>Examples evaluated and greedy decodes run, over the whole run.</summary>
        public int Evaluations, Decodes;

        /// <summary>Shared prefixes read (each once for the examples after it) and the prompt tokens their sharers
        /// did not read again, over the whole run.</summary>
        public long PrefixReads, SharedTokens;

        /// <summary>Of the prefix reads, those that ran only the layers from the lowest LoRA layer up; and the passes
        /// that started there from kept rows.</summary>
        public long UpperPrefixReads, LowerStarts;

        /// <summary>What the cache of the layers below the lowest LoRA layer held at the end, for the log; null without one.</summary>
        public virtual object? Lower => null;

        /// <summary>The examples about to be read (a step's batch, a gradient check's set): the order to read them in,
        /// as indices into <paramref name="examples"/>. The device passes read a prefix they share once and put its
        /// sharers first; the managed passes read them in order.</summary>
        public virtual int[] Share(IReadOnlyList<LoraExample> examples) => Enumerable.Range(0, examples.Count).ToArray();

        /// <summary>Called once the training set is final (anchors added), before any pass.</summary>
        public virtual void Prepare(IReadOnlyList<LoraExample> train, IReadOnlyList<LoraExample> eval, Action<object> log, Stopwatch sw)
        {
        }

        /// <summary>The summed loss of <paramref name="e"/> (example <paramref name="index"/> of the train or eval
        /// set) and its row count; with <paramref name="grads"/>, the gradient times <paramref name="weight"/> is
        /// added into them (or held until <see cref="EndGrads"/>).</summary>
        public abstract (double Loss, int Rows) LossAndGrad(bool evalSet, int index, LoraExample e, List<(float[] A, float[] B)>? grads, double weight);

        /// <summary>Adds into <paramref name="grads"/> whatever gradient the passes since the last call still hold.</summary>
        public virtual void EndGrads(List<(float[] A, float[] B)> grads)
        {
        }

        /// <summary>The first <c>examples.Count</c> examples of the train or eval set, evaluated with the factors
        /// as they are now.</summary>
        public abstract List<LoraEvalCase> Evaluate(IReadOnlyList<LoraExample> examples, bool evalSet, bool decodeMisses);

        /// <summary>Whether evaluations between leave their misses' outputs to <see cref="DecodeMisses"/>.</summary>
        public virtual bool DecodesMissesLater => false;

        /// <summary>The cases, with each one that is not exact and has no output greedy-decoded for one.</summary>
        public virtual List<LoraEvalCase> DecodeMisses(IReadOnlyList<LoraExample> examples, List<LoraEvalCase> cases) => cases;

        public abstract int[] Greedy(int[] prompt, int max, IReadOnlySet<int>? stop);

        /// <summary>EXPERIMENT: sets <paramref name="loras"/>' factors in closed form against a teacher
        /// (LoraTrainer.Solve.cs). Device passes only.</summary>
        public virtual void Solve(IReadOnlyList<LoraExample> train, List<LoraLayer> loras, LoraSolveOptions solve, Action<object> log) =>
            throw new MergeException("a closed-form solve runs on a device engine only (DeviceForward, or a lent engine)");
    }

    /// <summary>
    /// The prefix the most prompt tokens are saved by reading once: of the prompts' tokens before each one's last
    /// (the row a completion's first target is read at stays in every example's own pass), the prefix of some
    /// length h that k+1 of them begin with, for the largest k·h (the sharers' tokens not read again). Null when that
    /// prefix is shorter than <paramref name="min"/> or no two examples share one. With the prompts sorted, the
    /// examples that share a prefix of h are a run whose neighbours' common prefixes are all at least h, so this is
    /// the largest rectangle under those neighbour lengths: O(n log n) comparisons.
    /// </summary>
    internal static int[]? SharedPrefix(IReadOnlyList<LoraExample> examples, int min)
    {
        if (examples.Count < 2 || min == int.MaxValue)
            return null;
        var keys = examples.Select(e => e.Prompt.AsMemory(0, Math.Max(0, e.Prompt.Length - 1))).ToArray();
        var order = Enumerable.Range(0, keys.Length).ToArray();
        Array.Sort(order, (a, b) => keys[a].Span.SequenceCompareTo(keys[b].Span));
        var lcp = new int[order.Length - 1];
        for (int j = 0; j < lcp.Length; j++)
            lcp[j] = keys[order[j]].Span.CommonPrefixLength(keys[order[j + 1]].Span);
        long bestSaving = 0;
        int bestH = 0, bestAt = -1;
        var stack = new Stack<(int Start, int H)>();
        for (int j = 0; j <= lcp.Length; j++)
        {
            int h = j < lcp.Length ? lcp[j] : -1;
            int start = j;
            while (stack.Count > 0 && stack.Peek().H >= h)
            {
                var (s, sh) = stack.Pop();
                long saving = (long)(j - s) * sh;   // j - s neighbour pairs: j - s + 1 sharers, j - s of them saved
                if (sh >= Math.Max(1, min) && (saving > bestSaving || saving == bestSaving && sh > bestH))
                    (bestSaving, bestH, bestAt) = (saving, sh, order[s]);
                start = s;
            }
            if (h >= 0)
                stack.Push((start, h));
        }
        return bestAt < 0 ? null : examples[bestAt].Prompt[..bestH];
    }

    /// <summary>Whether <paramref name="prompt"/> begins with <paramref name="prefix"/> and goes on past it by
    /// at least the row its first target is read at.</summary>
    internal static bool SharesPrefix(int[] prompt, int[] prefix) =>
        prompt.Length - 1 >= prefix.Length && prompt.AsSpan(0, prefix.Length).SequenceEqual(prefix);

    /// <summary>The managed runtime's passes: exact, with the residual entering the first LoRA layer cached per
    /// example.</summary>
    private sealed class ManagedPasses(DecodeSession session, ComponentOpPlan plan, int first, List<LoraLayer> loras, LoraTrainOptions options) : Passes
    {
        private List<Tensor2D> _train = [], _eval = [];

        public override void Prepare(IReadOnlyList<LoraExample> train, IReadOnlyList<LoraExample> eval, Action<object> log, Stopwatch sw)
        {
            _train = train.Select(e => Prefix(session.Runtime, e, first)).ToList();
            _eval = eval.Select(e => Prefix(session.Runtime, e, first)).ToList();
            log(new { kind = "prefix", layers = first, examples = train.Count + eval.Count, seconds = sw.Elapsed.TotalSeconds });
        }

        public override (double Loss, int Rows) LossAndGrad(bool evalSet, int index, LoraExample e, List<(float[] A, float[] B)>? grads, double weight) =>
            LoraTrainer.LossAndGrad(session.Runtime, plan, e, (evalSet ? _eval : _train)[index], first, loras, grads, weight);

        public override List<LoraEvalCase> Evaluate(IReadOnlyList<LoraExample> examples, bool evalSet, bool decodeMisses)
        {
            Evaluations += examples.Count;
            if (options.Decode)
                Decodes += examples.Count;
            return LoraTrainer.Evaluate(session, null, examples, (evalSet ? _eval : _train).Take(examples.Count).ToList(), first, options);
        }

        public override int[] Greedy(int[] prompt, int max, IReadOnlySet<int>? stop) => LoraTrainer.Greedy(session, prompt, max, stop);
    }
}
