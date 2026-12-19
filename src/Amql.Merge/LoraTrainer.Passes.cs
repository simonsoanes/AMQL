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
    }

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
