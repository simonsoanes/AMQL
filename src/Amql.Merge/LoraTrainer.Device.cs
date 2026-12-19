using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Merge;

// ── The forward pass on the device engine (docs/dynamic-prefix-learning-adapters.md, "GPU training") ──────
//
// The managed forward pass (RunUpper) is exact but slow on a large model: attention and the recurrent mixers
// run on the CPU. With LoraTrainOptions.DeviceForward the trainer reads each example through the engine a
// server runs, with the LoRAs being trained loaded beside its weights (GpuEngine.LoadLora) and written over
// in place after every step. The engine keeps, for the completion's rows, what the backward pass reads (each
// LoRA layer's down-projection input, the FFN input its shared-expert gate reads, a gated residual's write
// gates, and the residual before the final norm) and hands them back in one read
// (GpuEngine.PrefillCapturing). The backward pass itself is unchanged: the same formulas over those values,
// on the host. The loss the trainer reports is then the serving engine's own, at its precision.

public static partial class LoraTrainer
{
    internal sealed class DeviceForward : IDisposable
    {
        private readonly DecodeSession _session;
        private readonly GpuEngine _engine;
        private readonly GpuSequence _seq;
        private readonly DeviceLora _lora;
        private readonly IReadOnlyList<LoraLayer> _loras;
        private readonly ComponentOpPlan _plan;

        private DeviceForward(DecodeSession session, GpuEngine engine, ComponentOpPlan plan, IReadOnlyList<LoraLayer> loras)
        {
            _session = session;
            _engine = engine;
            _plan = plan;
            _loras = loras;
            _lora = engine.LoadLora("training", Targets(loras));
            _seq = engine.NewSequence();
            engine.SetLora(_seq, _lora);
        }

        /// <summary>The engine over the stored weights with <paramref name="over"/> merged as serving merges
        /// them, and <paramref name="loras"/> (the ones being trained) loaded beside them.</summary>
        public static DeviceForward Open(ComponentOpPlan plan, OperandStore store, WeightPatch? over, IReadOnlyList<LoraLayer> loras)
        {
            var session = new DecodeSession(plan, store, over);
            try
            {
                var engine = session.DeviceEngine()
                    ?? throw new MergeException($"the device engine does not run this model here ({session.GpuRefusal}): train without --device");
                if (engine.RowLoraRefusal is { } refusal)
                {
                    throw new MergeException($"the device engine runs no LoRA beside this model's weights: {refusal}");
                }
                return new DeviceForward(session, engine, plan, loras);
            }
            catch
            {
                session.Dispose();
                throw;
            }
        }

        private static List<LoraTargetWeights> Targets(IReadOnlyList<LoraLayer> loras) =>
            loras.Select(l => new LoraTargetWeights(l.Down.ObjectId, l.Down.TensorName, l.Hidden, l.Inter, l.Rank, l.Scale, l.A, l.B)).ToList();

        // The factors as they are now: a step, a spike's undo and a gradient check all write them in place.
        private void Sync() => _engine.UpdateLora(_lora, Targets(_loras));

        /// <summary>What <see cref="RunUpper"/> gives, read from the engine's own pass over the example.</summary>
        public Upper Run(LoraExample e, ISet<int> capture)
        {
            Sync();
            int rowStart = e.Prompt.Length - 1, rows = e.Completion.Length;
            _engine.Reset(_seq);
            var kept = _engine.PrefillCapturing(_seq, Tokens(e), capture.ToList(), rowStart, rows);
            int hidden = _plan.HiddenSize;
            return new Upper(
                new Tensor2D(kept.Final, rows, kept.Final.Length / rows),
                kept.Inputs.ToDictionary(p => p.Key, p => new Tensor2D(p.Value, rows, hidden)),
                kept.WriteGates.ToDictionary(p => p.Key, p => new Tensor2D(p.Value, rows, p.Value.Length / rows)),
                kept.Acts.ToDictionary(p => p.Key, p => new Tensor2D(p.Value, rows, p.Value.Length / rows)));
        }

        /// <summary><see cref="LoraTrainer.Greedy"/> on the engine, with the LoRAs as they are now.</summary>
        public int[] Greedy(int[] prompt, int max, IReadOnlySet<int>? stop)
        {
            Sync();
            _engine.Reset(_seq);
            var output = new List<int>(max);
            var logits = _engine.Prefill(_seq, prompt);
            var one = new[] { _seq };
            while (output.Count < max)
            {
                int next = ArgMax(logits);
                output.Add(next);
                if (stop is not null && stop.Contains(next))
                {
                    break;
                }
                if (output.Count < max)
                {
                    logits = _engine.Step(one, [next])[0];
                }
            }
            _engine.Reset(_seq);
            return output.ToArray();
        }

        public void Dispose() => _session.Dispose();
    }
}
