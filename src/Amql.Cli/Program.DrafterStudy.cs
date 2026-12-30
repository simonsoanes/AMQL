using System.Text.Json;
using Amql.Inference;
using Amql.Train.Block;

namespace Amql.Cli;

// drafter train <container> --held-out <prompts.txt> --out <dir> [--resume] --score --study [--study-text <conversations.jsonl>]
//   [--study-grad-anchors 384] [--study-windows 1,4,16,64,256] [--study-anchors]
//   A study of a drafter that trains nothing (docs/block-drafter-generation.md 9): forward passes and one
//   backward pass at its weights, on the held-out set built three ways (taps from one prompt pass, the same in
//   f32, and as serving makes them), the engine's own taps at each anchor, and data replies (text anchors) with
//   the agreement mask on and off. Writes study.json and anchors.jsonl (one line an anchor: the engine's and the
//   trainer's drafts, the reply position, the tokens) into --out.
//   The model's MTP layer on the same anchors: drafter score --save-held, then AMQL_BLOCK_DRAFTER=0 drafter score
//   --held-tokens.
internal static partial class Program
{
    private static int DrafterStudy(string dir, string[] args, GpuEngine engine, DrafterTrainerParts parts, DrafterJobOptions o,
        BlockTapSource source, List<BlockExample> heldOut, IReadOnlyList<string> heldPrompts, int stepAnchors, string outDir, Action<string> log)
    {
        var trainer = parts.Trainer;
        var policy = parts.Policy;
        int block = policy.Block, drafts = block - 1, width = source.TapWidth;
        var (prompt, stop, tokenizer, endOfTurn) = DrafterPrompter(dir);
        var promptLengths = heldPrompts.Select(p => prompt(p)).ToList();
        int ReplyStart(int[] tokens) => promptLengths.Where(ids => ids.Length <= tokens.Length && ids.AsSpan().SequenceEqual(tokens.AsSpan(0, ids.Length)))
            .Select(ids => ids.Length).DefaultIfEmpty(-1).Max();
        var result = new Dictionary<string, object?>
        {
            ["drafter"] = parts.Describe(), ["held_out"] = new { examples = heldOut.Count, anchors = heldOut.Sum(e => e.Anchors.Length), tokens = heldOut.Sum(e => e.Tokens.Length) },
        };
        void Save() => File.WriteAllText(Path.Combine(outDir, "study.json"), JsonSerializer.Serialize(result, new JsonSerializerOptions { WriteIndented = true }));

        // The held-out set's taps made the other ways (the same greedy replies: the check below says so).
        var sets = new List<(string Name, List<BlockExample> Examples)> { (o.Taps.ToString().ToLowerInvariant(), heldOut) };
        // --study-trim: the held-out set's own taps only, data replies with the mask only, no per-anchor pass; the
        // drafts without the selector on each set instead.
        bool trim = HasOption(args, "--study-trim");
        foreach (var mode in HasOption(args, "--study-anchors") || trim ? [] : Enum.GetValues<BlockTapMode>().Where(m => m != o.Taps))
        {
            var other = new BlockTapSource(engine, block, (h, rows) => trainer.Predict(h, rows)) { Mode = mode, KeepHidden = source.KeepHidden };
            var built = DrafterJob.HeldOut(other, heldPrompts, prompt, stop, o.MaxTokens);
            bool same = built.Count == heldOut.Count && built.Zip(heldOut).All(p => p.First.Tokens.AsSpan().SequenceEqual(p.Second.Tokens) && p.First.Anchors.AsSpan().SequenceEqual(p.Second.Anchors));
            log($"held out:   taps {mode.ToString().ToLowerInvariant()}: {built.Sum(e => e.Anchors.Length)} anchors, {(same ? "the same replies and anchors" : "NOT the same replies or anchors")}");
            sets.Add((mode.ToString().ToLowerInvariant(), built));
        }

        // --study-sampled T: the same prompts answered by the model sampling at temperature T (no top-p or top-k):
        // each reply's own tokens are its targets, every row counts.
        if (OptionValue(args, "--study-sampled") is { } temperature && !HasOption(args, "--study-anchors"))
        {
            double t = double.Parse(temperature, System.Globalization.CultureInfo.InvariantCulture);
            var sampler = new BlockTapSource(engine, block, (h, rows) => trainer.Predict(h, rows)) { Mode = o.Taps, KeepHidden = source.KeepHidden, Temperature = t };
            var sampled = DrafterJob.HeldOut(sampler, heldPrompts, prompt, stop, o.MaxTokens);
            log($"held out:   sampled at {t:G3}: {sampled.Count} replies, {sampled.Sum(e => e.Anchors.Length)} anchors, {sampled.Sum(e => e.Tokens.Length):N0} tokens");
            sets.Add(($"sampled-{t:G3}", sampled));
        }

        // Text anchors: data replies as they are (taps from one prompt pass, as training makes them), the model's own
        // choice at each position as the target.
        var textSets = new List<(string Name, List<BlockExample> Examples, bool Mask)>();
        if (OptionValue(args, "--study-text") is { } textPath && !HasOption(args, "--study-anchors"))
        {
            var held = new HashSet<string>(heldPrompts, StringComparer.Ordinal);
            var text = new List<BlockExample>();
            var rng = new Random(777);
            foreach (string line in File.ReadLines(textPath).Reverse().Take(4000))
            {
                if (text.Count >= heldOut.Count)
                {
                    break;
                }
                var messages = DrafterConversation(line, o.Skips);
                int u = messages?.FindIndex(m => m.Role == "user") ?? -1;
                if (messages is null || u < 0 || u + 1 >= messages.Count || messages[u + 1].Role != "assistant" || held.Contains(messages[u].Content))
                {
                    continue;
                }
                var ids = prompt(messages[u].Content);
                var reply = tokenizer.EncodeToIds(messages[u + 1].Content).ToArray();
                int[] all = [.. ids, .. reply.Take(o.MaxTokens)];
                if (endOfTurn >= 0 && reply.Length <= o.MaxTokens)
                {
                    all = [.. all, endOfTurn];
                }
                if (all.Length > o.MaxPositions || reply.Length < 64)
                {
                    continue;
                }
                if (source.Text(all, ids.Length, rng) is { } t)
                {
                    text.Add(t.With(t.Take(48, width).Anchors));
                }
            }
            log($"text:       {text.Count} data replies, {text.Sum(e => e.Anchors.Length)} anchors, {text.Sum(e => e.Tokens.Length):N0} tokens (the last records of {textPath})");
            textSets.Add(("text", text, true));
            if (!trim)
            {
                textSets.Add(("text-unmasked", text, false));
            }
        }

        // --study-anchors: only the per-anchor part below (B5 to B7).
        bool anchorsOnly = HasOption(args, "--study-anchors");
        if (anchorsOnly)
        {
            sets.RemoveRange(1, sets.Count - 1);
            textSets.Clear();
        }

        int gradAnchors = IntOption(args, "--study-grad-anchors", 384);

        // A1 and A3: the trainer's loss and drafts on each set.
        var losses = new Dictionary<string, object>();
        foreach (var (name, examples, mask) in sets.Select(s => (s.Name, s.Examples, true)).Concat(textSets))
        {
            trainer.MaskAfterMismatch = mask;
            var tally = new RowTally(drafts);
            foreach (var ex in examples)
            {
                var (loss, _, kept) = trainer.Evaluate(ex);
                tally.Add(loss, kept, trainer.LastRowLosses!, trainer.LastRowCounted!);
            }
            losses[name] = tally.Result();
            log($"loss:       {name,-14} {tally.Line()}");
            if (trim && policy.Rank > 0)
            {
                // B7 from the set's own taps: the same rows, each row's best token in place of the selector's walk.
                trainer.DraftWithSelector = false;
                var plain = new RowTally(drafts);
                foreach (var ex in examples)
                {
                    var (loss, _, kept) = trainer.Evaluate(ex);
                    plain.Add(loss, kept, trainer.LastRowLosses!, trainer.LastRowCounted!);
                }
                trainer.DraftWithSelector = true;
                losses[name + " (no selector)"] = plain.Result();
                log($"no walk:    {name,-14} {plain.Line()}");
            }
        }
        trainer.MaskAfterMismatch = true;
        result["loss"] = losses;
        Save();

        if (anchorsOnly)
        {
            gradAnchors = 0;
        }

        // A2: one backward pass at these weights (no update), on the first anchors of each set; the gradient's size by
        // tensor group, against the weights'.
        var grads = new Dictionary<string, object>();
        foreach (var (name, examples, mask) in sets.Select(s => (s.Name, s.Examples, true)).Concat(textSets).Where(_ => gradAnchors > 0))
        {
            trainer.MaskAfterMismatch = mask;
            var chunks = new List<BlockExample>();
            int piece = Math.Min(16, stepAnchors);
            int taken = 0;
            foreach (var ex in examples)
            {
                for (int i = 0; i < ex.Anchors.Length && taken < gradAnchors; i += piece)
                {
                    var some = ex.Anchors.Skip(i).Take(Math.Min(piece, gradAnchors - taken)).ToArray();
                    chunks.Add(new BlockExample { Tokens = ex.Tokens, Taps = ex.Taps, Anchors = some, Predicted = ex.Predicted, Hidden = ex.Hidden });
                    taken += some.Length;
                }
            }
            trainer.ZeroGrads();
            double loss = 0;
            foreach (var c in chunks)
            {
                loss += trainer.Run(c, backward: true, 1f / chunks.Count) / chunks.Count;
            }
            var groups = GradientGroups(trainer);
            grads[name] = new { anchors = taken, loss, selector_weight = trainer.SelectorWeight, groups };
            log($"gradient:   {name,-14} {taken} anchors, loss {loss:F3}: " +
                string.Join("; ", groups.Select(g => $"{g.Key} {g.Value.Grad:E2} ({g.Value.Relative:E2} of its weights)")));
            trainer.ZeroGrads();
        }
        trainer.MaskAfterMismatch = true;
        result["gradient"] = grads;
        Save();

        if (trim)
        {
            return 0;
        }

        // B5, B6, B7: each held-out anchor through the engine (its own taps), then the trainer from those taps with the
        // selector and without, and with shorter windows.
        var windows = (OptionValue(args, "--study-windows") ?? "1,4,16,64,256").Split(',').Select(int.Parse).Where(w => w >= 1 && w < policy.Window).ToArray();
        var engineKept = new List<int>();
        var trainerTally = new RowTally(drafts);
        var plainTally = new RowTally(drafts);
        var windowTallies = windows.ToDictionary(w => w, _ => new RowTally(drafts));
        bool selector = policy.Rank > 0;
        using (var dump = new StreamWriter(Path.Combine(outDir, "anchors.jsonl")))
        {
            for (int e = 0; e < heldOut.Count; e++)
            {
                var ex = heldOut[e];
                int reply = ReplyStart(ex.Tokens);
                foreach (int s0 in ex.Anchors)
                {
                    int from = Math.Max(0, s0 - policy.Window), to = s0 + block;
                    var part = new float[(long)(to - from) * width];
                    var got = DrafterJob.EngineDraft(engine, ex.Tokens, s0, drafts, from, width, part);
                    int ek = 0;
                    while (ek < got.Length && ek < drafts && got[ek] == ex.Tokens[s0 + 1 + ek]) ek++;
                    engineKept.Add(ek);
                    BlockExample Cropped(int lo) => new()
                    {
                        Tokens = ex.Tokens[lo..to], Taps = part.AsSpan((int)((long)(lo - from) * width)).ToArray(), Anchors = [s0 - lo],
                        Predicted = ex.Predicted?[lo..to], Hidden = ex.Hidden is { } h ? h.AsSpan(lo * (h.Length / ex.Tokens.Length), (to - lo) * (h.Length / ex.Tokens.Length)).ToArray() : null,
                    };
                    var full = Cropped(from);
                    var (loss, _, kept) = trainer.Evaluate(full);
                    trainerTally.Add(loss, kept, trainer.LastRowLosses!, trainer.LastRowCounted!);
                    int plainKept = kept[0];
                    if (selector)
                    {
                        trainer.DraftWithSelector = false;
                        var (l0, _, k0) = trainer.Evaluate(full);
                        plainTally.Add(l0, k0, trainer.LastRowLosses!, trainer.LastRowCounted!);
                        plainKept = k0[0];
                        trainer.DraftWithSelector = true;
                    }
                    var byWindow = new Dictionary<string, int>();
                    foreach (int w in windows)
                    {
                        var (lw, _, kw) = trainer.Evaluate(Cropped(Math.Max(from, s0 - w)));
                        windowTallies[w].Add(lw, kw, trainer.LastRowLosses!, trainer.LastRowCounted!);
                        byWindow[w.ToString()] = kw[0];
                    }
                    dump.WriteLine(JsonSerializer.Serialize(new
                    {
                        ex = e, s0, reply = reply < 0 ? -1 : s0 - reply, truth = ex.Tokens[s0..Math.Min(ex.Tokens.Length, to)], engine = got, ek, tk = kept[0], tk_plain = plainKept,
                        windows = byWindow, pieces = ex.Tokens[(s0 + 1)..Math.Min(ex.Tokens.Length, to)].Select(t => tokenizer.Decode([t])).ToArray(),
                    }));
                }
            }
        }
        log($"engine:     {KeptSummary(engineKept, drafts)}");
        log($"trainer:    engine's taps, {trainerTally.Line()}");
        var anchorResult = new Dictionary<string, object> { ["engine"] = KeptSummary(engineKept, drafts), ["trainer"] = trainerTally.Result() };
        if (selector)
        {
            log($"no walk:    engine's taps, each row's best token, {plainTally.Line()}");
            anchorResult["trainer_without_selector"] = plainTally.Result();
        }
        foreach (int w in windows)
        {
            log($"window {w,4}: {windowTallies[w].Line()}");
            anchorResult[$"window_{w}"] = windowTallies[w].Result();
        }
        result["anchors"] = anchorResult;
        Save();
        return 0;
    }

    /// <summary>The gradient's L2 norm by tensor group, and against the group's weights' norm.</summary>
    private static SortedDictionary<string, (double Grad, double Weight, double Relative)> GradientGroups(BlockDrafterTrainer trainer)
    {
        var sums = new SortedDictionary<string, (double G, double W)>(StringComparer.Ordinal);
        foreach (var p in trainer.Parameters)
        {
            string g = p.Name switch
            {
                var n when n.StartsWith("candidate_selector.", StringComparison.Ordinal) => "selector",
                var n when n.StartsWith("fc.", StringComparison.Ordinal) => "fc",
                var n when n.Contains("hidden_norm", StringComparison.Ordinal) => "hidden_norm",
                var n when n.Contains("_conv", StringComparison.Ordinal) => "conv",
                var n when n.Contains("self_attn.", StringComparison.Ordinal) && n.EndsWith("norm.weight", StringComparison.Ordinal) => "attn_norms",
                var n when n.Contains("self_attn.", StringComparison.Ordinal) => "attn",
                var n when n.Contains("mlp.", StringComparison.Ordinal) => "mlp",
                var n when n.EndsWith("norm.weight", StringComparison.Ordinal) => "norms",
                _ => "other",
            };
            double gs = 0, ws = 0;
            foreach (float v in p.Var.Grad!.ToArray()) gs += (double)v * v;
            foreach (float v in p.Var.Value.ToArray()) ws += (double)v * v;
            var (g0, w0) = sums.GetValueOrDefault(g);
            sums[g] = (g0 + gs, w0 + ws);
        }
        var result = new SortedDictionary<string, (double, double, double)>(StringComparer.Ordinal);
        double tg = 0, tw = 0;
        foreach (var (k, (gs, ws)) in sums)
        {
            result[k] = (Math.Sqrt(gs), Math.Sqrt(ws), Math.Sqrt(gs) / Math.Max(1e-30, Math.Sqrt(ws)));
            tg += gs;
            tw += ws;
        }
        result["all"] = (Math.Sqrt(tg), Math.Sqrt(tw), Math.Sqrt(tg) / Math.Max(1e-30, Math.Sqrt(tw)));
        return result;
    }

    /// <summary>Per-row loss (over the rows that counted) and kept share, and the trainer's own loss, over anchors.</summary>
    private sealed class RowTally(int drafts)
    {
        private readonly double[] _loss = new double[drafts];
        private readonly int[] _counted = new int[drafts];
        private readonly int[] _keptPast = new int[drafts];
        private double _total;
        private int _runs, _anchors;

        public void Add(double loss, int[] kept, double[] rowLosses, bool[] counted)
        {
            _total += loss;
            _runs++;
            for (int a = 0; a < kept.Length; a++)
            {
                _anchors++;
                for (int j = 0; j < drafts; j++)
                {
                    int r = a * drafts + j;
                    if (counted[r])
                    {
                        _loss[j] += rowLosses[r];
                        _counted[j]++;
                    }
                    if (kept[a] > j)
                    {
                        _keptPast[j]++;
                    }
                }
            }
        }

        public object Result() => new
        {
            anchors = _anchors, loss = _total / Math.Max(1, _runs),
            kept_a_block = Enumerable.Range(0, drafts).Sum(j => _keptPast[j]) / (double)Math.Max(1, _anchors),
            rows = Enumerable.Range(0, drafts).Select(j => new { row = j + 1, loss = _loss[j] / Math.Max(1, _counted[j]), counted = _counted[j], kept = _keptPast[j] / (double)Math.Max(1, _anchors) }).ToArray(),
        };

        public string Line() =>
            $"{_anchors} anchors, loss {_total / Math.Max(1, _runs):F3}, {Enumerable.Range(0, drafts).Sum(j => _keptPast[j]) / (double)Math.Max(1, _anchors):F2} kept a block; " +
            $"row loss [{string.Join(" ", Enumerable.Range(0, drafts).Select(j => $"{_loss[j] / Math.Max(1, _counted[j]):F2}"))}] " +
            $"(n [{string.Join(" ", _counted)}]); kept [{string.Join(" ", Enumerable.Range(0, drafts).Select(j => $"{100.0 * _keptPast[j] / Math.Max(1, _anchors):F1}"))}] %";
    }
}
