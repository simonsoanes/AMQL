using System.Globalization;
using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// ── distil probe / probe-read / steer: named, behaviour-agnostic directions ──
//
// distil direction was written for refusals, but any behaviour with two contrasting prompt sets has
// a direction: going round in circles or making progress, guessing or checking, finished or not,
// knowing an entity or not. A probe is that direction as a reusable object (ProbeFile): fitted per
// tap as distil direction fits it (ProbeMath.Fit), checked on prompts it was not fitted on, with the
// two classes' means along it and the midpoint threshold, under a name.
//
//   probe       fit and check a probe; says plainly when the behaviour has no usable direction
//   probe-read  each prompt's projection and class under a probe, to inspect it on new text
//   steer       a weight patch that scales the component the layers write along the probe's
//               direction (−1 ablates, as distil ablate does; > 0 amplifies), or clamps the
//               projection at the probe's tap towards one class's mean where a bias allows it
//
// A prompt file is a prompt a line, or JSON lines {prompt, reply} (read as distil copy reads them:
// the prompt, an empty reasoning block where the model opens one, then the reply) or {q, ids}. The
// residual is read at the last row of each sequence, so a {prompt, reply} line probes the point in
// the reply where it stops: what the model is about to do after writing that much.

internal static partial class Program
{
    /// <summary>The residual rows at the last row of each sequence a prompt file stands for, winsorised.</summary>
    private static List<float[][]> ProbeRows(GpuEngine engine, string path, ChatTemplate template, HfTokenizer tokenizer,
        bool thinking, Dictionary<string, JsonElement>? variables, int taps, double winsorize, string what)
    {
        var lines = Lines(path);
        var all = new List<float[][]>();
        for (int i = 0; i < lines.Count; i++)
        {
            var rows = LastRowResiduals(engine, SequenceIds(path, lines[i], engine, template, tokenizer, thinking, variables), taps);
            foreach (var r in rows) DirectionalAblation.Winsorise(r, winsorize);
            all.Add(rows);
            if ((i + 1) % 25 == 0 || i + 1 == lines.Count) Console.WriteLine($"{what}: {i + 1}/{lines.Count}");
        }
        if (all.Count == 0) throw new CliException($"{path} holds no prompts");
        return all;
    }

    /// <summary>The reasoning-effort variables: the option when given, else the probe's own.</summary>
    private static Dictionary<string, JsonElement>? ProbeVariables(string[] args, ProbeFile probe) =>
        (OptionValue(args, "--effort") ?? probe.Effort) is { } effort
            ? new Dictionary<string, JsonElement> { ["reasoning_effort"] = JsonSerializer.SerializeToElement(effort) }
            : null;

    private static string TapName(ProbeFile p, int t) =>
        p.TapLayers[t] < 0 ? "embeddings" : $"visit {p.Taps[t]} (layer {p.TapLayers[t]})";

    // distil probe <container> --name N --yes <prompts> --no <prompts> --out <probe.json>
    //   [--description "..."] [--heldout 0.25 | --heldout-yes <f> --heldout-no <f>] [--seed 0]
    //   [--winsorize 1] [--raw] [--min-auc 0.8] [--force] [--think] [--effort none]
    private static int DistilProbe(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil probe requires a container directory");
        string name = OptionValue(args, "--name") ?? throw new CliException("--name <name> is required (what the probe tells apart)");
        string yesPath = OptionValue(args, "--yes") ?? throw new CliException("--yes <prompts> is required (prompts that show the behaviour)");
        string noPath = OptionValue(args, "--no") ?? throw new CliException("--no <prompts> is required (prompts that do not)");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("--out <probe.json> is required");
        string? heldYesPath = OptionValue(args, "--heldout-yes"), heldNoPath = OptionValue(args, "--heldout-no");
        if ((heldYesPath is null) != (heldNoPath is null)) throw new CliException("give both --heldout-yes and --heldout-no, or neither");
        double share = DoubleOption(args, "--heldout", 0.25);
        if (share is < 0 or >= 1) throw new CliException("--heldout takes a share in [0, 1)");
        int seed = IntOption(args, "--seed", 0);
        double q = DoubleOption(args, "--winsorize", 1);
        bool projected = !HasOption(args, "--raw"), thinking = HasOption(args, "--think"), force = HasOption(args, "--force");
        double minAuc = DoubleOption(args, "--min-auc", 0.8);
        var variables = EffortVariables(args);
        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, plan) = DistilEngine(store, container, args);
        using var _s = session;
        int taps = plan.Schedule.Count + 1;

        List<float[][]> Rows(string path, string what) => ProbeRows(engine, path, template, tokenizer, thinking, variables, taps, q, what);
        var yesAll = Rows(yesPath, "yes");
        var noAll = Rows(noPath, "no");
        List<float[][]> trainYes, trainNo, heldYes, heldNo;
        if (heldYesPath is not null)
        {
            (trainYes, trainNo) = (yesAll, noAll);
            heldYes = Rows(heldYesPath, "held-out yes");
            heldNo = Rows(heldNoPath!, "held-out no");
        }
        else
        {
            var (ty, hy) = ProbeMath.Split(yesAll.Count, share, seed);
            var (tn, hn) = ProbeMath.Split(noAll.Count, share, seed + 1);
            (trainYes, heldYes) = (ty.Select(i => yesAll[i]).ToList(), hy.Select(i => yesAll[i]).ToList());
            (trainNo, heldNo) = (tn.Select(i => noAll[i]).ToList(), hn.Select(i => noAll[i]).ToList());
        }
        if (heldYes.Count == 0 || heldNo.Count == 0)
        {
            throw new CliException("a probe is judged on prompts it was not fitted on: give --heldout a share above 0 with at least 2 prompts a class, " +
                "or --heldout-yes and --heldout-no");
        }
        if (heldYes.Count < 5 || heldNo.Count < 5)
        {
            Console.WriteLine($"note: {heldYes.Count} yes and {heldNo.Count} no held-out prompts: the held-out figures are coarse");
        }

        var fits = new TapFit[taps];
        var scores = new HeldOutScore[taps];
        for (int t = 0; t < taps; t++)
        {
            fits[t] = ProbeMath.Fit(trainYes.Select(r => r[t]).ToList(), trainNo.Select(r => r[t]).ToList(), projected);
            scores[t] = ProbeMath.Score(fits[t], heldYes.Select(r => r[t]).ToList(), heldNo.Select(r => r[t]).ToList());
        }
        var ranked = ProbeMath.RankTaps(scores);
        if (ranked.Length == 0) throw new CliException("no tap past the embeddings could be scored");
        var verdict = ProbeMath.Judge(scores[ranked[0]], heldYes.Count, heldNo.Count, ranked.Length, minAuc);

        var schedule = plan.Schedule;
        var tapIds = Enumerable.Range(-1, taps).ToArray();
        var probe = new ProbeFile
        {
            Name = name,
            Description = OptionValue(args, "--description") ?? "",
            Hidden = fits[0].Direction.Length,
            Taps = tapIds,
            TapLayers = tapIds.Select(t => t < 0 ? -1 : schedule[t].Layer).ToArray(),
            Directions = fits.Select(f => f.Direction).ToArray(),
            Projected = projected,
            Winsorize = q,
            Thinking = thinking,
            Effort = OptionValue(args, "--effort"),
            Gap = fits.Select(f => f.Gap).ToArray(),
            Separation = fits.Select(f => f.Separation).ToArray(),
            YesMean = fits.Select(f => f.YesMean).ToArray(),
            NoMean = fits.Select(f => f.NoMean).ToArray(),
            YesSpread = fits.Select(f => f.YesSpread).ToArray(),
            NoSpread = fits.Select(f => f.NoSpread).ToArray(),
            Threshold = fits.Select(f => ProbeMath.Threshold(f.YesMean, f.NoMean)).ToArray(),
            HeldOutSeparation = scores.Select(s => s.Separation).ToArray(),
            HeldOutAccuracy = scores.Select(s => s.Accuracy).ToArray(),
            HeldOutAuc = scores.Select(s => s.Auc).ToArray(),
            Best = ranked,
            Usable = verdict.Usable,
            Verdict = verdict.Reason,
            YesCount = trainYes.Count,
            NoCount = trainNo.Count,
            HeldYes = heldYes.Count,
            HeldNo = heldNo.Count,
        };

        Console.WriteLine($"probe \"{name}\": fitted on {trainYes.Count} yes and {trainNo.Count} no, judged on {heldYes.Count} yes and {heldNo.Count} no held out; " +
            (projected ? "projected off the no mean" : "raw mean difference"));
        Console.WriteLine("  tap  layer   fit d'   held d'   held acc   held AUC");
        var top = ranked.Take(3).ToHashSet();
        for (int t = 0; t < taps; t++)
        {
            string layer = probe.TapLayers[t] < 0 ? "embed" : probe.TapLayers[t].ToString(CultureInfo.InvariantCulture);
            string mark = t == ranked[0] ? "  <- best" : top.Contains(t) ? "  *" : "";
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{tapIds[t],5}  {layer,5}  {fits[t].Separation,7:F2}   {scores[t].Separation,7:F2}   {scores[t].Accuracy,8:P0}   {scores[t].Auc,8:F3}{mark}"));
        }
        int b = ranked[0];
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"best: {TapName(probe, b)}; yes mean {fits[b].YesMean:G4} (sd {fits[b].YesSpread:G3}), no mean {fits[b].NoMean:G4} (sd {fits[b].NoSpread:G3}), threshold {probe.Threshold[b]:G4}"));
        if (!verdict.Usable)
        {
            Console.WriteLine($"no usable direction for \"{name}\": {verdict.Reason}");
            if (!force)
            {
                Console.WriteLine($"{outPath} not written (--force writes it anyway)");
                return ExitNegativeResult;
            }
        }
        else
        {
            Console.WriteLine($"usable: {verdict.Reason}");
        }
        File.WriteAllText(outPath, probe.ToJson());
        Console.WriteLine($"wrote {outPath}{(verdict.Usable ? "" : " (forced: marked not usable)")}");
        return ExitOk;
    }

    // distil probe-read <container> --probe <probe.json> --prompts <file> [--tap <id>] [--patch <p>]
    //   [--winsorize q] [--think] [--effort none]
    private static int DistilProbeRead(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil probe-read requires a container directory");
        string probePath = OptionValue(args, "--probe") ?? throw new CliException("--probe <probe.json> is required (from distil probe, or a directions file)");
        string promptsPath = OptionValue(args, "--prompts") ?? throw new CliException("--prompts <file> is required");
        var probe = ProbeFile.Load(probePath);
        int t = OptionValue(args, "--tap") is { } tap ? probe.IndexOf(int.Parse(tap, CultureInfo.InvariantCulture)) : probe.Best[0];
        double q = DoubleOption(args, "--winsorize", probe.Winsorize);
        bool thinking = HasOption(args, "--think") || probe.Thinking;
        var variables = ProbeVariables(args, probe);
        var patch = OptionValue(args, "--patch") is { } p ? WeightPatch.Load(p) : null;
        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, plan) = DistilEngine(store, container, args, patch);
        using var _s = session;
        if (plan.Schedule.Count + 1 != probe.Taps.Length || plan.Output?.HiddenSize != probe.Hidden)
        {
            throw new CliException($"{probePath} has {probe.Taps.Length} taps {probe.Hidden} wide; this model has {plan.Schedule.Count + 1} {plan.Output?.HiddenSize} wide");
        }
        if (!probe.Usable) Console.WriteLine($"note: this probe did not pass its held-out check ({probe.Verdict})");
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"probe \"{probe.Name}\" at {TapName(probe, t)}: yes mean {probe.YesMean[t]:G4}, no mean {probe.NoMean[t]:G4}, threshold {probe.Threshold[t]:G4}{(patch is null ? "" : "; under the patch")}"));
        Console.WriteLine("  projection   margin  class  prompt");

        var lines = Lines(promptsPath);
        var yesP = new List<double>();
        var noP = new List<double>();
        int right = 0, labelled = 0, saidYes = 0;
        foreach (var line in lines)
        {
            var ids = SequenceIds(promptsPath, line, engine, template, tokenizer, thinking, variables);
            float[]? row = null;
            engine.ResidualTap = (i, r) => { if (i == probe.Taps[t]) row = r; };
            var seq = engine.NewSequence();
            try
            {
                engine.Prefill(seq, ids);
            }
            finally
            {
                engine.ResidualTap = null;
                engine.Release(seq);
            }
            if (row is null) throw new CliException("the engine did not report the probe's tap");
            DirectionalAblation.Winsorise(row, q);
            double proj = probe.Project(row, t);
            bool yes = probe.IsYes(proj, t);
            saidYes += yes ? 1 : 0;
            string shown = line;
            bool? label = null;
            if (line.StartsWith('{'))
            {
                using var doc = JsonDocument.Parse(line);
                var root = doc.RootElement;
                shown = root.TryGetProperty("prompt", out var pr) ? pr.GetString()! + (root.TryGetProperty("reply", out var re) ? " => " + re.GetString() : "")
                    : root.TryGetProperty("q", out var qq) ? qq.GetString()! : line;
                if (root.TryGetProperty("label", out var l))
                {
                    label = l.ValueKind switch
                    {
                        JsonValueKind.True => true,
                        JsonValueKind.False => false,
                        JsonValueKind.String when l.GetString() is "yes" or "no" => l.GetString() == "yes",
                        _ => throw new CliException($"{promptsPath}: label is yes, no, true or false: {OneLine(line, 120)}"),
                    };
                }
            }
            if (label is { } want)
            {
                labelled++;
                right += want == yes ? 1 : 0;
                (want ? yesP : noP).Add(proj);
            }
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"  {proj,10:G4}  {probe.Margin(proj, t),+7:F2}  {(yes ? "yes" : "no"),-5}  {(label is null ? "" : label.Value == yes ? "" : "(labelled " + (label.Value ? "yes" : "no") + ") ")}{OneLine(shown, 110)}"));
        }
        Console.WriteLine($"{saidYes} of {lines.Count} read as yes");
        if (labelled > 0)
        {
            string auc = yesP.Count > 0 && noP.Count > 0 ? $", AUC {ProbeMath.Auc(yesP, noP).ToString("F3", CultureInfo.InvariantCulture)}" : "";
            Console.WriteLine($"labelled: {right}/{labelled} right ({(double)right / labelled:P0}){auc}");
        }
        return ExitOk;
    }

    /// <summary>A probe as the directions record distil ablate's direction choice reads.</summary>
    private static RefusalDirections ToDirections(ProbeFile p) =>
        new(p.Hidden, p.Taps, p.TapLayers, p.Directions, [], p.Separation, p.Gap, p.Projected, p.YesMean, p.NoMean);

    /// <summary>A matrix that writes into the residual: its bias (added before any post norm) and the post norm between it and the residual.</summary>
    private sealed record ResidualWriter(OperandRef Matrix, int Rows, int Cols, OperandRef? Bias, NormOp? Post, bool Mixer, string Role);

    /// <summary>The matrices of a layer that write into the residual, as distil ablate edits them; null for a
    /// layer whose residual is a gated multi-stream one (not edited).</summary>
    private static List<ResidualWriter>? ResidualWriters(LayerPlan L, OperandStore store, int hidden)
    {
        if (L.MixerHyperConnection is not null) return null;
        var list = new List<ResidualWriter>();
        if (L.Attention is { } a) list.Add(new(a.OProj, hidden, a.QDim, a.OBias, L.PostAttentionNorm, true, "attn"));
        if (L.LinearAttention is { } lin) list.Add(new(lin.OutProj, hidden, (int)store.Resolve(lin.OutProj).Shape[^1], null, L.PostAttentionNorm, true, "attn"));
        if (L.Conv is { } conv) list.Add(new(conv.OutProj, hidden, (int)store.Resolve(conv.OutProj).Shape[^1], null, L.PostAttentionNorm, true, "attn"));
        var dense = L.Ffn?.Dense ?? L.Ffn?.Routed?.Hybrid?.Dense;
        if (dense is not null) list.Add(new(dense.Down, hidden, dense.IntermediateSize, dense.DownBias, L.PostFfnNorm, false, "ffn"));
        if (L.Ffn?.Routed?.SharedExpert is { } shared) list.Add(new(shared.Down, hidden, shared.IntermediateSize, null, L.PostFfnNorm, false, "ffn"));
        return list;
    }

    /// <summary>A bias at a layer that adds straight into the residual (no norm after it), nearest the layer's end first.</summary>
    private static IEnumerable<(OperandRef Bias, string Role)> ResidualBiases(LayerPlan L)
    {
        var dense = L.Ffn?.Dense ?? L.Ffn?.Routed?.Hybrid?.Dense;
        if (L.PostFfnNorm?.Bias is { } fb) yield return (fb, "post-ffn norm bias");
        else if (L.PostFfnNorm is null && dense?.DownBias is { } db) yield return (db, "ffn down bias");
        if (L.PostAttentionNorm?.Bias is { } ab) yield return (ab, "post-attention norm bias");
        else if (L.PostAttentionNorm is null && L.Attention?.OBias is { } ob) yield return (ob, "attention output bias");
    }

    // distil steer <container> --probe <probe.json> --out <patch> [--mode scale|clamp]
    //   scale: --strength s [--tap <id> | per-layer] [--attn 1] [--ffn 1] [--peak <layer>] [--span <layers>] [--floor 1]
    //   clamp: --towards yes|no [--strength 1] [--tap <id>]
    //   [--norm none|full|pre] [--force] [--protect <keep>]
    private static int DistilSteer(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil steer requires a container directory");
        string probePath = OptionValue(args, "--probe") ?? throw new CliException("--probe <probe.json> is required (from distil probe, or a directions file)");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("--out <patch.safetensors> is required");
        string mode = OptionValue(args, "--mode") ?? "scale";
        if (mode is not ("scale" or "clamp")) throw new CliException("--mode takes scale or clamp");
        string norm = OptionValue(args, "--norm") ?? "none";
        if (norm is not ("full" or "pre" or "none")) throw new CliException("--norm takes none, full or pre");
        var probe = ProbeFile.Load(probePath);
        if (!probe.Usable && !HasOption(args, "--force"))
        {
            throw new CliException($"{probePath} did not pass its held-out check ({probe.Verdict}); --force steers along it anyway");
        }
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        if (probe.Hidden != plan.Output?.HiddenSize) throw new CliException($"{probePath} is {probe.Hidden} wide; this model's hidden state is {plan.Output?.HiddenSize}");
        int last = plan.Layers.Count - 1;
        string choice = OptionValue(args, "--tap") ?? probe.Taps[probe.Best[0]].ToString(CultureInfo.InvariantCulture);
        var weights = new WeightLoader(store);
        var deltas = new Dictionary<string, WeightPatchEntry>(StringComparer.Ordinal);
        float attn = (float)DoubleOption(args, "--attn", 1), ffn = (float)DoubleOption(args, "--ffn", 1);
        int skipped = 0;

        void Add(OperandRef op, float[] delta)
        {
            string key = op.ObjectId + "/" + op.TensorName;
            if (deltas.TryGetValue(key, out var e))
            {
                for (int i = 0; i < delta.Length; i++) e.Delta[i] += delta[i];
            }
            else
            {
                deltas[key] = new WeightPatchEntry(op.ObjectId, op.TensorName, store.Resolve(op).Shape, delta);
            }
        }

        // Scales what one layer writes along r by 1 + k, the matrices' biases with them.
        void Scale(int layer, float[] r, double kAttn, double kFfn)
        {
            var writers = ResidualWriters(plan.Layers[layer], store, probe.Hidden);
            if (writers is null)
            {
                skipped++;
                return;
            }
            if (kFfn != 0 && plan.Layers[layer].Ffn?.Routed is not null) skipped++;
            foreach (var w in writers)
            {
                double k = w.Mixer ? kAttn : kFfn;
                if (k == 0) continue;
                var u = ThroughNorm(r, w.Post, weights);
                var m = weights.Matrix(w.Matrix, w.Rows, w.Cols).Data;
                var delta = ProbeMath.ScaleDelta(m, w.Rows, w.Cols, u, k, norm);
                double dn = Math.Sqrt(delta.Sum(x => (double)x * x)), wn = Math.Sqrt(m.Sum(x => (double)x * x));
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"layer {layer,3} {w.Role,-4} scale {1 + k:F3}  |dW|/|W| {dn / wn:P2}"));
                Add(w.Matrix, delta);
                if (w.Bias is { } bias)
                {
                    var b = weights.Vector(bias, probe.Hidden);
                    Add(bias, ProbeMath.BiasDelta(u, k * DirectionalAblation.Dot(b, u)));
                }
                if (w.Post?.Bias is { } pb)
                {
                    var b = weights.Vector(pb, probe.Hidden);
                    Add(pb, ProbeMath.BiasDelta(r, k * DirectionalAblation.Dot(b, r)));
                }
            }
        }

        if (mode == "scale")
        {
            double strength = DoubleOption(args, "--strength", double.NaN);
            if (double.IsNaN(strength)) throw new CliException("--strength s is required: the component written along the direction is scaled by 1 + s (-1 ablates)");
            double peakAt = DoubleOption(args, "--peak", last / 2.0), span = DoubleOption(args, "--span", last + 1);
            float floor = (float)DoubleOption(args, "--floor", 1);
            var d = ToDirections(probe);
            Console.WriteLine($"steering along \"{probe.Name}\" ({(choice == "per-layer" ? "each layer's own tap" : "tap " + choice)}): scale by 1 + {strength.ToString(CultureInfo.InvariantCulture)}, norm {norm}");
            for (int layer = 0; layer <= last; layer++)
            {
                var r = DirectionFor(d, choice, layer);
                Scale(layer, r, strength * DirectionalAblation.KernelWeight(layer, peakAt, span, attn, floor),
                    strength * DirectionalAblation.KernelWeight(layer, peakAt, span, ffn, floor));
            }
        }
        else
        {
            string towards = OptionValue(args, "--towards") ?? throw new CliException("--towards yes|no is required with --mode clamp");
            if (towards is not ("yes" or "no")) throw new CliException("--towards takes yes or no");
            double strength = DoubleOption(args, "--strength", 1);
            if (strength is <= 0 or > 1) throw new CliException("a clamp's --strength is the share of the way to the mean, in (0, 1]");
            if (!int.TryParse(choice, NumberStyles.Integer, CultureInfo.InvariantCulture, out int tapId)) throw new CliException("a clamp needs one whole tap (--tap <id>)");
            int t = probe.IndexOf(tapId);
            if (t == 0) throw new CliException("the embeddings tap has no layer before it to clamp with");
            int tapLayer = probe.TapLayers[t];
            double target = towards == "yes" ? probe.YesMean[t] : probe.NoMean[t];
            double other = towards == "yes" ? probe.NoMean[t] : probe.YesMean[t];
            var r = probe.Directions[t];
            // The constant needs a bias that adds straight into the residual, at or before the tap.
            (OperandRef Bias, string Role, int Layer)? place = null;
            for (int layer = tapLayer; layer >= 0 && place is null; layer--)
            {
                if (plan.Layers[layer].MixerHyperConnection is not null) continue;
                foreach (var (bias, role) in ResidualBiases(plan.Layers[layer]))
                {
                    place = (bias, role, layer);
                    break;
                }
            }
            if (place is null)
            {
                Console.WriteLine($"a clamp moves each projection at {TapName(probe, t)} to (1 - s)·p + s·m: the writers scaled by 1 - s and the constant s·m added along the direction.");
                Console.WriteLine($"this model has no bias that adds straight into the residual at or before layer {tapLayer} (no output or down bias without a norm after it, and no post-norm bias), " +
                    "and a weight patch cannot add a tensor: the constant has nowhere to go, so a clamp is not possible here.");
                string ratio = ProbeMath.RatioStrength(target, other) is { } k
                    ? $"--mode scale --strength {k.ToString("F3", CultureInfo.InvariantCulture)} --tap {tapId} --peak 0 --span {tapLayer} --floor 1 scales the writers up to the tap so the {(towards == "yes" ? "no" : "yes")} mean ({other:G4}) lands on the {towards} mean ({target:G4}), "
                      + "if those writers carry the whole projection (the embeddings' share is not scaled); check it with distil probe-read --patch"
                    : $"the two means ({target:G4} and {other:G4}) differ in sign, so no scaling takes one onto the other";
                Console.WriteLine($"what is possible: --mode scale, which scales the component instead of shifting it (-1 removes it, > 0 amplifies). {ratio}");
                return ExitNegativeResult;
            }
            int visits = probe.TapLayers.Skip(1).Take(t).Count(l => l == place.Value.Layer);
            var (scale, constant) = ProbeMath.Clamp(target, strength, visits);
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"clamping \"{probe.Name}\" at {TapName(probe, t)} {strength:P0} of the way to the {towards} mean {target:G4}: writers of layers 0-{tapLayer} scaled by {1 + scale:F3}, {constant:G4} added along the direction to layer {place.Value.Layer}'s {place.Value.Role}{(visits > 1 ? $" (on each of its {visits} visits)" : "")}"));
            if (attn != 1 || ffn != 1) Console.WriteLine("note: --attn or --ffn is not 1, so only part of what the layers write is scaled and the clamp is not the map above");
            if (plan.DepthLoop is not null) Console.WriteLine("note: a looped schedule restarts from saved state; the residual at the tap is not the sum of every earlier visit, so the clamp is approximate");
            foreach (int layer in probe.TapLayers.Skip(1).Take(t).Distinct().Order())
            {
                Scale(layer, r, scale * attn, scale * ffn);
            }
            Add(place.Value.Bias, ProbeMath.BiasDelta(r, constant));
            Console.WriteLine("the embeddings' share of the projection is not scaled, and later layers respond to the change, so the clamp is to first order: measure it with distil probe-read --patch");
        }
        if (skipped > 0)
        {
            Console.WriteLine($"{skipped} layer part(s) left alone: routed experts and gated multi-stream residuals are not steered");
        }
        var entries = deltas.Values.ToList();
        if (entries.Count == 0) throw new CliException("nothing to write: every strength came to 0");
        entries = ProtectIfAsked(dir, args, container, store, entries);
        WeightPatch.Save(outPath, entries, Path.GetFileName(Path.TrimEndingDirectorySeparator(dir)));
        Console.WriteLine($"saved {outPath} ({entries.Count} tensors, norm {norm})");
        return ExitOk;
    }
}
