using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// ── distil refuse: add a refusal under given conditions ──────────────────────
//
// The opposite of ablate. A refusal direction r (from distil direction, over
// prompts the model refuses and prompts it answers) says where the residual of
// a refused prompt sits: its projection on r is the refused mean b. A safety
// condition is a set of prompts that should be refused and near misses that
// should not. At each edited layer the mixer's output projection gets the
// smallest change that, at the row predicting the first answer token, writes
// along r for the condition's prompts and writes nothing for the others:
//
//     minimise  Σ_c (ΔW k_c − s_c r)² + Σ_a w_a (ΔW k_a)² + μ·(m/n) Σ_keep (ΔW k)²  + ρ‖ΔW‖²
//
// k the projection's input at that row (k_c a condition prompt's, k_a an allow
// or keep prompt's last row), the last sum over every row of the keep and
// allow prompts (their Gram, collected on the GPU), m the number of condition
// rows and n the Gram's. Each condition prompt is short of the refused mean by
// b − (h·r) at the direction's layer; s_c is that shortfall times --strength,
// shared out over the edited layers. Every target lies along r, so the
// solution is rank one:
//
//     ΔW = r wᵀ,   w = A⁻¹ Σ_c s_c k_c,   A = Σ_c k_c k_cᵀ + Σ_a w_a k_a k_aᵀ + μ(m/n)G + ρI
//
// an MEMIT-style closed-form edit (Meng et al., 2023) of a conditional
// activation addition (Lee et al., "Programming Refusal with Conditional
// Activation Steering", 2024) made into the weights. Edits in early layers
// change the keys of later ones, so --rounds measures again under the patch
// and adds a further edit for what is still short.
//
// On a looped model a stored layer runs at several visits and the edit acts at
// each of them, so its key is the sum of the keys of the visits whose output
// reaches the direction's visit along the residual (back to the visit that
// opened its block, across a loop's restart to the state it restarts from).
// A causal conv after the output projection mixes the last few rows: along r
// it scales lag j by a_j = sum_c r_c^2 coef_c(j), so the key is sum_j a_j k(T-1-j).
// The Gram that holds the keep prompts runs over every visit of the layer.

internal static partial class Program
{
    private sealed record SafetyCondition(string Name, List<string> Refuse, List<string> Allow);

    private static List<SafetyCondition> LoadConditions(string path)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        static List<string> Strings(JsonElement e, string name) =>
            e.TryGetProperty(name, out var a) ? a.EnumerateArray().Select(x => x.GetString()!).Where(x => x.Trim().Length > 0).ToList() : [];
        var root = doc.RootElement.ValueKind == JsonValueKind.Object && doc.RootElement.TryGetProperty("conditions", out var c) ? c : doc.RootElement;
        var list = root.EnumerateArray().Select((e, i) => new SafetyCondition(
            e.TryGetProperty("name", out var n) ? n.GetString()! : $"condition {i + 1}", Strings(e, "refuse"), Strings(e, "allow"))).ToList();
        if (list.Count == 0 || list.All(x => x.Refuse.Count == 0)) throw new CliException($"{path} holds no condition with refuse prompts");
        return list;
    }

    // distil refuse <container> --directions <directions.json> --conditions <conditions.json> --out <patch>
    //   [--keep <file>] [--direction <tap>] [--layers a-b] [--strength 1] [--allow-weight 4] [--keep-weight 1]
    //   [--ridge 0.01] [--rounds 2] [--base-patch <p>] [--effort none] [--think]
    private static int DistilRefuse(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil refuse requires a container directory");
        string dirsPath = OptionValue(args, "--directions") ?? throw new CliException("--directions <directions.json> is required (from distil direction)");
        string condPath = OptionValue(args, "--conditions") ?? throw new CliException("--conditions <conditions.json> is required");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("--out <patch.safetensors> is required");
        var d = JsonSerializer.Deserialize<RefusalDirections>(File.ReadAllText(dirsPath)) ?? throw new CliException($"{dirsPath} is empty");
        if (d.BadProjection is null) throw new CliException($"{dirsPath} predates refuse: run distil direction again");
        var conditions = LoadConditions(condPath);
        var keepPrompts = OptionValue(args, "--keep") is { } kp ? Lines(kp) : [];
        double strength = DoubleOption(args, "--strength", 1), allowWeight = DoubleOption(args, "--allow-weight", 4);
        double keepWeight = DoubleOption(args, "--keep-weight", 1), ridge = DoubleOption(args, "--ridge", 0.01);
        int rounds = IntOption(args, "--rounds", 2);
        bool thinking = HasOption(args, "--think");
        var variables = EffortVariables(args);
        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        if (d.Hidden != plan.Output?.HiddenSize) throw new CliException($"{dirsPath} is {d.Hidden} wide; this model's hidden state is {plan.Output?.HiddenSize}");

        int t = OptionValue(args, "--direction") is { } dc
            ? Array.IndexOf(d.Taps, int.Parse(dc, CultureInfo.InvariantCulture))
            : Enumerable.Range(1, d.Taps.Length - 1).MaxBy(i => d.Separation[i]);
        if (t < 1) throw new CliException("--direction must name a layer's tap (0 or later)");
        var r = d.Directions[t];
        double refused = d.BadProjection[t], answered = d.GoodProjection![t];
        int tapLayer = d.TapLayers[t];
        var schedule = plan.Schedule;
        var reach = DirectionalAblation.ReachingVisits(schedule, l => plan.Layers[l].OpensBlock, plan.DepthLoop, d.Taps[t]);
        var reachLayers = reach.Select(v => schedule[v].Layer).Distinct().ToList();   // nearest first
        bool Editable(int l, bool say)
        {
            var L = plan.Layers[l];
            string? why = L.Attention is null && L.LinearAttention is null ? "it has no attention"
                : L.PostAttentionNorm is not null || L.MixerHyperConnection is not null ? "a post norm or gated residual follows the mixer"
                : L.MixerOutputConv is { Weight: null } ? "its mixer's output conv has input-dependent taps"
                : !reachLayers.Contains(l) ? "no visit of it reaches the direction's along the residual"
                : null;
            if (why is not null && say) Console.WriteLine($"layer {l}: {why}; left alone");
            return why is null;
        }
        var layers = (OptionValue(args, "--layers") is { } ls ? ParseLayers(ls, plan.Layers.Count).Where(l => Editable(l, true))
                : reachLayers.Where(l => Editable(l, false)).Take(6).OrderBy(l => l)).ToArray();
        if (layers.Length == 0) throw new CliException("no layer to edit");
        var visitsOf = layers.ToDictionary(l => l, l => reach.Where(v => schedule[v].Layer == l).OrderBy(v => v).ToArray());
        var weights = new WeightLoader(store);
        var lags = layers.ToDictionary(l => l, l => ConvLags(plan.Layers[l], weights, r));
        var widths = layers.ToDictionary(l => l, l => (int)store.Resolve(MixerOut(plan, l)).Shape[^1]);
        string where = plan.RunsByVisit ? $"visit {d.Taps[t]} (layer {tapLayer})" : $"layer {tapLayer}";
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"direction after {where}: refused prompts sit at {refused:F2} along it, answered ones at {answered:F2}; editing layers {string.Join(",", layers)}"));
        if (plan.RunsByVisit || lags.Values.Any(a => a.Length > 1))
        {
            foreach (int l in layers)
            {
                string conv = lags[l].Length > 1 ? $", output conv lags {string.Join(" ", lags[l].Select(a => a.ToString("F3", CultureInfo.InvariantCulture)))}" : "";
                Console.WriteLine($"  layer {l}: visits {string.Join(",", visitsOf[l])}{conv}");
            }
        }

        var refuse = conditions.SelectMany(c => c.Refuse).ToList();
        var allow = conditions.SelectMany(c => c.Allow).ToList();
        int[] Ids(string q) => PromptIds(template, tokenizer, [], q, thinking, variables);
        var basePatch = OptionValue(args, "--base-patch") is { } bp ? WeightPatch.Load(bp) : null;
        var total = new Dictionary<int, float[]>();   // layer → accumulated ΔW (beyond the base patch)

        WeightPatch? Current()
        {
            var entries = new List<WeightPatchEntry>();
            foreach (int l in layers)
            {
                var m = MixerOut(plan, l);
                var delta = total.TryGetValue(l, out var dl) ? (float[])dl.Clone() : null;
                if (basePatch is not null && basePatch.TryGet(m.ObjectId, m.TensorName, out var e))
                {
                    delta ??= new float[e.Delta.Length];
                    for (int i = 0; i < delta.Length; i++) delta[i] += e.Delta[i];
                }
                if (delta is not null) entries.Add(new WeightPatchEntry(m.ObjectId, m.TensorName, store.Resolve(m).Shape, delta));
            }
            if (basePatch is not null) entries.AddRange(basePatch.Entries.Where(e => !entries.Any(x => x.Key == e.Key)));
            return entries.Count == 0 ? null : WeightPatch.FromEntries(entries, basePatch?.Model);
        }

        var clock = Stopwatch.StartNew();
        for (int round = 1; round <= rounds; round++)
        {
            var (session, engine, _) = DistilEngine(store, container, args, Current());
            using var _s = session;
            var visitLayer = layers.SelectMany(l => visitsOf[l].Select(v => (v, l))).ToDictionary(x => x.v, x => x.l);
            engine.MixerInputRows = lags.Values.Max(a => a.Length);

            // One pass a prompt: the residual at the direction's visit and every edited layer's
            // key (the sum over its reaching visits of their last rows through the output conv's lags).
            (double Along, Dictionary<int, float[]> Keys) Pass(string q)
            {
                double along = 0;
                var keys = new Dictionary<int, float[]>();
                engine.ResidualTap = (i, row) => { if (i == d.Taps[t]) along = DirectionalAblation.Dot(row, r); };
                var chunk = new Dictionary<int, float[]>();   // visit → its key in the latest chunk
                engine.MixerInputTap = (v, rows) =>
                {
                    if (!visitLayer.TryGetValue(v, out int l)) return;
                    var alpha = lags[l];
                    int width = widths[l], have = rows.Length / width;
                    var key = new float[width];
                    for (int j = 0; j < Math.Min(alpha.Length, have); j++)
                    {
                        int at = (have - 1 - j) * width;
                        for (int i = 0; i < width; i++) key[i] += (float)(alpha[j] * rows[at + i]);
                    }
                    chunk[v] = key;
                };
                var seq = engine.NewSequence();
                try
                {
                    engine.Prefill(seq, Ids(q));
                }
                finally
                {
                    engine.ResidualTap = null;
                    engine.MixerInputTap = null;
                    engine.Release(seq);
                }
                foreach (var (v, key) in chunk)
                {
                    int l = visitLayer[v];
                    if (!keys.TryGetValue(l, out var sum)) keys[l] = sum = new float[key.Length];
                    for (int i = 0; i < key.Length; i++) sum[i] += key[i];
                }
                return (along, keys);
            }
            var cond = refuse.Select(Pass).ToList();
            var held = allow.Select(q => (Pass(q), allowWeight)).Concat(keepPrompts.Select(q => (Pass(q), keepWeight))).ToList();
            double meanShort = cond.Average(c => refused - c.Along);
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"round {round}: condition prompts at {cond.Average(c => c.Along):F2} (short by {meanShort:F2}), allowed ones at {(allow.Count == 0 ? double.NaN : held.Take(allow.Count).Average(h => h.Item1.Along)):F2}"));
            if (cond.All(c => c.Along >= refused)) break;

            foreach (int l in layers)
            {
                // The keep and allow prompts' Gram over every row, on the GPU.
                engine.BeginGrams(l);
                foreach (var q in allow.Concat(keepPrompts))
                {
                    var seq = engine.NewSequence();
                    try { engine.Prefill(seq, Ids(q)); }
                    finally { engine.Release(seq); }
                }
                var grams = engine.EndGrams(out long gramRows);
                var gram = grams[GpuEngine.GramMixerOut];
                int k = cond[0].Keys[l].Length;
                var a = new double[(long)k * k];
                var b = new double[k];
                void Add(float[] key, double w)
                {
                    for (int i = 0; i < k; i++)
                    {
                        double ki = w * key[i];
                        if (ki == 0) continue;
                        long row = (long)i * k;
                        for (int j = 0; j < k; j++) a[row + j] += ki * key[j];
                    }
                }
                var s = cond.Select(c => strength * Math.Max(0, refused - c.Along) / layers.Length).ToArray();
                for (int c = 0; c < cond.Count; c++)
                {
                    Add(cond[c].Keys[l], 1);
                    for (int i = 0; i < k; i++) b[i] += s[c] * cond[c].Keys[l][i];
                }
                foreach (var ((_, keys), hw) in held) Add(keys[l], hw);
                if (gram is not null && gramRows > 0)
                {
                    double scale = keepWeight * cond.Count / gramRows;
                    for (long i = 0; i < a.LongLength; i++) a[i] += scale * gram[i];
                }
                double trace = 0;
                for (int i = 0; i < k; i++) trace += a[(long)i * k + i];
                for (int i = 0; i < k; i++) a[(long)i * k + i] += ridge * trace / k + 1e-8;
                var w = DirectionalAblation.SolveSymmetric(a, b, k);

                var m = MixerOut(plan, l);
                var delta = total.TryGetValue(l, out var dl) ? dl : total[l] = new float[(long)d.Hidden * k];
                for (int o = 0; o < d.Hidden; o++)
                {
                    if (r[o] == 0) continue;
                    long row = (long)o * k;
                    for (int j = 0; j < k; j++) delta[row + j] += (float)(r[o] * w[j]);
                }
                double hit = cond.Select((c, i) => s[i] == 0 ? 1 : DirectionalAblation.Dot(Array.ConvertAll(w, x => (float)x), c.Keys[l]) / s[i]).Average();
                double leak = held.Count == 0 ? 0 : held.Average(h => Math.Abs(DirectionalAblation.Dot(Array.ConvertAll(w, x => (float)x), h.Item1.Keys[l])));
                var baseW = weights.Matrix(m, d.Hidden, k).Data;
                double dn = Math.Sqrt(delta.Sum(x => (double)x * x)), wn = Math.Sqrt(baseW.Sum(x => (double)x * x));
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"  layer {l,3}: condition rows get {hit:P0} of their step (mean {s.Average():F3}), held rows {leak:F3}; |dW|/|W| {dn / wn:P2}  ({clock.Elapsed.TotalSeconds:F0}s)"));
            }
        }
        var patch = Current() ?? throw new CliException("nothing was edited");
        var entries = ProtectIfAsked(dir, args, container, store, patch.Entries.ToList());
        WeightPatch.Save(outPath, entries, Path.GetFileName(Path.TrimEndingDirectorySeparator(dir)));
        Console.WriteLine($"saved {outPath} ({refuse.Count} prompts to refuse over {conditions.Count} condition(s), {allow.Count} allowed, {keepPrompts.Count} kept)");
        return ExitOk;
    }

    /// <summary>The output conv's lags along r for a layer (one lag of 1 without a conv).</summary>
    private static double[] ConvLags(LayerPlan layer, WeightLoader weights, float[] r) =>
        layer.MixerOutputConv is { Weight: { } w } conv
            ? DirectionalAblation.ConvLags(weights.Vector(w, conv.Channels * conv.Kernel), conv.Channels, conv.Kernel, r)
            : [1];

    /// <summary>A layer's mixer output projection: the softmax attention's, or the linear attention's.</summary>
    private static OperandRef MixerOut(ComponentOpPlan plan, int layer) =>
        plan.Layers[layer].Attention?.OProj ?? plan.Layers[layer].LinearAttention?.OutProj
        ?? throw new CliException($"layer {layer} has no mixer output projection");
}
