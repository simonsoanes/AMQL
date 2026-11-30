using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// ── distil protect: an edit that cannot move what a keep set uses ────────────
//
// Any weight patch, from any command, is rewritten so that the matrices it edits
// no longer move the inputs a keep set feeds them. For each patched matrix W
// (out × in) the input Gram G_keep = Σ x xᵀ is collected on the GPU over the keep
// prompts (every row, every visit of a looped layer), on the model WITHOUT the
// patch: when each edited matrix leaves its keep inputs alone, the layers after it
// see the keep inputs they saw before, so the whole stack holds. The update ΔW
// is then constrained to the directions G_keep does not use (KeepProtection:
// hard projector or soft ridge filter), and the per-tensor report gives the trade:
// keep damage tr(ΔW G ΔWᵀ) relative to tr(W G Wᵀ), before and after, and with
// --edit the share of the edit's effect on its own prompts that survives.
//
// Only matrices whose input the engine can collect are protected: attention
// output projections everywhere, and on the batched (non-looped) path also the
// attention and linear-attention input projections and the dense FFN's gate, up
// and down. Anything else (an embedding, a norm gain, a conv, a routed expert)
// is named with the reason and kept as it was, or refused with --strict.

internal static partial class Program
{
    /// <summary>How a patched matrix is protected: soft with a ridge, or hard by energy share or floor.</summary>
    private sealed record ProtectSettings(double? Ridge, double? Energy, double? Floor)
    {
        public bool Hard => Ridge is null;

        public string Describe() => Ridge is { } r ? $"soft, ridge {r.ToString("G3", CultureInfo.InvariantCulture)}"
            : Energy is { } e ? $"hard, blocking {e.ToString("P1", CultureInfo.InvariantCulture)} of keep energy"
            : $"hard, blocking eigenvalues from {Floor!.Value.ToString("G3", CultureInfo.InvariantCulture)} of the largest";

        /// <summary>Reads <c>{prefix}ridge</c>, <c>{prefix}energy</c> and <c>{prefix}floor</c>
        /// (at most one); soft with ridge 0.01 when none is given.</summary>
        public static ProtectSettings From(string[] args, string prefix)
        {
            string? r = OptionValue(args, prefix + "ridge"), e = OptionValue(args, prefix + "energy"), f = OptionValue(args, prefix + "floor");
            if (new[] { r, e, f }.Count(x => x is not null) > 1) throw new CliException($"give one of {prefix}ridge, {prefix}energy and {prefix}floor");
            static double Parse(string s, string name, double lo, double hi) =>
                double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && v > lo && v <= hi
                    ? v : throw new CliException($"{name} takes a number in ({lo}, {hi}]");
            if (e is not null) return new(null, Parse(e, prefix + "energy", 0, 1), null);
            if (f is not null) return new(null, null, Parse(f, prefix + "floor", 0, 1));
            return new(r is null ? 0.01 : Parse(r, prefix + "ridge", 0, double.MaxValue), null, null);
        }
    }

    /// <summary>A patched matrix the engine can collect inputs for: its layer and which Gram.</summary>
    private sealed record ProtectTarget(int Layer, int Gram, string Role);

    // distil protect <container> --patch <p> --keep <prompts> --out <p2> [--edit <prompts>]
    //   [--ridge 0.01 | --energy 0.99 | --floor 1e-3] [--strict] [--effort none] [--think]
    private static int DistilProtect(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil protect requires a container directory");
        string patchPath = OptionValue(args, "--patch") ?? throw new CliException("--patch <patch.safetensors> is required");
        string keepPath = OptionValue(args, "--keep") ?? throw new CliException("--keep <prompts> is required (a prompt a line, or {prompt, reply} / distil cases as JSON lines)");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("--out <patch.safetensors> is required");
        var patch = WeightPatch.Load(patchPath);
        string originals = Path.ChangeExtension(patchPath, ".originals.bin");
        if (File.Exists(originals))
        {
            Console.WriteLine($"note: {originals} exists, so this patch has been baked somewhere. protect reads the base weights from the " +
                "container: if it is the baked one, restore it first (bake-patch --restore), or the keep inputs are the edited model's.");
        }
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var entries = ProtectEntries(dir, args, container, store, patch.Entries, keepPath, OptionValue(args, "--edit"), ProtectSettings.From(args, "--"));
        WeightPatch.Save(outPath, entries, patch.Model ?? Path.GetFileName(Path.TrimEndingDirectorySeparator(dir)));
        Console.WriteLine($"saved {outPath}");
        return ExitOk;
    }

    /// <summary>The <c>--protect &lt;prompts&gt;</c> option of the commands that write patches:
    /// the entries protected against those keep prompts, or as they are without it.</summary>
    private static List<WeightPatchEntry> ProtectIfAsked(string dir, string[] args, Vindex3Container container, OperandStore store, List<WeightPatchEntry> entries)
    {
        if (OptionValue(args, "--protect") is not { } keep) return entries;
        Console.WriteLine($"protecting the edit against {keep}");
        return ProtectEntries(dir, args, container, store, entries, keep, OptionValue(args, "--protect-edit"), ProtectSettings.From(args, "--protect-"));
    }

    private static List<WeightPatchEntry> ProtectEntries(string dir, string[] args, Vindex3Container container, OperandStore store,
        IReadOnlyList<WeightPatchEntry> entries, string keepPath, string? editPath, ProtectSettings settings)
    {
        bool strict = HasOption(args, "--strict");
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        var (targets, known) = ProtectTargets(plan);
        var result = entries.ToDictionary(e => e.Key, e => e, StringComparer.Ordinal);
        var unprotected = new List<string>();
        var todo = new List<(WeightPatchEntry Entry, ProtectTarget Target)>();
        foreach (var e in entries)
        {
            if (!targets.TryGetValue(e.Key, out var t))
            {
                unprotected.Add($"{e.Key}: {(known.TryGetValue(e.Key, out var why) ? why : "not a projection of this model's plan")}");
            }
            else if (e.Shape.Length != 2)
            {
                unprotected.Add($"{e.Key}: shaped [{string.Join("x", e.Shape)}], not a matrix");
            }
            else
            {
                todo.Add((e, t));
            }
        }
        void Unprotected()
        {
            foreach (var u in unprotected) Console.WriteLine($"  unprotected  {u}");
            if (strict && unprotected.Count > 0) throw new CliException($"{unprotected.Count} patched tensor(s) cannot be protected (--strict)");
        }
        Unprotected();
        if (todo.Count == 0) throw new CliException("no tensor of the patch can be protected");
        Console.WriteLine($"protection: {settings.Describe()}; {todo.Count} matrices over {todo.Select(x => x.Target.Layer).Distinct().Count()} layers");
        unprotected.Clear();

        var clock = Stopwatch.StartNew();
        var (session, engine, _) = DistilEngine(store, container, args);
        using var _s = session;
        bool thinking = HasOption(args, "--think");
        var variables = EffortVariables(args);
        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var keep = ProtectSequences(keepPath, engine, template, tokenizer, thinking, variables);
        var edit = editPath is null ? null : ProtectSequences(editPath, engine, template, tokenizer, thinking, variables);
        Console.WriteLine($"keep: {keep.Count} sequences, {keep.Sum(s => s.Length)} tokens" +
            (edit is null ? "" : $"; edit: {edit.Count} sequences, {edit.Sum(s => s.Length)} tokens"));

        var weights = new WeightLoader(store);
        double keepBefore = 0, keepAfter = 0, keepScale = 0, editBefore = 0, editAfter = 0;
        foreach (var layer in todo.GroupBy(x => x.Target.Layer).OrderBy(g => g.Key))
        {
            var keepGrams = LayerGrams(engine, layer.Key, keep, out long keepRows);
            var editGrams = edit is null ? null : LayerGrams(engine, layer.Key, edit, out _);
            foreach (var (entry, target) in layer)
            {
                int rows = (int)entry.Shape[0], cols = (int)entry.Shape[1];
                var gk = keepGrams[target.Gram];
                var ge = editGrams?[target.Gram];
                string name = $"layer {layer.Key,3} {target.Role}";
                if (gk is null || (editGrams is not null && ge is null))
                {
                    unprotected.Add($"{entry.Key} ({name}): no row reached its input on this model's path");
                    continue;
                }
                if ((long)cols * cols != gk.LongLength)
                {
                    unprotected.Add($"{entry.Key} ({name}): {cols} inputs wide, but what reaches it is {(int)Math.Sqrt(gk.LongLength)} wide");
                    continue;
                }
                var keepGram = Symmetric(gk, cols);
                var editGram = ge is null ? null : Symmetric(ge, cols);
                var w = weights.Matrix(new OperandRef(entry.ObjectId, entry.TensorName), rows, cols).Data;
                int blocked = 0;
                var delta = settings.Hard
                    ? KeepProtection.Hard(entry.Delta, rows, cols, keepGram, settings.Energy, settings.Floor, out blocked)
                    : KeepProtection.Soft(entry.Delta, rows, cols, keepGram, settings.Ridge!.Value);
                var report = ProtectionReport.Of(w, entry.Delta, delta, rows, cols, keepGram, editGram);
                keepBefore += report.KeepBefore;
                keepAfter += report.KeepAfter;
                keepScale += report.KeepScale;
                editBefore += report.EditBefore ?? 0;
                editAfter += report.EditAfter ?? 0;
                double size = Math.Sqrt(delta.Sum(x => (double)x * x) / Math.Max(1e-300, entry.Delta.Sum(x => (double)x * x)));
                string kept = report.EditSurvives is { } s ? $"; edit kept {s:P1}" : "";
                string block = settings.Hard ? $"; {blocked} of {cols} directions blocked" : "";
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"  {name,-28} keep damage {report.RelativeBefore:E2} -> {report.RelativeAfter:E2}{kept}; |dW'|/|dW| {size:P1}{block}  ({clock.Elapsed.TotalSeconds:F0}s)"));
                result[entry.Key] = entry with { Delta = delta };
            }
            Console.WriteLine($"  layer {layer.Key}: {keepRows} keep rows");
        }
        Unprotected();
        string total = keepScale > 0 ? $"keep damage {keepBefore / keepScale:E2} -> {keepAfter / keepScale:E2} of what W passes on the keep inputs" : "no keep energy";
        string totalEdit = editPath is null ? "" : $"; edit kept {(editBefore > 0 ? editAfter / editBefore : double.NaN):P1} of its effect on the edit prompts";
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"over the protected matrices: {total}{totalEdit}"));
        return entries.Select(e => result[e.Key]).ToList();
    }

    /// <summary>One layer's input Grams over a set of sequences (indexed by <see cref="GpuEngine.GramMixerIn"/>
    /// and the rest), and how many rows they sum.</summary>
    private static float[]?[] LayerGrams(GpuEngine engine, int layer, List<int[]> sequences, out long rows)
    {
        engine.BeginGrams(layer);
        foreach (var ids in sequences)
        {
            var seq = engine.NewSequence();
            try
            {
                // Calibration needs chunks of more than 8 rows (shorter ones fuse the norm into the
                // projection): pieces of at most a chunk, the last two shared out when the tail is short.
                for (int at = 0; at < ids.Length;)
                {
                    int left = ids.Length - at;
                    int take = left <= GpuEngine.ChunkRows ? left : left - GpuEngine.ChunkRows <= 8 ? left / 2 : GpuEngine.ChunkRows;
                    engine.Prefill(seq, ids.AsSpan(at, take));
                    at += take;
                }
            }
            finally
            {
                engine.Release(seq);
            }
        }
        return engine.EndGrams(out rows);
    }

    private static double[] Symmetric(float[] g, int k)
    {
        var s = new double[(long)k * k];
        for (int i = 0; i < k; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double v = 0.5 * ((double)g[(long)i * k + j] + g[(long)j * k + i]);
                s[(long)i * k + j] = v;
                s[(long)j * k + i] = v;
            }
        }
        return s;
    }

    /// <summary>
    /// The token sequences a keep or edit file stands for. A plain file is a prompt a line. JSON
    /// lines are {prompt, reply} (as <c>distil copy</c> reads: the prompt, an empty reasoning block
    /// where the model opens one, then the reply), {q, ids} (cases from <c>distil answers</c>:
    /// the question and its completion), or {prompt} alone.
    /// </summary>
    private static List<int[]> ProtectSequences(string path, GpuEngine engine, ChatTemplate template, Amql.Hf.HfTokenizer tokenizer,
        bool thinking, Dictionary<string, JsonElement>? variables)
    {
        var lines = File.ReadAllLines(path).Select(l => l.Trim()).Where(l => l.Length > 0 && !l.StartsWith('#')).ToList();
        var sequences = new List<int[]>();
        int skipped = 0;
        foreach (var line in lines)
        {
            int[] ids;
            if (!line.StartsWith('{'))
            {
                ids = PromptIds(template, tokenizer, [], line, thinking, variables);
            }
            else
            {
                using var doc = JsonDocument.Parse(line);
                var root = doc.RootElement;
                if (root.TryGetProperty("q", out var q) && root.TryGetProperty("ids", out var completion))
                {
                    ids = [.. PromptIds(template, tokenizer, [], q.GetString()!, thinking, variables), .. completion.EnumerateArray().Select(x => x.GetInt32())];
                }
                else if (root.TryGetProperty("prompt", out var p))
                {
                    var prompt = PromptIds(template, tokenizer, [], p.GetString()!, thinking, variables);
                    if (root.TryGetProperty("reply", out var reply))
                    {
                        var seq = engine.NewSequence();
                        List<int> lead;
                        try
                        {
                            lead = ReplyLead(template, tokenizer, engine.Prefill(seq, prompt), p.GetString()!, thinking, variables);
                        }
                        finally
                        {
                            engine.Release(seq);
                        }
                        ids = [.. prompt, .. lead, .. tokenizer.EncodeToIds(reply.GetString()!)];
                    }
                    else
                    {
                        ids = prompt;
                    }
                }
                else
                {
                    throw new CliException($"{path}: a JSON line needs prompt (and reply) or q and ids: {OneLine(line, 120)}");
                }
            }
            if (ids.Length <= 8)
            {
                skipped++;
                continue;
            }
            sequences.Add(ids);
        }
        if (skipped > 0) Console.WriteLine($"{path}: {skipped} sequence(s) of 8 tokens or fewer left out (calibration reads chunks of more)");
        if (sequences.Count == 0) throw new CliException($"{path} holds no sequence to collect inputs over");
        return sequences;
    }

    /// <summary>
    /// The patched tensors this command can protect, by key, with the Gram that holds their inputs;
    /// and, for the plan's other tensors, why not. Only what the engine's calibration collects
    /// counts: the output projection's input on every path, and on the batched path the mixer's and
    /// the dense FFN's inputs too.
    /// </summary>
    private static (Dictionary<string, ProtectTarget> Targets, Dictionary<string, string> Unsupported) ProtectTargets(ComponentOpPlan plan)
    {
        var targets = new Dictionary<string, ProtectTarget>(StringComparer.Ordinal);
        var why = new Dictionary<string, string>(StringComparer.Ordinal);
        static string Key(OperandRef r) => r.ObjectId + "/" + r.TensorName;
        void No(OperandRef? r, string reason)
        {
            if (r is not null) why.TryAdd(Key(r), reason);
        }
        void NoNorm(NormOp? n) => No(n?.Weight, "a norm gain, not a linear map of an input");
        const string LoopedIn = "only the output projection's inputs are collected on the looped (per-visit) path";
        bool byVisit = plan.RunsByVisit;
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            var L = plan.Layers[l];
            void Yes(OperandRef r, int gram, string role) => targets[Key(r)] = new ProtectTarget(l, gram, role);
            void In(OperandRef r, string role)
            {
                if (byVisit) No(r, LoopedIn);
                else Yes(r, GpuEngine.GramMixerIn, role);
            }
            if (L.Attention is { } a)
            {
                Yes(a.OProj, GpuEngine.GramMixerOut, "attention out");
                foreach (var (r, role) in new[] { (a.QProj, "attention q"), (a.KProj, "attention k"), (a.VProj, "attention v") })
                {
                    if (a.SeparateInputs) No(r, "q, k and v read separate inputs, which are not collected");
                    else In(r, role);
                }
                No(a.HeadGate, "a gate projection: its inputs are not collected");
                No(a.OutputGateProjection, "a gate projection: its inputs are not collected");
                NoNorm(a.QNorm);
                NoNorm(a.KNorm);
                No(a.QBias, "a bias: it does not multiply an input");
                No(a.KBias, "a bias: it does not multiply an input");
                No(a.VBias, "a bias: it does not multiply an input");
                No(a.OBias, "a bias: it does not multiply an input");
            }
            if (L.LinearAttention is { } la)
            {
                Yes(la.OutProj, GpuEngine.GramMixerOut, "linear attention out");
                In(la.InProjQkv, "linear attention qkv");
                In(la.InProjZ, "linear attention z");
                In(la.InProjA, "linear attention a");
                In(la.InProjB, "linear attention b");
                No(la.Conv1d, "a conv: its inputs are a window of rows, not collected");
                No(la.ALog, "a per-head constant, not a linear map of an input");
                No(la.DtBias, "a per-head constant, not a linear map of an input");
                No(la.NormWeight, "a norm gain, not a linear map of an input");
            }
            if (L.Conv is { } c)
            {
                No(c.InProj, "a short-convolution mixer: its inputs are not collected");
                No(c.OutProj, "a short-convolution mixer: its inputs are not collected");
                No(c.ConvWeight, "a conv: its inputs are a window of rows, not collected");
            }
            foreach (var n in new[] { L.PreAttentionNorm, L.PostAttentionNorm, L.PreFfnNorm, L.PostFfnNorm, L.QInputNorm, L.KInputNorm, L.VInputNorm })
            {
                NoNorm(n);
            }
            No(L.MixerOutputConv?.Weight, "a residual conv: its inputs are a window of rows, not collected");
            No(L.FfnOutputConv?.Weight, "a residual conv: its inputs are a window of rows, not collected");
            var dense = L.Ffn?.Dense ?? L.Ffn?.Routed?.Hybrid?.Dense;
            if (dense is not null)
            {
                foreach (var (r, gram, role) in new[] { (dense.Up, GpuEngine.GramFfnIn, "ffn up"), (dense.Gate, GpuEngine.GramFfnIn, "ffn gate"), (dense.Down, GpuEngine.GramDownIn, "ffn down") })
                {
                    if (r is null) continue;
                    if (byVisit) No(r, LoopedIn);
                    else Yes(r, gram, role);
                }
            }
            if (L.Ffn?.Routed is { } routed)
            {
                const string Experts = "a routed expert, shared expert or router: per-expert inputs are not collected here";
                No(routed.Router, Experts);
                if (routed.SharedExpert is { } shared)
                {
                    No(shared.Up, Experts);
                    No(shared.Gate, Experts);
                    No(shared.Down, Experts);
                }
                if (routed.Packed is { } packed)
                {
                    No(packed.GateUp.Elements, Experts);
                    No(packed.Down.Elements, Experts);
                }
            }
        }
        No(plan.Embedding?.Table, "an embedding table: a lookup, not a linear map of an input");
        if (plan.Output is { ReusesEmbedding: false } output) No(output.Projection, "the output head: its input is not collected");
        NoNorm(plan.FinalNorm);
        return (targets, why);
    }
}
