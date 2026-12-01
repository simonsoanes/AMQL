using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// ── distil fact: closed-form knowledge edits ────────────────────────────────
//
// The maths and the rounds are in FactEdit.cs; this file turns facts into token
// sequences and runs them on the GPU engine (GpuFactModel, the IFactModel seam).
//
// The edited matrix is the mixer's output projection, as in distil refuse and fit:
// it is the one matrix whose input the engine hands out per row on every path
// (MixerInputTap) and whose Gram it collects on every path (GramMixerOut), looped
// models included. The FFN's down projection, where ROME and MEMIT write, has a
// Gram on the batched path only and no per-row tap.

internal static partial class Program
{
    // distil fact <container> --facts <facts.jsonl> --out <patch> [--general <prompts>] [--layers a-b]
    //   [--rounds 3] [--strength 1] [--general-weight 1] [--neighbour-weight 1] [--ridge 0.01]
    //   [--target-rows all|first] [--no-control] [--raw] [--effort none] [--think] [--protect <keep>]
    private static int DistilFact(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil fact requires a container directory");
        string factsPath = OptionValue(args, "--facts") ?? throw new CliException("--facts <facts.jsonl> is required");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("--out <patch.safetensors> is required");
        List<FactSpec> facts;
        try
        {
            facts = FactSpec.Load(factsPath);
        }
        catch (Exception e) when (e is FormatException or JsonException)
        {
            throw new CliException(e.Message);
        }
        if (facts.Count == 0) throw new CliException($"{factsPath} holds no fact");
        var options = new FactEditOptions(
            Rounds: IntOption(args, "--rounds", 3),
            Strength: DoubleOption(args, "--strength", 1),
            GeneralWeight: DoubleOption(args, "--general-weight", 1),
            NeighbourWeight: DoubleOption(args, "--neighbour-weight", 1),
            Ridge: DoubleOption(args, "--ridge", 0.01));
        string targetRows = OptionValue(args, "--target-rows") ?? "all";
        if (targetRows is not ("all" or "first")) throw new CliException("--target-rows takes all or first");
        bool raw = HasOption(args, "--raw"), thinking = HasOption(args, "--think");
        bool control = !HasOption(args, "--no-control") && facts.Count > 1;
        var variables = EffortVariables(args);
        var tokenizer = Tokenizer(dir);
        var template = raw ? null : ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template (--raw for plain text)");
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        int d = plan.Output?.HiddenSize ?? throw new CliException("the model has no output head");
        var weights = new WeightLoader(store);

        var (layers, valueVisit, visitLayer, scales) = MixerEditLayers(args, plan, store, weights, d,
            facts.Any(f => f.Subject is not null) ? plan.Schedule.Count / 2 : null);

        using var model = new GpuFactModel(store, container, args, plan, layers, d, valueVisit, visitLayer, scales);
        var clock = Stopwatch.StartNew();

        // Token sequences.
        int[] Encode(string s) => tokenizer.EncodeToIds(s).ToArray();
        List<ChatMessage> TeacherPrefix(FactSpec f) => f.Teacher is { } t
            ? [new ChatMessage("system", t)]
            : [new ChatMessage("user", f.Prompt), new ChatMessage("assistant", f.Target)];
        int[] PromptOf(IEnumerable<ChatMessage> prefix, string prompt) =>
            template is null ? Encode(prompt) : PromptIds(template, tokenizer, prefix, prompt, thinking, variables);
        int[] Lead(int[] promptIds, string prompt) => template is null ? []
            : ReplyLead(template, tokenizer, model.Read(promptIds, [promptIds.Length - 1], FactRead.Logits)[0].Logits, prompt, thinking, variables).ToArray();
        int SubjectRow(int[] promptIds, string prompt, string subject)
        {
            string text = template is null ? prompt : template.Apply([new ChatMessage("user", prompt)], thinking, null, variables);
            int at = text.LastIndexOf(prompt, StringComparison.Ordinal);
            if (at < 0) throw new CliException($"the chat template changed the prompt, so the subject cannot be found in it: {prompt}");
            int end = at + prompt.LastIndexOf(subject, StringComparison.Ordinal) + subject.Length;
            return FactAlign.KeyRow(promptIds, Encode(text[..end]));
        }
        int[] Rows(int from, int count) => Enumerable.Range(from, count).ToArray();
        (FactProbe Probe, int PromptLength) Probe(string prompt, string? target)
        {
            var p = PromptOf([], prompt);
            var lead = Lead(p, prompt);
            int start = p.Length + lead.Length - 1;
            if (target is null) return (new FactProbe([.. p, .. lead], [start], []), p.Length);
            var t = Encode(target);
            if (t.Length == 0) throw new CliException($"the target \"{target}\" encodes to no token");
            return (new FactProbe([.. p, .. lead, .. t], Rows(start, t.Length), t), p.Length);
        }

        var cases = new List<FactCase>();
        for (int i = 0; i < facts.Count; i++)
        {
            var f = facts[i];
            var (probe, promptLength) = Probe(f.Prompt, f.Target);
            var editRows = f.Subject is { } subj ? [SubjectRow(probe.Ids[..promptLength], f.Prompt, subj)]
                : targetRows == "first" ? [probe.Rows[0]] : probe.Rows;
            var lead = probe.Ids[promptLength..(probe.Rows[0] + 1)];
            var target = probe.Tokens;
            int[] Beside(FactSpec stated) => [.. PromptOf(TeacherPrefix(stated), f.Prompt), .. lead, .. target];
            var teacherIds = Beside(f);
            int from = Math.Min(editRows.Min(), probe.Rows.Min());
            if (FactAlign.Offset(probe.Ids, teacherIds, from) is not { } off)
            {
                Console.WriteLine($"fact {i + 1} ({f.Name}): the teacher sequence does not end with the prompt's own tokens from row {from}; left out");
                continue;
            }
            int[]? controlIds = null, controlRows = null;
            if (control)
            {
                var other = Beside(facts[(i + 1) % facts.Count]);
                if (FactAlign.Offset(probe.Ids, other, from) is { } coff)
                {
                    controlIds = other;
                    controlRows = editRows.Select(r => r + coff).ToArray();
                }
                else
                {
                    Console.WriteLine($"fact {i + 1}: the control sequence does not line up with the prompt; its value is teacher minus student");
                }
            }
            var paraphrases = f.Paraphrases.Select(p => Probe(p, f.Target).Probe).ToList();
            var neighbours = new List<FactNeighbour>();
            foreach (var n in f.Neighbours)
            {
                var (np, nLength) = Probe(n.Prompt, n.Target);
                int[] nEdit = n.Subject is { } ns ? [SubjectRow(np.Ids[..nLength], n.Prompt, ns)]
                    : targetRows == "first" ? [np.Rows[0]] : np.Rows;
                neighbours.Add(new FactNeighbour(np, nEdit));
            }
            cases.Add(new FactCase(f.Name, probe, editRows, teacherIds, editRows.Select(r => r + off).ToArray(),
                probe.Rows.Select(r => r + off).ToArray(), controlIds, controlRows, paraphrases, neighbours));
        }
        if (cases.Count == 0) throw new CliException("no fact could be set up");
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{cases.Count} facts, {cases.Sum(c => c.EditRows.Length)} edit rows, {cases.Sum(c => c.Paraphrases.Count)} paraphrases, " +
            $"{cases.Sum(c => c.Neighbours.Count)} neighbours; value = teacher {(control ? "minus control" : "minus student")}"));

        if (OptionValue(args, "--general") is { } generalPath)
        {
            model.General = template is null
                ? Lines(generalPath).Select(Encode).Where(s => s.Length > 8).ToList()
                : ProtectSequences(generalPath, model.Engine, template, tokenizer, thinking, variables);
            Console.WriteLine($"ordinary text: {model.General.Count} sequences, {model.General.Sum(s => s.Length)} tokens from {generalPath}");
        }
        else
        {
            Console.WriteLine("no --general prompts: only the ridge and the neighbours hold other inputs in place");
        }

        var result = FactEditor.Run(model, cases, options, line => Console.WriteLine(
            string.Create(CultureInfo.InvariantCulture, $"{line}  ({clock.Elapsed.TotalSeconds:F0}s)")));
        for (int c = 0; c < cases.Count; c++)
        {
            if (result.TeacherFirstProb[c] < 0.5)
            {
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"note: the teacher gives fact {c + 1}'s first target token only p {result.TeacherFirstProb[c]:F3}, so its value may not carry the fact (give it a \"teacher\" statement)"));
            }
        }
        bool protect = OptionValue(args, "--protect") is not null;
        if (protect) Console.WriteLine("per fact, the edit as solved, before protection (measured again under the protected patch below):");
        foreach (var line in FactEditor.Report(cases, result)) Console.WriteLine(line);
        if (result.Deltas.Count == 0) throw new CliException("nothing was edited");

        var entries = new List<WeightPatchEntry>();
        foreach (int l in layers)
        {
            if (!result.Deltas.TryGetValue(l, out var delta)) continue;
            var m = MixerOut(plan, l);
            int k = model.KeyWidth(l);
            var w = weights.Matrix(m, d, k).Data;
            double dn = Math.Sqrt(delta.Sum(x => (double)x * x)), wn = Math.Sqrt(w.Sum(x => (double)x * x));
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  layer {l,3}: |dW|/|W| {dn / wn:P3}"));
            entries.Add(new WeightPatchEntry(m.ObjectId, m.TensorName, store.Resolve(m).Shape, delta));
        }
        entries = ProtectIfAsked(dir, args, container, store, entries);
        if (protect)
        {
            // Protection rewrites the deltas, so the facts and neighbours are read again under what is written.
            var byKey = entries.ToDictionary(e => e.Key, StringComparer.Ordinal);
            var written = new Dictionary<int, float[]>();
            foreach (int l in result.Deltas.Keys)
            {
                var m = MixerOut(plan, l);
                written[l] = byKey.TryGetValue(m.ObjectId + "/" + m.TensorName, out var e) ? e.Delta : result.Deltas[l];
            }
            model.SetPatch(written);
            var (protectedState, _, _) = FactEditor.Measure(model, cases);
            Console.WriteLine($"under the protected patch: {FactEditor.Counts(protectedState, result.Before)}");
            Console.WriteLine("per fact, the protected patch as written:");
            foreach (var line in FactEditor.Report(cases, result with { Deltas = written, After = protectedState })) Console.WriteLine(line);
        }
        WeightPatch.Save(outPath, entries, Path.GetFileName(Path.TrimEndingDirectorySeparator(dir)));
        Console.WriteLine($"saved {outPath} ({cases.Count} facts; round {result.KeptRound} of {result.Solves} solved kept)");
        return ExitOk;
    }

    /// <summary>
    /// The layers whose mixer output projection an edit writes, and the visit after which values
    /// are read: --layers, or the six nearest that visit that can be edited. Each layer left out
    /// is named with the reason. <paramref name="valueAtEnd"/> reads values after the last visit
    /// whatever the layers.
    /// </summary>
    private static (int[] Layers, int ValueVisit, Dictionary<int, int> VisitLayer, Dictionary<int, double[]?> Scales) MixerEditLayers(
        string[] args, ComponentOpPlan plan, OperandStore store, WeightLoader weights, int d, int? subjectVisit, bool valueAtEnd = false)
    {
        var schedule = plan.Schedule;
        // Which layers, and the value visit: the residual after it is where values are read.
        var chosen = OptionValue(args, "--layers") is { } ls ? ParseLayers(ls, plan.Layers.Count) : null;
        int valueVisit;
        if (valueAtEnd)
        {
            valueVisit = schedule.Count - 1;
        }
        else if (chosen is not null)
        {
            int top = chosen.Max();
            valueVisit = Enumerable.Range(0, schedule.Count).Last(v => schedule[v].Layer == top);
        }
        else if (subjectVisit is { } middle)
        {
            // A subject's row reaches the answer only through later layers, so its value is read
            // part way up (MEMIT edits early-middle layers); a guess, not a measured default.
            valueVisit = middle;
            Console.WriteLine("facts with a subject: editing up to the middle of the stack (set --layers to choose)");
        }
        else
        {
            valueVisit = schedule.Count - 1;
        }
        var reach = DirectionalAblation.ReachingVisits(schedule, l => plan.Layers[l].OpensBlock, plan.DepthLoop, valueVisit);
        var reachLayers = reach.Select(v => schedule[v].Layer).Distinct().ToList();   // nearest first
        var scales = new Dictionary<int, double[]?>();
        string? Unfit(int l)
        {
            var L = plan.Layers[l];
            if (L.Attention is null && L.LinearAttention is null) return "it has no softmax or linear attention output projection";
            if (L.PostAttentionNorm is not null) return "a post norm follows the mixer and would renormalise the change";
            if (L.MixerHyperConnection is not null) return "a gated residual follows the mixer";
            if (L.MixerOutputConv is { Weight: null }) return "its mixer's output conv has input-dependent taps";
            if (!reachLayers.Contains(l)) return $"no visit of it reaches the value visit {valueVisit} along the residual";
            var shape = store.Resolve(MixerOut(plan, l)).Shape;
            if (shape.Length != 2 || shape[0] != d) return $"its output projection is [{string.Join("x", shape)}], not {d} rows";
            if (L.MixerOutputConv is { Weight: { } cw } conv)
            {
                if (conv.Channels != d) return $"its output conv has {conv.Channels} channels, not {d}";
                // Lag 0 of the conv passes (1 + w[c, K-1])/sqrt(K+1) of channel c straight through; the
                // edit is divided by it, and what the other lags carry is left to the next round.
                var w = weights.Vector(cw, conv.Channels * conv.Kernel);
                double norm = 1 / Math.Sqrt(conv.Kernel + 1);
                var s = new double[d];
                for (int c = 0; c < d; c++)
                {
                    double pass = norm * (1 + w[c * conv.Kernel + conv.Kernel - 1]);
                    if (Math.Abs(pass) < 0.05) return $"its output conv passes only {pass:F3} of channel {c} straight through";
                    s[c] = 1 / pass;
                }
                scales[l] = s;
            }
            else
            {
                scales[l] = null;
            }
            return null;
        }
        int[] layers;
        if (chosen is not null)
        {
            var ok = new List<int>();
            foreach (int l in chosen)
            {
                if (Unfit(l) is { } why) Console.WriteLine($"layer {l}: {why}; left alone");
                else ok.Add(l);
            }
            layers = ok.ToArray();
        }
        else
        {
            var ok = new List<int>();
            foreach (int l in reachLayers)
            {
                if (ok.Count == 6) break;
                if (Unfit(l) is { } why) Console.WriteLine($"layer {l}: {why}; passed over");
                else ok.Add(l);
            }
            layers = ok.OrderBy(l => l).ToArray();
        }
        if (layers.Length == 0) throw new CliException("no layer to edit");
        var visitLayer = reach.Where(v => layers.Contains(schedule[v].Layer)).ToDictionary(v => v, v => schedule[v].Layer);
        string where = plan.RunsByVisit ? $"visit {valueVisit} (layer {schedule[valueVisit].Layer})" : $"layer {valueVisit}";
        Console.WriteLine($"editing the mixer output projection of layers {string.Join(",", layers)}; values read after {where}");
        foreach (int l in layers)
        {
            var vs = visitLayer.Where(x => x.Value == l).Select(x => x.Key).OrderBy(v => v).ToList();
            string conv = scales[l] is { } s ? string.Create(CultureInfo.InvariantCulture,
                $"; output conv: lag 0 only (passes {1 / s.Max():F2}..{1 / s.Min():F2}), the other lags left to the next round") : "";
            if (plan.RunsByVisit || conv.Length > 0) Console.WriteLine($"  layer {l}: visits {string.Join(",", vs)}{conv}");
        }
        return (layers, valueVisit, visitLayer, scales);
    }

    /// <summary>The fact edit's model on the GPU engine: a session per patch, keys from
    /// <see cref="GpuEngine.MixerInputTap"/>, the value visit's residual from
    /// <see cref="GpuEngine.ResidualTap"/>, Grams of ordinary text from calibration.</summary>
    internal sealed class GpuFactModel : IFactModel, IDisposable
    {
        private readonly OperandStore _store;
        private readonly Vindex3Container _container;
        private readonly string[] _args;
        private readonly ComponentOpPlan _plan;
        private readonly int _valueVisit;
        private readonly IReadOnlyDictionary<int, int> _visitLayer;
        private readonly IReadOnlyDictionary<int, double[]?> _scales;
        private readonly Dictionary<int, (double[] Gram, long Rows)?> _grams = [];
        private DecodeSession _session;
        private GpuEngine _engine;

        public GpuFactModel(OperandStore store, Vindex3Container container, string[] args, ComponentOpPlan plan, int[] layers, int d,
            int valueVisit, IReadOnlyDictionary<int, int> visitLayer, IReadOnlyDictionary<int, double[]?> scales)
        {
            (_store, _container, _args, _plan, Layers, OutputWidth, _valueVisit, _visitLayer, _scales) =
                (store, container, args, plan, layers, d, valueVisit, visitLayer, scales);
            (_session, _engine, _) = DistilEngine(store, container, args);
        }

        public IReadOnlyList<int> Layers { get; }

        public int OutputWidth { get; }

        public GpuEngine Engine => _engine;

        /// <summary>Ordinary text to collect each layer's input Gram over (null: none).</summary>
        public List<int[]>? General { get; set; }

        public int KeyWidth(int layer) => (int)_store.Resolve(MixerOut(_plan, layer)).Shape[^1];

        public double[]? OutputScale(int layer) => _scales[layer];

        public void SetPatch(IReadOnlyDictionary<int, float[]> deltas)
        {
            var entries = deltas.Select(x =>
            {
                var m = MixerOut(_plan, x.Key);
                return new WeightPatchEntry(m.ObjectId, m.TensorName, _store.Resolve(m).Shape, x.Value);
            }).ToList();
            _session.Dispose();
            (_session, _engine, _) = DistilEngine(_store, _container, _args, entries.Count == 0 ? null : WeightPatch.FromEntries(entries));
        }

        public IReadOnlyList<FactRowReading> Read(int[] ids, IReadOnlyList<int> rows, FactRead what)
        {
            var result = new List<FactRowReading>(rows.Count);
            var chunk = new Dictionary<int, float[]>();   // visit → its key at the segment's last row
            float[]? residual = null;
            bool keys = what.HasFlag(FactRead.Keys);
            if (keys)
            {
                _engine.MixerInputRows = 1;
                _engine.MixerInputTap = (v, row) => { if (_visitLayer.ContainsKey(v)) chunk[v] = row; };
            }
            if (what.HasFlag(FactRead.Residual))
            {
                _engine.ResidualTap = (i, row) => { if (i == _valueVisit) residual = row; };
            }
            var seq = _engine.NewSequence();
            try
            {
                int at = 0;
                foreach (int row in rows)
                {
                    if (row < at || row >= ids.Length) throw new ArgumentException($"row {row} is out of order or past the sequence's {ids.Length} tokens");
                    chunk.Clear();
                    residual = null;
                    // Each segment ends at a wanted row, so the taps' last row is that row.
                    var logits = _engine.Prefill(seq, ids.AsSpan(at, row + 1 - at));
                    at = row + 1;
                    var byLayer = new Dictionary<int, float[]>();
                    foreach (var (v, key) in chunk)
                    {
                        int l = _visitLayer[v];
                        if (!byLayer.TryGetValue(l, out var sum)) byLayer[l] = sum = new float[key.Length];
                        for (int i = 0; i < key.Length; i++) sum[i] += key[i];
                    }
                    if (keys && Layers.FirstOrDefault(l => !byLayer.ContainsKey(l), -1) is int missing and >= 0)
                    {
                        throw new CliException($"layer {missing}'s output projection input was not tapped on this model's path");
                    }
                    if (what.HasFlag(FactRead.Residual) && residual is null) throw new CliException($"the residual after visit {_valueVisit} was not tapped");
                    result.Add(new FactRowReading(byLayer, residual, logits));
                }
            }
            finally
            {
                _engine.MixerInputTap = null;
                _engine.ResidualTap = null;
                _engine.Release(seq);
            }
            return result;
        }

        public (double[] Gram, long Rows)? GeneralGram(int layer)
        {
            if (General is null) return null;
            if (_grams.TryGetValue(layer, out var cached)) return cached;
            var g = LayerGrams(_engine, layer, General, out long rows)[GpuEngine.GramMixerOut];
            int k = KeyWidth(layer);
            (double[] Gram, long Rows)? result = g is null || rows == 0 || g.LongLength != (long)k * k ? null : (Symmetric(g, k), rows);
            if (result is null) Console.WriteLine($"layer {layer}: no ordinary-text row reached its output projection; held by the ridge alone");
            return _grams[layer] = result;
        }

        public void Dispose() => _session.Dispose();
    }
}
