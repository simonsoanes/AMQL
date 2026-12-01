using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

using Amql.Entail;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Reasoning;
using Amql.Vindex3;

namespace Amql.Cli;

// An Entail program as the teacher of the model it runs beside (see OracleEdit.cs).
//
//   entail oracle <container> --adapter <dirs> --out traces.jsonl
//       the model answers beside the program; every token the program decided is recorded
//       with what the model would have written
//   distil oracle <container> --traces traces.jsonl --out patch.safetensors
//       a closed-form edit after which the model makes those decisions alone
//   entail bench <container> --patch patch.safetensors            (no --adapter)
//       what the model now does by itself
internal static partial class Program
{
    private static int EntailOracle(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException("entail oracle requires a container directory");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("--out <traces.jsonl> is required");
        string tokenizerDir = ResolveTokenizerDir(containerDir, args);
        var tokenizer = Tokenizer(tokenizerDir);
        var stop = ResolveStopTokens(tokenizerDir, tokenizer);
        var template = ChatTemplate.Load(tokenizerDir);
        bool think = !args.Contains("--no-think");
        int maxTokens = IntOption(args, "--max-tokens", think ? 2048 : 512);
        var cases = OptionValue(args, "--prompts") is { } promptsPath
            ? Lines(promptsPath).Select(p => new Problem("prompts", p, 0)).ToList()
            : BenchCases(args);
        cases = cases.Take(IntOption(args, "--limit", cases.Count)).ToList();
        if (cases.Count == 0) throw new CliException("no prompt to answer");

        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var adapters = OpenAdapters(args, tokenizerDir);
        if (adapters.Count == 0) throw new CliException("entail oracle needs the program: --adapter <dir>[,<dir>…]");
        var patch = OptionValue(args, "--patch") is { } pp ? WeightPatch.Load(pp) : null;
        var partner = new DecodeSession(Planner.Plan(container, OptionValue(args, "--component") ?? "target", store), store, patch,
            EntailWorkingSet(args, container));
        var session = new SideBySideSession(partner, adapters) { PriorPrompt = ChatPriorFor(tokenizer) };

        var clock = Stopwatch.StartNew();
        int said = 0, narrowed = 0, agreed = 0, withActs = 0;
        long tokens = 0;
        var byToken = new Dictionary<int, int>();
        using (var writer = new StreamWriter(outPath, append: HasOption(args, "--append")))
        {
            for (int n = 0; n < cases.Count; n++)
            {
                var problem = cases[n];
                bool thinking = problem.Think ?? think;
                string rendered = problem.Raw ? problem.Prompt : EntailPrompt(problem.Prompt, template, chat: true, thinking);
                var ids = tokenizer.EncodeToIds(rendered).ToList();
                int from = ids.Count;
                session.Reset();
                session.Prefill(ids.ToArray());
                var acts = new JsonArray();
                for (int i = 0; i < (problem.MaxTokens ?? maxTokens); i++)
                {
                    var row = session.Logits.Row(0);
                    var (next, source) = session.Choose();
                    if (stop.Contains(next)) break;
                    if (source != EntailTokenSource.Partner)
                    {
                        int own = 0;
                        for (int v = 1; v < row.Length; v++)
                        {
                            if (row[v] > row[own]) own = v;
                        }
                        if (own == next)
                        {
                            agreed++;   // the program asked for what the model was about to write
                        }
                        else
                        {
                            // At row ids.Count - 1 the model reads everything so far and predicts this token.
                            acts.Add(new JsonObject
                            {
                                ["row"] = ids.Count - 1, ["token"] = next, ["own"] = own,
                                ["source"] = source == EntailTokenSource.Entail ? "said" : "narrowed",
                            });
                            said += source == EntailTokenSource.Entail ? 1 : 0;
                            narrowed += source == EntailTokenSource.Narrowed ? 1 : 0;
                            byToken[next] = byToken.GetValueOrDefault(next) + 1;
                        }
                    }
                    ids.Add(next);
                    session.Step(next);
                }
                tokens += ids.Count - from;
                withActs += acts.Count > 0 ? 1 : 0;
                writer.WriteLine(new JsonObject
                {
                    ["from"] = from,
                    ["ids"] = new JsonArray(ids.Select(t => (JsonNode?)t).ToArray()),
                    ["acts"] = acts,
                    ["prompt"] = problem.Prompt,
                }.ToJsonString());
                Console.Error.Write($"\r{n + 1}/{cases.Count} replies, {said + narrowed} decisions");
            }
        }
        Console.Error.WriteLine();
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{cases.Count} replies, {tokens} tokens, {clock.Elapsed.TotalSeconds:F0}s: the program decided {said + narrowed} tokens against the model " +
            $"({said} said, {narrowed} by ruling the model's choice out) in {withActs} replies; {agreed} more it asked for were the model's own choice"));
        foreach (var (token, count) in byToken.OrderByDescending(x => x.Value).Take(8))
        {
            Console.WriteLine($"  {count,5} × {JsonSerializer.Serialize(tokenizer.DecodeText(new List<int> { token }, skipSpecialTokens: false))}");
        }
        Console.WriteLine($"wrote {outPath}");
        if (said + narrowed == 0) Console.WriteLine("The program decided nothing against the model on these prompts: there is nothing to teach from them.");
        CliProgress.Result(new { replies = cases.Count, tokens, said, narrowed, agreed, replies_with_decisions = withActs });
        return ExitOk;
    }

    private static List<(int[] Ids, int From, List<OracleAct> Acts)> LoadOracleTraces(string path)
    {
        var traces = new List<(int[], int, List<OracleAct>)>();
        int line = 0;
        foreach (string text in File.ReadLines(path))
        {
            line++;
            if (text.Trim().Length == 0) continue;
            try
            {
                var o = JsonNode.Parse(text)!.AsObject();
                int[] ids = o["ids"]!.AsArray().Select(v => v!.GetValue<int>()).ToArray();
                int from = o["from"]!.GetValue<int>();
                var acts = o["acts"]!.AsArray().Select(a => new OracleAct(a!["row"]!.GetValue<int>(), a["token"]!.GetValue<int>(), a["own"]!.GetValue<int>())).ToList();
                if (from < 1 || from > ids.Length) throw new FormatException($"from {from} is outside the {ids.Length} tokens");
                foreach (var a in acts)
                {
                    if (a.Row < from - 1 || a.Row + 1 >= ids.Length || ids[a.Row + 1] != a.Token)
                    {
                        throw new FormatException($"the decision at row {a.Row} is not followed by its token in ids");
                    }
                }
                traces.Add((ids, from, acts));
            }
            catch (Exception e) when (e is JsonException or FormatException or NullReferenceException or InvalidOperationException)
            {
                throw new CliException($"{path} line {line}: {e.Message}");
            }
        }
        return traces;
    }

    private static int DistilOracle(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil oracle requires a container directory");
        string tracesPath = OptionValue(args, "--traces") ?? throw new CliException("--traces <traces.jsonl> is required (written by 'entail oracle')");
        string? outPath = OptionValue(args, "--out");
        bool dryRun = HasOption(args, "--dry-run");
        if (outPath is null && !dryRun) throw new CliException("--out <patch.safetensors> is required (or --dry-run)");
        var options = new OracleOptions(
            Rounds: IntOption(args, "--rounds", 8),
            Margin: DoubleOption(args, "--margin", 3),
            HeldWeight: DoubleOption(args, "--held-weight", 0.5),
            GeneralWeight: DoubleOption(args, "--general-weight", 0.2),
            Ridge: DoubleOption(args, "--ridge", 0.01),
            MaxStep: DoubleOption(args, "--max-step", 1));
        int alike = IntOption(args, "--alike", 16), spread = IntOption(args, "--spread", 16);
        int maxActs = IntOption(args, "--max-decisions", 256);
        double holdout = DoubleOption(args, "--heldout", 0.25);
        bool thinking = HasOption(args, "--think");
        var variables = EffortVariables(args);

        var loaded = LoadOracleTraces(tracesPath);
        var withActs = loaded.Where(t => t.Acts.Count > 0).ToList();
        if (withActs.Count == 0) throw new CliException($"{tracesPath} holds no decision of a program");
        // Every fourth reply with a decision (by --heldout) is kept back to measure on.
        int every = holdout <= 0 ? int.MaxValue : Math.Max(2, (int)Math.Round(1 / holdout));
        var fitTraces = new List<OracleTrace>();
        var heldOut = new List<OracleTrace>();
        int fitActs = 0;
        for (int i = 0; i < withActs.Count; i++)
        {
            var (ids, from, acts) = withActs[i];
            var trace = new OracleTrace(ids, acts, OracleTrace.ChooseHeld(ids, acts, from - 1, alike, spread));
            if (withActs.Count > 1 && i % every == every - 1)
            {
                heldOut.Add(trace);
            }
            else if (fitActs < maxActs)
            {
                fitTraces.Add(trace);
                fitActs += acts.Count;
            }
        }
        // Replies the program left alone are held too: there, nothing should change.
        foreach (var (ids, from, acts) in loaded.Where(t => t.Acts.Count == 0).Take(Math.Max(2, fitTraces.Count / 2)))
        {
            fitTraces.Add(new OracleTrace(ids, acts, OracleTrace.ChooseHeld(ids, acts, from - 1, 0, spread)));
        }

        var tokenizer = Tokenizer(dir);
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        int d = plan.Output?.HiddenSize ?? throw new CliException("the model has no output head");
        var norm = plan.FinalNorm ?? throw new CliException("distil oracle reads a final norm, and this model ends in a mixer over several streams");
        var weights = new WeightLoader(store);
        var (layers, valueVisit, visitLayer, scales) = MixerEditLayers(args, plan, store, weights, d, null, valueAtEnd: true);

        using var model = new GpuFactModel(store, container, args, plan, layers, d, valueVisit, visitLayer, scales);
        var clock = Stopwatch.StartNew();
        if (OptionValue(args, "--general") is { } generalPath)
        {
            var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template for the --general prompts");
            model.General = ProtectSequences(generalPath, model.Engine, template, tokenizer, thinking, variables);
            Console.WriteLine($"ordinary text: {model.General.Count} sequences, {model.General.Sum(s => s.Length)} tokens from {generalPath}");
        }
        else
        {
            // The traces are ordinary text of exactly the kind the edit must leave alone.
            model.General = fitTraces.Select(t => t.Ids).ToList();
            Console.WriteLine($"ordinary text: the {model.General.Count} traces themselves, {model.General.Sum(s => s.Length)} tokens (--general <prompts> adds other text)");
        }

        var gain = store.ResolveWidened(norm.Weight).Values;
        if (norm.Bias is not null && norm.Kind != NormType.LayerNorm) throw new CliException("the final norm has a shift this fit does not model");
        var table = store.ResolveWidened(plan.Output.Projection).Values;
        var head = new NormHead(gain, norm.WeightOffset, norm.Kind == NormType.LayerNorm, norm.Eps,
            token => table.AsMemory(checked(token * d), d), plan.Output.Multiplier ?? 1);

        var programme = fitTraces.SelectMany(t => t.Acts).GroupBy(a => a.Token).OrderByDescending(g => g.Count()).Take(6)
            .Select(g => $"{JsonSerializer.Serialize(tokenizer.DecodeText(new List<int> { g.Key }, skipSpecialTokens: false))} × {g.Count()}");
        Console.WriteLine($"{fitTraces.Count} traces to fit on ({fitTraces.Sum(t => t.Acts.Count)} decisions, {fitTraces.Sum(t => t.HeldRows.Length)} rows held), " +
                          $"{heldOut.Count} held out ({heldOut.Sum(t => t.Acts.Count)} decisions); the program's tokens: {string.Join(", ", programme)}");

        var heldOutBase = heldOut.Count > 0 ? OracleEditor.Baseline(model, heldOut) : null;
        var heldOutBefore = heldOutBase is null ? (OracleScore?)null : OracleEditor.Measure(model, heldOut, heldOutBase);
        var result = OracleEditor.Run(model, head, fitTraces, options, line => Console.WriteLine(
            string.Create(CultureInfo.InvariantCulture, $"{line}  ({clock.Elapsed.TotalSeconds:F0}s)")));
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
        if (OptionValue(args, "--protect") is not null)
        {
            var byKey = entries.ToDictionary(e => e.Key, StringComparer.Ordinal);
            model.SetPatch(result.Deltas.Keys.ToDictionary(l => l, l =>
            {
                var m = MixerOut(plan, l);
                return byKey.TryGetValue(m.ObjectId + "/" + m.TensorName, out var e) ? e.Delta : result.Deltas[l];
            }));
        }
        Console.WriteLine($"fitted on:  before  {result.Before.Text}");
        Console.WriteLine($"            after   {result.After.Text}");
        OracleScore? heldOutAfter = null;
        if (heldOutBase is not null)
        {
            heldOutAfter = OracleEditor.Measure(model, heldOut, heldOutBase);
            Console.WriteLine($"held out:   before  {heldOutBefore!.Value.Text}");
            Console.WriteLine($"            after   {heldOutAfter.Value.Text}");
        }
        Console.WriteLine("These rows are read along the program's own traces. What the model does when it writes alone is measured by");
        Console.WriteLine("'entail bench <container> --patch <patch>' with no --adapter, against the same run with the adapter and with neither.");
        if (!dryRun)
        {
            WeightPatch.Save(outPath!, entries, Path.GetFileName(Path.TrimEndingDirectorySeparator(dir)));
            Console.WriteLine($"saved {outPath} (round {result.KeptRound} of {result.Solves} solved kept)");
        }
        CliProgress.Result(new
        {
            decisions = result.After.Acts, taken_before = result.Before.Taken, taken_after = result.After.Taken,
            held = result.After.Held, kept_after = result.After.Kept,
            heldout_decisions = heldOutAfter?.Acts, heldout_taken_before = heldOutBefore?.Taken, heldout_taken_after = heldOutAfter?.Taken,
            heldout_kept_after = heldOutAfter?.Kept, heldout_held = heldOutAfter?.Held, heldout_false_acts = heldOutAfter?.FalseActs,
        });
        return ExitOk;
    }
}
