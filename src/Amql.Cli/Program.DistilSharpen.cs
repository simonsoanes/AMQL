using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// ── distil sharpen: attention sharpness found by measurement, written as a patch ──
//
// Multiplying a softmax attention layer's logits by s > 1 sharpens it: a fact among
// 256K keys gets a larger share of the softmax. Done by hand on one model (the query
// norms of its global layers ×1.5, docs/long-context-editing.md), this searches for
// the scales per group of layers and then per layer, on a synthetic retrieval probe
// at the length asked for, guarded by the same probe at a short length and by the
// drift (KL from the model as shipped) on ordinary prompts. What is scaled is read
// from the plan (SharpenLevers): a query norm's gain where there is one, else the
// query channel scale, the q projection's query rows, or the key norm's gain.
//
// Every candidate reads the long context again: a scale changes every key and query,
// so nothing of an earlier candidate's cache can be kept. When every lever is a
// vector (norm gains, channel scales), the engine's device copy is overwritten in
// place between candidates and nothing else is reloaded; otherwise (q_proj rows, or
// --reload) each candidate builds a new session over the patch.

internal static partial class Program
{
    /// <summary>Ordinary requests the drift guard reads when no --guard-prompts are given.</summary>
    private static readonly string[] SharpenGuardPrompts =
    [
        "Explain in two sentences why the sky is blue.",
        "Write a short, friendly email asking a colleague to move a meeting to Thursday.",
        "What are three things to check before buying a used bicycle?",
        "Give me a recipe idea that uses rice, eggs and spinach.",
        "Summarise the plot of a story about a lighthouse keeper who finds a message in a bottle.",
        "How do I reverse a list in Python? Show a short example.",
        "What is the difference between weather and climate?",
        "Suggest a name for a small bakery and say why it fits.",
    ];

    // distil sharpen <dir> --text <filler> --length 256K --out <patch> [--report <json>] [--facts 32]
    //   [--short 4K] [--short-facts 16] [--seed 1] [--grid 0.75,1.25,1.5,1.75,2] [--groups 4] [--refine 1]
    //   [--global] [--guard-prompts <file>] [--drift-tokens 16] [--max-drift 0.1] [--short-tolerance 0.1]
    //   [--min-gain 0] [--budget N] [--windowed] [--reload] [--plain] [--dry-run] [--effort none] [--think]
    //   [--protect <keep>]
    private static int DistilSharpen(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil sharpen requires a container directory");
        string textSpec = OptionValue(args, "--text") ?? throw new CliException("--text <file or folder>[;...] is required: the filler the facts are planted in");
        bool dryRun = HasOption(args, "--dry-run");
        string? outPath = OptionValue(args, "--out");
        if (outPath is null && !dryRun) throw new CliException("--out <patch.safetensors> is required");
        string? reportPath = OptionValue(args, "--report") ?? (outPath is null ? null : Path.ChangeExtension(outPath, ".json"));
        int length = LengthOption(args, "--length", null) ?? throw new CliException("--length is required (e.g. 256K): the context length to sharpen for");
        int shortLength = LengthOption(args, "--short", 4096)!.Value;
        int facts = IntOption(args, "--facts", 32);
        int shortFacts = IntOption(args, "--short-facts", 16);
        int seed = IntOption(args, "--seed", 1);
        if (shortLength >= length) throw new CliException($"--short ({shortLength:N0}) must be shorter than --length ({length:N0})");
        var settings = new SharpenSettings
        {
            Grid = OptionValue(args, "--grid") is { } g ? ParseGrid(g) : new SharpenSettings().Grid,
            Groups = IntOption(args, "--groups", 4),
            Refine = IntOption(args, "--refine", 1),
            Global = HasOption(args, "--global"),
            Budget = OptionValue(args, "--budget") is { } b
                ? long.TryParse(b, out long bv) && bv > 0 ? bv : throw new CliException("--budget takes a positive number of forward passes")
                : long.MaxValue,
            MaxDrift = DoubleOption(args, "--max-drift", 0.1),
            ShortTolerance = DoubleOption(args, "--short-tolerance", 0.1),
            MinGain = DoubleOption(args, "--min-gain", 0),
        };

        // The probes: everything model-specific comes from the tokenizer and the template.
        var tokenizer = Tokenizer(dir);
        var template = HasOption(args, "--plain") ? null : ChatTemplate.Load(dir);
        bool thinking = HasOption(args, "--think");
        var variables = EffortVariables(args);
        var probe = SharpenFrame.Make(template, tokenizer, thinking, variables);
        Console.WriteLine(template is null
            ? "probe:      plain (no chat template): the context, then \"The code for <key> is\", scored on \" <value>\""
            : "probe:      chat: the context as a document in a user turn, one question after it, the reply scored on the value");
        int[] filler = ReadCorpus(textSpec, tokenizer, Math.Min(length, 2_000_000));
        if (filler.Length < SharpenProbe.Block) throw new CliException($"--text holds {filler.Length} tokens; give at least a few thousand");
        int Reserve(int len) => Math.Min(256, len / 16);   // the question and its answer after the context
        var longProbe = probe.Build(filler, length - Reserve(length), facts, seed);
        var shortProbe = probe.Build(filler, shortLength - Reserve(shortLength), shortFacts, seed + 1);
        Console.WriteLine($"filler:     {filler.Length:N0} tokens of {textSpec}, laid in shuffled {SharpenProbe.Block}-token blocks" +
            (filler.Length < length ? $" (repeated to {length:N0})" : ""));
        Console.WriteLine($"long:       {longProbe.Layout.Context.Length:N0} tokens, {facts} facts at depths {longProbe.Layout.Facts[0].Depth:P0} to {longProbe.Layout.Facts[^1].Depth:P0}");
        Console.WriteLine($"short:      {shortProbe.Layout.Context.Length:N0} tokens, {shortFacts} facts (the guard)");

        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        var (levers, skipped) = SharpenLevers.Choose(plan.Layers, length, HasOption(args, "--windowed"));
        if (plan.RunsByVisit)
        {
            Console.WriteLine("note:       a looped model: a layer's lever scales it at every visit");
        }
        Console.WriteLine($"levers:     {levers.Count} of {plan.Layers.Count} layers' attention can be sharpened by a patch");
        for (int i = 0; i < levers.Count; i++)
        {
            var l = levers[i];
            Console.WriteLine($"  {i,3}  {l.Name,-8} {l.Describe(),-40} {l.Operand.ObjectId}/{l.Operand.TensorName}");
        }
        foreach (var group in skipped.GroupBy(s => s.Reason))
        {
            Console.WriteLine($"  left alone: {CompactLayers(group.Select(s => s.Layer).ToList())}: {group.Key}");
        }
        if (levers.Count == 0) throw new CliException("no layer has a lever a patch can change; nothing to search");
        var scoreScales = plan.Layers.Select(x => x.Attention?.ScoreScale).Where(x => x is not null).Distinct().ToList();
        if (plan.Layers.Any(x => x.Attention?.LogitSoftcapping is not null))
        {
            Console.WriteLine("note:       attention logits are soft-capped: a scale moves them before the cap, so the cap bounds how far it sharpens");
        }

        string[] guardPrompts = OptionValue(args, "--guard-prompts") is { } gp ? Lines(gp).ToArray() : SharpenGuardPrompts;
        int driftTokens = IntOption(args, "--drift-tokens", 16);
        long passes = probe.Passes(longProbe) + probe.Passes(shortProbe) + (long)guardPrompts.Length * driftTokens;
        int candidates = SharpenSearch.CandidateCount(levers.Count, settings);
        long tokensEach = longProbe.Tokens + shortProbe.Tokens + (long)guardPrompts.Length * (driftTokens + 64);
        Console.WriteLine($"search:     {(settings.Global ? "one scale for every lever" : $"{SharpenSearch.Partition(levers.Count, settings.Groups).Count} groups, then a layer at a time in the best {settings.Refine}")}, " +
            $"grid {string.Join(",", settings.Grid.Select(v => v.ToString("0.###", CultureInfo.InvariantCulture)))}; " +
            $"guards: short probe within {settings.ShortTolerance:0.###} nats of the base, drift <= {settings.MaxDrift:0.###} over {guardPrompts.Length} prompts × {driftTokens} tokens");
        Console.WriteLine($"cost:       about {passes:N0} forward passes ({tokensEach:N0} tokens) a candidate, at most {candidates} candidates: " +
            $"{(long)candidates * passes:N0} passes, {(long)candidates * tokensEach:N0} tokens" +
            (settings.Budget < long.MaxValue ? $"; --budget {settings.Budget:N0} passes allows {settings.Budget / Math.Max(1, passes)}" : ""));
        if (dryRun)
        {
            Console.WriteLine("dry run: nothing loaded on the GPU");
            return ExitOk;
        }

        var sw = Stopwatch.StartNew();
        using var scorer = new GpuSharpenScorer(store, container, args, levers, probe, longProbe, shortProbe, guardPrompts, driftTokens,
            ResolveStopTokens(dir, tokenizer));
        Console.WriteLine($"model:      {dir}, KV {scorer.Engine.KvFormat}, {(scorer.InPlace ? "levers overwritten in place on the device between candidates" : "a new session over each candidate's patch")}");
        Console.WriteLine();
        Console.WriteLine("    #  stage   what                scale     long  top1     short  top1     drift  verdict");
        var outcome = SharpenSearch.Run(scorer, settings, t =>
        {
            var s = t.Score;
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"  {t.Index,3}  {t.Stage,-6}  {t.What,-18} {t.Scale,6:0.00}  {s.Long,7:F3}  {s.LongTop1,4:P0}  {s.Short,8:F3}  {s.ShortTop1,4:P0}  {s.Drift,8:F4}  {t.Verdict}"));
        });
        Console.WriteLine();
        var changed = Enumerable.Range(0, levers.Count).Where(i => outcome.Scales[i] != 1.0).ToList();
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"best:       long {outcome.Base.Long:F3} -> {outcome.Best.Long:F3} nats ({outcome.Base.LongTop1:P0} -> {outcome.Best.LongTop1:P0} top-1), short {outcome.Base.Short:F3} -> {outcome.Best.Short:F3}, drift {outcome.Best.Drift:F4}; {outcome.Trials.Count} candidates, {outcome.PassesUsed:N0} passes, {sw.Elapsed.TotalMinutes:F1} min{(outcome.BudgetStopped ? " (stopped by --budget)" : "")}"));
        foreach (var run in changed.GroupBy(i => outcome.Scales[i]))
        {
            Console.WriteLine($"  x{run.Key.ToString("0.###", CultureInfo.InvariantCulture)}: {string.Join(" ", run.Select(i => levers[i].Name))}");
        }

        string? written = null;
        if (changed.Count == 0)
        {
            Console.WriteLine("no candidate beat the model as shipped within the guards; no patch written");
        }
        else
        {
            var entries = SharpenEntries(store, levers, outcome.Scales);
            if (OptionValue(args, "--protect") is not null)
            {
                if (entries.All(e => e.Shape.Length != 2))
                {
                    Console.WriteLine("--protect: every changed tensor is a norm gain or channel scale, which protect does not take (not a linear map " +
                        "of an input); the patch is written as measured");
                }
                else
                {
                    entries = ProtectIfAsked(dir, args, container, store, entries);
                    Console.WriteLine("--protect: the protected patch is no longer the scales measured above; check it again (context bench, distil check)");
                }
            }
            WeightPatch.Save(outPath!, entries, Path.GetFileName(Path.TrimEndingDirectorySeparator(dir)));
            written = outPath;
            Console.WriteLine($"saved {outPath} ({entries.Count} tensors)");
        }
        if (reportPath is not null)
        {
            File.WriteAllText(reportPath, SharpenReport(dir, length, shortLength, facts, shortFacts, seed, settings, levers, skipped, outcome,
                passes, candidates, scorer.InPlace, written, scoreScales).ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"report: {reportPath}");
        }
        return ExitOk;
    }

    private static int? LengthOption(string[] args, string name, int? fallback) =>
        OptionValue(args, name) is not { } t ? fallback
        : ContextExtension.TryParseLength(t, out long n) && n > 0 && n <= int.MaxValue ? (int)n
        : throw new CliException($"{name}: '{t}' is not a length (e.g. 4096, 32K, 1M)");

    private static double[] ParseGrid(string text) => text.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)
        .Select(t => double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && v > 0 ? v
            : throw new CliException($"--grid: '{t}' is not a positive number")).ToArray();

    private static string CompactLayers(IReadOnlyList<int> layers)
    {
        var parts = new List<string>();
        for (int i = 0; i < layers.Count;)
        {
            int j = i;
            while (j + 1 < layers.Count && layers[j + 1] == layers[j] + 1) j++;
            parts.Add(j == i ? $"{layers[i]}" : $"{layers[i]}-{layers[j]}");
            i = j + 1;
        }
        return "layer" + (layers.Count == 1 ? " " : "s ") + string.Join(",", parts);
    }

    /// <summary>The patch entries that scale each lever by its scale (none for a scale of 1).</summary>
    private static List<WeightPatchEntry> SharpenEntries(OperandStore store, IReadOnlyList<SharpenLever> levers, IReadOnlyList<double> scales)
    {
        var entries = new List<WeightPatchEntry>();
        for (int i = 0; i < levers.Count; i++)
        {
            double s = scales[i];
            if (s == 1.0) continue;
            var l = levers[i];
            var shape = store.Resolve(l.Operand).Shape;
            var w = store.ResolveWidened(l.Operand).Values;
            if (l.IsVector)
            {
                entries.Add(new WeightPatchEntry(l.Operand.ObjectId, l.Operand.TensorName, shape, SharpenLevers.GainDelta(w, l.Offset, s)));
                continue;
            }
            if (shape.Length != 2 || shape[0] != l.Rows)
            {
                throw new CliException($"{l.Operand.ObjectId}/{l.Operand.TensorName} is [{string.Join("x", shape)}], not {l.Rows} query rows");
            }
            entries.Add(new WeightPatchEntry(l.Operand.ObjectId, l.Operand.TensorName, shape,
                SharpenLevers.RowDelta(w, l.Rows, (int)shape[1], s, l.HeadDim, l.Gated)));
            if (l.Bias is { } bias)
            {
                entries.Add(new WeightPatchEntry(bias.ObjectId, bias.TensorName, store.Resolve(bias).Shape,
                    SharpenLevers.BiasDelta(store.ResolveWidened(bias).Values, s, l.HeadDim, l.Gated)));
            }
        }
        return entries;
    }

    private static JsonObject SharpenReport(string dir, int length, int shortLength, int facts, int shortFacts, int seed, SharpenSettings settings,
        IReadOnlyList<SharpenLever> levers, IReadOnlyList<SharpenSkip> skipped, SharpenOutcome outcome, long passes, int candidates, bool inPlace,
        string? patch, IReadOnlyList<double?> scoreScales)
    {
        JsonObject Score(SharpenScore s) => new()
        {
            ["long"] = s.Long, ["long_top1"] = s.LongTop1, ["short"] = s.Short, ["short_top1"] = s.ShortTop1, ["drift"] = s.Drift,
        };
        JsonObject Scales(double[] scales)
        {
            var o = new JsonObject();
            for (int i = 0; i < scales.Length; i++)
            {
                if (scales[i] != 1.0) o[levers[i].Name] = scales[i];
            }
            return o;
        }
        return new JsonObject
        {
            ["model"] = dir, ["length"] = length, ["short"] = shortLength, ["facts"] = facts, ["short_facts"] = shortFacts, ["seed"] = seed,
            ["grid"] = new JsonArray(settings.Grid.Select(v => (JsonNode)v).ToArray()),
            ["groups"] = new JsonArray(outcome.Groups.Select(x => (JsonNode)$"{x.From}-{x.To - 1}").ToArray()),
            ["global"] = settings.Global, ["refine"] = settings.Refine, ["max_drift"] = settings.MaxDrift,
            ["short_tolerance"] = settings.ShortTolerance, ["min_gain"] = settings.MinGain,
            ["budget"] = settings.Budget == long.MaxValue ? null : settings.Budget,
            ["passes_per_candidate"] = passes, ["candidates_at_most"] = candidates, ["passes_used"] = outcome.PassesUsed,
            ["budget_stopped"] = outcome.BudgetStopped, ["in_place"] = inPlace,
            ["score_scales"] = new JsonArray(scoreScales.Select(x => (JsonNode?)x).ToArray()),
            ["levers"] = new JsonArray(levers.Select((l, i) => (JsonNode)new JsonObject
            {
                ["index"] = i, ["name"] = l.Name, ["layers"] = new JsonArray(l.Layers.Select(x => (JsonNode)x).ToArray()),
                ["kind"] = l.Kind.ToString(), ["what"] = l.Describe(), ["tensor"] = $"{l.Operand.ObjectId}/{l.Operand.TensorName}",
            }).ToArray()),
            ["skipped"] = new JsonArray(skipped.Select(s => (JsonNode)new JsonObject { ["layer"] = s.Layer, ["reason"] = s.Reason }).ToArray()),
            ["trials"] = new JsonArray(outcome.Trials.Select(t => (JsonNode)new JsonObject
            {
                ["index"] = t.Index, ["stage"] = t.Stage, ["what"] = t.What, ["scale"] = t.Scale, ["scales"] = Scales(t.Scales),
                ["score"] = Score(t.Score), ["verdict"] = t.Verdict,
            }).ToArray()),
            ["base"] = Score(outcome.Base), ["best"] = Score(outcome.Best), ["chosen"] = Scales(outcome.Scales), ["patch"] = patch,
        };
    }

    /// <summary>A built probe: its context, and each fact's question and value as tokens.</summary>
    private sealed record SharpenBuiltProbe(SharpenProbeLayout Layout, int[][] Questions, int[][] Values)
    {
        public long Tokens => Layout.Context.Length + Questions.Sum(q => (long)q.Length) + Values.Sum(v => (long)v.Length);
    }

    /// <summary>How the probe is put to the model: in a chat turn (the template's frame cut where the
    /// document and the question go, as context bench does), or as plain text.</summary>
    private sealed class SharpenFrame
    {
        private readonly HfTokenizer _tokenizer;
        private int[] _head = [];
        private string _middle = "", _tail = "";
        private bool _plain;

        private SharpenFrame(HfTokenizer tokenizer) => _tokenizer = tokenizer;

        public ChatTemplate? Template { get; private init; }

        public bool Thinking { get; private init; }

        public Dictionary<string, JsonElement>? Variables { get; private init; }

        public static SharpenFrame Make(ChatTemplate? template, HfTokenizer tokenizer, bool thinking, Dictionary<string, JsonElement>? variables)
        {
            var f = new SharpenFrame(tokenizer) { Template = template, Thinking = thinking, Variables = variables, _plain = template is null };
            if (template is null) return f;
            const string Cut = "DOC", Ask = "ASK";
            string frame = template.Apply(new[]
            {
                new ChatMessage("user", $"Read the document, then answer the question after it.\n\n<document>\n{Cut}\n</document>\n\n{Ask}"),
            }, thinking, null, variables);
            int cut = frame.IndexOf(Cut, StringComparison.Ordinal), ask = frame.IndexOf(Ask, StringComparison.Ordinal);
            if (cut < 0 || ask < cut) throw new CliException("the chat template does not carry the document through; use --plain");
            f._head = tokenizer.EncodeToIds(frame[..cut]).ToArray();
            f._middle = frame[(cut + Cut.Length)..ask];
            f._tail = frame[(ask + Ask.Length)..];
            return f;
        }

        public SharpenBuiltProbe Build(int[] filler, int length, int facts, int seed)
        {
            SharpenProbeLayout layout;
            try
            {
                layout = SharpenProbe.Build(filler, _head, length, facts, seed, s => _tokenizer.EncodeToIds(s).ToArray());
            }
            catch (ArgumentException e)
            {
                throw new CliException(e.Message);
            }
            var questions = layout.Facts.Select(x => _tokenizer.EncodeToIds(_plain
                ? SharpenProbe.PlainQuestion(x.Key)
                : _middle + SharpenProbe.Question(x.Key) + _tail).ToArray()).ToArray();
            var values = layout.Facts.Select(x => _tokenizer.EncodeToIds(_plain ? " " + x.Value : x.Value).ToArray()).ToArray();
            return new SharpenBuiltProbe(layout, questions, values);
        }

        /// <summary>Forward passes a probe costs: the context, then per question its prompt and one verify of the value.</summary>
        public long Passes(SharpenBuiltProbe p) => 1 + p.Values.Sum(v => v.Length > 1 ? 2L : 1L);

        public int[] PromptIds(string prompt) => _plain
            ? _tokenizer.EncodeToIds(prompt).ToArray()
            : Program.PromptIds(Template!, _tokenizer, [], prompt, Thinking, Variables);
    }

    /// <summary>Scores candidates on the GPU: the long and short probes, and the drift from the model as
    /// shipped over the guard prompts' greedy replies.</summary>
    private sealed class GpuSharpenScorer : ISharpenScorer, IDisposable
    {
        private readonly OperandStore _store;
        private readonly Vindex3Container _container;
        private readonly string[] _args;
        private readonly IReadOnlyList<SharpenLever> _levers;
        private readonly SharpenBuiltProbe _long, _short;
        private readonly List<int[]> _guard;
        private readonly int _driftTokens;
        private readonly IReadOnlySet<int> _stop;
        private readonly List<List<double[]>> _baseRows = [];
        private readonly List<int[]> _baseTokens = [];
        private readonly Dictionary<OperandRef, float[]> _baseVectors = [];
        private DecodeSession _session;
        private double[] _applied;

        public GpuSharpenScorer(OperandStore store, Vindex3Container container, string[] args, IReadOnlyList<SharpenLever> levers,
            SharpenFrame frame, SharpenBuiltProbe longProbe, SharpenBuiltProbe shortProbe, IReadOnlyList<string> guardPrompts, int driftTokens,
            IReadOnlySet<int> stop)
        {
            (_store, _container, _args, _levers, _long, _short, _driftTokens, _stop) =
                (store, container, args, levers, longProbe, shortProbe, driftTokens, stop);
            _guard = guardPrompts.Select(frame.PromptIds).ToList();
            (_session, Engine, _) = DistilEngine(store, container, args);
            _applied = Enumerable.Repeat(1.0, levers.Count).ToArray();
            InPlace = levers.All(l => l.IsVector) && !HasOption(args, "--reload");
            if (InPlace)
            {
                foreach (var l in levers)
                {
                    _baseVectors[l.Operand] = store.ResolveWidened(l.Operand).Values;
                }
            }
            // The model as shipped: each guard prompt's greedy reply and its distributions.
            for (int g = 0; g < _guard.Count; g++)
            {
                var picked = new List<int>();
                _baseRows.Add(Rows(_guard[g], null, picked));
                _baseTokens.Add(picked.ToArray());
            }
            PassesPerCandidate = frame.Passes(_long) + frame.Passes(_short) + _baseTokens.Sum(t => t.Length + 1L);
        }

        public GpuEngine Engine { get; private set; }

        public bool InPlace { get; private set; }

        public int Units => _levers.Count;

        public long PassesPerCandidate { get; }

        public SharpenScore Score(IReadOnlyList<double> scales)
        {
            Apply(scales);
            var l = Probe(_long);
            var s = Probe(_short);
            var rows = _guard.Select((ids, g) => Rows(ids, _baseTokens[g], null)).ToList();
            double drift = DistilCheckMath.MeanKl(_baseRows, rows);
            return new SharpenScore(l.MeanLogProb, s.MeanLogProb, drift, l.Top1Share, s.Top1Share);
        }

        private void Apply(IReadOnlyList<double> scales)
        {
            if (scales.SequenceEqual(_applied)) return;
            if (InPlace)
            {
                for (int i = 0; i < _levers.Count; i++)
                {
                    if (scales[i] == _applied[i]) continue;
                    var l = _levers[i];
                    var w = _baseVectors[l.Operand];
                    var delta = SharpenLevers.GainDelta(w, l.Offset, scales[i]);
                    var values = new float[w.Length];
                    for (int k = 0; k < w.Length; k++) values[k] = w[k] + delta[k];
                    if (!Engine.OverwriteVector(l.Operand, values))
                    {
                        Console.WriteLine($"note: the engine holds no device copy of {l.Operand.ObjectId}/{l.Operand.TensorName}; a new session per candidate from here");
                        InPlace = false;
                        break;
                    }
                    _applied[i] = scales[i];
                }
                if (InPlace) return;
            }
            var entries = SharpenEntries(_store, _levers, scales);
            _session.Dispose();
            (_session, Engine, _) = DistilEngine(_store, _container, _args, entries.Count == 0 ? null : WeightPatch.FromEntries(entries));
            _applied = scales.ToArray();
        }

        private SharpenProbeScore Probe(SharpenBuiltProbe p)
        {
            var seq = Engine.NewSequence();
            try
            {
                Engine.Plan(seq, p.Layout.Context.Length + p.Questions.Max(q => q.Length) + p.Values.Max(v => v.Length) + 8);
                Engine.Prefill(seq, p.Layout.Context);
                Engine.Mark(seq);
                var answers = new List<SharpenAnswer>(p.Questions.Length);
                for (int i = 0; i < p.Questions.Length; i++)
                {
                    Engine.Rewind(seq);
                    answers.Add(Answer(seq, p.Questions[i], p.Values[i]));
                }
                return SharpenProbeScore.From(answers);
            }
            finally
            {
                Engine.Release(seq);
            }
        }

        /// <summary>The value read teacher-forced after the question: its summed log p, and whether each
        /// of its tokens was the first choice.</summary>
        private SharpenAnswer Answer(GpuSequence seq, int[] question, int[] value)
        {
            static (double LogP, bool Top) Read(ReadOnlySpan<float> row, int id)
            {
                float max = float.NegativeInfinity;
                foreach (float v in row) max = Math.Max(max, v);
                double z = 0;
                foreach (float v in row) z += Math.Exp(v - max);
                return (row[id] - max - Math.Log(z), row[id] >= max);
            }
            var (sum, top) = Read(Engine.Prefill(seq, question), value[0]);
            if (value.Length > 1)
            {
                Engine.Verify(seq, value.AsSpan(0, value.Length - 1));
                for (int r = 0; r + 1 < value.Length; r++)
                {
                    var (lp, t) = Read(Engine.HostLogits(r), value[r + 1]);
                    sum += lp;
                    top &= t;
                }
                Engine.Accept(seq, value.Length - 1);
            }
            return new SharpenAnswer(sum, top);
        }

        /// <summary>The distributions over a reply's first tokens: the model's own greedy reply, or
        /// <paramref name="forced"/> (the base model's), as distil refusals --kl-tokens reads them.</summary>
        private List<double[]> Rows(int[] prompt, int[]? forced, List<int>? picked)
        {
            var seq = Engine.NewSequence();
            try
            {
                var rows = new List<double[]>();
                var logits = Engine.Prefill(seq, prompt);
                for (int i = 0; ; i++)
                {
                    rows.Add(DistilCheckMath.LogSoftmax(logits));
                    int next = forced is not null ? (i < forced.Length ? forced[i] : -1) : Array.IndexOf(logits, logits.Max());
                    if (next < 0 || i + 1 >= _driftTokens || _stop.Contains(next)) break;
                    picked?.Add(next);
                    logits = Engine.Step(new[] { seq }, new[] { next })[0];
                }
                return rows;
            }
            finally
            {
                Engine.Release(seq);
            }
        }

        public void Dispose() => _session.Dispose();
    }
}
