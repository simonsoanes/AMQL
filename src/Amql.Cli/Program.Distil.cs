using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Cli;

// ── distil: move what a context tells the model into its weights ───────────
//
// Context distillation in closed form. The teacher is the model with some
// messages ahead of the question (a prior exchange that says who it is, say);
// the student is the same model without them. Over completions the teacher
// wrote, the student's attention output projections in chosen layers get the
// minimum-norm ridge update that makes their outputs the teacher's; completions
// marked "keep" (the student's own answers to ordinary questions) hold those
// outputs where they are.
//
//   answers  greedy completions on the GPU, with the teacher's messages or
//            (--keep) without them, as cases for the fit
//   capture  the student's projection inputs and outputs and the teacher's
//            outputs at the fitted layers, on the GPU, into a cache
//   fit      the update from the cache, as a weight patch
//   ask      greedy answers on the GPU, with --patch to try a patch unbaked
//   locate   where an answer comes from: at one forced position, each visit's
//            attention and FFN output zeroed, then given the teacher's value
//            (the row path, on the CPU: a few minutes a case)
//
// bake-patch writes a patch into a container's weights in place.

internal static partial class Program
{
    private static int Distil(string[] args) => Arg(args, 0) switch
    {
        "answers" => DistilAnswers(args[1..]),
        "capture" => DistilCapture(args[1..]),
        "fit" => DistilFit(args[1..]),
        "ask" => DistilAsk(args[1..]),
        "locate" => DistilLocate(args[1..]),
        "loop" => DistilLoop(args[1..]),
        "trace" => DistilTrace(args[1..]),
        "direction" => DistilDirection(args[1..]),
        "ablate" => DistilAblate(args[1..]),
        "refusals" => DistilRefusals(args[1..]),
        "refuse" => DistilRefuse(args[1..]),
        "copy" => DistilCopy(args[1..]),
        "lens" => DistilLens(args[1..]),
        "drafter" => DistilDrafter(args[1..]),
        "loop-depth" => DistilLoopDepth(args[1..]),
        "check" => DistilCheck(args[1..]),
        "protect" => DistilProtect(args[1..]),
        "probe" => DistilProbe(args[1..]),
        "probe-read" => DistilProbeRead(args[1..]),
        "steer" => DistilSteer(args[1..]),
        "fact" => DistilFact(args[1..]),
        "oracle" => DistilOracle(args[1..]),
        "sharpen" => DistilSharpen(args[1..]),
        _ => throw new CliException("distil takes answers, capture, fit, ask, locate, trace, loop, direction, ablate, refuse, refusals, copy, lens, drafter, loop-depth, check, protect, probe, probe-read, steer, fact or sharpen (see --help)"),
    };

    /// <summary>The teacher's messages (a JSON array of {role, content}) put ahead of each question.</summary>
    private static List<ChatMessage> TeacherMessages(string[] args, bool required = true)
    {
        string? path = OptionValue(args, "--teacher");
        if (path is null)
        {
            return required ? throw new CliException("--teacher <messages.json> is required") : new List<ChatMessage>();
        }
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        return doc.RootElement.EnumerateArray()
            .Select(m => new ChatMessage(m.GetProperty("role").GetString()!, m.GetProperty("content").GetString()!)).ToList();
    }

    private static Dictionary<string, JsonElement>? EffortVariables(string[] args) =>
        OptionValue(args, "--effort") is { } effort
            ? new Dictionary<string, JsonElement> { ["reasoning_effort"] = JsonSerializer.SerializeToElement(effort) }
            : null;

    private static int[] PromptIds(ChatTemplate template, HfTokenizer tokenizer, IEnumerable<ChatMessage> prefix, string question,
        bool thinking, Dictionary<string, JsonElement>? variables) =>
        tokenizer.EncodeToIds(template.Apply(prefix.Append(new ChatMessage("user", question)).ToList(), thinking, null, variables)).ToArray();

    private static List<string> Lines(string path) =>
        File.ReadAllLines(path).Select(l => l.Trim()).Where(l => l.Length > 0 && !l.StartsWith('#')).ToList();

    /// <summary>A GPU engine over the container (with the patch's deltas), and a session that owns it.</summary>
    private static (DecodeSession Session, GpuEngine Engine, ComponentOpPlan Plan) DistilEngine(OperandStore store, Vindex3Container container,
        string[] args, WeightPatch? patch = null)
    {
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        var session = new DecodeSession(plan, store, patch);
        session.Prefill(new[] { 0 });
        var engine = session.DeviceEngine();
        if (engine is null)
        {
            session.Dispose();
            throw new CliException($"distil runs on the GPU engine ({session.GpuRefusal})");
        }
        return (session, engine, plan);
    }

    private static int[] Greedy(GpuEngine engine, int[] prompt, IReadOnlySet<int> stop, int maxTokens)
    {
        var seq = engine.NewSequence();
        try
        {
            var logits = engine.Prefill(seq, prompt);
            var output = new List<int>();
            for (int i = 0; i < maxTokens; i++)
            {
                int best = 0;
                for (int v = 1; v < logits.Length; v++)
                {
                    if (logits[v] > logits[best]) best = v;
                }
                output.Add(best);
                if (stop.Contains(best))
                {
                    break;
                }
                logits = engine.Step(new[] { seq }, new[] { best })[0];
            }
            return output.ToArray();
        }
        finally
        {
            engine.Release(seq);
        }
    }

    // distil answers <container> --questions <file> --out <cases.jsonl> [--teacher <messages.json> | --keep]
    //   [--effort none] [--think] [--max-tokens 400] [--reject <regex>] [--append]
    private static int DistilAnswers(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil answers requires a container directory");
        string questions = OptionValue(args, "--questions") ?? throw new CliException("--questions <file> is required (one a line)");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("--out <cases.jsonl> is required");
        bool keep = HasOption(args, "--keep");
        var teacher = keep ? new List<ChatMessage>() : TeacherMessages(args);
        var reject = OptionValue(args, "--reject") is { } r ? new System.Text.RegularExpressions.Regex(r, System.Text.RegularExpressions.RegexOptions.IgnoreCase) : null;
        var drop = OptionValue(args, "--drop-sentences") is { } ds ? new System.Text.RegularExpressions.Regex(ds, System.Text.RegularExpressions.RegexOptions.IgnoreCase) : null;
        int maxTokens = IntOption(args, "--max-tokens", 400);
        bool thinking = HasOption(args, "--think");
        var variables = EffortVariables(args);
        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var stop = ResolveStopTokens(dir, tokenizer);
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, _) = DistilEngine(store, container, args);
        using var _s = session;
        using var writer = new StreamWriter(outPath, HasOption(args, "--append"));
        int written = 0, rejected = 0;
        foreach (string q in Lines(questions))
        {
            var ids = Greedy(engine, PromptIds(template, tokenizer, teacher, q, thinking, variables), stop, maxTokens);
            string text = tokenizer.Decode(ids);
            bool whole = ids.Length > 0 && stop.Contains(ids[^1]);
            if (drop is not null)
            {
                // Sentences that say where the teacher learned what it knows
                // ("as I said before") come out, so the student is not taught them.
                // Special tokens (<|...|>) are kept and bound the text between them.
                string kept = string.Concat(System.Text.RegularExpressions.Regex.Split(text, @"(<\|[^|]*\|>)").Select(part =>
                    part.StartsWith("<|", StringComparison.Ordinal) ? part
                    : string.Join(" ", System.Text.RegularExpressions.Regex.Split(part, @"(?<=[.!?])\s+").Where(sentence => !drop.IsMatch(sentence)))));
                if (kept != text)
                {
                    ids = tokenizer.EncodeToIds(kept).ToArray();
                    text = tokenizer.Decode(ids);
                    if (text != kept)
                    {
                        Console.WriteLine($"skipped   {q}: the shortened completion does not encode back to itself");
                        continue;
                    }
                }
            }
            if (reject?.IsMatch(text) == true)
            {
                rejected++;
                Console.WriteLine($"rejected  {q}\n  {OneLine(text)}");
                continue;
            }
            writer.WriteLine(new JsonObject
            {
                ["q"] = q, ["ids"] = new JsonArray(ids.Select(i => (JsonNode)i).ToArray()), ["text"] = text,
                ["keep"] = keep, ["whole"] = whole,
            }.ToJsonString());
            writer.Flush();
            written++;
            Console.WriteLine($"{(keep ? "keep" : "teacher"),-8}  {q}\n  {OneLine(text)}");
        }
        Console.WriteLine($"{written} cases written to {outPath}{(rejected > 0 ? $", {rejected} rejected by --reject" : "")}");
        return ExitOk;
    }

    private static string OneLine(string text, int limit = 600)
    {
        string t = text.Replace("\r", " ").Replace("\n", " ");
        return t.Length <= limit ? t : t[..limit] + "…";
    }

    private static int[] Visits(ComponentOpPlan plan, string layerSpec)
    {
        var layers = ParseLayers(layerSpec, plan.Layers.Count);
        // Every visit of each layer: a looped layer's passes share its weights,
        // so the fit stacks the rows of all of them for one update.
        return layers.SelectMany(l =>
        {
            if (plan.Layers[l].Attention is null)
            {
                throw new CliException($"layer {l} has no attention to fit");
            }
            return Enumerable.Range(0, plan.Schedule.Count).Where(v => plan.Schedule[v].Layer == l);
        }).Order().ToArray();
    }

    private static int[] ParseLayers(string spec, int count) =>
        spec.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).SelectMany(part =>
        {
            var ends = part.Split('-');
            int a = int.Parse(ends[0], CultureInfo.InvariantCulture), b = ends.Length > 1 ? int.Parse(ends[1], CultureInfo.InvariantCulture) : a;
            if (a < 0 || b >= count || b < a) throw new CliException($"layers '{part}' are not within 0-{count - 1}");
            return Enumerable.Range(a, b - a + 1);
        }).Distinct().ToArray();

    private static void WriteRows(string path, float[] rows, int count, int width)
    {
        using var w = new BinaryWriter(File.Create(path));
        w.Write(count);
        w.Write(width);
        var bytes = new byte[(long)count * width * 4];
        Buffer.BlockCopy(rows, 0, bytes, 0, bytes.Length);
        w.Write(bytes);
    }

    private static (float[] Rows, int Count, int Width) ReadRows(string path)
    {
        using var r = new BinaryReader(File.OpenRead(path));
        int n = r.ReadInt32(), d = r.ReadInt32();
        var rows = new float[(long)n * d];
        var bytes = r.ReadBytes(n * d * 4);
        Buffer.BlockCopy(bytes, 0, rows, 0, bytes.Length);
        return (rows, n, d);
    }

    // distil capture <container> --cases <cases.jsonl> --teacher <messages.json> --layers 18-23 --cache <dir>
    //   [--effort none] [--think] [--only student|teacher] [--patch <p>]
    //   --only student with --patch recaptures the student under the edit so far (the teacher's
    //   outputs, captured once without a patch, stay in the cache).
    private static int DistilCapture(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil capture requires a container directory");
        string casesPath = OptionValue(args, "--cases") ?? throw new CliException("--cases <cases.jsonl> is required");
        string cache = OptionValue(args, "--cache") ?? throw new CliException("--cache <dir> is required");
        var teacher = TeacherMessages(args);
        bool thinking = HasOption(args, "--think");
        var variables = EffortVariables(args);
        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        string? only = OptionValue(args, "--only");
        if (only is not (null or "student" or "teacher")) throw new CliException("--only takes student or teacher");
        var patch = OptionValue(args, "--patch") is { } pp ? WeightPatch.Load(pp) : null;
        if (patch is not null && only != "student") throw new CliException("--patch is for the student alone: pass --only student");
        var (session, engine, plan) = DistilEngine(store, container, args, patch);
        using var _s = session;
        var visits = Visits(plan, OptionValue(args, "--layers") ?? throw new CliException("--layers <list> is required, e.g. 18-23"));
        Directory.CreateDirectory(cache);
        File.WriteAllText(Path.Combine(cache, "visits.json"), JsonSerializer.Serialize(new
        {
            visits, layers = visits.Select(v => plan.Schedule[v].Layer).ToArray(),
            teacher = teacher.Select(m => new { m.Role, m.Content }), effort = OptionValue(args, "--effort"), thinking,
        }));

        // One pass: every tapped visit's rows, from the row predicting the
        // completion's first token to the one predicting its last.
        Dictionary<int, (List<float[]> Ctx, List<float[]> Out)> Pass(int[] prompt, int[] completion)
        {
            var got = visits.ToDictionary(v => v, _ => (new List<float[]>(), new List<float[]>()));
            engine.TappedVisits = visits.ToHashSet();
            engine.AttentionTap = (v, rows, ctx, output) =>
            {
                got[v].Item1.Add(ctx);
                got[v].Item2.Add(output);
            };
            var seq = engine.NewSequence();
            try
            {
                engine.Prefill(seq, prompt.Concat(completion.SkipLast(1)).ToArray());
            }
            finally
            {
                engine.AttentionTap = null;
                engine.TappedVisits = null;
                engine.Release(seq);
            }
            return got;
        }
        float[] Slice(List<float[]> chunks, int width, int from, int count)
        {
            var all = chunks.SelectMany(c => c).ToArray();
            if (all.Length / width < from + count) throw new InvalidOperationException("the tap saw fewer rows than were fed");
            return all.AsSpan(from * width, count * width).ToArray();
        }

        var lines = File.ReadAllLines(casesPath).Where(l => l.Trim().Length > 0).ToList();
        var clock = Stopwatch.StartNew();
        for (int c = 0; c < lines.Count; c++)
        {
            bool doStudent = only != "teacher", doTeacher = only != "student";
            if (only is null && File.Exists(Path.Combine(cache, $"c{c}.done")))
            {
                continue;
            }
            var e = JsonDocument.Parse(lines[c]).RootElement;
            string q = e.GetProperty("q").GetString()!;
            bool keep = e.TryGetProperty("keep", out var k) && k.GetBoolean();
            var y = e.GetProperty("ids").EnumerateArray().Select(i => i.GetInt32()).ToArray();
            var sp = PromptIds(template, tokenizer, [], q, thinking, variables);
            if (c == 0)
            {
                Console.WriteLine($"student prompt: {tokenizer.Decode(sp)}");
            }
            var s = doStudent ? Pass(sp, y) : null;
            foreach (int v in doStudent ? visits : [])
            {
                int qd = plan.Layers[plan.Schedule[v].Layer].Attention!.QDim, hd = s![v].Out.Sum(x => x.Length) / (sp.Length + y.Length - 1);
                WriteRows(Path.Combine(cache, $"c{c}.v{v}.sctx"), Slice(s[v].Ctx, qd, sp.Length - 1, y.Length), y.Length, qd);
                WriteRows(Path.Combine(cache, $"c{c}.v{v}.sout"), Slice(s[v].Out, hd, sp.Length - 1, y.Length), y.Length, hd);
            }
            if (!keep && doTeacher)
            {
                var tp = PromptIds(template, tokenizer, teacher, q, thinking, variables);
                var t = Pass(tp, y);
                foreach (int v in visits)
                {
                    int hd = t[v].Out.Sum(x => x.Length) / (tp.Length + y.Length - 1);
                    WriteRows(Path.Combine(cache, $"c{c}.v{v}.tout"), Slice(t[v].Out, hd, tp.Length - 1, y.Length), y.Length, hd);
                }
            }
            if (doStudent)
            {
                File.WriteAllText(Path.Combine(cache, $"c{c}.done"), keep ? "keep" : "teacher");
            }
            Console.WriteLine($"case {c + 1}/{lines.Count} {(keep ? "keep" : "teacher")}: {y.Length} rows ({clock.Elapsed.TotalSeconds:F0}s)  {q}");
        }
        return ExitOk;
    }

    // distil fit <container> --cache <dir> --ridge 0.3 --out <patch.safetensors> [--keep-weight 1] [--decisive 1]
    //   [--base-patch <p>]: the cache's student was captured under p; the output is p with the
    //   fitted layers' updates added.
    private static int DistilFit(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil fit requires a container directory");
        string cache = OptionValue(args, "--cache") ?? throw new CliException("--cache <dir> is required");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("--out <patch.safetensors> is required");
        double ridge = DoubleOption(args, "--ridge", 0.3);
        float keepWeight = (float)DoubleOption(args, "--keep-weight", 1);
        double fraction = DoubleOption(args, "--decisive", 1);
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        var meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(cache, "visits.json"))).RootElement;
        var visits = meta.GetProperty("visits").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        var done = Directory.GetFiles(cache, "c*.done")
            .Select(f => (Index: int.Parse(Path.GetFileNameWithoutExtension(f)[1..], CultureInfo.InvariantCulture), Keep: File.ReadAllText(f) == "keep"))
            .OrderBy(x => x.Index).ToList();
        if (done.Count == 0) throw new CliException($"{cache} holds no captured cases");

        // Decisive rows: per teacher case, the rows whose gap at the last fitted
        // visit is in the top fraction; the case's other rows are held like keep rows.
        var decisive = new Dictionary<int, HashSet<int>>();
        int lastVisit = visits.Max();
        foreach (var (c, keep) in done.Where(x => !x.Keep))
        {
            var (so, n, hd) = ReadRows(Path.Combine(cache, $"c{c}.v{lastVisit}.sout"));
            var (to, _, _) = ReadRows(Path.Combine(cache, $"c{c}.v{lastVisit}.tout"));
            var norms = Enumerable.Range(0, n).Select(r =>
            {
                double s = 0;
                for (int i = 0; i < hd; i++) { double g = to[r * hd + i] - so[r * hd + i]; s += g * g; }
                return (r, s);
            });
            decisive[c] = norms.OrderByDescending(x => x.s).Take(Math.Max(1, (int)Math.Ceiling(fraction * n))).Select(x => x.r).ToHashSet();
        }

        var weights = new WeightLoader(store);
        var entries = new List<WeightPatchEntry>();
        var basePatch = OptionValue(args, "--base-patch") is { } bp ? WeightPatch.Load(bp) : null;
        var suppression = Suppression.From(args, dir, plan, store);
        foreach (var group in visits.GroupBy(v => plan.Schedule[v].Layer))
        {
            int layer = group.Key;
            var keys = new List<float>();
            var targets = new List<float>();
            int rows = 0, gapRows = 0, hidden = 0, width = 0;
            double gap = 0;
            foreach (int v in group)
            foreach (var (c, keep) in done)
            {
                var (sctx, n, qd) = ReadRows(Path.Combine(cache, $"c{c}.v{v}.sctx"));
                var (sout, _, hd) = ReadRows(Path.Combine(cache, $"c{c}.v{v}.sout"));
                var tout = keep ? null : ReadRows(Path.Combine(cache, $"c{c}.v{v}.tout")).Rows;
                (hidden, width) = (hd, qd);
                float scale = keep ? keepWeight : 1f;
                var row = new float[hd];
                for (int r = 0; r < n; r++)
                {
                    bool fitted = tout is not null && decisive[c].Contains(r);
                    for (int i = 0; i < hd; i++)
                    {
                        row[i] = fitted ? tout![r * hd + i] - sout[r * hd + i] : 0f;
                    }
                    if (tout is not null && suppression is not null && suppression.Apply(c, r, sout.AsSpan(r * hd, hd), row))
                    {
                        fitted = true;
                    }
                    for (int i = 0; i < hd; i++)
                    {
                        gap += fitted ? (double)row[i] * row[i] : 0;
                        targets.Add(row[i] * scale);
                    }
                    for (int i = 0; i < qd; i++) keys.Add(sctx[r * qd + i] * scale);
                    gapRows += fitted ? 1 : 0;
                    rows++;
                }
            }
            var solveClock = Stopwatch.StartNew();
            var (delta, explained, onGpu) = LeastSquares.FitMinimumNormUpdate(targets.ToArray(), keys.ToArray(), rows, hidden, width, ridge);
            var o = plan.Layers[layer].Attention!.OProj;
            if (basePatch is not null && basePatch.TryGet(o.ObjectId, o.TensorName, out var earlier))
            {
                for (int i = 0; i < delta.Length; i++) delta[i] += earlier!.Delta[i];
            }
            var baseW = weights.Matrix(o, hidden, width).Data;
            double dn = Math.Sqrt(delta.Sum(x => (double)x * x)), wn = Math.Sqrt(baseW.Sum(x => (double)x * x));
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"layer {layer} ({group.Count()} visit{(group.Count() == 1 ? "" : "s")}): {rows} rows ({gapRows} fitted), gap rms {Math.Sqrt(gap / Math.Max(1, gapRows) / hidden):F4}, explained {explained:P1}, |delta|/|W| {dn / wn:P1} ({(onGpu ? "GPU" : "CPU")}, {solveClock.Elapsed.TotalSeconds:F0}s)"));
            entries.Add(new WeightPatchEntry(o.ObjectId, o.TensorName, store.Resolve(o).Shape, delta));
        }
        if (suppression is not null)
        {
            Console.WriteLine($"suppression: {suppression.Rows} row-visits pushed the --suppress words and were given a step away");
        }
        if (basePatch is not null)
        {
            entries.AddRange(basePatch.Entries.Where(e => !entries.Any(x => x.Key == e.Key)));
        }
        entries = ProtectIfAsked(dir, args, container, store, entries);
        WeightPatch.Save(outPath, entries, Path.GetFileName(Path.TrimEndingDirectorySeparator(dir)));
        Console.WriteLine($"saved {outPath}");
        return ExitOk;
    }

    // distil ask <container> --questions <file> [--patch <p>] [--teacher <messages.json>] [--effort none] [--think] [--max-tokens 300]
    private static int DistilAsk(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil ask requires a container directory");
        string questions = OptionValue(args, "--questions") ?? throw new CliException("--questions <file> is required (one a line)");
        var teacher = TeacherMessages(args, required: false);
        var patch = OptionValue(args, "--patch") is { } p ? WeightPatch.Load(p) : null;
        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var stop = ResolveStopTokens(dir, tokenizer);
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, _) = DistilEngine(store, container, args, patch);
        using var _s = session;
        foreach (string q in Lines(questions))
        {
            var ids = Greedy(engine, PromptIds(template, tokenizer, teacher, q, HasOption(args, "--think"), EffortVariables(args)), stop,
                IntOption(args, "--max-tokens", 300));
            Console.WriteLine($"Q: {q}\n  {OneLine(tokenizer.Decode(ids), 900)}\n");
        }
        return ExitOk;
    }

    // distil locate <container> --cases <cases.jsonl> --teacher <messages.json> [--out <tsv>] [--effort none] [--think]
    //   each case: {"name", "q", "force": text the reply is forced up to, "yes": word, "no": word};
    //   the measure is logit(yes) - logit(no) at the forced position.
    private static int DistilLocate(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil locate requires a container directory");
        string casesPath = OptionValue(args, "--cases") ?? throw new CliException("--cases <cases.jsonl> is required");
        string outPath = OptionValue(args, "--out") ?? "locate.tsv";
        var teacher = TeacherMessages(args);
        bool thinking = HasOption(args, "--think");
        var variables = EffortVariables(args);
        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        var rt = new GenericRuntime(plan, store, null, WeightWorkingSet.Lean);
        int visits = plan.Schedule.Count;
        Console.Error.WriteLine($"locate runs the row path on the CPU: {visits} visits x 2 parts x 2 runs a case");

        int FirstNew(string prefix, string word)
        {
            var a = tokenizer.EncodeToIds(prefix);
            var b = tokenizer.EncodeToIds(prefix + word);
            int i = 0;
            while (i < a.Count && i < b.Count && a[i] == b[i]) i++;
            return b[i];
        }
        float[] Logits(Tensor2D h) => rt.FinalNormAndHead(h).Row(0).ToArray();
        int Prefill(IReadOnlyList<int> ids)
        {
            rt.ResetSession();
            for (int i = 0; i < ids.Count - 1; i++) rt.StepForward(ids[i]);
            return ids[^1];
        }
        string Top(float[] l) => string.Join(",", Enumerable.Range(0, l.Length).OrderByDescending(i => l[i]).Take(3).Select(i => tokenizer.Decode(new[] { i })));

        using var output = new StreamWriter(outPath);
        output.WriteLine("case\tvisit\tlayer\tpass\tpart\tclean\tzeroed\tpatched\tteacher");
        foreach (var line in File.ReadAllLines(casesPath).Where(l => l.Trim().Length > 0))
        {
            var c = JsonDocument.Parse(line).RootElement;
            string name = c.GetProperty("name").GetString()!, q = c.GetProperty("q").GetString()!, force = c.GetProperty("force").GetString()!;
            var clock = Stopwatch.StartNew();
            string student = template.Apply([new ChatMessage("user", q)], thinking, null, variables) + force;
            string teacherText = template.Apply(teacher.Append(new ChatMessage("user", q)).ToList(), thinking, null, variables) + force;
            var sIds = tokenizer.EncodeToIds(student);
            var tIds = tokenizer.EncodeToIds(teacherText);
            int yes = FirstNew(student, c.GetProperty("yes").GetString()!), no = FirstNew(student, c.GetProperty("no").GetString()!);
            double M(float[] l) => l[yes] - l[no];

            var teacherParts = new Dictionary<(int, VisitPart), float[]>();
            int tLast = Prefill(tIds);
            rt.VisitPartHook = (v, part, x) => { teacherParts[(v, part)] = (float[])x.Clone(); return null; };
            var tLogits = Logits(rt.StepForward(tLast));
            rt.VisitPartHook = null;

            int last = Prefill(sIds);
            var state = rt.SaveRowState();
            var clean = Logits(rt.StepForward(last));
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{name}: yes '{tokenizer.Decode(new[] { yes })}' no '{tokenizer.Decode(new[] { no })}'  clean {M(clean):F2} [{Top(clean)}]  teacher {M(tLogits):F2} [{Top(tLogits)}]"));
            foreach (var part in new[] { VisitPart.Attention, VisitPart.Ffn })
            {
                for (int v = 0; v < visits; v++)
                {
                    int at = v;
                    rt.RestoreRowState(state);
                    rt.VisitPartHook = (i, p, x) => i == at && p == part ? new float[x.Length] : null;
                    double zeroed = M(Logits(rt.StepForward(last)));
                    rt.RestoreRowState(state);
                    rt.VisitPartHook = (i, p, x) => i == at && p == part ? teacherParts[(i, p)] : null;
                    double patched = M(Logits(rt.StepForward(last)));
                    rt.VisitPartHook = null;
                    var visit = plan.Schedule[v];
                    output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"{name}\t{v}\t{visit.Layer}\t{visit.Pass}\t{part}\t{M(clean):F3}\t{zeroed:F3}\t{patched:F3}\t{M(tLogits):F3}"));
                }
                output.Flush();
            }
            Console.WriteLine($"  done in {clock.Elapsed.TotalSeconds:F0}s");
        }
        Console.WriteLine($"wrote {outPath}");
        return ExitOk;
    }

    // bake-patch <container> <patch.safetensors> [--dry-run]
    // bake-patch <container> --restore <originals.bin>
    //   writes each patched tensor as (weight + delta) in place: BF16 rounded to
    //   nearest even; NVFP4 (FP4 codes with an E4M3 {name}_scale) rounded to the
    //   nearest code of each block, its tensor scale kept (Nvfp4.AddInPlace).
    //   Keeps the original bytes beside the patch (<patch>.originals.bin) and
    //   rewrites the index's segment hashes.
    private static int BakePatch(string[] args)
    {
        string root = Arg(args, 0) ?? throw new CliException("bake-patch requires a container directory");
        bool dryRun = HasOption(args, "--dry-run");
        string? restore = OptionValue(args, "--restore");
        string? patchPath = restore is null ? (Arg(args, 1) ?? throw new CliException("bake-patch requires a patch file")) : null;
        var indexPath = Path.Combine(root, "index.json");
        var index = JsonNode.Parse(File.ReadAllText(indexPath))!.AsObject();
        var reps = index["representations"]!.AsObject();

        // Per tensor key: the bytes to write (restore) or the delta to add (bake).
        var originalsIn = new Dictionary<string, byte[]>();
        if (restore is not null)
        {
            using var b = new BinaryReader(File.OpenRead(restore));
            for (int n = b.ReadInt32(), i = 0; i < n; i++)
            {
                string key = b.ReadString();
                originalsIn[key] = b.ReadBytes(b.ReadInt32());
            }
        }
        var patch = patchPath is null ? null : WeightPatch.Load(patchPath);
        var keys = patch is not null ? patch.Entries.Select(e => (e.ObjectId, e.TensorName)).ToList()
            : originalsIn.Keys.Select(k => (k[..k.IndexOf('/')], k[(k.IndexOf('/') + 1)..])).ToList();

        static float Bf16(ushort b) => BitConverter.Int32BitsToSingle(b << 16);
        static ushort ToBf16(float f)
        {
            uint u = (uint)BitConverter.SingleToInt32Bits(f);
            return (ushort)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
        }

        var originals = new List<(string Key, byte[] Bytes)>();
        foreach (var group in keys.GroupBy(k => k.Item1))
        {
            var rep = reps.FirstOrDefault(r => r.Value!["object"]!.GetValue<string>() == group.Key);
            if (rep.Value is null) throw new CliException($"the container has no object '{group.Key}'");
            string segment = Path.Combine(root, rep.Value["segment"]!.GetValue<string>());
            using (var file = new FileStream(segment, FileMode.Open, dryRun ? FileAccess.Read : FileAccess.ReadWrite, FileShare.Read))
            {
                var lenBytes = new byte[8];
                file.ReadExactly(lenBytes);
                long headerLength = BitConverter.ToInt64(lenBytes);
                var header = new byte[headerLength];
                file.ReadExactly(header);
                long payloadStart = 8 + headerLength;
                var tensors = JsonDocument.Parse(header).RootElement.GetProperty("tensors").EnumerateArray()
                    .ToDictionary(t => t.GetProperty("name").GetString()!, t => t);
                foreach (var (objectId, tensorName) in group)
                {
                    string key = objectId + "/" + tensorName;
                    var t = tensors.TryGetValue(tensorName, out var found) ? found : throw new CliException($"{key} is not in {segment}");
                    string dtype = t.GetProperty("dtype").GetString()!;
                    long offset = t.GetProperty("offset").GetInt64(), len = t.GetProperty("len").GetInt64();
                    var bytes = new byte[len];
                    file.Position = payloadStart + offset;
                    file.ReadExactly(bytes);
                    if (restore is not null)
                    {
                        if (originalsIn[key].Length != len) throw new CliException($"{key}: {originalsIn[key].Length} bytes kept, {len} stored");
                        bytes = originalsIn[key];
                        Console.WriteLine($"{key}: restored");
                    }
                    else if (dtype == "FP4")
                    {
                        patch!.TryGet(objectId, tensorName, out var entry);
                        string scaleName = tensorName + "_scale";
                        if (!tensors.TryGetValue(scaleName, out var st) || st.GetProperty("dtype").GetString() != "F8_E4M3")
                            throw new CliException($"{key} is FP4 without an E4M3 {scaleName} beside it; only NVFP4 is written in place, not MXFP4");
                        var shape = t.GetProperty("shape").EnumerateArray().Select(x => x.GetInt64()).ToArray();
                        if (shape.Length != 2 || shape[0] * shape[1] != entry!.Delta.LongLength)
                            throw new CliException($"{key}: [{string.Join(", ", shape)}] for {entry!.Delta.Length} deltas");
                        int rows = checked((int)shape[0]), cols = checked((int)shape[1]);
                        long scaleOffset = st.GetProperty("offset").GetInt64(), scaleLen = st.GetProperty("len").GetInt64();
                        var scales = new byte[scaleLen];
                        file.Position = payloadStart + scaleOffset;
                        file.ReadExactly(scales);
                        float global = 1f;
                        if (tensors.TryGetValue(tensorName + "_scale_2", out var gt))
                        {
                            var gb = new byte[gt.GetProperty("len").GetInt64()];
                            file.Position = payloadStart + gt.GetProperty("offset").GetInt64();
                            file.ReadExactly(gb);
                            var gdt = DtypeExtensions.FromLabel(gt.GetProperty("dtype").GetString()!);
                            var gv = BitPattern.WidenToF32(gdt, gb);
                            if (gv.Length != 1) throw new CliException($"{key}: {tensorName}_scale_2 holds {gv.Length} values, not one");
                            global = gv[0];
                        }
                        originals.Add((key, (byte[])bytes.Clone()));
                        originals.Add((objectId + "/" + scaleName, (byte[])scales.Clone()));
                        Nvfp4.AddResult r;
                        try
                        {
                            r = Nvfp4.AddInPlace(bytes, scales, global, rows, cols, entry.Delta);
                        }
                        catch (SafetensorsException e)
                        {
                            throw new CliException($"{key}: {e.Message}");
                        }
                        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                            $"{key}: |delta| {Math.Sqrt(r.Wanted):F3} ({Math.Sqrt(r.Wanted / Math.Max(r.Weight, 1e-30)):P1} of |W|); NVFP4 rounding loses {Math.Sqrt(r.Missed / Math.Max(r.Wanted, 1e-30)):P1} of it ({r.Changed} codes changed, {r.Rescaled} block scales raised, {r.Clamped} values held at their block's largest)"));
                        if (r.Missed > 0.25 * r.Wanted)
                        {
                            Console.WriteLine($"  most of this delta is smaller than half an NVFP4 step, so rounding to the nearest code drops it; the patch keeps all of it");
                        }
                        if (!dryRun)
                        {
                            file.Position = payloadStart + scaleOffset;
                            file.Write(scales);
                        }
                    }
                    else if (dtype == "F32")
                    {
                        // F32 (a create-model container, a widened one): the sum is stored exactly as f32 holds it.
                        patch!.TryGet(objectId, tensorName, out var entry);
                        if (len != entry!.Delta.LongLength * 4) throw new CliException($"{key}: {len} bytes for {entry.Delta.Length} deltas");
                        originals.Add((key, (byte[])bytes.Clone()));
                        double want = 0, w2 = 0;
                        for (int i = 0; i < entry.Delta.Length; i++)
                        {
                            float w = BitConverter.ToSingle(bytes, i * 4), d = entry.Delta[i];
                            want += (double)d * d; w2 += (double)w * w;
                            BitConverter.TryWriteBytes(bytes.AsSpan(i * 4, 4), w + d);
                        }
                        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                            $"{key}: |delta| {Math.Sqrt(want):F3} ({Math.Sqrt(want / Math.Max(w2, 1e-30)):P1} of |W|), stored as F32"));
                    }
                    else
                    {
                        if (dtype != "BF16") throw new CliException($"{key} is {dtype}; only F32, BF16 and NVFP4 are written in place");
                        patch!.TryGet(objectId, tensorName, out var entry);
                        if (len != entry!.Delta.LongLength * 2) throw new CliException($"{key}: {len} bytes for {entry.Delta.Length} deltas");
                        originals.Add((key, (byte[])bytes.Clone()));
                        double want = 0, miss = 0, w2 = 0;
                        for (int i = 0; i < entry.Delta.Length; i++)
                        {
                            float w = Bf16(BitConverter.ToUInt16(bytes, i * 2)), d = entry.Delta[i];
                            ushort nb = ToBf16(w + d);
                            double got = Bf16(nb) - w;
                            want += (double)d * d; miss += (got - d) * (got - d); w2 += (double)w * w;
                            BitConverter.TryWriteBytes(bytes.AsSpan(i * 2, 2), nb);
                        }
                        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                            $"{key}: |delta| {Math.Sqrt(want):F3} ({Math.Sqrt(want / w2):P1} of |W|); BF16 rounding loses {Math.Sqrt(miss / Math.Max(want, 1e-30)):P1} of it"));
                    }
                    if (!dryRun)
                    {
                        file.Position = payloadStart + offset;
                        file.Write(bytes);
                    }
                }
                if (dryRun) continue;
                file.Flush();
                file.Position = 0;
                rep.Value["segment_sha256"] = Convert.ToHexStringLower(SHA256.HashData(file));
                file.Position = payloadStart;
                rep.Value["payload_sha256"] = Convert.ToHexStringLower(SHA256.HashData(file));
            }
            Console.WriteLine($"{segment}: hashes updated");
        }
        if (dryRun)
        {
            return ExitOk;
        }
        if (patchPath is not null)
        {
            var backup = Path.ChangeExtension(patchPath, ".originals.bin");
            using var w = new BinaryWriter(File.Create(backup));
            w.Write(originals.Count);
            foreach (var (key, bytes) in originals)
            {
                w.Write(key);
                w.Write(bytes.Length);
                w.Write(bytes);
            }
            Console.WriteLine($"originals kept in {backup} (bake-patch {root} --restore {backup} puts them back)");
        }
        File.WriteAllText(indexPath, index.ToJsonString());
        Console.WriteLine("index.json rewritten");
        return ExitOk;
    }
}
