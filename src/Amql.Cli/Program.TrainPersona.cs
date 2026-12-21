using System.Globalization;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Persona;
using Amql.Train;

namespace Amql.Cli;

// ── train --persona <spec>: a persona trained into the weights (docs/persona-vectors.md, sections 4 and 5) ──
//
//   amql-cli train <container> --data <file> --out <run> --persona <spec.persona.json>
//     [--persona-mode pin|counter] [--persona-share 0.25] [--persona-lambda 1] [--persona-mu 1]
//     [--persona-taps 12,18] [--persona-hold both|offset|loss|none] [--persona-hold-gain 0.5] [--persona-hold-max 2]
//     [--persona-measure-every 10] [--persona-gate] [--persona-max-tokens 64] [--think] [--effort <e>]

internal static partial class Program
{
    private static readonly string[] PersonaFixedOptions =
        ["--persona", "--persona-mode", "--persona-share", "--persona-taps", "--persona-hold", "--persona-max-tokens", "--persona-data",
         "--persona-teacher-scale", "--persona-samples"];

    private static readonly string[] PersonaOptionNames =
    [
        "--persona", "--persona-mode", "--persona-share", "--persona-lambda", "--persona-mu", "--persona-taps", "--persona-hold",
        "--persona-hold-gain", "--persona-hold-max", "--persona-measure-every", "--persona-gate", "--persona-max-tokens", "--persona-data",
        "--persona-teacher-scale", "--persona-samples",
    ];

    /// <summary>The persona options of a new run, or a resumed one's with what may change (λ, μ, the hold's gain and
    /// limit, the measuring interval, the gate). Null, and nothing set, without <c>--persona</c>.</summary>
    private static void PersonaOptionsFrom(string[] args, TrainOptions o, bool resumed)
    {
        if (resumed)
        {
            foreach (var name in PersonaFixedOptions.Where(n => HasOption(args, n)))
            {
                throw new CliException($"{name} cannot change on a resumed run (the persona's base projections were taken with it): start a new run instead");
            }
        }
        else if (OptionValue(args, "--persona") is { } spec)
        {
            o.Persona = new PersonaOptions
            {
                Spec = Path.GetFullPath(spec),
                Mode = OptionValue(args, "--persona-mode") switch
                {
                    null or "pin" => PersonaMode.Pin,
                    "counter" => PersonaMode.Counter,
                    "data" => PersonaMode.Data,
                    "teacher" => PersonaMode.Teacher,
                    var m => throw new CliException($"--persona-mode {m}: pin, counter, data or teacher"),
                },
                Data = OptionValue(args, "--persona-data") is { } pd ? Path.GetFullPath(pd) : null,
                TeacherScale = OptionValue(args, "--persona-teacher-scale") switch
                {
                    null => 1,
                    "auto" => throw new CliException("--persona-teacher-scale auto asks a judge for the largest coherent scale: not built yet; give a number in (0, 1]"),
                    var ts => double.Parse(ts, CultureInfo.InvariantCulture),
                },
                Samples = IntOption(args, "--persona-samples", 4),
                MaxNewTokens = IntOption(args, "--persona-max-tokens", 64),
                Share = DoubleOption(args, "--persona-share", 0.25),
                Hold = OptionValue(args, "--persona-hold") switch
                {
                    null or "both" => PersonaHold.Both,
                    "offset" => PersonaHold.Offset,
                    "loss" => PersonaHold.Loss,
                    "none" => PersonaHold.None,
                    var h => throw new CliException($"--persona-hold {h}: both, offset, loss or none"),
                },
                LossTaps = OptionValue(args, "--persona-taps") is { } taps
                    ? taps.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(t => int.Parse(t, CultureInfo.InvariantCulture)).ToList()
                    : [],
            };
            if (!(o.Persona.Share > 0 && o.Persona.Share <= 1))
            {
                throw new CliException("--persona-share takes a share of --accumulate in (0, 1]: at least one persona micro-batch a step");
            }
            if ((o.Persona.Mode == PersonaMode.Data) != (o.Persona.Data is not null))
            {
                throw new CliException(o.Persona.Data is null
                    ? "--persona-mode data trains on the steered base's replies: give them with --persona-data <file> (persona generate makes it)"
                    : "--persona-data is for --persona-mode data");
            }
            if (o.Persona.Mode != PersonaMode.Teacher && (HasOption(args, "--persona-teacher-scale") || HasOption(args, "--persona-samples")))
            {
                throw new CliException("--persona-teacher-scale and --persona-samples are for --persona-mode teacher");
            }
            if (!(o.Persona.TeacherScale > 0 && o.Persona.TeacherScale <= 1) || o.Persona.Samples < 1 || o.Persona.MaxNewTokens < 1)
            {
                throw new CliException("--persona-teacher-scale takes (0, 1] (a student is not expected to go past its teacher); --persona-samples and --persona-max-tokens at least 1");
            }
        }
        else
        {
            foreach (var name in PersonaOptionNames.Where(n => HasOption(args, n)))
            {
                throw new CliException($"{name} is for a run with a persona: name the spec with --persona <file.persona.json>");
            }
            return;
        }
        var p = o.Persona;
        if (p is null)
        {
            foreach (var name in PersonaOptionNames.Where(n => HasOption(args, n)))
            {
                throw new CliException($"{name}: this run has no persona");
            }
            return;
        }
        p.Lambda = DoubleOption(args, "--persona-lambda", p.Lambda);
        p.Mu = DoubleOption(args, "--persona-mu", p.Mu);
        p.HoldGain = DoubleOption(args, "--persona-hold-gain", p.HoldGain);
        p.HoldMax = DoubleOption(args, "--persona-hold-max", p.HoldMax);
        p.MeasureEvery = IntOption(args, "--persona-measure-every", p.MeasureEvery);
        if (HasOption(args, "--persona-gate")) p.Gate = true;
        if (p.Lambda < 0 || p.Mu < 0 || p.HoldGain < 0 || p.HoldMax < 0 || p.MeasureEvery < 0)
        {
            throw new CliException("--persona-lambda, --persona-mu, --persona-hold-gain, --persona-hold-max and --persona-measure-every are 0 or more");
        }
    }

    /// <summary>What cannot run with a persona, by name (docs/persona-vectors.md, section 5; docs/training.md,
    /// "What runs together").</summary>
    private static void PersonaRefusals(string[] args, TrainOptions o, bool streamed, bool classify)
    {
        if (o.Persona is null) return;
        string? why = TensorParallelRequested(args) ? "--tp / --tp-local: the persona's taps are read on one node's whole residual"
            : o.DataParallel is not null ? "--dp / --dp-local: the persona's passes and its controller are built for one node"
            : streamed ? "--stream: the persona's passes read the residual between layers the stream does not keep"
            : classify ? "--classify: not built with the persona's passes"
            : o.Nvfp4Native ? "--nvfp4 native: not tested with the persona's passes (NVFP4-aware, the default for NVFP4 containers, is)"
            : o.Teacher is not null ? "--teacher to another model: the persona's teacher is the steered base (--persona-mode teacher), one teacher a run"
            : o.Optimizer == Optimizer.Sven ? "--optimizer sven: Sven solves one residual a micro-batch, not a loss beside it"
            : null;
        if (why is not null)
        {
            throw new CliException($"--persona with {why}");
        }
    }

    /// <summary>
    /// The persona of a run: its spec (refused unless the rules accept it with its vectors, and on a resume unless its
    /// hash is the run's), its plan on this model, and its anchors: the persona and neutral prompts rendered with the
    /// chat template and answered greedily by the model at the weights the run starts from (or read back on a resume).
    /// </summary>
    private static PersonaTrainer? OpenPersona(string[] args, TrainState state, string outDir, bool resume, TrainableModel model,
        HfTokenizer tokenizer, string tokenizerDir, Amql.Inference.ComponentOpPlan componentPlan, Amql.Vindex3.OperandStore store,
        Amql.Inference.WeightPatch? startPatch, DisposeAll owned, Action<string, object> log, string? baseWeights = null)
    {
        var o = state.Options;
        if (o.Persona is not { } p) return null;
        var spec = LoadPersonaSpec(p.Spec);
        string vectorsPath = VectorsPath(p.Spec, spec);
        if (OptionValue(args, "--confine") is { } confine)
        {
            // A spec a client sent (a server's run): nothing it names may reach outside the folder.
            string root = Path.GetFullPath(confine);
            var problems = PersonaPaths.ConfinementProblems(spec, p.Spec, root);
            if (!PersonaPaths.IsInside(root, vectorsPath)) problems.Add($"the vectors file ({vectorsPath}) is outside --confine {root}");
            if (p.Data is { } dataFile && !PersonaPaths.IsInside(root, dataFile)) problems.Add($"--persona-data ({dataFile}) is outside --confine {root}");
            if (problems.Count > 0)
            {
                throw new CliException("the persona cannot run confined: " + string.Join("; ", problems));
            }
        }
        if (!File.Exists(vectorsPath))
        {
            throw new CliException($"{vectorsPath}: the persona has no vectors yet (persona extract first)");
        }
        if (spec.Vectors?.Sha256 is not { Length: > 0 } recorded)
        {
            throw new CliException($"{p.Spec} records no vectors.sha256: training reads only the vectors file extraction recorded (run persona extract)");
        }
        if (PersonaVectors.FileHash(vectorsPath) != recorded)
        {
            throw new CliException($"{vectorsPath} is not the vectors file the spec records (its hash differs): run persona extract again");
        }
        var vectors = PersonaVectors.Load(vectorsPath);
        var check = PersonaRules.Validate(spec, null, vectors);
        PrintCheck(check);
        if (!check.Ok)
        {
            throw new CliException("the persona spec is refused (above): nothing trained");
        }
        string hash = spec.Hash(), vectorsHash = PersonaVectors.FileHash(vectorsPath);
        if (resume)
        {
            if (hash != p.SpecHash)
            {
                throw new CliException($"{p.Spec} is a different persona from the one this run started with (hash {p.SpecHash} → {hash}); " +
                                       "only its accepted bands may change on a resume");
            }
            if (vectorsHash != p.VectorsHash)
            {
                throw new CliException($"{vectorsPath} changed since the run started: start a new run with the new vectors");
            }
            if (p.BaseWeights is not null && baseWeights is not null && p.BaseWeights != baseWeights)
            {
                throw new CliException("the container's weights or the --patch under the run changed since it started: its anchors and base projections " +
                                       "are the old model's; start a new run");
            }
        }
        else
        {
            p.SpecHash = hash;
            p.VectorsHash = vectorsHash;
            p.BaseWeights = baseWeights;
            string runJson = Path.Combine(outDir, "run.json");
            if (File.Exists(runJson) && JsonNode.Parse(File.ReadAllText(runJson)) is JsonObject run && run["persona"] is JsonObject record)
            {
                record["hash"] = hash;
                record["vectors"] = vectorsHash;
                File.WriteAllText(runJson, run.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
            }
        }
        PersonaPlan plan;
        try
        {
            plan = PersonaPlan.Build(spec, vectors, model.TapCount, model.Plan.HiddenSize, p.Hold, p.LossTaps.Count > 0 ? p.LossTaps : null);
        }
        catch (PersonaSpecException e)
        {
            throw new CliException(e.Message);
        }
        p.LossTaps = plan.LossTaps.ToList();

        string anchorsPath = Path.Combine(outDir, PersonaTrainer.AnchorsDir, PersonaAnchorMaker.File);
        List<PersonaAnchor> anchors;
        if (resume)
        {
            anchors = PersonaAnchorMaker.Load(anchorsPath);
        }
        else
        {
            anchors = MakePersonaAnchors(args, p, spec, model, tokenizer, tokenizerDir, o);
            PersonaAnchorMaker.Save(anchorsPath, anchors);
        }
        // Mode data: the steered base's replies (persona generate), rendered as the anchors are; kept for resumes.
        List<PersonaAnchor>? data = null;
        if (p.Mode == PersonaMode.Data)
        {
            string dataPath = Path.Combine(outDir, PersonaTrainer.AnchorsDir, "data.jsonl");
            data = resume ? PersonaAnchorMaker.Load(dataPath) : MakePersonaData(args, p, model, tokenizer, tokenizerDir, o);
            if (!resume) PersonaAnchorMaker.Save(dataPath, data);
        }
        // Mode teacher: the student samples the persona prompts; the base steered by the persona grades every token.
        PersonaRollouts? rollouts = null;
        if (p.Mode == PersonaMode.Teacher)
        {
            // Rule 4 at the steering taps before the teacher (a second model) is loaded.
            try
            {
                plan.CheckSteeringTaps();
            }
            catch (PersonaSpecException e)
            {
                throw new CliException(e.Message);
            }
            rollouts = OpenPersonaTeacher(p, plan, anchors, model, componentPlan, store, startPatch, tokenizer, tokenizerDir, o, owned, log);
        }
        Console.WriteLine($"persona:   {Path.GetFileName(p.Spec)} ({p.Mode.ToString().ToLowerInvariant()}, hold {p.Hold.ToString().ToLowerInvariant()}), " +
                          $"loss taps {string.Join(",", plan.LossTaps)}, λ {p.Lambda:G3}, μ {p.Mu:G3}; {anchors.Count(a => !a.HeldOut)} anchors trained on, " +
                          $"{anchors.Count(a => a.HeldOut)} held out; traits {string.Join(", ", plan.Traits.Select((t, i) => $"{t} {plan.Targets[i]:+0.##;-0.##;0}{(plan.Held[i] ? " (held)" : "")}"))}");
        try
        {
            return new PersonaTrainer(plan, anchors, outDir, data, rollouts);
        }
        catch (PersonaSpecException e)
        {
            throw new CliException(e.Message);
        }
    }

    private static List<PersonaAnchor> MakePersonaAnchors(string[] args, PersonaOptions p, PersonaSpec spec, TrainableModel model, HfTokenizer tokenizer,
        string tokenizerDir, TrainOptions o)
    {
        var template = ChatTemplate.Load(tokenizerDir) ?? throw new CliException("the container has no chat template: a persona's anchors are chat exchanges");
        var stop = ResolveStopTokens(tokenizerDir, tokenizer);
        bool thinking = HasOption(args, "--think");
        var variables = EffortVariables(args);
        int? turnEnd = TurnEndToken(template, tokenizer, stop, thinking, variables);
        var prompts = new List<PersonaAnchorMaker.Prompt>();
        void Add(string? file, bool neutral)
        {
            if (file is null) return;
            var all = SpecPrompts(p.Spec, file);
            var (train, held) = PersonaGenerate.Split(all, spec);
            foreach (var (ex, heldOut) in train.Select(e => (e, false)).Concat(held.Select(e => (e, true))))
            {
                var (ids, span) = RenderPersonaPrompt(template, tokenizer, ex.System, ex.Prompt, thinking, variables);
                prompts.Add(new PersonaAnchorMaker.Prompt(ids, ex.Reply is { } r ? GivenReply(tokenizer, r, turnEnd) : null, neutral, heldOut, span));
            }
        }
        Add(spec.Prompts?.Persona, neutral: false);
        Add(spec.Prompts?.Neutral, neutral: true);
        if (prompts.Count(q => !q.Neutral) == 0)
        {
            throw new CliException("the spec names no persona prompts (prompts.persona): the persona has nothing to train on");
        }
        int maxTokens = p.MaxNewTokens;
        Console.WriteLine($"persona:   answering {prompts.Count} prompts with the model's own greedy replies (up to {maxTokens} tokens) …");
        // The lead between prompt and reply as the persona tools give it (an empty reasoning block where the model would think).
        int[] Lead(int[] prompt, float[] logits) =>
            ReplyLead(template, tokenizer, logits, tokenizer.Decode(prompt.ToList()), thinking, variables).ToArray();
        return MakeAnchors(() => PersonaAnchorMaker.Make(model, prompts, Lead, stop, maxTokens, o.SeqLen, Math.Max(1, o.Batch),
            n => { if (n % 50 == 0 || n == prompts.Count) Console.WriteLine($"persona:   {n}/{prompts.Count} answered"); }));
    }

    private static List<PersonaAnchor> MakeAnchors(Func<List<PersonaAnchor>> make)
    {
        try
        {
            return make();
        }
        catch (InvalidOperationException e)
        {
            throw new CliException($"persona: {e.Message}; shorten the prompt or raise --seq-len (anchors take half of it for the prompt)");
        }
    }

    /// <summary>A persona exchange rendered with the chat template as a prompt, and the span of the user's own text in
    /// it (what differs from the same exchange with that text empty), where a long prompt is shortened.</summary>
    private static (int[] Ids, (int, int) Span) RenderPersonaPrompt(ChatTemplate template, HfTokenizer tokenizer, string? system, string prompt,
        bool thinking, IReadOnlyDictionary<string, System.Text.Json.JsonElement>? variables)
    {
        var messages = new List<ChatMessage>();
        if (system is { } s) messages.Add(new ChatMessage("system", s));
        messages.Add(new ChatMessage("user", prompt));
        var ids = tokenizer.EncodeToIds(template.Apply(messages, thinking, null, variables)).ToArray();
        messages[^1] = new ChatMessage("user", "");
        var empty = tokenizer.EncodeToIds(template.Apply(messages, thinking, null, variables)).ToArray();
        int head = 0;
        while (head < ids.Length && head < empty.Length && ids[head] == empty[head]) head++;
        int tail = 0;
        while (tail < ids.Length - head && tail < empty.Length - head && ids[^(tail + 1)] == empty[^(tail + 1)]) tail++;
        return (ids, (head, ids.Length - head - tail));
    }

    /// <summary>The token the chat template closes an assistant turn with (one of the stop tokens: the first after the
    /// reply in a rendered exchange), or null when it closes with none. Every anchor and data reply ends with it, as a
    /// greedy reply ends with the stop token it stopped on.</summary>
    private static int? TurnEndToken(ChatTemplate template, HfTokenizer tokenizer, IReadOnlySet<int> stop, bool thinking,
        IReadOnlyDictionary<string, System.Text.Json.JsonElement>? variables)
    {
        try
        {
            var open = tokenizer.EncodeToIds(template.Apply([new ChatMessage("user", "u")], thinking, null, variables)).ToArray();
            var closed = tokenizer.EncodeToIds(template.Apply([new ChatMessage("user", "u"), new ChatMessage("assistant", "x")], thinking, null, variables)).ToArray();
            int i = 0;
            while (i < open.Length && i < closed.Length && open[i] == closed[i]) i++;
            for (; i < closed.Length; i++)
            {
                if (stop.Contains(closed[i])) return closed[i];
            }
        }
        catch (ChatTemplateException)
        {
        }
        return null;
    }

    /// <summary>A given reply (an anchor's own or a data completion) as tokens, closed with the turn's end token.</summary>
    private static int[] GivenReply(HfTokenizer tokenizer, string text, int? turnEnd)
    {
        var ids = tokenizer.EncodeToIds(text).ToList();
        if (turnEnd is { } end && (ids.Count == 0 || ids[^1] != end)) ids.Add(end);
        return ids.ToArray();
    }

    /// <summary>Mode data's sequences: each {prompt, completion} line of <c>--persona-data</c> (persona generate's output:
    /// the steered base's replies the judge kept) rendered with the chat template, the lead added, the completion as the
    /// reply. Refused from an extraction-only folder (rule 6).</summary>
    private static List<PersonaAnchor> MakePersonaData(string[] args, PersonaOptions p, TrainableModel model, HfTokenizer tokenizer, string tokenizerDir,
        TrainOptions o)
    {
        try
        {
            ExtractionOnly.RefuseAsTrainingData(p.Data!);
        }
        catch (PersonaSpecException e)
        {
            throw new CliException(e.Message);
        }
        var template = ChatTemplate.Load(tokenizerDir) ?? throw new CliException("the container has no chat template: the persona's data are chat exchanges");
        bool thinking = HasOption(args, "--think");
        var variables = EffortVariables(args);
        int? turnEnd = TurnEndToken(template, tokenizer, ResolveStopTokens(tokenizerDir, tokenizer), thinking, variables);
        var prompts = new List<PersonaAnchorMaker.Prompt>();
        int line = 0;
        foreach (string raw in File.ReadLines(p.Data!))
        {
            line++;
            if (raw.Trim().Length == 0) continue;
            var node = JsonNode.Parse(raw) as JsonObject ?? throw new CliException($"{p.Data}:{line}: not a JSON object");
            if (node["prompt"]?.GetValue<string>() is not { } prompt || node["completion"]?.GetValue<string>() is not { Length: > 0 } completion)
            {
                throw new CliException($"{p.Data}:{line}: each line needs prompt and completion (persona generate writes them)");
            }
            var (ids, span) = RenderPersonaPrompt(template, tokenizer, node["system"]?.GetValue<string>(), prompt, thinking, variables);
            prompts.Add(new PersonaAnchorMaker.Prompt(ids, GivenReply(tokenizer, completion, turnEnd), false, false, span));
        }
        if (prompts.Count == 0) throw new CliException($"{p.Data} holds no replies");
        int[] Lead(int[] prompt, float[] logits) =>
            ReplyLead(template, tokenizer, logits, tokenizer.Decode(prompt.ToList()), thinking, variables).ToArray();
        Console.WriteLine($"persona:   {prompts.Count} steered replies from {p.Data}");
        return MakeAnchors(() => PersonaAnchorMaker.Make(model, prompts, Lead, new HashSet<int>(), int.MaxValue, o.SeqLen, Math.Max(1, o.Batch)));
    }

    /// <summary>Mode teacher's rollouts: an on-policy distiller (as <c>--teacher</c> runs) whose teacher is the base
    /// container, with the run's starting patch, steered to the persona's targets times the teacher scale; its prompts
    /// are the persona anchors' prompts that are not held out.</summary>
    private static PersonaRollouts OpenPersonaTeacher(PersonaOptions p, PersonaPlan plan, List<PersonaAnchor> anchors, TrainableModel model,
        Amql.Inference.ComponentOpPlan componentPlan, Amql.Vindex3.OperandStore store, Amql.Inference.WeightPatch? startPatch, HfTokenizer tokenizer,
        string tokenizerDir, TrainOptions o, DisposeAll owned, Action<string, object> log)
    {
        bool gpu = model.Backend is CudaBackend;
        var steering = plan.Steering(p.TeacherScale) ?? throw new CliException("mode teacher: every target is 0, so the steered base is the base itself");
        var teacher = TokenPolicy.Open(componentPlan, store, startPatch, gpu, steering);
        owned.Items.Add(teacher);
        if (gpu && teacher.Device != "gpu")
        {
            throw new CliException($"the device engine cannot run the steered teacher ({teacher.Refusal}); train with --device cpu to grade on the CPU");
        }
        var prompts = anchors.Where(a => !a.Neutral && !a.HeldOut)
            .Select(a => a.Tokens[..Array.IndexOf(a.Reply, true)]).Select(t => new TrainSequence(t, new bool[t.Length])).ToList();
        if (prompts.Count == 0) throw new CliException("mode teacher has no persona prompts to sample from (all held out?)");
        var options = new OnPolicyOptions { Samples = p.Samples, MaxNewTokens = Math.Min(p.MaxNewTokens, o.SeqLen - 1), SyncEvery = 1 };
        var distil = new OnPolicyDistiller(model, componentPlan, store, startPatch, teacher, prompts, ResolveStopTokens(tokenizerDir, tokenizer),
            o.SeqLen, o.Seed, gpu, options, log);
        owned.Items.Add(distil);
        if (gpu && distil.SamplerDevice != "gpu")
        {
            throw new CliException($"the device engine cannot run the student's sampler ({distil.SamplerRefusal}); train with --device cpu to sample on the CPU");
        }
        Console.WriteLine($"teacher:   the base steered to {p.TeacherScale:G3} of the persona's targets, on the {teacher.Device}; " +
                          $"{p.Samples} continuations of each of {prompts.Count} persona prompts, up to {options.MaxNewTokens} tokens");
        return new PersonaRollouts(prompts.Count, distil.Rollout);
    }

    /// <summary>A persona log line on the console, briefly (the log file has it all).</summary>
    private static void PrintPersona(string kind, JsonObject node)
    {
        static string F(JsonNode? n) => n is JsonValue v && v.TryGetValue(out double d) ? d.ToString("0.000", CultureInfo.InvariantCulture) : "-";
        switch (kind)
        {
            case "persona":
                Console.WriteLine($"  persona A {F(node["activation"])} B {F(node["behaviour"])}  " +
                                  string.Join("  ", node["traits"]!.AsArray().Select(t => $"{t!["trait"]}" +
                                      (t["z"] is not null ? $" z {F(t["z"])} in {F(t["inTolerance"])}" : "") +
                                      (t["zAbsolute"] is not null ? $" z(abs) {F(t["zAbsolute"])} in {F(t["inToleranceAbsolute"])}" : ""))));
                break;
            case "persona-eval":
                Console.WriteLine($"persona   held out (step {node["step"]}): " +
                                  string.Join("  ", node["traits"]!.AsArray().Select(t => $"{t!["trait"]} {F(t["taps"]![0]!["persona"])}{(t["ok"]!.GetValue<bool>() ? "" : " (out)")}")) +
                                  $"  norm ×{F(node["normRatio"]![0]!["persona"])}" + (node["inside"]!.GetValue<bool>() ? "  inside every band" : ""));
                break;
            case "persona-start":
                break;
            default:
                Console.WriteLine($"{kind,-9} {node.ToJsonString()}");
                break;
        }
    }

    /// <summary>
    /// <c>--lora-out &lt;dir&gt; [--lora-rank 8] [--lora-alpha 16]</c>: a finished run's patch as an amql-lora-v1 adapter
    /// for the model it started from (docs/persona-vectors.md, "Adapters and full-parameter training": a persona as a
    /// LoRA, say on the FFN down-projections chosen with <c>--train-only</c>, loadable beside other adapters). Each
    /// trained matrix's delta is factored by a truncated SVD; its relative reconstruction error is printed, and a
    /// trained 1-D weight (a norm's scale) is named, since an adapter cannot carry it.
    /// </summary>
    private static void TrainedAsLora(string[] args, string patchPath)
    {
        if (OptionValue(args, "--lora-out") is not { } outDir)
        {
            return;
        }
        var report = LoraWriter.SaveAsLora(patchPath, outDir, IntOption(args, "--lora-rank", 8), DoubleOption(args, "--lora-alpha", 16));
        double worst = report.Targets.Max(t => t.ReconstructionError);
        Console.WriteLine($"lora:     {report.OutDir}: {report.Targets.Count} matrices at rank {report.Rank} (scale {report.Scale:0.###}); " +
                          $"largest relative reconstruction error {worst:0.###e+00}");
        foreach (var note in report.Skipped)
        {
            Console.WriteLine($"lora:     not in the adapter (the patch has it): {note}");
        }
    }

    /// <summary>What a run opened for its persona (the steered teacher, the distiller), disposed newest first.</summary>
    private sealed class DisposeAll : IDisposable
    {
        public List<IDisposable> Items { get; } = new();

        public void Dispose()
        {
            for (int i = Items.Count - 1; i >= 0; i--) Items[i].Dispose();
        }
    }
}
