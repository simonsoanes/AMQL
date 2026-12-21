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
        ["--persona", "--persona-mode", "--persona-share", "--persona-taps", "--persona-hold", "--persona-max-tokens", "--persona-data"];

    private static readonly string[] PersonaOptionNames =
    [
        "--persona", "--persona-mode", "--persona-share", "--persona-lambda", "--persona-mu", "--persona-taps", "--persona-hold",
        "--persona-hold-gain", "--persona-hold-max", "--persona-measure-every", "--persona-gate", "--persona-max-tokens", "--persona-data",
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
                    "data" or "teacher" => throw new CliException($"--persona-mode {OptionValue(args, "--persona-mode")} is not built yet: use pin or counter"),
                    var m => throw new CliException($"--persona-mode {m}: pin, counter, data or teacher"),
                },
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
            : o.Teacher is not null ? "--teacher to another model: on-policy distillation from the steered self is --persona-mode teacher (not built yet)"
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
        HfTokenizer tokenizer, string tokenizerDir)
    {
        var o = state.Options;
        if (o.Persona is not { } p) return null;
        var spec = LoadPersonaSpec(p.Spec);
        string vectorsPath = VectorsPath(p.Spec, spec);
        if (!File.Exists(vectorsPath))
        {
            throw new CliException($"{vectorsPath}: the persona has no vectors yet (persona extract first)");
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
        }
        else
        {
            p.SpecHash = hash;
            p.VectorsHash = vectorsHash;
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
        Console.WriteLine($"persona:   {Path.GetFileName(p.Spec)} ({p.Mode.ToString().ToLowerInvariant()}, hold {p.Hold.ToString().ToLowerInvariant()}), " +
                          $"loss taps {string.Join(",", plan.LossTaps)}, λ {p.Lambda:G3}, μ {p.Mu:G3}; {anchors.Count(a => !a.HeldOut)} anchors trained on, " +
                          $"{anchors.Count(a => a.HeldOut)} held out; traits {string.Join(", ", plan.Traits.Select((t, i) => $"{t} {plan.Targets[i]:+0.##;-0.##;0}{(plan.Held[i] ? " (held)" : "")}"))}");
        try
        {
            return new PersonaTrainer(plan, anchors, outDir);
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
        var prompts = new List<PersonaAnchorMaker.Prompt>();
        void Add(string? file, bool neutral)
        {
            if (file is null) return;
            var all = SpecPrompts(p.Spec, file);
            var (train, held) = PersonaGenerate.Split(all, spec);
            foreach (var (ex, heldOut) in train.Select(e => (e, false)).Concat(held.Select(e => (e, true))))
            {
                var messages = new List<ChatMessage>();
                if (ex.System is { } s) messages.Add(new ChatMessage("system", s));
                messages.Add(new ChatMessage("user", ex.Prompt));
                var ids = tokenizer.EncodeToIds(template.Apply(messages, thinking, null, variables)).ToArray();
                prompts.Add(new PersonaAnchorMaker.Prompt(ids, ex.Reply is { } r ? tokenizer.EncodeToIds(r).ToArray() : null, neutral, heldOut));
            }
        }
        Add(spec.Prompts?.Persona, neutral: false);
        Add(spec.Prompts?.Neutral, neutral: true);
        if (prompts.Count(q => !q.Neutral) == 0)
        {
            throw new CliException("the spec names no persona prompts (prompts.persona): the persona has nothing to train on");
        }
        int maxTokens = IntOption(args, "--persona-max-tokens", 64);
        Console.WriteLine($"persona:   answering {prompts.Count} prompts with the model's own greedy replies (up to {maxTokens} tokens) …");
        // The lead between prompt and reply as the persona tools give it (an empty reasoning block where the model would think).
        int[] Lead(int[] prompt, float[] logits) =>
            ReplyLead(template, tokenizer, logits, tokenizer.Decode(prompt.ToList()), thinking, variables).ToArray();
        return PersonaAnchorMaker.Make(model, prompts, Lead, stop, maxTokens, o.SeqLen, Math.Max(1, o.Batch),
            n => { if (n % 50 == 0 || n == prompts.Count) Console.WriteLine($"persona:   {n}/{prompts.Count} answered"); });
    }

    /// <summary>A persona log line on the console, briefly (the log file has it all).</summary>
    private static void PrintPersona(string kind, JsonObject node)
    {
        static string F(JsonNode? n) => n is JsonValue v && v.TryGetValue(out double d) ? d.ToString("0.000", CultureInfo.InvariantCulture) : "-";
        switch (kind)
        {
            case "persona":
                Console.WriteLine($"  persona A {F(node["activation"])} B {F(node["behaviour"])}  " +
                                  string.Join("  ", node["traits"]!.AsArray().Select(t => $"{t!["trait"]} z {F(t["z"])} in {F(t["inTolerance"])}")));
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
}
