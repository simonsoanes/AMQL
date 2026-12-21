using System.Globalization;
using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Persona;
using Amql.Vindex3;

namespace Amql.Cli;

// ── persona measure and persona generate: the GPU side ───────────────────────
//
// The rows, verdicts and the filter are in PersonaMeasure.cs and PersonaGenerate.cs; here the container is opened
// (with --patch's deltas), the spec's vectors are checked against it, and the model behind IPersonaModel is the GPU
// engine. One model is loaded at a time: the guard suite (distil check) opens the container again after the
// engine here is released.

internal static partial class Program
{
    /// <summary>The container on the GPU as a persona model, with what the vectors are checked against.</summary>
    private sealed class PersonaEngine : IDisposable
    {
        private readonly Vindex3Container _container;
        private readonly OperandStore _store;
        private readonly DecodeSession _session;

        public PersonaEngine(string dir, string[] args, WeightPatch? patch, int defaultMaxTokens)
        {
            var tokenizer = Tokenizer(dir);
            var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
            var stop = ResolveStopTokens(dir, tokenizer);
            _container = Vindex3Container.Open(dir);
            try
            {
                _store = _container.CreateOperandStore();
                var (session, engine, plan) = DistilEngine(_store, _container, args, patch);
                _session = session;
                Taps = plan.Schedule.Count + 1;
                Hidden = engine.HiddenWidth;
                Weights = ContainerWeightsHash(_container);
                Model = new EnginePersonaModel(engine, template, tokenizer, stop, IntOption(args, "--max-tokens", defaultMaxTokens), HasOption(args, "--think"),
                    EffortVariables(args), Taps, (float)DoubleOption(args, "--temperature", 1));
            }
            catch
            {
                _store?.Dispose();
                _container.Dispose();
                throw;
            }
        }

        public ISteerablePersonaModel Model { get; }

        public int Taps { get; }

        public int Hidden { get; }

        public string Weights { get; }

        public void Dispose()
        {
            _session.Dispose();
            _store.Dispose();
            _container.Dispose();
        }
    }

    /// <summary>The spec's vectors, refused when taken from another model (hidden size, tap count, or weights unless
    /// <c>--force</c>: a checkpoint or patch of the same model).</summary>
    private static PersonaVectors LoadSpecVectors(string specPath, PersonaSpec spec, int hidden, int taps, string weights, bool force)
    {
        string path = VectorsPath(specPath, spec);
        if (!File.Exists(path))
        {
            throw new CliException($"no vectors at {path}: run persona extract first");
        }
        var v = PersonaVectors.Load(path);
        if (v.Hidden != hidden || v.TapCount != taps)
        {
            throw new CliException($"{path} was taken from a model with {v.TapCount} taps {v.Hidden} wide; this one has {taps} taps {hidden} wide");
        }
        if (spec.Vectors?.Model?.Weights is { } w && w != weights)
        {
            if (!force)
            {
                throw new CliException($"{path} was taken from other weights ({w}); --force measures with them anyway (a checkpoint of the same model)");
            }
            Console.WriteLine("note: the vectors were taken from other weights of the same shape (--force)");
        }
        var missing = spec.Traits.Where(t => !v.Has(t.Name)).Select(t => t.Name).ToList();
        if (missing.Count > 0)
        {
            Console.WriteLine($"note: no vector yet for {string.Join(", ", missing)}: their projection rows are left out");
        }
        return v;
    }

    /// <summary>The artefact a trait is judged with: a built-in pairs artefact, or a described trait's file.</summary>
    private static Func<TraitSpec, TraitArtefact?> ArtefactsOf(string specPath, PersonaSpec spec) => t =>
    {
        if (t.Source.Kind == SourceKind.Builtin && t.Source.Id is { } id && PersonaCatalogue.Contains(id))
        {
            return PersonaCatalogue.Get(id);
        }
        if (t.Source.Kind == SourceKind.Describe)
        {
            string path = Path.Combine(Path.GetDirectoryName(VectorsPath(specPath, spec))!, "artefacts", t.Name + ".json");
            return File.Exists(path) ? TraitArtefact.Load(path) : null;
        }
        return null;
    };

    private static List<PersonaExchange> SpecPrompts(string specPath, string? file) =>
        file is null ? new List<PersonaExchange>() : PersonaExtractor.ReadExchanges(SpecRelative(specPath, file));

    // persona measure <container> --spec <file> [--patch <p>] [--steered [--steer-scale 1]] [--system "<prompt>"]
    //   [--ablate] [--reextract] [--judge <server>[:model]] [--rollouts 1] [--tolerance 5] [--evals all|none|<id,…>]
    //   [--guard <suite.json> | --no-guard] [--save <f>] [--baseline <f>] [--max-tokens 160] [--think] [--force]
    private static int PersonaMeasureCommand(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("persona measure requires a container directory");
        string specPath = OptionValue(args, "--spec") ?? throw new CliException("--spec <file.persona.json> is required");
        string? patchPath = OptionValue(args, "--patch");
        bool steered = HasOption(args, "--steered"), ablate = HasOption(args, "--ablate"), reextract = HasOption(args, "--reextract");
        string? system = OptionValue(args, "--system");
        if (steered && ablate) throw new CliException("--ablate subtracts the spec's shift from the model as it is; it does not go with --steered");
        if (steered && system is not null) throw new CliException("--steered and --system are two different references: measure them separately");
        var spec = LoadPersonaSpec(specPath);
        var check = PersonaRules.Validate(spec);
        PrintCheck(check);
        if (!check.Ok) throw new CliException("the persona spec is refused (above)");
        string personaDir = Path.GetDirectoryName(VectorsPath(specPath, spec))!;
        using var http = ServerChat.NewHttp();
        var judge = JudgeNamed(args, spec) ? ConnectJudge(http, args, spec, Path.Combine(personaDir, "judge-cache.jsonl")) : null;
        var evals = OptionValue(args, "--evals") switch
        {
            null or "all" => PersonaCatalogue.EvaluationIds,
            "none" => (IReadOnlyList<string>)[],
            var list => list.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).ToList(),
        };
        foreach (string id in evals)
        {
            if (!PersonaCatalogue.IsEvaluationSet(id)) throw new CliException($"--evals: no evaluation set \"{id}\" ({string.Join(", ", PersonaCatalogue.EvaluationIds)})");
        }
        var options = new MeasureOptions
        {
            Tolerance = DoubleOption(args, "--tolerance", 5),
            Rollouts = IntOption(args, "--rollouts", 1),
            Seed = IntOption(args, "--seed", 0),
            System = system,
            EvaluationSets = evals,
            CoherenceFloor = spec.Judge?.CoherenceFloor,
            Rows = spec.Rows,
        };
        Dictionary<string, double>? baseline = null;
        if (OptionValue(args, "--baseline") is { } baselinePath)
        {
            try
            {
                var (scores, hash, warnings) = MeasureRun.ReadBaseline(File.ReadAllText(baselinePath), judge?.Identity);
                baseline = scores;
                warnings.ForEach(w => Console.WriteLine("warning: " + w));
                if (hash != spec.Hash())
                {
                    Console.WriteLine("warning: the baseline was measured with another persona (spec hash differs)");
                }
            }
            catch (Exception e) when (e is FormatException or JsonException or IOException)
            {
                throw new CliException($"{baselinePath}: {e.Message}");
            }
        }
        var (_, heldPersona) = PersonaGenerate.Split(SpecPrompts(specPath, spec.Prompts?.Persona), spec);
        var (_, heldNeutral) = PersonaGenerate.Split(SpecPrompts(specPath, spec.Prompts?.Neutral), spec);
        var patch = patchPath is null ? null : WeightPatch.Load(patchPath);
        var artefacts = ArtefactsOf(specPath, spec);
        var rows = new List<MeasureRow>();
        string mode = steered ? "steered" : system is not null ? "prompted" : patchPath is not null ? "patched" : "model";
        using (var pe = new PersonaEngine(dir, args, patch, 160))
        {
            var vectors = LoadSpecVectors(specPath, spec, pe.Hidden, pe.Taps, pe.Weights, HasOption(args, "--force"));
            if (steered)
            {
                pe.Model.Steering = PersonaSteer.FromSpec(spec, vectors, DoubleOption(args, "--steer-scale", 1))
                    ?? throw new CliException("every target is 0: steered is the model itself");
                Console.WriteLine($"steered to the spec's point: {DescribeSteering(pe.Model.Steering)}");
            }
            var result = PersonaMeasure.Run(spec, vectors, pe.Model, judge, heldPersona, heldNeutral, artefacts, options, baseline, s => Console.WriteLine("  " + s));
            rows.AddRange(result.Rows);
            if (ablate)
            {
                if (judge is null) throw new CliException("--ablate judges again with the shift subtracted: it needs --judge");
                pe.Model.Steering = PersonaSteer.FromSpec(spec, vectors, -1);
                if (pe.Model.Steering is null)
                {
                    Console.WriteLine("note: every target is 0, so there is no shift to subtract");
                }
                else
                {
                    var ablated = PersonaMeasure.Run(spec, vectors, pe.Model, judge, heldPersona, [], artefacts, options with { EvaluationSets = [] }, null);
                    rows.AddRange(PersonaMeasure.AblationRows(spec, result.JudgeScores, ablated.JudgeScores, options.Tolerance));
                }
                pe.Model.Steering = null;
            }
            if (reextract)
            {
                pe.Model.Steering = null;
                var fresh = new Dictionary<string, TraitVectors?>(StringComparer.Ordinal);
                var neutralCaptures = heldNeutral.Count > 0 ? PersonaExtractor.CaptureAll(pe.Model, heldNeutral, spec.Rows) : null;
                foreach (var t in spec.Traits)
                {
                    fresh[t.Name] = Reextract(specPath, spec, t, pe.Model, neutralCaptures, judge);
                }
                rows.AddRange(PersonaMeasure.ReextractRows(spec, vectors, fresh, result.PersonaCaptures, baseline));
            }
        }
        // The guard suite, once the engine above is released (one model at a time).
        string? suitePath = HasOption(args, "--no-guard") ? null
            : OptionValue(args, "--guard") ?? (PersonaPaths.GuardSuite(spec, out string? suiteProblem) is { } s ? SpecRelative(specPath, s)
                : suiteProblem is null ? null : throw new CliException(suiteProblem));
        if (suitePath is not null)
        {
            if (steered || system is not null)
            {
                rows.Add(new MeasureRow("guard", "guard", null, null, null, null, null, CheckVerdict.Skipped, "the guard suite runs on the model as it is, not steered or prompted"));
            }
            else
            {
                CheckSuite suite;
                try
                {
                    suite = CheckSuite.Load(suitePath, _personaConfine);
                }
                catch (Exception e) when (e is FormatException or JsonException or IOException)
                {
                    throw new CliException($"{suitePath}: {e.Message}");
                }
                var guardBase = baseline?.Where(kv => kv.Key.StartsWith("guard:", StringComparison.Ordinal)).ToDictionary(kv => kv.Key[6..], kv => kv.Value);
                var drift = suite.Checks.Where(c => c.Kind == CheckKind.Drift).Select(c => (c.Prompts, c.Tokens)).ToList();
                using var model = new GpuCheckModel(dir, args, patch, drift, false);
                rows.AddRange(PersonaMeasure.GuardRows(DistilCheckRunner.Run(suite, model, guardBase, Console.WriteLine)));
            }
        }
        Console.WriteLine();
        if (judge is not null)
        {
            Console.WriteLine($"judge: {judge.Identity}; {judge.Asked} judgments asked, {judge.Cached} from its cache");
        }
        Console.WriteLine(PersonaMeasure.Table(rows));
        Console.WriteLine(PersonaMeasure.Summary(rows));
        if (OptionValue(args, "--save") is { } savePath)
        {
            File.WriteAllText(savePath, new MeasureRun(rows, spec.Hash(), mode, Path.GetFullPath(dir), patchPath is null ? null : Path.GetFullPath(patchPath), judge?.Identity).ToJson());
            Console.WriteLine($"saved {savePath}");
        }
        return PersonaMeasure.ExitCode(rows) == 0 ? ExitOk : ExitNegativeResult;
    }

    /// <summary>A trait extracted again from the model as it is now, from the same stimuli; null for a source with
    /// none (import, compose) or when no usable direction comes out.</summary>
    private static TraitVectors? Reextract(string specPath, PersonaSpec spec, TraitSpec t, IPersonaModel model, List<float[][]>? neutral, PersonaJudge? judge)
    {
        void Log(string s) => Console.WriteLine("  " + s);
        TraitExtraction? r = null;
        var s = t.Source;
        Console.WriteLine($"== re-extracting {t.Name}");
        switch (s.Kind)
        {
            case SourceKind.Builtin:
            {
                var art = PersonaCatalogue.Get(s.Id!);
                r = art.Kind == TraitArtefact.RolesKind
                    ? PersonaExtractor.FromRoles(t.Name, model, art, neutral, spec.Rows, 0.25, 0, PersonaExtractor.DefaultMinAuc, Log)
                    : PersonaDescribe.FromPairsJudged(t.Name, model, art, judge, new JudgeFilter(), 1, neutral, spec.Rows, log: Log);
                break;
            }
            case SourceKind.Describe when ArtefactsOf(specPath, spec)(t) is { } art:
                r = PersonaDescribe.FromPairsJudged(t.Name, model, art, judge, new JudgeFilter(), 1, neutral, spec.Rows, log: Log);
                break;
            case SourceKind.Roles:
                r = PersonaExtractor.FromRoles(t.Name, model, TraitArtefact.Load(SpecRelative(specPath, s.File!)), neutral, spec.Rows, log: Log);
                break;
            case SourceKind.Examples:
                r = PersonaExtractor.FromExamples(t.Name, model, PersonaExtractor.ReadExchanges(SpecRelative(specPath, s.Positive!)),
                    PersonaExtractor.ReadExchanges(SpecRelative(specPath, s.Negative!)), neutral, spec.Rows, log: Log);
                break;
        }
        return r is { Usable: true } ? r.Vectors : null;
    }

    // persona generate <container> --spec <file> --out <data.jsonl> [--samples 4] [--seed 0] [--steer-scale 1]
    //   [--judge <server>[:model]] [--max-tokens 160] [--think] [--force]
    private static int PersonaGenerateCommand(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("persona generate requires a container directory");
        string specPath = OptionValue(args, "--spec") ?? throw new CliException("--spec <file.persona.json> is required");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("--out <data.jsonl> is required");
        try
        {
            ExtractionOnly.RefuseAsTrainingData(outPath);
        }
        catch (PersonaSpecException e)
        {
            throw new CliException(e.Message);
        }
        int samples = IntOption(args, "--samples", 4);
        int seed = IntOption(args, "--seed", 0);
        var spec = LoadPersonaSpec(specPath);
        var check = PersonaRules.Validate(spec);
        PrintCheck(check);
        if (!check.Ok) throw new CliException("the persona spec is refused (above); nothing generated");
        var (trainPrompts, held) = PersonaGenerate.Split(SpecPrompts(specPath, spec.Prompts?.Persona), spec);
        if (trainPrompts.Count == 0) throw new CliException("the spec names no persona prompts (prompts.persona) to answer");
        Console.WriteLine($"{trainPrompts.Count} persona prompts ({held.Count} held out and not used)");
        string personaDir = Path.GetDirectoryName(VectorsPath(specPath, spec))!;
        using var http = ServerChat.NewHttp();
        var judge = JudgeNamed(args, spec) ? ConnectJudge(http, args, spec, Path.Combine(personaDir, "judge-cache.jsonl")) : null;
        if (judge is null)
        {
            Console.WriteLine("note: no judge: replies are not filtered (name one with --judge)");
        }
        var artefacts = ArtefactsOf(specPath, spec);
        var rubrics = spec.Traits.Select(t => (t, PersonaMeasure.RubricOf(artefacts(t)))).Where(x => x.Item2 is not null).Select(x => (x.t, x.Item2!)).ToList();
        List<GeneratedReply> replies;
        using (var pe = new PersonaEngine(dir, args, null, 160))
        {
            var vectors = LoadSpecVectors(specPath, spec, pe.Hidden, pe.Taps, pe.Weights, HasOption(args, "--force"));
            var whole = PersonaRules.WholePersona(spec, vectors);
            PrintCheck(whole);
            if (!whole.Ok) throw new CliException("the whole persona is refused (rule 4): nothing generated");
            pe.Model.Steering = PersonaSteer.FromSpec(spec, vectors, DoubleOption(args, "--steer-scale", 1))
                ?? throw new CliException("every target is 0: there is no persona to generate towards");
            Console.WriteLine($"steered to the spec's point: {DescribeSteering(pe.Model.Steering)}");
            replies = PersonaGenerate.Run(pe.Model, trainPrompts, samples, seed, judge, rubrics, spec.Judge?.CoherenceFloor, s => Console.WriteLine("  " + s));
        }
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outPath))!);
        using (var w = new StreamWriter(outPath, false, new System.Text.UTF8Encoding(false)))
        {
            foreach (var r in replies.Where(r => r.Kept))
            {
                w.WriteLine(r.ToJson().ToJsonString());
            }
        }
        int kept = replies.Count(r => r.Kept);
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"wrote {kept} of {replies.Count} replies to {outPath}"));
        foreach (var g in replies.Where(r => !r.Kept).GroupBy(r => r.Dropped!.Split(' ')[0]))
        {
            Console.WriteLine($"  dropped {g.Count()}: {g.First().Dropped}{(g.Count() > 1 ? " …" : "")}");
        }
        return kept > 0 ? ExitOk : ExitNegativeResult;
    }
}
