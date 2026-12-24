using System.Globalization;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Persona;
using Amql.Vindex3;

namespace Amql.Cli;

// ── persona bake and persona flag (docs/persona-vectors.md, sections 4 D and E; piece 10 of section 8) ──────────────
//
//   bake   the spec's persona point at one tap written into the mixer output projections in closed form (the solve of
//          distil refuse, over the persona exchanges' reply rows; PersonaBake.cs): a weight patch, no steering at
//          inference. The spec is checked first, rules 1–4 at the bake tap included, and refused as a whole.
//   flag   rows of a data file scored by projection on each trait (PersonaFlag.cs), as columns persona:<trait> that a
//          classify rules file of kind none can sort on.

internal static partial class Program
{
    /// <summary>A spec, its vectors and the checks before any model is opened: rules 1–3 always, rule 4 at the given
    /// taps; the vectors file's hash against the spec's record of it; every trait with a vector.</summary>
    private static (PersonaSpec Spec, PersonaVectors Vectors, string VectorsPath) LoadCheckedPersona(string specPath, string what, Func<PersonaSpec, PersonaVectors, IReadOnlyList<int>>? ruleFourTaps)
    {
        var spec = LoadPersonaSpec(specPath);
        var pre = PersonaRules.Validate(spec);
        PrintCheck(pre);
        if (!pre.Ok)
        {
            throw new CliException($"the persona spec is refused (above); nothing {what}");
        }
        string vectorsPath = VectorsPath(specPath, spec);
        if (!File.Exists(vectorsPath))
        {
            throw new CliException($"no vectors at {vectorsPath}: run persona extract first");
        }
        if (spec.Vectors?.Sha256 is { Length: > 0 } recorded && PersonaVectors.FileHash(vectorsPath) != recorded)
        {
            throw new CliException($"{vectorsPath} is not the vectors file the spec records (its hash differs): run persona extract again");
        }
        var vectors = PersonaVectors.Load(vectorsPath);
        var missing = spec.Traits.Where(t => !vectors.Has(t.Name)).Select(t => t.Name).ToList();
        if (missing.Count > 0)
        {
            throw new CliException($"not every trait has a vector ({string.Join(", ", missing)}): run persona extract first");
        }
        // Rule 5 as extraction recorded it.
        var extracted = PersonaRules.AsExtracted(spec, vectors);
        PrintCheck(extracted);
        if (!extracted.Ok)
        {
            throw new CliException($"the persona spec is refused (above); nothing {what}");
        }
        if (ruleFourTaps is not null)
        {
            var whole = PersonaRules.Validate(spec, null, vectors, ruleFourTaps(spec, vectors));
            PrintCheck(whole);
            if (!whole.Ok)
            {
                throw new CliException($"the persona spec is refused (above); nothing {what}");
            }
        }
        return (spec, vectors, vectorsPath);
    }

    /// <summary>Refuses vectors taken from another model: the shape always, the weights unless --force.</summary>
    private static void CheckVectorsModel(PersonaSpec spec, PersonaVectors vectors, int hidden, int taps, Vindex3Container container, bool force)
    {
        if (vectors.Hidden != hidden || vectors.TapCount != taps)
        {
            throw new CliException($"the vectors are {vectors.TapCount} taps {vectors.Hidden} wide; this model has {taps} taps {hidden} wide: they were taken from another model");
        }
        if (spec.Vectors?.Model?.Weights is { } weights && weights != ContainerWeightsHash(container))
        {
            if (!force)
            {
                throw new CliException("the vectors were taken from other weights of this shape; --force allows that for a checkpoint of the same model");
            }
            Console.WriteLine("note: the vectors were taken from other weights of this shape (--force)");
        }
    }

    // persona bake <container> --spec <file> [--out <patch.safetensors>] [--tap <id>] [--layers a-b | --max-layers 1] [--rounds 8]
    //   [--strength 1] [--keep-weight 1] [--ridge 0.01] [--tolerance 0.02] [--max-tokens 96] [--force] [--protect <prompts>]
    //   [--think] [--effort none]
    private static int PersonaBakeCommand(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("persona bake requires a container directory");
        string specPath = OptionValue(args, "--spec") ?? throw new CliException("--spec <file.persona.json> is required");
        var options = new BakeOptions(IntOption(args, "--rounds", 8), DoubleOption(args, "--strength", 1), DoubleOption(args, "--keep-weight", 1),
            DoubleOption(args, "--ridge", 0.01), DoubleOption(args, "--tolerance", 0.02));
        if (options.Rounds < 1) throw new CliException("--rounds takes at least 1");
        int maxTokens = IntOption(args, "--max-tokens", 96);
        bool thinking = HasOption(args, "--think");
        var variables = EffortVariables(args);

        int? tapOption = IntOptionOrNull(args, "--tap");
        int BakeTap(PersonaSpec spec, PersonaVectors vectors)
        {
            int t = tapOption is { } id ? PersonaVectors.IndexOf(id) : PersonaRules.CheckTaps(spec, vectors).FirstOrDefault();
            if (t <= 0 || t >= vectors.TapCount)
            {
                throw new CliException(tapOption is null ? "the spec chooses no tap to bake at: give --tap" : $"--tap {tapOption}: not a tap past the embeddings ({vectors.TapCount - 1} visits)");
            }
            return t;
        }
        var (spec, vectors, vectorsPath) = LoadCheckedPersona(specPath, "baked",
            (s, v) => PersonaRules.CheckTaps(s, v).Append(BakeTap(s, v)).Distinct().Order().ToList());
        int tap = BakeTap(spec, vectors);
        bool raw = spec.Units == "raw";
        var targets = spec.Traits.Select(t => (t.Name, t.Target)).ToList();
        PersonaShift point;
        try
        {
            point = PersonaMath.Solve(targets, vectors, tap, raw);
        }
        catch (PersonaSpecException e)
        {
            throw new CliException(e.Message);
        }
        double amount = PersonaMath.Norm(point.Shift);
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"bake tap {PersonaVectors.TapId(tap)}: |Δ| {amount:G4}, Gram condition {point.Condition:G3}"));
        foreach (string w in point.Warnings) Console.WriteLine("note: " + w);
        if (!(amount > 0)) throw new CliException("every target is where the base is: there is nothing to bake");

        if (spec.Prompts?.Persona is not { } personaFile) throw new CliException("the spec names no persona prompts (prompts.persona): bake fits on their replies");
        var personaEx = PersonaExtractor.ReadExchanges(SpecRelative(specPath, personaFile));
        var neutralEx = spec.Prompts.Neutral is { } nf ? PersonaExtractor.ReadExchanges(SpecRelative(specPath, nf)) : [];
        double share = spec.Prompts.HeldOut?.Share ?? 0.25;
        int seed = spec.Prompts.HeldOut?.Seed ?? 0;
        var (personaFit, personaHeld) = PersonaExtractor.Split(personaEx, share, seed);
        var (neutralFit, neutralHeld) = PersonaExtractor.Split(neutralEx, share, seed + 1);
        bool colourAll = spec.Neutral == "persona";
        if (colourAll)
        {
            Console.WriteLine("the spec's neutral is persona: the neutral prompts are fitted too, and nothing is held in place");
        }

        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var stop = ResolveStopTokens(dir, tokenizer);
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        int hidden = plan.Output?.HiddenSize ?? throw new CliException("the model has no output head");
        CheckVectorsModel(spec, vectors, hidden, plan.Schedule.Count + 1, container, HasOption(args, "--force"));
        var weights = new WeightLoader(store);
        var u = point.Shift.Select(x => (float)(x / amount)).ToArray();
        // By default the editable layer nearest the tap alone: an edit further down is answered by every layer between it
        // and the tap, and on a small hybrid model three layers at once oscillated where either nearest layer alone
        // converged in three rounds (docs/persona-vectors.md, section 4 D, "As built").
        int maxLayers = IntOption(args, "--max-layers", 1);
        if (maxLayers < 1) throw new CliException("--max-layers takes at least 1");
        var layout = MixerEdit.Layout(plan, store, weights, PersonaVectors.TapId(tap), u,
            OptionValue(args, "--layers") is { } ls ? ParseLayers(ls, plan.Layers.Count) : null, maxLayers);
        foreach (string note in layout.Notes) Console.WriteLine(note);
        Console.WriteLine($"editing layers {string.Join(",", layout.Layers)}");

        // The replies, once, from the base: given ones encoded, the others the base's greedy answer; every pass after
        // this one teacher-forces them, so each round reads the same rows.
        List<BakeSequence> Sequences(IReadOnlyList<PersonaExchange> list, string what)
        {
            var (session, engine, _) = DistilEngine(store, container, args);
            using var _s = session;
            var result = new List<BakeSequence>();
            foreach (var ex in list)
            {
                var messages = new List<ChatMessage>();
                if (ex.System is { } system) messages.Add(new ChatMessage("system", system));
                messages.Add(new ChatMessage("user", ex.Prompt));
                var prompt = tokenizer.EncodeToIds(template.Apply(messages, thinking, null, variables)).ToList();
                int[] reply;
                var seq = engine.NewSequence();
                try
                {
                    var logits = engine.Prefill(seq, prompt.ToArray());
                    var lead = ReplyLead(template, tokenizer, logits, ex.Prompt, thinking, variables);
                    if (lead.Count > 0) logits = engine.Prefill(seq, lead.ToArray());
                    prompt.AddRange(lead);
                    if (ex.Reply is { } given)
                    {
                        reply = tokenizer.EncodeToIds(given).ToArray();
                    }
                    else
                    {
                        var written = new List<int>();
                        for (int i = 0; i < maxTokens; i++)
                        {
                            int token = Array.IndexOf(logits, logits.Max());
                            if (stop.Contains(token)) break;
                            written.Add(token);
                            logits = engine.Prefill(seq, [token]);
                        }
                        reply = written.ToArray();
                    }
                }
                finally
                {
                    engine.Release(seq);
                }
                result.Add(new BakeSequence(prompt.ToArray(), reply));
            }
            Console.WriteLine($"{what}: {result.Count} exchanges, {result.Sum(r => r.Reply.Length)} reply tokens");
            return result;
        }
        var fit = Sequences(colourAll ? personaFit.Concat(neutralFit).ToList() : personaFit, "fitted");
        List<BakeSequence> keep = colourAll ? [] : Sequences(neutralFit, "held in place");
        var heldPersona = Sequences(personaHeld, "held-out persona");
        var heldNeutral = Sequences(neutralHeld, "held-out neutral");

        List<WeightPatchEntry> PatchEntries(IReadOnlyDictionary<int, float[]> deltas) => deltas.OrderBy(kv => kv.Key).Select(kv =>
        {
            var m = MixerEdit.OutputProjection(plan, kv.Key);
            return new WeightPatchEntry(m.ObjectId, m.TensorName, store.Resolve(m).Shape, kv.Value);
        }).ToList();
        IBakeModel Open(IReadOnlyDictionary<int, float[]> deltas)
        {
            var patch = deltas.Count == 0 ? null : WeightPatch.FromEntries(PatchEntries(deltas), Path.GetFileName(Path.TrimEndingDirectorySeparator(dir)));
            var (session, engine, _) = DistilEngine(store, container, args, patch);
            return new EngineBakeModel(session, engine, layout);
        }

        var target = BakeTarget.From(point, vectors);
        var result = PersonaBake.Run(Open, target, layout.Layers, fit, keep, spec.Rows, options, Console.WriteLine);
        var deltas = PersonaBake.Deltas(result);

        // How far each trait moved, unsteered, on the rows fitted and on rows that were not.
        var names = spec.Traits.Select(t => t.Name).ToList();
        Dictionary<string, double>[] moved;
        using (var before = Open(new Dictionary<int, float[]>()))
        using (var after = Open(deltas))
        {
            moved = new[] { fit, heldPersona, heldNeutral }.Select(set => set.Count == 0
                ? names.ToDictionary(n => n, _ => double.NaN)
                : PersonaBake.TraitShifts(PersonaBake.Residuals(before, set, spec.Rows), PersonaBake.Residuals(after, set, spec.Rows), vectors, names, tap, raw)).ToArray();
        }
        string unit = raw ? "raw" : "gaps";
        Console.WriteLine($"trait                    target   fitted   held-out persona   held-out neutral   ({unit}, mean over rows at tap {PersonaVectors.TapId(tap)})");
        foreach (var t in spec.Traits)
        {
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{t.Name,-22} {t.Target,8:F3} {moved[0][t.Name],8:F3} {moved[1][t.Name],18:F3} {moved[2][t.Name],18:F3}"));
        }
        Console.WriteLine("steering by the same shift at this tap (--steer) moves every trait by exactly its target on every row; the bake aims at that on the fitted rows");

        string outPath = OptionValue(args, "--out") ?? Path.Combine(Path.GetDirectoryName(vectorsPath)!, "bake.safetensors");
        var entries = ProtectIfAsked(dir, args, container, store, PatchEntries(deltas));
        WeightPatch.Save(outPath, entries, Path.GetFileName(Path.TrimEndingDirectorySeparator(dir)));
        string reportPath = Path.ChangeExtension(outPath, null) + ".report.json";
        WriteBakeReport(reportPath, spec, tap, point, result, layout, names, moved, fit.Count, heldPersona.Count, heldNeutral.Count, keep.Count);
        Console.WriteLine($"saved {outPath} and {reportPath}");
        return ExitOk;
    }

    private static void WriteBakeReport(string path, PersonaSpec spec, int tap, PersonaShift point, BakeResult result, MixerEditLayout layout,
        List<string> names, Dictionary<string, double>[] moved, int fit, int heldPersona, int heldNeutral, int keep)
    {
        static JsonNode? Num(double x) => double.IsFinite(x) ? JsonValue.Create(Math.Round(x, 6)) : null;
        var traits = new JsonArray();
        foreach (var t in spec.Traits)
        {
            traits.Add(new JsonObject
            {
                ["trait"] = t.Name,
                ["target"] = t.Target,
                ["coefficient"] = Num(point.Coefficients[Array.IndexOf(point.Traits, t.Name)]),
                ["fitted"] = Num(moved[0][t.Name]),
                ["heldOutPersona"] = Num(moved[1][t.Name]),
                ["heldOutNeutral"] = Num(moved[2][t.Name]),
            });
        }
        var o = new JsonObject
        {
            ["spec"] = spec.Name,
            ["hash"] = spec.Hash(),
            ["tap"] = PersonaVectors.TapId(tap),
            ["units"] = spec.Units,
            ["rows"] = spec.Rows,
            ["shiftNorm"] = Num(result.Amount),
            ["condition"] = Num(point.Condition),
            ["layers"] = new JsonArray(layout.Layers.Select(l => (JsonNode?)l).ToArray()),
            ["exchanges"] = new JsonObject { ["fitted"] = fit, ["keep"] = keep, ["heldOutPersona"] = heldPersona, ["heldOutNeutral"] = heldNeutral },
            ["rounds"] = new JsonArray(result.Measures.Select(m => (JsonNode?)new JsonObject
            {
                ["measuredBefore"] = m.Round, ["movedShare"] = Num(m.MovedShare), ["meanShortShare"] = Num(m.MeanShortShare), ["rowShortShare"] = Num(m.RowShortShare), ["rows"] = m.Rows,
                ["traits"] = new JsonObject(result.Target.Traits.Select((t, i) => KeyValuePair.Create(t, double.IsNaN(m.TraitShare[i])
                    ? (JsonNode?)new JsonObject { ["holdDrift"] = Num(m.HoldDrift[i]) }
                    : new JsonObject { ["share"] = Num(m.TraitShare[i]) }))),
            }).ToArray()),
            ["traits"] = traits,
        };
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        File.WriteAllText(path, o.ToJsonString(new JsonSerializerOptions { WriteIndented = true, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping }) + "\n");
    }

    // persona flag <data> [--data <more>…] --spec <file> --container <dir> [--out <file.jsonl>] [--trait a,b] [--tap <id>] [--proxy]
    //   (<data> and each --data: a file, or a Hugging Face dataset streamed from the Hub; all are flagged into one --out)
    //   [--prompt prompt] [--reply completion] [--system <column>] [--max-tokens 96] [--force] [--think] [--effort none]
    private static int PersonaFlagCommand(string[] args)
    {
        string data = Arg(args, 0) ?? throw new CliException("persona flag requires a data file");
        string specPath = OptionValue(args, "--spec") ?? throw new CliException("--spec <file.persona.json> is required");
        string dir = OptionValue(args, "--container") ?? throw new CliException("--container <dir> is required (the model whose vectors the spec holds)");
        List<string> files;
        try
        {
            files = Amql.Hf.Datasets.DataFiles.Expand([data, .. RepeatedValues(args, "--data")], n => Console.Error.WriteLine("dataset: " + n));
        }
        catch (Amql.Hf.Datasets.HfDatasetException e)
        {
            throw new CliException(e.Message);
        }
        if (files.FirstOrDefault(f => !Amql.Hf.Datasets.DataFiles.Exists(f)) is { } missing) throw new CliException($"no data file at {missing}");
        if (files.Count == 0) throw new CliException($"{data} has no data files");
        string outPath = OptionValue(args, "--out") ?? DefaultFlagOut(data);
        if (files.Any(f => !Amql.Hf.Datasets.DataFiles.IsRemote(f) && Path.GetFullPath(outPath) == Path.GetFullPath(f)))
        {
            throw new CliException("--out must not be a data file itself");
        }
        bool proxy = HasOption(args, "--proxy");
        try
        {
            foreach (string f in files.Where(f => !Amql.Hf.Datasets.DataFiles.IsRemote(f)))
            {
                ExtractionOnly.RefuseAsTrainingData(f);
            }
            ExtractionOnly.RefuseAsTrainingData(outPath);
        }
        catch (PersonaSpecException e)
        {
            throw new CliException(e.Message);
        }
        var (spec, vectors, _) = LoadCheckedPersona(specPath, "flagged", null);
        if (spec.Rows == "last-prompt" && !proxy)
        {
            throw new CliException("the spec reads the last prompt row, which a reply does not change: flag scores replies over the response rows, or give --proxy");
        }
        var names = OptionValue(args, "--trait") is { } tl
            ? tl.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).ToList()
            : spec.Traits.Select(t => t.Name).ToList();
        foreach (string n in names)
        {
            if (spec.Trait(n) is null) throw new CliException($"the spec has no trait \"{n}\"");
        }
        List<FlagTrait> traits;
        try
        {
            traits = PersonaFlag.Traits(vectors, names, IntOptionOrNull(args, "--tap") is { } id ? PersonaVectors.IndexOf(id) : null, spec.Units == "raw");
        }
        catch (PersonaSpecException e)
        {
            throw new CliException(e.Message);
        }

        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var stop = ResolveStopTokens(dir, tokenizer);
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, plan) = DistilEngine(store, container, args);
        using var _s = session;
        int taps = plan.Schedule.Count + 1;
        CheckVectorsModel(spec, vectors, engine.HiddenWidth, taps, container, HasOption(args, "--force"));
        var model = new EnginePersonaModel(engine, template, tokenizer, stop, IntOption(args, "--max-tokens", 96), HasOption(args, "--think"), EffortVariables(args), taps);
        Console.WriteLine(proxy
            ? $"scoring prompts by the last prompt row's coefficient: {string.Join(", ", traits.Select(t => $"{t.Name} at tap {PersonaVectors.TapId(t.TapIndex)}"))}"
            : $"scoring replies by projection difference against the model's own reply: {string.Join(", ", traits.Select(t => $"{t.Name} at tap {PersonaVectors.TapId(t.TapIndex)}"))}");
        FlagCounts counts;
        try
        {
            counts = PersonaFlag.FlagFiles(model, files, outPath, traits, spec.Rows, proxy, OptionValue(args, "--prompt") ?? "prompt",
                OptionValue(args, "--reply") ?? "completion", OptionValue(args, "--system"), n => { if (n % 100 == 0) Console.WriteLine($"rows: {n}"); });
        }
        catch (PersonaSpecException e)
        {
            throw new CliException(e.Message);
        }
        Console.WriteLine($"wrote {outPath}: {counts.Read} rows, {counts.Scored} scored, {counts.Unscored} not (no prompt or reply, or no rows); " +
                          $"columns {string.Join(", ", traits.Select(t => t.Column))} ({(spec.Units == "raw" ? "raw" : "gap")} units)");
        return ExitOk;
    }

    /// <summary>data.jsonl → data.flagged.jsonl beside it (a .gz and the format's extension taken off first).</summary>
    private static string DefaultFlagOut(string data)
    {
        if (Amql.Hf.Datasets.DataFiles.IsRemote(data))
        {
            return Amql.Hf.Datasets.DataFiles.Stem(data) + ".flagged.jsonl";   // a dataset has no folder here: the current one
        }
        string name = Path.GetFileName(data);
        if (name.EndsWith(".gz", StringComparison.OrdinalIgnoreCase)) name = name[..^3];
        string stem = Path.GetFileNameWithoutExtension(name);
        return Path.Combine(Path.GetDirectoryName(Path.GetFullPath(data)) ?? ".", stem + ".flagged.jsonl");
    }
}
