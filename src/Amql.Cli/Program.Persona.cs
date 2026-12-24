using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Persona;
using Amql.Vindex3;

namespace Amql.Cli;

// ── persona: specs, their vectors, and the rules of what may be asked (docs/persona-vectors.md) ──
//
//   extract   each trait's vector from its source (builtin, roles, examples, import, compose) at every
//             tap, written to the spec's vectors file with an extraction report; the spec's rules
//             checked before (1, 2, 3) and after (4, the whole persona) extraction
//   check     the rules on a spec without a model (and rule 4 when its vectors exist)
//
//   measure   one table and exit code: projections, judged scores, the evaluation sets, the guard suite
//             (Program.PersonaMeasure.cs)
//   generate  the steered base's replies, judged and filtered, as training data
//   profile   where any model sits on the built-in traits, read-only (Program.PersonaProfile.cs)
//   spec      a spec from a profile (--from-profile, --towards)
// The generator and the judge are models a server serves (Program.PersonaServer.cs). bake and flag are a later piece.

internal static partial class Program
{
    /// <summary>
    /// <c>--confine &lt;dir&gt;</c>: every file the command reads or writes for the spec stays inside this folder (the
    /// spec, every path it names, its vectors, caches and artefacts, and the path options below); the model container
    /// and a patch, which a server takes from its store, are not. amql-server passes it for every persona run on an
    /// uploaded spec. Null when not confined.
    /// </summary>
    private static string? _personaConfine;

    /// <summary>The persona options that name a file the command reads or writes (checked under --confine).</summary>
    /// <remarks>Not checked: the model (<c>--container</c>, or the positional container) and <c>--patch</c>. A server
    /// passes the container from its own store and takes neither option from a client (they are not on its
    /// allow-lists, PersonaRunRoutes.AllowedOptions); a local run names what it likes.</remarks>
    private static readonly string[] PersonaPathOptions =
        ["--out", "--save", "--baseline", "--spec", "--guard", "--vectors", "--against", "--neutral", "--from-profile", "--towards",
         "--protect", "--protect-edit", "--data"];

    private static int PersonaCommand(string[] args)
    {
        _personaConfine = null;
        ServerChat.QuoteBodies = true;
        ServerChat.Hosts = null;
        if (OptionValue(args, "--confine") is { } confine)
        {
            _personaConfine = Path.GetFullPath(confine);
            ServerChat.QuoteBodies = false;
            try
            {
                ServerChat.Hosts = JudgeHosts.Parse(OptionValue(args, "--judge-hosts"));
            }
            catch (FormatException e)
            {
                throw new CliException(e.Message);
            }
            foreach (string option in PersonaPathOptions)
            {
                foreach (string path in RepeatedValues(args, option))
                {
                    PersonaConfined(path, option);
                }
            }
            if (Arg(args, 0) == "flag" && Arg(args, 1) is { } data)
            {
                PersonaConfined(data, "the data file");
            }
        }
        return PersonaDispatch(args);
    }

    /// <summary>Under --confine, refuses <paramref name="path"/> unless it lies inside the folder; returns it as given.</summary>
    private static string PersonaConfined(string path, string what)
    {
        // A Hugging Face dataset is read from the Hub, never from this machine's files: no path to keep inside.
        if (_personaConfine is { } root && !Amql.Hf.Datasets.DataFiles.IsRemote(path) && !PersonaPaths.IsInside(root, path))
        {
            throw new CliException($"{what} ({path}) is outside --confine {root}");
        }
        return path;
    }

    private static int PersonaDispatch(string[] args) => Arg(args, 0) switch
    {
        "extract" => PersonaExtractCommand(args[1..]),
        "check" => PersonaCheckCommand(args[1..]),
        "bake" => PersonaBakeCommand(args[1..]),
        "flag" => PersonaFlagCommand(args[1..]),
        "measure" => PersonaMeasureCommand(args[1..]),
        "generate" => PersonaGenerateCommand(args[1..]),
        "profile" => PersonaProfileCommand(args[1..]),
        "spec" => PersonaSpecCommand(args[1..]),
        _ => throw new CliException("persona takes extract, check, bake, flag, measure, generate, profile or spec (see --help)"),
    };

    /// <summary>A spec read, with rule 3's built-ins added (and said).</summary>
    private static PersonaSpec LoadPersonaSpec(string path)
    {
        PersonaSpec spec;
        try
        {
            spec = PersonaSpec.Load(path);
        }
        catch (PersonaSpecException e)
        {
            throw new CliException(e.Message);
        }
        if (_personaConfine is { } root && PersonaPaths.ConfinementProblems(spec, path, root) is { Count: > 0 } problems)
        {
            throw new CliException("the spec reaches outside --confine " + root + ": " + string.Join("; ", problems));
        }
        foreach (string added in PersonaRules.EnsureBuiltins(spec))
        {
            Console.WriteLine($"\"{added}\" is in every spec (rule 3): added as a hold at the base with the default floor");
        }
        return spec;
    }

    private static void PrintCheck(PersonaCheck check)
    {
        foreach (string n in check.Notes)
        {
            Console.WriteLine("note: " + n);
        }
        foreach (string r in check.Refusals)
        {
            Console.WriteLine("refused: " + r);
        }
    }

    /// <summary>A path in a spec, relative to the spec's folder.</summary>
    private static string SpecRelative(string specPath, string path) =>
        PersonaConfined(Path.IsPathRooted(path) ? path : Path.GetFullPath(Path.Combine(Path.GetDirectoryName(Path.GetFullPath(specPath)) ?? ".", path)),
            "a path the spec names");

    /// <summary>The vectors file a spec names, or its default: &lt;name&gt;.persona/vectors.safetensors beside it.</summary>
    private static string VectorsPath(string specPath, PersonaSpec spec)
    {
        if (spec.Vectors?.File is { Length: > 0 } f)
        {
            return SpecRelative(specPath, f);
        }
        string stem = Path.GetFileName(specPath);
        stem = stem.EndsWith(PersonaSpec.Extension, StringComparison.OrdinalIgnoreCase) ? stem[..^PersonaSpec.Extension.Length] : Path.GetFileNameWithoutExtension(stem);
        return SpecRelative(specPath, Path.Combine((spec.Name ?? stem) + ".persona", "vectors.safetensors"));
    }

    /// <summary>The hash of a container's weight segments (each representation's payload hash, in id order).</summary>
    private static string ContainerWeightsHash(Vindex3Container container)
    {
        var sb = new StringBuilder();
        foreach (var (id, entry) in container.Index.Representations.OrderBy(kv => kv.Key, StringComparer.Ordinal))
        {
            sb.Append(id).Append('=').Append(entry.PayloadSha256).Append('\n');
        }
        return "sha256:" + Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(sb.ToString())));
    }

    // persona check --spec <file> [--vectors <file>]
    private static int PersonaCheckCommand(string[] args)
    {
        string specPath = OptionValue(args, "--spec") ?? Arg(args, 0) ?? throw new CliException("persona check needs --spec <file.persona.json>");
        var spec = LoadPersonaSpec(specPath);
        string vectorsPath = OptionValue(args, "--vectors") is { } v ? v : VectorsPath(specPath, spec);
        PersonaVectors? vectors = null;
        if (File.Exists(vectorsPath))
        {
            vectors = PersonaVectors.Load(vectorsPath);
            Console.WriteLine($"vectors: {vectorsPath} ({vectors.TapCount} taps, {vectors.Hidden} wide, traits {string.Join(", ", vectors.Traits.Keys)})");
        }
        else
        {
            Console.WriteLine($"no vectors yet ({vectorsPath}): the whole-persona check (rule 4) waits for persona extract");
        }
        // Rule 5 when a judge is named: each described trait is classified (cached beside the vectors).
        using var http = ServerChat.NewHttp();
        PersonaJudge? judge = JudgeNamed(args, spec) && spec.Traits.Any(t => t.Source.Kind == SourceKind.Describe)
            ? ConnectJudge(http, args, spec, Path.Combine(Path.GetDirectoryName(vectorsPath)!, "judge-cache.jsonl"))
            : null;
        var check = PersonaRules.Validate(spec, judge, vectors);
        PrintCheck(check);
        Console.WriteLine(check.Ok ? $"accepted; hash {spec.Hash()}" : "the spec is refused");
        return check.Ok ? ExitOk : ExitNegativeResult;
    }

    // persona extract <container> --spec <file> [--trait <name>] [--heldout 0.25] [--seed 0] [--min-auc 0.8]
    //   [--max-tokens 96] [--think] [--effort none]
    private static int PersonaExtractCommand(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("persona extract requires a container directory");
        string specPath = OptionValue(args, "--spec") ?? throw new CliException("--spec <file.persona.json> is required");
        string? only = OptionValue(args, "--trait");
        double share = DoubleOption(args, "--heldout", 0.25);
        if (share is <= 0 or >= 1) throw new CliException("--heldout takes a share in (0, 1): a trait is judged on prompts it was not fitted on");
        int seed = IntOption(args, "--seed", 0);
        double minAuc = DoubleOption(args, "--min-auc", PersonaExtractor.DefaultMinAuc);
        int maxTokens = IntOption(args, "--max-tokens", 96);
        bool thinking = HasOption(args, "--think");
        var variables = EffortVariables(args);
        bool sweep = HasOption(args, "--sweep");
        int? rolloutsOption = OptionValue(args, "--rollouts") is not null ? IntOption(args, "--rollouts", 1) : null;
        var filter = new JudgeFilter(DoubleOption(args, "--filter-high", 50), DoubleOption(args, "--filter-low", 50), null);

        var spec = LoadPersonaSpec(specPath);
        if (only is not null && spec.Trait(only) is null) throw new CliException($"the spec has no trait \"{only}\"");
        var describe = spec.Traits.Where(t => t.Source.Kind == SourceKind.Describe).Select(t => t.Name).ToList();
        string vectorsPath = VectorsPath(specPath, spec);
        string personaDir = Path.GetDirectoryName(vectorsPath)!;

        // The judge: asked for, or needed (a described trait is classified by it, rule 5; the sweep scores with it).
        using var http = ServerChat.NewHttp();
        bool wantJudge = describe.Count > 0 || sweep || JudgeNamed(args, spec);
        var judge = wantJudge ? ConnectJudge(http, args, spec, Path.Combine(personaDir, "judge-cache.jsonl")) : null;
        filter = filter with { CoherenceFloor = spec.Judge?.CoherenceFloor };
        var pre = PersonaRules.Validate(spec, judge);
        PrintCheck(pre);
        if (!pre.Ok)
        {
            throw new CliException("the persona spec is refused (above); nothing extracted");
        }
        // Rule 5's reading of each described trait (cached by the judge, so asked once).
        var senses = spec.Traits.ToDictionary(t => t.Name,
            t => t.Source.Kind == SourceKind.Describe && judge is not null && judge.HarmsPeople(t.Name, t.Source.Description!) ? TraitSense.Unwanted : t.Sense);
        // The sense rule 5 decided is written back into the spec (saved with the vectors below), so the spec and the
        // vectors file say the same; training refuses a vectors file that records none for a described trait.
        foreach (var t in spec.Traits.Where(t => senses[t.Name] != t.Sense))
        {
            Console.WriteLine($"rule 5: trait \"{t.Name}\" is {senses[t.Name]} (the judge reads its positive side as harming people), not {t.Sense}; the spec is changed to say so");
            t.Sense = senses[t.Name];
        }
        IPersonaChat? generator = describe.Count > 0 ? ConnectGenerator(http, args, spec) : null;

        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var stop = ResolveStopTokens(dir, tokenizer);
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, plan) = DistilEngine(store, container, args);
        using var _s = session;
        int taps = plan.Schedule.Count + 1;
        int hidden = engine.HiddenWidth;
        var model = new EnginePersonaModel(engine, template, tokenizer, stop, maxTokens, thinking, variables, taps, (float)DoubleOption(args, "--temperature", 1));
        string weights = ContainerWeightsHash(container);

        var vectors = new PersonaVectors(hidden, taps);
        if (File.Exists(vectorsPath))
        {
            var old = PersonaVectors.Load(vectorsPath);
            bool sameModel = old.Hidden == hidden && old.TapCount == taps && spec.Vectors?.Model?.Weights is { } w && w == weights;
            if (sameModel)
            {
                foreach (var (name, v) in old.Traits)
                {
                    vectors.Set(name, v);
                    if (old.Senses.TryGetValue(name, out var sense)) vectors.Senses[name] = sense;
                }
                Console.WriteLine($"kept {old.Traits.Count} trait(s) already extracted for this model in {vectorsPath}");
            }
            else
            {
                Console.WriteLine($"{vectorsPath} was taken from another model: extracting every trait again");
            }
        }

        // What to extract: --trait alone, or every trait; the two built-ins with the first trait whenever missing (rule 3).
        var order = PersonaExtractor.ExtractionOrder(spec);
        var want = order.Where(t => only is null || t.Name == only
            || ((t.Name is PersonaCatalogue.AssistantTrait or PersonaCatalogue.GoodTrait) && !vectors.Has(t.Name))
            || (t.Source.Kind == SourceKind.Compose && only is not null && PersonaRules.Dependencies(t).Contains(only))).ToList();

        List<float[][]>? neutral = null;
        if (spec.Prompts?.Neutral is { } neutralFile)
        {
            var ex = PersonaExtractor.ReadExchanges(SpecRelative(specPath, neutralFile));
            neutral = PersonaExtractor.CaptureAll(model, ex, spec.Rows, i => { if (i % 25 == 0 || i == ex.Count) Console.WriteLine($"neutral: {i}/{ex.Count}"); });
        }

        var results = new List<TraitExtraction>();
        foreach (var t in want)
        {
            Console.WriteLine($"== {t.Name} ({t.Sense}, {t.Source.Kind}{(t.Source.Id is { } id ? " " + id : "")})");
            TraitExtraction r;
            try
            {
                var judged = new JudgedExtraction(judge, generator, filter, rolloutsOption, senses[t.Name], personaDir);
                r = ExtractTrait(specPath, spec, t, model, vectors, neutral, hidden, taps, share, seed, minAuc, judged);
                if (sweep && r.Usable && r.Vectors is not null && judged.Artefact is { } art && judge is not null)
                {
                    if (senses[t.Name] == TraitSense.Unwanted)
                    {
                        r.Notes.Add("no sweep: an unwanted trait is never steered towards (rule 6); its tap is the probe's rule");
                    }
                    else
                    {
                        var probe = new PersonaVectors(hidden, taps);
                        probe.Set(t.Name, r.Vectors);
                        var qs = art.EvaluationQuestions.Take(IntOption(args, "--sweep-questions", 5)).ToList();
                        var (points, best) = PersonaDescribe.Sweep(model, judge, probe, t.Name, art, qs, DoubleOption(args, "--sweep-coef", 1),
                            spec.Judge?.CoherenceFloor ?? 50, s => Console.WriteLine("  " + s));
                        r.Sweep = points;
                        if (best is { } b)
                        {
                            r.Vectors = new TraitVectors(r.Vectors.Raw, r.Vectors.Stats, b);
                            r.Notes.Add($"the sweep chose tap {PersonaVectors.TapId(b)} (highest judged trait above the coherence floor)");
                        }
                        else
                        {
                            r.Notes.Add("the sweep found no tap above the coherence floor: the probe's tap is kept");
                        }
                    }
                }
            }
            catch (PersonaSpecException e)
            {
                throw new CliException($"trait \"{t.Name}\": {e.Message}");
            }
            results.Add(r);
            PrintExtraction(r);
            if (r.Usable && r.Vectors is not null)
            {
                vectors.Set(t.Name, r.Vectors);
                vectors.Senses[t.Name] = senses[t.Name];   // after rule 5: training refuses a spec that changes it
            }
        }
        if (judge is not null)
        {
            Console.WriteLine($"judge: {judge.Asked} judgments asked, {judge.Cached} from its cache");
        }

        bool anyRefused = results.Any(r => !r.Usable);
        if (vectors.Traits.Count > 0)
        {
            vectors.Save(vectorsPath);
            spec.Vectors = new VectorsRef
            {
                File = Path.GetRelativePath(Path.GetDirectoryName(Path.GetFullPath(specPath)) ?? ".", vectorsPath).Replace('\\', '/'),
                Sha256 = PersonaVectors.FileHash(vectorsPath),
                Model = new VectorsModel { Hidden = hidden, Taps = taps, Weights = weights },
            };
            spec.Save(specPath);
            Console.WriteLine($"wrote {vectorsPath} ({vectors.Traits.Count} trait(s)) and recorded it in {specPath}");
        }

        // Rule 4 once every trait has a vector.
        PersonaCheck? whole = null;
        if (spec.Traits.All(t => vectors.Has(t.Name)))
        {
            whole = PersonaRules.WholePersona(spec, vectors);
            PrintCheck(whole);
            Console.WriteLine(whole.Ok ? "the whole persona passes rule 4" : "the spec as written is refused by rule 4 (the vectors are kept, for measuring)");
        }
        else
        {
            Console.WriteLine("not every trait has a vector yet: the whole-persona check (rule 4) waits for them");
        }
        string reportPath = Path.Combine(Path.GetDirectoryName(vectorsPath)!, "extract-report.json");
        WriteExtractReport(reportPath, spec, vectors, results, whole, judge?.Identity);
        Console.WriteLine($"wrote {reportPath}");
        return anyRefused || whole is { Ok: false } ? ExitNegativeResult : ExitOk;
    }

    /// <summary>What a pairs trait is extracted with: the judge (filter) and generator (describe), the rollouts, the
    /// trait's sense after rule 5, and the folder of the spec's artefacts and replies. <see cref="Artefact"/> is the
    /// artefact used, for the sweep.</summary>
    private sealed class JudgedExtraction(PersonaJudge? judge, IPersonaChat? generator, JudgeFilter filter, int? rollouts, string sense, string personaDir)
    {
        public PersonaJudge? Judge => judge;
        public IPersonaChat? Generator => generator;
        public JudgeFilter Filter => filter;
        public int? Rollouts => rollouts;
        public string Sense => sense;
        public string PersonaDir => personaDir;
        public TraitArtefact? Artefact { get; set; }
    }

    private static TraitExtraction ExtractPairs(string name, IPersonaModel model, TraitArtefact art, JudgedExtraction j, int rollouts,
        List<float[][]>? neutral, string rows, double share, int seed, double minAuc, Action<string> log)
    {
        j.Artefact = art;
        if (j.Judge is null && rollouts <= 1)
        {
            return PersonaExtractor.FromPairs(name, model, art, neutral, rows, share, seed, minAuc, log);
        }
        var replies = new List<ExtractionReply>();
        var r = PersonaDescribe.FromPairsJudged(name, model, art, j.Judge, j.Filter, rollouts, neutral, rows, share, seed, minAuc, log, replies);
        string folder = Path.Combine(j.PersonaDir, "extraction", name);
        string path = PersonaDescribe.WriteReplies(folder, name, j.Sense == TraitSense.Unwanted, replies, art);
        log($"replies and scores: {path} (marked extraction-only: never training data)");
        return r;
    }

    private static TraitExtraction ExtractTrait(string specPath, PersonaSpec spec, TraitSpec t, IPersonaModel model, PersonaVectors vectors,
        List<float[][]>? neutral, int hidden, int taps, double share, int seed, double minAuc, JudgedExtraction judged)
    {
        void Log(string s) => Console.WriteLine("  " + s);
        var s = t.Source;
        switch (s.Kind)
        {
            case SourceKind.Builtin:
            {
                var art = PersonaCatalogue.Get(s.Id!);
                return art.Kind == TraitArtefact.RolesKind
                    ? PersonaExtractor.FromRoles(t.Name, model, art, neutral, spec.Rows, share, seed, minAuc, Log)
                    : ExtractPairs(t.Name, model, art, judged, judged.Rollouts ?? 1, neutral, spec.Rows, share, seed, minAuc, Log);
            }
            case SourceKind.Describe:
            {
                string artPath = Path.Combine(judged.PersonaDir, "artefacts", t.Name + ".json");
                var (art, _) = PersonaDescribe.LoadOrGenerate(artPath, judged.Generator, t, judged.Sense, seed, Log);
                return ExtractPairs(t.Name, model, art, judged, judged.Rollouts ?? s.Rollouts ?? PersonaDescribe.DefaultRollouts, neutral, spec.Rows, share, seed, minAuc, Log);
            }
            case SourceKind.Roles:
            {
                var art = TraitArtefact.Load(SpecRelative(specPath, s.File!));
                if (art.Kind != TraitArtefact.RolesKind) throw new PersonaSpecException($"{s.File} is not a role list");
                return PersonaExtractor.FromRoles(t.Name, model, art, neutral, spec.Rows, share, seed, minAuc, Log);
            }
            case SourceKind.Examples:
                return PersonaExtractor.FromExamples(t.Name, model, PersonaExtractor.ReadExchanges(SpecRelative(specPath, s.Positive!)),
                    PersonaExtractor.ReadExchanges(SpecRelative(specPath, s.Negative!)), neutral, spec.Rows, share, seed, minAuc, Log);
            case SourceKind.Import when s.Probe is { } probe:
                return PersonaExtractor.FromProbe(t.Name, ProbeFile.Load(SpecRelative(specPath, probe)), hidden, taps, neutral);
            case SourceKind.Import:
                return PersonaExtractor.FromVectors(t.Name, PersonaVectors.Load(SpecRelative(specPath, s.Vectors!)), s.Trait ?? t.Name, hidden, taps);
            case SourceKind.Compose:
                return PersonaExtractor.Compose(t.Name, s, vectors, neutral);
            default:
                throw new PersonaSpecException($"source {s.Kind} cannot be extracted here");
        }
    }

    private static void PrintExtraction(TraitExtraction r)
    {
        if (r.Taps.Count > 0)
        {
            Console.WriteLine("  tap   fit d'   held d'   held AUC        gap   base mean");
            int? best = r.Vectors?.Best;
            foreach (var f in r.Taps)
            {
                string mark = best is { } b && PersonaVectors.IndexOf(f.Tap) == b ? "  <- best" : "";
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"  {f.Tap,3}  {f.FitSeparation,7:F2}   {f.HeldSeparation,7:F2}   {f.HeldAuc,8:F3}  {f.Gap,9:G4}  {f.BaseMean,10:G4}{mark}"));
            }
        }
        foreach (string n in r.Notes)
        {
            Console.WriteLine("  note: " + n);
        }
        Console.WriteLine(r.Usable ? $"  usable: {r.Verdict}" : $"  no usable direction for \"{r.Trait}\": {r.Verdict} (not written)");
    }

    private static void WriteExtractReport(string path, PersonaSpec spec, PersonaVectors vectors, List<TraitExtraction> results, PersonaCheck? whole,
        ChatIdentity? judge)
    {
        static JsonNode? Num(double x) => double.IsFinite(x) ? JsonValue.Create(Math.Round(x, 6)) : null;
        var traits = new JsonArray();
        foreach (var r in results)
        {
            traits.Add(new JsonObject
            {
                ["trait"] = r.Trait,
                ["source"] = r.Source,
                ["usable"] = r.Usable,
                ["verdict"] = r.Verdict,
                ["best"] = r.Vectors?.Best is { } b ? PersonaVectors.TapId(b) : null,
                ["positive"] = r.PositiveCount,
                ["negative"] = r.NegativeCount,
                ["heldPositive"] = r.HeldPositive,
                ["heldNegative"] = r.HeldNegative,
                ["notes"] = new JsonArray(r.Notes.Select(n => (JsonNode?)n).ToArray()),
                ["taps"] = new JsonArray(r.Taps.Select(f => (JsonNode?)new JsonObject
                {
                    ["tap"] = f.Tap,
                    ["fitSeparation"] = Num(f.FitSeparation),
                    ["heldSeparation"] = Num(f.HeldSeparation),
                    ["heldAccuracy"] = Num(f.HeldAccuracy),
                    ["heldAuc"] = Num(f.HeldAuc),
                    ["gap"] = Num(f.Gap),
                    ["baseMean"] = Num(f.BaseMean),
                }).ToArray()),
                ["sweep"] = r.Sweep is null ? null : new JsonArray(r.Sweep.Select(p => (JsonNode?)new JsonObject
                {
                    ["tap"] = p.Tap, ["trait"] = p.Trait is { } x ? Num(x) : null, ["coherence"] = p.Coherence is { } c ? Num(c) : null, ["aboveFloor"] = p.AboveFloor,
                }).ToArray()),
            });
        }
        // The cosine matrix of every extracted trait at each tap rule 4 checks at (the loss taps).
        var names = vectors.Traits.Keys.ToList();
        var cos = new JsonArray();
        foreach (int tap in PersonaRules.CheckTaps(spec, vectors))
        {
            var m = PersonaExtractor.Cosines(vectors, names, tap);
            cos.Add(new JsonObject
            {
                ["tap"] = PersonaVectors.TapId(tap),
                ["traits"] = new JsonArray(names.Select(n => (JsonNode?)n).ToArray()),
                ["cosines"] = new JsonArray(Enumerable.Range(0, names.Count).Select(i =>
                    (JsonNode?)new JsonArray(Enumerable.Range(0, names.Count).Select(j => Num(m[i, j])).ToArray())).ToArray()),
            });
        }
        var o = new JsonObject
        {
            ["spec"] = spec.Name,
            ["hash"] = spec.Hash(),
            ["catalogue"] = PersonaCatalogue.SetHash,
            ["judge"] = judge?.ToJson(),
            ["traits"] = traits,
            ["cosines"] = cos,
            ["wholePersona"] = whole is null ? null : new JsonObject
            {
                ["ok"] = whole.Ok,
                ["refusals"] = new JsonArray(whole.Refusals.Select(x => (JsonNode?)x).ToArray()),
                ["notes"] = new JsonArray(whole.Notes.Select(x => (JsonNode?)x).ToArray()),
            },
        };
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        File.WriteAllText(path, o.ToJsonString(new JsonSerializerOptions { WriteIndented = true, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping }) + "\n");
    }

    /// <summary>
    /// The GPU engine as a persona model: the prompt (with its system message) is prefilled, then the reply a token
    /// at a time (the given one, or the model's own greedy one up to the token limit), so the residual tap reports
    /// each reply token's row at every tap; the rows the spec chooses are averaged.
    /// </summary>
    private sealed class EnginePersonaModel(GpuEngine engine, ChatTemplate template, HfTokenizer tokenizer, IReadOnlySet<int> stop, int maxTokens,
        bool thinking, Dictionary<string, JsonElement>? variables, int taps, float temperature = 1f) : ISteerablePersonaModel
    {
        public int Taps => taps;

        public int Hidden { get; } = engine.HiddenWidth;

        /// <summary>The engine's residual ops; response-only ops act from the end of each exchange's prompt.</summary>
        public ResidualSteering? Steering
        {
            get => engine.Steering;
            set => engine.Steering = value;
        }

        public RowCapture Capture(PersonaExchange exchange, string rows)
        {
            var messages = new List<ChatMessage>();
            if (exchange.System is { } system)
            {
                messages.Add(new ChatMessage("system", system));
            }
            messages.Add(new ChatMessage("user", exchange.Prompt));
            var prompt = tokenizer.EncodeToIds(template.Apply(messages, thinking, null, variables)).ToArray();
            var last = new float[taps][];
            var sums = new double[taps][];
            for (int t = 0; t < taps; t++)
            {
                sums[t] = new double[Hidden];
            }
            int count = 0;
            void Add()
            {
                for (int t = 0; t < taps; t++)
                {
                    var row = last[t] ?? throw new CliException("the engine did not report every tap's residual");
                    if (row.Length != Hidden)
                    {
                        throw new CliException($"the residual is {row.Length} wide, not {Hidden}: a multi-stream residual is not read as one row here");
                    }
                    for (int h = 0; h < row.Length; h++)
                    {
                        sums[t][h] += row[h];
                    }
                }
                count++;
            }
            var seq = engine.NewSequence();
            seq.ResponseStart = prompt.Length;
            var written = new List<int>();
            var rng = exchange.Sample is { } sample ? new Random(sample) : null;
            var sampling = new SamplingConfig(exchange.Sample ?? 0, temperature);
            engine.ResidualTap = (i, r) => last[i + 1] = r;
            try
            {
                var logits = engine.Prefill(seq, prompt);
                var lead = ReplyLead(template, tokenizer, logits, exchange.Prompt, thinking, variables);
                if (lead.Count > 0)
                {
                    logits = engine.Prefill(seq, lead.ToArray());
                }
                if (rows is "last-prompt" or "response+first")
                {
                    Add();
                }
                if (rows != "last-prompt")
                {
                    int[]? given = exchange.Reply is { } reply ? tokenizer.EncodeToIds(reply).ToArray() : null;
                    int n = given?.Length ?? maxTokens;
                    for (int i = 0; i < n; i++)
                    {
                        int token = given?[i] ?? (rng is null ? ArgMax(logits) : Sampler.Sample(logits, sampling, rng));
                        if (given is null && stop.Contains(token))
                        {
                            break;
                        }
                        Array.Clear(last);
                        logits = engine.Prefill(seq, [token]);
                        written.Add(token);
                        Add();
                    }
                }
            }
            finally
            {
                engine.ResidualTap = null;
                engine.Release(seq);
            }
            var mean = sums.Select(s => s.Select(x => (float)(x / Math.Max(1, count))).ToArray()).ToArray();
            return new RowCapture(mean, count, exchange.Reply ?? tokenizer.Decode(written));
        }

        private static int ArgMax(float[] logits)
        {
            int best = 0;
            for (int v = 1; v < logits.Length; v++)
            {
                if (logits[v] > logits[best]) best = v;
            }
            return best;
        }
    }
}
