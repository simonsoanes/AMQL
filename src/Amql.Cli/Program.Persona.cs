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
// describe (the generator and judge through a server), measure, generate, bake, flag and profile are
// later pieces of the design and say so.

internal static partial class Program
{
    private static int PersonaCommand(string[] args) => Arg(args, 0) switch
    {
        "extract" => PersonaExtractCommand(args[1..]),
        "check" => PersonaCheckCommand(args[1..]),
        "bake" => PersonaBakeCommand(args[1..]),
        "flag" => PersonaFlagCommand(args[1..]),
        "measure" or "generate" or "profile" or "spec" =>
            throw new CliException($"persona {args[0]} is not built yet (docs/persona-vectors.md, section 8); extract, check, bake and flag are"),
        _ => throw new CliException("persona takes extract, check, bake or flag (see --help)"),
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
        Path.IsPathRooted(path) ? path : Path.GetFullPath(Path.Combine(Path.GetDirectoryName(Path.GetFullPath(specPath)) ?? ".", path));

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
        var check = PersonaRules.Validate(spec, null, vectors);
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

        var spec = LoadPersonaSpec(specPath);
        var pre = PersonaRules.Validate(spec);
        PrintCheck(pre);
        if (!pre.Ok)
        {
            throw new CliException("the persona spec is refused (above); nothing extracted");
        }
        if (only is not null && spec.Trait(only) is null) throw new CliException($"the spec has no trait \"{only}\"");
        var describe = spec.Traits.Where(t => t.Source.Kind == SourceKind.Describe).Select(t => t.Name).ToList();

        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var stop = ResolveStopTokens(dir, tokenizer);
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, plan) = DistilEngine(store, container, args);
        using var _s = session;
        int taps = plan.Schedule.Count + 1;
        int hidden = engine.HiddenWidth;
        var model = new EnginePersonaModel(engine, template, tokenizer, stop, maxTokens, thinking, variables, taps);
        string weights = ContainerWeightsHash(container);

        string vectorsPath = VectorsPath(specPath, spec);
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
        if (want.Any(t => describe.Contains(t.Name)))
        {
            throw new CliException($"describe extraction (the generator and judge through a server) is not built yet: {string.Join(", ", describe)}; " +
                "give those traits examples or import sources for now, or extract the others with --trait");
        }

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
                r = ExtractTrait(specPath, spec, t, model, vectors, neutral, hidden, taps, share, seed, minAuc);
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
            }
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
        WriteExtractReport(reportPath, spec, vectors, results, whole);
        Console.WriteLine($"wrote {reportPath}");
        return anyRefused || whole is { Ok: false } ? ExitNegativeResult : ExitOk;
    }

    private static TraitExtraction ExtractTrait(string specPath, PersonaSpec spec, TraitSpec t, IPersonaModel model, PersonaVectors vectors,
        List<float[][]>? neutral, int hidden, int taps, double share, int seed, double minAuc)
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
                    : PersonaExtractor.FromPairs(t.Name, model, art, neutral, spec.Rows, share, seed, minAuc, Log);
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

    private static void WriteExtractReport(string path, PersonaSpec spec, PersonaVectors vectors, List<TraitExtraction> results, PersonaCheck? whole)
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
        bool thinking, Dictionary<string, JsonElement>? variables, int taps) : IPersonaModel
    {
        public int Taps => taps;

        public int Hidden { get; } = engine.HiddenWidth;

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
            var written = new List<int>();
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
                        int token = given?[i] ?? ArgMax(logits);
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
