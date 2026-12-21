using System.Globalization;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Persona;

namespace Amql.Cli;

// ── persona profile and persona spec --from-profile: the CLI side ────────────
//
// The stages, statistics and comparison are in PersonaProfile.cs; the spec from a profile is PersonaFromProfile.
// persona profile <container> [--out <name.persona-profile.json>] [--judge <server>[:model]] [--patch <p>]
//   [--against <profile>] [--quick] [--traits a,b] [--rollouts 5] [--rollouts-extract 2] [--questions N]
//   [--axis-questions 10] [--axis-roles N] [--neutral <prompts>] [--seed 0] [--bootstrap 1000]
//   [--stage model|judge|all] [--max-tokens 160] [--think]
// persona spec --from-profile <profile> --out <spec.persona.json> [--towards <other profile>] [--name <n>]

internal static partial class Program
{
    /// <summary>A profile's folder: the file's path without <c>.json</c>.</summary>
    private static string ProfileFolder(string profilePath) =>
        profilePath.EndsWith(".json", StringComparison.OrdinalIgnoreCase) ? profilePath[..^5] : profilePath + ".d";

    private static int PersonaProfileCommand(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("persona profile requires a container directory");
        string name = Path.GetFileName(Path.GetFullPath(dir).TrimEnd('\\', '/'));
        string outPath = OptionValue(args, "--out") ?? name + ".persona-profile.json";
        string folder = ProfileFolder(outPath);
        string stage = OptionValue(args, "--stage") ?? "all";
        if (stage is not ("model" or "judge" or "all")) throw new CliException("--stage is model, judge or all");
        string? patchPath = OptionValue(args, "--patch");
        var o = new ProfileOptions
        {
            Rollouts = IntOption(args, "--rollouts", 5),
            RolloutsExtract = IntOption(args, "--rollouts-extract", 2),
            Seed = IntOption(args, "--seed", 0),
            Bootstrap = IntOption(args, "--bootstrap", 1000),
            AxisQuestions = IntOption(args, "--axis-questions", 10),
            AxisRoles = IntOptionOrNull(args, "--axis-roles"),
            Questions = IntOptionOrNull(args, "--questions"),
            Traits = OptionValue(args, "--traits")?.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries),
        };
        if (HasOption(args, "--quick"))
        {
            o = ProfileOptions.Quick(o);
        }
        foreach (string id in o.Traits ?? [])
        {
            if (!PersonaCatalogue.Contains(id)) throw new CliException($"--traits: no built-in trait \"{id}\" ({string.Join(", ", PersonaCatalogue.Ids)})");
        }
        var profiler = new PersonaProfiler(folder, o, Console.WriteLine);
        string modelInfo = Path.Combine(folder, "model.json");
        if (stage is "model" or "all")
        {
            var neutral = OptionValue(args, "--neutral") is { } nf ? PersonaExtractor.ReadExchanges(nf) : new List<PersonaExchange>();
            if (neutral.Count == 0)
            {
                Console.WriteLine("note: no --neutral prompts: uNeutral is not reported, and each trait's base mean is the midpoint of its poles");
            }
            var patch = patchPath is null ? null : WeightPatch.Load(patchPath);
            using var pe = new PersonaEngine(dir, args, patch, 160);
            var info = new ProfileModel(name, pe.Weights, patchPath is null ? null : Path.GetFullPath(patchPath), pe.Hidden, pe.Taps);
            File.WriteAllText(modelInfo, new JsonObject
            {
                ["name"] = info.Name, ["weights"] = info.Weights, ["patch"] = info.Patch, ["hidden"] = info.Hidden, ["taps"] = info.Taps,
            }.ToJsonString(PersonaJudge.Indented) + "\n");
            profiler.RunModel(pe.Model, neutral, (info.Weights ?? "") + "|" + (patchPath is null ? "" : PersonaVectors.FileHash(patchPath)) + "|" + (HasOption(args, "--think") ? "think" : "")
                + "|" + IntOption(args, "--max-tokens", 160));
            Console.WriteLine($"model stage: {profiler.Captures} replies written to {folder}");
        }
        if (!File.Exists(modelInfo))
        {
            throw new CliException($"{folder} has no model stage yet: run --stage model (or all) first");
        }
        var mi = JsonNode.Parse(File.ReadAllText(modelInfo))!.AsObject();
        var model = new ProfileModel((string)mi["name"]!, (string?)mi["weights"], (string?)mi["patch"], (int)mi["hidden"]!, (int)mi["taps"]!);
        if (stage == "model")
        {
            Console.WriteLine("stopped after the model stage: run again with --stage judge (or all) to judge and write the profile");
            return ExitOk;
        }
        using var http = new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
        PersonaJudge? judge = null;
        if (JudgeNamed(args, null))
        {
            judge = ConnectJudge(http, args, null, Path.Combine(folder, PersonaProfiler.JudgeCacheFile));
            profiler.RunJudge(judge);
            Console.WriteLine($"judge: {judge.Identity}; {judge.Asked} judgments asked, {judge.Cached} from its cache");
        }
        else
        {
            Console.WriteLine("note: no judge (--judge <server>[:model]): the profile has the activation side only");
        }
        var profile = profiler.Assemble(model, judge);
        if (OptionValue(args, "--against") is { } againstPath)
        {
            try
            {
                var other = JsonNode.Parse(File.ReadAllText(againstPath))!.AsObject();
                profile["against"] = PersonaProfiler.Compare(profile, folder, other, ProfileFolder(againstPath), againstPath);
            }
            catch (PersonaSpecException e)
            {
                throw new CliException(e.Message);
            }
        }
        File.WriteAllText(outPath, profile.ToJsonString(PersonaJudge.Indented) + "\n");
        PrintProfile(profile);
        Console.WriteLine($"wrote {outPath}");
        return ExitOk;
    }

    private static void PrintProfile(JsonObject p)
    {
        static string F(JsonNode? n, string fmt = "0.00") => n is null ? "-" : ((double)n).ToString(fmt, CultureInfo.InvariantCulture);
        Console.WriteLine();
        Console.WriteLine("trait            status                 behaviour (95%)        u (95%)              implied   tap");
        foreach (var t in (p["traits"] as JsonArray ?? []).OfType<JsonObject>())
        {
            var b = t["behaviour"];
            var a = t["activation"];
            Console.WriteLine($"{(string?)t["name"],-16} {(string?)t["status"],-22} {F(b?["score"], "0.0"),5} [{F(b?["low"], "0.0")}, {F(b?["high"], "0.0")}]   " +
                $"{F(a?["u"]),5} [{F(a?["low"])}, {F(a?["high"])}]   {F(a?["impliedScore"], "0.0"),6}   {(a?["tap"] is { } tap ? (int)tap : -1),3}");
        }
        if (p["assistant"] is JsonObject ax)
        {
            Console.WriteLine($"assistant axis: separation {F(ax["separation"])}, leaves {F(ax["leaves"])}, in-role position {F(ax["rolePosition"])}, tap {ax["tap"]}");
        }
        if (p["against"] is JsonObject ag)
        {
            Console.WriteLine($"against {(string?)ag["profile"]}:");
            foreach (var t in (ag["traits"] as JsonArray ?? []).OfType<JsonObject>())
            {
                Console.WriteLine($"  {(string?)t["name"],-16} behaviour {F(t["behaviour"]?["difference"], "+0.0;-0.0")} ({(string?)t["behaviour"]?["reading"] ?? "-"}), " +
                    $"u {F(t["u"]?["difference"], "+0.00;-0.00")} ({(string?)t["u"]?["reading"] ?? "-"})" +
                    (t["shift"] is { } s ? $", shift {F(s, "+0.00;-0.00")} gaps, cosine {F(t["cosine"], "0.000")}, explained {F(t["explained"], "0.00")}" : ""));
            }
        }
    }

    // persona spec --from-profile <profile> --out <spec.persona.json> [--towards <other profile>] [--name <n>]
    private static int PersonaSpecCommand(string[] args)
    {
        string from = OptionValue(args, "--from-profile") ?? throw new CliException("persona spec takes --from-profile <profile>");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("--out <spec.persona.json> is required");
        var profile = JsonNode.Parse(File.ReadAllText(from))!.AsObject();
        JsonObject? towards = OptionValue(args, "--towards") is { } tp ? JsonNode.Parse(File.ReadAllText(tp))!.AsObject() : null;
        string name = OptionValue(args, "--name") ?? Path.GetFileName(outPath).Replace(PersonaSpec.Extension, "", StringComparison.OrdinalIgnoreCase);
        PersonaFromProfile.Result r;
        try
        {
            r = PersonaFromProfile.Build(profile, ProfileFolder(from), towards, name);
        }
        catch (PersonaSpecException e)
        {
            throw new CliException(e.Message);
        }
        foreach (string n in r.Notes)
        {
            Console.WriteLine("note: " + n);
        }
        string vectorsPath = VectorsPath(outPath, r.Spec);
        r.Vectors.Save(vectorsPath);
        r.Spec.Vectors = new VectorsRef
        {
            File = Path.GetRelativePath(Path.GetDirectoryName(Path.GetFullPath(outPath)) ?? ".", vectorsPath).Replace('\\', '/'),
            Sha256 = PersonaVectors.FileHash(vectorsPath),
            Model = new VectorsModel { Hidden = r.Vectors.Hidden, Taps = r.Vectors.TapCount, Weights = (string?)profile["model"]?["weights"] },
        };
        var check = PersonaRules.Validate(r.Spec, null, r.Vectors);
        PrintCheck(check);
        r.Spec.Save(outPath);
        Console.WriteLine($"wrote {outPath} ({r.Spec.Traits.Count} traits) and {vectorsPath}; {(check.Ok ? "accepted" : "the spec as written is refused (above)")}");
        return check.Ok ? ExitOk : ExitNegativeResult;
    }
}
