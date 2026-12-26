using System.Diagnostics;
using System.IO.Compression;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Entail;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// ── adapter-run: one adapter build run of amql-server, in its own process (docs/server.md, "Adapter build runs") ──

/// <summary>
/// <c>amql-cli adapter-run &lt;run-dir&gt;</c>: carries out the run the server described in <c>spec.json</c> (the
/// served model's container, its Entail adapters and LoRAs as they were when the run started, inputs already rendered
/// with its chat template) and writes <c>report.json</c>, <c>adapter.zip</c> and <c>result.json</c> there.
/// </summary>
public static class AdapterRun
{
    public const string SpecFile = "spec.json";
    public const string ReportFile = "report.json";
    public const string ZipFile = "adapter.zip";
    public const string ResultFile = "result.json";
    public const string LogFile = "run.log.jsonl";
    public const string AdapterFolder = "adapter";

    /// <summary>The exit code of a run that ended <c>failed</c> on its own terms (a compile error, a refused option).</summary>
    public const int ExitFailed = 3;

    public static int Execute(string runDir) => Program.AdapterRunCommand([runDir]);

    /// <summary>A LoRA run carried out in the serving process, on the engine it lends (<c>"hot": true</c>): the same
    /// spec, log, report and zip as the child's. Every failure is the run's (<c>result.json</c>) and its exit code; a
    /// cancelled one throws <see cref="OperationCanceledException"/> and leaves no result, as a killed child does.</summary>
    public static int ExecuteHot(string runDir, HotLoraHost hot) => Program.AdapterRunCommand([runDir], hot);
}

internal static partial class Program
{
    internal static int AdapterRunCommand(string[] args, HotLoraHost? hot = null)
    {
        string dir = Path.GetFullPath(Arg(args, 0) ?? throw new CliException("adapter-run requires the run's folder"));
        var spec = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, AdapterRun.SpecFile)))!.AsObject();
        string kind = (string?)spec["kind"] ?? throw new CliException("spec.json names no kind");
        var log = new StreamWriter(Path.Combine(dir, AdapterRun.LogFile), append: true) { AutoFlush = true };
        void Log(JsonObject o) => log.WriteLine(o.ToJsonString());
        void Result(string state, string? message)
        {
            var o = new JsonObject { ["state"] = state, ["finished"] = DateTime.UtcNow.ToString("o", System.Globalization.CultureInfo.InvariantCulture) };
            if (message is not null)
            {
                o["message"] = message;
            }
            File.WriteAllText(Path.Combine(dir, AdapterRun.ResultFile), o.ToJsonString());
        }
        try
        {
            int code = kind switch
            {
                "entail" => EntailRunOf(dir, spec, Log, Result),
                "lora" => LoraRunOf(dir, spec, Log, Result, hot),
                "self-train" => SelfTrainRoutineOf(dir, spec, Log, Result, hot),
                _ => throw new CliException($"unknown run kind '{kind}'"),
            };
            return code;
        }
        catch (CliException e)
        {
            Result("failed", e.Message);
            if (hot is not null)
            {
                hot.Output.WriteLine($"error: {e.Message}");
                return AdapterRun.ExitFailed;
            }
            throw;
        }
        catch (Exception e) when (hot is not null && e is not OperationCanceledException)
        {
            Result("failed", e.Message);
            hot.Output.WriteLine($"error: {e.Message}");
            return AdapterRun.ExitFailed;
        }
        finally
        {
            log.Dispose();
        }
    }

    private static List<string> Strings(JsonNode? array) =>
        (array as JsonArray)?.Select(x => (string)x!).ToList() ?? [];

    private static void ZipAdapter(string dir)
    {
        string zip = Path.Combine(dir, AdapterRun.ZipFile);
        File.Delete(zip);
        System.IO.Compression.ZipFile.CreateFromDirectory(Path.Combine(dir, AdapterRun.AdapterFolder), zip, CompressionLevel.Optimal, includeBaseDirectory: false);
    }

    private static void WriteReport(string dir, JsonObject report) =>
        File.WriteAllText(Path.Combine(dir, AdapterRun.ReportFile), report.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));

    // ── Entail ──

    private static int EntailRunOf(string dir, JsonObject spec, Action<JsonObject> log, Action<string, string?> result)
    {
        string containerDir = (string)spec["container"]!;
        string tokenizerDir = (string?)spec["tokenizer"] ?? containerDir;
        string adapterDir = Path.Combine(dir, AdapterRun.AdapterFolder);
        if (Directory.Exists(adapterDir))
        {
            Directory.Delete(adapterDir, recursive: true);
        }

        // 1. Compile against the partner's tokenizer, as 'entail adapter' does.
        try
        {
            string source = EntailMarks.Fill(File.ReadAllText((string)spec["program"]!), tokenizerDir);
            foreach (var (name, value) in (spec["constants"] as JsonObject) ?? new JsonObject())
            {
                source = EntailConstants.Set(source, $"{name}={(string?)value}");
            }
            EntailSparseAdapter.Write(source, tokenizerDir, adapterDir);
        }
        catch (EntailException e)
        {
            var match = Regex.Match(e.Message, @"^line (\d+): ");
            var error = new JsonObject { ["message"] = e.Message, ["line"] = match.Success ? int.Parse(match.Groups[1].Value) : null };
            WriteReport(dir, new JsonObject { ["compiled"] = false, ["error"] = error });
            log(new JsonObject { ["kind"] = "compile_error", ["message"] = e.Message });
            result("failed", e.Message);
            Console.Error.WriteLine($"compile error: {e.Message}");
            return AdapterRun.ExitFailed;
        }
        log(new JsonObject { ["kind"] = "compiled" });
        Console.WriteLine($"compiled:   {adapterDir}");

        var cases = File.Exists((string?)spec["cases"] ?? "") ? ReadJsonLines((string)spec["cases"]!) : [];
        var silence = File.Exists((string?)spec["silence"] ?? "") ? ReadJsonLines((string)spec["silence"]!) : [];
        var tokenizer = Tokenizer(tokenizerDir);
        var stop = ResolveStopTokens(tokenizerDir, tokenizer);
        int defaultMax = (int?)spec["max_tokens"] ?? 64;

        // 2. The cases, beside everything the model serves: its Entail adapters in order, this one last, its LoRAs in the weights.
        var overDirs = Strings(spec["entail"]);
        var names = overDirs.Select(d => Path.GetFileName(Path.GetFullPath(d).TrimEnd('/', '\\'))).Append("this").ToList();
        var loras = (spec["loras"] as JsonArray ?? []).Select(l => (LoraAdapter.Load((string)l!["path"]!), (double?)l["weight"] ?? 1.0)).ToList();
        var details = new JsonArray();
        int right = 0, firedSilent = 0, conflicts = 0;
        long tokens = 0;
        var clock = Stopwatch.StartNew();
        if (cases.Count > 0)
        {
            using var container = Vindex3Container.Open(containerDir);
            using var store = container.CreateOperandStore();
            var adapters = overDirs.Select(d => EntailAdapterRunner.Load(ShippedAdapters.Resolve(d, containerDir), tokenizerDir)).ToList();
            adapters.Add(EntailAdapterRunner.Load(adapterDir, tokenizerDir));
            // Each adapter again, stepped on the same tokens, to say whose verdict a token was.
            var shadows = adapters.Select(a => a.Sibling()).ToList();
            var partner = new DecodeSession(Planner.Plan(container, "target", store), store, LoraAdapter.Compose(loras),
                EntailWorkingSet([], container));
            var session = new SideBySideSession(partner, adapters) { PriorPrompt = ChatPriorFor(tokenizer) };
            for (int n = 0; n < cases.Count; n++)
            {
                var c = cases[n];
                string id = (string?)c["id"] ?? $"case{n}";
                session.Reset();
                shadows.ForEach(s => s.Reset());
                var prompt = tokenizer.EncodeToIds((string)c["prompt"]!).ToArray();
                session.Prefill(prompt);
                var verdicts = shadows.Select(s => s.Prefill(prompt)).ToList();
                var reply = new List<int>();
                var provenance = new JsonArray();
                bool fired = false, conflict = false;
                (string Source, string By, List<int> Tokens)? span = null;
                void Close()
                {
                    if (span is { } s)
                    {
                        provenance.Add(new JsonObject { ["text"] = tokenizer.DecodeText(s.Tokens), ["source"] = s.Source, ["by"] = s.By.Length == 0 ? null : s.By });
                    }
                }
                for (int i = 0; i < ((int?)c["max_tokens"] ?? defaultMax); i++)
                {
                    fired |= !verdicts[^1].Silent;
                    var (token, source) = session.Choose();
                    conflict |= session.Verdict.Conflict;
                    if (stop.Contains(token))
                    {
                        break;
                    }
                    string src = source switch { EntailTokenSource.Entail => "said", EntailTokenSource.Narrowed => "narrowed", _ => "model" };
                    string by = src == "model" ? "" : string.Join(",", names.Where((_, k) => !verdicts[k].Silent));
                    if (span is not { } open || open.Source != src || open.By != by)
                    {
                        Close();
                        span = (src, by, new List<int>());
                    }
                    span.Value.Tokens.Add(token);
                    reply.Add(token);
                    session.Step(token);
                    verdicts = shadows.Select(s => s.Step(token)).ToList();
                }
                Close();
                tokens += reply.Count;
                string output = tokenizer.DecodeText(reply);
                string expect = (string?)c["expect"] ?? "";
                bool ok = output.Trim().StartsWith(expect.Trim(), StringComparison.Ordinal);
                bool mustFire = (bool?)c["must_fire"] ?? false;
                right += ok ? 1 : 0;
                firedSilent += fired && c["must_fire"] is not null && !mustFire ? 1 : 0;
                conflicts += conflict ? 1 : 0;
                details.Add(new JsonObject
                {
                    ["id"] = id, ["right"] = ok, ["fired"] = fired, ["must_fire"] = c["must_fire"]?.DeepClone(), ["conflict"] = conflict,
                    ["output"] = output, ["provenance"] = provenance,
                });
                log(new JsonObject { ["kind"] = "case", ["step"] = n + 1, ["of"] = cases.Count, ["id"] = id, ["right"] = ok, ["fired"] = fired });
                Console.WriteLine($"case {n + 1}/{cases.Count} {id}: {(ok ? "right" : "wrong")}{(fired ? ", fired" : "")}{(conflict ? ", conflict" : "")}");
            }
            adapters.ForEach(a => a.Dispose());
        }
        double msPerToken = tokens > 0 ? clock.Elapsed.TotalMilliseconds / tokens : 0;

        // 3. The silence: each text read through this program alone, counting the positions where it spoke or narrowed.
        int positions = 0, spoke = 0, narrowed = 0;
        if (silence.Count > 0)
        {
            using var program = EntailAdapterRunner.Load(adapterDir, tokenizerDir);
            foreach (var s in silence)
            {
                program.Reset();
                var ids = tokenizer.EncodeToIds((string)s["text"]!).ToArray();
                for (int i = 0; i < ids.Length; i++)
                {
                    var v = i == 0 ? program.Prefill(ids[..1]) : program.Step(ids[i]);
                    positions++;
                    if (v.Say is not null || v.Prefers.Count > 0)
                    {
                        spoke++;
                    }
                    else if (!v.Silent)
                    {
                        narrowed++;
                    }
                }
            }
            log(new JsonObject { ["kind"] = "silence", ["positions"] = positions, ["spoke"] = spoke, ["narrowed"] = narrowed });
        }

        WriteReport(dir, new JsonObject
        {
            ["compiled"] = true,
            ["cases"] = details,
            ["right"] = right,
            ["of"] = cases.Count,
            ["fired_when_silent_expected"] = firedSilent,
            ["silence"] = new JsonObject { ["positions"] = positions, ["spoke"] = spoke, ["narrowed"] = narrowed },
            ["conflicts"] = conflicts,
            ["ms_per_token"] = Math.Round(msPerToken, 3),
        });
        ZipAdapter(dir);
        log(new JsonObject { ["kind"] = "finished" });
        result("finished", null);
        Console.WriteLine($"right {right} of {cases.Count}; silence: {spoke} spoke, {narrowed} narrowed in {positions} positions");
        return ExitOk;
    }

    private static List<JsonObject> ReadJsonLines(string path) =>
        File.ReadAllLines(path).Where(l => l.Trim().Length > 0).Select(l => JsonNode.Parse(l)!.AsObject()).ToList();

    // ── LoRA ──

    private static int LoraRunOf(string dir, JsonObject spec, Action<JsonObject> log, Action<string, string?> result, HotLoraHost? hot)
    {
        string containerDir = (string)spec["container"]!;
        string trained = Path.Combine(dir, "trained");
        var args = new List<string> { containerDir, "--data", (string)spec["data"]!, "--out", trained };
        if ((string?)spec["eval"] is { } eval)
        {
            args.AddRange(["--eval", eval]);
        }
        if ((string?)spec["anchors"] is { } anchors)
        {
            args.AddRange(["--anchors", anchors]);
        }
        if ((string?)spec["tokenizer"] is { } tokenizer)
        {
            args.AddRange(["--tokenizer", tokenizer]);
        }
        var over = (spec["loras"] as JsonArray ?? []).Select(l => (string)l!["path"]!).ToList();
        if (over.Count > 0)
        {
            args.AddRange(["--over", string.Join(",", over)]);
        }
        args.AddRange(Strings(spec["arguments"]));
        log(new JsonObject { ["kind"] = "lora-train", ["arguments"] = new JsonArray(args.Select(a => (JsonNode?)a).ToArray()) });
        LoraTrain(args.ToArray(), hot);

        string adapterDir = Path.Combine(dir, AdapterRun.AdapterFolder);
        if (Directory.Exists(adapterDir))
        {
            Directory.Delete(adapterDir, recursive: true);
        }
        Directory.CreateDirectory(adapterDir);
        foreach (var file in new[] { LoraAdapter.ConfigFile, LoraAdapter.TensorsFile })
        {
            File.Copy(Path.Combine(trained, file), Path.Combine(adapterDir, file));
        }
        File.Copy(Path.Combine(trained, "report.json"), Path.Combine(dir, AdapterRun.ReportFile), overwrite: true);
        if ((string?)spec["self_train"] is { } selfTrain)
        {
            // A self-train run: the sealed test's before and after, from the eval this training scored.
            string report = SelfTrainRun.WriteReport(selfTrain, Path.Combine(trained, "report.json"),
                DateTime.UtcNow - DateTime.Parse((string)spec["started"]!, null, System.Globalization.DateTimeStyles.RoundtripKind));
            File.Copy(report, Path.Combine(dir, "report.md"), overwrite: true);
        }
        ZipAdapter(dir);
        log(new JsonObject { ["kind"] = "finished" });
        result("finished", null);
        return ExitOk;
    }
}
