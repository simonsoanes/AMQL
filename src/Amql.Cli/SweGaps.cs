using System.Globalization;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Bench;

namespace Amql.Cli;

/// <summary>
/// <c>swe-bench gaps</c>: what a model that failed a task does not know. Three steps, each a plain chat request:
/// <list type="number">
/// <item><b>Diagnose.</b> An analyst model reads the issue, the repository's own documents, how the failed attempt
/// went and what it left, and (when there is one) the files a passed attempt left. It names the subject areas whose
/// lack explains the failure, and writes closed-book questions for each with the facts a right answer states.</item>
/// <item><b>Probe.</b> The model under test answers every question with no tools and no repository. So does the
/// analyst model, in a fresh conversation that has seen none of the above: the control.</item>
/// <item><b>Grade.</b> The analyst marks each answer against the question's facts.</item>
/// </list>
/// An area is a <b>confirmed gap</b> when the control answers its questions and the model under test does not: a
/// claim by the analyst that no probe bears out is reported as unconfirmed, and one the control cannot answer either
/// as a bad probe. Hidden tests and the task's reference solution are never read.
/// </summary>
public static class SweGaps
{
    /// <summary>One closed-book question: its reference answer and the facts a right answer states.</summary>
    public sealed record Probe(string Question, string Answer, string[] Key);

    /// <summary>A subject area the analyst names. <paramref name="Kind"/> is <c>knowledge</c> (facts and techniques
    /// that can be taught) or <c>practice</c> (how the work was done: not testing, not reading), which training on
    /// knowledge does not mend.</summary>
    public sealed record Area(string Id, string Name, string Kind, string Summary, string Evidence, Probe[] Probes);

    /// <summary>An area measured: the mean mark (0 to 1) of the model under test and of the control over its probes.</summary>
    public sealed record Measured(Area Area, double Student, double Control, double[] StudentMarks, double[] ControlMarks)
    {
        /// <summary><c>gap</c>: the control knows it and the model does not. <c>known</c>: the model answers too.
        /// <c>bad-probe</c>: the control cannot answer its own side's questions. <c>unclear</c>: between.</summary>
        public string Verdict => Classify(Student, Control);
    }

    public static string Classify(double student, double control) =>
        control < 0.6 ? "bad-probe" : student >= 0.75 ? "known" : control - student >= 0.35 ? "gap" : "unclear";

    public const string AnalystSystem = """
        You find out what a coding model does not know. You are given a task it failed, the documents the task's
        repository carries, how its attempt went and what it left, and sometimes the files a passed attempt left.

        Name the subject areas whose lack best explains the failure. An area is a general subject that would matter on
        other tasks too (for example "bank conflicts in shared memory", "floating-point summation order",
        "interval trees"), never this task's own details. Give each a kind:
        - "knowledge": facts, techniques or algorithms the model did not know or got wrong. These can be taught.
        - "practice": how it worked (it did not test, did not read, gave up, lost track). Not teachable as facts.
        What the repository's documents state is not background knowledge: if the model failed to use what a document
        says, that is practice; if it could not turn it into a working technique, name the technique.

        For each area write closed-book questions: answerable by someone who knows the subject, without the repository,
        the task or any tool. Each has one definite answer. Give the answer, and "key": the two to four short facts a
        right answer must state. Ask for understanding that the failure shows missing (how, why, what goes wrong),
        not trivia, and do not ask about this task.

        Reply with one JSON object and nothing else:
        {"areas": [{"id": "kebab-case", "name": "...", "kind": "knowledge" | "practice", "summary": "what is missing",
          "evidence": "what in the attempt shows it", "probes": [{"question": "...", "answer": "...", "key": ["...", "..."]}]}]}
        """;

    public const string ProbeSystem =
        "Answer the question precisely and briefly, from what you know. No tools are available. If you do not know, say so.";

    public const string GraderSystem = """
        You mark answers to a question. You are given the question, the facts a right answer states, and several answers.
        For each answer give a mark: 1 when it states every fact correctly, 0.5 when it states some and contradicts
        none, 0 when it states none, contradicts one, or says it does not know. Mark the content, not the wording or
        length. Reply with one JSON object and nothing else: {"marks": [m1, m2, ...]} in the order of the answers.
        """;

    /// <summary>The analyst's request: the issue, the repository's documents, the failed attempt, a passed one's files.</summary>
    public static string DiagnosePrompt(string task, string problem, string documents, string steps, string lastReply, string left,
        string? reference, int maxAreas, int probes)
    {
        var sb = new StringBuilder();
        sb.AppendLine(CultureInfo.InvariantCulture, $"Name at most {maxAreas} areas, the ones that explain most first, each with {probes} questions.");
        sb.AppendLine().AppendLine(CultureInfo.InvariantCulture, $"# The task ({task})").AppendLine().AppendLine(problem.Trim());
        if (documents.Length > 0)
        {
            sb.AppendLine().AppendLine("# The repository's documents").AppendLine().AppendLine(documents.Trim());
        }
        sb.AppendLine().AppendLine("# The failed attempt").AppendLine().AppendLine("Its steps (each call with the start of its result):")
            .AppendLine(steps.Trim());
        if (lastReply.Trim().Length > 0)
        {
            sb.AppendLine().AppendLine("Its last words:").AppendLine(lastReply.Trim());
        }
        sb.AppendLine().AppendLine("The files it left changed:").AppendLine(left.Length > 0 ? left.Trim() : "(none)");
        if (reference is { Length: > 0 })
        {
            sb.AppendLine().AppendLine("# What a passed attempt left").AppendLine().AppendLine(reference.Trim());
        }
        return sb.ToString();
    }

    /// <summary>The areas in the analyst's reply: the last JSON object with an <c>areas</c> array, each area with at
    /// least one usable probe. Ids are made unique; a kind other than the two is read as knowledge.</summary>
    public static List<Area> ParseAreas(string reply, int maxAreas, int maxProbes)
    {
        var areas = new List<Area>();
        var root = SweImprove.JsonObjects(reply).LastOrDefault(o => o["areas"] is JsonArray);
        foreach (var node in root?["areas"] as JsonArray ?? [])
        {
            if (node is not JsonObject a || Text(a["name"]) is not { Length: > 0 } name)
            {
                continue;
            }
            var probes = new List<Probe>();
            foreach (var p in a["probes"] as JsonArray ?? [])
            {
                string[] key = (p?["key"] as JsonArray ?? []).Select(Text).Where(k => k is { Length: > 0 }).Select(k => k!).ToArray();
                if (Text(p?["question"]) is { Length: > 0 } question && key.Length > 0 && probes.Count < maxProbes)
                {
                    probes.Add(new Probe(question, Text(p?["answer"]) ?? "", key));
                }
            }
            if (probes.Count == 0)
            {
                continue;
            }
            string id = Text(a["id"]) is { Length: > 0 } given ? given : name.ToLowerInvariant().Replace(' ', '-');
            for (int n = 2; areas.Any(x => x.Id == id); n++)
            {
                id = $"{id.TrimEnd('0', '1', '2', '3', '4', '5', '6', '7', '8', '9').TrimEnd('-')}-{n}";
            }
            areas.Add(new Area(id, name, Text(a["kind"]) == "practice" ? "practice" : "knowledge", Text(a["summary"]) ?? "",
                Text(a["evidence"]) ?? "", [.. probes]));
            if (areas.Count == maxAreas)
            {
                break;
            }
        }
        return areas;
    }

    private static string? Text(JsonNode? node) => node is JsonValue v && v.TryGetValue<string>(out var s) ? s.Trim() : null;

    /// <summary>The grader's request for one probe: the question, its facts, the answers in order.</summary>
    public static string GradePrompt(Probe probe, IReadOnlyList<string> answers)
    {
        var sb = new StringBuilder();
        sb.AppendLine("Question:").AppendLine(probe.Question).AppendLine().AppendLine("Facts a right answer states:");
        foreach (string k in probe.Key)
        {
            sb.AppendLine("- " + k);
        }
        for (int i = 0; i < answers.Count; i++)
        {
            sb.AppendLine().AppendLine(CultureInfo.InvariantCulture, $"Answer {i + 1}:")
                .AppendLine(answers[i].Trim().Length > 0 ? SweBench.Clip(answers[i].Trim(), 4000) : "(no answer)");
        }
        return sb.ToString();
    }

    /// <summary>The marks in the grader's reply, one an answer; an answer it gave no mark is 0, a mark is held to 0..1.</summary>
    public static double[] ParseMarks(string reply, int answers)
    {
        var marks = new double[answers];
        var given = SweImprove.JsonObjects(reply).LastOrDefault(o => o["marks"] is JsonArray)?["marks"] as JsonArray;
        for (int i = 0; i < answers && given is not null && i < given.Count; i++)
        {
            if (given[i] is JsonValue v && v.TryGetValue<double>(out double m))
            {
                marks[i] = Math.Clamp(m, 0, 1);
            }
        }
        return marks;
    }

    /// <summary>The report as text a person reads: confirmed gaps first.</summary>
    public static string Describe(string task, IReadOnlyList<Measured> measured)
    {
        var sb = new StringBuilder();
        sb.AppendLine(CultureInfo.InvariantCulture, $"# Knowledge gaps: {task}").AppendLine();
        sb.AppendLine("| Area | Kind | Model | Control | Verdict |").AppendLine("|---|---|---|---|---|");
        foreach (var m in Ordered(measured))
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"| {m.Area.Name} | {m.Area.Kind} | {m.Student:0.00} | {m.Control:0.00} | {m.Verdict} |");
        }
        foreach (var m in Ordered(measured))
        {
            sb.AppendLine().AppendLine(CultureInfo.InvariantCulture, $"## {m.Area.Name} ({m.Verdict})").AppendLine()
                .AppendLine(m.Area.Summary).AppendLine().AppendLine("Evidence: " + m.Area.Evidence);
            for (int i = 0; i < m.Area.Probes.Length; i++)
            {
                sb.AppendLine().AppendLine(CultureInfo.InvariantCulture,
                    $"- {m.Area.Probes[i].Question} (model {m.StudentMarks[i]:0.#}, control {m.ControlMarks[i]:0.#})");
            }
        }
        return sb.ToString();
    }

    public static IEnumerable<Measured> Ordered(IEnumerable<Measured> measured) =>
        measured.OrderBy(m => m.Verdict switch { "gap" => 0, "unclear" => 1, "known" => 2, _ => 3 }).ThenByDescending(m => m.Control - m.Student);

    // ── the command ─────────────────────────────────────────────────────────

    // swe-bench gaps --task <id> --attempt <run-out-dir> [--reference <run-out-dir>] [--tasks dir]
    //   --endpoint <url/v1> [--model m] [--api-key k]   (the model under test; and the run options: --max-tokens, --effort, …)
    //   [--analyst-endpoint <url/v1>] [--analyst-model m] [--analyst-key k] [--analyst-max-tokens 16384] [--analyst-request <json>]
    //   [--areas 6] [--probes 4] [--out <dir>]
    public static int Run(string[] args, Func<string[], string, string?> option, Func<string[], string, bool> has)
    {
        string endpoint = (option(args, "--endpoint") ?? "http://127.0.0.1:8080/v1").TrimEnd('/');
        string model = option(args, "--model") ?? "default";
        string? key = option(args, "--api-key") ?? Environment.GetEnvironmentVariable("AMQL_API_KEY");
        bool external = option(args, "--analyst-endpoint") is not null;
        string analystEndpoint = (option(args, "--analyst-endpoint") ?? endpoint).TrimEnd('/');
        string analystModel = option(args, "--analyst-model") ?? model;
        string? analystKey = option(args, "--analyst-key") ?? (external ? Environment.GetEnvironmentVariable("AMQL_ANALYST_KEY") : key);
        var tasks = SweBench.Tasks(args, option);
        if (tasks.Count != 1)
        {
            throw new CliException("swe-bench gaps takes one task: --task <id>");
        }
        var task = tasks[0];
        string attempt = option(args, "--attempt") ?? throw new CliException("--attempt <dir> is required: a failed attempt's output folder (swe-bench run --out)");
        string? reference = option(args, "--reference");
        int maxAreas = int.Parse(option(args, "--areas") ?? "6", CultureInfo.InvariantCulture);
        int probes = int.Parse(option(args, "--probes") ?? "4", CultureInfo.InvariantCulture);
        string outDir = option(args, "--out") ?? Path.Combine("runs", "swe-gaps-" + DateTime.Now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture));
        Directory.CreateDirectory(outDir);

        var sampling = SweBench.Sampling(args, option, has);
        var analystSampling = SweBench.Sampling(
            ["--max-tokens", option(args, "--analyst-max-tokens") ?? "16384", "--stream",
             .. (option(args, "--analyst-request") is { } ar ? new[] { "--request", ar } : [])], option, has);
        using var http = Client(key);
        using var analystHttp = Client(analystKey);

        string Ask(HttpClient client, string at, string who, JsonObject fields, string system, string user)
        {
            var body = fields.DeepClone().AsObject();
            body["model"] = who;
            body["messages"] = new JsonArray(new JsonObject { ["role"] = "system", ["content"] = system },
                new JsonObject { ["role"] = "user", ["content"] = user });
            return (string?)SweBench.Complete(client, at, body, out _, out _)["content"] ?? "";
        }

        // ── diagnose ──
        string attemptDir = AttemptDir(attempt, task.Id);
        var messages = JsonNode.Parse(File.ReadAllText(Path.Combine(attemptDir, "messages.json")))!.AsArray();
        var (steps, lastReply) = SweImprove.Summarise(messages, 60);
        string prompt = DiagnosePrompt(task.Id, task.Problem, Documents(task), steps, lastReply, Files(Path.Combine(attemptDir, "changed"), 16_000),
            reference is null ? null : Files(Path.Combine(AttemptDir(reference, task.Id), "changed"), 32_000), maxAreas, probes);
        File.WriteAllText(Path.Combine(outDir, "diagnose-prompt.md"), prompt);
        Console.WriteLine($"swe-bench gaps: {task.Id}; model {model}, analyst {analystModel}{(external ? $" at {analystEndpoint}" : "")}" +
                          $"{(reference is null ? "" : ", with a passed attempt for reference")}");
        string diagnosis = Ask(analystHttp, analystEndpoint, analystModel, analystSampling, AnalystSystem, prompt);
        File.WriteAllText(Path.Combine(outDir, "diagnosis.txt"), diagnosis);
        var areas = ParseAreas(diagnosis, maxAreas, probes);
        if (areas.Count == 0)
        {
            Console.WriteLine("the analyst named no area with a usable question (its reply is in diagnosis.txt)");
            return 1;
        }

        // ── probe and grade ──
        var measured = new List<Measured>();
        var detail = new JsonArray();
        foreach (var area in areas)
        {
            Console.WriteLine($"{area.Id} ({area.Kind}): {area.Name}");
            var student = new double[area.Probes.Length];
            var control = new double[area.Probes.Length];
            var probesOut = new JsonArray();
            for (int i = 0; i < area.Probes.Length; i++)
            {
                var probe = area.Probes[i];
                string own = Ask(http, endpoint, model, sampling, ProbeSystem, probe.Question);
                string blind = Ask(analystHttp, analystEndpoint, analystModel, analystSampling, ProbeSystem, probe.Question);
                double[] marks = ParseMarks(Ask(analystHttp, analystEndpoint, analystModel, analystSampling, GraderSystem,
                    GradePrompt(probe, [own, blind])), 2);
                (student[i], control[i]) = (marks[0], marks[1]);
                Console.WriteLine($"  model {marks[0]:0.#}  control {marks[1]:0.#}  {SweBench.Clip(probe.Question.Replace('\n', ' '), 110)}");
                probesOut.Add(new JsonObject
                {
                    ["question"] = probe.Question, ["answer"] = probe.Answer,
                    ["key"] = new JsonArray(probe.Key.Select(k => (JsonNode?)k).ToArray()),
                    ["model_answer"] = own, ["model_mark"] = marks[0], ["control_answer"] = blind, ["control_mark"] = marks[1],
                });
            }
            var m = new Measured(area, student.Average(), control.Average(), student, control);
            measured.Add(m);
            detail.Add(new JsonObject
            {
                ["id"] = area.Id, ["name"] = area.Name, ["kind"] = area.Kind, ["summary"] = area.Summary, ["evidence"] = area.Evidence,
                ["model"] = m.Student, ["control"] = m.Control, ["verdict"] = m.Verdict, ["probes"] = probesOut,
            });
            Console.WriteLine($"  => model {m.Student:0.00}, control {m.Control:0.00}: {m.Verdict}");
        }
        File.WriteAllText(Path.Combine(outDir, "gaps.json"), new JsonObject
        {
            ["task"] = task.Id, ["model"] = model, ["analyst"] = analystModel, ["areas"] = detail,
        }.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        File.WriteAllText(Path.Combine(outDir, "gaps.md"), Describe(task.Id, measured));
        var gaps = measured.Where(m => m.Verdict == "gap").ToList();
        Console.WriteLine($"\n{gaps.Count} confirmed gap(s) of {measured.Count} areas" +
                          $"{(gaps.Count > 0 ? ": " + string.Join(", ", Ordered(gaps).Select(g => g.Area.Id)) : "")}; report in {outDir}");
        return 0;
    }

    private static HttpClient Client(string? key)
    {
        var http = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
        if (key is { Length: > 0 })
        {
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", key);
        }
        return http;
    }

    /// <summary>An attempt's folder: <c>dir/task</c> as <c>swe-bench run --out</c> writes it, or <c>dir</c> itself.</summary>
    private static string AttemptDir(string dir, string task)
    {
        foreach (string d in new[] { Path.Combine(dir, task), dir })
        {
            if (File.Exists(Path.Combine(d, "messages.json")))
            {
                return d;
            }
        }
        throw new CliException($"no attempt of {task} in {dir} (a folder with messages.json, as swe-bench run --out writes)");
    }

    /// <summary>The repository's own documents (what is not code), for the analyst to tell given facts from background.</summary>
    private static string Documents(SweTask task)
    {
        string root = Path.Combine(task.Dir, "repo");
        var sb = new StringBuilder();
        foreach (string f in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories).Order(StringComparer.Ordinal))
        {
            if (Path.GetExtension(f).ToLowerInvariant() is ".md" or ".txt" && sb.Length < 40_000)
            {
                sb.AppendLine(CultureInfo.InvariantCulture, $"## {Path.GetRelativePath(root, f).Replace('\\', '/')}").AppendLine()
                    .AppendLine(SweBench.Clip(File.ReadAllText(f), 24_000)).AppendLine();
            }
        }
        return sb.ToString();
    }

    /// <summary>The files under a folder as text, source before tests, within a budget of characters.</summary>
    private static string Files(string root, int budget)
    {
        if (!Directory.Exists(root))
        {
            return "";
        }
        var sb = new StringBuilder();
        foreach (string f in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories)
                     .OrderBy(f => Path.GetRelativePath(root, f).Replace('\\', '/').StartsWith("tests/", StringComparison.Ordinal))
                     .ThenBy(f => f, StringComparer.Ordinal))
        {
            string name = Path.GetRelativePath(root, f).Replace('\\', '/');
            string text = File.ReadAllText(f);
            if (sb.Length + text.Length > budget)
            {
                sb.AppendLine(CultureInfo.InvariantCulture, $"## {name} ({text.Length} characters, not shown)");
                continue;
            }
            sb.AppendLine(CultureInfo.InvariantCulture, $"## {name}").AppendLine().AppendLine("```").AppendLine(text.TrimEnd()).AppendLine("```").AppendLine();
        }
        return sb.ToString();
    }
}
