using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Bench;
using Amql.Bench.Tools;

namespace Amql.Cli;

/// <summary>
/// <c>amql-cli swe-bench</c>: an agentic software-engineering benchmark in the
/// style of DeepSWE / SWE-bench. Each task is a small C# repository with an
/// issue; the model works on an in-memory copy of it through a coding toolset
/// modelled on Ariadne's (anchored read/edit, create, list, glob, search,
/// build, test suites, a terminal, a task list, report_completion) over an
/// OpenAI-compatible <c>/v1/chat/completions</c> endpoint, and is graded by
/// tests it never saw: resolved when every FAIL_TO_PASS test passes and every
/// PASS_TO_PASS test still does.
/// <para>
/// Nothing the model does reaches the machine. Files live in a
/// <see cref="VirtualFileSystem"/>; builds and tests compile and run in memory
/// under an API allow-list and a step budget; the terminal is a small virtual
/// shell. See <see cref="Amql.Bench.Sandbox.CSharpSandbox"/>.
/// </para>
/// </summary>
internal static class SweBench
{
    public sealed record TaskResult(string Id, bool Resolved, int FailToPassPassed, int FailToPass, int PassToPassPassed, int PassToPass,
        int Turns, int ToolCalls, int FailedCalls, string? Completion, string[] ChangedFiles, string[] DeletedFiles, Dictionary<string, int> Tools,
        long PromptTokens, long CompletionTokens, double Seconds, string? Error, long CachedTokens = 0);

    public static int Run(string[] args, Func<string[], string, string?> option, Func<string[], string, bool> has)
    {
        string mode = args.Length > 0 ? args[0] : "";
        var rest = args.Skip(1).ToArray();
        return mode switch
        {
            "run" => RunTasks(rest, option, has),
            "check" => Check(rest, option),
            "tools" => PrintTools(),
            "improve" => SweImprove.Run(rest, option, has),
            "gaps" => SweGaps.Run(rest, option, has),
            _ => throw new CliException("swe-bench takes 'run', 'improve', 'gaps', 'check' or 'tools' (see --help)"),
        };
    }

    internal static List<SweTask> Tasks(string[] args, Func<string[], string, string?> option)
    {
        try
        {
            return SweTask.LoadAll(option(args, "--tasks") ?? "benchmarks/swe", option(args, "--task"));
        }
        catch (Exception e) when (e is DirectoryNotFoundException or ArgumentException)
        {
            throw new CliException(e.Message);
        }
    }

    // swe-bench check [--tasks dir] [--task a,b]
    private static int Check(string[] args, Func<string[], string, string?> option)
    {
        var tasks = Tasks(args, option);
        int sound = 0;
        foreach (var task in tasks)
        {
            var clock = Stopwatch.StartNew();
            var problems = task.Check();
            if (problems.Count == 0)
            {
                sound++;
                Console.WriteLine($"{task.Id,-28} ok ({task.FailToPass.Length} fail_to_pass, {task.PassToPass.Length} pass_to_pass, {clock.Elapsed.TotalSeconds:F1}s)");
            }
            else
            {
                Console.WriteLine($"{task.Id,-28} BROKEN");
                foreach (string p in problems)
                {
                    Console.WriteLine($"  -- {p}");
                }
            }
        }
        Console.WriteLine($"\n{sound}/{tasks.Count} tasks sound");
        return sound == tasks.Count ? 0 : 1;
    }

    private static int PrintTools()
    {
        var toolset = new CodingToolset(new VirtualFileSystem(), "Workspace");
        Console.WriteLine(toolset.Definitions().ToJsonString(new JsonSerializerOptions
        {
            WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        }));
        return 0;
    }

    internal const string SystemPrompt = """
        You are a software engineer working in a C# repository at /repo, the working directory. Fix the issue the user describes.

        The repository is one .NET project: every .cs file in it is compiled together, with xUnit-style tests ([Fact], [Theory] with
        [InlineData], Assert). Use the tools to explore the code, make the change, and verify it: read files with read_file and edit
        them with edit_file using the line anchors read_file returns; build with run_build; find the test suite with list_test_suites
        and run it with run_tests (details of failures come from get_test_results). Add or update tests for the behaviour you fix.
        Code here may use only the core library: System, collections, LINQ, text, regular expressions, globalisation and numerics.

        Keep a task list with update_task_list for multi-step work. When the fix is complete and verified, call report_completion,
        citing as evidence the correlation_id of the passing test run.
        """;

    internal static JsonObject Complete(HttpClient http, string endpoint, JsonObject body, out long promptTokens, out long completionTokens)
    {
        bool stream = body["stream"]?.GetValue<bool>() == true;
        if (stream)
        {
            body["stream_options"] = new JsonObject { ["include_usage"] = true };
        }
        using var request = new HttpRequestMessage(HttpMethod.Post, $"{endpoint}/chat/completions")
        {
            Content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"),
        };
        using var response = http.SendAsync(request, stream ? HttpCompletionOption.ResponseHeadersRead : HttpCompletionOption.ResponseContentRead)
            .GetAwaiter().GetResult();
        if (stream && response.IsSuccessStatusCode && response.Content.Headers.ContentType?.MediaType == "text/event-stream")
        {
            using var reader = new StreamReader(response.Content.ReadAsStream(), Encoding.UTF8);
            return ReadStream(reader, out promptTokens, out completionTokens);
        }
        string text = response.Content.ReadAsStringAsync().GetAwaiter().GetResult();
        if (!response.IsSuccessStatusCode)
        {
            throw new HttpRequestException($"{(int)response.StatusCode}: {(text.Length > 300 ? text[..300] : text)}");
        }
        var root = JsonNode.Parse(text)!;
        promptTokens = root["usage"]?["prompt_tokens"]?.GetValue<long>() ?? 0;
        completionTokens = root["usage"]?["completion_tokens"]?.GetValue<long>() ?? 0;
        var message = root["choices"]![0]!["message"]!.AsObject();
        // Kept beside the message: an empty reply that ran out of tokens (all of them thinking) is not an idle one.
        message["finish_reason"] = (string?)root["choices"]![0]!["finish_reason"];
        message["cached_tokens"] = root["usage"]?["prompt_tokens_details"]?["cached_tokens"]?.GetValue<long>() ?? 0;
        return message;
    }

    /// <summary>
    /// A streamed reply (server-sent events) put together as the message a plain reply carries: the text, the
    /// reasoning, the calls (each one's argument text arrives in pieces, by index), the finish reason and the usage.
    /// A stream is what keeps a long reply alive through a gateway that gives up on a silent connection.
    /// </summary>
    public static JsonObject ReadStream(TextReader reader, out long promptTokens, out long completionTokens)
    {
        promptTokens = completionTokens = 0;
        var content = new StringBuilder();
        var reasoning = new StringBuilder();
        var calls = new SortedDictionary<int, (string? Id, string? Name, StringBuilder Arguments)>();
        string? finish = null;
        long cached = 0;
        while (reader.ReadLine() is { } line)
        {
            if (!line.StartsWith("data:", StringComparison.Ordinal) || line.AsSpan(5).Trim() is "[DONE]")
            {
                continue;
            }
            var chunk = JsonNode.Parse(line[5..]);
            if (chunk?["error"] is { } error)
            {
                throw new HttpRequestException($"the stream ended in an error: {Clip(error.ToJsonString(), 300)}");
            }
            if (chunk?["usage"] is JsonObject usage)
            {
                promptTokens = usage["prompt_tokens"]?.GetValue<long>() ?? promptTokens;
                completionTokens = usage["completion_tokens"]?.GetValue<long>() ?? completionTokens;
                cached = usage["prompt_tokens_details"]?["cached_tokens"]?.GetValue<long>() ?? cached;
            }
            if (chunk?["choices"] is not JsonArray { Count: > 0 } choices || choices[0] is not JsonObject choice)
            {
                continue;
            }
            finish = (string?)choice["finish_reason"] ?? finish;
            if (choice["delta"] is not JsonObject delta)
            {
                continue;
            }
            content.Append((string?)delta["content"]);
            reasoning.Append((string?)delta["reasoning_content"]);
            foreach (var call in delta["tool_calls"] as JsonArray ?? [])
            {
                int index = call?["index"]?.GetValue<int>() ?? calls.Count;
                var entry = calls.TryGetValue(index, out var have) ? have : (null, null, new StringBuilder());
                entry.Id = (string?)call?["id"] ?? entry.Id;
                entry.Name = (string?)call?["function"]?["name"] ?? entry.Name;
                entry.Arguments.Append((string?)call?["function"]?["arguments"]);
                calls[index] = entry;
            }
        }
        var message = new JsonObject { ["role"] = "assistant", ["content"] = content.ToString(), ["finish_reason"] = finish, ["cached_tokens"] = cached };
        if (reasoning.Length > 0)
        {
            message["reasoning_content"] = reasoning.ToString();
        }
        if (calls.Count > 0)
        {
            message["tool_calls"] = new JsonArray(calls.Values.Select(c => (JsonNode?)new JsonObject
            {
                ["id"] = c.Id, ["type"] = "function",
                ["function"] = new JsonObject { ["name"] = c.Name, ["arguments"] = c.Arguments.ToString() },
            }).ToArray());
        }
        return message;
    }

    internal static string Clip(string text, int max) => text.Length <= max ? text : text[..max] + "…";

    /// <summary>How much of the prompts read the server already held (a low figure on a long run means the conversation
    /// is being read again every turn); nothing where the endpoint does not say.</summary>
    internal static string Reuse(long cached, long prompt) => prompt > 0 && cached > 0 ? $"{100.0 * cached / prompt:F0}% of prompt tokens reused, " : "";

    /// <summary>How many turns pass before an unchanged task list is shown again.</summary>
    internal const int TaskListEvery = 10;

    /// <summary>The model's arguments as JSON again (arrays and objects arrive as JSON text).</summary>
    private static string ArgumentsJson(Dictionary<string, string> args)
    {
        var o = new JsonObject();
        foreach (var (k, v) in args)
        {
            JsonNode? node = JsonValue.Create(v);
            if (v.TrimStart() is ['[' or '{', ..] || v is "true" or "false")
            {
                try { node = JsonNode.Parse(v); } catch (JsonException) { }
            }
            o[k] = node;
        }
        return o.ToJsonString();
    }

    /// <summary>What an attempt runs with beyond the model and the task.</summary>
    /// <param name="Playbook">Guidance added to the system prompt (swe-bench improve); null for none.</param>
    /// <param name="Staged">Survey, plan, then one conversation an item, each judged by the workspace's own tests (<see cref="SweStaged"/>).</param>
    /// <param name="ItemTurns">The most turns one item of a staged attempt, or its survey, gets.</param>
    /// <param name="MaxItems">The most items a plan may have.</param>
    /// <param name="Candidates">How many times each item is worked, the best kept.</param>
    /// <param name="Resume">The workspace an earlier attempt at this task left, to go on from; null to start from the repository.</param>
    /// <param name="Transcript">Gets each conversation as it ended and the tools it was offered (a staged attempt's kept ones, one call each).</param>
    /// <param name="Ended">Gets the workspace as the attempt left it and the state of its own tests, as the harness ran them.</param>
    internal sealed record AttemptOptions(string? Playbook = null, bool Staged = false, int ItemTurns = 30, int MaxItems = 12, int Candidates = 1,
        VirtualFileSystem? Resume = null, string? From = null, int? MaxTurns = null, Action? Checkpoint = null, Action<JsonArray, JsonArray>? Transcript = null, Action<VirtualFileSystem, SweStaged.Judgement, string>? Ended = null);

    /// <summary>What an attempt's conversations add up to.</summary>
    internal sealed class Tally
    {
        public int Turns, Calls, Failed;
        public long Prompt, Completion, Cached;
        public string? Error;
        public Dictionary<string, int> Usage { get; } = new(StringComparer.Ordinal);
    }

    /// <summary>
    /// One conversation over a toolset: the system prompt, a user message, then turns until the toolset is finished
    /// (report_completion), three replies in a row call nothing, or <paramref name="maxTurns"/> run out. With
    /// <paramref name="answerEnds"/> the first reply that calls nothing ends it, and is returned.
    /// </summary>
    /// <param name="tools">The tools offered; none when empty.</param>
    /// <param name="messages">A conversation to go on with (the user message is added to it); null for a new one.</param>
    internal static (JsonArray Messages, string Answer) Converse(HttpClient http, string endpoint, string model, CodingToolset toolset, JsonArray tools,
        string basePrompt, string user, JsonObject sampling, int maxTurns, Action<string> log, Tally tally, bool answerEnds = false, JsonArray? messages = null,
        Action? turnEnded = null)
    {
        JsonObject system;
        if (messages is null)
        {
            system = new JsonObject { ["role"] = "system", ["content"] = basePrompt };
            messages = [system];
        }
        else
        {
            system = messages[0]!.AsObject();
            system["content"] = basePrompt;
        }
        messages.Add(new JsonObject { ["role"] = "user", ["content"] = user });
        int turns = 0, idle = 0, shownAt = 0;
        string? shownTasks = null;
        string answer = "";
        try
        {
            while (turns < maxTurns && !toolset.Finished && idle < 3)
            {
                turns++;
                tally.Turns++;
                var body = sampling.DeepClone().AsObject();
                body["model"] = model;
                body["messages"] = messages.DeepClone();
                if (tools.Count > 0)
                {
                    body["tools"] = tools.DeepClone();
                }
                var reply = Complete(http, endpoint, body, out long p, out long c);
                tally.Prompt += p;
                tally.Cached += reply["cached_tokens"]?.GetValue<long>() ?? 0;
                tally.Completion += c;
                var (found, _) = ToolEval.ExtractCalls(reply);
                string content = reply["content"]?.GetValue<string>() ?? "";
                var assistant = new JsonObject { ["role"] = "assistant", ["content"] = content };
                // The reasoning goes back with the turn it belongs to: what the model worked out is otherwise lost to its
                // next step, and a history of turns without reasoning shows it turns that do not reason.
                if ((string?)reply["reasoning_content"] is { Length: > 0 } reasoning)
                {
                    assistant["reasoning_content"] = reasoning;
                }
                if (found.Count == 0 || tools.Count == 0)
                {
                    idle++;
                    messages.Add(assistant);
                    log(content.Length == 0 && (string?)reply["finish_reason"] == "length"
                        ? $"    turn {tally.Turns}: no reply: the token limit ran out before the model answered (raise --max-tokens)"
                        : $"    turn {tally.Turns}: no tool call: {Clip(content.Replace('\n', ' '), 160)}");
                    if (answerEnds)
                    {
                        answer = content;
                        break;
                    }
                    messages.Add(new JsonObject
                    {
                        ["role"] = "user",
                        ["content"] = content.Length == 0 && (string?)reply["finish_reason"] == "length"
                            ? "Your reply ran out of tokens before it said or called anything, and what you were thinking is lost. " +
                              "Do not work the whole solution out at once: take one small step now with a tool call (write one file, or run one check), then the next."
                            : "Continue with the tools. When the fix is done and verified, call report_completion.",
                    });
                    continue;
                }
                idle = 0;
                var ids = found.Select((f, i) => f.Id ?? $"call_{tally.Turns}_{i}").ToList();
                assistant["tool_calls"] = new JsonArray(found.Select((f, i) => (JsonNode)new JsonObject
                {
                    ["id"] = ids[i],
                    ["type"] = "function",
                    ["function"] = new JsonObject { ["name"] = f.Name, ["arguments"] = ArgumentsJson(f.Args) },
                }).ToArray());
                messages.Add(assistant);
                for (int i = 0; i < found.Count; i++)
                {
                    var call = found[i];
                    tally.Calls++;
                    tally.Usage[call.Name] = tally.Usage.GetValueOrDefault(call.Name) + 1;
                    // A tool that was not offered (a survey changes nothing) is refused, whatever the toolset could do.
                    bool offered = tools.Any(t => (string?)t?["function"]?["name"] == call.Name);
                    var result = offered ? toolset.Invoke(call.Name, call.Args, ids[i])
                        : new ToolResult($"{{\"error\":\"The tool '{call.Name}' is not available in this step.\"}}", false);
                    if (!result.Ok) tally.Failed++;
                    log($"    turn {tally.Turns}: {call.Name}({Clip(string.Join(", ", call.Args.Select(a => $"{a.Key}={a.Value.Replace('\n', ' ')}")), 140)})" +
                        $" -> {(result.Ok ? "" : "FAILED ")}{Clip(result.Content.Replace('\n', ' '), 110)}");
                    messages.Add(new JsonObject { ["role"] = "tool", ["tool_call_id"] = ids[i], ["content"] = result.Content });
                }
                // The task list is shown again now and then, at the end of the newest result: the conversation only ever
                // grows at its end, so a server that keeps a conversation's state reuses all of it. (Rewriting the system
                // prompt with the list would change the start and have every token read again.)
                if (toolset.TaskListReminder() is { } tasks && (tasks != shownTasks || turns - shownAt >= TaskListEvery))
                {
                    var newest = messages[^1]!.AsObject();
                    newest["content"] = (string?)newest["content"] + "\n\n" + tasks;
                    shownTasks = tasks;
                    shownAt = turns;
                }
                turnEnded?.Invoke();
            }
        }
        catch (Exception e) when (e is HttpRequestException or TaskCanceledException or JsonException or InvalidOperationException)
        {
            tally.Error = e.Message;
            log($"    request failed: {e.Message}");
        }
        return (messages, answer);
    }

    internal static TaskResult Attempt(HttpClient http, string endpoint, string model, SweTask task, JsonObject sampling, string? keepDir,
        Action<string> log, AttemptOptions? options = null)
    {
        options ??= new AttemptOptions();
        string basePrompt = options.Playbook is { Length: > 0 } ? SystemPrompt + "\n\n" + PlaybookHeading + "\n" + options.Playbook.Trim() : SystemPrompt;
        var clock = Stopwatch.StartNew();
        var start = task.Repo();
        var workspace = options.Resume?.Clone() ?? start.Clone();
        // --from: the files an earlier run of this task kept (its out folder's <task>/changed) are laid over the start.
        bool goesOn = options.Resume is not null;
        if (!goesOn && options.From is { } from && Path.Combine(from, task.Id, "changed") is var kept && Directory.Exists(kept))
        {
            workspace.Overlay(VirtualFileSystem.Load(kept));
            goesOn = true;
            log($"    going on from {kept}");
        }
        var tally = new Tally();
        string? completion;
        string? plan = null;
        // The changed files are written as the attempt goes (after each turn that changed one, each stage kept), so
        // a run that is stopped leaves work --from can go on with.
        var written = new Dictionary<string, string>(StringComparer.Ordinal);
        void KeepChanged()
        {
            if (keepDir is null) return;
            string root = Path.GetFullPath(Path.Combine(keepDir, task.Id, "changed"));
            foreach (string r in workspace.Diff(start).Changed)
            {
                string text = workspace.Read(r);
                if (written.TryGetValue(r, out string? was) && was == text) continue;
                // Virtual paths never leave their root, but check before writing a real file from one.
                string target = Path.GetFullPath(Path.Combine(root, r));
                if (!target.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)) continue;
                Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                File.WriteAllText(target, text);
                written[r] = text;
            }
            // A file the attempt made and then removed does not stay behind.
            foreach (string gone in written.Keys.Where(r => !workspace.FileExists(r)).ToList())
            {
                string target = Path.GetFullPath(Path.Combine(root, gone));
                if (target.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)) File.Delete(target);
                written.Remove(gone);
            }
        }
        options = options with { Checkpoint = KeepChanged };
        if (options.Staged)
        {
            var items = SweStaged.Run(http, endpoint, model, task, sampling, workspace, basePrompt, options, log, tally, keepDir);
            completion = $"Staged {items.Count(i => i.State == "done")}/{items.Count}";
            plan = SweStaged.Outcome(items);
        }
        else
        {
            var toolset = new CodingToolset(workspace, task.Id);
            var tools = toolset.Definitions();
            string user = !goesOn ? task.Problem : task.Problem.Trim() + "\n\n" + ResumeNote + "\n" + SweStaged.Judge(workspace).Describe();
            var (messages, _) = Converse(http, endpoint, model, toolset, tools, basePrompt, user, sampling, options.MaxTurns ?? task.MaxTurns, log, tally, turnEnded: KeepChanged);
            completion = toolset.Completion?["status"]?.ToString();
            options.Transcript?.Invoke(messages, tools);
            if (keepDir is not null)
            {
                string trajectory = Path.Combine(keepDir, task.Id);
                Directory.CreateDirectory(trajectory);
                File.WriteAllText(Path.Combine(trajectory, "messages.json"), messages.ToJsonString(new JsonSerializerOptions
                {
                    WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
                }));
            }
        }

        var (changed, deleted) = workspace.Diff(start);
        KeepChanged();
        if (options.Ended is { } ended)
        {
            // What the model could see of its own result: the workspace's tests, never the hidden ones.
            var visible = SweStaged.Judge(workspace);
            ended(workspace, visible, plan is null ? visible.Describe() : $"{visible.Describe()}\nIts work plan:\n{plan}");
        }
        var grade = task.Score(workspace);
        return new TaskResult(task.Id, grade.Resolved(task), grade.FailToPassPassed, task.FailToPass.Length, grade.PassToPassPassed,
            task.PassToPass.Length, tally.Turns, tally.Calls, tally.Failed, completion, [.. changed], [.. deleted], tally.Usage,
            tally.Prompt, tally.Completion, clock.Elapsed.TotalSeconds, tally.Error ?? (grade.Built ? null : $"does not build: {grade.BuildError}"), tally.Cached);
    }

    /// <summary>What a resumed attempt is told before the state of the workspace.</summary>
    private const string ResumeNote = "Earlier work on this issue is already in the workspace: go on from it, keep what is right and fix what is not.";

    /// <summary>The staged-attempt options of a command line (<c>--staged</c>, <c>--item-turns</c>, <c>--max-items</c>, <c>--candidates</c>).</summary>
    internal static AttemptOptions Options(string[] args, Func<string[], string, string?> option, Func<string[], string, bool> has)
    {
        int Number(string name, int fallback, int least)
        {
            int n = int.Parse(option(args, name) ?? fallback.ToString(System.Globalization.CultureInfo.InvariantCulture), System.Globalization.CultureInfo.InvariantCulture);
            return n >= least ? n : throw new CliException($"{name} takes a number, at least {least}");
        }
        bool staged = has(args, "--staged");
        foreach (string name in new[] { "--item-turns", "--max-items", "--candidates" })
        {
            if (!staged && option(args, name) is not null)
            {
                throw new CliException($"{name} applies to a staged attempt: add --staged");
            }
        }
        return new AttemptOptions(Staged: staged, ItemTurns: Number("--item-turns", 30, 1), MaxItems: Number("--max-items", 12, 1),
            Candidates: Number("--candidates", 1, 1), From: From(), MaxTurns: option(args, "--max-turns") is null ? null : Number("--max-turns", 1, 1));

        string? From() => option(args, "--from") is not { } from ? null
            : Directory.Exists(from) ? from : throw new CliException($"--from: no folder {from}");
    }
    /// <summary>The heading the playbook goes under in the system prompt.</summary>
    internal const string PlaybookHeading = "Lessons from earlier attempts at tasks like this one (follow them):";

    /// <summary>The relation <c>--check-before-finish</c> sends (amql-server's <c>check_before_finish</c>):
    /// after an edit, a build or a test run before the turn ends or reports completion.</summary>
    private const string CheckBeforeFinish = "edit_file|create_file:run_build|run_tests:report_completion";

    // swe-bench run --endpoint <url> [--model m] [--tasks dir] [--task a,b] [--attempts 1] [--max-tokens 4096]
    //   [--no-think | --effort e] [--temperature 0] [--out <dir>] [--quiet] [--check-before-finish] [--seen-values]
    //   [--staged [--item-turns 30] [--max-items 12] [--candidates 1]] [--max-turns n] [--from <an earlier run's --out>]
    private static int RunTasks(string[] args, Func<string[], string, string?> option, Func<string[], string, bool> has)
    {
        string endpoint = (option(args, "--endpoint") ?? "http://127.0.0.1:8080/v1").TrimEnd('/');
        string model = option(args, "--model") ?? "default";
        var tasks = Tasks(args, option);
        int attempts = int.Parse(option(args, "--attempts") ?? "1");
        string? outDir = option(args, "--out");
        bool quiet = has(args, "--quiet");
        var sampling = Sampling(args, option, has);
        if (outDir is not null)
        {
            Directory.CreateDirectory(outDir);
        }
        string? playbook = option(args, "--playbook") is { } pb ? File.ReadAllText(pb) : null;
        return RunWith(endpoint, model, tasks, attempts, outDir, quiet, sampling, Options(args, option, has) with { Playbook = playbook },
            option(args, "--api-key") ?? Environment.GetEnvironmentVariable("AMQL_API_KEY"));
    }

    /// <summary>The request fields the run options set (sampling, thinking, the server's call rules).</summary>
    internal static JsonObject Sampling(string[] args, Func<string[], string, string?> option, Func<string[], string, bool> has)
    {
        var sampling = new JsonObject
        {
            ["temperature"] = double.Parse(option(args, "--temperature") ?? "0", System.Globalization.CultureInfo.InvariantCulture),
            ["max_tokens"] = int.Parse(option(args, "--max-tokens") ?? "4096"),
        };
        if (has(args, "--no-think"))
        {
            sampling["chat_template_kwargs"] = new JsonObject { ["enable_thinking"] = false };
        }
        if (option(args, "--effort") is { } effort)
        {
            sampling["reasoning_effort"] = effort;
        }
        // amql-server's check-before-finish rule, for this toolset: after an edit, the turn may not end
        // (no call, or report_completion) before a build or a test run. Other servers ignore the field.
        if (option(args, "--request") is { } extra)
        {
            // Fields the endpoint takes that this command has no option for (a thinking budget, say), as a JSON object.
            foreach (var (name, value) in JsonNode.Parse(extra) as JsonObject ?? throw new CliException("--request takes a JSON object"))
            {
                sampling[name] = value?.DeepClone();
            }
        }
        if (has(args, "--stream"))
        {
            // Replies arrive as a stream and are put together here: for an endpoint behind a gateway with a time limit.
            sampling["stream"] = true;
        }
        if (has(args, "--check-before-finish"))
        {
            sampling["check_before_finish"] = CheckBeforeFinish;
        }
        if (has(args, "--seen-values"))
        {
            // The server's seen-value rule for this toolset's own tools: a file read or edited is one in view,
            // a path made of names the conversation has shown. create_file and the rest stay free.
            sampling["seen_values"] = new JsonObject { ["read_file"] = new JsonArray("path"), ["edit_file"] = new JsonArray("path") };
        }
        return sampling;
    }

    private static int RunWith(string endpoint, string model, List<SweTask> tasks, int attempts, string? outDir, bool quiet, JsonObject sampling,
        AttemptOptions options, string? key = null)
    {
        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
        if (key is { Length: > 0 })
        {
            http.DefaultRequestHeaders.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", key);
        }
        var results = new List<TaskResult>();
        var clock = Stopwatch.StartNew();
        foreach (var task in tasks)
        {
            for (int a = 0; a < attempts; a++)
            {
                Console.WriteLine($"{task.Id}{(task.Difficulty is null ? "" : $" ({task.Difficulty})")}{(attempts > 1 ? $" attempt {a + 1}" : "")}");
                var r = Attempt(http, endpoint, model, task, sampling,
                    outDir is null ? null : attempts > 1 ? Path.Combine(outDir, $"attempt{a + 1}") : outDir,
                    quiet ? _ => { } : Console.WriteLine, options);
                results.Add(r);
                Console.WriteLine($"  {(r.Resolved ? "RESOLVED" : "unresolved")}  fail_to_pass {r.FailToPassPassed}/{r.FailToPass}, " +
                                  $"pass_to_pass {r.PassToPassPassed}/{r.PassToPass}, {r.Turns} turns, {r.ToolCalls} calls ({r.FailedCalls} failed), " +
                                  $"completion {r.Completion ?? "not reported"}, changed [{string.Join(", ", r.ChangedFiles)}], " +
                                  $"{r.CompletionTokens:N0} tokens out, {Reuse(r.CachedTokens, r.PromptTokens)}{r.Seconds:F0}s{(r.Error is null ? "" : $"; {r.Error}")}");
            }
        }

        int resolved = results.Count(r => r.Resolved);
        var byTask = results.GroupBy(r => r.Id).ToList();
        int anyResolved = byTask.Count(g => g.Any(r => r.Resolved));
        Console.WriteLine();
        Console.WriteLine($"swe-bench: {resolved}/{results.Count} attempts resolved ({100.0 * resolved / Math.Max(1, results.Count):F1}%)" +
                          (attempts > 1 ? $"; pass@{attempts} {anyResolved}/{byTask.Count}" : "") +
                          $"; {results.Sum(r => r.CompletionTokens):N0} tokens out, {Reuse(results.Sum(r => r.CachedTokens), results.Sum(r => r.PromptTokens))}{clock.Elapsed.TotalMinutes:F1} min");
        if (outDir is not null)
        {
            File.WriteAllText(Path.Combine(outDir, "report.json"), JsonSerializer.Serialize(new
            {
                endpoint, model, attempts, resolved, total = results.Count, passAtK = anyResolved, tasks = byTask.Count,
                sampling = JsonNode.Parse(sampling.ToJsonString()), results,
            }, new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"report and trajectories in {outDir}");
        }
        CliProgress.Result(new { command = "swe-bench", resolved, total = results.Count });
        return resolved == results.Count ? 0 : 1;
    }
}
