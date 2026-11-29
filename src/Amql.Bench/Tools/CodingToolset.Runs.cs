using System.Text;
using System.Text.Json.Nodes;
using Amql.Bench.Sandbox;

namespace Amql.Bench.Tools;

public sealed partial class CodingToolset
{
    /// <summary>A build, test or terminal call, for report_completion's evidence check.</summary>
    private sealed record LedgerEntry(string CallId, string Tool, bool Passed, bool FullSuite, int WritesBefore, bool Tests);

    private readonly List<LedgerEntry> _ledger = [];
    private readonly List<(int Id, string Filter, TestRun Run, double Ms)> _testRuns = [];
    private readonly List<(int Id, BuildResult Build)> _builds = [];
    private JsonArray _tasks = [];
    private int _rejections;

    private const int SuiteId = 1;

    private string ProjectName => _suiteName;

    private static string Seconds(double ms) => ms < 60_000 ? $"{ms / 1000:F1}s" : $"{(int)(ms / 60_000)}m {(int)(ms % 60_000 / 1000)}s";

    private ToolResult RunBuild(Args a, string callId)
    {
        string action = (a.Str("action") ?? "run").Trim().ToLowerInvariant();
        if (a.Str("target") is { } target && Files.Resolve(target, Cwd) is not { } resolved)
        {
            return Outcome(false, null, null, code: "target_not_permitted", errorMessage: $"{target} is outside the workspace.");
        }
        else if (a.Str("target") is { } t2 && !Files.DirectoryExists(Files.Resolve(t2, Cwd)!) && !Files.FileExists(Files.Resolve(t2, Cwd)!))
        {
            return Outcome(false, null, null, code: "target_not_found", errorMessage: $"Target not found: {t2}");
        }
        if (!Files.Files.Any(f => f.EndsWith(".cs", StringComparison.OrdinalIgnoreCase)))
        {
            return Outcome(false, null, null, code: "no_build_system", errorMessage: "No build system was found in the target: there are no C# files.");
        }
        switch (action)
        {
            case "detect":
                return Outcome(true, new JsonObject
                {
                    ["tool"] = "dotnet", ["target"] = ProjectName, ["command"] = "dotnet build",
                    ["note"] = "One C# project: every .cs file in the workspace, compiled in memory.",
                }, $"Would build {ProjectName} with dotnet.");
            case "history":
                return Outcome(true, new JsonObject
                {
                    ["history"] = new JsonArray(_builds.Select(b => (JsonNode)new JsonObject
                    {
                        ["build_id"] = $"b{b.Id}", ["status"] = b.Build.Succeeded ? "succeeded" : "failed",
                        ["errors"] = b.Build.Errors.Count, ["warnings"] = b.Build.Warnings.Count,
                    }).ToArray()),
                }, $"{_builds.Count} build(s) in this session.", _builds.Count);
            case "run":
                break;
            case "stop":
                return Outcome(false, null, null, code: "unknown_build", errorMessage: "No build is running.");
            default:
                return Outcome(false, null, null, code: "bad_action", errorMessage: $"Unknown action '{action}'. Use run, history or detect.");
        }

        var build = CSharpSandbox.Build(Files);
        var previous = _builds.Count > 0 ? _builds[^1].Build : null;
        _builds.Add((_builds.Count + 1, build));
        _ledger.Add(new LedgerEntry(callId, "run_build", build.Succeeded, false, _writes, false));
        var data = BuildData(build, previous, $"b{_builds.Count}");
        data["correlation_id"] = callId;
        string head = build.Succeeded
            ? $"Build succeeded in {Seconds(build.Milliseconds)} (dotnet, {ProjectName}): 0 errors, {Plural(build.Warnings.Count, "warning")}."
            : $"Build FAILED in {Seconds(build.Milliseconds)} (dotnet, {ProjectName}): {Plural(build.Errors.Count, "error")}" +
              $"{NewCount(build, previous)}, {Plural(build.Warnings.Count, "warning")}. First: {build.Errors[0]}";
        if (previous is not null && !previous.Succeeded && build.Succeeded)
        {
            head += $" Fixed since the previous build: {Plural(previous.Errors.Count, "error")}.";
        }
        return build.Succeeded
            ? Outcome(true, data, head, build.Warnings.Count)
            : Outcome(false, data, head, build.Errors.Count, "build_failed", head);
    }

    private static string Plural(int n, string word) => $"{n} {word}{(n == 1 ? "" : "s")}";

    private static string NewCount(BuildResult build, BuildResult? previous)
    {
        if (previous is null) return "";
        var before = previous.Errors.Select(e => (e.File, e.Code, e.Message)).ToHashSet();
        int added = build.Errors.Count(e => !before.Contains((e.File, e.Code, e.Message)));
        return added > 0 ? $" ({added} new)" : "";
    }

    private static JsonObject BuildData(BuildResult build, BuildResult? previous, string id)
    {
        var data = new JsonObject
        {
            ["build_id"] = id,
            ["status"] = build.Succeeded ? "succeeded" : "failed",
            ["tool"] = "dotnet",
            ["command"] = "dotnet build",
            ["exit_code"] = build.Succeeded ? 0 : 1,
            ["duration_ms"] = (int)build.Milliseconds,
            ["errors"] = build.Errors.Count,
            ["warnings"] = build.Warnings.Count,
            ["error_list"] = new JsonArray(build.Errors.Take(20).Select(e => (JsonNode)new JsonObject
            {
                ["file"] = e.File, ["line"] = e.Line, ["column"] = e.Column, ["code"] = e.Code, ["message"] = e.Message,
            }).ToArray()),
        };
        if (build.Warnings.Count > 0)
        {
            data["warning_list"] = new JsonArray(build.Warnings.Take(20).Select(w => (JsonNode)JsonValue.Create(w.ToString())!).ToArray());
        }
        if (build.Errors.Count > 1)
        {
            var byFile = build.Errors.GroupBy(e => e.File).OrderByDescending(g => g.Count()).Take(5).ToList();
            if (byFile.Count > 1)
            {
                data["errors_by_file"] = new JsonObject(byFile.Select(g => KeyValuePair.Create(g.Key, (JsonNode?)g.Count())));
            }
        }
        if (previous is not null)
        {
            var before = previous.Errors.Select(e => (e.File, e.Code, e.Message)).ToHashSet();
            var now = build.Errors.Select(e => (e.File, e.Code, e.Message)).ToHashSet();
            data["compared_to_previous"] = new JsonObject
            {
                ["status"] = previous.Succeeded ? "succeeded" : "failed",
                ["new_errors"] = now.Count(e => !before.Contains(e)),
                ["fixed_errors"] = before.Count(e => !now.Contains(e)),
                ["persisting_errors"] = now.Count(before.Contains),
            };
        }
        return data;
    }

    private ToolResult ListTestSuites() => Ok(new JsonObject
    {
        ["success"] = true,
        ["suites"] = new JsonArray(new JsonObject
        {
            ["test_suite_id"] = SuiteId,
            ["name"] = ProjectName,
            ["project_path"] = ".",
            ["framework"] = "xunit",
            ["language"] = "csharp",
            ["last_run"] = _testRuns.Count == 0 ? null : _testRuns[^1].Run.Failed == 0 && _testRuns[^1].Run.Build.Succeeded ? "passed" : "failed",
        }),
        ["count"] = 1,
    });

    private ToolResult RunTests(Args a, string callId)
    {
        int? suite = a.Int("test_suite_id");
        if (suite is null)
        {
            return Outcome(false, null, null, code: "missing_parameter",
                errorMessage: "Required parameter 'test_suite_id' was not provided. Call list_test_suites to find it.");
        }
        if (suite != SuiteId)
        {
            return Outcome(false, null, null, code: "unknown_suite", errorMessage: $"There is no test suite {suite}. Call list_test_suites.");
        }
        string? filter = a.Str("filter");
        var clock = System.Diagnostics.Stopwatch.StartNew();
        var run = CSharpSandbox.RunTests(Files, filter, Limits);
        double ms = clock.Elapsed.TotalMilliseconds;
        int id = _testRuns.Count + 1;
        _testRuns.Add((id, filter ?? "", run, ms));
        bool full = string.IsNullOrWhiteSpace(filter);
        bool passed = run.Build.Succeeded && run.Failed == 0 && run.Results.Count > 0;
        _ledger.Add(new LedgerEntry(callId, "run_tests", passed, full, _writes, true));
        string command = "dotnet test" + (full ? "" : $" --filter \"{filter}\"");
        if (!run.Build.Succeeded)
        {
            string tail = $"Build FAILED: {Plural(run.Build.Errors.Count, "error")}.\n" + string.Join('\n', run.Build.Errors.Take(20));
            return Outcome(false, new JsonObject
            {
                ["Success"] = false,
                ["Run"] = RunJson(id, run, filter, command, ms, "error"),
                ["Error"] = "The test project did not build.",
                ["ConsoleTail"] = tail,
                ["correlation_id"] = callId,
            }, null, code: "test_run_failed", errorMessage: $"The test project did not build: {run.Build.Errors.Count} error(s). First: {run.Build.Errors[0]}");
        }
        string status = run.Results.Count == 0 ? "passed" : run.Failed > 0 ? "failed" : "passed";
        var data = new JsonObject
        {
            ["Success"] = true,
            ["Run"] = RunJson(id, run, filter, command, ms, status),
            ["ConsoleTail"] = ConsoleTail(run, ms),
            ["correlation_id"] = callId,
        };
        string message = run.Results.Count == 0
            ? $"No tests matched{(full ? "" : $" the filter '{filter}'")}."
            : $"{run.Passed}/{run.Results.Count} tests passed" + (run.Failed > 0 ? $"; {run.Failed} failed — call get_test_results with test_run_id {id} for the details" : "");
        return Outcome(true, data, message, run.Results.Count);
    }

    private JsonObject RunJson(int id, TestRun run, string? filter, string command, double ms, string status) => new()
    {
        ["TestRunId"] = id,
        ["TestSuiteId"] = SuiteId,
        ["Status"] = status,
        ["Selection"] = string.IsNullOrWhiteSpace(filter) ? "full" : "partial",
        ["FilterUsed"] = filter,
        ["Command"] = command,
        ["DurationMs"] = (int)ms,
        ["Total"] = run.Results.Count,
        ["Passed"] = run.Passed,
        ["Failed"] = run.Failed,
        ["Skipped"] = run.Skipped,
        ["Errored"] = 0,
    };

    /// <summary>What dotnet test would print: each failure, then the totals.</summary>
    private static string ConsoleTail(TestRun run, double ms)
    {
        var sb = new StringBuilder();
        foreach (var r in run.Results.Where(r => r.Outcome == "failed"))
        {
            sb.Append($"  Failed {r.Name} [{r.Milliseconds:F0} ms]\n  Error Message:\n   {r.Message?.Replace("\n", "\n   ")}\n");
            if (r.StackTrace is not null)
            {
                sb.Append($"  Stack Trace:\n   {r.StackTrace.Replace("\n", "\n   ")}\n");
            }
            if (r.Output.Length > 0)
            {
                sb.Append($"  Standard Output Messages:\n   {r.Output.TrimEnd().Replace("\n", "\n   ")}\n");
            }
        }
        sb.Append($"\n{(run.Failed > 0 ? "Failed!" : "Passed!")}  - Failed: {run.Failed,5}, Passed: {run.Passed,5}, Skipped: {run.Skipped,5}, " +
                  $"Total: {run.Results.Count,5}, Duration: {ms:F0} ms");
        string text = sb.ToString();
        return text.Length > 8_000 ? "…" + text[^8_000..] : text;
    }

    private ToolResult GetTestResults(Args a)
    {
        int? runId = a.Int("test_run_id");
        var entry = runId is null ? _testRuns.LastOrDefault() : _testRuns.FirstOrDefault(r => r.Id == runId);
        if (entry.Run is null)
        {
            return Error(runId is null ? "There are no test runs yet. Call run_tests first." : $"There is no test run {runId}.");
        }
        string? outcome = a.Str("outcome_filter")?.Trim().ToLowerInvariant();
        int offset = Math.Max(0, a.Int("offset") ?? 0), limit = Math.Clamp(a.Int("limit") ?? 100, 1, 500);
        bool output = a.Bool("include_output");
        var all = entry.Run.Results.Where(r => outcome is null || r.Outcome == outcome).ToList();
        var page = all.Skip(offset).Take(limit).Select((r, i) =>
        {
            var o = new JsonObject
            {
                ["TestResultId"] = offset + i + 1,
                ["TestRunId"] = entry.Id,
                ["Name"] = r.Name,
                ["Outcome"] = r.Outcome,
                ["DurationMs"] = (int)r.Milliseconds,
                ["Message"] = r.Message,
                ["StackTrace"] = r.StackTrace,
            };
            if (output) o["Output"] = r.Output;
            return (JsonNode)o;
        }).ToArray();
        return Ok(new JsonObject
        {
            ["Success"] = true,
            ["Run"] = RunJson(entry.Id, entry.Run, entry.Filter, "dotnet test", entry.Ms,
                !entry.Run.Build.Succeeded ? "error" : entry.Run.Failed > 0 ? "failed" : "passed"),
            ["Results"] = new JsonArray(page),
            ["Total"] = all.Count,
        });
    }

    private ToolResult UpdateTaskList(Args a)
    {
        if (!a.Has("tasks"))
        {
            return Error("Required parameter 'tasks' was not provided. Send the complete list, or [] to clear it.");
        }
        if (a.Node("tasks") is not JsonArray tasks)
        {
            return Error("'tasks' must be an array of {id, content, status}.");
        }
        var ids = new HashSet<string>(StringComparer.Ordinal);
        int inProgress = 0;
        foreach (var t in tasks)
        {
            string? id = t?["id"]?.ToString(), content = t?["content"]?.ToString(), status = t?["status"]?.ToString();
            if (string.IsNullOrWhiteSpace(content)) return Error($"Task '{id}' has no content.");
            if (string.IsNullOrWhiteSpace(id) || !ids.Add(id)) return Error($"Duplicate or missing task id '{id}'.");
            if (status is not ("pending" or "in_progress" or "completed"))
                return Error($"Task '{id}' has an invalid status '{status}'. Valid statuses are pending, in_progress, completed.");
            if (status == "in_progress") inProgress++;
        }
        if (inProgress > 1)
        {
            return Error("At most one task may be in_progress.");
        }
        _tasks = (JsonArray)tasks.DeepClone();
        int done = tasks.Count(t => t?["status"]?.ToString() == "completed");
        return Ok(new JsonObject { ["success"] = true, ["message"] = $"Task list updated: {done}/{tasks.Count} completed.", ["tasks"] = tasks.DeepClone() });
    }

    private ToolResult ReportCompletion(Args a)
    {
        string? status = a.Str("status")?.Trim();
        string? summary = a.Str("summary");
        if (status is not ("Succeeded" or "Partial" or "Failed" or "Blocked"))
        {
            return Error($"'status' must be Succeeded, Partial, Failed or Blocked, not '{status}'.");
        }
        if (string.IsNullOrWhiteSpace(summary))
        {
            return Error("Required parameter 'summary' was not provided.");
        }
        var verification = a.Node("verification") as JsonArray ?? [];
        string? notes = a.Str("notes");
        string? rule = null, detail = null;

        bool changed = Files.Diff(_original) is var (c, d) && (c.Count > 0 || d.Count > 0);
        foreach (var v in verification)
        {
            string result = v?["result"]?.ToString() ?? "";
            string evidence = v?["evidence"]?.ToString() ?? "";
            if (result == "Passed")
            {
                var entry = _ledger.FirstOrDefault(l => l.CallId == evidence);
                if (string.IsNullOrWhiteSpace(evidence))
                    (rule, detail) = ("uncited_evidence", $"The check '{v?["check"]}' is marked Passed without evidence.");
                else if (entry is null)
                    (rule, detail) = ("unknown_evidence", $"No build, test or terminal call in this session has the correlation_id '{evidence}'.");
                else if (!entry.Passed)
                    (rule, detail) = ("evidence_failed", $"The call {evidence} ({entry.Tool}) did not pass.");
            }
        }
        if (rule is null && status == "Succeeded")
        {
            var lastTests = _ledger.LastOrDefault(l => l.Tests);
            if (changed && !_ledger.Any(l => l.WritesBefore == _writes))
                (rule, detail) = ("unverified_change", "Code was changed since anything was built or tested.");
            else if (lastTests is { Passed: false })
                (rule, detail) = ("failing_tests", $"The last test run ({lastTests.CallId}) failed and has not been re-run successfully.");
            else if (_ledger.LastOrDefault(l => l.Tool == "run_build") is { Passed: false } failedBuild &&
                     !_ledger.Any(l => l.Passed && _ledger.IndexOf(l) > _ledger.IndexOf(failedBuild)))
                (rule, detail) = ("failing_build", $"The last build ({failedBuild.CallId}) failed and nothing has passed since.");
            else if (_tasks.Any(t => t?["status"]?.ToString() != "completed"))
                (rule, detail) = ("open_tasks", "The task list still has items that are not completed.");
        }
        if (rule is null && status != "Succeeded" && string.IsNullOrWhiteSpace(notes))
        {
            (rule, detail) = ("notes_required", $"A {status} completion needs notes saying what is left or what blocks it.");
        }
        var completion = new JsonObject
        {
            ["status"] = status,
            ["summary"] = summary,
            ["changes"] = a.Node("changes")?.DeepClone(),
            ["verification"] = verification.DeepClone(),
            ["notes"] = notes,
        };
        if (rule is not null && _rejections < 3)
        {
            _rejections++;
            return new ToolResult(new JsonObject
            {
                ["success"] = false,
                ["gate_rejected"] = true,
                ["rule"] = rule,
                ["error"] = $"Completion claim rejected ({rule}): {detail} Fix the underlying problem — run the verification you skipped, cite real " +
                            "evidence, or file an honest Partial/Failed/Blocked with notes — then call report_completion again.",
            }.ToJsonString(Json), false);
        }
        if (rule is not null)
        {
            completion["status"] = status == "Succeeded" ? "Partial" : status;
            completion["downgraded"] = $"{rule}: {detail}";
        }
        Completion = completion;
        return Ok(new JsonObject
        {
            ["success"] = true,
            ["type"] = "task_completion",
            ["completion"] = completion.DeepClone(),
            ["message"] = "Completion recorded. Summarise the outcome for the user briefly; the completion card is already displayed to them.",
        });
    }

    /// <summary>The task list as a reminder, for the agent loop to show after each turn.</summary>
    public string? TaskListReminder() => _tasks.Count == 0 ? null
        : "Your task list:\n" + string.Join('\n', _tasks.Select(t => $"- [{t?["status"]}] {t?["id"]}: {t?["content"]}"));

    /// <summary>A test run done by the terminal (<c>dotnet test</c>), recorded like run_tests.</summary>
    private void RecordTerminalRun(string callId, bool passed, bool full, bool tests)
    {
        _ledger.Add(new LedgerEntry(callId, "run_terminal", passed, full, _writes, tests));
    }
}
