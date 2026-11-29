using System.Text.Json;
using Amql.Bench.Sandbox;

namespace Amql.Bench;

/// <summary>
/// One agentic coding task: a C# repository with an issue, graded by tests the
/// model never sees. A task is a folder:
/// <c>task.json</c> ({id, problem, fail_to_pass, pass_to_pass, max_turns}),
/// <c>repo/</c> (what the model starts from, with the tests a project would
/// already have), <c>hidden/</c> (test files laid over the workspace only for
/// grading) and <c>solution/</c> (files that make the reference fix, for
/// <see cref="Check"/>). Test ids are full names, <c>Namespace.Class.Method</c>.
/// </summary>
public sealed record SweTask(string Id, string Dir, string Problem, string[] FailToPass, string[] PassToPass, int MaxTurns, string? Difficulty)
{
    public VirtualFileSystem Repo() => VirtualFileSystem.Load(Path.Combine(Dir, "repo"));

    public VirtualFileSystem Hidden() => VirtualFileSystem.Load(Path.Combine(Dir, "hidden"));

    public VirtualFileSystem Solution() => VirtualFileSystem.Load(Path.Combine(Dir, "solution"));

    public static List<SweTask> LoadAll(string root, string? only = null)
    {
        if (!Directory.Exists(root))
        {
            throw new DirectoryNotFoundException($"no task folder at {root}");
        }
        var filter = only?.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).ToHashSet(StringComparer.Ordinal);
        var tasks = new List<SweTask>();
        foreach (string dir in Directory.GetDirectories(root).Order(StringComparer.Ordinal))
        {
            string spec = Path.Combine(dir, "task.json");
            if (!File.Exists(spec))
            {
                continue;
            }
            var task = Load(dir);
            if (filter is null || filter.Contains(task.Id))
            {
                tasks.Add(task);
            }
        }
        if (filter is not null && tasks.Count < filter.Count)
        {
            throw new ArgumentException($"no task named {string.Join(", ", filter.Except(tasks.Select(t => t.Id)))} under {root}");
        }
        return tasks;
    }

    public static SweTask Load(string dir)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "task.json")));
        var root = doc.RootElement;
        string[] List(string name) => root.TryGetProperty(name, out var e) ? e.EnumerateArray().Select(x => x.GetString()!).ToArray() : [];
        return new SweTask(
            root.GetProperty("id").GetString()!,
            dir,
            root.GetProperty("problem").GetString()!,
            List("fail_to_pass"),
            List("pass_to_pass"),
            root.TryGetProperty("max_turns", out var turns) ? turns.GetInt32() : 40,
            root.TryGetProperty("difficulty", out var d) ? d.GetString() : null);
    }

    public sealed record Grade(int FailToPassPassed, int PassToPassPassed, bool Built, List<string> Failed, string? BuildError)
    {
        public bool Resolved(SweTask task) => Built && FailToPassPassed == task.FailToPass.Length && PassToPassPassed == task.PassToPass.Length;
    }

    /// <summary>Lays the hidden tests over a workspace and runs every test the task names.</summary>
    public Grade Score(VirtualFileSystem workspace, CSharpSandbox.Limits? limits = null)
    {
        var graded = workspace.Clone();
        graded.Overlay(Hidden());
        var run = CSharpSandbox.RunTests(graded, string.Join('|', FailToPass.Concat(PassToPass)), limits);
        if (!run.Build.Succeeded)
        {
            return new Grade(0, 0, false, FailToPass.Concat(PassToPass).ToList(), run.Build.Errors.FirstOrDefault()?.ToString());
        }
        var passed = run.Results.Where(r => r.Outcome == "passed").Select(r => r.Name).ToHashSet(StringComparer.Ordinal);
        var failed = FailToPass.Concat(PassToPass).Where(t => !passed.Contains(t)).ToList();
        return new Grade(FailToPass.Count(passed.Contains), PassToPass.Count(passed.Contains), true, failed, null);
    }

    /// <summary>
    /// Proves a task can be used: its starting repository builds and its own
    /// tests pass, its fail_to_pass tests fail there, and with the solution
    /// laid over it every named test passes. Returns the problems found.
    /// </summary>
    public List<string> Check()
    {
        var problems = new List<string>();
        var repo = Repo();
        if (!Directory.Exists(Path.Combine(Dir, "solution")))
        {
            problems.Add("no solution/ folder");
        }
        var start = CSharpSandbox.RunTests(repo);
        if (!start.Build.Succeeded)
        {
            problems.Add($"repo/ does not build: {start.Build.Errors[0]}");
        }
        else if (start.Failed > 0)
        {
            problems.Add($"repo/'s own tests fail: {string.Join(", ", start.Results.Where(r => r.Outcome == "failed").Select(r => r.Name))}");
        }
        var before = Score(repo);
        if (before.Built)
        {
            var stillPassing = FailToPass.Where(t => !before.Failed.Contains(t)).ToList();
            if (stillPassing.Count > 0)
            {
                problems.Add($"fail_to_pass tests already pass before the fix: {string.Join(", ", stillPassing)}");
            }
            var broken = PassToPass.Where(before.Failed.Contains).ToList();
            if (broken.Count > 0)
            {
                problems.Add($"pass_to_pass tests fail before the fix: {string.Join(", ", broken)}");
            }
        }
        var fixedTree = repo.Clone();
        fixedTree.Overlay(Solution());
        var after = Score(fixedTree);
        if (!after.Built)
        {
            problems.Add($"repo/ + solution/ + hidden/ does not build: {after.BuildError}");
        }
        else if (after.Failed.Count > 0)
        {
            problems.Add($"tests fail with the solution: {string.Join(", ", after.Failed)}");
        }
        var names = CSharpSandbox.ListTests(Merge(fixedTree, Hidden())).Tests.ToHashSet(StringComparer.Ordinal);
        var missing = FailToPass.Concat(PassToPass).Where(t => !names.Contains(t)).ToList();
        if (missing.Count > 0)
        {
            problems.Add($"named tests that do not exist: {string.Join(", ", missing)}");
        }
        return problems;
    }

    private static VirtualFileSystem Merge(VirtualFileSystem a, VirtualFileSystem b)
    {
        var merged = a.Clone();
        merged.Overlay(b);
        return merged;
    }
}
