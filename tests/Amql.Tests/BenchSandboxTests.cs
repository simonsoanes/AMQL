using System.Text.Json.Nodes;
using Amql.Bench;
using Amql.Bench.Sandbox;
using Amql.Bench.Tools;

namespace Amql.Tests;

/// <summary>The swe-bench sandbox: what workspace code may not do, and that runaway code is stopped.</summary>
public class BenchSandboxTests
{
    private static VirtualFileSystem Workspace(string code, string test)
    {
        var vfs = new VirtualFileSystem();
        vfs.Write("src/Code.cs", code);
        vfs.Write("tests/CodeTests.cs", "using Xunit;\nnamespace T;\npublic class CodeTests\n{\n" + test + "\n}\n");
        return vfs;
    }

    [Theory]
    [InlineData("System.IO.File.ReadAllText(\"x\")")]
    [InlineData("System.Diagnostics.Process.Start(\"cmd\")")]
    [InlineData("System.Environment.GetEnvironmentVariable(\"PATH\")")]
    [InlineData("typeof(string).Assembly.Location")]
    [InlineData("typeof(string).GetMethod(\"Trim\")")]
    [InlineData("new System.Net.Http.HttpClient()")]
    [InlineData("System.Threading.Tasks.Task.Run(() => 1)")]
    [InlineData("System.Console.ReadLine()")]
    public void RefusesSystemAccess(string expression)
    {
        var vfs = Workspace($"namespace T;\npublic static class C {{ public static object? Go() => {expression}; }}\n", "");
        var build = CSharpSandbox.Build(vfs);
        Assert.False(build.Succeeded);
        Assert.Contains(build.Errors, e => e.Code is "BENCH001" or "CS0234" or "CS0246" or "CS0012" or "CS1069");
    }

    [Fact]
    public void RefusesUnsafeAndGoto()
    {
        var vfs = Workspace("namespace T;\npublic static class C { public static int Go() { int i = 0; top: i++; if (i < 3) goto top; return i; } }\n", "");
        Assert.Contains(CSharpSandbox.Build(vfs).Errors, e => e.Code == "BENCH001");
    }

    [Fact]
    public void StopsEndlessLoop()
    {
        var vfs = Workspace("namespace T;\npublic static class C { public static int Go() { int i = 0; while (true) { i++; } } }\n",
            "[Fact] public void Loops() => Assert.Equal(1, C.Go());");
        var run = CSharpSandbox.RunTests(vfs, limits: new CSharpSandbox.Limits(MaxSteps: 1_000_000, Milliseconds: 5_000));
        var result = Assert.Single(run.Results);
        Assert.Equal("failed", result.Outcome);
        Assert.Contains("steps", result.Message);
    }

    [Fact]
    public void StopsUnboundedRecursion()
    {
        var vfs = Workspace("namespace T;\npublic static class C { public static int Go(int n) => Go(n + 1) + 1; }\n",
            "[Fact] public void Recurses() => Assert.Equal(1, C.Go(0));");
        var run = CSharpSandbox.RunTests(vfs);
        var result = Assert.Single(run.Results);
        Assert.Equal("failed", result.Outcome);
        Assert.Contains("stack", result.Message);
    }

    [Fact]
    public void ReportsFailuresWithLines()
    {
        var vfs = Workspace("namespace T;\npublic static class C { public static int Add(int a, int b) => a - b; }\n",
            "[Fact] public void Adds() => Assert.Equal(5, C.Add(2, 3));\n[Theory]\n[InlineData(1, 1)]\npublic void Same(int a, int b) => Assert.Equal(a, b);");
        var run = CSharpSandbox.RunTests(vfs);
        Assert.Equal(1, run.Passed);
        var failed = Assert.Single(run.Results, r => r.Outcome == "failed");
        Assert.Equal("T.CodeTests.Adds", failed.Name);
        Assert.Contains("Expected: 5", failed.Message);
    }

    [Fact]
    public void ReadThenEditByAnchor()
    {
        var vfs = new VirtualFileSystem();
        vfs.Write("a.txt", "one\ntwo\nthree\n");
        var tools = new CodingToolset(vfs, "W");
        var read = JsonNode.Parse(tools.Invoke("read_file", new Dictionary<string, string> { ["path"] = "a.txt" }, "c1").Content)!;
        string anchor = read["content"]!.ToString().Split('\n')[2].Split('│')[0];
        var edit = tools.Invoke("edit_file", new Dictionary<string, string>
        {
            ["path"] = "a.txt",
            ["edits"] = new JsonArray(new JsonObject { ["op"] = "replace", ["anchor"] = anchor, ["content_lines"] = new JsonArray("TWO") }).ToJsonString(),
        }, "c2");
        Assert.True(edit.Ok, edit.Content);
        Assert.Equal("one\nTWO\nthree\n", vfs.Read("a.txt"));
        var stale = tools.Invoke("edit_file", new Dictionary<string, string>
        {
            ["path"] = "a.txt",
            ["edits"] = new JsonArray(new JsonObject { ["op"] = "delete", ["anchor"] = "L3:000000" }).ToJsonString(),
        }, "c3");
        Assert.False(stale.Ok);
        Assert.Equal("one\nTWO\nthree\n", vfs.Read("a.txt"));
    }

    [Fact]
    public void TerminalStaysVirtual()
    {
        var vfs = new VirtualFileSystem();
        vfs.Write("src/a.cs", "class A {}\n");
        var tools = new CodingToolset(vfs, "W");
        string Run(string command) => JsonNode.Parse(tools.Invoke("run_terminal", new Dictionary<string, string> { ["command"] = command }, "t").Content)!
            ["data"]!["standardOutput"]!.ToString();
        Assert.Equal("src/a.cs\n", Run("find . -name '*.cs' | sed -n '1p'").Replace("./", ""));
        Run("echo hello > out.txt");
        Assert.Equal("hello\n", vfs.Read("out.txt"));
        var refused = JsonNode.Parse(tools.Invoke("run_terminal", new Dictionary<string, string> { ["command"] = "powershell -c whoami" }, "t").Content)!;
        Assert.Equal(127, refused["data"]!["exitCode"]!.GetValue<int>());
        Assert.False(tools.Invoke("read_file", new Dictionary<string, string> { ["path"] = "../../etc/passwd" }, "r").Ok);
    }

    [Fact]
    public void CompletionNeedsEvidence()
    {
        var vfs = Workspace("namespace T;\npublic static class C { public static int One() => 1; }\n", "[Fact] public void One() => Assert.Equal(1, C.One());");
        var tools = new CodingToolset(vfs, "W");
        tools.Invoke("create_file", new Dictionary<string, string> { ["path"] = "src/B.cs", ["content"] = "namespace T; public static class B {}\n" }, "w1");
        var early = tools.Invoke("report_completion", new Dictionary<string, string> { ["status"] = "Succeeded", ["summary"] = "done" }, "r1");
        Assert.False(early.Ok);
        Assert.True(tools.Invoke("run_tests", new Dictionary<string, string> { ["test_suite_id"] = "1" }, "t1").Ok);
        var done = tools.Invoke("report_completion", new Dictionary<string, string>
        {
            ["status"] = "Succeeded", ["summary"] = "done",
            ["verification"] = "[{\"check\":\"tests\",\"result\":\"Passed\",\"evidence\":\"t1\"}]",
        }, "r2");
        Assert.True(done.Ok, done.Content);
        Assert.True(tools.Finished);
    }
}
