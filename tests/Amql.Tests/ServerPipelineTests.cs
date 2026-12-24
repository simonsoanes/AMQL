using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Server;
using Xunit;

namespace Amql.Tests;

/// <summary>The server's pipeline sequencer (src/Amql.Server/PipelineRoutes.cs) over a fake server.</summary>
public sealed class ServerPipelineTests
{
    private sealed class FakeTarget : IPipelineTarget
    {
        public readonly List<string> Calls = [];

        /// <summary>Per run: the states its GET answers in turn (the last repeats).</summary>
        public readonly Dictionary<string, Queue<string>> States = [];

        public readonly HashSet<string> RefuseStart = [];
        public bool Staged = true;
        public bool RefuseBake;
        public Action? OnInfo;

        public Task StartAsync(PipelineStep step, CancellationToken cancel)
        {
            Calls.Add("start " + step.Run);
            return RefuseStart.Contains(step.Run) ? throw new PipelineTargetException("no such container", 404) : Task.CompletedTask;
        }

        public Task<JsonObject?> InfoAsync(PipelineStep step, CancellationToken cancel)
        {
            OnInfo?.Invoke();
            cancel.ThrowIfCancellationRequested();
            var q = States[step.Run];
            string state = q.Count > 1 ? q.Dequeue() : q.Peek();
            return Task.FromResult<JsonObject?>(state == "lost" ? null : new JsonObject { ["state"] = state, ["step"] = 3, ["totalSteps"] = 10 });
        }

        public Task<JsonObject> BakeAsync(PipelineStep step, CancellationToken cancel)
        {
            Calls.Add("bake " + step.Run + (step.Result == "new" ? " as " + step.As : ""));
            if (RefuseBake)
            {
                throw new PipelineTargetException("no checkpoint", 409);
            }
            return Task.FromResult(new JsonObject
            {
                ["name"] = step.Result == "new" ? step.As : step.Container,
                ["staged"] = Staged && step.Result == "update",
                ["files"] = new JsonArray(new JsonObject { ["path"] = "w.safetensors", ["sha256"] = "ab" }),
            });
        }

        public Task CommitAsync(PipelineStep step, string name, JsonArray files, CancellationToken cancel)
        {
            Calls.Add($"commit {name} {files.Count}");
            return Task.CompletedTask;
        }

        public Task StopAsync(PipelineStep step, CancellationToken cancel)
        {
            Calls.Add("stop " + step.Run);
            return Task.CompletedTask;
        }
    }

    private static PipelineStep Step(string id, string result = "update", string? @as = null) => new()
    {
        Id = id, Title = "T " + id, Url = "http://node:8080", Key = "secret-key", Run = "run-" + id,
        Start = new JsonObject { ["container"] = "base", ["hfToken"] = "hf-secret" }, Result = result, Container = "base", As = @as,
    };

    private static readonly TimeSpan Fast = TimeSpan.FromMilliseconds(1);

    [Fact]
    public async Task Steps_run_in_turn_each_baked_and_committed_before_the_next()
    {
        var t = new FakeTarget();
        t.States["run-a"] = new(["starting", "running", "finished"]);
        t.States["run-b"] = new(["running", "finished"]);
        var p = new PipelineSequence("p", [Step("a"), Step("b", "new", "base-tuned")]);
        await p.RunAsync(_ => t, Fast);
        Assert.Equal("finished", p.State);
        Assert.Equal(["start run-a", "bake run-a", "commit base 1", "start run-b", "bake run-b as base-tuned"], t.Calls);
        Assert.All(p.States, s => Assert.Equal("done", s.State));
        Assert.Equal("base-tuned", p.States[1].Model);
        Assert.Equal(10, p.States[0].TotalSteps);
    }

    [Fact]
    public async Task A_refused_start_fails_the_pipeline_and_starts_nothing_after()
    {
        var t = new FakeTarget();
        t.RefuseStart.Add("run-a");
        var p = new PipelineSequence("p", [Step("a"), Step("b")]);
        await p.RunAsync(_ => t, Fast);
        Assert.Equal("failed", p.State);
        Assert.Equal("failed", p.States[0].State);
        Assert.Contains("no such container", p.States[0].Message);
        Assert.Equal("waiting", p.States[1].State);
        Assert.Equal(["start run-a"], t.Calls);
    }

    [Fact]
    public async Task A_failed_or_paused_run_ends_the_series_without_a_bake()
    {
        var t = new FakeTarget();
        t.States["run-a"] = new(["running", "failed"]);
        var p = new PipelineSequence("p", [Step("a"), Step("b")]);
        await p.RunAsync(_ => t, Fast);
        Assert.Equal("failed", p.State);
        Assert.DoesNotContain(t.Calls, c => c.StartsWith("bake"));

        var t2 = new FakeTarget();
        t2.States["run-a"] = new(["running", "paused"]);
        var q = new PipelineSequence("q", [Step("a"), Step("b")]);
        await q.RunAsync(_ => t2, Fast);
        Assert.Equal("paused", q.State);
        Assert.Equal("paused", q.States[0].State);
        Assert.Equal(["start run-a"], t2.Calls);
    }

    [Fact]
    public async Task A_server_that_stops_answering_is_asked_again()
    {
        var t = new FakeTarget();
        t.States["run-a"] = new(["running", "lost", "lost", "finished"]);
        var p = new PipelineSequence("p", [Step("a", "none")]);
        await p.RunAsync(_ => t, Fast);
        Assert.Equal("finished", p.State);
        Assert.Equal(["start run-a"], t.Calls);     // result none: nothing baked
    }

    [Fact]
    public async Task A_bake_refused_fails_the_step_after_its_run_finished()
    {
        var t = new FakeTarget { RefuseBake = true };
        t.States["run-a"] = new(["finished"]);
        var p = new PipelineSequence("p", [Step("a"), Step("b")]);
        await p.RunAsync(_ => t, Fast);
        Assert.Equal("failed", p.State);
        Assert.Contains("did not go into the store", p.States[0].Message);
        Assert.DoesNotContain("start run-b", t.Calls);
    }

    [Fact]
    public async Task Pause_lets_the_going_step_end_then_starts_no_more()
    {
        var t = new FakeTarget();
        t.States["run-a"] = new(["running", "running", "finished"]);
        var p = new PipelineSequence("p", [Step("a"), Step("b")]);
        t.OnInfo = () => p.Pause();
        await p.RunAsync(_ => t, Fast);
        Assert.Equal("paused", p.State);
        Assert.Equal("done", p.States[0].State);
        Assert.Equal("waiting", p.States[1].State);
        Assert.DoesNotContain("start run-b", t.Calls);
    }

    [Fact]
    public async Task Stop_stops_the_run_on_its_server()
    {
        var t = new FakeTarget();
        t.States["run-a"] = new(["running"]);
        var p = new PipelineSequence("p", [Step("a")]);
        int asked = 0;
        t.OnInfo = () =>
        {
            if (++asked == 2)
            {
                p.Stop();
            }
        };
        await p.RunAsync(_ => t, Fast);
        Assert.Equal("stopped", p.State);
        Assert.Equal("stopped", p.States[0].State);
        Assert.Contains("stop run-a", t.Calls);
    }

    [Fact]
    public async Task What_is_saved_holds_no_key_token_or_start_body_and_reads_back_interrupted()
    {
        var t = new FakeTarget();
        t.States["run-a"] = new(["running"]);
        var p = new PipelineSequence("p", [Step("a")]);
        JsonObject? saved = null;
        p.Changed += s =>
        {
            if (s.States[0].State == "running")
            {
                saved ??= s.ToJson();
                s.Stop();
            }
        };
        await p.RunAsync(_ => t, Fast);
        Assert.NotNull(saved);
        string text = saved!.ToJsonString();
        Assert.DoesNotContain("secret-key", text);
        Assert.DoesNotContain("hf-secret", text);
        Assert.DoesNotContain("\"start\"", text);
        var back = PipelineSequence.FromJson(saved);
        Assert.Equal("interrupted", back.State);
        Assert.Equal("interrupted", back.States[0].State);
        Assert.Equal("run-a", back.States[0].Run);
    }

    [Fact]
    public async Task This_server_stopping_leaves_the_run_going_on_its_server()
    {
        var t = new FakeTarget();
        t.States["run-a"] = new(["running"]);
        var p = new PipelineSequence("p", [Step("a"), Step("b")]);
        using var stopping = new CancellationTokenSource();
        int asked = 0;
        t.OnInfo = () =>
        {
            if (++asked == 2)
            {
                stopping.Cancel();
            }
        };
        await p.RunAsync(_ => t, Fast, stopping.Token);
        Assert.Equal("interrupted", p.State);
        Assert.Equal("interrupted", p.States[0].State);
        Assert.DoesNotContain("stop run-a", t.Calls);
    }

    [Fact]
    public async Task A_stop_asked_before_the_series_begins_starts_nothing()
    {
        var t = new FakeTarget();
        var p = new PipelineSequence("p", [Step("a")]);
        p.Stop();
        await p.RunAsync(_ => t, Fast);
        Assert.Equal("stopped", p.State);
        Assert.Empty(t.Calls);
    }

    [Fact]
    public void Steps_are_checked_when_handed_over()
    {
        List<PipelineStep> Parse(string json) => PipelineSequence.ParseSteps(JsonDocument.Parse(json).RootElement);
        var ok = Parse("""{"steps":[{"id":"s1","url":"http://a:1/","key":"k","run":"r1","start":{"container":"c"},"result":"new","as":"c2"}]}""");
        Assert.Equal("http://a:1", ok[0].Url);
        Assert.Equal("k", ok[0].Key);
        Assert.Equal("c", ok[0].Start["container"]!.GetValue<string>());
        Assert.Throws<ApiException>(() => Parse("""{"steps":[]}"""));
        Assert.Throws<ApiException>(() => Parse("""{"steps":[1]}"""));
        Assert.Throws<ApiException>(() => Parse("""{"steps":[{"id":"s1","url":"ftp://a","run":"r1","start":{}}]}"""));
        Assert.Throws<ApiException>(() => Parse("""{"steps":[{"id":"s1","url":"http://a","run":"../x","start":{}}]}"""));
        Assert.Throws<ApiException>(() => Parse("""{"steps":[{"id":"s1","url":"http://a","run":"r1","start":{},"result":"new"}]}"""));
        Assert.Throws<ApiException>(() => Parse("""{"steps":[{"id":"s1","url":"http://a","run":"r1","start":{}},{"id":"s1","url":"http://a","run":"r2","start":{}}]}"""));
    }
}
