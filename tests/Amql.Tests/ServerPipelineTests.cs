using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Server;
using Xunit;

namespace Amql.Tests;

/// <summary>The server's pipeline sequencer (src/Amql.Server/PipelineRoutes.cs) over a fake server.</summary>
public sealed class ServerPipelineTests
{
    private sealed class FakeTarget : IPipelineTarget, IDrafterPipelineTarget
    {
        /// <summary>A drafter run's states in turn, after its start and then after its measure.</summary>
        public readonly Queue<string> Drafter = [];
        public bool MeasurePasses;
        public bool RefusePromote;
        public bool Measured;

        public Task StartDrafterAsync(PipelineStep step, CancellationToken cancel)
        {
            Calls.Add($"drafter start {step.Run} promote={step.Start["promote"]?.ToString() ?? "absent"}");
            return Task.CompletedTask;
        }

        public Task<JsonObject?> DrafterInfoAsync(PipelineStep step, CancellationToken cancel)
        {
            OnInfo?.Invoke();
            cancel.ThrowIfCancellationRequested();
            string state = Measured ? (MeasurePasses ? "measured" : "rejected") : Drafter.Count > 1 ? Drafter.Dequeue() : Drafter.Peek();
            var info = new JsonObject { ["state"] = state, ["step"] = 7, ["tokens_seen"] = 1234, ["request"] = new JsonObject { ["hfToken"] = "x" } };
            if (Measured)
            {
                info["measure"] = new JsonObject
                {
                    ["passed"] = MeasurePasses,
                    ["figures"] = new JsonArray(new JsonObject { ["name"] = "agreement", ["pass"] = MeasurePasses, ["detail"] = "10003 of 11424 (87.6%)" }),
                };
            }
            return Task.FromResult<JsonObject?>(info);
        }

        public Task MeasureDrafterAsync(PipelineStep step, CancellationToken cancel)
        {
            Calls.Add("drafter measure " + step.Run);
            Measured = true;
            return Task.CompletedTask;
        }

        public Task<JsonObject> PromoteDrafterAsync(PipelineStep step, CancellationToken cancel)
        {
            Calls.Add("drafter promote " + step.Run);
            return RefusePromote ? throw new PipelineTargetException("the served container changed", 409)
                : Task.FromResult(new JsonObject { ["promoted"] = true, ["container"] = "base", ["to_version"] = 2 });
        }

        public Task StopDrafterAsync(PipelineStep step, CancellationToken cancel)
        {
            Calls.Add("drafter stop " + step.Run);
            return Task.CompletedTask;
        }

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

    private static PipelineStep DrafterStep(string id, string result = "none") => new()
    {
        Id = id, Title = "D " + id, Url = "http://node:8080", Key = "secret-key", Run = "drafter-" + id, Kind = "drafter",
        Start = new JsonObject { ["model"] = "m" }, Result = result,
    };

    [Fact]
    public async Task A_drafter_step_trains_measures_and_promotes_only_when_it_says_so_and_the_gate_passes()
    {
        // Passes, promote asked: trained, measured, promoted, then the next stage.
        var t = new FakeTarget { MeasurePasses = true };
        t.Drafter.Enqueue("preparing"); t.Drafter.Enqueue("running"); t.Drafter.Enqueue("finished");
        t.States["run-b"] = new(["finished"]);
        var p = new PipelineSequence("p", [DrafterStep("a", "promote"), Step("b")]);
        await p.RunAsync(_ => t, Fast);
        Assert.Equal("finished", p.State);
        Assert.Equal(["drafter start drafter-a promote=absent", "drafter measure drafter-a", "drafter promote drafter-a", "start run-b", "bake run-b", "commit base 1"], t.Calls);
        Assert.Equal("done", p.States[0].State);
        Assert.Equal("drafter", p.States[0].Kind);
        Assert.Contains("this node only", p.States[0].Message);
        Assert.Equal(1234, (int?)p.States[0].Drafter!["tokens_seen"]);
        Assert.Null(p.States[0].Drafter!["request"]);     // the request (and any token in it) is not kept

        // Passes, the stage does not promote: measured only.
        t = new FakeTarget { MeasurePasses = true };
        t.Drafter.Enqueue("finished");
        p = new PipelineSequence("p", [DrafterStep("a")]);
        await p.RunAsync(_ => t, Fast);
        Assert.Equal("finished", p.State);
        Assert.DoesNotContain(t.Calls, c => c.Contains("promote drafter"));
        Assert.Contains("Not promoted", p.States[0].Message);

        // The gate refuses: the step is done, nothing promoted, the series goes on.
        t = new FakeTarget { MeasurePasses = false };
        t.Drafter.Enqueue("finished");
        t.States["run-b"] = new(["finished"]);
        p = new PipelineSequence("p", [DrafterStep("a", "promote"), Step("b")]);
        await p.RunAsync(_ => t, Fast);
        Assert.Equal("finished", p.State);
        Assert.DoesNotContain(t.Calls, c => c.Contains("promote drafter"));
        Assert.Contains("gate refused", p.States[0].Message);
        Assert.Contains("87.6%", p.States[0].Message);
        Assert.Contains("start run-b", t.Calls);
    }

    [Fact]
    public async Task A_drafter_step_that_fails_pauses_or_is_refused_promotion_ends_the_series()
    {
        var t = new FakeTarget();
        t.Drafter.Enqueue("failed");
        var p = new PipelineSequence("p", [DrafterStep("a", "promote"), Step("b")]);
        await p.RunAsync(_ => t, Fast);
        Assert.Equal("failed", p.State);
        Assert.Equal(["drafter start drafter-a promote=absent"], t.Calls);

        t = new FakeTarget();
        t.Drafter.Enqueue("paused");
        p = new PipelineSequence("p", [DrafterStep("a"), Step("b")]);
        await p.RunAsync(_ => t, Fast);
        Assert.Equal("paused", p.State);
        Assert.Equal("paused", p.States[0].State);

        t = new FakeTarget { MeasurePasses = true, RefusePromote = true };
        t.Drafter.Enqueue("finished");
        p = new PipelineSequence("p", [DrafterStep("a", "promote"), Step("b")]);
        await p.RunAsync(_ => t, Fast);
        Assert.Equal("failed", p.State);
        Assert.Contains("was not promoted", p.States[0].Message);
        Assert.DoesNotContain("start run-b", t.Calls);

        // Stopped from the pipeline: the drafter run is stopped on its server.
        t = new FakeTarget();
        t.Drafter.Enqueue("running");
        p = new PipelineSequence("p", [DrafterStep("a")]);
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
        Assert.Contains("drafter stop drafter-a", t.Calls);
    }

    [Fact]
    public void A_drafter_step_is_parsed_with_its_own_results_and_its_run_never_promotes_itself()
    {
        string Body(string extra) => $$"""{"steps":[{"id":"a","url":"http://n:1","run":"r","kind":"drafter","start":{"model":"m","promote":"if_gate_passes"}{{extra}}}]}""";
        var steps = PipelineSequence.ParseSteps(JsonDocument.Parse(Body("")).RootElement);
        Assert.Equal("drafter", steps[0].Kind);
        Assert.Equal("none", steps[0].Result);
        Assert.Null(steps[0].Start["promote"]);     // a run never promotes itself; the step does, when its result says so
        Assert.Equal("promote", PipelineSequence.ParseSteps(JsonDocument.Parse(Body(""","result":"promote" """)).RootElement)[0].Result);
        Assert.Throws<ApiException>(() => PipelineSequence.ParseSteps(JsonDocument.Parse(Body(""","result":"update" """)).RootElement));
        Assert.Throws<ApiException>(() => PipelineSequence.ParseSteps(JsonDocument.Parse(Body("").Replace("\"drafter\"", "\"x\"")).RootElement));
    }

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
