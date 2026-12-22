using System.Globalization;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Train;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// <c>amql-cli train --dpo</c> and <c>train --reward</c> on the tiny Qwen fixture, on the CPU: what a run records, a
/// paused and resumed run against an unbroken one, a scorer that fails mid-run, and what is refused.
/// </summary>
public class TrainObjectiveCliTests(ITestOutputHelper output)
{
    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny");

    private static int Train(params string[] args) => (int)ClassifyCli.Call("TrainRun", [typeof(string[])], [args])!;

    private static string Refused(params string[] args)
    {
        var e = Assert.ThrowsAny<Exception>(() => Train(args));
        while (e.InnerException is { } inner && e.GetType().Name != "CliException") e = inner;
        Assert.Equal("CliException", e.GetType().Name);
        return e.Message;
    }

    private static List<JsonObject> Log(string run, string kind) =>
        File.ReadAllLines(Path.Combine(run, "train.log.jsonl")).Select(l => JsonNode.Parse(l)!.AsObject()).Where(l => (string?)l["kind"] == kind).ToList();

    private static string Container(TempDir dir)
    {
        string container = Path.Combine(dir.Path, "container");
        ModelToContainer.Encode(Fixture, container, "qwen-lm-tiny");
        return container;
    }

    private static readonly string[] Words = ["the", "cat", "sat", "on", "a", "mat", "and", "then", "ran", "off"];

    private static string Text(Random rng, int words) => string.Join(' ', Enumerable.Range(0, words).Select(_ => Words[rng.Next(Words.Length)]));

    private static string Lines(TempDir dir, string name, int count, int seed, Func<Random, JsonObject> line)
    {
        var rng = new Random(seed);
        string path = Path.Combine(dir.Path, name);
        File.WriteAllLines(path, Enumerable.Range(0, count).Select(_ => line(rng).ToJsonString()));
        return path;
    }

    private static string Pairs(TempDir dir, string name, int count, int seed) => Lines(dir, name, count, seed, rng => new JsonObject
    {
        ["prompt"] = Text(rng, 3), ["chosen"] = " " + Text(rng, 2 + rng.Next(4)), ["rejected"] = " " + Text(rng, 2 + rng.Next(4)) + " cat",
    });

    private static string Prompts(TempDir dir, string name, int count, int seed) =>
        Lines(dir, name, count, seed, rng => new JsonObject { ["prompt"] = Text(rng, 3), ["expect_regex"] = "[aeiou]{2}|t" });

    private static string[] Args(string container, string data, string run, int steps, params string[] extra) =>
        [container, "--data", data, "--out", run, "--steps", steps.ToString(CultureInfo.InvariantCulture), "--batch", "2", "--accumulate", "2",
         "--seq-len", "32", "--lr", "3e-3", "--warmup", "0", "--schedule", "constant", "--device", "cpu", "--threads", "4", "--tokenizer", Fixture, "--patch-only", .. extra];

    private static string[] Resume(string container, string run, int steps, params string[] extra) =>
        [container, "--out", run, "--resume", "--steps", steps.ToString(CultureInfo.InvariantCulture), "--device", "cpu", "--threads", "4", "--tokenizer", Fixture,
         "--patch-only", .. extra];

    private static void Same(string straight, string broken)
    {
        Assert.Equal(Log(straight, "step").Select(l => (double)l["loss"]!), Log(broken, "step").Select(l => (double)l["loss"]!));
        Assert.Equal(File.ReadAllBytes(Path.Combine(straight, "patch.safetensors")), File.ReadAllBytes(Path.Combine(broken, "patch.safetensors")));
    }

    [Fact]
    public void A_Dpo_Run_Resumes_As_An_Unbroken_One()
    {
        using var dir = new TempDir();
        string container = Container(dir), data = Pairs(dir, "pairs.jsonl", 12, 3), held = Pairs(dir, "held.jsonl", 5, 4);
        string straight = Path.Combine(dir.Path, "straight"), broken = Path.Combine(dir.Path, "broken");
        string[] dpo = ["--dpo", "--dpo-beta", "0.3", "--eval", held, "--eval-every", "2", "--eos"];
        Assert.Equal(0, Train(Args(container, data, straight, 6, dpo)));
        Assert.Equal(0, Train(Args(container, data, broken, 3, dpo)));
        Assert.Contains("--dpo-beta cannot change", Refused(Resume(container, broken, 6, "--dpo-beta", "0.1")));
        Assert.Equal(0, Train(Resume(container, broken, 6)));
        Same(straight, broken);

        var run = JsonNode.Parse(File.ReadAllText(Path.Combine(straight, "run.json")))!;
        Assert.Equal("dpo", (string?)run["objective"]!["kind"]);
        Assert.Equal(0.3, Trainer.ReadState(Trainer.LatestCheckpoint(straight)!).Options.Dpo!.Beta);
        Assert.Equal([true, false], Log(broken, "dpo-reference").Select(l => (bool)l["computed"]!));
        var steps = Log(straight, "dpo");
        Assert.Equal(6, steps.Count);
        Assert.All(steps, l => Assert.Equal(4, (int)l["pairs"]!));
        Assert.Equal(Math.Log(2), (double)steps[0]["loss"]!, 4);
        Assert.Equal(new[] { 0, 2, 4, 6 }, Log(straight, "dpo-eval").Select(l => (int)l["step"]!));
        Assert.Equal(Log(straight, "eval").Skip(0).Select(l => (double)l["loss"]!).First(), (double)Log(straight, "dpo-eval")[0]["loss"]!);
        Assert.All(Log(straight, "step"), l => Assert.Null(l["bits_per_byte"]));
        output.WriteLine(steps[^1].ToJsonString());
        output.WriteLine(Log(straight, "dpo-eval")[^1].ToJsonString());

        // The start's log-probabilities are gone: refused, not computed from the trained weights.
        File.Delete(Path.Combine(broken, DpoTrainer.ReferenceFile));
        Assert.Contains("starting weights", Refused(Resume(container, broken, 8)));
        // Another evaluation file has none either.
        Assert.Contains("evaluation pairs", Refused(Resume(container, straight, 8, "--eval", data)));
    }

    [Theory]
    [InlineData("0")]
    [InlineData("0.04")]
    public void A_Reward_Run_Resumes_As_An_Unbroken_One(string kl)
    {
        using var dir = new TempDir();
        string container = Container(dir), data = Prompts(dir, "prompts.jsonl", 12, 3), held = Prompts(dir, "held.jsonl", 3, 4);
        string straight = Path.Combine(dir.Path, "straight"), broken = Path.Combine(dir.Path, "broken");
        string[] reward = ["--reward", "expect", "--samples", "4", "--max-new", "6", "--grpo-kl", kl, "--reward-length-penalty", "0.1", "--eval", held, "--eval-every", "2"];
        Assert.Equal(0, Train(Args(container, data, straight, 6, reward)));
        Assert.Equal(0, Train(Args(container, data, broken, 3, reward)));
        Assert.Contains("--samples cannot change", Refused(Resume(container, broken, 6, "--samples", "2")));
        Assert.Equal(0, Train(Resume(container, broken, 6)));
        Same(straight, broken);

        var lines = Log(straight, "grpo");
        Assert.Equal(6, lines.Count);
        Assert.Contains(lines, l => (int)l["zeroGroups"]! < (int)l["groups"]!);     // something was learned from
        Assert.All(lines, l => Assert.Equal(kl != "0", l["kl"] is not null));
        Assert.Equal(6, Log(straight, "ratios").Count);
        Assert.All(Log(straight, "ratios"), l => Assert.True((double)l["maxAbsLogRatio"]! < 1e-3));
        Assert.All(Log(straight, "rollout"), l => Assert.Equal((16, false), ((int)l["sequences"]!, l.ContainsKey("reverseKl"))));
        // The evaluation is the mean reward, higher is better, and the best is the highest.
        var evals = Log(straight, "grpo-eval");
        Assert.Equal(new[] { 0, 2, 4, 6 }, evals.Select(l => (int)l["step"]!));
        Assert.Equal(evals.Max(l => (double)l["meanReward"]!), Trainer.ReadState(Trainer.LatestCheckpoint(straight)!).BestEval);
        if (kl != "0")
        {
            // Baked into its container, a finished run's reference is gone: a longer resume is refused, not run against the trained weights.
            Assert.Equal(0, Train([.. Resume(container, straight, 6).Where(x => x != "--patch-only"), "--in-place"]));
            Assert.Contains("no longer holds them", Refused(Resume(container, straight, 8)));
        }
        output.WriteLine(lines[^1].ToJsonString());
        output.WriteLine(Log(straight, "rollout")[^1].ToJsonString());
        output.WriteLine(evals[^1].ToJsonString());
    }

    /// <summary>A scorer that fails on its fourth call: the run pauses at step 3 with a checkpoint and exits 1; with the
    /// scorer working again, the resumed run is the unbroken one.</summary>
    [Fact]
    public void A_Failed_Scorer_Pauses_The_Run_And_A_Resume_Carries_On()
    {
        using var dir = new TempDir();
        string container = Container(dir), data = Lines(dir, "prompts.jsonl", 12, 3, rng => new JsonObject { ["prompt"] = Text(rng, 3) });
        string away = Path.Combine(dir.Path, "calls");
        // Each call adds a line to the file, when it is there; the fourth fails. The reward: how many t's.
        string command = TrainGrpoTests.Scorer(dir.Path, "score",
            $"if (Test-Path '{away}') {{ Add-Content '{away}' 'x'; if (@(Get-Content '{away}').Count -eq 5) {{ [Console]::Error.WriteLine('no judge'); exit 7 }} }}\n" +
            "$in = New-Object IO.StreamReader([Console]::OpenStandardInput())\nwhile ($null -ne ($l = $in.ReadLine())) { ($l | ConvertFrom-Json).completion.Split('t').Count }",
            $"if [ -f '{away}' ]; then echo x >> '{away}'; if [ $(wc -l < '{away}') -eq 5 ]; then echo no judge >&2; exit 7; fi; fi\n" +
            "sed 's/.*\"completion\"://' | awk -F't' '{print NF}'");
        string[] reward = ["--reward", "command", "--reward-command", command, "--samples", "4", "--max-new", "6", "--save-every", "0"];
        string straight = Path.Combine(dir.Path, "straight"), broken = Path.Combine(dir.Path, "broken");
        Assert.Equal(0, Train(Args(container, data, straight, 5, reward)));
        File.WriteAllText(away, "start\n");
        Assert.Equal(1, Train(Args(container, data, broken, 5, reward)));
        var state = Trainer.ReadState(Trainer.LatestCheckpoint(broken)!);
        Assert.Equal(3, state.Step);
        Assert.Contains("code 7", state.StoppedBecause);
        Assert.Contains("no judge", state.StoppedBecause);
        File.Delete(away);
        Assert.Equal(0, Train(Resume(container, broken, 5, "--reward-timeout", "100")));
        Same(straight, broken);
        Assert.Equal(100, Trainer.ReadState(Trainer.LatestCheckpoint(broken)!).Options.Grpo!.CommandTimeoutSeconds);
        output.WriteLine(state.StoppedBecause);
    }

    [Fact]
    public void What_Is_Not_Built_Is_Refused_By_Name()
    {
        using var dir = new TempDir();
        string container = Container(dir), pairs = Pairs(dir, "pairs.jsonl", 2, 1), prompts = Prompts(dir, "prompts.jsonl", 2, 1), run = Path.Combine(dir.Path, "run");
        string[] dpo = ["--dpo"], reward = ["--reward", "expect", "--max-new", "6"];
        foreach (var (extra, name) in new (string[], string)[]
        {
            (["--teacher", container, "--max-new", "6"], "--teacher"), (["--tp-local", "cpu"], "--tp"), (["--dp-local", "cpu"], "--dp"), (["--stream"], "--stream"),
            (["--nvfp4", "native"], "--nvfp4 native"), (["--optimizer", "sven"], "--optimizer sven"), (["--classify", "rules.json"], "--classify"),
            (["--train-rows", "new"], "--train-rows"),
        })
        {
            string a = Refused(Args(container, pairs, run, 2, [.. dpo, .. extra]));
            string b = Refused(Args(container, prompts, run, 2, [.. reward, .. extra]));
            Assert.True(a.Contains(name) && a.Contains("--dpo"), a);
            Assert.True(b.Contains(name) && b.Contains("--reward"), b);
        }
        Assert.Contains("--dpo does not run with --reward", Refused(Args(container, pairs, run, 2, [.. dpo, .. reward])));
        Assert.Contains("add --dpo", Refused(Args(container, pairs, run, 2, "--dpo-beta", "0.1")));
        Assert.Contains("add --reward", Refused(Args(container, prompts, run, 2, "--grpo-clip", "0.1")));
        Assert.Contains("not a number", Refused(Args(container, pairs, run, 2, "--dpo", "--dpo-beta", "much")));
        Assert.Contains("above 0", Refused(Args(container, pairs, run, 2, "--dpo", "--dpo-beta", "0")));
        Assert.Contains("--reward-command", Refused(Args(container, prompts, run, 2, "--reward", "command", "--max-new", "6")));
        Assert.Contains("--reward expect", Refused(Args(container, prompts, run, 2, "--reward")));
        Assert.Contains("at least 2", Refused(Args(container, prompts, run, 2, [.. reward, "--samples", "1"])));
        Assert.Contains("\"rejected\"", Refused(Args(container, prompts, run, 2, dpo)));
        Assert.Contains("\"expect_regex\"", Refused(Args(container, pairs, run, 2, reward)));
        File.WriteAllText(prompts, """{"prompt":"the cat","expect_regex":"("}""");
        Assert.Contains("not a regular expression", Refused(Args(container, prompts, run, 2, reward)));
        Assert.False(File.Exists(Path.Combine(run, "run.json")));      // refused before anything was written
    }

    /// <summary>The persona's own check would also refuse; this one is asked with the persona's options in place.</summary>
    [Fact]
    public void A_Persona_Is_Refused()
    {
        foreach (var o in new[] { new TrainOptions { Dpo = new DpoOptions() }, new TrainOptions { Grpo = new GrpoOptions() } })
        {
            Assert.Contains("--persona", Trainer.ObjectiveRefusal(o, false, false, false, false, persona: true, false));
        }
    }

    [Fact]
    public void Pairs_Keep_One_Prompt_And_Drop_What_Teaches_Nothing()
    {
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "p.jsonl");
        File.WriteAllLines(path, ["""{"prompt":"abcdefgh","chosen":"xy","rejected":"uvwz"}""", "", """{"prompt":"ab","chosen":"x","rejected":"x"}"""]);
        IReadOnlyList<int> Encode(string s) => s.Select(c => (int)c).ToArray();
        var args = new object?[] { path, (Func<string, IReadOnlyList<int>>)Encode, 8, (int?)7, null };
        var pairs = (List<PreferencePair>)ClassifyCli.Program.GetMethod("ReadPreferencePairs", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!
            .Invoke(null, args)!;
        var pair = Assert.Single(pairs);
        Assert.Equal("efgh".Select(c => (int)c), pair.Prompt);      // 9 tokens a sequence, less the longer completion's 5
        Assert.Equal([.. "xy".Select(c => (int)c), 7], pair.Chosen);
        Assert.Equal([.. "uvwz".Select(c => (int)c), 7], pair.Rejected);
        Assert.Contains("1 pairs left out", (string)args[4]!);
        Assert.Contains("1 prompts cut", (string)args[4]!);
    }
}
