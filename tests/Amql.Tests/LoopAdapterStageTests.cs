using Amql.Gui.Pipeline;
using Amql.Gui.Training;

namespace Amql.Tests;

/// <summary>
/// The pipeline's "Train loop adapter" stage without its UI (src/Amql.Gui/Training/LoopAdapterModel.cs and the
/// pipeline model, compiled into this project): the command line it builds is the contract in
/// docs/loop-adapter-training.md ("The command line"), it is off when added, it refuses to start while amql-cli has no
/// train-loop, and it reads what a run leaves (loop_training.json).
/// </summary>
public sealed class LoopAdapterStageTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-loop-stage-" + Guid.NewGuid().ToString("N"));

    public LoopAdapterStageTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (IOException)
        {
        }
    }

    [Fact]
    public void A_Form_Left_At_Its_Defaults_Gives_Only_The_Required_Options()
    {
        var form = new LoopAdapterSettings { Container = "models/base", Name = "loop-a", DataFiles = ["data/a.jsonl"] };
        Assert.Equal(["models/base", "--name", "loop-a", "--data", "data/a.jsonl"], LoopAdapterCommand.Arguments(form));
        Assert.Equal("amql-cli train-loop models/base --name loop-a --data data/a.jsonl",
            LoopAdapterCommand.CommandLine(LoopAdapterCommand.Arguments(form)));
        Assert.Empty(LoopAdapterCommand.Problems(form));
    }

    [Fact]
    public void Every_Option_Of_The_Contract_Is_Written_As_The_Contract_Names_It()
    {
        var form = new LoopAdapterSettings
        {
            Container = @"D:\models\my base", Name = "loop.b_2", DataFiles = ["a.jsonl", " ", "more"], HeldOut = "held.jsonl", HeldOutRows = 32,
            LoopStart = 12, LoopEnd = 28, EntryRank = 128, MixerRank = 64, Mixers = "15, 19 ,23,27", Slots = 7, Passes = "2, 3",
            Steps = 180, LearningRate = 3e-5, Warmup = 15, MinLearningRate = 0.1, SequenceTokens = 2048, Accumulate = 4,
            KlWeight = 0.2, StopWeight = 0.15, TopK = 128, Focal = 0.5, StopTokens = "1, 2", EvalEvery = 25, AbortStep = 75, AbortGain = 0.01,
            Out = "out/loop", RunDirectory = "runs/r1", Seed = 3, GpuMemory = 28, Cpu = true, Check = true,
        };
        string[] expected =
        [
            @"D:\models\my base", "--name", "loop.b_2", "--data", "a.jsonl", "--data", "more", "--holdout", "held.jsonl", "--holdout-rows", "32",
            "--loop-start", "12", "--loop-end", "28", "--entry-rank", "128", "--mixer-rank", "64", "--mixers", "15,19,23,27", "--slots", "7",
            "--passes", "2,3", "--steps", "180", "--lr", "3e-5", "--warmup", "15", "--min-lr", "0.1", "--seq", "2048", "--accumulate", "4",
            "--kl", "0.2", "--stop", "0.15", "--top-k", "128", "--focal", "0.5", "--stop-tokens", "1,2", "--eval-every", "25",
            "--abort-step", "75", "--abort-gain", "0.01", "--out", "out/loop", "--run", "runs/r1", "--seed", "3", "--gpu-memory", "28", "--cpu", "--check",
        ];
        Assert.Equal(expected, LoopAdapterCommand.Arguments(form));
        Assert.StartsWith("amql-cli train-loop \"D:\\models\\my base\" --name loop.b_2 ", LoopAdapterCommand.CommandLine(LoopAdapterCommand.Arguments(form)));
        Assert.Empty(LoopAdapterCommand.Problems(form));
        Assert.Equal(expected.Append("--resume"), LoopAdapterCommand.Resume(form, "runs/r1"));
    }

    /// <summary>Every option the command builds is one the contract's table lists, so the two cannot drift apart
    /// without this failing.</summary>
    [Fact]
    public void The_Options_Built_Are_The_Contract_Tables_Rows()
    {
        string doc = File.ReadAllText(Path.Combine(RepoRoot(), "docs", "loop-adapter-training.md"));
        int start = doc.IndexOf("## The command line (contract for phase B)", StringComparison.Ordinal);
        Assert.True(start >= 0, "the contract section is missing from docs/loop-adapter-training.md");
        int end = doc.IndexOf("\n## ", start + 4, StringComparison.Ordinal);
        string section = doc[start..(end < 0 ? doc.Length : end)];
        var listed = System.Text.RegularExpressions.Regex.Matches(section, @"^\| `(--[a-z-]+)", System.Text.RegularExpressions.RegexOptions.Multiline)
            .Select(m => m.Groups[1].Value).ToHashSet(StringComparer.Ordinal);
        var form = new LoopAdapterSettings
        {
            Container = "c", Name = "n", DataFiles = ["d"], HeldOut = "h", HeldOutRows = 1, LoopStart = 1, LoopEnd = 2, EntryRank = 1, MixerRank = 1,
            Mixers = "1", Slots = 1, Passes = "2", Steps = 1, LearningRate = 1, Warmup = 1, MinLearningRate = 0.1, SequenceTokens = 1, Accumulate = 1,
            KlWeight = 0, StopWeight = 0, TopK = 1, Focal = 0, StopTokens = "1", EvalEvery = 1, AbortStep = 0, AbortGain = 0, Out = "o", RunDirectory = "r",
            Seed = 1, GpuMemory = 1, Cpu = true, Check = true,
        };
        var built = LoopAdapterCommand.Resume(form, "r").Where(a => a.StartsWith("--", StringComparison.Ordinal)).ToHashSet(StringComparer.Ordinal);
        Assert.Equal(listed.Order(), built.Order());
        Assert.Contains("amql-cli train-loop <container> --name <name> --data <path> [options]", section);
        Assert.Equal("train-loop", LoopAdapterCommand.Command);
    }

    [Theory]
    [InlineData("", "n", "d", "choose the model container.")]
    [InlineData("c", "", "d", "give the adapter a name.")]
    [InlineData("c", "a/b", "d", "the adapter's name takes letters")]
    [InlineData("c", "..", "d", "the adapter's name takes letters")]
    [InlineData("c", "n", "", "add training data")]
    public void A_Form_Missing_What_The_Command_Needs_Says_So(string container, string name, string data, string problem)
    {
        var form = new LoopAdapterSettings { Container = container, Name = name, DataFiles = data.Length > 0 ? [data] : [] };
        Assert.Contains(LoopAdapterCommand.Problems(form), p => p.StartsWith(problem, StringComparison.Ordinal));
    }

    [Fact]
    public void The_Bridges_Shape_Is_Checked_Before_A_Model_Is_Loaded()
    {
        LoopAdapterSettings Form() => new() { Container = "c", Name = "n", DataFiles = ["d"] };
        var f = Form();
        f.LoopStart = 20;
        f.LoopEnd = 12;
        Assert.Contains(LoopAdapterCommand.Problems(f), p => p.Contains("end layer", StringComparison.Ordinal));
        f = Form();
        (f.LoopStart, f.LoopEnd, f.Mixers) = (12, 28, "15,28");
        Assert.Contains(LoopAdapterCommand.Problems(f), p => p.Contains("mixer layer 28 is outside", StringComparison.Ordinal));
        f = Form();
        f.Mixers = "15,15";
        Assert.Contains(LoopAdapterCommand.Problems(f), p => p.Contains("named twice", StringComparison.Ordinal));
        f = Form();
        f.Mixers = "none";
        Assert.Empty(LoopAdapterCommand.Problems(f));
        f = Form();
        f.Passes = "1,3";
        Assert.Contains(LoopAdapterCommand.Problems(f), p => p.Contains("each pass count is 2 to 8", StringComparison.Ordinal));
        f.Slots = 1;
        f.Passes = "3";
        Assert.Contains(LoopAdapterCommand.Problems(f), p => p.Contains("2 to 2", StringComparison.Ordinal));
        f = Form();
        f.StopTokens = "a";
        Assert.Contains(LoopAdapterCommand.Problems(f), p => p.Contains("token ids", StringComparison.Ordinal));
    }

    [Fact]
    public void The_Stage_Is_Off_When_Added_And_Starts_Once_Its_Form_Is_Whole()
    {
        var doc = new PipelineDocument { Name = "p", Folder = PipelineStore.NewFolder(_dir, "p") };
        var stage = doc.Add(PipelineStageKind.LoopAdapter);
        Assert.False(stage.Enabled);
        Assert.Equal("Train loop adapter", stage.Title);
        Assert.NotNull(stage.LoopAdapter);
        Assert.Equal(1, new object?[] { stage.Train, stage.Tokenizer, stage.Classify, stage.Validate, stage.Drafter, stage.LoopAdapter }.Count(o => o is not null));
        // amql-cli has train-loop: an empty form is refused with its problems, a whole one is not.
        Assert.True(LoopAdapterCommand.Available);
        Assert.Contains("choose the model container.", LoopAdapterCommand.Refusal(stage.LoopAdapter!.Form), StringComparison.Ordinal);
        stage.LoopAdapter.Form = new LoopAdapterSettings { Container = "c", Name = "n", DataFiles = ["d"] };
        Assert.Null(LoopAdapterCommand.Refusal(stage.LoopAdapter.Form));
        // Being off, Run all passes it by.
        Assert.Null(PipelinePlan.Next(doc));
    }

    [Fact]
    public void The_Stage_Takes_An_Earlier_Stages_Model_And_Data_And_Runs_In_Its_Own_Folder()
    {
        var doc = new PipelineDocument { Name = "p", Folder = PipelineStore.NewFolder(_dir, "p") };
        var train = doc.Add(PipelineStageKind.Train);
        var classify = doc.Add(PipelineStageKind.Classify);
        var loop = doc.Add(PipelineStageKind.LoopAdapter);
        loop.ModelFrom = train.Id;
        loop.DataFrom = classify.Id;
        train.Runs.Add(new PipelineStageRun { Status = PipelineStageStatus.Completed, OutputModel = "models/tuned" });
        classify.Runs.Add(new PipelineStageRun { Status = PipelineStageStatus.Completed, OutputData = ["c/train-0.jsonl", "c/train-1.jsonl"] });
        Assert.True(PipelinePlan.TakesModel(PipelineStageKind.LoopAdapter));
        Assert.True(PipelinePlan.TakesData(PipelineStageKind.LoopAdapter));
        Assert.Empty(PipelinePlan.Blockers(doc, loop));
        PipelinePlan.ApplyInputs(doc, loop);
        var form = loop.LoopAdapter!.Form;
        Assert.Equal("models/tuned", form.Container);
        Assert.Equal(["c/train-0.jsonl", "c/train-1.jsonl"], form.DataFiles);
        string run = PipelinePlan.PrepareRun(doc, loop, new DateTime(2026, 12, 29, 10, 0, 0));
        Assert.Equal(PipelineStore.StageFolder(doc, loop), Path.GetDirectoryName(run));
        Assert.Equal(run, PipelinePlan.FormRunDirectory(loop));
        Assert.False(PipelinePlan.HandsOver(doc, loop));
        Assert.Equal(["--run", run], LoopAdapterCommand.Arguments(form).SkipWhile(a => a != "--run").Take(2));
    }

    [Fact]
    public void The_Stage_Is_Kept_In_Pipeline_Json()
    {
        var doc = new PipelineDocument { Name = "p", Folder = PipelineStore.NewFolder(_dir, "p") };
        var stage = doc.Add(PipelineStageKind.LoopAdapter);
        stage.LoopAdapter!.Form = new LoopAdapterSettings { Container = "c", Name = "n", DataFiles = ["d"], Passes = "2,3", LoopStart = 12, AbortGain = 0.02 };
        string json = PipelineStore.Serialize(doc);
        Assert.Contains("\"loopAdapter\"", json);
        var back = PipelineStore.Parse(json, doc.Folder).Stages.Single();
        Assert.Equal(PipelineStageKind.LoopAdapter, back.Kind);
        Assert.False(back.Enabled);
        Assert.Equal(LoopAdapterCommand.Arguments(stage.LoopAdapter.Form), LoopAdapterCommand.Arguments(back.LoopAdapter!.Form));
    }

    [Fact]
    public void A_Runs_Status_File_Reads_As_The_Stages_State()
    {
        var form = new LoopAdapterSettings { Container = "models/base", Name = "n" };
        Assert.Equal(PipelineStageStatus.NotStarted, PipelineReadings.LoopAdapter(LoopAdapterRuns.Read(_dir), form).Status);

        File.WriteAllText(Path.Combine(_dir, LoopAdapterRuns.FileName),
            """{ "state": "running", "step": 50, "steps": 180, "heldOut": [ { "step": 25, "nll1": 2.5, "nll2": 2.45, "nll3": 2.44 }, { "step": 50, "nll1": 2.31, "nll2": 2.27, "nll3": 2.26 } ] }""");
        var running = PipelineReadings.LoopAdapter(LoopAdapterRuns.Read(_dir), form);
        Assert.Equal(PipelineStageStatus.Running, running.Status);
        Assert.Equal("Step 50 of 180", running.Summary);
        Assert.Contains(running.Stats, s => s is { Name: "Gain at 2 passes", Value: "0.0400 nats a token" });
        Assert.Null(running.OutputModel);

        File.WriteAllText(Path.Combine(_dir, LoopAdapterRuns.FileName),
            """{ "state": "finished", "step": 180, "steps": 180, "heldOut": [], "adapter": "models/base/adapters/loops/n" }""");
        var done = PipelineReadings.LoopAdapter(LoopAdapterRuns.Read(_dir), form);
        Assert.Equal(PipelineStageStatus.Completed, done.Status);
        Assert.Equal("models/base", done.OutputModel);
        Assert.Contains(done.Stats, s => s is { Name: "Adapter", Value: "models/base/adapters/loops/n" });

        File.WriteAllText(Path.Combine(_dir, LoopAdapterRuns.FileName),
            """{ "state": "aborted", "step": 75, "steps": 180, "message": "gain 0.004 under 0.01", "heldOut": [] }""");
        var aborted = PipelineReadings.LoopAdapter(LoopAdapterRuns.Read(_dir), form);
        Assert.Equal(PipelineStageStatus.Failed, aborted.Status);
        Assert.Equal("Stopped by the abort rule at step 75", aborted.Summary);
        Assert.Equal("gain 0.004 under 0.01", aborted.Message);
        Assert.Equal(Path.Combine("models/base", "adapters", "loops", "n"), LoopAdapterCommand.AdapterFolder(form));
    }

    private static string RepoRoot()
    {
        for (var d = new DirectoryInfo(AppContext.BaseDirectory); d is not null; d = d.Parent)
        {
            if (File.Exists(Path.Combine(d.FullName, "docs", "loop-adapter-training.md")))
            {
                return d.FullName;
            }
        }
        throw new InvalidOperationException("the repository root was not found above " + AppContext.BaseDirectory);
    }
}
