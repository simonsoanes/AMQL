using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

/// <summary>
/// The weights a server serves a model from, for a training run in the server's own process (docs/remote-training.md,
/// "Training the loaded model"): the run reads them from the open container and store instead of opening the files
/// again, and starts from the patch the model serves over them (its LoRAs, and training applied earlier and not yet
/// saved). Nothing here is disposed by the run: the server keeps serving from them.
/// </summary>
public sealed class ServedTrainSource
{
    /// <summary>The container the model serves from (its weights' newest version).</summary>
    public required Vindex3Container Container { get; init; }

    /// <summary>The operand store over it, as the model's engines read it.</summary>
    public required OperandStore Store { get; init; }
    public string? Fingerprint { get; init; }
    public bool OriginalGeneration { get; init; } = true;
    internal string? NativeCheckpoint { get; set; }
    internal bool SelectedBest => Promotion != "latest" && SelectedStep.HasValue;
    public string Promotion { get; init; } = "latest";
    public double MinimumGain { get; init; }
    public double? MaxValidationLossIncrease { get; init; }
    public double? WorstLossIncrease { get; private set; }
    public string? WorstGroup { get; private set; }

    private void CheckRetention(Amql.Train.TrainState candidate)
    {
        if (MaxValidationLossIncrease is not { } limit) return;
        if (candidate.InitialRetention is not { Step: 0 } baseline || candidate.Retention is not { } current ||
            current.Step != candidate.Step || current.Step <= 0 || current.Corpus != baseline.Corpus ||
            current.Groups.Length == 0 || current.Groups.Length != baseline.Groups.Length)
        {
            Refusal = "Missing or mismatched validation scores for the selected checkpoint.";
            return;
        }
        foreach (var (before, after) in baseline.Groups.Zip(current.Groups))
        {
            double change = after.Loss - before.Loss;
            if (before.Name != after.Name || before.Rows != after.Rows || before.Tokens != after.Tokens ||
                before.Tokens <= 0 || !double.IsFinite(change))
            {
                Refusal = "The validation groups cannot be compared with the starting weights.";
                return;
            }
            if (WorstLossIncrease is null || change > WorstLossIncrease.Value)
            {
                WorstLossIncrease = change;
                WorstGroup = after.Name;
            }
        }
        if (WorstLossIncrease > limit)
            Refusal = $"Validation loss increased by {WorstLossIncrease:G6} nats/token for {WorstGroup}, above {limit:G6}.";
    }
    public string? Refusal { get; private set; }
    public int? SelectedStep { get; private set; }
    public double? Baseline { get; private set; }
    public double? BestScore { get; private set; }
    public double? Gain { get; private set; }
    public int? ExportedTensors { get; internal set; }

    // A refused promotion still exports the completed run's latest checkpoint.
    // No fallback to publishing it when a requested best checkpoint is absent.
    internal string SelectCheckpoint(string dir, string latest, Amql.Train.TrainState state, bool higher)
    {
        if (Promotion == "latest")
        {
            SelectedStep = state.Step;
            CheckRetention(state);
            return latest;
        }
        string best = Path.Combine(dir, "best");
        Baseline = state.InitialEval;
        if (state.BestEval is not { } score || !double.IsFinite(score) || state.BestStep is not > 0)
            Refusal = "No eligible trained checkpoint beat the starting weights on held-out data.";
        else if (!File.Exists(Path.Combine(best, Amql.Train.Trainer.WeightsFile)) ||
                 !File.Exists(Path.Combine(best, Amql.Train.Trainer.StateFile)))
            Refusal = "The best checkpoint is unavailable.";
        else
        {
            var saved = Amql.Train.Trainer.ReadState(best);
            BestScore = score;
            if (saved.Step != state.BestStep || saved.BestEval != score || saved.Model != state.Model ||
                saved.DataHash != state.DataHash || saved.Step > state.Step)
                Refusal = "The best checkpoint does not match this run.";
            else
            {
                if (Baseline is { } initial)
                {
                    double gain = higher ? score - initial : initial - score;
                    if (double.IsFinite(gain)) Gain = gain;
                }
                if (Promotion == "validated" && (Gain is not > 0 || Gain.Value < MinimumGain))
                    Refusal = "The held-out score lacks a baseline or did not improve enough.";
                else
                {
                    SelectedStep = saved.Step;
                    CheckRetention(saved);
                    return best;
                }
            }
        }
        return latest;
    }

    /// <summary>The patch the model serves over the store (null for none): the run starts from these weights, and the
    /// patch it writes is measured from the store, so it holds this one too.</summary>
    public WeightPatch? Start { get; init; }

    /// <summary>Optional read-only rows held by the server for the duration of Run.</summary>
    public Func<OperandRef, int, int, bool, WeightPatchEntry?, GpuEngine.FrozenBuffer?>? Borrow { get; init; }

    /// <summary>Asks the run to pause at its next safe point (the end of a step), saving a checkpoint.</summary>
    public CancellationToken Stop { get; init; }

    /// <summary>The governor of the GPU the model serves from (docs/gpu-governor.md): a run on that GPU stops between
    /// its kernels for as long as it says. Null: the run takes the device as a command-line run does.</summary>
    public Amql.Inference.Scheduling.GpuGovernor? Governor { get; init; }
}

/// <summary><c>amql-cli train</c> run in another program's process (amql-server's training over a loaded model).</summary>
public static class ServedTraining
{
    /// <summary>
    /// Runs <c>amql-cli train &lt;args&gt;</c> over <paramref name="source"/>'s weights, writing what it prints to
    /// <paramref name="output"/> (only this run's lines: the rest of the process prints as before). Answers the exit
    /// code amql-cli would: 0 finished or paused, 2 an error (its message written to the output).
    /// </summary>
    public static int Run(string[] args, ServedTrainSource source, TextWriter output)
    {
        ArgumentNullException.ThrowIfNull(source);
        FlowConsole.Install();
        using var sink = FlowConsole.Route(TextWriter.Synchronized(output));
        return Program.TrainServed(args, source);
    }

    /// <summary>The patch a finished run wrote (<c>&lt;out&gt;/patch.safetensors</c>), or null when it wrote none.</summary>
    public static WeightPatch? FinishedPatch(string outDir, ServedTrainSource? source = null)
    {
        string path = Path.Combine(outDir, "patch.safetensors");
        if (!File.Exists(path)) return null;
        return source?.NativeCheckpoint is { } checkpoint
            ? Amql.Train.Trainer.ServingPatch(path, checkpoint, source.Store)
            : WeightPatch.Load(path);
    }
}

/// <summary>
/// The console of a process that runs several things: what a flow of work routed with <see cref="Route"/> prints goes
/// to its own writer (this async flow and the tasks and parallel loops it starts), everything else to the console as
/// before.
/// </summary>
internal sealed class FlowConsole : TextWriter
{
    private static readonly AsyncLocal<TextWriter?> s_sink = new();
    private static readonly object s_gate = new();
    private static bool s_installed;
    private readonly TextWriter _original;

    private FlowConsole(TextWriter original) => _original = original;

    public override System.Text.Encoding Encoding => _original.Encoding;

    private TextWriter Target => s_sink.Value ?? _original;

    /// <summary>Puts the routing writer in place of the console's output and error, once.</summary>
    public static void Install()
    {
        lock (s_gate)
        {
            if (s_installed)
            {
                return;
            }
            Console.SetOut(new FlowConsole(Console.Out));
            Console.SetError(new FlowConsole(Console.Error));
            s_installed = true;
        }
    }

    /// <summary>Sends this flow's console output to <paramref name="sink"/> until the result is disposed.</summary>
    public static IDisposable Route(TextWriter sink)
    {
        var before = s_sink.Value;
        s_sink.Value = sink;
        return new Undo(() =>
        {
            sink.Flush();
            s_sink.Value = before;
        });
    }

    public override void Write(char value) => Target.Write(value);

    public override void Write(string? value) => Target.Write(value);

    public override void Write(char[] buffer, int index, int count) => Target.Write(buffer, index, count);

    public override void WriteLine(string? value) => Target.WriteLine(value);

    public override void WriteLine() => Target.WriteLine();

    public override void Flush() => Target.Flush();

    private sealed class Undo(Action undo) : IDisposable
    {
        public void Dispose() => undo();
    }
}
