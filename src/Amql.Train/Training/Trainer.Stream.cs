using System.Diagnostics;
using System.Text.Json;

namespace Amql.Train;

// Streamed training (ParameterStream; docs/training.md, "Streaming"): the step, checkpoints and resume of a model whose
// weights, gradients and optimiser state live in a tiered store.
public sealed partial class Trainer
{
    /// <summary>What a streamed step did: dropped by a pause, skipped (and why), or applied.</summary>
    private readonly record struct StreamOutcome(bool Dropped, string? Skip, double Loss, double Norm, double Lr);

    /// <summary>
    /// One AdamW or Rowan step through the stream: the micro-batches as the resident step runs them (the same pause
    /// rule), the gradient norm in the resident order, the clip, and the update unit by unit (or fused into the last
    /// micro-batch's backward pass when nothing clips).
    /// </summary>
    private StreamOutcome StreamStep(ParameterStream stream, int step, List<TokenBatch> batches, int targets, PauseControl pause,
        DataParallelRun? dp = null)
    {
        double lr = LearningRateAt(step);
        stream.BeginStep(step, batches.Count, lr);
        float weight = 1f / targets;
        _model.ResetPolicyLogRatios();
        double loss = 0;
        for (int m = 0; m < batches.Count; m++)
        {
            var mt = Stopwatch.GetTimestamp();
            loss += _model.Step(batches[m], weight, backward: true);
            if (pause.Requested && m + 1 < batches.Count)
            {
                double perMicro = Stopwatch.GetElapsedTime(mt).TotalSeconds;
                double remaining = perMicro * (batches.Count - m - 1);
                if (remaining > O.PauseGraceSeconds)
                {
                    _log("pause", new { step, note = $"dropped a partial step ({m + 1} of {batches.Count} micro-batches); {remaining:F0} s were left" });
                    stream.DropStep();
                    return new StreamOutcome(true, null, 0, 0, 0);
                }
            }
        }
        if (dp is not null)
        {
            // The replicas' losses and the weights their shares reached; their gradients are added as each weight's is taken.
            loss += dp.CollectStreamed();
        }
        double norm = stream.FinishGradients();
        if (!double.IsFinite(norm) || !double.IsFinite(loss))
        {
            if (stream.FusedAny)
            {
                throw new StreamAbortException($"step {step}: a gradient was not finite (loss {loss}, |g| {norm}) after the fused step had " +
                                               "already updated some units; the run stops at its last checkpoint");
            }
            stream.DropStep();
            return new StreamOutcome(false, $"non-finite loss or gradient (loss {loss}, |g| {norm}); the step is not applied", 0, 0, 0);
        }
        bool clip = false;
        float clipScale = 1f;
        if (O.ClipNorm > 0 && norm > O.ClipNorm)
        {
            (clip, clipScale) = (true, (float)(O.ClipNorm / norm));
        }
        stream.Apply(clip, clipScale);
        _b.Synchronize();
        return new StreamOutcome(false, null, loss, norm, lr);
    }

    /// <summary>A streamed step's traffic, for the log: bytes moved between the tiers and the peaks held.</summary>
    private void LogStream(ParameterStream stream, int step)
    {
        var t = stream.ResetTraffic();
        _log("stream", new
        {
            step,
            sourceRead = t.SourceRead,
            diskRead = t.DiskRead,
            diskWrite = t.DiskWrite,
            hostToDevice = t.HostToDevice,
            deviceToHost = t.DeviceToHost,
            prefetched = t.Prefetched,
            netReceived = t.NetReceived,
            netSent = t.NetSent,
            catchUpSteps = t.CatchUpSteps,
            devicePeak = t.DevicePeak,
            hostPeak = t.HostPeak,
            diskPeak = t.DiskPeak,
            lagging = stream.Lagging,
            fused = stream.FusedAny,
            overcommitted = stream.Overcommitted,
            prefetchFailure = stream.TakePrefetchFailure()?.Message,
        });
    }

    /// <summary>A streamed checkpoint: the store made consistent and named by <c>stream.json</c> (no weight or optimiser
    /// file), with the state beside it; written and renamed into place as a resident one is.</summary>
    private string SaveStreamed(ParameterStream stream)
    {
        string name = $"step-{State.Step:D7}";
        string root = Path.Combine(_outDir, CheckpointDir);
        Directory.CreateDirectory(root);
        string final = Path.Combine(root, name);
        string partial = final + ".partial";
        if (Directory.Exists(partial))
        {
            Durable.DeleteDirectory(partial);
        }
        Directory.CreateDirectory(partial);
        var sw = Stopwatch.StartNew();
        stream.Checkpoint(partial, name);
        File.WriteAllText(Path.Combine(partial, StateFile), JsonSerializer.Serialize(State, Json));
        if (Directory.Exists(final))
        {
            Durable.DeleteDirectory(final);
        }
        Durable.MoveDirectory(partial, final);
        string latestTmp = Path.Combine(_outDir, LatestFile + ".tmp");
        File.WriteAllText(latestTmp, JsonSerializer.Serialize(new { checkpoint = Path.Combine(CheckpointDir, name), step = State.Step }, Json));
        Durable.MoveFile(latestTmp, Path.Combine(_outDir, LatestFile));
        _lastSave = DateTime.UtcNow;
        Prune(root, name);
        stream.Collect(KeptCheckpoints(_outDir));
        _log("checkpoint", new { step = State.Step, path = final, seconds = sw.Elapsed.TotalSeconds, storeBytes = stream.DiskBytes });
        return final;
    }

    /// <summary>The names of a run's complete checkpoints.</summary>
    public static IReadOnlyList<string> KeptCheckpoints(string outDir)
    {
        string root = Path.Combine(outDir, CheckpointDir);
        return Directory.Exists(root)
            ? Directory.GetDirectories(root, "step-*").Where(d => !d.EndsWith(".partial", StringComparison.Ordinal)).Select(Path.GetFileName).ToList()!
            : [];
    }

    /// <summary>Whether a checkpoint was written by streamed training.</summary>
    public static bool IsStreamed(string checkpointDir) => File.Exists(Path.Combine(checkpointDir, ParameterStream.ManifestFile));
}
