using System.Globalization;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Inference;
using Amql.Merge;
using Amql.Train;
using Amql.Train.Block;
using Amql.Vindex3;

namespace Amql.Server;

/// <summary>
/// A drafter run's device side on the engine a model serves from (docs/block-drafter-generation.md 4.5 and 7). The run
/// holds the model's hot-training place (<see cref="ModelHost.BeginHotTraining"/>: one training on the engine at a
/// time; unloading the model, or its weights changing, ends the run) and does all its device work in that place's
/// guest turns, which wait while requests run (the GPU governor) and take at most the bake share otherwise: the
/// model's greedy replies a few steps a turn, each tapped prefill in one turn, each trainer step in one. The trainer
/// is on its own device backend beside the engine, capped at what the device has free past the headroom and the
/// request's <c>train_memory_gb</c>; online runs can process one anchor at a time.
/// <para>Not run on a GPU yet (2026-12-28): built while the 5090 was in use. CPU tests cover the routes around it,
/// with a device that trains on the CPU from made-up sequences, and the refusals below on a CPU-served model.</para>
/// </summary>
internal static class ServedDrafterDevice
{
    private const string StartMarker = ".drafter-start.json";

    public static BlockRunEnd Run(DrafterRunContext c)
    {
        var request = c.Request;
        var model = c.Registry.Find(request.Model) ?? throw ModelRegistry.NotFound(request.Model);
        ModelHost host;
        lock (model.Sync)
        {
            host = model.State == ModelState.Loaded && model.Host is { } h ? h
                : throw new ApiException(409, $"{request.Model} is not loaded", code: "model_not_loaded");
        }
        if (host.HotTrainingRefusal is { } refusal)
        {
            throw new ApiException(409, $"{request.Model} cannot be read for a drafter while it serves: {refusal}", code: "hot_training_refused");
        }
        var engine = host.Generator!.Batch!.Engine;
        var taps = request.Online ? engine.OnlineTapLayers : engine.BlockTapLayers
            ?? throw new ApiException(409, $"{request.Model} serves no block drafter: the engine taps the layers its drafter reads, and has none to tap " +
                "(serve the model with a block drafter attached)", code: "no_block_drafter");
        if (c.Live.Pause.IsCancellationRequested)
        {
            return BlockRunEnd.Paused;
        }

        // The model's hold: its turns wait for requests; an unload cancels it, which pauses the run.
        using var unload = new CancellationTokenSource();
        using var hot = host.BeginHotTraining(Math.Clamp(c.Settings.DynamicAdapters.BakeShare, 0.01, 1.0), host.WeightsVersion, unload);
        using var pause = CancellationTokenSource.CreateLinkedTokenSource(c.Live.Pause.Token, unload.Token);
        var turn = hot.Lease.Turn;

        // The run's own container: the served one linked, the drafter to start from made in it once.
        c.Live.Phase = "preparing";
        Prepare(c, host.Path, taps);

        // The trainer beside the engine.
        var o = request.Options;
        var gpu = CudaBackend.TryCreate(out string? why) ?? throw new ApiException(409, $"no device backend for the trainer: {why}", code: "no_device");
        using var _g = gpu;
        long free = GpuEngine.DeviceMemoryAvailable() - (long)(o.HeadroomGb * (1L << 30));
        long share = Math.Min(free, (long)(o.TrainMemoryGb * (1L << 30)));
        gpu.CapBytes = Math.Max(0, share);
        using var parts = DrafterJob.OpenTrainer(c.Container, gpu, o, onlineEngine: request.Online ? engine : null);
        var trainer = parts.Trainer;
        // Checked at every start, a resume too: the engine writes taps at its own width into the trainer's buffer,
        // and the served drafter (so the engine's taps) can change after the candidate was made.
        if (request.Online && !parts.Policy.TapLayers.SequenceEqual(taps))
        {
            throw new ApiException(409, $"the drafter to train taps layers {string.Join(", ", parts.Policy.TapLayers)}, the served engine {string.Join(", ", taps)}: " +
                "an online run trains on the served engine's taps", code: "taps_differ");
        }
        if (File.Exists(Path.Combine(c.State, "drafter-state.bin")))
        {
            trainer.LoadState(c.State);
            c.Log($"resumed:    step {trainer.Steps}");
        }
        trainer.PrepareOptimizer();
        if (o.SelectorWeight > 0 && trainer.SelectorTopKPath() is { } topK)
        {
            c.Log($"selector:   top-k on {topK}");
        }
        if (trainer.RowanExempt.Count > 0)
        {
            c.Log($"optimiser:  Rowan, with AdamW for {string.Join(", ", trainer.RowanExempt)} (an all-zero row when the optimiser was prepared)");
        }
        long held = gpu.AllocatedBytes;
        var (fit, anchors) = DrafterJob.Anchors(parts, share - held + parts.Memory.FixedBytes, o);
        var memory = new JsonObject
        {
            ["trainer_held_bytes"] = held,
            ["trainer_plan_fixed_bytes"] = parts.Memory.FixedBytes,
            ["per_anchor_bytes"] = parts.Memory.PerAnchorBytes,
            ["trainer_cap_bytes"] = share,
            ["device_available_bytes"] = free + (long)(o.HeadroomGb * (1L << 30)),
            ["anchors_fit"] = fit,
            [request.Online ? "anchors_per_microbatch" : "anchors_a_step"] = anchors,
            ["stream_limit_bytes"] = request.Online ? 0 : (long)(o.BufferGb * (1L << 30)),
        };
        c.Live.Memory = memory;
        string unit = request.Online ? "microbatch" : "step";
        c.Log($"memory:     trainer holds {held / 1e9:F2} GB of its {share / 1e9:F2} GB share; {fit} anchors per {unit} fit in sequences of {o.MaxPositions}, using up to {anchors}");
        if (anchors < (request.Online ? 1 : 8))
        {
            throw new ApiException(409, $"only {fit} anchors per {unit} fit in what the device has free beside the model ({share / 1e9:F1} GB): lower max_positions, " +
                "raise train_memory_gb, or free device memory", code: "insufficient_device_memory");
        }
        c.Log($"drafter:    {parts.Describe()}");

        if (request.Online)
            return OnlineDrafterRun.Run(c, engine, gpu, parts, turn, anchors, memory, pause.Token);

        // Sequences from the served engine, in turns.
        var source = new BlockTapSource(engine, parts.Policy.Block, (h, rows) => trainer.Predict(h, rows))
        {
            KeepHidden = o.TokenLoss != BlockTokenLoss.CrossEntropy,
            Turn = turn,
            Mode = o.Taps,
        };
        var files = DrafterJob.Files(o.Data, c.Log);
        var prompts = HeldOutPrompts(c, files);
        var prompt = DrafterJob.Prompter(c.Container);
        var stop = DrafterJob.StopTokens(c.Container);
        c.Live.Phase = "held-out";
        List<BlockExample> heldOut;
        try
        {
            heldOut = DrafterJob.HeldOut(source, prompts, prompt, stop, o.MaxTokens, pause.Token);
        }
        catch (OperationCanceledException)
        {
            return c.Live.Stop.IsCancellationRequested ? BlockRunEnd.Stopped : BlockRunEnd.Paused;
        }
        c.Log($"held out:   {heldOut.Count} greedy replies, {heldOut.Sum(e => e.Anchors.Length)} anchors");
        source.AnchorShare = o.AnchorShare;
        // The record order comes from the seed alone, and the cursor kept in each save passes over the records already
        // made, so a resumed run carries on its walk through the data.
        var rng = new Random(o.Seed);
        var counts = new DrafterDataCounts();
        // A paused run carries on; a finished one starts its counts and data over (the server does not extend).
        var progress = DrafterJob.ResumeFrom(BlockRunProgress.Read(c.State), extend: false, o.Tokens, c.Log);
        DrafterJob.CountsFrom(counts, progress);
        var cursor = new BlockProducerCursor();
        var produce = DrafterJob.Producer(c.Container, source, files, o, new HashSet<string>(prompts, StringComparer.Ordinal), rng, counts, gpu.Trim, pause.Token, cursor);
        var stream = new BlockStream((long)(o.BufferGb * (1L << 30)), source.TapWidth);
        var run = new BlockDrafterRun(trainer, stream, produce, heldOut, DrafterJob.RunOptions(o, anchors), c.Dir, c.Log) { DeviceTurn = turn, Cursor = cursor };
        if (progress is not null)
        {
            run.Restore(progress);
        }
        c.Live.Stream = stream;
        c.Live.Run = run;
        c.Live.Phase = "running";
        var end = run.Run(rng, pause.Token, c.Live.Stop.Token);
        File.WriteAllText(Path.Combine(c.Dir, DrafterRunRoutes.StatusFile), new JsonObject { ["memory"] = memory }.ToJsonString());
        c.Log($"data:       {counts.GroupsRead()} row groups read, {counts.Skipped:N0} records left out");
        return end;
    }

    /// <summary>The run's container, made once: the served container linked (<see cref="LinkedCopy"/>), then the
    /// drafter it starts from (an MTP conversion or a fresh one tapping the layers the served drafter taps, or the
    /// served drafter as it is). Refused when its taps are not the engine's.</summary>
    private static void Prepare(DrafterRunContext c, string served, IReadOnlyList<int> taps)
    {
        string dir = c.Container;
        if (File.Exists(Path.Combine(dir, StartMarker)))
        {
            return;
        }
        if (Directory.Exists(dir))
        {
            Directory.Delete(dir, recursive: true);   // a start broken off
        }
        var (linked, copied) = LinkedCopy.Copy(served, dir);
        c.Log($"container:  {served} linked ({linked / 1e9:F1} GB linked, {copied / 1e6:F1} MB copied)");
        var targets = taps.Select(t => t - 1).ToList();
        var r = c.Request;
        string note = r.Start switch
        {
            "mtp" => string.Join("; ", Attach.BlockDrafterFromMtp(dir, new BlockFromMtpOptions
            {
                Layers = r.Layers, Window = r.Window, TargetLayers = targets, SelectorRank = r.SelectorRank,
            }).Notes),
            "plain" => string.Join("; ", Attach.BlockDrafterPlain(dir, new BlockPlainOptions
            {
                Layers = r.Layers, Window = r.Window, TargetLayers = targets, SelectorRank = r.SelectorRank, Seed = r.Options.Seed,
            }).Notes),
            _ => "the served drafter as it is",
        };
        using (var container = Vindex3Container.Open(dir))
        {
            var policy = container.Graph?.Components.FirstOrDefault(x => x.BlockDraft is not null)?.BlockDraft
                ?? throw new ApiException(409, "the run's container has no block drafter after its start", code: "no_block_drafter");
            if (!policy.TapLayers.SequenceEqual(taps))
            {
                throw new ApiException(409, $"the drafter to train taps layers {string.Join(", ", policy.TapLayers)}, the served engine {string.Join(", ", taps)}: " +
                    "a run trains on the served engine's taps", code: "taps_differ");
            }
        }
        File.WriteAllText(Path.Combine(dir, StartMarker), new JsonObject
        {
            ["start"] = r.Start, ["from"] = served, ["note"] = note, ["at"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
        }.ToJsonString());
        c.Log($"start:      {r.Start}: {note}");
    }

    /// <summary>The held-out prompts, kept in the run folder so a resume and a measure use the same: the request's
    /// file, else the first user turns of the data.</summary>
    internal static List<string> HeldOutPrompts(DrafterRunContext c, IReadOnlyList<string> files)
    {
        string kept = Path.Combine(c.Dir, DrafterRunRoutes.HeldOutFile);
        if (!File.Exists(kept))
        {
            var prompts = c.Request.HeldOut is { } file
                ? File.ReadLines(file).Where(l => l.Length > 0).Select(l => l.Replace("\\n", "\n")).Take(c.Request.Options.Held).ToList()
                : DrafterJob.PromptsFromData(files, c.Request.Options.Skips, c.Request.Options.Held, c.Request.Options.Seed);
            File.WriteAllLines(kept, prompts.Select(p => p.Replace("\n", "\\n")));
        }
        return File.ReadLines(kept).Where(l => l.Length > 0).Select(l => l.Replace("\\n", "\n")).ToList();
    }

    /// <summary>
    /// The measure: a child <c>amql-cli drafter measure</c> over the run's container, which first writes the trained
    /// weights into it, then loads it (a second copy of the model, beside the one served: on a device without room for
    /// it the measure is refused), and the served container after it for the drafter in service. It runs as the
    /// training runs' children do (below-normal priority, one run at a time); it does not wait for requests.
    /// </summary>
    public static void LaunchMeasure(TrainingRoutes.RunSupervisor runs, string key, DrafterRunContext c)
    {
        var run = DrafterRunRoutes.ReadObject(Path.Combine(c.Dir, DrafterRunRoutes.RunFile))!;
        string served = (string)run["served_path"]!;
        long free = GpuEngine.DeviceMemoryAvailable() - (long)(c.Request.Options.HeadroomGb * (1L << 30));
        long weights = Directory.EnumerateFiles(Path.Combine(served, "segments")).Sum(f => new FileInfo(f).Length);
        if (free < Math.Min(weights / 2, 16L << 30))
        {
            throw new ApiException(409, $"the device has {free / 1e9:F1} GB free beside the served model; a measure loads a second copy " +
                $"({weights / 1e9:F1} GB of weights, part of it may stay in host memory): measure when the device has room", code: "insufficient_device_memory");
        }
        // Only an explicit measure needs a prompt file. No generated answers are persisted.
        if (c.Request.Online)
        {
            string path = Path.Combine(c.Dir, DrafterRunRoutes.HeldOutFile);
            if (!File.Exists(path))
            {
                string[] tasks = ["Explain", "Compare trade-offs in", "Give a worked example of", "List common mistakes in"];
                string[] subjects = ["sorting data", "estimating travel times", "designing a garden", "testing software",
                    "reducing energy use", "learning a language", "organising a library", "planning a meal"];
                File.WriteAllLines(path, (from task in tasks from subject in subjects select $"{task} {subject}.").Take(c.Request.Options.Held));
            }
        }
        var args = new List<string>
        {
            "--gpu-memory", (free / (double)(1L << 30)).ToString("F1", CultureInfo.InvariantCulture),
            "drafter", "measure", c.Container, "--write", "--state", c.State,
            "--held-out", Path.Combine(c.Dir, DrafterRunRoutes.HeldOutFile), "--out", Path.Combine(c.Dir, DrafterRunRoutes.MeasureFile),
            "--served", served, "--held", c.Request.Options.Held.ToString(CultureInfo.InvariantCulture),
            "--max-tokens", c.Request.Options.MaxTokens.ToString(CultureInfo.InvariantCulture),
            "--max-positions", c.Request.Options.MaxPositions.ToString(CultureInfo.InvariantCulture),
        };
        runs.Start(key, c.Dir, c.Request.Model, args, null, null);
    }
}
