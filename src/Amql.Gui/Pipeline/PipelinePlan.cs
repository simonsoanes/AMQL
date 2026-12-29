using System.Globalization;
using System.IO;
using Amql.Classify;
using Amql.Gui.Classify;
using Amql.Gui.Services;
using Amql.Gui.Tokenizing;
using Amql.Gui.Training;

namespace Amql.Gui.Pipeline;

/// <summary>
/// The pipeline's rules without any process: which stage is next, what an earlier stage gives a later one, the folder a
/// stage's next run goes in, and how a run folder reads as a stage's state and results. The runner (PipelineRunner)
/// starts and follows the runs; this says what they mean.
/// </summary>
public static class PipelinePlan
{
    /// <summary>The first stage that is on and not completed; null when every stage that is on is done.</summary>
    public static PipelineStage? Next(PipelineDocument doc) =>
        doc.Stages.FirstOrDefault(s => s.Enabled && !s.Completed);

    /// <summary>The stages before <paramref name="stage"/> it can take a model from (those that leave one).</summary>
    public static IEnumerable<PipelineStage> ModelSources(PipelineDocument doc, PipelineStage stage) =>
        doc.Stages.TakeWhile(s => s != stage).Where(s => s.Kind is PipelineStageKind.Tokenizer or PipelineStageKind.Train);

    /// <summary>The stages before <paramref name="stage"/> it can take data from (classify stages).</summary>
    public static IEnumerable<PipelineStage> DataSources(PipelineDocument doc, PipelineStage stage) =>
        doc.Stages.TakeWhile(s => s != stage).Where(s => s.Kind == PipelineStageKind.Classify);

    /// <summary>A stage takes a model (every kind but classify) and data (every kind but a drafter, whose data is a
    /// Hugging Face dataset or files already in its server's training folder).</summary>
    public static bool TakesModel(PipelineStageKind kind) => kind != PipelineStageKind.Classify;

    public static bool TakesData(PipelineStageKind kind) => kind != PipelineStageKind.Drafter;

    // ── a pipeline handed to a server ───────────────────────────────────────

    /// <summary>Whether the stage goes to the pipeline's server rather than being started by Studio: a training stage that
    /// runs on a remote server (not over a model it has loaded), or a drafter stage, in a pipeline orchestrated from a
    /// server. Every other stage runs from Studio, as when Studio orchestrates.</summary>
    public static bool HandsOver(PipelineDocument doc, PipelineStage stage) =>
        PipelineOrchestrators.IsServer(doc.Orchestrator) && (stage.Kind == PipelineStageKind.Train && stage.Train is { } t
        && !t.Form.IsLocal && !t.Form.TrainLoaded || stage.Kind == PipelineStageKind.Drafter);

    /// <summary>
    /// The stages handed to the server together, from <paramref name="first"/>: with Run all, it and the stages on after
    /// it that are handed over too, up to the first that is not (or that takes data from one of them, or a model from one
    /// that leaves none); else <paramref name="first"/> alone. Completed stages are passed by, as Run all passes them.
    /// </summary>
    public static List<PipelineStage> HandOverSeries(PipelineDocument doc, PipelineStage first, bool runAll)
    {
        var series = new List<PipelineStage> { first };
        if (!runAll)
        {
            return series;
        }
        foreach (var s in doc.Stages.SkipWhile(s => s != first).Skip(1))
        {
            if (!s.Enabled || s.Completed)
            {
                continue;
            }
            if (!HandsOver(doc, s) || series.Any(x => x.Id == s.DataFrom)
                || series.FirstOrDefault(x => x.Id == s.ModelFrom) is { } source && PlannedModel(source) is null)
            {
                break;
            }
            series.Add(s);
        }
        return series;
    }

    /// <summary>The model a training stage will leave once its run finishes: the new model its form names, the container
    /// it trains (updated), or null when it keeps only its patch.</summary>
    public static string? PlannedModel(PipelineStage stage) => stage.Train?.Form is not { } form ? null : form.Result switch
    {
        TrainingResult.NewModel => form.NewModel.Trim() is { Length: > 0 } n ? n : null,
        TrainingResult.PatchOnly => null,
        _ => form.Container.Trim() is { Length: > 0 } c ? c : null,
    };

    /// <summary>
    /// What a run's folder or session says, checked against what only the pipeline knows: a run handed to a server's
    /// pipeline that its server did not put into the store (it failed to, or stopped following it) is not done, however
    /// it finished; a stage already completed keeps that when its folder can no longer be read.
    /// </summary>
    public static PipelineReading Settle(PipelineStageRun run, PipelineReading reading, PipelineStageKind kind = PipelineStageKind.Train)
    {
        if (kind == PipelineStageKind.Drafter && run.Orchestrated is not null && !run.Baked && reading.Status == PipelineStageStatus.Completed)
        {
            // A drafter step has nothing to bake: the server marks it done once it has measured (and promoted, when
            // asked). Until then it is still going there.
            return reading with
            {
                Status = PipelineStageStatus.Running, OutputModel = null,
                Message = $"Trained; the pipeline's server ({run.Orchestrated}) has not yet marked the stage done (it measures it, and promotes only when the stage says so).",
            };
        }
        if (run.Orchestrated is not null && !run.Baked && reading.Status == PipelineStageStatus.Completed)
        {
            return reading with
            {
                Status = PipelineStageStatus.Failed, OutputModel = null,
                Message = $"It finished on its server, but the pipeline's server ({run.Orchestrated}) did not put its result into the store. " +
                          "Put it there from the Train page (Put in the model), or run the stage again.",
            };
        }
        if (run.Status == PipelineStageStatus.Completed && reading.Status == PipelineStageStatus.NotStarted)
        {
            return reading with { Status = PipelineStageStatus.Completed, Summary = run.Summary, Stats = run.Stats, OutputModel = run.OutputModel,
                Message = "Its run folder cannot be read now; it is shown as it was last seen." };
        }
        return reading;
    }

    /// <summary>A step of the pipeline's server read as its stage's run.</summary>
    public static PipelineReading ServerStep(ServerPipelineStep step, PipelineStageRun run, string orchestrator)
    {
        if (step.Kind == "drafter")
        {
            return DrafterStep(step, run, orchestrator);
        }
        var status = step.State switch
        {
            "starting" or "running" or "baking" or "measuring" or "promoting" => PipelineStageStatus.Running,
            "done" => PipelineStageStatus.Completed,
            "paused" => PipelineStageStatus.Paused,
            "failed" or "stopped" or "interrupted" => PipelineStageStatus.Failed,
            _ => PipelineStageStatus.NotStarted,      // waiting its turn
        };
        var stats = run.Stats.Where(s => s.Name != "Steps").ToList();
        if (step.TotalSteps > 0)
        {
            stats.Insert(0, new("Steps", $"{step.Step:N0} of {step.TotalSteps:N0}"));
        }
        string message = step.State switch
        {
            "waiting" => $"Waits its turn in the pipeline on {orchestrator}.",
            "starting" => $"{orchestrator} is starting it.",
            "baking" => step.Message ?? $"{orchestrator} is putting its result into the store.",
            "interrupted" => step.Message ?? $"{orchestrator} stopped while it ran: continue to hand it over again.",
            _ => step.Message ?? "",
        };
        string summary = step.State switch
        {
            "done" => "Finished" + (step.Model is { Length: > 0 } m ? $" · into {m}" : ""),
            "waiting" => "Handed over",
            { Length: > 0 } state => char.ToUpperInvariant(state[0]) + state[1..],
            _ => "Handed over",
        };
        return new PipelineReading(status, summary, stats)
        {
            Message = message.Length > 0 ? message : null,
            OutputModel = status == PipelineStageStatus.Completed ? step.Model ?? run.OutputModel : null,
        };
    }

    /// <summary>A drafter step of the pipeline's server read as its stage's run: its figures from the run's last status,
    /// the step's own words (a gate refusal is done, with the failing figures named). It leaves no model for later stages.</summary>
    private static PipelineReading DrafterStep(ServerPipelineStep step, PipelineStageRun run, string orchestrator)
    {
        var status = step.State switch
        {
            "starting" or "running" or "measuring" or "promoting" => PipelineStageStatus.Running,
            "done" => PipelineStageStatus.Completed,
            "paused" => PipelineStageStatus.Paused,
            "failed" or "stopped" or "interrupted" => PipelineStageStatus.Failed,
            _ => PipelineStageStatus.NotStarted,
        };
        var info = step.Drafter is { } d ? DrafterRunInfo.From(d) : null;
        var stats = info is null ? run.Stats.ToList() : PipelineReadings.DrafterStats(info);
        string message = step.State switch
        {
            "waiting" => $"Waits its turn in the pipeline on {orchestrator}.",
            "starting" => $"{orchestrator} is starting it.",
            "interrupted" => step.Message ?? $"{orchestrator} stopped while it ran: continue to hand it over again.",
            _ => step.Message ?? "",
        };
        if (status == PipelineStageStatus.Completed && info?.Promotion is not { Promoted: true })
        {
            message = (message.Length > 0 ? message + " " : "") + DrafterFlow.WhereItIs(step.Run, run.Server ?? orchestrator, info?.Folder);
        }
        string summary = step.State switch
        {
            "done" when info?.Promotion is { Promoted: true } => "Promoted" + (step.Model is { Length: > 0 } m ? $" · {m}" : ""),
            "done" when info?.State == "rejected" => "Measured · the gate refused it",
            "done" => "Measured · the gate passed",
            "waiting" => "Handed over",
            { Length: > 0 } state => char.ToUpperInvariant(state[0]) + state[1..],
            _ => "Handed over",
        };
        return new PipelineReading(status, summary, stats) { Message = message.Length > 0 ? message : null };
    }

    /// <summary>A pipeline name a server takes (letters, digits, '.', '_', '-'; 64 at most), unique per hand-over.</summary>
    public static string ServerPipelineName(PipelineDocument doc, DateTime now)
    {
        var name = new string(doc.Name.Select(c => char.IsAsciiLetterOrDigit(c) || c is '_' or '-' ? char.ToLowerInvariant(c) : '-').ToArray()).Trim('-');
        name = name.Length == 0 ? "pipeline" : name.Length > 40 ? name[..40].TrimEnd('-') : name;
        return $"{name}-{now:yyyyMMdd-HHmmss}";
    }

    /// <summary>What stops <paramref name="stage"/> from starting now, in words: an earlier stage it uses that is not
    /// done or left nothing. Empty when it can start (its own form's problems are the page's to say).</summary>
    /// <param name="before">Stages handed over in the same series ahead of this one: what they will leave counts as there.</param>
    public static List<string> Blockers(PipelineDocument doc, PipelineStage stage, IReadOnlyCollection<PipelineStage>? before = null)
    {
        var problems = new List<string>();
        void Need(string from, string what)
        {
            if (from.Length == 0)
            {
                return;
            }
            if (doc.Find(from) is not { } source)
            {
                problems.Add($"{stage.Title} takes its {what} from a stage that is no longer in the pipeline: choose again.");
            }
            else if (before?.Contains(source) == true)
            {
                if (what == "model" && PlannedModel(source) is null)
                {
                    problems.Add($"{source.Title} keeps only its patch, so it leaves no model for {stage.Title}.");
                }
            }
            else if (!source.Completed)
            {
                problems.Add($"{stage.Title} takes its {what} from {source.Title}, which has not completed.");
            }
            else if (what == "model" && source.Latest?.OutputModel is not { Length: > 0 })
            {
                problems.Add($"{source.Title} left no model for {stage.Title} (a training run that keeps only its patch leaves none).");
            }
            else if (what == "data" && source.Latest?.OutputData is not { Count: > 0 })
            {
                problems.Add($"{source.Title} left no data to train on: its rules mark no output to train on, or no block was written.");
            }
        }
        Need(stage.ModelFrom, "model");
        if (TakesData(stage.Kind))
        {
            Need(stage.DataFrom, "data");
        }
        return problems;
    }

    /// <summary>Puts what earlier stages left into the stage's form: the model and the data files. Nothing changes for
    /// an input that is not set or not ready (<see cref="Blockers"/> says so).</summary>
    public static void ApplyInputs(PipelineDocument doc, PipelineStage stage)
    {
        stage.EnsureSettings();
        if (stage.ModelFrom.Length > 0 && doc.Find(stage.ModelFrom)?.Latest?.OutputModel is { Length: > 0 } model)
        {
            switch (stage.Kind)
            {
                case PipelineStageKind.Train:
                    stage.Train!.Form.Container = model;
                    break;
                case PipelineStageKind.Tokenizer:
                    stage.Tokenizer!.Form.Container = model;
                    break;
                case PipelineStageKind.Validate when !stage.Validate!.Form.IsLocal:
                    stage.Validate.Form.RemoteContainer = RemoteTraining.ContainerName(model);     // a server scores its store's container
                    break;
                case PipelineStageKind.Validate:
                    stage.Validate.Form.Container = model;
                    break;
                case PipelineStageKind.Drafter:
                    stage.Drafter!.Form.Model = RemoteTraining.ContainerName(model);      // the id the server serves it as
                    break;
                case PipelineStageKind.LoopAdapter:
                    stage.LoopAdapter!.Form.Container = model;
                    break;
            }
        }
        if (stage.DataFrom.Length > 0 && TakesData(stage.Kind) && doc.Find(stage.DataFrom)?.Latest?.OutputData is { Count: > 0 } data)
        {
            switch (stage.Kind)
            {
                case PipelineStageKind.Train:
                    stage.Train!.Form.DataFiles = data.ToList();
                    break;
                case PipelineStageKind.Tokenizer:
                    stage.Tokenizer!.Form.DataFiles = data.ToList();
                    break;
                case PipelineStageKind.Validate:
                    stage.Validate!.Form.DataFiles = data.ToList();
                    break;
                case PipelineStageKind.Classify:
                    stage.Classify!.DataFiles = data.ToList();
                    break;
                case PipelineStageKind.LoopAdapter:
                    stage.LoopAdapter!.Form.DataFiles = data.ToList();
                    break;
            }
        }
    }

    /// <summary>
    /// Points the stage's form at a new run folder inside the stage's folder (<c>&lt;pipeline&gt;/stages/&lt;id&gt;/&lt;name&gt;</c>):
    /// the name the form gives when that folder is still free, else a fresh one. Every kind's runs folder is the stage's,
    /// so its page lists the stage's runs. Returns the folder.
    /// </summary>
    public static string PrepareRun(PipelineDocument doc, PipelineStage stage, DateTime now)
    {
        stage.EnsureSettings();
        string folder = PipelineStore.StageFolder(doc, stage);
        // The stage's id in the name: a server's runs share one namespace, and two stages prepared in the same second
        // (a series handed over together) must not send their data to the same run there.
        string stem = stage.Kind.ToString().ToLowerInvariant() + "-" + stage.Id + "-" + now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture);
        string Fresh(string current)
        {
            string name = current.Length > 0 ? Path.GetFileName(current.TrimEnd('/', '\\')) : "";
            if (name.Length == 0 || !string.Equals(Path.GetDirectoryName(Path.GetFullPath(current)), Path.GetFullPath(folder), StringComparison.OrdinalIgnoreCase)
                || Directory.Exists(Path.Combine(folder, name)))
            {
                name = TrainingRuns.Free(folder, stem);
            }
            return Path.Combine(folder, name);
        }
        switch (stage.Kind)
        {
            case PipelineStageKind.Train:
                stage.Train!.RunsFolder = folder;
                return stage.Train.Form.RunDirectory = Fresh(stage.Train.Form.RunDirectory);
            case PipelineStageKind.Tokenizer:
                return stage.Tokenizer!.Form.RunDirectory = Fresh(stage.Tokenizer.Form.RunDirectory);
            case PipelineStageKind.Validate:
                stage.Validate!.Folder = folder;
                return stage.Validate.Form.OutDirectory = Fresh(stage.Validate.Form.OutDirectory);
            case PipelineStageKind.Drafter:
                stage.Drafter!.Folder = folder;
                return stage.Drafter.Form.RunDirectory = Fresh(stage.Drafter.Form.RunDirectory);
            case PipelineStageKind.LoopAdapter:
                return stage.LoopAdapter!.Form.RunDirectory = Fresh(stage.LoopAdapter.Form.RunDirectory);
            default:
                stage.Classify!.RunsFolder = folder;
                string dir = Fresh(stage.Classify.RunName.Length > 0 ? Path.Combine(folder, stage.Classify.RunName) : "");
                stage.Classify.RunName = Path.GetFileName(dir);
                return dir;
        }
    }

    /// <summary>The run folder the stage's form names now (where its page would start a run).</summary>
    public static string FormRunDirectory(PipelineStage stage) => stage.Kind switch
    {
        PipelineStageKind.Train => stage.Train?.Form.RunDirectory ?? "",
        PipelineStageKind.Tokenizer => stage.Tokenizer?.Form.RunDirectory ?? "",
        PipelineStageKind.Validate => stage.Validate?.Form.OutDirectory ?? "",
        PipelineStageKind.Drafter => stage.Drafter?.Form.RunDirectory ?? "",
        PipelineStageKind.LoopAdapter => stage.LoopAdapter?.Form.RunDirectory ?? "",
        _ => stage.Classify is { RunName.Length: > 0 } c ? Path.Combine(c.RunsFolder, c.RunName) : "",
    };

    /// <summary>Records a run the stage started (its page's Start, or the runner) as its latest. The same folder again
    /// (a resume) is not a new run.</summary>
    public static PipelineStageRun Started(PipelineStage stage, string directory, DateTime now, string? server = null)
    {
        string full = Path.GetFullPath(directory);
        if (stage.Latest is { } latest && SameFolder(latest.Directory, full))
        {
            latest.Status = PipelineStageStatus.Running;
            latest.Ended = null;
            latest.Message = null;
            return latest;
        }
        var run = new PipelineStageRun { Directory = full, Started = now, Status = PipelineStageStatus.Running, Server = server };
        stage.Runs.Add(run);
        return run;
    }

    /// <summary>The stage that a run folder belongs to (one of its runs, or the run its form names), or null.</summary>
    public static PipelineStage? StageOf(PipelineDocument doc, string directory) =>
        doc.Stages.FirstOrDefault(s => s.Runs.Any(r => SameFolder(r.Directory, directory)))
        ?? doc.Stages.FirstOrDefault(s => FormRunDirectory(s) is { Length: > 0 } d && SameFolder(d, directory));

    public static bool SameFolder(string a, string b)
    {
        if (a.Length == 0 || b.Length == 0)
        {
            return false;
        }
        return string.Equals(Path.GetFullPath(a).TrimEnd('/', '\\'), Path.GetFullPath(b).TrimEnd('/', '\\'),
            OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);
    }

    /// <summary>Takes a reading into the stage's latest run: its state, words, figures and what it left. A run seen to
    /// end gets its end time once.</summary>
    public static void Apply(PipelineStageRun run, PipelineReading reading, DateTime now)
    {
        run.Status = reading.Status;
        run.Summary = reading.Summary;
        run.Message = reading.Message;
        run.Stats = reading.Stats.ToList();
        if (reading.OutputModel is not null)
        {
            run.OutputModel = reading.OutputModel;
        }
        run.OutputData = reading.OutputData.ToList();
        if (reading.Status is PipelineStageStatus.Completed or PipelineStageStatus.Failed)
        {
            run.Ended ??= now;
        }
        else
        {
            run.Ended = null;
        }
    }
}

/// <summary>A run folder read as a stage's state: what the stage's block and results card show.</summary>
public sealed record PipelineReading(PipelineStageStatus Status, string Summary, IReadOnlyList<PipelineStat> Stats)
{
    public string? Message { get; init; }
    public string? OutputModel { get; init; }
    public IReadOnlyList<string> OutputData { get; init; } = [];
}

/// <summary>Reads a stage's run folder with the page's own readers (TrainingRuns, TokenizerRuns, ClassifyRuns,
/// ValidationFolders). Never throws: what cannot be read reads as not started.</summary>
public static class PipelineReadings
{
    private static string N(double v, string format = "0.###") => v.ToString(format, CultureInfo.InvariantCulture);

    public static PipelineReading Read(PipelineStage stage, string directory, Func<string, bool>? isBeingWritten = null)
    {
        try
        {
            return stage.Kind switch
            {
                PipelineStageKind.Train => Train(TrainingRuns.Describe(directory, isBeingWritten), stage.Train?.Form),
                PipelineStageKind.Tokenizer => Tokenizer(TokenizerRuns.Describe(directory, isBeingWritten), stage),
                PipelineStageKind.Classify => Classify(ClassifyRuns.Describe(directory, isBeingWritten)),
                PipelineStageKind.Drafter => Drafter(DrafterRuns.Read(directory)),
                PipelineStageKind.LoopAdapter => LoopAdapter(LoopAdapterRuns.Read(directory), stage.LoopAdapter?.Form),
                _ => Validate(ValidationFolders.Describe(directory, isBeingWritten)),
            };
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidDataException or System.Text.Json.JsonException)
        {
            return new PipelineReading(PipelineStageStatus.NotStarted, "Cannot be read: " + e.Message, []);
        }
    }

    /// <summary>A train-loop run (loop_training.json). It leaves its model as it found it, with the adapter in the
    /// model's adapters folder (or <c>--out</c>), so a later stage that takes its model gets the same container.</summary>
    public static PipelineReading LoopAdapter(LoopTrainingRecord? record, LoopAdapterSettings? form)
    {
        if (record is null)
        {
            return new PipelineReading(PipelineStageStatus.NotStarted, "Not started", []);
        }
        var status = record.State switch
        {
            "finished" => PipelineStageStatus.Completed,
            "paused" => PipelineStageStatus.Paused,
            "aborted" or "failed" => PipelineStageStatus.Failed,
            _ => PipelineStageStatus.Running,
        };
        var stats = new List<PipelineStat> { new("Steps", $"{record.Step} of {record.Steps}") };
        if (record.Latest is { } h)
        {
            stats.Add(new("Held-out loss, 1 pass", N(h.Nll1, "0.0000")));
            if (h.Nll2 is { } n2)
            {
                stats.Add(new("Held-out loss, 2 passes", N(n2, "0.0000")));
            }
            if (h.Nll3 is { } n3)
            {
                stats.Add(new("Held-out loss, 3 passes", N(n3, "0.0000")));
            }
            if (h.Gain2 is { } g)
            {
                stats.Add(new("Gain at 2 passes", N(g, "0.0000") + " nats a token"));
            }
        }
        if (record.Adapter is { Length: > 0 } adapter)
        {
            stats.Add(new("Adapter", adapter));
        }
        string summary = record.State switch
        {
            "finished" => $"Finished · {record.Step} steps",
            "aborted" => $"Stopped by the abort rule at step {record.Step}",
            "paused" => $"Paused at step {record.Step} of {record.Steps}",
            "failed" => "Failed",
            _ => $"Step {record.Step} of {record.Steps}",
        };
        return new PipelineReading(status, summary, stats)
        {
            Message = record.Message,
            OutputModel = status == PipelineStageStatus.Completed && form?.Container.Trim() is { Length: > 0 } c ? c : null,
        };
    }

    /// <summary>A training run. Its model is the one it trains (updated), the new one it makes, or none (patch only).</summary>
    public static PipelineReading Train(TrainingRunInfo info, TrainingSettings? form)
    {
        var status = info.State switch
        {
            TrainingRunState.Running => PipelineStageStatus.Running,
            TrainingRunState.Finished => PipelineStageStatus.Completed,
            TrainingRunState.Paused => PipelineStageStatus.Paused,
            TrainingRunState.Interrupted when info.Remote is not null => PipelineStageStatus.Running,     // only its server knows
            TrainingRunState.Interrupted => info.CanResume ? PipelineStageStatus.Paused : PipelineStageStatus.Failed,
            _ => PipelineStageStatus.NotStarted,
        };
        var stats = new List<PipelineStat>();
        if (info.Step > 0)
        {
            stats.Add(new("Steps", info.TotalSteps > 0 ? $"{info.Step:N0} of {info.TotalSteps:N0}" : $"{info.Step:N0}"));
        }
        if (info.Loss is { } loss)
        {
            stats.Add(new("Loss", TrainingRuns.Loss(loss)));
        }
        if (info.BestEvalLoss is { } best)
        {
            stats.Add(new("Best held-out", $"{TrainingRuns.Loss(best)} at step {info.BestEvalStep}"));
        }
        if (info.Started is { } started)
        {
            stats.Add(new("Started", started.ToString("g", CultureInfo.CurrentCulture)));
        }
        string? model = status == PipelineStageStatus.Completed && form is not null ? TrainModel(info, form) : null;
        string? message = status == PipelineStageStatus.Failed ? info.Summary + ". Run the stage again." : null;
        if (info.Remote is not null && info.State is TrainingRunState.Interrupted or TrainingRunState.NotStarted)
        {
            message = $"It trains on {info.Remote.ServerName ?? info.Remote.Server}: open the stage to follow it there.";
        }
        return new PipelineReading(status, info.Summary, stats) { OutputModel = model, Message = message };
    }

    /// <summary>The model a finished training run leaves: the one it trained (updated in place), the new one its form
    /// names, or none when it keeps only its patch.</summary>
    public static string? TrainModel(TrainingRunInfo info, TrainingSettings form) => form.Result switch
    {
        TrainingResult.NewModel when form.NewModel.Trim().Length > 0 => form.NewModel.Trim(),
        TrainingResult.PatchOnly => null,
        _ => info.Container is { Length: > 0 } c && info.Remote is null ? c : form.Container,
    };

    /// <summary>A tokenizer run. A new tokenizer for a named model is done once it is in the model (<see cref="PipelineStageRun.Applied"/>).</summary>
    public static PipelineReading Tokenizer(TokenizerRunInfo info, PipelineStage stage)
    {
        var form = stage.Tokenizer?.Form;
        bool fresh = form is null || form.Mode == TokenizerMode.New;
        string target = info.Container is { Length: > 0 } c ? c : form?.Container ?? "";
        bool mustApply = fresh && stage.ApplyTokenizer && target.Length > 0;
        bool applied = stage.Latest?.Applied == true;
        var status = info.State switch
        {
            TokenizerRunState.Running => PipelineStageStatus.Running,
            TokenizerRunState.Paused => PipelineStageStatus.Paused,
            TokenizerRunState.Finished when mustApply && !applied => PipelineStageStatus.Paused,
            TokenizerRunState.Finished => PipelineStageStatus.Completed,
            TokenizerRunState.Interrupted => info.CanResume ? PipelineStageStatus.Paused : PipelineStageStatus.Failed,
            TokenizerRunState.Failed => PipelineStageStatus.Failed,
            _ => PipelineStageStatus.NotStarted,
        };
        var stats = new List<PipelineStat>();
        if (info.Vocab is { } vocab)
        {
            stats.Add(new("Tokens", vocab.ToString("N0", CultureInfo.CurrentCulture)));
        }
        if (info.BytesPerToken is { } bpt)
        {
            stats.Add(new("Bytes a token", N(bpt, "0.00")));
        }
        if (target.Length > 0)
        {
            stats.Add(new("Model", Path.GetFileName(target.TrimEnd('/', '\\'))));
        }
        string? model = null;
        if (status == PipelineStageStatus.Completed && target.Length > 0)
        {
            model = !fresh && form is { Output: TokenizerOutput.NewModel, NewModel.Length: > 0 } ? form.NewModel : target;
        }
        string? message = info.State == TokenizerRunState.Finished && mustApply && !applied
            ? $"The tokenizer is made but not yet in {Path.GetFileName(target.TrimEnd('/', '\\'))}: continue the stage to put it there."
            : status == PipelineStageStatus.Failed ? info.Summary + ". Run the stage again." : null;
        return new PipelineReading(status, info.Summary, stats) { OutputModel = model, Message = message };
    }

    /// <summary>A classify run. Its data is the blocks of the outputs its rules mark to train on.</summary>
    public static PipelineReading Classify(ClassifyRunInfo info)
    {
        var status = info.State switch
        {
            ClassifyRunState.Running => PipelineStageStatus.Running,
            ClassifyRunState.Finished => PipelineStageStatus.Completed,
            ClassifyRunState.Paused or ClassifyRunState.Stopped or ClassifyRunState.Interrupted => PipelineStageStatus.Paused,
            _ => PipelineStageStatus.NotStarted,
        };
        var c = info.Counts;
        var stats = new List<PipelineStat> { new("Rows read", c.Read.ToString("N0", CultureInfo.CurrentCulture)) };
        foreach (var (name, count) in c.Outputs)
        {
            stats.Add(new("→ " + name, count.ToString("N0", CultureInfo.CurrentCulture)));
        }
        if (c.Dropped > 0)
        {
            stats.Add(new("Dropped", c.Dropped.ToString("N0", CultureInfo.CurrentCulture)));
        }
        if (c.Failed > 0)
        {
            stats.Add(new("Failed", c.Failed.ToString("N0", CultureInfo.CurrentCulture)));
        }
        var data = status == PipelineStageStatus.Completed
            ? ClassifyTrainOn.TrainOutputs(info.Directory).SelectMany(o => ClassifyTrainOn.Files(info, o)).ToList()
            : new List<string>();
        string summary = info.State + " · " + c.Read.ToString("N0", CultureInfo.CurrentCulture) + " rows read" +
                         (c.Outputs.Count > 0 ? " · " + string.Join(", ", c.Outputs.Select(o => $"{o.Key} {o.Value:N0}")) : "");
        string? message = info.State == ClassifyRunState.Stopped ? info.Reason ?? "It stopped on errors: continue the stage to resume it." : null;
        return new PipelineReading(status, summary, stats) { OutputData = data, Message = message };
    }

    /// <summary>
    /// A drafter run, from what Studio last saw of it on its server. Its training going or its measure going is running;
    /// measured, refused by the gate or promoted is done (a refusal says which figures failed, and is not a failure);
    /// finished but not yet measured is running too (its measure is the next step). It leaves no model for later stages.
    /// </summary>
    public static PipelineReading Drafter(DrafterRunRecord? record)
    {
        if (record?.Status is not { } info)
        {
            return new PipelineReading(record is null ? PipelineStageStatus.NotStarted : PipelineStageStatus.Running,
                record is null ? "Not started" : "Started", []) { Message = record?.Problem };
        }
        // A promotion a server's pipeline made comes in beside the run's last status; a run handed over is measured and
        // promoted by that server, so what is left to do is not Studio's to wait for.
        string state = info.Promotion is { Promoted: true } ? "promoted" : info.State;
        info = info with { State = state };
        var action = DrafterFlow.Next(state, record.MeasureWhenFinished, record.PromoteIfGatePasses && record.Orchestrated is null);
        var status = action switch
        {
            DrafterAction.Wait or DrafterAction.Measure or DrafterAction.Promote => PipelineStageStatus.Running,
            DrafterAction.Done => PipelineStageStatus.Completed,
            DrafterAction.Paused => PipelineStageStatus.Paused,
            _ => PipelineStageStatus.Failed,
        };
        string server = record.ServerLabel.Length > 0 ? record.ServerLabel : "its server";
        string summary = info.State switch
        {
            "promoted" => "Promoted" + (info.Promotion is { Container: { } c } p ? $" · {c} version {p.ToVersion}" : ""),
            "measured" => "Measured · the gate passed",
            "rejected" => "Measured · the gate refused it",
            "finished" => "Trained",
            { Length: > 0 } s => char.ToUpperInvariant(s[0]) + s[1..],
            _ => "Started",
        };
        string? message = info.State switch
        {
            "rejected" => DrafterFlow.GateRefusal(record.Run, info.Measure),
            "failed" => (info.Message is { Length: > 0 } m ? $"It failed on {server}: {m}" : $"It failed on {server}.") + " Run the stage again.",
            "stopped" => "It was stopped: run the stage again.",
            "interrupted" => $"{server} stopped while it ran: continue the stage to resume it.",
            _ => null,
        };
        if (status == PipelineStageStatus.Completed && info.State != "promoted")
        {
            message = (message is null ? "" : message + " ") + DrafterFlow.WhereItIs(record.Run, server, info.Folder);
            if (info.Promotion is { Promoted: false } failed)
            {
                message = DrafterFlow.Describe(failed) + " " + message;
            }
        }
        if (record.Problem is { Length: > 0 } problem)
        {
            message = message is null ? problem : problem + " " + message;
        }
        return new PipelineReading(status, summary, DrafterStats(info)) { Message = message };
    }

    /// <summary>A drafter run's name on its server: its folder's name here.</summary>
    public static string DrafterRunName(PipelineStageRun run) => DrafterRuns.RunName(run.Directory);

    /// <summary>A drafter run's figures for its block and results card.</summary>
    public static List<PipelineStat> DrafterStats(DrafterRunInfo info)
    {
        var stats = new List<PipelineStat>();
        if (info.TokensBudget > 0)
        {
            stats.Add(new("Tokens", $"{info.TokensSeen:N0} of {info.TokensBudget:N0}"));
        }
        if (info.AnchorsTrained > 0)
        {
            stats.Add(new("Anchors", info.AnchorsTrained.ToString("N0", CultureInfo.CurrentCulture)));
        }
        if (info.HeldOut is { } h)
        {
            if (h.Loss is { } loss)
            {
                stats.Add(new("Held-out loss", N(loss, "0.0000")));
            }
            if (h.KeptABlock is { } kept)
            {
                stats.Add(new("Drafts kept a block", DrafterFlow.Percent(kept)));
            }
        }
        if (info.Measure is { } measure)
        {
            stats.Add(new("Gate", measure.Passed ? "Passed" : "Refused: " + string.Join(", ", measure.Figures.Where(f => f.Pass == false).Select(f => f.Name))));
        }
        return stats;
    }

    /// <summary>A validation: its report's figures. A stopped one keeps the report of the rows it scored, and counts as done.</summary>
    public static PipelineReading Validate(ValidationInfo info)
    {
        var status = info.State switch
        {
            ValidationState.Running => PipelineStageStatus.Running,
            ValidationState.Finished => PipelineStageStatus.Completed,
            ValidationState.Stopped when info.Report is not null => PipelineStageStatus.Completed,
            ValidationState.Interrupted or ValidationState.NotStarted when info.Remote is not null => PipelineStageStatus.Running,   // only its server knows
            ValidationState.Stopped or ValidationState.Interrupted => PipelineStageStatus.Failed,
            _ => PipelineStageStatus.NotStarted,
        };
        var stats = new List<PipelineStat>();
        if (info.Report is { } r)
        {
            stats.Add(new("Rows", r.Rows.ToString("N0", CultureInfo.CurrentCulture)));
            stats.Add(new("Loss", TrainingRuns.Loss(r.All.Loss)));
            if (r.All.BitsPerByte is { } bpb)
            {
                stats.Add(new("Bits a byte", N(bpb, "0.000")));
            }
            if (r.All.Failing is { } failing)
            {
                stats.Add(new("Failing rows", failing.ToString("N0", CultureInfo.CurrentCulture)));
            }
            if (r.All.Change is { } change)
            {
                stats.Add(new("Change", ValidationTableRow.Signed(change)));
            }
        }
        string? message = status == PipelineStageStatus.Failed ? info.Summary + ". Run the stage again." : null;
        if (info.Remote is not null && status == PipelineStageStatus.Running && info.State != ValidationState.Running)
        {
            message = "It runs on a remote server: open the stage to follow it there.";
        }
        return new PipelineReading(status, info.Summary, stats) { Message = message };
    }
}
