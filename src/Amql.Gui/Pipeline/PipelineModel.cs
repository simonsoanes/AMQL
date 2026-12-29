using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using Amql.Gui.Classify;
using Amql.Gui.Tokenizing;
using Amql.Gui.Training;

namespace Amql.Gui.Pipeline;

// A training pipeline (docs/amql-studio.md, "Pipeline"): the stages a model goes through, each with the settings of the
// page that runs it (Tokenizer, Classify, Validate, Train, Drafter), the runs each stage made and what they left. No UI and no
// process here: both front ends use it, the tests compile it, and the run folders it reads are the pages' own.

/// <summary>What a stage does: the page whose settings it holds and whose session runs it.</summary>
public enum PipelineStageKind
{
    /// <summary>A tokenizer for the model (a new one, put into the model when it finishes; or an adjusted one).</summary>
    Tokenizer,

    /// <summary>The corpus classified and filtered by rules; its training outputs are the data of later stages.</summary>
    Classify,

    /// <summary>The model scored on a corpus row by row (no training).</summary>
    Validate,

    /// <summary>A training run: pre-training, fine-tuning, distillation; here or on a remote server.</summary>
    Train,

    /// <summary>A block drafter trained on a server against a model it has loaded, then measured against the gate;
    /// promoted into service only when the stage asks for it and the gate passed.</summary>
    Drafter,

    /// <summary>A loop adapter trained over a frozen model (amql-cli train-loop, docs/loop-adapter-training.md). Off when
    /// added; the command arrives with phase B of that work, and until then the stage says so instead of starting.</summary>
    LoopAdapter,
}

/// <summary>Where a stage stands: the state of its latest run.</summary>
public enum PipelineStageStatus
{
    /// <summary>No run yet.</summary>
    NotStarted,

    Running,

    /// <summary>Stopped part way with something to continue from (a paused run, or a finished tokenizer not yet in the model).</summary>
    Paused,

    /// <summary>Done: its ticked state. Later stages may use what it left.</summary>
    Completed,

    /// <summary>Its run failed or was stopped and cannot continue: run the stage again.</summary>
    Failed,
}

/// <summary>One figure of a stage's results, for its block and its results card ("Loss" = "2.713").</summary>
public sealed record PipelineStat(string Name, string Value);

/// <summary>A run a stage made: its folder (the page's own run folder), how it stands and what it left.</summary>
public sealed class PipelineStageRun
{
    /// <summary>The run folder: a training run, tokenizer run, classify run or validation.</summary>
    public string Directory { get; set; } = string.Empty;

    public DateTime Started { get; set; }

    /// <summary>When it was seen to end (completed or failed); null while it is going or paused.</summary>
    public DateTime? Ended { get; set; }

    public PipelineStageStatus Status { get; set; } = PipelineStageStatus.Running;

    /// <summary>One line, as the page's list of runs says it ("Finished · 600 steps · loss 2.713").</summary>
    public string Summary { get; set; } = string.Empty;

    /// <summary>What went wrong or what is left to do, in words; null when nothing.</summary>
    public string? Message { get; set; }

    public List<PipelineStat> Stats { get; set; } = new();

    /// <summary>The model it left (a container path, or for a run on a server, the container there); null for none.</summary>
    public string? OutputModel { get; set; }

    /// <summary>The data files it left for training (a classify run's training outputs); empty for none.</summary>
    public List<string> OutputData { get; set; } = new();

    /// <summary>The remote server it ran on (its label when it started); null for this computer.</summary>
    public string? Server { get; set; }

    /// <summary>For a tokenizer run: the tokenizer was put into its model.</summary>
    public bool Applied { get; set; }

    /// <summary>For a training run handed to a server's pipeline: that server's name (it starts, bakes and commits the
    /// run); null for a run Studio started.</summary>
    public string? Orchestrated { get; set; }

    /// <summary>For a run handed to a server's pipeline: that server put its result into the store (the step is done).</summary>
    public bool Baked { get; set; }
}

/// <summary>A stage: its kind, its page's settings, where its model and data come from, and its runs.</summary>
public sealed class PipelineStage
{
    /// <summary>Stable within the pipeline ("stage-3"): its folder and the name later stages refer to it by.</summary>
    public string Id { get; set; } = string.Empty;

    public PipelineStageKind Kind { get; set; }

    /// <summary>What the stage is for, in the user's words ("Pre-train", "Fine-tune on chat").</summary>
    public string Title { get; set; } = string.Empty;

    /// <summary>Off: run all passes it by (it is neither run nor needed done).</summary>
    public bool Enabled { get; set; } = true;

    /// <summary>The earlier stage whose model this one uses (put into its form as it starts); empty for the form's own.</summary>
    public string ModelFrom { get; set; } = string.Empty;

    /// <summary>The earlier stage whose data this one uses (a classify stage's training outputs); empty for the form's own.</summary>
    public string DataFrom { get; set; } = string.Empty;

    /// <summary>For a new tokenizer with a model named: put it into the model when the run finishes (Put it in the model).</summary>
    public bool ApplyTokenizer { get; set; } = true;

    /// <summary>For a drafter stage: promote the drafter into service once its measure passes the gate (Promote if the
    /// gate passes). Off by default, and off for a pipeline saved before it existed: the stage measures only, and
    /// putting a drafter into service stays a separate, explicit step.</summary>
    public bool PromoteDrafter { get; set; }

    // The page's settings: the one of the stage's kind is set, the others null.
    public TrainingPageSettings? Train { get; set; }
    public TokenizerPageSettings? Tokenizer { get; set; }
    public ClassifyPageSettings? Classify { get; set; }
    public ValidatePageSettings? Validate { get; set; }
    public DrafterPageSettings? Drafter { get; set; }
    public LoopAdapterPageSettings? LoopAdapter { get; set; }

    /// <summary>Every run the stage made, oldest first; the last is the one that counts.</summary>
    public List<PipelineStageRun> Runs { get; set; } = new();

    [JsonIgnore]
    public PipelineStageRun? Latest => Runs.Count > 0 ? Runs[^1] : null;

    [JsonIgnore]
    public PipelineStageStatus Status => Latest?.Status ?? PipelineStageStatus.NotStarted;

    [JsonIgnore]
    public bool Completed => Status == PipelineStageStatus.Completed;

    /// <summary>The settings of the stage's kind, made when missing (a stage read from a file written by hand).</summary>
    public void EnsureSettings()
    {
        switch (Kind)
        {
            case PipelineStageKind.Train:
                Train ??= new TrainingPageSettings();
                break;
            case PipelineStageKind.Tokenizer:
                Tokenizer ??= new TokenizerPageSettings();
                break;
            case PipelineStageKind.Classify:
                Classify ??= new ClassifyPageSettings();
                break;
            case PipelineStageKind.Validate:
                Validate ??= new ValidatePageSettings();
                break;
            case PipelineStageKind.Drafter:
                Drafter ??= new DrafterPageSettings();
                break;
            case PipelineStageKind.LoopAdapter:
                LoopAdapter ??= new LoopAdapterPageSettings();
                break;
        }
    }

    /// <summary>The model the form names (before any input from an earlier stage).</summary>
    [JsonIgnore]
    public string FormModel => Kind switch
    {
        PipelineStageKind.Train => Train?.Form.Container ?? "",
        PipelineStageKind.Tokenizer => Tokenizer?.Form.Container ?? "",
        PipelineStageKind.Validate => Validate?.Form.Container ?? "",
        PipelineStageKind.Drafter => Drafter?.Form.Model ?? "",
        PipelineStageKind.LoopAdapter => LoopAdapter?.Form.Container ?? "",
        _ => "",
    };

    /// <summary>Where the stage runs, in words: a remote server's label for a training run there, else this computer
    /// (its own server, for a drafter stage).</summary>
    public string RunsOn(Func<string, string?> serverLabel) =>
        Target is { Length: > 0 } target ? serverLabel(target) ?? "a remote server (no longer in the list)"
        : Kind == PipelineStageKind.Drafter ? "This computer's server" : "This computer";

    /// <summary>The remote server the stage's form runs on (training and validation can run on one); empty for this computer.</summary>
    [JsonIgnore]
    public string Target => Kind switch
    {
        PipelineStageKind.Train => Train?.Form.Target.Trim() ?? "",
        PipelineStageKind.Validate => Validate?.Form.Target.Trim() ?? "",
        PipelineStageKind.Drafter => Drafter?.Form.Target.Trim() ?? "",
        _ => "",
    };
}

/// <summary>Where a pipeline is driven from: what starts each stage when the one before it completes.</summary>
public static class PipelineOrchestrators
{
    /// <summary>AMQL Studio itself: stages advance while Studio is open, and carry on when it is opened again.</summary>
    public const string Studio = "studio";

    /// <summary>This computer's amql-server: its training stages carry on with Studio closed.</summary>
    public const string LocalServer = "local";

    /// <summary>A remote server's prefix: <c>remote:&lt;id&gt;</c>.</summary>
    public const string RemotePrefix = "remote:";

    public static string Remote(string serverId) => RemotePrefix + serverId;

    /// <summary>The remote server's id for a remote orchestrator; null for Studio or the local server.</summary>
    public static string? RemoteId(string orchestrator) =>
        orchestrator.StartsWith(RemotePrefix, StringComparison.Ordinal) ? orchestrator[RemotePrefix.Length..] : null;

    public static bool IsServer(string orchestrator) => orchestrator == LocalServer || RemoteId(orchestrator) is not null;
}

/// <summary>A pipeline: its stages in order, where it is orchestrated from and whether it is running them all.</summary>
public sealed class PipelineDocument
{
    public const int CurrentVersion = 1;

    public int Version { get; set; } = CurrentVersion;

    public string Name { get; set; } = string.Empty;

    public string Description { get; set; } = string.Empty;

    public DateTime Created { get; set; } = DateTime.Now;

    public DateTime Updated { get; set; } = DateTime.Now;

    /// <summary><see cref="PipelineOrchestrators"/>: studio, local, or remote:&lt;id&gt;.</summary>
    public string Orchestrator { get; set; } = PipelineOrchestrators.Studio;

    /// <summary>Run all is on: each stage starts when the one before it completes, also after Studio is opened again.</summary>
    public bool RunAll { get; set; }

    /// <summary>For a pipeline handed to a server: its name there; null when Studio orchestrates.</summary>
    public string? ServerPipeline { get; set; }

    public List<PipelineStage> Stages { get; set; } = new();

    /// <summary>The folder the pipeline is kept in (pipeline.json and each stage's runs); not saved.</summary>
    [JsonIgnore]
    public string Folder { get; set; } = string.Empty;

    public PipelineStage? Find(string id) => Stages.FirstOrDefault(s => s.Id == id);

    /// <summary>A new stage id no stage has.</summary>
    public string NewStageId()
    {
        int n = 1;
        while (Stages.Any(s => s.Id == "stage-" + n.ToString(CultureInfo.InvariantCulture)))
        {
            n++;
        }
        return "stage-" + n.ToString(CultureInfo.InvariantCulture);
    }

    /// <summary>Adds a stage of a kind at the end (or at <paramref name="index"/>), with its page's default settings.</summary>
    public PipelineStage Add(PipelineStageKind kind, string? title = null, int? index = null)
    {
        var stage = new PipelineStage { Id = NewStageId(), Kind = kind, Title = title ?? PipelineText.KindTitle(kind) };
        stage.EnsureSettings();
        // The page's run names follow its folder; in a pipeline the folder is the stage's and the name is chosen as it starts.
        // (A validation keeps naming itself: a fresh folder in the stage's folder each time it starts.)
        if (stage.Train is { } t)
        {
            t.AutoName = false;
        }
        if (stage.Tokenizer is { } k)
        {
            k.AutoName = false;
        }
        if (stage.Classify is { } c)
        {
            c.AutoName = false;
        }
        // An optional stage: off when added, so Run all passes it by until it is switched on.
        if (kind == PipelineStageKind.LoopAdapter)
        {
            stage.Enabled = false;
        }
        Stages.Insert(Math.Clamp(index ?? Stages.Count, 0, Stages.Count), stage);
        return stage;
    }

    /// <summary>Removes a stage, and every later stage's reference to it.</summary>
    public void Remove(PipelineStage stage)
    {
        Stages.Remove(stage);
        foreach (var s in Stages)
        {
            if (s.ModelFrom == stage.Id)
            {
                s.ModelFrom = "";
            }
            if (s.DataFrom == stage.Id)
            {
                s.DataFrom = "";
            }
        }
    }

    /// <summary>Moves a stage one place earlier (-1) or later (+1); a reference that would then point forward is cleared.</summary>
    public bool Move(PipelineStage stage, int by)
    {
        int at = Stages.IndexOf(stage);
        int to = at + by;
        if (at < 0 || to < 0 || to >= Stages.Count)
        {
            return false;
        }
        Stages.RemoveAt(at);
        Stages.Insert(to, stage);
        for (int i = 0; i < Stages.Count; i++)
        {
            var earlier = Stages.Take(i).Select(s => s.Id).ToHashSet(StringComparer.Ordinal);
            if (Stages[i].ModelFrom.Length > 0 && !earlier.Contains(Stages[i].ModelFrom))
            {
                Stages[i].ModelFrom = "";
            }
            if (Stages[i].DataFrom.Length > 0 && !earlier.Contains(Stages[i].DataFrom))
            {
                Stages[i].DataFrom = "";
            }
        }
        return true;
    }

    /// <summary>The usual stages from data to a fine-tuned model, each linked to the one it follows.</summary>
    public static PipelineDocument Template(string name)
    {
        var doc = new PipelineDocument { Name = name };
        var tokenizer = doc.Add(PipelineStageKind.Tokenizer, "Tokenizer");
        var classify = doc.Add(PipelineStageKind.Classify, "Clean the corpus");
        var baseline = doc.Add(PipelineStageKind.Validate, "Score the corpus");
        baseline.Enabled = false;
        var pre = doc.Add(PipelineStageKind.Train, "Pre-train");
        var fine = doc.Add(PipelineStageKind.Train, "Fine-tune");
        var check = doc.Add(PipelineStageKind.Validate, "Validate the result");
        baseline.DataFrom = classify.Id;
        pre.ModelFrom = tokenizer.Id;
        pre.DataFrom = classify.Id;
        fine.ModelFrom = pre.Id;
        check.ModelFrom = fine.Id;
        check.DataFrom = classify.Id;
        return doc;
    }
}

/// <summary>Names and words the pipeline shows, kept here so both front ends say the same.</summary>
public static class PipelineText
{
    public static string KindTitle(PipelineStageKind kind) => kind switch
    {
        PipelineStageKind.Tokenizer => "Tokenizer",
        PipelineStageKind.Classify => "Classify",
        PipelineStageKind.Validate => "Validate",
        PipelineStageKind.Drafter => "Drafter",
        PipelineStageKind.LoopAdapter => "Train loop adapter",
        _ => "Train",
    };

    /// <summary>The page a stage's settings are edited on.</summary>
    public static string KindPage(PipelineStageKind kind) => kind switch
    {
        PipelineStageKind.Tokenizer => "Tokenizer page",
        PipelineStageKind.Classify => "Classify page",
        PipelineStageKind.Validate => "Validate page",
        PipelineStageKind.Drafter => "Drafter page",
        PipelineStageKind.LoopAdapter => "loop adapter settings",
        _ => "Train page",
    };

    public static string Status(PipelineStageStatus status) => status switch
    {
        PipelineStageStatus.Running => "Running",
        PipelineStageStatus.Paused => "Paused",
        PipelineStageStatus.Completed => "Completed",
        PipelineStageStatus.Failed => "Failed",
        _ => "Not started",
    };

    public static string Orchestrator(string orchestrator, Func<string, string?> serverLabel) =>
        orchestrator == PipelineOrchestrators.LocalServer ? "This computer's server"
        : PipelineOrchestrators.RemoteId(orchestrator) is { } id ? serverLabel(id) ?? "A remote server (no longer in the list)"
        : "AMQL Studio";
}

/// <summary>Pipelines on disk: one folder each, its pipeline.json and a folder per stage that holds the stage's runs.</summary>
public static class PipelineStore
{
    public const string FileName = "pipeline.json";
    public const string StagesFolder = "stages";

    private static readonly JsonSerializerOptions Json = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true,
        Converters = { new JsonStringEnumConverter(JsonNamingPolicy.CamelCase) },
    };

    public static bool IsPipeline(string folder) => File.Exists(Path.Combine(folder, FileName));

    /// <summary>The folder a stage's runs go in: <c>&lt;pipeline&gt;/stages/&lt;stage id&gt;</c>.</summary>
    public static string StageFolder(PipelineDocument doc, PipelineStage stage) => Path.Combine(doc.Folder, StagesFolder, stage.Id);

    /// <summary>A new pipeline's folder inside <paramref name="parent"/>, named after it and not yet taken.</summary>
    public static string NewFolder(string parent, string name)
    {
        var invalid = Path.GetInvalidFileNameChars();
        string stem = new string(name.Trim().Select(c => invalid.Contains(c) || char.IsWhiteSpace(c) ? '-' : c).ToArray()).Trim('.', '-');
        return Path.Combine(parent, TrainingRuns.Free(parent, stem.Length == 0 ? "pipeline" : stem));
    }

    public static string Serialize(PipelineDocument doc) => JsonSerializer.Serialize(doc, Json);

    public static PipelineDocument Parse(string json, string folder)
    {
        var doc = JsonSerializer.Deserialize<PipelineDocument>(json, Json) ?? throw new InvalidDataException("pipeline.json is empty.");
        if (doc.Version > PipelineDocument.CurrentVersion)
        {
            throw new InvalidDataException($"pipeline.json is version {doc.Version}; this Studio reads up to {PipelineDocument.CurrentVersion}.");
        }
        doc.Folder = Path.GetFullPath(folder);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var stage in doc.Stages)
        {
            if (stage.Id.Length == 0 || !seen.Add(stage.Id))
            {
                stage.Id = doc.NewStageId();
                seen.Add(stage.Id);
            }
            stage.EnsureSettings();
        }
        return doc;
    }

    /// <summary>Reads a pipeline folder. Throws <see cref="InvalidDataException"/> (or an IO error) with what is wrong.</summary>
    public static PipelineDocument Load(string folder)
    {
        string path = Path.Combine(folder, FileName);
        try
        {
            return Parse(File.ReadAllText(path), folder);
        }
        catch (JsonException e)
        {
            throw new InvalidDataException($"{path} cannot be read: {e.Message}", e);
        }
    }

    /// <summary>Writes pipeline.json (through a temporary file, so a crash never leaves half of one).</summary>
    public static void Save(PipelineDocument doc)
    {
        if (doc.Folder.Length == 0)
        {
            throw new InvalidOperationException("The pipeline has no folder to be saved in.");
        }
        doc.Updated = DateTime.Now;
        Directory.CreateDirectory(doc.Folder);
        string path = Path.Combine(doc.Folder, FileName);
        string tmp = path + ".tmp";
        File.WriteAllText(tmp, Serialize(doc));
        File.Move(tmp, path, overwrite: true);
    }

    /// <summary>A copy of a pipeline's stages and settings with no runs, for a new folder (Save as / Duplicate).</summary>
    public static PipelineDocument CopyWithoutRuns(PipelineDocument doc, string name, string folder)
    {
        var copy = Parse(Serialize(doc), folder);
        copy.Name = name;
        copy.Created = DateTime.Now;
        copy.RunAll = false;
        copy.ServerPipeline = null;
        foreach (var stage in copy.Stages)
        {
            stage.Runs.Clear();
        }
        return copy;
    }

    /// <summary>The pipelines directly inside <paramref name="folder"/>, most recently changed first. Damaged ones are left out.</summary>
    public static List<PipelineDocument> List(string folder)
    {
        var list = new List<PipelineDocument>();
        try
        {
            if (!Directory.Exists(folder))
            {
                return list;
            }
            foreach (var dir in Directory.EnumerateDirectories(folder))
            {
                if (!IsPipeline(dir))
                {
                    continue;
                }
                try
                {
                    list.Add(Load(dir));
                }
                catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException)
                {
                    // a damaged pipeline is not listed; it can still be opened by its folder, which says what is wrong
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
        return list.OrderByDescending(d => d.Updated).ToList();
    }
}

/// <summary>What the Pipeline page remembers between sessions (in settings.json).</summary>
public sealed class PipelinePageSettings
{
    /// <summary>The folder new pipelines go in and are listed from; empty for the default.</summary>
    public string Folder { get; set; } = string.Empty;

    /// <summary>The pipeline open when Studio last closed (its folder).</summary>
    public string? Open { get; set; }

    /// <summary>Pipelines opened, newest first (their folders, at most 10).</summary>
    public List<string> Recent { get; set; } = new();

    public void AddRecent(string folder)
    {
        string full = Path.GetFullPath(folder);
        Recent.RemoveAll(p => string.Equals(p, full, StringComparison.OrdinalIgnoreCase));
        Recent.Insert(0, full);
        if (Recent.Count > 10)
        {
            Recent.RemoveRange(10, Recent.Count - 10);
        }
    }
}
