using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using Amql.Gui.Training;

namespace Amql.Gui.Services;

/// <summary>
/// Settings that belong to this machine rather than to a project: where the
/// models live, how the inference server is set up, and the playground's
/// choices. Stored as JSON under %LOCALAPPDATA%\AMQL Studio\settings.json and
/// saved whenever something changes, so the next start picks up where the
/// last one left off.
/// </summary>
public sealed class AppSettings
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true,
    };

    public static string Folder { get; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "AMQL Studio");

    private static string FilePath => Path.Combine(Folder, "settings.json");

    /// <summary>The settings for this run of the app.</summary>
    public static AppSettings Current { get; } = Load();

    /// <summary>Folders scanned for containers (each scanned two levels deep).</summary>
    public List<string> ModelFolders { get; set; } = new();

    /// <summary>Containers added one at a time, outside the scanned folders.</summary>
    public List<string> ExtraModels { get; set; } = new();

    public ServerProfile Server { get; set; } = new();

    public PlaygroundSettings Playground { get; set; } = new();

    /// <summary>The Train page: its form as last left, and where runs are kept.</summary>
    public TrainingPageSettings Training { get; set; } = new();

    /// <summary>Page shown when the app last closed.</summary>
    public string? LastPage { get; set; }

    /// <summary>Main window bounds (device-independent units) and whether it was maximised.</summary>
    public double[]? WindowBounds { get; set; }
    public bool WindowMaximized { get; set; }

    /// <summary>Project opened when the app last closed (reopened on start).</summary>
    public string? LastProject { get; set; }

    private static AppSettings Load()
    {
        try
        {
            if (File.Exists(FilePath))
            {
                var loaded = JsonSerializer.Deserialize<AppSettings>(File.ReadAllText(FilePath), JsonOptions);
                if (loaded is not null)
                {
                    return loaded;
                }
            }
        }
        catch (Exception e) when (e is IOException or JsonException or UnauthorizedAccessException)
        {
            // a damaged file starts over from the defaults
        }
        var fresh = new AppSettings();
        if (ToolLocator.RepoRoot is { } repo)
        {
            fresh.ModelFolders.Add(repo);
        }
        return fresh;
    }

    public void Save()
    {
        try
        {
            Directory.CreateDirectory(Folder);
            var tmp = FilePath + ".tmp";
            File.WriteAllText(tmp, JsonSerializer.Serialize(this, JsonOptions));
            File.Move(tmp, FilePath, overwrite: true);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // settings are a convenience; failing to save them is not worth an error dialog
        }
    }
}

/// <summary>How amql-server is started: what it loads and the limits it runs under.</summary>
public sealed class ServerProfile
{
    /// <summary>The models to load, in order.</summary>
    public List<ServedModel> Models { get; set; } = new();

    public int Port { get; set; } = 8000;

    /// <summary>Listen on every interface instead of only this machine.</summary>
    public bool ListenOnNetwork { get; set; }

    public string ApiKey { get; set; } = string.Empty;

    /// <summary>--max-ram GiB; null lets the server use what it needs.</summary>
    public double? MaxRamGb { get; set; }

    /// <summary>--gpu-memory GiB; null lets the server take the GPU's free memory.</summary>
    public double? GpuMemoryGb { get; set; }

    /// <summary>"gpu" (auto) or "cpu".</summary>
    public string Device { get; set; } = "gpu";

    /// <summary>--gpu-format for every model that does not choose: "", "nvfp4", "mxfp4", "fp16".</summary>
    public string GpuFormat { get; set; } = string.Empty;

    /// <summary>--kv-format: "" (the server's, FP16), "nvfp4" or "f32".</summary>
    public string KvFormat { get; set; } = string.Empty;

    // Defaults for chat models.
    public bool Think { get; set; }
    public int? MaxTokens { get; set; }
    public double? Temperature { get; set; }
    public double? TopP { get; set; }
    public int? TopK { get; set; }

    /// <summary>--vote K: answers forked where a reply's reasoning closes, the majority returned (null: off).</summary>
    public int? Vote { get; set; }

    /// <summary>--vote-temperature: the sampled answers' temperature (null: the server's, 0.6).</summary>
    public double? VoteTemperature { get; set; }

    // Serving behaviour (advanced): each is the server's default when false.
    public bool NoWarm { get; set; }
    public bool NoBatch { get; set; }
    public bool NoPrefixReuse { get; set; }
    public bool KvDisk { get; set; }
    public bool BatchBf16 { get; set; }
    public bool NoLoopGuard { get; set; }
    public bool FreeToolCalls { get; set; }
    public bool NoMentionRule { get; set; }
    public bool NoAnnounceRule { get; set; }
    public bool AllowRepeatedCalls { get; set; }
    public bool KeepLineMarks { get; set; }

    /// <summary>--thinking-budget N: a reply's thinking is closed after N tokens; null leaves it unlimited.</summary>
    public int? ThinkingBudget { get; set; }

    /// <summary>--stall-rule K; null leaves it off.</summary>
    public int? StallRule { get; set; }

    /// <summary>--loop-iterations N for a model that loops a range of its layers; null runs its trained count.</summary>
    public int? LoopIterations { get; set; }

    /// <summary>--loop-exit T[:min]; empty leaves every token on every pass.</summary>
    public string LoopExit { get; set; } = string.Empty;

    /// <summary>--check-before-finish relations (AFTER:CHECK[:FINISH[:MAX]]), one per line; empty leaves it off.</summary>
    public List<string> CheckBeforeFinish { get; set; } = new();
    /// <summary>--contrast A (contrastive context decoding's strength); null leaves it off.</summary>
    public double? ContextContrast { get; set; }

    /// <summary>--contrast-messages: what the context is (roles, message indices); empty: the server's (tool).</summary>
    public string ContrastMessages { get; set; } = "";

    /// <summary>--contrast-thinking: contrast the thinking too, not only the answer.</summary>
    public bool ContrastThinking { get; set; }

    /// <summary>--seen-values: tool:argument pairs held to values already in the conversation (empty: off).</summary>
    public string SeenValues { get; set; } = string.Empty;

    /// <summary>N-gram pack files loaded with --ngram-pack.</summary>
    public List<string> NGramPacks { get; set; } = new();

    /// <summary>Memory pack files loaded with --memory-pack (off for a request unless it names one).</summary>
    public List<string> MemoryPacks { get; set; } = new();

    /// <summary>Anything else to pass, as typed (split on spaces, quotes respected).</summary>
    public string ExtraArguments { get; set; } = string.Empty;

    /// <summary>Stop the server when AMQL Studio closes.</summary>
    public bool StopOnExit { get; set; } = true;

    /// <summary>Clusters: accepting joins, the key (protected), capacity, and the other servers.</summary>
    public ClusterSettings Cluster { get; set; } = new();

    [JsonIgnore]
    public string BaseUrl => $"http://127.0.0.1:{Port}";
}

/// <summary>One model the server loads, with what it may override.</summary>
public sealed class ServedModel
{
    public string Path { get; set; } = string.Empty;

    /// <summary>The id requests name it by; empty uses the folder name.</summary>
    public string Id { get; set; } = string.Empty;

    public bool Enabled { get; set; } = true;

    /// <summary>"", "nvfp4", "mxfp4" or "fp16": empty follows the server's default.</summary>
    public string Format { get; set; } = string.Empty;

    /// <summary>Per-model think default (null: the server's).</summary>
    public bool? Think { get; set; }

    public int? MaxTokens { get; set; }
    public double? Temperature { get; set; }
    public double? TopP { get; set; }
    public int? TopK { get; set; }

    /// <summary>A context length other than the model's own ("1M", "512K"); empty keeps it.</summary>
    public string MaxContext { get; set; } = string.Empty;

    /// <summary>Entail adapter folders run beside a chat model.</summary>
    public List<string> Adapters { get; set; } = new();

    [JsonIgnore]
    public string EffectiveId => string.IsNullOrWhiteSpace(Id)
        ? System.IO.Path.GetFileName(Path.TrimEnd('/', '\\'))
        : Id.Trim();
}

public sealed class PlaygroundSettings
{
    public string? Model { get; set; }
    public string SystemPrompt { get; set; } = string.Empty;
    public bool Think { get; set; }
    public double? Temperature { get; set; }
    public int? MaxTokens { get; set; }
}
