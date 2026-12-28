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

    /// <summary>The environment variable that moves Studio's settings and histories to another folder (a text UI
    /// snapshot run, a test): empty or unset, the usual %LOCALAPPDATA%\AMQL Studio.</summary>
    public const string FolderVariable = "AMQL_STUDIO_SETTINGS";

    public static string Folder { get; } = Environment.GetEnvironmentVariable(FolderVariable) is { Length: > 0 } folder
        ? Path.GetFullPath(folder)
        : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "AMQL Studio");

    private static string FilePath => Path.Combine(Folder, "settings.json");

    /// <summary>The settings for this run of the app.</summary>
    public static AppSettings Current { get; } = Load();

    /// <summary>Folders scanned for containers (each scanned two levels deep).</summary>
    public List<string> ModelFolders { get; set; } = new();

    /// <summary>Containers added one at a time, outside the scanned folders.</summary>
    public List<string> ExtraModels { get; set; } = new();

    public ServerProfile Server { get; set; } = new();

    /// <summary>amql-servers on other machines this app manages, each with a page of its own.</summary>
    public List<RemoteServerSettings> RemoteServers { get; set; } = new();

    public PlaygroundSettings Playground { get; set; } = new();

    /// <summary>The Train page: its form as last left, and where runs are kept.</summary>
    public TrainingPageSettings Training { get; set; } = new();

    /// <summary>The Tokenizer page: its form as last left, and the runs it started.</summary>
    public Tokenizing.TokenizerPageSettings Tokenizer { get; set; } = new();

    /// <summary>The Classify page: data files, the rules (file and working copy), server, model and where runs are kept.</summary>
    public Amql.Gui.Classify.ClassifyPageSettings Classify { get; set; } = new();

    /// <summary>The Validate page: its form as last left, and where validations are kept.</summary>
    public Training.ValidatePageSettings Validate { get; set; } = new();

    /// <summary>The Drafter page on its own: its form as last left (never a token), and where its runs are kept.</summary>
    public Training.DrafterPageSettings Drafter { get; set; } = new();

    /// <summary>The Pipeline page: where pipelines are kept, the one open and those opened lately.</summary>
    public Pipeline.PipelinePageSettings Pipeline { get; set; } = new();

    /// <summary>The Persona page: the model, the spec, the profiles shown, the judge and where its actions run.</summary>
    public Amql.Gui.Persona.PersonaPageSettings Persona { get; set; } = new();

    /// <summary>The local Ariadne coding agent: consent to download it, and the model and folder last used.</summary>
    public AriadneSettings Ariadne { get; set; } = new();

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
        // Outside a checkout, the workspace's containers folder (CommandForms.ContainersFolder
        // suggests it for new containers), so what Studio makes there is listed.
        fresh.ModelFolders.Add(ToolLocator.RepoRoot ?? Path.Combine(ToolLocator.Workspace, "containers"));
        return fresh;
    }

    public void Save()
    {
        if (SettingsWrites.Off)
        {
            return;         // a snapshot run: nothing it does is kept
        }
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

public sealed class PlaygroundSettings
{
    public string? Model { get; set; }
    public string SystemPrompt { get; set; } = string.Empty;
    public bool Think { get; set; }
    public double? Temperature { get; set; }
    public int? MaxTokens { get; set; }
}

public sealed class AriadneSettings
{
    /// <summary>True once the person agreed to download and run Ariadne.Desktop.</summary>
    public bool DownloadAccepted { get; set; }

    /// <summary>Where the Windows bundle comes from.</summary>
    public string DownloadUrl { get; set; } = AriadneAgent.DefaultDownloadUrl;

    public string? Model { get; set; }

    /// <summary>The remote server last used (its id), or null for this computer's server.</summary>
    public string? ServerId { get; set; }

    /// <summary>The folder the agent works in.</summary>
    public string? Folder { get; set; }
}
