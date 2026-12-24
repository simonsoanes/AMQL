using System.IO;
using Amql.Vindex3;

namespace Amql.Gui.Services;

/// <summary>What a container can be served as — mirrors amql-server's choice of endpoint.</summary>
public enum ModelKind
{
    Chat,
    Embedding,
    Classifier,
    Decision,
    Diffusion,
    Transcription,
    Speech,
    ImageGeneration,
    /// <summary>A micromodel container (docs/micromodels.md): a small network that learns while it serves.</summary>
    Micromodel,
    Unservable,
}

/// <summary>A container found on disk, and what the server would make of it.</summary>
public sealed class ModelEntry
{
    public required string Path { get; init; }
    public required string Name { get; init; }
    public ModelKind Kind { get; init; }
    public long SizeBytes { get; init; }
    public long? ContextLength { get; init; }

    /// <summary>"nvfp4" / "mxfp4" when the folder name says it is a 4-bit copy.</summary>
    public string? StoredFormat { get; init; }

    /// <summary>A micromodel's shape ("2 → 2, continuous"), else null.</summary>
    public string? MicroShape { get; init; }

    /// <summary>Why the server could not serve it, when <see cref="Kind"/> is Unservable.</summary>
    public string? Problem { get; init; }

    public string KindLabel => Kind switch
    {
        ModelKind.Chat => "Chat",
        ModelKind.Embedding => "Embeddings",
        ModelKind.Classifier => "Classifier",
        ModelKind.Decision => "Decisions",
        ModelKind.Diffusion => "Diffusion",
        ModelKind.Transcription => "Transcription",
        ModelKind.Speech => "Speech",
        ModelKind.ImageGeneration => "Image generation",
        ModelKind.Micromodel => "Micro",
        _ => "Not servable",
    };

    /// <summary>What the model takes in: "text", then each perception component's
    /// modality ("image", "audio", "video") as the container records it. Empty when
    /// it cannot be served.</summary>
    public IReadOnlyList<string> Inputs { get; init; } = [];

    /// <summary>The inputs as one line ("text · image"), or null when none are known.</summary>
    public string? InputsLabel => Inputs.Count == 0 ? null : string.Join(" · ", Inputs);

    public string SizeLabel => Format.Bytes(SizeBytes);

    public string Summary =>
        $"{KindLabel}{(InputsLabel is { } inputs ? " · " + inputs : "")} · {SizeLabel}" +
        (ContextLength is { } c ? $" · {c / 1024}K context" : "") +
        (StoredFormat is { } f ? $" · {f.ToUpperInvariant()}" : "");

    public override string ToString() => Name;
}

/// <summary>
/// Finds containers (folders holding an index.json) under the configured model
/// folders and reads each one's system graph to tell chat, embedding,
/// classifier and decision models apart, the way amql-server does.
/// </summary>
public static class ModelLibrary
{
    private static readonly string[] SkipFolders = { "bin", "obj", "src", "segments", "native", ".git", "node_modules", "tests", "docs" };

    public static Task<List<ModelEntry>> ScanAsync(AppSettings settings) => Task.Run(() =>
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var found = new List<ModelEntry>();
        void Consider(string dir)
        {
            string full;
            try
            {
                full = System.IO.Path.GetFullPath(dir).TrimEnd('\\', '/');
            }
            catch (Exception e) when (e is ArgumentException or NotSupportedException or PathTooLongException)
            {
                return;
            }
            if (seen.Add(full) && File.Exists(System.IO.Path.Combine(full, "index.json")))
            {
                found.Add(Describe(full));
            }
        }

        foreach (var root in settings.ModelFolders)
        {
            Walk(root, 0, Consider);
        }
        foreach (var extra in settings.ExtraModels)
        {
            Consider(extra);
        }
        return found.OrderBy(m => m.Kind == ModelKind.Unservable).ThenBy(m => m.Name, StringComparer.OrdinalIgnoreCase).ToList();
    });

    private static void Walk(string dir, int depth, Action<string> consider)
    {
        if (depth > 2 || !Directory.Exists(dir))
        {
            return;
        }
        if (File.Exists(System.IO.Path.Combine(dir, "index.json")))
        {
            consider(dir);
            return;     // a container's own folders hold no further containers
        }
        try
        {
            foreach (var sub in Directory.EnumerateDirectories(dir))
            {
                string name = System.IO.Path.GetFileName(sub);
                if (name.StartsWith('.') || SkipFolders.Contains(name, StringComparer.OrdinalIgnoreCase))
                {
                    continue;
                }
                Walk(sub, depth + 1, consider);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // unreadable folder
        }
    }

    private static bool SpeaksAlone(SystemGraph graph) =>
        graph.Components.Any(c => c.Role == ComponentRole.Depth && c.Speech is { ValueKind: System.Text.Json.JsonValueKind.Object } facts &&
            !facts.TryGetProperty("context", out _));

    /// <summary>Reads one container's facts. Never throws: a broken container is listed as not servable.</summary>
    public static ModelEntry Describe(string path)
    {
        string name = System.IO.Path.GetFileName(path.TrimEnd('\\', '/'));
        long size = FolderSize(path);
        string? stored = name.Contains("nvfp4", StringComparison.OrdinalIgnoreCase) ? "nvfp4"
            : name.Contains("mxfp4", StringComparison.OrdinalIgnoreCase) ? "mxfp4" : null;
        try
        {
            if (MicroModelView.ShapeOf(path) is { } shape)
            {
                return new ModelEntry { Path = path, Name = name, Kind = ModelKind.Micromodel, SizeBytes = size, MicroShape = shape };
            }
            using var container = Vindex3Container.Open(path);
            if (container.Graph?.Image != null)
            {
                return new ModelEntry { Path = path, Name = name, Kind = ModelKind.ImageGeneration,
                    SizeBytes = size, StoredFormat = stored, Inputs = ["text"] };
            }
            var component = container.Graph?.Components.FirstOrDefault(c => c.Role == ComponentRole.PrimaryText);
            if (component is null)
            {
                return new ModelEntry { Path = path, Name = name, Kind = ModelKind.Unservable, SizeBytes = size, Problem = "no primary text component" };
            }
            var surface = component.Execution;
            bool tokenizer = File.Exists(System.IO.Path.Combine(path, "tokenizer.json"));
            (ModelKind kind, string? problem) = surface switch
            {
                // A speech recogniser or a standalone speech generator is served for /v1/audio, not chat (as the server's
                // own load decides: a speech generator that reads a text model's state is part of that chat model).
                _ when SpeaksAlone(container.Graph!) => (ModelKind.Speech, null),
                _ when Amql.Inference.Audio.AudioPlan.Build(container, out _) is { Transcription: not null } => (ModelKind.Transcription, null),
                { Encoder.Architecture: "ModernBertModel", OptionMarker: not null } => (ModelKind.Decision, null),
                { Encoder.Architecture: "ModernBertModel" } => (ModelKind.Unservable, "encoder without an option-marker head"),
                { Classifier: not null } => tokenizer ? (ModelKind.Classifier, null) : (ModelKind.Unservable, "no tokenizer.json"),
                _ when !tokenizer => (ModelKind.Unservable, "no tokenizer.json"),
                { Embedding: not null } => (ModelKind.Embedding, null),
                { Diffusion: not null } => (ModelKind.Diffusion, (string?)"masked diffusion runs from the CLI, not the server"),
                _ when !HasChatTemplate(path) => (ModelKind.Unservable, "no chat template"),
                _ => (ModelKind.Chat, null),
            };
            return new ModelEntry
            {
                Path = path, Name = name, Kind = kind, Problem = problem, SizeBytes = size,
                ContextLength = surface?.ContextLength, StoredFormat = stored,
                Inputs = kind is ModelKind.Unservable ? [] : ModelInputs.Of(container.Graph!),
            };
        }
        catch (Exception e)
        {
            return new ModelEntry { Path = path, Name = name, Kind = ModelKind.Unservable, SizeBytes = size, Problem = e.Message };
        }
    }

    private static bool HasChatTemplate(string path) =>
        File.Exists(System.IO.Path.Combine(path, "chat_template.jinja")) ||
        File.Exists(System.IO.Path.Combine(path, "chat_template.json")) ||   // as the server's ChatTemplate reads it
        (File.Exists(System.IO.Path.Combine(path, "tokenizer_config.json")) &&
         File.ReadAllText(System.IO.Path.Combine(path, "tokenizer_config.json")).Contains("chat_template", StringComparison.Ordinal));

    private static long FolderSize(string path)
    {
        try
        {
            return new DirectoryInfo(path).EnumerateFiles("*", SearchOption.AllDirectories).Sum(f => f.Length);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return 0;
        }
    }
}

/// <summary>Small display helpers.</summary>
public static class Format
{
    public static string Bytes(long bytes) => bytes switch
    {
        >= 1L << 30 => $"{bytes / (double)(1L << 30):0.0} GB",
        >= 1L << 20 => $"{bytes / (double)(1L << 20):0} MB",
        >= 1L << 10 => $"{bytes / 1024.0:0} KB",
        _ => $"{bytes} B",
    };

    public static string Duration(TimeSpan t) => t.TotalSeconds switch
    {
        < 1 => $"{t.TotalMilliseconds:0} ms",
        < 60 => $"{t.TotalSeconds:0.0} s",
        < 3600 => $"{(int)t.TotalMinutes}m {t.Seconds:00}s",
        _ => $"{(int)t.TotalHours}h {t.Minutes:00}m",
    };
}
