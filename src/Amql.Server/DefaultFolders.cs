using Amql.Inference.DynamicAdapters;

namespace Amql.Server;

/// <summary>Where the server keeps containers and training runs when it is not told (docs/server.md, "The model
/// store" and "Training runs"): with the containers it serves, so both work on a server started with just a model.</summary>
internal static class DefaultFolders
{
    /// <summary>The folder of training runs in the model store; its dot keeps it out of the store's listing.</summary>
    public const string TrainRunsFolder = ".train-runs";

    /// <summary>The model store when none is named: the folder the first model's container is in, else
    /// <c>containers</c> beside the state file, else in the user's local application data.</summary>
    public static string ModelStore(IEnumerable<string> containers, string? statePath) =>
        containers.Select(c => Path.GetDirectoryName(Path.GetFullPath(c).TrimEnd('/', '\\'))).OfType<string>().FirstOrDefault()
        ?? Path.Combine(StateFolder(statePath), "containers");

    /// <summary>The training runs' folder when none is named.</summary>
    public static string TrainRuns(string modelStore) => Path.Combine(modelStore, TrainRunsFolder);

    /// <summary>Where training runs went before they were kept with the containers.</summary>
    public static string FormerTrainRuns(string? statePath) => Path.Combine(StateFolder(statePath), "train-runs");

    /// <summary>Where dynamic adapters went on a server with no model store, before they were kept in the containers.</summary>
    public static string FormerDynamicAdapters(string? statePath) => Path.Combine(StateFolder(statePath), DynamicAdapterStore.Folder);

    private static string StateFolder(string? statePath) => statePath is not null ? Path.GetDirectoryName(Path.GetFullPath(statePath))!
        : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "amql");
}
