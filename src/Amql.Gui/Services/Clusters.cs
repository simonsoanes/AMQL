namespace Amql.Gui.Services;

/// <summary>The app's one <see cref="ClusterModel"/>, over the server it runs or watches and the saved settings,
/// shared by the window and the terminal view.</summary>
public static class Clusters
{
    public static ClusterModel Current { get; } = new(
        AppSettings.Current.Server.Cluster,
        () => ServerController.Instance.IsRunning ? ServerClient.ForRunningServer() : null,
        AppSettings.Folder,
        AppSettings.Current.Save);

    /// <summary>A run of a model as the page knows it: its id on the server and, from the saved setup, its --config entry.</summary>
    public static ClusterRun NewRun(ModelEntry m)
    {
        var served = ServerOptions.Served(AppSettings.Current.Server, m.Path) ?? new ServedModel { Path = m.Path };
        return new ClusterRun(served.EffectiveId, ServerController.ModelEntry(served));
    }
}
