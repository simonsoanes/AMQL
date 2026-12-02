using System.ComponentModel;
using Amql.Gui.Services;

namespace Amql.Gui.Pages;

// The Clusters card for this machine's own server (docs/tensor-parallel.md, "The GUI"): the card itself is
// ClusterCard, shared with each remote server's page; here it is given this server's model and its settings.
public partial class ServerPage
{
    private readonly ClusterModel _cluster = Clusters.Current;

    private void InitClusters()
    {
        ClusterCard.Attach(_cluster, () => ServerController.Instance.IsRunning, Changed);
        ServerController.Instance.PropertyChanged += OnServerChangedForClusters;
    }

    private void OnServerChangedForClusters(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName == nameof(ServerController.State))
        {
            ClusterCard.UpdatePolling();
        }
    }

    private void RunAcrossServers(ModelEntry m) => ClusterCard.RunAcrossServers(Clusters.NewRun(m));
}
