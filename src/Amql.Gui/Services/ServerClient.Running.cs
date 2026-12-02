namespace Amql.Gui.Services;

// Kept apart from ServerClient.cs so that the client compiles without the app's server controller
// (tests/Amql.Tests links ServerClient.cs and ServerClient.Cluster.cs).
public sealed partial class ServerClient
{
    public static ServerClient ForRunningServer() =>
        new(ServerController.Instance.BaseUrl, ServerController.Instance.ApiKey);
}
