using Amql.Gui.Services;

namespace Amql.Gui.Explorer;

internal static class ServerCatalog
{
    internal sealed record ServerChoice(string Label, string Name, Func<ServerClient> Client)
    {
        public override string ToString() => Label;
    }

    internal sealed record Item(string Label, string Name, bool Container)
    {
        public override string ToString() => Label;
    }


    public static List<ServerChoice> Servers()
    {
        var servers = new List<ServerChoice>();
        if (ServerController.Instance.IsRunning)
        {
            servers.Add(new ServerChoice("This machine's server", "this machine's server", ServerClient.ForRunningServer));
        }
        foreach (var remote in RemoteServers.All)
        {
            var r = remote;
            servers.Add(new ServerChoice($"{r.Label} ({r.Settings.Url})", r.Label, () => r.Client));
        }
        return servers;
    }

    public static async Task<List<Item>> LoadAsync(ServerClient client)
    {
        var models = await client.GetRemoteModelsAsync();
        if (!models.Ok) throw new InvalidOperationException($"The server did not list its models: {models.Error}");
        var store = await client.GetStoreAsync();
        var items = new List<Item>();
        foreach (var m in models.Value!)
        {
            items.Add(new Item($"{m.Id}  ·  {m.Info.State}", m.Id, false));
        }
        if (store.Ok)
        {
            foreach (var c in store.Value!.Containers)
            {
                items.Add(new Item($"Store: {c.Name}  ·  {Format.Bytes(c.Bytes)}" + (c.Models.Count > 0 ? $"  ·  served as {string.Join(", ", c.Models)}" : ""), c.Name, true));
            }
        }
        return items;
    }

    public static ExplorerSource Open(ServerChoice server, Item item) => item.Container
        ? new ServerContainerSource(server.Client(), server.Name, item.Name)
        : new ServerModelSource(server.Client(), server.Name, item.Name);
}
