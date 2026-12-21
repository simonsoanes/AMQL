namespace Amql.Server;

/// <summary>
/// The models a server starts with: its start settings (<c>--config</c>, containers on the command line, a provisioned
/// config) with the state file's run-time changes over them, listed and loaded in order. Program.cs calls this; the tests
/// call the same function, so the start path they check is the one a server runs.
/// </summary>
public static class ServerStart
{
    /// <summary>Lists and loads the start models. Answers an exit code when the start must stop (a start model that does
    /// not load, or models that serve nothing at all), and the hosts of the weight models loaded.</summary>
    public static async Task<(int? Exit, List<ModelHost> Models)> LoadStartModelsAsync(ModelRegistry registry, IReadOnlyList<ConfiguredModel> containers,
        ServerState? state, IReadOnlySet<string> provisionedNotWanted, TextWriter output, TextWriter error)
    {
        var startOrder = new List<(ServedModel Model, bool FromStart, bool Load)>();
        foreach (var spec in containers)
        {
            if (state?.RemovedConfig.Contains(spec.Id) == true)
            {
                output.WriteLine($"  {spec.Id}: deleted at run time before the last stop (state file); not listed");
                registry.ForgetStart(spec.Id);
                continue;
            }
            var served = registry.AddFromStart(spec);
            var entry = state?.Models.FirstOrDefault(e => e.Id == spec.Id && e.FromConfig);
            if (entry?.Spec is { } changed)
            {
                registry.Respec(served, changed);
            }
            startOrder.Add((served, entry?.Spec is null, entry?.Wanted ?? !provisionedNotWanted.Contains(spec.Id)));
        }
        foreach (var entry in state?.Models ?? [])
        {
            if (entry.FromConfig)
            {
                if (containers.All(c => c.Id != entry.Id))
                {
                    output.WriteLine($"  {entry.Id}: in the state file as a start model, no longer in the start settings; not listed");
                }
                continue;
            }
            if (registry.Find(entry.Id) is not null)
            {
                error.WriteLine($"  {entry.Id}: in the state file and the start settings; the start settings' kept");
                continue;
            }
            startOrder.Add((registry.Add(entry.Spec!), false, entry.Wanted));
        }
        var models = new List<ModelHost>();
        int micromodels = 0;
        foreach (var (served, fromStart, load) in startOrder)
        {
            if (!load)
            {
                output.WriteLine(provisionedNotWanted.Contains(served.Id)
                    ? $"  {served.Id}: listed, not loaded (not wanted in the provisioning manifest; POST /v1/models/{served.Id}/load)"
                    : $"  {served.Id}: listed, not loaded (unloaded at run time before the last stop)");
                continue;
            }
            try
            {
                await registry.LoadAsync(served, CancellationToken.None);
            }
            catch (ApiException e)
            {
                // A distributed model never stops the start: it waits for its nodes and is tried in the background.
                if (served.Spec.Distribution is not null)
                {
                    error.WriteLine($"  {served.Id}: waiting for its cluster ({served.Error ?? e.Message}); tried again in the background");
                    continue;
                }
                if (!fromStart)
                {
                    error.WriteLine($"  {served.Id}: {served.Error ?? e.Message} (from the state file; left unloaded)");
                    continue;
                }
                error.WriteLine($"{served.Id}: {served.Error ?? e.Message}");
                return (1, models);
            }
            if (served.IsMicromodel || served.Host is null)
            {
                // A micromodel has no weight host: it is open in the server's micromodel host (/amql/micromodels).
                output.WriteLine($"  {served.Id}: micromodel");
                micromodels++;
                continue;
            }
            var host = served.Host;
            output.WriteLine($"  {served.Id}: {(host.Capabilities == Capability.None ? "no endpoint" : string.Join(", ", ServerApp.CapabilityNames(host.Capabilities)))}");
            foreach (var note in host.Notes)
            {
                output.WriteLine($"    note: {note}");
            }
            models.Add(host);
        }
        if (micromodels == 0 && models.Count > 0 && models.All(m => m.Capabilities == Capability.None))
        {
            error.WriteLine("none of the containers can serve an endpoint");
            return (2, models);
        }
        return (null, models);
    }
}
