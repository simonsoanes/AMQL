namespace Amql.Server;

public sealed partial class ModelRegistry
{
    /// <summary>How often loaded models are checked for having sat idle past their <c>idle_minutes</c>.</summary>
    public static readonly TimeSpan IdleCheck = TimeSpan.FromSeconds(30);

    // What the server was told, else what the container carries.
    private static double? IdleMinutesOf(ServedModel m) => m.Spec.IdleMinutes ?? m.Host?.Settings.Number("idle_minutes");

    private readonly Timer _idleTimer;
    private int _releasing;

    /// <summary>Unloads every local model whose <c>idle_minutes</c> have passed since its last request
    /// ended. The next request loads it again (it waits for that load). Returns the ids unloaded.</summary>
    public async Task<IReadOnlyList<string>> ReleaseIdleAsync(DateTime? now = null)
    {
        if (_disposing || Interlocked.Exchange(ref _releasing, 1) == 1)
        {
            return [];
        }
        var released = new List<string>();
        try
        {
            var at = now ?? DateTime.UtcNow;
            foreach (var m in Models)
            {
                bool due;
                lock (m.Sync)
                {
                    // a micromodel is never released for idleness: its streams hold no lease, and it learns between requests
                    due = IdleMinutesOf(m) is > 0 and var minutes && m.State == ModelState.Loaded && m.Cluster is null && m.Host is not null &&
                          m.InFlight == 0 && !m.Host.HotTrains && at - m.LastUsedUtc >= TimeSpan.FromMinutes(minutes);
                }
                if (!due)
                {
                    continue;
                }
                try
                {
                    await UnloadAsync(m, ifIdle: true, CancellationToken.None);
                    Log($"{m.Id}: unloaded after {IdleMinutesOf(m):0.#} minutes idle; the next request loads it again");
                    released.Add(m.Id);
                }
                catch (ApiException e) when (e.Code == "model_busy")
                {
                    // A request arrived meanwhile.
                }
                catch (Exception e)
                {
                    Log($"{m.Id}: unloading an idle model failed: {e.Message}");
                }
            }
        }
        finally
        {
            Volatile.Write(ref _releasing, 0);
        }
        return released;
    }
}
