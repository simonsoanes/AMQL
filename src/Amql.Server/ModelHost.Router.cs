namespace Amql.Server;

// The self-train router a model serves with (EntailRouter), kept in its container under adapters/models/<id>/router.
public sealed partial class ModelHost
{
    private readonly object _routerLock = new();
    private EntailRouter? _router;
    private bool _routerRestored;

    /// <summary>Where the model's routers are kept: one folder each, <c>current</c> naming the one served.</summary>
    internal string RouterRoot => System.IO.Path.Combine(ModelAdapters.Root(ContainerFolder, Id), "router");

    /// <summary>The router replies are routed by, or null. The first read loads the one the container names, if any.</summary>
    public EntailRouter? Router
    {
        get
        {
            lock (_routerLock)
            {
                if (!_routerRestored)
                {
                    _routerRestored = true;
                    try
                    {
                        string current = System.IO.Path.Combine(RouterRoot, "current");
                        if (System.IO.File.Exists(current) && System.IO.Path.Combine(RouterRoot, System.IO.File.ReadAllText(current).Trim()) is var dir &&
                            EntailRouter.IsRouter(dir) && Generator?.Batch is not null)
                        {
                            _router = EntailRouter.Load(this, dir);
                            ServerApp.Log($"router: {Id}: serving with {dir}");
                        }
                    }
                    catch (Exception e) when (e is IOException or InvalidDataException or InvalidOperationException or UnauthorizedAccessException)
                    {
                        ServerApp.Log($"router: {Id}: the saved router was not loaded: {e.Message}");
                    }
                }
                return _router;
            }
        }
    }

    /// <summary>Serves with the router in <paramref name="dir"/> (a folder under <see cref="RouterRoot"/>) from the next
    /// request, and names it as current, so it is served again after a restart. The one it replaces is unloaded.</summary>
    internal void SetRouter(string dir)
    {
        var next = EntailRouter.Load(this, dir);
        EntailRouter? old;
        lock (_routerLock)
        {
            _routerRestored = true;
            old = _router;
            _router = next;
        }
        System.IO.File.WriteAllText(System.IO.Path.Combine(RouterRoot, "current"), System.IO.Path.GetFileName(dir));
        old?.Dispose();
        ServerApp.Log($"router: {Id}: now serving with {dir}");
    }

    /// <summary>Stops routing: every Entail adapter runs on every reply again. Returns whether one was served.</summary>
    internal bool RemoveRouter()
    {
        EntailRouter? old;
        lock (_routerLock)
        {
            _routerRestored = true;
            old = _router;
            _router = null;
        }
        string current = System.IO.Path.Combine(RouterRoot, "current");
        if (System.IO.File.Exists(current))
            System.IO.File.Delete(current);
        old?.Dispose();
        return old is not null;
    }
}
