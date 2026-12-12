using System.Net;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Server;

// The seam between amql-server and the tensor-parallel engine (docs/tensor-parallel.md, "Nodes and
// transport"). The server keeps the models, their states, the routes and the keys; a backend forms
// and releases clusters and runs this host's node endpoint. The engine's backend is TpClusterBackend;
// ClusterBackends.Create is the one line that picks it.

/// <summary>A key nodes prove to each other (HMAC-SHA256 challenge and response; the secret is never
/// sent). <see cref="ToString"/> names it and never shows the secret, so a key in a log line or a
/// JSON document cannot leak it by accident.</summary>
public sealed class ClusterKey
{
    public string Name { get; }

    /// <summary>The shared secret's bytes (UTF-8 of the text it was given as).</summary>
    public byte[] Secret { get; }

    public ClusterKey(string name, string secret)
    {
        if (string.IsNullOrEmpty(secret))
        {
            throw new ArgumentException("a cluster key needs a secret", nameof(secret));
        }
        Name = name;
        Secret = System.Text.Encoding.UTF8.GetBytes(secret);
    }

    public override string ToString() => $"cluster key '{Name}'";
}

/// <summary>The keys this host accepts joins with, set at start (<c>--cluster-key</c>,
/// <c>AMQL_CLUSTER_KEY</c>) and at run time (<c>PUT /v1/cluster/key</c>). A node with none refuses
/// every join. Named keys let groups that do not trust each other overlap on a node; the unnamed key
/// is <see cref="DefaultName"/>.</summary>
public sealed class ClusterKeyRing
{
    public const string DefaultName = "default";
    private readonly Dictionary<string, ClusterKey> _keys = new(StringComparer.Ordinal);

    /// <summary>Raised after any key is set or cleared (the backend may drop pending joins).</summary>
    public event Action? Changed;

    public void Set(ClusterKey key)
    {
        lock (_keys)
        {
            _keys[key.Name] = key;
        }
        Changed?.Invoke();
    }

    /// <summary>Clears one key, or every key when <paramref name="name"/> is null; whether any was removed.</summary>
    public bool Clear(string? name)
    {
        bool removed;
        lock (_keys)
        {
            removed = name is null ? _keys.Count > 0 : _keys.ContainsKey(name);
            if (name is null)
            {
                _keys.Clear();
            }
            else
            {
                _keys.Remove(name);
            }
        }
        if (removed)
        {
            Changed?.Invoke();
        }
        return removed;
    }

    public ClusterKey? Get(string name)
    {
        lock (_keys)
        {
            return _keys.GetValueOrDefault(name);
        }
    }

    /// <summary>Every key a joining coordinator may prove (a snapshot).</summary>
    public IReadOnlyList<ClusterKey> Keys
    {
        get
        {
            lock (_keys)
            {
                return _keys.Values.ToList();
            }
        }
    }

    /// <summary>The keys' names, for reports: never their secrets.</summary>
    public IReadOnlyList<string> Names => Keys.Select(k => k.Name).Order(StringComparer.Ordinal).ToList();
}

/// <summary>One other node of a model's distribution: its cluster endpoint and, optionally, the bytes
/// it gives this model (null: what that node offers by default).</summary>
public sealed record ClusterPeer(string Address, long? Capacity);

/// <summary>What the server hands the backend to let this host act as a node.</summary>
/// <param name="Listen">The cluster endpoint to open (<c>--cluster-listen</c>).</param>
/// <param name="Keys">The keys a joining coordinator must prove one of; read at each join.</param>
/// <param name="DefaultCapacity">Bytes this node offers a cluster that does not say (<c>--cluster-capacity</c>);
/// null: the device's free memory when the join arrives, less a reserve.</param>
/// <param name="Host">The server's side: making room by unloading idle local models.</param>
/// <param name="DeviceGate">The process-wide device lock (<see cref="ModelHost.DeviceGate"/>). Shard work
/// on this host takes it around each device call, as the batch scheduler does, and never holds it while
/// waiting on a link (a peer may be waiting on this host for the same lock's owner). The engine takes and
/// lets it go through <see cref="ModelHost.DeviceTurns"/>, which knows which thread holds it.</param>
public sealed record ClusterNodeOptions(IPEndPoint Listen, ClusterKeyRing Keys, long? DefaultCapacity, IClusterHost Host,
    SemaphoreSlim DeviceGate)
{
    /// <summary>Folders a coordinator's container is looked for in by its folder name when its path does not exist
    /// here (the model store, <c>--model-store</c>).</summary>
    public IReadOnlyList<string> ContainerRoots { get; init; } = [];
}

/// <summary>What the server offers a backend acting as a member.</summary>
public interface IClusterHost
{
    /// <summary>Unloads the least recently used local model with no request in flight (never a
    /// distributed one) and returns its id, or null when there is none left to unload. The model stays
    /// listed and reloads on its next request. The backend calls it until its device has the room a
    /// join agreed to give.</summary>
    Task<string?> UnloadIdleModelAsync(CancellationToken cancel);
}

/// <summary>What forming a cluster for one model needs.</summary>
/// <param name="ModelId">The model's id on this host (for reports and log lines).</param>
/// <param name="ContainerPath">The container this host loads (after any 4-bit copy is resolved); every
/// node must hold the same container (the handshake compares their identity).</param>
/// <param name="Context">The context extension the model runs with, if any.</param>
/// <param name="PlannedContext">Tokens of KV cache to plan each node's shard for; null: the model's own.</param>
/// <param name="Peers">The other nodes, in order (this host is the coordinator, node 0).</param>
/// <param name="CoordinatorCapacity">Bytes this host gives the model; null: its default.</param>
/// <param name="Key">The key every node must prove.</param>
/// <param name="DeviceGate">As <see cref="ClusterNodeOptions.DeviceGate"/>, for the coordinator's own shard.</param>
public sealed record ClusterFormRequest(string ModelId, string ContainerPath, ContextExtension? Context, int? PlannedContext,
    IReadOnlyList<ClusterPeer> Peers, long? CoordinatorCapacity, ClusterKey Key, SemaphoreSlim DeviceGate)
{
    /// <summary>This server's name for itself that stays the same across its restarts (<see cref="ModelRegistry.Lineage"/>):
    /// a node still holding this model's shard from the server's previous life frees it at the next join.</summary>
    public string? Lineage { get; init; }

    /// <summary>The weight patch every node's shard is built under (the model's LoRA adapters, composed:
    /// <see cref="ModelHost.DistributedLoraPatch"/>); null for none. The backend sends it to the nodes.</summary>
    public WeightPatch? Patch { get; init; }
}

/// <summary>What a probe of one node found, without joining it (<c>POST /v1/cluster/probe</c>, and each
/// attempt to form a waiting model's cluster).</summary>
public sealed record ClusterProbe(string Address, bool Reachable, bool? KeyOk, string? Version, bool? SameBuild, string? Device,
    long? FreeBytes, long? CapacityBytes, bool? HasContainer, string? Error)
{
    /// <summary>A refusal that waiting will not heal: another key, another build, another or no container.</summary>
    public bool Refused => KeyOk == false || SameBuild == false || HasContainer == false;

    /// <summary>The node's state as a waiting model reports it.</summary>
    public string State => !Reachable && KeyOk is null ? "unreachable" : Refused || Error is not null ? "refused" : "ready";
}

/// <summary>The shard plan a distribution would get, made by asking its nodes what they offer (no join).</summary>
public sealed record ClusterPlanPreview(JsonNode Plan, string Text, IReadOnlyList<long> Bytes, IReadOnlyList<long> Capacities);

/// <summary>One node of a formed cluster as the coordinator sees it.</summary>
/// <param name="State">"ready", "loading", "lost" … (the backend's words).</param>
public sealed record ClusterNodeState(string Address, string State, long BytesHeld, long? Capacity);

/// <summary>A model's shards, formed across its nodes, as the coordinator holds it.</summary>
public interface IDistributedModel : IAsyncDisposable
{
    /// <summary>The shard plan, as a JSON document (what each node holds of each layer).</summary>
    JsonNode PlanJson { get; }

    /// <summary>The shard plan as text, as <c>--tp-plan</c> prints it.</summary>
    string PlanText { get; }

    /// <summary>Each node's state now, the coordinator first.</summary>
    IReadOnlyList<ClusterNodeState> Nodes { get; }

    /// <summary>The engine the model host uses in place of its local GPU engine: the session for the
    /// planned component, whose device engine runs the coordinator's shard and the exchanges. The host
    /// builds its generator (tokenizer, template, adapters, batch scheduler) over it as for a local model,
    /// and disposes the session when the model unloads, before <see cref="ReleaseAsync"/>.</summary>
    DecodeSession CreateSession(ComponentOpPlan plan, OperandStore store);

    /// <summary>Raised once when the cluster ends without being released from here: a node's link dropped,
    /// a member left (<c>DELETE</c> of its membership), a node failed. The argument is the reason. The
    /// server then unloads the model (after its requests in flight) and marks it failed with the reason.</summary>
    event Action<string>? Ended;

    /// <summary>Frees the model's shards on every node; nothing else on them is touched.</summary>
    Task ReleaseAsync(CancellationToken cancel);

    /// <summary>Whether the model must be served by the batch scheduler: its engine waits on links,
    /// which only the scheduler's device calls let the device lock go around (a model served a request
    /// at a time holds the lock for the whole request). The server then refuses a load that would
    /// not batch (<c>--no-batch</c>, an adapter that cannot run once per request).</summary>
    bool RunsOnBatchScheduler => false;
}

/// <summary>A cluster this host is a member of (it holds a shard for another host's model).</summary>
/// <param name="Id">The membership's id on this host (<c>DELETE /v1/cluster/memberships/{id}</c>).</param>
/// <param name="Model">The model's identity as the coordinator gave it (id and container identity).</param>
public sealed record ClusterMembership(string Id, string Model, string ContainerIdentity, string Coordinator, long BytesHeld,
    long? Capacity, string KeyName, DateTimeOffset Since);

/// <summary>Forms and releases clusters for this host's models, and runs its node endpoint.</summary>
public interface IClusterBackend : IAsyncDisposable
{
    /// <summary>Whether this build has a cluster engine at all; false makes every cluster route answer
    /// 501 <c>cluster_not_available</c>.</summary>
    bool Available { get; }

    /// <summary>Opens the node endpoint, so other hosts' coordinators can join this host. Called once, at
    /// start, only with <c>--cluster-listen</c>: without it the server never opens a cluster port.</summary>
    Task StartNodeAsync(ClusterNodeOptions options, CancellationToken cancel);

    /// <summary>The address the node endpoint listens on, once started; null when it is not.</summary>
    string? Listening { get; }

    /// <summary>Connects to the peers, proves the key, agrees the container and the shard plan, and loads
    /// every node's shard. Throws (<see cref="ClusterException"/> with the numbers) when a node refuses,
    /// cannot be reached, or the model does not fit the capacities.</summary>
    Task<IDistributedModel> FormAsync(ClusterFormRequest request, CancellationToken cancel);

    /// <summary>The clusters this host is a member of now.</summary>
    IReadOnlyList<ClusterMembership> Memberships { get; }

    /// <summary>Leaves a membership: frees its shard here, and the cluster ends (its coordinator sees
    /// <see cref="IDistributedModel.Ended"/>). False when there is no such membership.</summary>
    Task<bool> LeaveAsync(string membershipId, CancellationToken cancel);

    /// <summary>Raised when a membership ends: released by its coordinator, left from here, its link
    /// dropped or its coordinator gone (after the timeout). Arguments: the membership and the reason.</summary>
    event Action<ClusterMembership, string>? MembershipEnded;

    /// <summary>Asks each node what it is (reachable, key, build, device, free memory, whether it holds
    /// <paramref name="containerPath"/>) without joining it. Null when this backend cannot probe; the
    /// server then forms without probing first.</summary>
    Task<IReadOnlyList<ClusterProbe>?> ProbeAsync(IReadOnlyList<string> addresses, ClusterKey key, string? containerPath, CancellationToken cancel) =>
        Task.FromResult<IReadOnlyList<ClusterProbe>?>(null);

    /// <summary>The shard plan <paramref name="request"/> would form, from what its nodes offer now; nothing
    /// is joined or loaded. Throws <see cref="ClusterException"/> when a node cannot be asked.</summary>
    Task<ClusterPlanPreview> PlanAsync(ClusterFormRequest request, CancellationToken cancel) =>
        throw new NotSupportedException("this cluster backend makes no plans without forming");
}

/// <summary>A cluster could not be formed or used; the message carries the numbers.</summary>
/// <param name="Lasting">Waiting will not heal it (another build, a container that differs, a key a node does
/// not hold, a setting of this host): the server retries at its slowest rate and reports it as a refusal.</param>
/// <param name="Node">The node it concerns (its address as the distribution gives it), when one does.</param>
public sealed class ClusterException(string message, bool lasting = false, string? node = null) : Exception(message)
{
    public bool Lasting { get; } = lasting;
    public string? Node { get; } = node;
}

/// <summary>The backend of a build with no cluster engine: every cluster route answers 501, and the
/// server behaves exactly as it did before clusters existed.</summary>
public sealed class NoClusterBackend(string? reason = null) : IClusterBackend
{
    public const string Why = "this build of amql-server has no cluster engine";

    /// <summary>Why there is no engine here (<see cref="Why"/> unless the server says more, e.g. no CUDA device).</summary>
    public string Reason { get; } = reason is null ? Why : $"{Why}: {reason}";

    /// <summary>Why <paramref name="backend"/> offers no clusters.</summary>
    public static string ReasonOf(IClusterBackend backend) => (backend as NoClusterBackend)?.Reason ?? Why;

    public bool Available => false;
    public string? Listening => null;
    public IReadOnlyList<ClusterMembership> Memberships => Array.Empty<ClusterMembership>();

    public event Action<ClusterMembership, string>? MembershipEnded
    {
        add { }
        remove { }
    }

    public Task StartNodeAsync(ClusterNodeOptions options, CancellationToken cancel) => throw new NotSupportedException(Reason);
    public Task<IDistributedModel> FormAsync(ClusterFormRequest request, CancellationToken cancel) => throw new NotSupportedException(Reason);
    public Task<bool> LeaveAsync(string membershipId, CancellationToken cancel) => throw new NotSupportedException(Reason);
    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}

/// <summary>Picks the cluster backend. The one place the engine is wired in.</summary>
public static class ClusterBackends
{
    /// <summary>The tensor-parallel engine when this process can run it (a CUDA device and the native
    /// library), else <see cref="NoClusterBackend"/>: every cluster route then answers 501.</summary>
    public static IClusterBackend Create() => TpClusterBackend.EngineAvailable(out var why) ? new TpClusterBackend() : new NoClusterBackend(why);
}
