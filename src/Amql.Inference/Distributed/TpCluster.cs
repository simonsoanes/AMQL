using System.Net;
using System.Security.Cryptography;
using System.Text.Json;
using Amql.Cluster.Transport;
using Amql.Vindex3;

namespace Amql.Inference.Distributed;

/// <summary>A node to join: its cluster endpoint and, optionally, what it is to give this model.</summary>
public sealed class TpPeer
{
    public required EndPoint EndPoint { get; init; }

    /// <summary>Bytes the node gives this model; null takes what the node offers (its free
    /// device memory less a reserve, or its configured default).</summary>
    public long? CapacityBytes { get; init; }

    public override string ToString() => EndPoint.ToString() ?? "?";
}

/// <summary>How the coordinator forms and runs a cluster.</summary>
public sealed class TpClusterOptions
{
    /// <summary>The container component to run.</summary>
    public string Component { get; init; } = "target";

    /// <summary>What the coordinator gives the model; null is its free device memory less
    /// <see cref="ReserveBytes"/>.</summary>
    public long? CoordinatorCapacityBytes { get; init; }

    public long ReserveBytes { get; init; } = 3L << 29;

    /// <summary>The KV format every node stores; null is <see cref="GpuEngine.RequestedKvFormat"/>.</summary>
    public string? KvFormat { get; init; }

    /// <summary>Sequences planned for at the planned context each.</summary>
    public int PlannedSequences { get; init; } = 1;

    public LinkOptions? Link { get; init; }

    /// <summary>How long a worker may take over one reply before the cluster is failed.</summary>
    public TimeSpan ReplyTimeout { get; init; } = TimeSpan.FromSeconds(120);

    /// <summary>How often an idle coordinator pings its workers (they release a silent
    /// coordinator's shards after their own timeout).</summary>
    public TimeSpan Heartbeat { get; init; } = TimeSpan.FromSeconds(10);

    public TimeSpan ConnectTimeout { get; init; } = TimeSpan.FromSeconds(30);

    public Action<string>? Log { get; init; }
}

/// <summary>A node of a formed cluster, for status.</summary>
public sealed record TpNodeStatus(int Node, string Address, string Name, long CapacityBytes, long Bytes, string Link);

/// <summary>
/// The coordinator's handle on a model spread over nodes (docs/tensor-parallel.md):
/// <see cref="FormAsync"/> connects to each node, proves and checks the shared key, agrees
/// the container's identity and the shard plan, has every node load its shard from its own
/// copy, and builds the coordinator's engine, which is an ordinary <see cref="GpuEngine"/>
/// (<see cref="Engine"/>) that runs the model across the nodes. Disposing it frees every
/// node's shards.
/// </summary>
/// <remarks>
/// A distributed engine goes wherever a <see cref="GpuEngine"/> does: hand it to a
/// <see cref="DecodeSession"/> with <see cref="OpenSession"/>
/// (<see cref="DecodeSession.UseDeviceEngine"/>), or use it directly (NewSequence, Prefill,
/// StepInPlace, batches). What it cannot do it refuses by name: paging marks out, reading KV
/// rows, drafting (no drafter or MTP head is loaded), calibration, taps, vision, plans that
/// run by visit.
/// </remarks>
public sealed partial class TpCluster : IAsyncDisposable, IDisposable
{
    private readonly TpCoordinatorLinks _links;
    private bool _disposed;

    private TpCluster(Guid id, Vindex3Container container, OperandStore store, ComponentOpPlan full, ShardPlan plan,
        TpCoordinatorLinks links, GpuEngine engine, IReadOnlyList<TpNodeStatus> nodes)
    {
        Id = id;
        Container = container;
        Store = store;
        FullPlan = full;
        Plan = plan;
        _links = links;
        Engine = engine;
        Nodes = nodes;
    }

    public Guid Id { get; }
    public Vindex3Container Container { get; }
    public OperandStore Store { get; }
    public ComponentOpPlan FullPlan { get; }
    public ShardPlan Plan { get; }

    /// <summary>The coordinator's engine: the model across every node.</summary>
    public GpuEngine Engine { get; }

    public IReadOnlyList<TpNodeStatus> Nodes { get; }

    /// <summary>Whether a node has failed (every operation then throws).</summary>
    public Exception? Fault => _links.Faulted;

    /// <summary>Operator exchanges so far and their mean round trip (input out, last partial in).</summary>
    public (long Count, double MeanMicroseconds) ExchangeStats => _links.ExchangeStats;

    public void ResetExchangeStats() => _links.ResetStats();

    /// <summary>A session over the distributed engine (the cluster keeps owning the engine).</summary>
    public DecodeSession OpenSession()
    {
        var session = new DecodeSession(FullPlan, Store);
        session.UseDeviceEngine(Engine, owns: false);
        return session;
    }

    /// <summary>Stored bytes of a tensor and its block scales, as the planner counts them.</summary>
    public static Func<OperandRef, long> StoredBytes(OperandStore store) => operand =>
    {
        try
        {
            if (!store.ContainsTensor(operand.ObjectId, operand.TensorName))
            {
                return 0;
            }
            long bytes = store.StoredLength(operand.ObjectId, operand.TensorName);
            string scale = operand.TensorName + "_scale";
            if (store.ContainsTensor(operand.ObjectId, scale))
            {
                bytes += store.StoredLength(operand.ObjectId, scale);
            }
            return bytes;
        }
        catch (ContainerException)
        {
            return 0;
        }
    };

    /// <summary>Connects to the nodes, checks the key and the container, and returns the
    /// shard plan they would form, without loading anything (<c>--tp-plan</c>).</summary>
    public static async Task<ShardPlan> PlanAsync(string containerPath, TpClusterOptions options, IReadOnlyList<TpPeer> peers, string key,
        long plannedContext, CancellationToken ct = default)
    {
        using var container = Vindex3Container.Open(containerPath);
        using var store = container.CreateOperandStore();
        var full = Planner.Plan(container, options.Component, store);
        var connected = await ConnectAllAsync(containerPath, options, peers, key, ct).ConfigureAwait(false);
        try
        {
            return BuildPlan(full, store, options, connected, plannedContext);
        }
        finally
        {
            foreach (var p in connected)
            {
                p.Control.Dispose();
                await p.Link.DisposeAsync().ConfigureAwait(false);
            }
        }
    }

    /// <summary>
    /// Forms a cluster for the model in <paramref name="containerPath"/> over this process
    /// (node 0, the coordinator) and <paramref name="peers"/>, planned for
    /// <paramref name="plannedContext"/> positions a sequence.
    /// </summary>
    public static async Task<TpCluster> FormAsync(string containerPath, TpClusterOptions options, IReadOnlyList<TpPeer> peers, string key,
        long plannedContext, CancellationToken ct = default)
    {
        if (string.IsNullOrEmpty(key))
        {
            throw new TpException("a cluster needs a shared key (--tp-key or AMQL_CLUSTER_KEY)");
        }
        var container = Vindex3Container.Open(containerPath);
        OperandStore? store = null;
        var connected = new List<TpPeerLink>();
        TpCoordinatorLinks? links = null;
        Amql.Cluster.Memory.NativeBuffer? send = null;
        try
        {
            store = container.CreateOperandStore();
            var full = Planner.Plan(container, options.Component, store);
            if (GpuEngine.Unsupported(full) is { } why)
            {
                throw new UnsupportedOperatorException($"tensor parallelism: the device engine cannot run this model ({why})");
            }
            connected = await ConnectAllAsync(containerPath, options, peers, key, ct).ConfigureAwait(false);
            var plan = BuildPlan(full, store, options, connected, plannedContext);
            options.Log?.Invoke(plan.Describe());
            var id = Guid.NewGuid();
            int rows = GpuEngine.ChunkRowsFor(full), hidden = full.HiddenSize;
            string identity = TpIdentity.Of(containerPath);

            // Every node loads its shard, all at once.
            var joins = connected.Select(p => JoinAsync(p, new TpJoin
            {
                Cluster = id, Node = p.Node, ContainerPath = Path.GetFullPath(containerPath),
                ContainerName = Path.GetFileName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(containerPath))),
                Identity = identity, Component = options.Component, Capacities = [.. plan.Capacities],
                PlannedContext = plan.PlannedContext, PlannedSequences = plan.PlannedSequences, KvFormat = plan.KvFormat,
                FfnUnitRows = plan.FfnUnitRows, Fingerprint = plan.Fingerprint, ChunkRows = rows, Hidden = hidden,
            }, rows, hidden, ct)).ToArray();
            await Task.WhenAll(joins).ConfigureAwait(false);
            foreach (var p in connected)
            {
                p.HoldsAny = plan.HoldsAny(p.Node);
            }
            send = TpWire.Allocate(TpWire.BufferBytes(rows, hidden));
            foreach (var p in connected)
            {
                p.SendRegion = p.Link.Register(send);
            }
            links = new TpCoordinatorLinks(connected, send, hidden, options.ReplyTimeout, options.Heartbeat);
            send = null;

            var slice = ShardSlicer.Slice(full, plan, 0);
            var role = new ShardRole { Node = 0, Plan = plan, Full = full, Coordinator = links };
            var engine = GpuEngine.CreateShard(role, slice.Plan, new WeightLoader(store).WithSlices(slice.Slices));
            var nodes = new List<TpNodeStatus> { new(0, "local", Environment.MachineName, plan.Capacities[0], plan.Bytes[0], "") };
            nodes.AddRange(connected.Select(p => new TpNodeStatus(p.Node, p.Address, p.Link.Peer.Node, plan.Capacities[p.Node], plan.Bytes[p.Node], p.Link.Description)));
            return new TpCluster(id, container, store, full, plan, links, engine, nodes);
        }
        catch
        {
            if (links is not null)
            {
                links.Dispose();
            }
            else
            {
                foreach (var p in connected)
                {
                    try
                    {
                        p.Control.Dispose();
                        p.Inbox?.Dispose();
                        await p.Link.DisposeAsync().ConfigureAwait(false);
                    }
                    catch
                    {
                        // Going anyway.
                    }
                }
            }
            send?.Dispose();
            store?.Dispose();
            container.Dispose();
            throw;
        }
    }

    private static ShardPlan BuildPlan(ComponentOpPlan full, OperandStore store, TpClusterOptions options, IReadOnlyList<TpPeerLink> connected, long plannedContext)
    {
        long coordinator = options.CoordinatorCapacityBytes ?? Math.Max(0, GpuEngine.DeviceMemory().Free - options.ReserveBytes);
        var capacities = new long[connected.Count + 1];
        capacities[0] = coordinator;
        foreach (var p in connected)
        {
            capacities[p.Node] = p.Capacity;
        }
        return ShardPlanner.Build(full, capacities, new ShardOptions
        {
            PlannedContext = plannedContext,
            PlannedSequences = Math.Max(1, options.PlannedSequences),
            KvFormat = options.KvFormat ?? GpuEngine.RequestedKvFormat,
            BytesOf = StoredBytes(store),
        });
    }

    private static async Task<List<TpPeerLink>> ConnectAllAsync(string containerPath, TpClusterOptions options, IReadOnlyList<TpPeer> peers, string key,
        CancellationToken ct)
    {
        if (string.IsNullOrEmpty(key))
        {
            throw new TpException("a cluster needs a shared key");
        }
        var query = new TpQuery
        {
            ContainerPath = Path.GetFullPath(containerPath),
            ContainerName = Path.GetFileName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(containerPath))),
            Identity = TpIdentity.Of(containerPath),
        };
        var tasks = peers.Select((peer, i) => ConnectAsync(peer, i + 1, options, key, query, ct)).ToArray();
        try
        {
            return (await Task.WhenAll(tasks).ConfigureAwait(false)).ToList();
        }
        catch
        {
            foreach (var t in tasks.Where(t => t.IsCompletedSuccessfully))
            {
                t.Result.Control.Dispose();
                await t.Result.Link.DisposeAsync().ConfigureAwait(false);
            }
            throw;
        }
    }

    private static async Task<TpPeerLink> ConnectAsync(TpPeer peer, int node, TpClusterOptions options, string key, TpQuery query, CancellationToken ct)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(options.ConnectTimeout);
        Link link;
        try
        {
            link = await LinkFactory.ConnectAsync(peer.EndPoint, options.Link ?? TpWire.LinkDefaults(), timeout.Token).ConfigureAwait(false);
        }
        catch (Exception e) when (e is not OperationCanceledException || !ct.IsCancellationRequested)
        {
            throw new TpException($"node {node} ({peer}): cannot connect: {e.Message}", e);
        }
        var control = new TpControl(link);
        try
        {
            var mine = RandomNumberGenerator.GetBytes(TpWire.NonceBytes);
            await control.SendAsync(TpMessage.Hello, TpHandshake.Magic.Concat(mine).ToArray(), timeout.Token).ConfigureAwait(false);
            var (kind, body) = await control.ReceiveAsync(timeout.Token).ConfigureAwait(false);
            if (kind == TpMessage.Refuse)
            {
                throw new TpException($"node {node} ({peer}) refused: {System.Text.Encoding.UTF8.GetString(body)}");
            }
            if (kind != TpMessage.Proof || body.Length != TpWire.NonceBytes + 32)
            {
                throw new TpException($"node {node} ({peer}) answered the hello with message {kind}");
            }
            var theirs = body.AsSpan(0, TpWire.NonceBytes).ToArray();
            if (!CryptographicOperations.FixedTimeEquals(body.AsSpan(TpWire.NonceBytes), TpWire.Proof(key, "node", mine, theirs)))
            {
                throw new TpException($"node {node} ({peer}) did not prove the cluster key");
            }
            await control.SendAsync(TpMessage.Proof, TpWire.Proof(key, "coordinator", theirs, mine), timeout.Token).ConfigureAwait(false);
            (kind, body) = await control.ReceiveAsync(timeout.Token).ConfigureAwait(false);
            if (kind != TpMessage.Accept)
            {
                throw new TpException($"node {node} ({peer}) refused: {System.Text.Encoding.UTF8.GetString(body)}");
            }
            await control.SendAsync(TpMessage.Query, JsonSerializer.SerializeToUtf8Bytes(query), timeout.Token).ConfigureAwait(false);
            (kind, body) = await control.ReceiveAsync(timeout.Token).ConfigureAwait(false);
            if (kind != TpMessage.Offer)
            {
                throw new TpException($"node {node} ({peer}) refused: {System.Text.Encoding.UTF8.GetString(body)}");
            }
            var offer = JsonSerializer.Deserialize<TpOffer>(body)!;
            return new TpPeerLink
            {
                Node = node, Link = link, Control = control, Address = peer.ToString(),
                Capacity = peer.CapacityBytes ?? offer.CapacityBytes,
            };
        }
        catch
        {
            control.Dispose();
            await link.DisposeAsync().ConfigureAwait(false);
            throw;
        }
    }

    private static async Task JoinAsync(TpPeerLink p, TpJoin join, int rows, int hidden, CancellationToken ct)
    {
        await p.Control.SendAsync(TpMessage.Join, JsonSerializer.SerializeToUtf8Bytes(join), ct).ConfigureAwait(false);
        var (kind, body) = await p.Control.ReceiveAsync(ct).ConfigureAwait(false);
        if (kind != TpMessage.Joined)
        {
            throw new TpException($"node {p.Node} ({p.Address}) could not join: {System.Text.Encoding.UTF8.GetString(body)}");
        }
        p.Inbox = TpWire.Allocate(TpWire.BufferBytes(rows, hidden));
        p.InboxRegion = p.Link.Register(p.Inbox);
        p.Remote = await p.Link.ExchangeAsync(p.InboxRegion, ct).ConfigureAwait(false);
    }

    /// <summary>Frees every node's shards and the coordinator's engine.</summary>
    public ValueTask ReleaseAsync()
    {
        Dispose();
        return ValueTask.CompletedTask;
    }

    public ValueTask DisposeAsync() => ReleaseAsync();

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        try
        {
            Engine.Dispose();
        }
        finally
        {
            _links.Dispose();   // the workers see their links close and free their shards
            Store.Dispose();
            Container.Dispose();
        }
    }
}
