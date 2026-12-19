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

    /// <summary>The KV format every node stores; null is the one asked for, else the one the container was tuned with
    /// (<see cref="GpuEngine.KvFormatFor"/>).</summary>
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

    /// <summary>The context extension every node runs the model with; null is
    /// <see cref="ContextExtension.Requested"/> here (<c>--max-context</c>), or none. The nodes
    /// are told it, whatever their own <c>--max-context</c> says.</summary>
    public ContextExtension? Context { get; init; }

    /// <summary>A weight patch (an <c>amql-patch-v1</c> file) to run the model under. The
    /// coordinator sends it to every node at the join (it is small beside the model), checked
    /// by its hash, and each node slices it with its shard.</summary>
    public string? PatchPath { get; init; }

    /// <summary>A weight patch held in memory to run the model under, in place of <see cref="PatchPath"/> (amql-server:
    /// its LoRA adapters, composed). Sent as <see cref="PatchPath"/>'s file is, in the form <see cref="TpPatchWire"/>
    /// gives it (a patch composed from LoRAs goes as their low-rank factors).</summary>
    public WeightPatch? Patch { get; init; }

    /// <summary>The host's device lock (amql-server's): given up around every wait on a link.
    /// Null on the command line, where nothing else shares the device.</summary>
    public TpDeviceGate? DeviceGate { get; init; }

    /// <summary>What the nodes call the model in their reports (amql-server: its id); null is the container's folder name.</summary>
    public string? Model { get; init; }

    /// <summary>Vocabulary rows per unit of the divided head (<see cref="ShardOptions.VocabularyUnitRows"/>).</summary>
    public int VocabularyUnitRows { get; init; } = ShardPlan.VocabularyUnitRows;

    /// <summary>The coordinator's name for itself that stays the same across its restarts (amql-server:
    /// <c>--cluster-name</c>, else its machine name and HTTP addresses). A node holding a membership for
    /// the same model from the same lineage, key and address replaces it at the next join instead of
    /// waiting out the silence. Null: none (a stale membership waits for its timeout).</summary>
    public string? Lineage { get; init; }

    /// <summary>The divisions the planner may make (every one by default; <see cref="ShardDivisions.None"/>
    /// places routed experts whole, as the first version did).</summary>
    public ShardDivisions Divisions { get; init; } = ShardDivisions.All;

    /// <summary>Where the coordinator keeps its own part of its sequences' saved marks (each node keeps
    /// its own, <see cref="TpNodeOptions.PageRoot"/>): a folder for the cluster under it, removed at
    /// release. Null is a folder under the system's temp folder.</summary>
    public string? PageRoot { get; init; }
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
/// StepInPlace, batches, SaveMark/RestoreMark with each node's part on its own disk). What it
/// cannot do it refuses by name: reading KV rows, calibration, taps, vision, plans that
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

    /// <summary>Raised once, on a pool thread, when the cluster ends without being released from
    /// here: a pass failed on a node, or a node's link dropped (a member left, a node went). The
    /// argument says why. Every operation on <see cref="Engine"/> throws from then on.</summary>
    public event Action<string>? Ended;

    private void OnFault(Exception cause)
    {
        if (!_disposed)
        {
            // Raised on a pool thread: a handler's failure must not end the process.
            try
            {
                Ended?.Invoke(cause.Message);
            }
            catch (Exception e)
            {
                try
                {
                    Console.Error.WriteLine($"tp: a handler of the cluster's end failed: {e.Message}");
                }
                catch
                {
                    // Nowhere to say it.
                }
            }
        }
    }

    /// <summary>The patch the model runs under, or null.</summary>
    public WeightPatch? Patch { get; private init; }

    // The coordinator's folder for its part of saved marks.
    private TpPages? Pages { get; init; }

    /// <summary>The coordinator's folder for its part of saved marks (removed at release).</summary>
    public string? PageFolder => Pages?.Folder;

    /// <summary>Each node's link to the coordinator: null for the coordinator, else the link's
    /// failure (null while it stands).</summary>
    public IReadOnlyList<Exception?> LinkFaults =>
        [null, .. _links.Peers.Select(p => p.Link.Fault is { } f ? f : null)];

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

    /// <summary>
    /// The bytes a tensor takes on the device, as the planner counts them: raw 4-bit tensors
    /// as stored (elements and block scales); BF16 as stored, unless a patch widens it (one that keeps the
    /// stored precision, a LoRA's, does not); every
    /// other form (f32, F16, FP8, a patched tensor) as f32, which is how the engine uploads it
    /// (an FP8 matrix of N elements takes 4N bytes there, not N).
    /// </summary>
    public static Func<OperandRef, long> DeviceBytes(OperandStore store, WeightPatch? patch = null) => operand =>
    {
        try
        {
            if (!store.ContainsTensor(operand.ObjectId, operand.TensorName))
            {
                return 0;
            }
            var dtype = store.DtypeOf(operand.ObjectId, operand.TensorName);
            bool patched = patch is not null && patch.TryGet(operand.ObjectId, operand.TensorName, out _);
            if (dtype == Amql.Safetensors.Dtype.FP4 && store.ContainsTensor(operand.ObjectId, operand.TensorName + "_scale") && !patched)
            {
                return StoredBytes(store)(operand);
            }
            long elements = 1;
            foreach (long d in store.ShapeOf(operand.ObjectId, operand.TensorName))
            {
                elements *= d;
            }
            // A keep-precision patch (a LoRA's) leaves a BF16 matrix BF16 on the device (WeightPatch.KeepStoredPrecision).
            bool widened = patched && !patch!.KeepStoredPrecision;
            return dtype == Amql.Safetensors.Dtype.BF16 && !widened && ResidentBf16 ? elements * 2 : elements * 4;
        }
        catch (ContainerException)
        {
            return 0;
        }
    };

    // As WeightLoader decides: AMQL_RESIDENT_BF16=0 widens every BF16 matrix to f32.
    private static readonly bool ResidentBf16 =
        Environment.GetEnvironmentVariable("AMQL_RESIDENT_BF16")?.Trim() is not ("0" or "false" or "off");

    /// <summary>Stored bytes of a tensor and its block scales (what the file holds; the planner
    /// counts <see cref="DeviceBytes"/>).</summary>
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

    /// <summary>The extension a cluster formed with <paramref name="options"/> runs at: its own, else
    /// this process's <c>--max-context</c>, else none.</summary>
    private static ContextExtension? EffectiveContext(TpClusterOptions options) => options.Context ?? ContextExtension.Requested;

    /// <summary>Connects to the nodes, checks the key and the container, and returns the
    /// shard plan they would form, without loading anything (<c>--tp-plan</c>).</summary>
    public static async Task<ShardPlan> PlanAsync(string containerPath, TpClusterOptions options, IReadOnlyList<TpPeer> peers, string key,
        long plannedContext, CancellationToken ct = default)
    {
        using var container = Vindex3Container.Open(containerPath, EffectiveContext(options) ?? ContextExtension.AsTrained);
        using var store = container.CreateOperandStore();
        var patch = options.Patch ?? (options.PatchPath is { } p ? WeightPatch.Load(p) : null);
        var full = Planner.Plan(container, options.Component, store);
        var connected = await ConnectAllAsync(containerPath, options, peers, key, ct).ConfigureAwait(false);
        try
        {
            return BuildPlan(full, store, patch, options, connected, plannedContext, out _, out _);
        }
        finally
        {
            foreach (var c in connected)
            {
                await c.Control.DoneAsync().ConfigureAwait(false);   // only asked: the node ends as asked, not on a dropped link
                c.Control.Dispose();
                await c.Link.DisposeAsync().ConfigureAwait(false);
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
        var context = EffectiveContext(options);
        var container = Vindex3Container.Open(containerPath, context ?? ContextExtension.AsTrained);
        OperandStore? store = null;
        var connected = new List<TpPeerLink>();
        TpCoordinatorLinks? links = null;
        Amql.Cluster.Memory.NativeBuffer? send = null;
        try
        {
            store = container.CreateOperandStore();
            if (options.Patch is not null && options.PatchPath is not null)
            {
                throw new ArgumentException("a cluster runs under one weight patch: a file or one in memory, not both", nameof(options));
            }
            byte[]? patchBytes = options.Patch is { } held ? TpPatchWire.Encode(held)
                : options.PatchPath is { } patchPath ? await File.ReadAllBytesAsync(patchPath, ct).ConfigureAwait(false) : null;
            var patch = options.Patch ?? (options.PatchPath is { } path ? WeightPatch.Load(path) : null);
            var full = Planner.Plan(container, options.Component, store);
            if (GpuEngine.Unsupported(full) is { } why)
            {
                throw new UnsupportedOperatorException($"tensor parallelism: the device engine cannot run this model ({why})");
            }
            connected = await ConnectAllAsync(containerPath, options, peers, key, ct).ConfigureAwait(false);
            var plan = BuildPlan(full, store, patch, options, connected, plannedContext, out bool exactPrefill, out bool nvfp4);
            options.Log?.Invoke(plan.Describe());
            var id = Guid.NewGuid();
            int rows = GpuEngine.ChunkRowsFor(full), hidden = full.HiddenSize;
            long side = TpWire.SideBytes(plan, full, rows);
            string identity = TpIdentity.Of(containerPath);
            string fullPath = Path.GetFullPath(containerPath);
            string name = Path.GetFileName(Path.TrimEndingDirectorySeparator(fullPath));

            // Every node loads its shard, all at once.
            var joins = connected.Select(p => JoinAsync(p, new TpJoin
            {
                Nvfp4 = nvfp4, Cluster = id, Node = p.Node, ContainerPath = fullPath, ContainerName = name,
                Identity = identity, Component = options.Component, Capacities = [.. plan.Capacities],
                PlannedContext = plan.PlannedContext, PlannedSequences = plan.PlannedSequences, KvFormat = plan.KvFormat,
                FfnUnitRows = plan.FfnUnitRows, VocabularyUnitRows = options.VocabularyUnitRows, Fingerprint = plan.Fingerprint, ChunkRows = rows, Hidden = hidden,
                Model = options.Model ?? name, Build = TpComputation.Build, Graph = TpComputation.GraphOf(container),
                Settings = TpComputation.Settings, Context = TpContext.Of(context), Lineage = options.Lineage,
                PatchHash = patchBytes is null ? null : TpComputation.Hash(patchBytes), PatchBytes = patchBytes?.LongLength ?? 0,
                Divisions = (int)plan.Divisions, SideBytes = side, HeadDivided = plan.Head is not null,
                DrafterBytes = plan.DrafterBytes, CoordinatorMixers = [.. plan.CoordinatorMixers],
            }, patchBytes, rows, hidden, TpWire.ReplyBeyondBytes(plan, full, rows, p.Node), ct)).ToArray();
            await Task.WhenAll(joins).ConfigureAwait(false);
            foreach (var p in connected)
            {
                p.HoldsAny = plan.HoldsAny(p.Node);
                p.HeadRows = plan.HeadRows(p.Node);   // a draft's head asks only those below its vocabulary
            }
            send = TpWire.Allocate(TpWire.BufferBytes(rows, hidden, side));
            foreach (var p in connected)
            {
                p.SendRegion = p.Link.Register(send);
            }
            TpCluster? formed = null;
            links = new TpCoordinatorLinks(connected, send, hidden, options.ReplyTimeout, options.Heartbeat, options.DeviceGate,
                cause => formed?.OnFault(cause));
            send = null;

            var slice = ShardSlicer.Slice(full, plan, 0);
            var role = new ShardRole { Node = 0, Plan = plan, Full = full, Coordinator = links, Nvfp4 = nvfp4 };
            var engine = GpuEngine.CreateShard(role, slice.Plan, new WeightLoader(store, patch).WithSlices(slice.Slices));
            if (nvfp4)
            {
                exactPrefill = !engine.NativeTp || connected.Any(p => !p.NativeTp);
                engine.PackTp = !exactPrefill && hidden % 64 == 0 && Environment.GetEnvironmentVariable("AMQL_TP_WIRE") != "f32";
                if (exactPrefill)
                {
                    plan.Defaults = [QuantisedExactPrefill];
                }
                options.Log?.Invoke($"tp: NVFP4 products={!exactPrefill}, NVFP4 wire={engine.PackTp}");
            }
            if (exactPrefill)
            {
                // Mirrored to every worker (TpCallKind.ExactPrefill), as every later change is.
                try
                {
                    engine.ExactPrefill = true;
                }
                catch
                {
                    engine.Dispose();
                    throw;
                }
                engine.ExactPrefillByDefault = true;
            }
            TpPages pages;
            try
            {
                // The coordinator's part of saved marks, in a folder of its own (as each node's).
                TpPages.Sweep(options.PageRoot, TimeSpan.FromDays(1), options.Log);
                TpPages.CleanStale(options.PageRoot, options.Lineage, options.Model ?? name, options.Log);
                pages = TpPages.Open(options.PageRoot, options.Lineage, options.Model ?? name, id, 0);
                engine.TpPageDir = pages.Folder;
            }
            catch
            {
                engine.Dispose();
                throw;
            }
            var nodes = new List<TpNodeStatus> { new(0, "local", Environment.MachineName, plan.Capacities[0], plan.Bytes[0], "") };
            nodes.AddRange(connected.Select(p => new TpNodeStatus(p.Node, p.Address, p.Link.Peer.Node, plan.Capacities[p.Node], plan.Bytes[p.Node], p.Link.Description)));
            formed = new TpCluster(id, container, store, full, plan, links, engine, nodes) { Patch = patch, Pages = pages };
            if (links.Faulted is { } early)
            {
                formed.OnFault(early);   // a link that dropped while the engine was built
            }
            return formed;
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

    private static ShardPlan BuildPlan(ComponentOpPlan full, OperandStore store, WeightPatch? patch, TpClusterOptions options,
        IReadOnlyList<TpPeerLink> connected, long plannedContext, out bool exactPrefill, out bool nvfp4)
    {
        long coordinator = options.CoordinatorCapacityBytes ?? Math.Max(0, GpuEngine.DeviceMemory().Free - options.ReserveBytes);
        var capacities = new long[connected.Count + 1];
        capacities[0] = coordinator;
        foreach (var p in connected)
        {
            capacities[p.Node] = p.Capacity;
        }
        // Whether any operator the plan places has 4-bit weights (seen as the planner counts them).
        bool fourBit = false, native = false, other = false;
        var bytesOf = DeviceBytes(store, patch);
        var shardOptions = new ShardOptions
        {
            PlannedContext = plannedContext,
            PlannedSequences = Math.Max(1, options.PlannedSequences),
            KvFormat = options.KvFormat ?? GpuEngine.KvFormatFor(full),
            VocabularyUnitRows = options.VocabularyUnitRows,
            BytesOf = operand =>
            {
                if (!other && FourBit(store, operand))
                {
                    fourBit = true;
                    if (store.RawFp4LayoutOf(operand.ObjectId, operand.TensorName) is { Mxfp4: false })
                    {
                        native = true;
                    }
                    else
                    {
                        other = true;
                    }
                }
                return bytesOf(operand);
            },
            SliceRefusal = new WeightLoader(store, patch).SliceRefusal,
            Divisions = options.Divisions,
            ExchangeBytes = (long)GpuEngine.ChunkRowsFor(full) * full.HiddenSize * 4,   // the staging buffers, counted on node 0
        };
        // The drafter runs whole on the coordinator: a fixed piece of its capacity, and the layers
        // whose caches it reads whole there (docs/tensor-parallel.md, "Built: speculative decoding").
        var (drafterBytes, drafterMixers, drafter) = GpuEngine.DrafterPieces(full, store, bytesOf, shardOptions);
        if (drafter is not null)
        {
            options.Log?.Invoke($"tp: the coordinator runs {drafter}: {drafterBytes / 1e9:F2} GB of its capacity");
        }
        var plan = ShardPlanner.Build(full, capacities, new ShardOptions
        {
            PlannedContext = shardOptions.PlannedContext,
            PlannedSequences = shardOptions.PlannedSequences,
            KvFormat = shardOptions.KvFormat,
            VocabularyUnitRows = shardOptions.VocabularyUnitRows,
            BytesOf = shardOptions.BytesOf,
            SliceRefusal = shardOptions.SliceRefusal,
            Divisions = shardOptions.Divisions,
            DrafterBytes = drafterBytes,
            CoordinatorMixers = drafterMixers,
            ExchangeBytes = shardOptions.ExchangeBytes,
        });
        string? mode = Environment.GetEnvironmentVariable("AMQL_GPU_PREFILL")?.Trim().ToLowerInvariant();
        nvfp4 = native && !other && mode is null or "" or "nvfp4";
        exactPrefill = mode is "f32" or "exact" || (fourBit && !nvfp4 && mode != "bf16");
        if (nvfp4)
        {
            plan.Defaults = [NativePrefill];
        }
        else if (exactPrefill && string.IsNullOrEmpty(mode))
        {
            plan.Defaults = [QuantisedExactPrefill];
        }
        return plan;
    }

    internal const string NativePrefill =
        "NVFP4 prompt products and activation exchange where supported (AMQL_GPU_PREFILL=f32 for exact)";

    /// <summary>
    /// The default a cluster of a model with other 4-bit weights takes, unless <c>AMQL_GPU_PREFILL</c> is set:
    /// exact (f32) prompt projections on every node. With the BF16-rounded prompt GEMMs a split rounds
    /// differently from one engine, and a 4-bit model's greedy text drifted from the single engine's
    /// over three nodes; exact prefill alone brought it back (docs/tensor-parallel.md, Measured).
    /// </summary>
    internal const string QuantisedExactPrefill =
        "exact prefill (f32 prompt projections), because the weights are 4-bit; AMQL_GPU_PREFILL=bf16 or =f32 chooses";

    private static bool FourBit(OperandStore store, OperandRef operand)
    {
        try
        {
            return store.ContainsTensor(operand.ObjectId, operand.TensorName)
                && store.DtypeOf(operand.ObjectId, operand.TensorName) == Amql.Safetensors.Dtype.FP4;
        }
        catch (ContainerException)
        {
            return false;
        }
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
            Build = TpComputation.Build,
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
            if (TpMessage.DecodeRefusal(kind, body) is { } refused)
            {
                throw new TpException(refused.Code, $"node {node} ({peer}) refused: {refused.Text}");
            }
            // The node's nonce, then its proof under each key it holds: one must be ours.
            if (kind != TpMessage.Proof || body.Length < TpWire.NonceBytes + 32 || (body.Length - TpWire.NonceBytes) % 32 != 0)
            {
                throw new TpException($"node {node} ({peer}) answered the hello with message {kind}");
            }
            var theirs = body.AsSpan(0, TpWire.NonceBytes).ToArray();
            var expected = TpWire.Proof(key, "node", mine, theirs);
            bool proved = false;
            for (int at = TpWire.NonceBytes; at < body.Length; at += 32)
            {
                proved |= CryptographicOperations.FixedTimeEquals(body.AsSpan(at, 32), expected);
            }
            if (!proved)
            {
                throw new TpException(TpRefusal.Key, $"node {node} ({peer}) did not prove the cluster key (it holds another key)");
            }
            await control.SendAsync(TpMessage.Proof, TpWire.Proof(key, "coordinator", theirs, mine), timeout.Token).ConfigureAwait(false);
            (kind, body) = await control.ReceiveAsync(timeout.Token).ConfigureAwait(false);
            if (kind != TpMessage.Accept)
            {
                var (code, why) = TpMessage.Unexpected(kind, body);
                throw new TpException(code, $"node {node} ({peer}) refused: {why}");
            }
            await control.SendAsync(TpMessage.Query, JsonSerializer.SerializeToUtf8Bytes(query), timeout.Token).ConfigureAwait(false);
            (kind, body) = await control.ReceiveAsync(timeout.Token).ConfigureAwait(false);
            if (kind != TpMessage.Offer)
            {
                var (code, why) = TpMessage.Unexpected(kind, body);
                throw new TpException(code, $"node {node} ({peer}) refused: {why}");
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

    private static async Task JoinAsync(TpPeerLink p, TpJoin join, byte[]? patch, int rows, int hidden, long replyExtra, CancellationToken ct)
    {
        await p.Control.SendAsync(TpMessage.Join, JsonSerializer.SerializeToUtf8Bytes(join), ct).ConfigureAwait(false);
        if (patch is not null)
        {
            // The patch follows the join in pieces of a setting-up message each.
            for (int at = 0; at < patch.Length; at += TpWire.PatchChunkBytes)
            {
                await p.Control.SendAsync(TpMessage.PatchChunk, patch.AsMemory(at, Math.Min(TpWire.PatchChunkBytes, patch.Length - at)), ct)
                    .ConfigureAwait(false);
            }
        }
        var (kind, body) = await p.Control.ReceiveAsync(ct).ConfigureAwait(false);
        if (kind != TpMessage.Joined)
        {
            var (code, why) = TpMessage.Unexpected(kind, body);
            throw new TpException(code, $"node {p.Node} ({p.Address}) could not join: {why}");
        }
        p.NativeTp = body is [1];
        // The receive buffers are allocated once, here, and never replaced for the cluster's life
        // (nor is the send buffer): a captured step's segments hold their addresses, and
        // GpuEngine.StepSegments records them at capture and captures again if one differs.
        // TpWire.ReplyBufferBytes: one partial, a folded second partial, or the node's head logits.
        p.Inbox = TpWire.Allocate(TpWire.BufferBytes(rows, hidden) + replyExtra);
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
            _links.Dispose();   // the workers see their links close and free their shards (and pages)
            Pages?.Dispose();
            Store.Dispose();
            Container.Dispose();
        }
    }
}
