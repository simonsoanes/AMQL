using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Vindex3;

namespace Amql.Server;

/// <summary>
/// The cluster backend over the tensor-parallel engine (<see cref="TpCluster"/>, <see cref="TpNode"/>;
/// docs/tensor-parallel.md). A model's distribution forms a <see cref="TpCluster"/> whose coordinator
/// engine the model's generator and batch scheduler run on as on a local engine; this host's node
/// endpoint is a <see cref="TpNode"/> that proves the server's key ring, makes room by unloading idle
/// local models, and runs its members' device work under the server's device lock.
/// </summary>
public sealed class TpClusterBackend : IClusterBackend
{
    private TpNode? _node;
    private ClusterNodeOptions? _nodeOptions;

    /// <summary>Whether this process can run the engine: a CUDA device and the native library.</summary>
    public static bool EngineAvailable(out string? why)
    {
        why = null;
        try
        {
            if (!CudaShim.Enabled)
            {
                why = "no GPU (a distributed model runs on the GPU engine)";
                return false;
            }
            if (GpuRuntime.Selected is { Vendor: not GpuVendor.Nvidia } device)
            {
                // Its links use the CUDA driver (IPC, GPUDirect); not yet tried on HIP.
                why = $"distributed models run on NVIDIA GPUs for now (this server uses {device.Id}, {device.Name})";
                return false;
            }
            GpuEngine.DeviceMemory();
            return true;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or InvalidOperationException or BadImageFormatException)
        {
            why = $"the GPU engine cannot be loaded ({e.Message})";
            return false;
        }
    }

    public bool Available => true;

    public string? Listening => _node?.EndPoint.ToString();

    public IReadOnlyList<ClusterMembership> Memberships => _node?.Memberships.Select(Describe).ToList() ?? [];

    public event Action<ClusterMembership, string>? MembershipEnded;

    private static ClusterMembership Describe(TpMembership m) =>
        new(m.Id.ToString("N"), m.Model, m.Identity, m.Coordinator, m.Bytes, m.Capacity, m.KeyName, new DateTimeOffset(m.Joined, TimeSpan.Zero));

    // One TpDeviceGate per semaphore: it records which thread holds the lock through it.
    private static readonly ConditionalWeakTable<SemaphoreSlim, TpDeviceGate> Gates = new();

    /// <summary>The device gate over <paramref name="semaphore"/> (the server's is <see cref="ModelHost.DeviceTurns"/>).</summary>
    internal static TpDeviceGate GateOver(SemaphoreSlim semaphore) =>
        ReferenceEquals(semaphore, ModelHost.DeviceGate) ? ModelHost.DeviceTurns : Gates.GetValue(semaphore, s => new TpDeviceGate(s));

    internal static void Log(string line) => Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} {line}");

    public Task StartNodeAsync(ClusterNodeOptions options, CancellationToken cancel)
    {
        if (_node is not null)
        {
            throw new InvalidOperationException("the node endpoint is already open");
        }
        _nodeOptions = options;
        var node = TpNode.Start(options.Listen, new TpNodeOptions
        {
            // Read at each join: a key set or cleared at run time counts for the next one.
            Keys = () => options.Keys.Keys.Select(k => KeyValuePair.Create(k.Name, Encoding.UTF8.GetString(k.Secret))).ToList(),
            DefaultCapacityBytes = options.DefaultCapacity,
            ContainerRoots = options.ContainerRoots,
            DeviceGate = GateOver(options.DeviceGate),
            MakeRoom = (bytes, ct) => MakeRoomAsync(options.Host, bytes, ct),
            Log = Log,
            PageRoot = PageRoot,
        });
        node.MembershipEnded += (m, reason) => MembershipEnded?.Invoke(Describe(m), reason);
        _node = node;
        return Task.CompletedTask;
    }

    /// <summary>Unloads idle local models, least recently used first, until the device has
    /// <paramref name="bytes"/> free; null when it has, else why not, with the numbers.</summary>
    public static async Task<string?> MakeRoomAsync(IClusterHost host, long bytes, CancellationToken cancel)
    {
        var unloaded = new List<string>();
        await Task.Run(() => BatchScheduler.MakeRoom(bytes), cancel);
        while (true)
        {
            long free = GpuEngine.DeviceMemory().Free;
            if (free >= bytes)
            {
                if (unloaded.Count > 0)
                {
                    Log($"cluster: made room for a shard of {Gb(bytes)} by unloading {string.Join(", ", unloaded)}");
                }
                return null;
            }
            if (await host.UnloadIdleModelAsync(cancel) is not { } id)
            {
                return $"this node has {Gb(free)} free on its device and the shard needs {Gb(bytes)}" +
                       (unloaded.Count > 0 ? $", after unloading {string.Join(", ", unloaded)}" : "; no idle local model is left to unload");
            }
            unloaded.Add(id);
        }
    }

    /// <summary>Where this host's memberships and coordinated clusters keep the pages of saved marks:
    /// a folder under the server's KV folder (<c>--kv-dir</c>), a folder per membership in it; with
    /// none, the system temp folder's (TpPages.DefaultRoot).</summary>
    internal static string? PageRoot => KvPaging.DiskRoot is { } root ? Path.Combine(root, "_cluster-pages") : null;

    private static string Gb(long bytes) => (bytes / (double)(1L << 30)).ToString("F2", CultureInfo.InvariantCulture) + " GiB";

    public async Task<IDistributedModel> FormAsync(ClusterFormRequest request, CancellationToken cancel)
    {
        var peers = new List<TpPeer>();
        foreach (var p in request.Peers)
        {
            peers.Add(new TpPeer { EndPoint = await ResolveAsync(p.Address, cancel), CapacityBytes = p.Capacity });
        }
        var options = new TpClusterOptions
        {
            CoordinatorCapacityBytes = request.CoordinatorCapacity ?? _nodeOptions?.DefaultCapacity,
            Context = request.Context,
            DeviceGate = GateOver(request.DeviceGate),
            Model = request.ModelId,
            Lineage = request.Lineage,
            Log = line => Log($"{request.ModelId}: {line.TrimEnd()}"),
            PageRoot = PageRoot,
            Patch = request.Patch,
        };
        long planned = request.PlannedContext ?? ModelContext(request.ContainerPath, request.Context);
        TpCluster cluster;
        try
        {
            cluster = await TpCluster.FormAsync(request.ContainerPath, options, peers, Encoding.UTF8.GetString(request.Key.Secret), planned, cancel);
        }
        catch (Exception e) when (e is TpException or ShardPlanException or UnsupportedOperatorException or ContainerException or IOException)
        {
            throw Classify(e, request.Peers);
        }
        Log($"{request.ModelId}: formed over {cluster.Plan.Nodes} nodes (plan {cluster.Plan.Fingerprint}, {planned:N0} tokens planned): " +
            string.Join(", ", cluster.Nodes.Select(n => $"node {n.Node} {n.Address} {Gb(n.Bytes)}")));
        return new TpDistributedModel(cluster, request);
    }

    /// <summary>A failure to form, as the server's exception: the node it names (TpCluster says "node N (address)")
    /// and whether waiting can heal it, from the refusal's code on the wire (<see cref="TpRefusal"/>, see
    /// <see cref="TpException.Lasting"/>) or the failure's type; the text is not read for it.</summary>
    public static ClusterException Classify(Exception e, IReadOnlyList<ClusterPeer> peers)
    {
        string? node = null;
        var match = System.Text.RegularExpressions.Regex.Match(e.Message, @"^node (\d+) \(");
        if (match.Success && int.TryParse(match.Groups[1].Value, out int n) && n >= 1 && n <= peers.Count)
        {
            node = peers[n - 1].Address;
        }
        bool lasting = e is UnsupportedOperatorException or ContainerException || e is TpException { Refusal: { } code } && TpException.Lasting(code);
        return new ClusterException(e.Message, lasting, node);
    }

    public async Task<IReadOnlyList<ClusterProbe>?> ProbeAsync(IReadOnlyList<string> addresses, ClusterKey key, string? containerPath,
        CancellationToken cancel)
    {
        string secret = Encoding.UTF8.GetString(key.Secret);
        var probes = addresses.Select(async address =>
        {
            EndPoint endpoint;
            try
            {
                endpoint = await ResolveAsync(address, cancel);
            }
            catch (Exception e) when (e is ClusterException or System.Net.Sockets.SocketException or ArgumentException)
            {
                return new ClusterProbe(address, false, null, null, null, null, null, null, null, $"cannot resolve: {e.Message}");
            }
            var r = await TpProbe.ProbeAsync(address, endpoint, secret, containerPath, ProbeTimeout, ct: cancel);
            return new ClusterProbe(address, r.Reachable, r.KeyOk, r.Version, r.SameBuild, r.Device, r.FreeBytes, r.CapacityBytes,
                r.HasContainer, r.Error);
        });
        return await Task.WhenAll(probes);
    }

    /// <summary>How long a probe waits for a node.</summary>
    public static TimeSpan ProbeTimeout { get; set; } = TimeSpan.FromSeconds(5);

    public async Task<ClusterPlanPreview> PlanAsync(ClusterFormRequest request, CancellationToken cancel)
    {
        var peers = new List<TpPeer>();
        foreach (var p in request.Peers)
        {
            peers.Add(new TpPeer { EndPoint = await ResolveAsync(p.Address, cancel), CapacityBytes = p.Capacity });
        }
        var options = new TpClusterOptions
        {
            CoordinatorCapacityBytes = request.CoordinatorCapacity ?? _nodeOptions?.DefaultCapacity,
            Context = request.Context,
            Model = request.ModelId,
            ConnectTimeout = ProbeTimeout,
        };
        long planned = request.PlannedContext ?? ModelContext(request.ContainerPath, request.Context);
        try
        {
            var plan = await TpCluster.PlanAsync(request.ContainerPath, options, peers, Encoding.UTF8.GetString(request.Key.Secret), planned, cancel);
            return new ClusterPlanPreview(JsonNode.Parse(plan.ToJson())!, plan.Describe(), plan.Bytes.ToList(), plan.Capacities.ToList());
        }
        catch (Exception e) when (e is TpException or ShardPlanException or UnsupportedOperatorException or ContainerException or IOException)
        {
            throw Classify(e, request.Peers);
        }
    }

    /// <summary>The context the model runs at (its trained one, or its extension's).</summary>
    private static long ModelContext(string path, ContextExtension? context)
    {
        using var container = Vindex3Container.Open(path, context);
        var component = container.Graph?.Components.FirstOrDefault(c => c.Role == ComponentRole.PrimaryText);
        return component?.Execution?.ContextLength ?? 8192;
    }

    private static async Task<EndPoint> ResolveAsync(string address, CancellationToken cancel)
    {
        if (IPEndPoint.TryParse(address, out var ip) && ip.Port != 0)
        {
            return ip;
        }
        int colon = address.LastIndexOf(':');
        if (colon > 0 && int.TryParse(address[(colon + 1)..], NumberStyles.None, CultureInfo.InvariantCulture, out int port))
        {
            string host = address[..colon];
            var addresses = await Dns.GetHostAddressesAsync(host, cancel);
            var v4 = addresses.FirstOrDefault(a => a.AddressFamily == AddressFamily.InterNetwork) ?? addresses.FirstOrDefault()
                ?? throw new ClusterException($"'{host}' has no address");
            return new IPEndPoint(v4, port);
        }
        throw new ClusterException($"'{address}' is not host:port");
    }

    public async Task<bool> LeaveAsync(string membershipId, CancellationToken cancel)
    {
        if (_node is null || !Guid.TryParseExact(membershipId, "N", out var id) && !Guid.TryParse(membershipId, out id))
        {
            return false;
        }
        if (!_node.Leave(id))
        {
            return false;
        }
        // Its thread frees the shard as the link closes.
        for (int i = 0; i < 600 && _node.Memberships.Any(m => m.Id == id); i++)
        {
            await Task.Delay(50, cancel);
        }
        return true;
    }

    public async ValueTask DisposeAsync()
    {
        if (_node is { } node)
        {
            _node = null;
            await node.DisposeAsync();
        }
    }
}

/// <summary>A model formed across its nodes, as the coordinator holds it.</summary>
internal sealed class TpDistributedModel : IDistributedModel
{
    private readonly TpCluster _cluster;
    private readonly ClusterFormRequest _request;
    private int _released;

    public TpDistributedModel(TpCluster cluster, ClusterFormRequest request)
    {
        _cluster = cluster;
        _request = request;
        cluster.Ended += reason => Ended?.Invoke(reason);
        if (cluster.Fault is { } early)
        {
            ThreadPool.QueueUserWorkItem(_ =>
            {
                try
                {
                    Ended?.Invoke(early.Message);
                }
                catch (Exception e)
                {
                    TpClusterBackend.Log($"{request.ModelId}: a handler of its cluster's end failed: {e.Message}");
                }
            });
        }
    }

    public TpCluster Cluster => _cluster;

    public bool RunsOnBatchScheduler => true;

    public JsonNode PlanJson => JsonNode.Parse(_cluster.Plan.ToJson())!;

    public string PlanText => _cluster.Plan.Describe();

    public IReadOnlyList<ClusterNodeState> Nodes
    {
        get
        {
            var faults = _cluster.LinkFaults;
            bool failed = _cluster.Fault is not null;
            return _cluster.Nodes.Select(n => new ClusterNodeState(
                n.Node == 0 ? "coordinator" : _request.Peers[n.Node - 1].Address,
                n.Node == 0 ? (failed ? "failed" : "ready") : faults[n.Node] is not null ? "lost" : failed ? "failed" : "ready",
                n.Bytes, n.CapacityBytes)).ToList();
        }
    }

    public DecodeSession CreateSession(ComponentOpPlan plan, OperandStore store)
    {
        // Under the cluster's patch (its LoRAs), as a local model's session is under its own: what the session reads
        // itself goes through it, and a LoRA change builds its loader from this one's.
        var session = new DecodeSession(plan, store, _cluster.Patch);
        session.UseDeviceEngine(_cluster.Engine, owns: false);   // the cluster owns it, and frees it at release
        return session;
    }

    public event Action<string>? Ended;

    public Task ReleaseAsync(CancellationToken cancel)
    {
        if (Interlocked.Exchange(ref _released, 1) != 0)
        {
            return Task.CompletedTask;
        }
        // Closing the links waits for each node a moment: off the caller's thread.
        return Task.Run(_cluster.Dispose, CancellationToken.None);
    }

    public async ValueTask DisposeAsync() => await ReleaseAsync(CancellationToken.None);
}
