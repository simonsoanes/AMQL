using System.Collections.Concurrent;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Amql.Cluster.Transport;
using Amql.Vindex3;

namespace Amql.Inference.Distributed;

/// <summary>How a node takes part in clusters.</summary>
public sealed class TpNodeOptions
{
    /// <summary>The shared key a coordinator must prove; with none set the node refuses every join.</summary>
    public string? Key { get; set; }

    /// <summary>What the node offers a cluster when the coordinator names no capacity; null is
    /// the device's free memory less <see cref="ReserveBytes"/>.</summary>
    public long? DefaultCapacityBytes { get; init; }

    /// <summary>Device memory kept back from the default capacity (activations, scratch, other models).</summary>
    public long ReserveBytes { get; init; } = 3L << 29;

    /// <summary>Directories to look for a container in by its folder name, when the
    /// coordinator's path does not exist here.</summary>
    public IReadOnlyList<string> ContainerRoots { get; init; } = [];

    /// <summary>Resolves a container the coordinator names (its path, its folder name) to a
    /// local directory; null uses the path, then <see cref="ContainerRoots"/>.</summary>
    public Func<string, string, string?>? ResolveContainer { get; init; }

    /// <summary>How long the coordinator may be silent before a membership ends (it pings when idle).</summary>
    public TimeSpan CoordinatorTimeout { get; init; } = TimeSpan.FromSeconds(60);

    public LinkOptions? Link { get; init; }

    /// <summary>Where the node says what it does (joins, leaves, refusals); null is quiet.</summary>
    public Action<string>? Log { get; init; }

    /// <summary>The keys a coordinator may prove, by name, read at each join (amql-server's key
    /// ring, which changes at run time). When set, <see cref="Key"/> is not used; with none,
    /// every join is refused.</summary>
    public Func<IReadOnlyList<KeyValuePair<string, string>>>? Keys { get; init; }

    /// <summary>The host's device lock (amql-server's): a member's device work takes it, and lets
    /// it go while it waits on its link. Null on a node with nothing else on the device.</summary>
    public TpDeviceGate? DeviceGate { get; init; }

    /// <summary>Asked, before a shard loads, for room on the device for that many bytes; answers
    /// null when there is room (after unloading idle local models, say), or why there is not, which
    /// refuses the join. Null takes the join as it comes.</summary>
    public Func<long, CancellationToken, Task<string?>>? MakeRoom { get; init; }

    /// <summary>Device memory a shard needs beside its weights and planned KV (activations, scratch),
    /// for <see cref="MakeRoom"/>.</summary>
    public long ShardMarginBytes { get; init; } = 1L << 29;

    /// <summary>The build this node says it runs (<see cref="TpComputation.Build"/>); a coordinator
    /// of another build is refused. Tests of a mixed-version join set another.</summary>
    public string Build { get; init; } = TpComputation.Build;

    /// <summary>Takes training memberships (TpNode.Training.cs); null refuses them by name.</summary>
    public ITpTrainingHost? Training { get; init; }

    /// <summary>Where a member keeps the pages of its sequences' saved marks (KV paging across nodes): a
    /// folder per membership under it, removed when the membership ends. Null is a folder under the
    /// system's temp folder (amql-server gives its own KV folder's).</summary>
    public string? PageRoot { get; init; }
}

/// <summary>One cluster a node is a member of: what it holds and for whom.</summary>
public sealed class TpMembership
{
    public required Guid Id { get; init; }
    public required int Node { get; init; }
    public required string Container { get; init; }
    public required string Coordinator { get; init; }
    public required ShardPlan Plan { get; init; }
    public required DateTime Joined { get; init; }
    public long Bytes => Plan.Bytes[Node];

    /// <summary>The model, as the coordinator names it.</summary>
    public string Model { get; init; } = "";

    /// <summary>The container's identity (<see cref="TpIdentity"/>).</summary>
    public string Identity { get; init; } = "";

    /// <summary>The name of the key the coordinator proved.</summary>
    public string KeyName { get; init; } = "";

    /// <summary>The bytes the coordinator planned this node for.</summary>
    public long Capacity => Plan.Capacities[Node];

    /// <summary>The coordinator's stable name for itself across its restarts (<see cref="TpClusterOptions.Lineage"/>);
    /// empty when it gave none.</summary>
    public string Lineage { get; init; } = "";

    /// <summary>The coordinator's address as this node's link sees it (no port), not as it names itself.</summary>
    public string CoordinatorHost { get; init; } = "";

    /// <summary><c>loading</c>, <c>running</c>, <c>failed: …</c> or <c>released</c>.</summary>
    public string State { get; internal set; } = "loading";

    internal CancellationTokenSource Stop { get; } = new();
}

/// <summary>
/// A node that can be joined to clusters (docs/tensor-parallel.md, "Nodes and transport"):
/// it listens for coordinators, proves and checks the shared key (HMAC-SHA256 over random
/// nonces both ways, the key never sent), loads its shard of the coordinator's model from
/// its own copy of the container, and runs it until the coordinator releases it, the link
/// drops or the coordinator is silent past the timeout. It holds any number of memberships
/// at once, one per cluster.
/// </summary>
public sealed partial class TpNode : IAsyncDisposable
{
    private readonly LinkListener _listener;
    private readonly TpNodeOptions _options;
    private readonly CancellationTokenSource _stop = new();
    private readonly Task _accepting;
    private readonly ConcurrentDictionary<Guid, TpMembership> _memberships = new();

    private TpNode(LinkListener listener, TpNodeOptions options)
    {
        _listener = listener;
        _options = options;
        // Pages left by memberships of an earlier life of this node (a crash, a restart) that nobody holds.
        TpPages.Sweep(options.PageRoot, TimeSpan.FromDays(1), options.Log);
        _accepting = AcceptLoopAsync();
    }

    public static TpNode Start(IPEndPoint listen, TpNodeOptions options) =>
        new(LinkListener.Start(listen, options.Link ?? TpWire.LinkDefaults()), options);

    public EndPoint EndPoint => _listener.LocalEndPoint;

    /// <summary>Sets or clears the key (as <c>--cluster-key</c> or <c>PUT /v1/cluster/key</c> would).</summary>
    public string? Key
    {
        get => _options.Key;
        set => _options.Key = value;
    }

    public IReadOnlyList<TpMembership> Memberships => _memberships.Values.OrderBy(m => m.Joined).ToList();

    /// <summary>Raised when a membership ends (released by its coordinator, left from here, its link
    /// dropped, its coordinator silent past the timeout, or it failed), with its final state.</summary>
    public event Action<TpMembership, string>? MembershipEnded;

    /// <summary>Ends a membership: its shard is freed and the coordinator's cluster ends with it.</summary>
    public bool Leave(Guid id)
    {
        if (!_memberships.TryGetValue(id, out var m))
        {
            return false;
        }
        m.Stop.Cancel();
        return true;
    }

    private void Log(string message) => _options.Log?.Invoke(message);

    private async Task AcceptLoopAsync()
    {
        while (!_stop.IsCancellationRequested)
        {
            Link link;
            try
            {
                link = await _listener.AcceptAsync(_stop.Token).ConfigureAwait(false);
            }
            catch (Exception)
            {
                return;
            }
            var thread = new Thread(() => Serve(link)) { IsBackground = true, Name = "tp-member" };
            thread.Start();
        }
    }

    // One coordinator's link, on its own thread: handshake, join, run, release.
    private void Serve(Link link)
    {
        TpControl? control = null;
        TpMembership? membership = null;
        GpuEngine? engine = null;
        TpWorkerLinks? links = null;
        Vindex3Container? container = null;
        OperandStore? store = null;
        TpPages? pages = null;
        string peer = link.Peer.Node;
        string peerHost = HostOf(link);
        bool asked = false;   // a query answered: a coordinator that then goes away (a probe, a plan) is not a failure
        try
        {
            control = new TpControl(link);
            using var setup = CancellationTokenSource.CreateLinkedTokenSource(_stop.Token);
            setup.CancelAfter(TimeSpan.FromMinutes(10));   // loading a shard may take a while; the handshake does not
            var ct = setup.Token;
            if (Authenticate(control, ct) is not { } keyName)
            {
                return;
            }
            // The coordinator asks what the node offers for its container, then joins.
            while (true)
            {
                byte kind;
                byte[] body;
                try
                {
                    (kind, body) = control.ReceiveAsync(ct).GetAwaiter().GetResult();
                }
                catch (Exception) when (asked && !ct.IsCancellationRequested)
                {
                    return;   // asked and gone: a probe or a plan
                }
                if (kind == TpMessage.Query)
                {
                    var query = JsonSerializer.Deserialize<TpQuery>(body)!;
                    asked = true;
                    if (query.Probe)
                    {
                        // A probe: what this node is, answered whatever it is; nothing is joined.
                        control.SendAsync(TpMessage.Offer, JsonSerializer.SerializeToUtf8Bytes(ProbeOffer(query)), ct).GetAwaiter().GetResult();
                        continue;
                    }
                    if (Unjoinable(query.Build, query.ContainerPath, query.ContainerName, query.Identity, out _) is { } refused)
                    {
                        string why = refused.Message;
                        control.RefuseAsync(refused.Refusal!.Value, why, ct).GetAwaiter().GetResult();
                        Log($"tp: refused {peer}: {why}");
                        return;
                    }
                    var offer = new TpOffer { CapacityBytes = Capacity(), Node = Environment.MachineName };
                    control.SendAsync(TpMessage.Offer, JsonSerializer.SerializeToUtf8Bytes(offer), ct).GetAwaiter().GetResult();
                    continue;
                }
                if (kind != TpMessage.Join)
                {
                    // Done: the coordinator only asked (a plan printed, a probe) and says so before it closes the link.
                    return;
                }
                var join = JsonSerializer.Deserialize<TpJoin>(body)!;
                if (join.Kind == TpJoin.TrainingKind)
                {
                    // A training membership is served whole by TpNode.Training.cs.
                    ServeTraining(link, control, join, peer, keyName, ct);
                    return;
                }
                // The patch comes right after the join; it is read whole before anything is
                // checked, so a refusal reaches the coordinator rather than a broken send.
                byte[]? patchBytes = join.PatchBytes > 0 ? ReceivePatch(control, join.PatchBytes, ct) : null;
                try
                {
                    if (Unjoinable(join.Build, join.ContainerPath, join.ContainerName, join.Identity, out string path) is { } refusal)
                    {
                        throw refusal;
                    }
                    container = Vindex3Container.Open(path, join.Context?.ToExtension() ?? ContextExtension.AsTrained);
                    if (TpComputation.GraphOf(container) != join.Graph)
                    {
                        throw new TpException(TpRefusal.GraphDiffers, "this node runs the model differently: its system graph, after the context extension " +
                            $"({join.Context?.ToString() ?? "none"}), differs from the coordinator's");
                    }
                    if (TpComputation.SettingsDiffer(join.Settings) is { } differ)
                    {
                        throw new TpException(TpRefusal.SettingsDiffer, differ);
                    }
                    var patch = LoadPatch(patchBytes, join.PatchHash);
                    store = container.CreateOperandStore();
                    var full = Planner.Plan(container, join.Component, store);
                    var plan = ShardPlanner.Build(full, join.Capacities, join.Options(store, patch));
                    if (plan.Fingerprint != join.Fingerprint)
                    {
                        throw new TpException(TpRefusal.PlanDiffers, $"this node plans {plan.Fingerprint} where the coordinator planned {join.Fingerprint} (a different container or AMQL version)");
                    }
                    if (GpuEngine.ChunkRowsFor(full) != join.ChunkRows || full.HiddenSize != join.Hidden ||
                        TpWire.SideBytes(plan, full, join.ChunkRows) != join.SideBytes)
                    {
                        throw new TpException(TpRefusal.PlanDiffers, "this node runs the model with other buffer shapes (a different AMQL version)");
                    }
                    if ((plan.Head is not null) != join.HeadDivided)
                    {
                        throw new TpException(TpRefusal.PlanDiffers, join.HeadDivided
                            ? "the coordinator divides the head by vocabulary and this node's plan does not"
                            : "this node's plan divides the head by vocabulary and the coordinator's does not");
                    }
                    // A membership this coordinator holds here from its previous life (same lineage,
                    // model, key and address; its link dead or silent) is freed first.
                    ReplaceStale(join, keyName, peerHost, ct);
                    if (_options.MakeRoom is { } makeRoom &&
                        makeRoom(plan.Bytes[join.Node] + _options.ShardMarginBytes, ct).GetAwaiter().GetResult() is { } noRoom)
                    {
                        throw new TpException(TpRefusal.NoRoom, noRoom);
                    }
                    membership = new TpMembership
                    {
                        Id = join.Cluster, Node = join.Node, Container = path, Coordinator = peer, Plan = plan, Joined = DateTime.UtcNow,
                        Model = join.Model, Identity = join.Identity, KeyName = keyName,
                        Lineage = join.Lineage ?? "", CoordinatorHost = peerHost,
                    };
                    if (!_memberships.TryAdd(join.Cluster, membership))
                    {
                        throw new TpException(TpRefusal.AlreadyMember, $"this node is already in cluster {join.Cluster}");
                    }
                    Log($"tp: joining cluster {join.Cluster} as node {join.Node} of {plan.Nodes} for {peer}: {ShardPlan.Gb(plan.Bytes[join.Node])} of {path}" +
                        (patch is null ? "" : $", patched ({patch.Entries.Count} tensors)"));
                    var slice = ShardSlicer.Slice(full, plan, join.Node);
                    links = new TpWorkerLinks(link, join.ChunkRows, join.Hidden, _options.CoordinatorTimeout, membership.Stop.Token, _options.DeviceGate,
                        join.SideBytes, TpWire.ReplyBeyondBytes(plan, full, join.ChunkRows, join.Node));
                    var role = new ShardRole { Node = join.Node, Plan = plan, Full = full, Worker = links };
                    engine = GpuEngine.CreateShard(role, slice.Plan, new WeightLoader(store, patch).WithSlices(slice.Slices));
                    // Its saved marks' pages: a folder of its own; those of this lineage's earlier
                    // memberships for the model that nobody holds any more go first.
                    TpPages.CleanStale(_options.PageRoot, join.Lineage, join.Model, _options.Log);
                    pages = TpPages.Open(_options.PageRoot, join.Lineage, join.Model, join.Cluster, join.Node);
                    engine.TpPageDir = pages.Folder;
                    if (ShardLoadDelay is { } delay)
                    {
                        // A test hook: the shard is on the device and the join not yet answered.
                        Log($"tp: shard loaded; the join's answer waits {delay.TotalMilliseconds:F0} ms (AMQL_TEST_SHARD_LOAD_DELAY_MS)");
                        ct.WaitHandle.WaitOne(delay);
                    }
                }
                catch (Exception e)
                {
                    string why = e is TpException ? e.Message : $"{e.GetType().Name}: {e.Message}";
                    control.RefuseAsync((e as TpException)?.Refusal ?? TpRefusal.Other, why, ct).GetAwaiter().GetResult();
                    Log($"tp: refused {peer}'s join: {why}");
                    if (membership is not null)
                    {
                        membership.State = "failed: " + why;
                    }
                    return;
                }
                control.SendAsync(TpMessage.Joined, ReadOnlyMemory<byte>.Empty, ct).GetAwaiter().GetResult();
                links.ExchangeAsync(ct).GetAwaiter().GetResult();
                break;
            }
            membership.State = "running";
            links.Run(engine, membership.Plan.HoldsAny(membership.Node));
            membership.State = membership.Stop.IsCancellationRequested ? "released (left)" : "released";
        }
        catch (Exception e)
        {
            if (membership is not null)
            {
                membership.State = "failed: " + e.Message;
            }
            Log($"tp: {peer}: {e.Message}");
        }
        finally
        {
            // Every part is freed even when one fails, and nothing escapes this thread: an exception
            // here would end the process, and the host serves other models and memberships.
            Free(() => engine?.Dispose(), "its shard's engine");
            Free(() => pages?.Dispose(), "its saved marks' pages");
            Free(() => links?.Dispose(), "its link buffers");
            Free(() => control?.Dispose(), "its control channel");
            Free(() => store?.Dispose(), "its operand store");
            Free(() => container?.Dispose(), "its container");
            try
            {
                link.DisposeAsync().AsTask().Wait(TimeSpan.FromSeconds(5));
            }
            catch
            {
                // Going anyway.
            }
            if (membership is not null)
            {
                _memberships.TryRemove(membership.Id, out _);
                Log($"tp: left cluster {membership.Id} ({membership.State})");
                try
                {
                    MembershipEnded?.Invoke(membership, membership.State);
                }
                catch (Exception e)
                {
                    Log($"tp: a membership's end was not taken: {e.Message}");
                }
            }
        }
    }

    private void Free(Action free, string what)
    {
        try
        {
            free();
        }
        catch (Exception e)
        {
            try
            {
                Log($"tp: freeing {what} failed: {e.Message}");
            }
            catch
            {
                // Nowhere to say it.
            }
        }
    }

    /// <summary>The address the link came from, without its port (what a stale membership is matched on).</summary>
    private static string HostOf(Link link)
    {
        try
        {
            return link.Remote switch
            {
                IPEndPoint ip => (ip.Address.IsIPv4MappedToIPv6 ? ip.Address.MapToIPv4() : ip.Address).ToString(),
                { } other => other.ToString() ?? "",
                null => "",
            };
        }
        catch
        {
            return "";
        }
    }

    /// <summary>
    /// A test hook, not a setting: <c>AMQL_TEST_SHARD_LOAD_DELAY_MS</c> holds a join's shard load open that many
    /// milliseconds after its weights are on the device and before the node answers the join, so a test can kill
    /// either side while a shard is loading (a tiny model loads at once). Read only here; unset, nothing waits.
    /// </summary>
    private static TimeSpan? ShardLoadDelay =>
        int.TryParse(Environment.GetEnvironmentVariable("AMQL_TEST_SHARD_LOAD_DELAY_MS"), out int ms) && ms > 0 ? TimeSpan.FromMilliseconds(ms) : null;

    /// <summary>How long a join waits for a stale membership's shard to be freed.</summary>
    internal static TimeSpan StaleFreeTimeout { get; set; } = TimeSpan.FromSeconds(30);

    /// <summary>
    /// Frees every membership this join's coordinator holds here from its previous life, before the
    /// new shard loads: a restarted coordinator does not wait out <see cref="TpNodeOptions.CoordinatorTimeout"/>.
    /// "The same coordinator and model" is all of: the lineage it names (non-empty), the model's name, the
    /// key it proved (by this node's name for it) and the address its link comes from (as this node's
    /// socket sees it, not as the coordinator names itself). The key is proved before anything here runs,
    /// so a host without the key replaces nothing, and a coordinator elsewhere with the key cannot evict
    /// another's membership by naming its lineage: its address differs.
    /// </summary>
    private void ReplaceStale(TpJoin join, string keyName, string peerHost, CancellationToken ct)
    {
        if (string.IsNullOrEmpty(join.Lineage) || peerHost.Length == 0)
        {
            return;
        }
        var stale = _memberships.Values.Where(m => m.Id != join.Cluster && m.Lineage == join.Lineage && m.Model == join.Model &&
                                                   m.KeyName == keyName && m.CoordinatorHost == peerHost).ToList();
        foreach (var m in stale)
        {
            Log($"tp: replacing membership {m.Id} ({m.Model}, {ShardPlan.Gb(m.Bytes)}): its coordinator {peerHost} joins again " +
                $"as cluster {join.Cluster}, so the old one is from its previous life");
            m.Stop.Cancel();
        }
        var deadline = DateTime.UtcNow + StaleFreeTimeout;
        while (stale.Any(m => _memberships.ContainsKey(m.Id)))
        {
            if (DateTime.UtcNow > deadline)
            {
                throw new TpException("this node still holds the shard of this coordinator's previous membership and could not free it in " +
                                      $"{StaleFreeTimeout.TotalSeconds:F0} s");
            }
            ct.ThrowIfCancellationRequested();
            Thread.Sleep(20);
        }
    }

    /// <summary>What a probe is told: this node's build, device, free memory and whether it holds the container.</summary>
    private TpOffer ProbeOffer(TpQuery query)
    {
        var offer = new TpOffer { CapacityBytes = Capacity(), Node = Environment.MachineName, Build = _options.Build };
        try
        {
            var (free, total) = GpuEngine.DeviceMemory();
            offer.FreeBytes = free;
            offer.TotalBytes = total;
            offer.Device = $"CUDA device, {ShardPlan.Gb(total)}";
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or InvalidOperationException)
        {
            offer.Device = "no CUDA device";
        }
        if (query.Identity.Length > 0)
        {
            offer.ContainerError = Resolve(query.ContainerPath, query.ContainerName, query.Identity, out _);
            offer.HasContainer = offer.ContainerError is null;
        }
        return offer;
    }

    /// <summary>Why a coordinator of <paramref name="build"/> asking for that container cannot be joined (another
    /// build; no such container, or another one), with its code; null and the container's directory otherwise.</summary>
    private TpException? Unjoinable(string build, string containerPath, string name, string identity, out string path)
    {
        path = "";
        if (BuildDiffers(build) is { } other)
        {
            return new TpException(TpRefusal.OtherBuild, other);
        }
        return Resolve(containerPath, name, identity, out path) is { } missing ? new TpException(TpRefusal.ContainerDiffers, missing) : null;
    }

    private string? BuildDiffers(string build) => build == _options.Build
        ? null
        : $"this node runs AMQL {_options.Build} and the coordinator {(build.Length > 0 ? build : "an unknown build")}: " +
          "every node of a cluster must run the same build";

    /// <summary>The patch that follows a join, in pieces, whole.</summary>
    private static byte[] ReceivePatch(TpControl control, long bytes, CancellationToken ct)
    {
        if (bytes > int.MaxValue)
        {
            throw new TpException($"a weight patch of {bytes:N0} bytes is larger than a join takes");
        }
        var patch = new byte[bytes];
        int at = 0;
        while (at < patch.Length)
        {
            var (kind, piece) = control.ReceiveAsync(ct).GetAwaiter().GetResult();
            if (kind != TpMessage.PatchChunk || piece.Length == 0 || piece.Length > patch.Length - at)
            {
                throw new TpException($"message {kind} of {piece.Length:N0} bytes where the weight patch's next piece was due");
            }
            piece.CopyTo(patch, at);
            at += piece.Length;
        }
        return patch;
    }

    /// <summary>The weight patch the coordinator sent, checked against its hash; null for none.</summary>
    private static WeightPatch? LoadPatch(byte[]? bytes, string? hash)
    {
        if (bytes is null)
        {
            return hash is null ? null : throw new TpException("the coordinator named a weight patch and sent none");
        }
        if (TpComputation.Hash(bytes) != hash)
        {
            throw new TpException("the weight patch arrived damaged (its hash differs from the coordinator's)");
        }
        string file = Path.Combine(Path.GetTempPath(), $"amql-tp-patch-{Guid.NewGuid():N}.safetensors");
        try
        {
            File.WriteAllBytes(file, bytes);
            return WeightPatch.Load(file);   // read whole: nothing maps the file after
        }
        finally
        {
            try
            {
                File.Delete(file);
            }
            catch (IOException)
            {
                // Left in the temp folder.
            }
        }
    }

    /// <summary>The keys a coordinator may prove now, by name.</summary>
    private IReadOnlyList<KeyValuePair<string, string>> KeysNow() =>
        (_options.Keys?.Invoke() ?? (string.IsNullOrEmpty(_options.Key) ? [] : [new("default", _options.Key)]))
        .Where(k => !string.IsNullOrEmpty(k.Value)).ToList();

    /// <summary>The challenge and response: the coordinator's nonce; ours and our proof under
    /// each key we hold (it needs one to be its own); its proof, which names the key. The key's
    /// name when both proved it, null otherwise.</summary>
    private string? Authenticate(TpControl control, CancellationToken ct)
    {
        var (kind, hello) = control.ReceiveAsync(ct).GetAwaiter().GetResult();
        if (kind != TpMessage.Hello || hello.Length != TpHandshake.Magic.Length + TpWire.NonceBytes ||
            !hello.AsSpan(0, TpHandshake.Magic.Length).SequenceEqual(TpHandshake.Magic))
        {
            // Text alone (TpMessage.Refuse): the peer may be of an older protocol, which reads only that.
            control.SendTextAsync(TpMessage.Refuse, "not a tensor-parallel hello of this protocol (another AMQL version?)", ct).GetAwaiter().GetResult();
            return null;
        }
        var keys = KeysNow();
        if (keys.Count == 0)
        {
            control.RefuseAsync(TpRefusal.Key, "this node has no cluster key set and refuses every join", ct).GetAwaiter().GetResult();
            Log($"tp: refused {control.Link.Peer.Node}: no cluster key set");
            return null;
        }
        var theirs = hello.AsSpan(TpHandshake.Magic.Length).ToArray();
        var ours = RandomNumberGenerator.GetBytes(TpWire.NonceBytes);
        var message = new byte[TpWire.NonceBytes + 32 * keys.Count];
        ours.CopyTo(message, 0);
        for (int k = 0; k < keys.Count; k++)
        {
            TpWire.Proof(keys[k].Value, "node", theirs, ours).CopyTo(message, TpWire.NonceBytes + 32 * k);
        }
        control.SendAsync(TpMessage.Proof, message, ct).GetAwaiter().GetResult();
        var (answer, proof) = control.ReceiveAsync(ct).GetAwaiter().GetResult();
        string? proved = null;
        if (answer == TpMessage.Proof)
        {
            foreach (var key in keys)
            {
                if (CryptographicOperations.FixedTimeEquals(proof, TpWire.Proof(key.Value, "coordinator", ours, theirs)))
                {
                    proved ??= key.Key;
                }
            }
        }
        if (proved is null)
        {
            if (answer == TpMessage.Proof)
            {
                control.RefuseAsync(TpRefusal.Key, "the coordinator did not prove the cluster key", ct).GetAwaiter().GetResult();
            }
            Log($"tp: refused {control.Link.Peer.Node}: wrong cluster key");
            return null;
        }
        control.SendAsync(TpMessage.Accept, ReadOnlyMemory<byte>.Empty, ct).GetAwaiter().GetResult();
        return proved;
    }

    /// <summary>Finds the container here; null and its directory when it is the one the
    /// coordinator has, the reason otherwise.</summary>
    private string? Resolve(string coordinatorPath, string name, string identity, out string path)
    {
        path = "";
        var candidates = new List<string>();
        if (_options.ResolveContainer?.Invoke(coordinatorPath, name) is { } resolved)
        {
            candidates.Add(resolved);
        }
        else
        {
            candidates.Add(coordinatorPath);
            candidates.AddRange(_options.ContainerRoots.Select(r => Path.Combine(r, name)));
            // A store keeps a container updated while served as versions (name, name@2, …), numbered on each
            // host alone: every version of the name, newest first; the identity picks the coordinator's.
            int at = name.LastIndexOf('@');
            string stem = at > 0 && int.TryParse(name.AsSpan(at + 1), out _) ? name[..at] : name;
            foreach (var root in _options.ContainerRoots.Where(Directory.Exists))
            {
                candidates.AddRange(Directory.EnumerateDirectories(root)
                    .Where(d => Path.GetFileName(d) is var f && (string.Equals(f, stem, StringComparison.OrdinalIgnoreCase) ||
                        (f.StartsWith(stem + "@", StringComparison.OrdinalIgnoreCase) && int.TryParse(f.AsSpan(stem.Length + 1), out _))))
                    .OrderByDescending(d => File.GetLastWriteTimeUtc(Path.Combine(d, "index.json"))));
            }
            candidates = candidates.Distinct(StringComparer.OrdinalIgnoreCase).ToList();
        }
        string? mismatch = null;
        foreach (var c in candidates)
        {
            if (!File.Exists(Path.Combine(c, "index.json")))
            {
                continue;
            }
            string here = TpIdentity.Of(c);
            if (here == identity)
            {
                path = c;
                return null;
            }
            mismatch = $"the container at {c} is not the coordinator's ({here} here, {identity} there)";
        }
        return mismatch ?? $"no container '{name}' on this node (looked at {string.Join(", ", candidates)})";
    }

    private long Capacity()
    {
        if (_options.DefaultCapacityBytes is { } given)
        {
            return given;
        }
        try
        {
            return Math.Max(0, GpuEngine.DeviceMemory().Free - _options.ReserveBytes);
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or InvalidOperationException)
        {
            return 0;
        }
    }

    public async ValueTask DisposeAsync()
    {
        _stop.Cancel();
        foreach (var m in _memberships.Values)
        {
            m.Stop.Cancel();
        }
        await _listener.DisposeAsync().ConfigureAwait(false);
        try
        {
            await _accepting.ConfigureAwait(false);
        }
        catch
        {
            // Stopped.
        }
        // The members' threads release their shards as their links close.
        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(30);
        while (!_memberships.IsEmpty && DateTime.UtcNow < deadline)
        {
            await Task.Delay(50).ConfigureAwait(false);
        }
    }
}

/// <summary>A container's identity: hashes of its <c>index.json</c> and system graph.</summary>
public static class TpIdentity
{
    public static string Of(string root)
    {
        static string Hash(string file) => File.Exists(file)
            ? Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(file))).ToLowerInvariant()[..24]
            : "none";
        string index = Path.Combine(root, "index.json");
        string? graph = null;
        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes(index));
            if (doc.RootElement.TryGetProperty("system_graph", out var g) && g.ValueKind == JsonValueKind.String)
            {
                graph = g.GetString();
            }
        }
        catch (JsonException)
        {
        }
        return $"{Hash(index)}/{Hash(Path.Combine(root, graph ?? "system_graph.json"))}";
    }
}

internal static class TpHandshake
{
    public static readonly byte[] Magic = Encoding.ASCII.GetBytes("AMQLTP04");
}

internal sealed class TpQuery
{
    public string ContainerPath { get; set; } = "";
    public string ContainerName { get; set; } = "";
    public string Identity { get; set; } = "";
    public string Build { get; set; } = "";

    /// <summary>A probe: the node answers what it is (an offer, with the fields below) whatever its build
    /// or containers, and nothing is joined.</summary>
    public bool Probe { get; set; }
}

internal sealed class TpOffer
{
    public long CapacityBytes { get; set; }
    public string Node { get; set; } = "";

    // Filled for a probe (TpQuery.Probe).
    public string? Build { get; set; }
    public string? Device { get; set; }
    public long? FreeBytes { get; set; }
    public long? TotalBytes { get; set; }
    public bool? HasContainer { get; set; }
    public string? ContainerError { get; set; }
}

internal sealed class TpJoin
{
    public Guid Cluster { get; set; }
    public int Node { get; set; }
    public string ContainerPath { get; set; } = "";
    public string ContainerName { get; set; } = "";
    public string Identity { get; set; } = "";
    public string Component { get; set; } = "target";
    public long[] Capacities { get; set; } = [];
    public long PlannedContext { get; set; }
    public int PlannedSequences { get; set; }
    public string KvFormat { get; set; } = "fp16";
    public int FfnUnitRows { get; set; } = 32;
    public int VocabularyUnitRows { get; set; } = ShardPlan.VocabularyUnitRows;
    public string Fingerprint { get; set; } = "";
    public int ChunkRows { get; set; }
    public int Hidden { get; set; }

    // ── a training membership (TpNode.Training.cs); empty for inference ──
    public const string TrainingKind = "train";

    public string Kind { get; set; } = "";

    /// <summary>The training host's own settings (opaque to the node service).</summary>
    public string? Training { get; set; }

    /// <summary>Bytes of the largest training message either side sends.</summary>
    public long MessageBytes { get; set; }

    /// <summary>How long a training member waits for the coordinator's next request (at
    /// least the node's own coordinator timeout): a step can keep the coordinator busy for
    /// minutes between two requests to one worker.</summary>
    public int IdleSeconds { get; set; }

    // What the computation is beyond the plan's geometry (TpComputation).
    public string Model { get; set; } = "";
    public string Build { get; set; } = "";
    public string Graph { get; set; } = "";
    public string Settings { get; set; } = "";
    public TpContext? Context { get; set; }

    /// <summary>The coordinator's name for itself that survives its restarts (TpClusterOptions.Lineage);
    /// a join with the same lineage, model, key and address replaces a stale membership.</summary>
    public string? Lineage { get; set; }

    // A weight patch, sent right after the join (TpMessage.PatchChunk): its SHA-256 and length.
    public string? PatchHash { get; set; }
    public long PatchBytes { get; set; }

    // The divisions the coordinator planned with (ShardDivisions), and the most side data an
    // exchange brings (TpWire.SideBytes).
    public int Divisions { get; set; }
    public long SideBytes { get; set; }

    // Whether the coordinator's plan divides the head by vocabulary (VocabularyUnitRows rows a unit).
    public bool HeadDivided { get; set; }

    // The drafter the coordinator runs beside the model: its fixed bytes there, and the layers whose
    // mixer stays whole there (it reads their caches). Absent (0, none) from a join without one.
    public long DrafterBytes { get; set; }
    public int[] CoordinatorMixers { get; set; } = [];

    public ShardOptions Options(OperandStore store, WeightPatch? patch) => new()
    {
        DrafterBytes = DrafterBytes,
        CoordinatorMixers = CoordinatorMixers ?? [],
        PlannedContext = PlannedContext,
        PlannedSequences = PlannedSequences,
        KvFormat = KvFormat,
        FfnUnitRows = FfnUnitRows,
        Divisions = (ShardDivisions)Divisions,
        VocabularyUnitRows = VocabularyUnitRows,
        ExchangeBytes = (long)ChunkRows * Hidden * 4,   // as the coordinator counts its staging buffers
        BytesOf = TpCluster.DeviceBytes(store, patch),
        SliceRefusal = new WeightLoader(store, patch).SliceRefusal,
    };
}
