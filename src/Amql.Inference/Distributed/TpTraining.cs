using System.Text;
using System.Text.Json;
using Amql.Vindex3;

namespace Amql.Inference.Distributed;

// ── training memberships: the extension point (docs/tensor-parallel-training-review.md) ──
//
// The node service and the handshake are the inference ones (TpNode, TpCluster): the same
// key proof, the same container identity, the same shard planner and plan fingerprint.
// What a training member does once joined lives in Amql.Train (which this assembly cannot
// reference), behind ITpTrainingHost; the coordinator reaches it through TpTrainingLink
// and talks to it over a TpTrainChannel.

/// <summary>What a node is asked to hold when a coordinator joins it for training.</summary>
public sealed class TpTrainingJoin
{
    public required Guid Cluster { get; init; }
    public required int Node { get; init; }

    /// <summary>This node's copy of the coordinator's container (identity already checked).</summary>
    public required string ContainerPath { get; init; }

    public required string Component { get; init; }
    public required IReadOnlyList<long> Capacities { get; init; }

    /// <summary>The coordinator's shard plan; the member must plan the same.</summary>
    public required string Fingerprint { get; init; }

    /// <summary>The training host's settings, as the coordinator wrote them.</summary>
    public required string Settings { get; init; }

    public Action<string>? Log { get; init; }
}

/// <summary>Builds a node's training shard (Amql.Train supplies it; see TpNodeOptions.Training).</summary>
public interface ITpTrainingHost
{
    /// <summary>Loads this node's shard; throws (the message is the refusal sent back) when it cannot.</summary>
    ITpTrainingMember Join(TpTrainingJoin join);
}

/// <summary>A node's training shard while it is a member.</summary>
public interface ITpTrainingMember : IDisposable
{
    /// <summary>The shard plan the member built (its fingerprint must be the coordinator's).</summary>
    ShardPlan Plan { get; }

    /// <summary>Serves the coordinator's requests until it releases the node, the link
    /// drops, the coordinator is silent past the channel's timeout, or <paramref name="stop"/>.</summary>
    void Run(TpTrainChannel channel, CancellationToken stop);
}

/// <summary>A worker the coordinator has connected to and authenticated for training,
/// before it joins (<see cref="JoinAsync"/>).</summary>
public sealed class TpTrainingLink : IAsyncDisposable
{
    private readonly TpPeerLink _peer;
    private bool _disposed;

    internal TpTrainingLink(TpPeerLink peer)
    {
        _peer = peer;
    }

    public int Node => _peer.Node;
    public string Address => _peer.Address;

    /// <summary>What the node gives the model: the coordinator's override, else its offer.</summary>
    public long Capacity => _peer.Capacity;

    /// <summary>The host name the node reported, and the link's path.</summary>
    public string Name => _peer.Link.Peer.Node;

    public string Description => _peer.Link.Description;

    /// <summary>Asks the node to load its shard of a training run; returns the channel the
    /// run talks over. Refused with the node's reason as a <see cref="TpException"/>.</summary>
    public async Task<TpTrainChannel> JoinAsync(Guid cluster, string containerPath, string component, IReadOnlyList<long> capacities,
        string fingerprint, string settings, long messageBytes, TimeSpan replyTimeout, TimeSpan workerIdle, CancellationToken ct)
    {
        var join = new TpJoin
        {
            Cluster = cluster, Node = Node, ContainerPath = Path.GetFullPath(containerPath),
            ContainerName = Path.GetFileName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(containerPath))),
            Identity = TpIdentity.Of(containerPath), Component = component, Capacities = [.. capacities],
            Fingerprint = fingerprint, Kind = TpJoin.TrainingKind, Training = settings, MessageBytes = messageBytes,
            IdleSeconds = (int)Math.Min(int.MaxValue, Math.Ceiling(workerIdle.TotalSeconds)),
            // The computation checks every join makes (TpComputation); training has no patch or context extension.
            Model = Path.GetFileName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(containerPath))),
            Build = TpComputation.Build, Graph = GraphOf(containerPath), Settings = TpComputation.Settings,
        };
        await _peer.Control.SendAsync(TpMessage.Join, JsonSerializer.SerializeToUtf8Bytes(join), ct).ConfigureAwait(false);
        var (kind, body) = await _peer.Control.ReceiveAsync(ct).ConfigureAwait(false);
        if (kind != TpMessage.Joined)
        {
            var (code, why) = TpMessage.Unexpected(kind, body);
            throw new TpException(code, $"node {Node} ({Address}) could not join: {why}");
        }
        return new TpTrainChannel(_peer.Link, messageBytes, replyTimeout);
    }

    private static string GraphOf(string containerPath)
    {
        using var container = Vindex3Container.Open(containerPath);
        return TpComputation.GraphOf(container);
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        _peer.Control.Dispose();
        await _peer.Link.DisposeAsync().ConfigureAwait(false);
    }
}

public sealed partial class TpCluster
{
    /// <summary>
    /// Connects to <paramref name="peers"/> for a training run: the key proved both ways and
    /// each node's container checked against <paramref name="containerPath"/>'s identity, as
    /// <see cref="FormAsync"/> does, but nothing loaded. The caller plans, then joins each.
    /// </summary>
    public static async Task<IReadOnlyList<TpTrainingLink>> ConnectForTrainingAsync(string containerPath, TpClusterOptions options,
        IReadOnlyList<TpPeer> peers, string key, CancellationToken ct = default)
    {
        if (string.IsNullOrEmpty(key))
        {
            throw new TpException("a cluster needs a shared key (--tp-key or AMQL_CLUSTER_KEY)");
        }
        var connected = await ConnectAllAsync(containerPath, options, peers, key, ct).ConfigureAwait(false);
        return connected.Select(p => new TpTrainingLink(p)).ToList();
    }
}
