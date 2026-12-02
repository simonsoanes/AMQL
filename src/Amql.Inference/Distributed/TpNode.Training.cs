using Amql.Cluster.Transport;

namespace Amql.Inference.Distributed;

public sealed partial class TpNode
{
    /// <summary>
    /// A training membership (TpJoin.Kind = train), on the coordinator's link thread after
    /// the key proof and the container query: the host loads the shard and checks it plans
    /// the coordinator's fingerprint, the node answers Joined (or Refuse with the reason),
    /// then the member serves the coordinator over a <see cref="TpTrainChannel"/> until it
    /// is released or the link drops. The caller (Serve) closes the control and the link.
    /// </summary>
    private void ServeTraining(Link link, TpControl control, TpJoin join, string peer, CancellationToken ct)
    {
        TpMembership? membership = null;
        ITpTrainingMember? member = null;
        TpTrainChannel? channel = null;
        try
        {
            try
            {
                if (_options.Training is not { } host)
                {
                    throw new TpException("this node takes no training memberships (it was started without a training host)");
                }
                if (Resolve(join.ContainerPath, join.ContainerName, join.Identity, out string path) is { } refusal)
                {
                    throw new TpException(refusal);
                }
                if (join.MessageBytes < 4096)
                {
                    throw new TpException($"a training channel of {join.MessageBytes} bytes");
                }
                Log($"tp: joining training cluster {join.Cluster} as node {join.Node} for {peer} ({path})");
                member = host.Join(new TpTrainingJoin
                {
                    Cluster = join.Cluster, Node = join.Node, ContainerPath = path, Component = join.Component,
                    Capacities = join.Capacities, Fingerprint = join.Fingerprint, Settings = join.Training ?? "", Log = _options.Log,
                });
                if (member.Plan.Fingerprint != join.Fingerprint)
                {
                    throw new TpException($"this node plans {member.Plan.Fingerprint} where the coordinator planned {join.Fingerprint}");
                }
                membership = new TpMembership
                {
                    Id = join.Cluster, Node = join.Node, Container = path, Coordinator = peer, Plan = member.Plan, Joined = DateTime.UtcNow,
                };
                if (!_memberships.TryAdd(join.Cluster, membership))
                {
                    membership = null;
                    throw new TpException($"this node is already in cluster {join.Cluster}");
                }
                var idle = TimeSpan.FromSeconds(Math.Max(join.IdleSeconds, _options.CoordinatorTimeout.TotalSeconds));
                channel = new TpTrainChannel(link, join.MessageBytes, idle);
            }
            catch (Exception e)
            {
                string why = e is TpException ? e.Message : $"{e.GetType().Name}: {e.Message}";
                control.SendTextAsync(TpMessage.Refuse, why, ct).GetAwaiter().GetResult();
                Log($"tp: refused {peer}'s training join: {why}");
                if (membership is not null)
                {
                    membership.State = "failed: " + why;
                }
                return;
            }
            control.SendAsync(TpMessage.Joined, ReadOnlyMemory<byte>.Empty, ct).GetAwaiter().GetResult();
            membership.State = "training";
            member.Run(channel, membership.Stop.Token);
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
            member?.Dispose();
            channel?.Dispose();
            if (membership is not null)
            {
                _memberships.TryRemove(membership.Id, out _);
                Log($"tp: left training cluster {membership.Id} ({membership.State})");
            }
        }
    }
}
