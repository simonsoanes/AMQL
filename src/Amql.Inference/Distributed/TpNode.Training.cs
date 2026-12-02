using Amql.Cluster.Transport;
using Amql.Vindex3;

namespace Amql.Inference.Distributed;

public sealed partial class TpNode
{
    /// <summary>
    /// A training membership (TpJoin.Kind = train), on the coordinator's link thread after
    /// the key proof and the container query: the same computation checks as an inference
    /// join (the build, the container's identity, its system graph as trained, the settings
    /// that change a node's arithmetic), then the host loads the shard and checks it plans
    /// the coordinator's fingerprint, the node answers Joined (or Refuse with the reason),
    /// then the member serves the coordinator over a <see cref="TpTrainChannel"/> until it
    /// is released or the link drops. The caller (Serve) closes the control and the link.
    /// A training join carries no weight patch and no context extension (refused by name),
    /// and does not take the host's device gate or ask it for room (amql-server's).
    /// </summary>
    private void ServeTraining(Link link, TpControl control, TpJoin join, string peer, string keyName, CancellationToken ct)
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
                if (Unjoinable(join.Build, join.ContainerPath, join.ContainerName, join.Identity, out string path) is { } refusal)
                {
                    throw refusal;
                }
                if (join.PatchBytes > 0 || join.PatchHash is not null)
                {
                    throw new TpException("a training join takes no weight patch (train from a container with the patch baked in)");
                }
                if (join.Context is not null)
                {
                    throw new TpException("a training join takes no context extension");
                }
                using (var opened = Vindex3Container.Open(path))
                {
                    if (TpComputation.GraphOf(opened) != join.Graph)
                    {
                        throw new TpException(TpRefusal.GraphDiffers, "this node runs the model differently: its system graph differs from the coordinator's");
                    }
                }
                if (TpComputation.SettingsDiffer(join.Settings) is { } differ)
                {
                    throw new TpException(TpRefusal.SettingsDiffer, differ);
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
                    throw new TpException(TpRefusal.PlanDiffers, $"this node plans {member.Plan.Fingerprint} where the coordinator planned {join.Fingerprint}");
                }
                membership = new TpMembership
                {
                    Id = join.Cluster, Node = join.Node, Container = path, Coordinator = peer, Plan = member.Plan, Joined = DateTime.UtcNow,
                    Model = join.Model, Identity = join.Identity, KeyName = keyName,
                };
                if (!_memberships.TryAdd(join.Cluster, membership))
                {
                    membership = null;
                    throw new TpException(TpRefusal.AlreadyMember, $"this node is already in cluster {join.Cluster}");
                }
                var idle = TimeSpan.FromSeconds(Math.Max(join.IdleSeconds, _options.CoordinatorTimeout.TotalSeconds));
                channel = new TpTrainChannel(link, join.MessageBytes, idle);
            }
            catch (Exception e)
            {
                string why = e is TpException ? e.Message : $"{e.GetType().Name}: {e.Message}";
                control.RefuseAsync((e as TpException)?.Refusal ?? TpRefusal.Other, why, ct).GetAwaiter().GetResult();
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
}
