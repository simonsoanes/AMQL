using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Amql.Cluster.Transport;

namespace Amql.Inference.Distributed;

/// <summary>What a probe learned about one node, without joining it.</summary>
public sealed record TpProbeResult
{
    public required string Address { get; init; }

    /// <summary>A link opened and the node answered a hello of this protocol.</summary>
    public bool Reachable { get; init; }

    /// <summary>Both sides proved the key; null when the probe did not get that far.</summary>
    public bool? KeyOk { get; init; }

    /// <summary>The node's AMQL build (after the key was proved).</summary>
    public string? Version { get; init; }

    public bool? SameBuild { get; init; }
    public string? Device { get; init; }
    public long? FreeBytes { get; init; }
    public long? TotalBytes { get; init; }

    /// <summary>What the node offers a cluster that names no capacity.</summary>
    public long? CapacityBytes { get; init; }

    /// <summary>Whether the node holds the container asked about; null when none was.</summary>
    public bool? HasContainer { get; init; }

    public string? Error { get; init; }

    /// <summary>A refusal that waiting will not heal (another key, another build, another or no container):
    /// an operator must change the node.</summary>
    public bool Refused => KeyOk == false || SameBuild == false || HasContainer == false;
}

/// <summary>
/// Asks a node what it is (docs/tensor-parallel.md, "Operating a cluster"): connects, proves the key
/// both ways and sends a query marked as a probe, which the node answers with its build, device, free
/// memory and whether it holds a container, whatever they are; then the link closes. Nothing is joined
/// and nothing on the node changes.
/// </summary>
public static class TpProbe
{
    public static async Task<TpProbeResult> ProbeAsync(string address, EndPoint endpoint, string key, string? containerPath,
        TimeSpan timeout, LinkOptions? link = null, CancellationToken ct = default)
    {
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(ct);
        deadline.CancelAfter(timeout);
        Link connected;
        try
        {
            connected = await LinkFactory.ConnectAsync(endpoint, link ?? TpWire.LinkDefaults(), deadline.Token).ConfigureAwait(false);
        }
        catch (Exception e) when (!ct.IsCancellationRequested)
        {
            return new TpProbeResult
            {
                Address = address,
                Error = e is OperationCanceledException ? $"cannot connect: no answer in {timeout.TotalSeconds:F0} s" : $"cannot connect: {e.Message}",
            };
        }
        var control = new TpControl(connected);
        try
        {
            var mine = RandomNumberGenerator.GetBytes(TpWire.NonceBytes);
            await control.SendAsync(TpMessage.Hello, TpHandshake.Magic.Concat(mine).ToArray(), deadline.Token).ConfigureAwait(false);
            var (kind, body) = await control.ReceiveAsync(deadline.Token).ConfigureAwait(false);
            if (TpMessage.DecodeRefusal(kind, body) is { } refused)
            {
                // A node with no key refuses the hello; one of another protocol too.
                return new TpProbeResult
                {
                    Address = address, Reachable = true, KeyOk = refused.Code == TpRefusal.Key ? false : null, Error = $"refused: {refused.Text}",
                    SameBuild = refused.Code == TpRefusal.OtherBuild ? false : null,
                };
            }
            if (kind != TpMessage.Proof || body.Length < TpWire.NonceBytes + 32 || (body.Length - TpWire.NonceBytes) % 32 != 0)
            {
                return new TpProbeResult { Address = address, Reachable = true, Error = $"answered the hello with message {kind}" };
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
                return new TpProbeResult { Address = address, Reachable = true, KeyOk = false, Error = "did not prove the cluster key (it holds another key)" };
            }
            await control.SendAsync(TpMessage.Proof, TpWire.Proof(key, "coordinator", theirs, mine), deadline.Token).ConfigureAwait(false);
            (kind, body) = await control.ReceiveAsync(deadline.Token).ConfigureAwait(false);
            if (kind != TpMessage.Accept)
            {
                return new TpProbeResult { Address = address, Reachable = true, KeyOk = false, Error = $"refused: {TpMessage.Unexpected(kind, body).Text}" };
            }
            var query = new TpQuery { Build = TpComputation.Build, Probe = true };
            if (containerPath is not null)
            {
                string full = Path.GetFullPath(containerPath);
                query.ContainerPath = full;
                query.ContainerName = Path.GetFileName(Path.TrimEndingDirectorySeparator(full));
                query.Identity = TpIdentity.Of(full);
            }
            await control.SendAsync(TpMessage.Query, JsonSerializer.SerializeToUtf8Bytes(query), deadline.Token).ConfigureAwait(false);
            (kind, body) = await control.ReceiveAsync(deadline.Token).ConfigureAwait(false);
            if (kind != TpMessage.Offer)
            {
                return new TpProbeResult { Address = address, Reachable = true, KeyOk = true, Error = $"refused: {TpMessage.Unexpected(kind, body).Text}" };
            }
            var offer = JsonSerializer.Deserialize<TpOffer>(body)!;
            await control.DoneAsync().ConfigureAwait(false);   // nothing more: the node ends as asked
            bool same = offer.Build == TpComputation.Build;
            string? error = !same
                ? $"this node runs AMQL {offer.Build ?? "of an unknown build"} and this host {TpComputation.Build}: every node of a cluster must run the same build"
                : offer.ContainerError;
            return new TpProbeResult
            {
                Address = address, Reachable = true, KeyOk = true, Version = offer.Build, SameBuild = same, Device = offer.Device,
                FreeBytes = offer.FreeBytes, TotalBytes = offer.TotalBytes, CapacityBytes = offer.CapacityBytes,
                HasContainer = containerPath is null ? null : offer.HasContainer, Error = error,
            };
        }
        catch (Exception e) when (!ct.IsCancellationRequested)
        {
            return new TpProbeResult
            {
                Address = address, Reachable = true,
                Error = e is OperationCanceledException ? $"no answer in {timeout.TotalSeconds:F0} s" : e.Message,
            };
        }
        finally
        {
            control.Dispose();
            try
            {
                await connected.DisposeAsync().ConfigureAwait(false);
            }
            catch
            {
                // Going anyway.
            }
        }
    }
}
