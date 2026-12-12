using System.Globalization;
using System.Security.Cryptography;
using System.Text;

namespace Amql.Server;

/// <summary>
/// A model's state fingerprint: <c>amql-</c> + the first 24 hex digits of SHA-256 over the container's
/// identity (what cluster nodes compare, <see cref="Amql.Inference.Distributed.TpIdentity"/>), then each
/// Entail adapter in order and each LoRA sorted by name, each as its kind, name, payload hash (the adapter's
/// <c>sha256</c>) and, for a LoRA, its weight. The parts are newline-separated UTF-8; a LoRA's weight is
/// written round-trippable (<c>R</c>, invariant culture). Names cannot hold newlines. It changes exactly
/// when what the model computes with changes. One static helper, so it can be checked without a model.
/// </summary>
public static class StateFingerprint
{
    public static string Of(string containerIdentity,
        IEnumerable<(string Name, string? Sha256)> entail,
        IEnumerable<(string Name, string? Sha256, double Weight)> loras)
    {
        var sb = new StringBuilder();
        sb.Append(containerIdentity).Append('\n');
        foreach (var (name, sha) in entail)
        {
            sb.Append("entail\n").Append(name).Append('\n').Append(sha ?? "").Append('\n');
        }
        foreach (var (name, sha, weight) in loras.OrderBy(l => l.Name, StringComparer.Ordinal))
        {
            sb.Append("lora\n").Append(name).Append('\n').Append(sha ?? "").Append('\n')
              .Append(weight.ToString("R", CultureInfo.InvariantCulture)).Append('\n');
        }
        return "amql-" + Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(sb.ToString())))[..24];
    }
}
