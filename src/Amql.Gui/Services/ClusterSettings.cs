using System.Text.Json.Serialization;

namespace Amql.Gui.Services;

/// <summary>
/// The server's part in clusters (docs/tensor-parallel.md, "The GUI"): whether it accepts joins from
/// other servers' coordinators and where, what it gives a cluster, its key (protected, never in clear),
/// and the other AMQL servers a model can be run across. Kept apart from <see cref="AppSettings"/>
/// so that the cluster logic can be built and tested without the rest of the app.
/// </summary>
public sealed class ClusterSettings
{
    /// <summary>Open the node endpoint (<c>--cluster-listen</c>) when the app starts the server.</summary>
    public bool AcceptJoins { get; set; }

    /// <summary>The interface the node endpoint listens on: 0.0.0.0 for every one.</summary>
    public string ListenAddress { get; set; } = "0.0.0.0";

    public int ListenPort { get; set; } = 7100;

    /// <summary><c>--cluster-capacity</c> GB: what this server gives a cluster that does not say; null: its free device memory, less a reserve.</summary>
    public double? CapacityGb { get; set; }

    /// <summary>The cluster key as <see cref="SecretStore"/> keeps it (DPAPI on Windows, a private file elsewhere); never the key itself.</summary>
    public string? ProtectedKey { get; set; }

    /// <summary>Other AMQL servers, by their cluster address.</summary>
    public List<ClusterServer> Servers { get; set; } = new();

    [JsonIgnore]
    public string ListenEndpoint => $"{ListenAddress.Trim()}:{ListenPort}";

    [JsonIgnore]
    public bool HasKey => !string.IsNullOrEmpty(ProtectedKey);
}

/// <summary>Another AMQL server: a name for people and the address its node endpoint listens on (its <c>--cluster-listen</c>).</summary>
public sealed class ClusterServer
{
    public string Name { get; set; } = string.Empty;

    /// <summary>host:port of its node endpoint.</summary>
    public string Address { get; set; } = string.Empty;

    /// <summary>Its own cluster key, when it holds a different one from this server's, as <see cref="SecretStore"/>
    /// keeps it; null: it holds this server's key.</summary>
    public string? ProtectedKey { get; set; }

    [JsonIgnore]
    public bool HasOwnKey => !string.IsNullOrEmpty(ProtectedKey);

    [JsonIgnore]
    public string Label => string.IsNullOrWhiteSpace(Name) ? Address : Name.Trim();
}
