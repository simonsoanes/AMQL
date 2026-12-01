namespace Amql.Cluster;

/// <summary>A failure in a transfer, a link or a storage queue.</summary>
public sealed class ClusterException : Exception
{
    public ClusterException(string message) : base(message) { }
    public ClusterException(string message, Exception inner) : base(message, inner) { }
}
