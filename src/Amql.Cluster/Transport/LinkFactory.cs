using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;

namespace Amql.Cluster.Transport;

/// <summary>
/// Opens links. A link starts as one TCP connection that carries both nodes'
/// Hello (platform, stripe count, RDMA address). If both have an active RDMA
/// port on the same kind of fabric the link becomes RDMA (verbs between Linux
/// nodes, NetworkDirect between Windows nodes); otherwise the connector opens
/// the extra TCP stripes. So two DGX nodes link over RoCE, two Windows
/// workstations over ND, and a Windows workstation and a DGX over TCP, with
/// the same call.
/// </summary>
public static class LinkFactory
{
    /// <summary>Connects to a listening node.</summary>
    public static async Task<Link> ConnectAsync(EndPoint endpoint, LinkOptions? options = null, CancellationToken ct = default)
    {
        options ??= new LinkOptions();
        endpoint = await ResolveAsync(endpoint, ct).ConfigureAwait(false);
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(options.ConnectTimeout);
        var session = Guid.NewGuid();
        var control = new Socket(endpoint.AddressFamily, SocketType.Stream, ProtocolType.Tcp);
        RdmaOffer? offer = null;
        try
        {
            Wire.Tune(control, 0);
            await control.ConnectAsync(endpoint, timeout.Token).ConfigureAwait(false);
            offer = RdmaOffer.Create(options, control.LocalEndPoint, listen: false);
            var me = Describe(options, offer);
            await Wire.SendFramedAsync(control, Wire.EncodeHello(session, me), timeout.Token).ConfigureAwait(false);
            var (_, _, peer, _) = Wire.Decode(await Wire.ReceiveFramedAsync(control, timeout.Token).ConfigureAwait(false));
            var link = await FinishAsync(control, offer, me, peer!, options, timeout.Token, async () =>
            {
                int stripes = Math.Min(me.Stripes, peer!.Stripes);
                var data = new Socket[stripes];
                for (int i = 0; i < stripes; i++)
                {
                    data[i] = new Socket(endpoint.AddressFamily, SocketType.Stream, ProtocolType.Tcp);
                    Wire.Tune(data[i], options.SocketBufferBytes);
                    await data[i].ConnectAsync(endpoint, timeout.Token).ConfigureAwait(false);
                    await Wire.SendFramedAsync(data[i], Wire.EncodeStripe(session, i), timeout.Token).ConfigureAwait(false);
                }
                // The listener answers once every stripe has arrived, so the
                // first write cannot race a stripe still in its handshake.
                await Wire.ReceiveExactAsync(control, new byte[1], timeout.Token).ConfigureAwait(false);
                return data;
            }).ConfigureAwait(false);
            return link;
        }
        catch
        {
            offer?.Dispose();
            control.Dispose();
            throw;
        }
    }

    public static Task<Link> ConnectAsync(string host, int port, LinkOptions? options = null, CancellationToken ct = default) =>
        ConnectAsync(new DnsEndPoint(host, port), options, ct);

    /// <summary>A host name becomes one address (IPv4 first), so every stripe dials the same machine.</summary>
    private static async Task<EndPoint> ResolveAsync(EndPoint endpoint, CancellationToken ct)
    {
        if (endpoint is not DnsEndPoint dns)
        {
            return endpoint;
        }
        if (IPAddress.TryParse(dns.Host, out var ip))
        {
            return new IPEndPoint(ip, dns.Port);
        }
        var all = await Dns.GetHostAddressesAsync(dns.Host, ct).ConfigureAwait(false);
        var pick = all.FirstOrDefault(a => a.AddressFamily == AddressFamily.InterNetwork) ?? all.FirstOrDefault()
            ?? throw new ClusterException($"{dns.Host} has no address");
        return new IPEndPoint(pick, dns.Port);
    }

    internal static PeerInfo Describe(LinkOptions options, RdmaOffer offer) =>
        new(options.NodeName, Wire.OsName, Wire.ArchName, Math.Clamp(options.Stripes, 1, 64), offer.Verbs?.Address, offer.Nd?.Address);

    /// <summary>
    /// Both sides run this with the same two Hellos, so both reach the same
    /// decision. It owns <paramref name="offer"/>: the endpoint it uses goes
    /// to the link and the rest is released.
    /// </summary>
    internal static async Task<Link> FinishAsync(Socket control, RdmaOffer offer, PeerInfo me, PeerInfo peer, LinkOptions options,
        CancellationToken ct, Func<Task<Socket[]>> openStripes)
    {
        try
        {
            if (offer.Verbs is { } verbs && peer.Rdma != null && peer.Rdma.LinkLayer == me.Rdma!.LinkLayer)
            {
                verbs.Connect(peer.Rdma);
                verbs.PrepareReceives();
                // Both queue pairs must be ready to receive before either side writes.
                await Wire.SendFramedAsync(control, [1, 0, 0, 0, 0], ct).ConfigureAwait(false);
                await Wire.ReceiveFramedAsync(control, ct).ConfigureAwait(false);
                return new RdmaLink(peer, control, offer.TakeVerbs(), options);
            }
            // NetworkDirect: the side that opened an ND listener (the TCP listener) accepts, the other dials it.
            if (offer.Nd is { } nd && peer.Nd != null && (me.Nd!.Port != 0) != (peer.Nd.Port != 0))
            {
                if (me.Nd.Port != 0)
                {
                    await Task.Run(() => nd.Accept(options.ConnectTimeout), ct).ConfigureAwait(false);
                }
                else
                {
                    await Task.Run(() => nd.Connect(peer.Nd.EndPoint, options.ConnectTimeout), ct).ConfigureAwait(false);
                }
                return new RdmaLink(peer, control, offer.TakeNd(), options);
            }
            if (options.Transport == TransportPreference.RdmaOnly)
            {
                throw new ClusterException(me.Rdma == null && me.Nd == null ? $"RDMA required but this node has none: {offer.Why}"
                    : peer.Rdma == null && peer.Nd == null ? $"RDMA required but {peer.Node} has no usable RDMA port"
                    : $"RDMA required but the two nodes have no RDMA path in common (this node: {Kind(me)}, {peer.Node}: {Kind(peer)})");
            }
        }
        finally
        {
            offer.Dispose();
        }
        var data = await openStripes().ConfigureAwait(false);
        return new TcpLink(peer, control, data, options);
    }

    private static string Kind(PeerInfo p) =>
        p.Rdma != null ? (p.Rdma.IsEthernet ? "verbs RoCE" : "verbs InfiniBand") : p.Nd != null ? "NetworkDirect" : "none";
}

/// <summary>
/// The RDMA endpoint a node offers in its Hello before it knows the peer:
/// a verbs queue pair in INIT (Linux), or a NetworkDirect queue pair on the
/// adapter that owns the control connection's local address (Windows; the
/// listening side also opens an ND listener).
/// </summary>
internal sealed class RdmaOffer : IDisposable
{
    public VerbsQueuePair? Verbs { get; private set; }
    public NdQueuePair? Nd { get; private set; }
    public string? Why { get; private set; }

    public static RdmaOffer Create(LinkOptions options, EndPoint? local, bool listen)
    {
        var offer = new RdmaOffer();
        if (options.Transport == TransportPreference.TcpOnly)
        {
            offer.Why = "TCP requested";
            return offer;
        }
        if (OperatingSystem.IsWindows())
        {
            if (local is IPEndPoint ip && !IPAddress.IsLoopback(ip.Address))
            {
                var adapter = NdAdapter.ForAddress(ip.Address, out string? why);
                if (adapter != null)
                {
                    try
                    {
                        offer.Nd = new NdQueuePair(adapter, ip.Address, listen);
                    }
                    catch (ClusterException e)
                    {
                        why = e.Message;
                    }
                }
                offer.Why = why;
            }
            else
            {
                offer.Why = "the link's TCP connection is on loopback, not an RDMA adapter";
            }
        }
        else
        {
            var dev = RdmaDevice.Open(options, out string? why);
            if (dev != null)
            {
                offer.Verbs = new VerbsQueuePair(dev);
            }
            offer.Why = why;
        }
        if (offer.Verbs == null && offer.Nd == null && options.Transport == TransportPreference.RdmaOnly)
        {
            throw new ClusterException("RDMA required but unavailable: " + offer.Why);
        }
        return offer;
    }

    public VerbsQueuePair TakeVerbs()
    {
        var v = Verbs!;
        Verbs = null;
        return v;
    }

    public NdQueuePair TakeNd()
    {
        var n = Nd!;
        Nd = null;
        return n;
    }

    public void Dispose()
    {
        Verbs?.Dispose();
        Nd?.Dispose();
        Verbs = null;
        Nd = null;
    }
}

/// <summary>Accepts links from other nodes on one port.</summary>
public sealed class LinkListener : IAsyncDisposable
{
    private readonly Socket _socket;
    private readonly LinkOptions _options;
    private readonly ConcurrentDictionary<Guid, PendingSession> _sessions = new();
    private readonly System.Threading.Channels.Channel<Link> _accepted = System.Threading.Channels.Channel.CreateUnbounded<Link>();
    private readonly CancellationTokenSource _stop = new();
    private readonly Task _acceptLoop;

    private LinkListener(Socket socket, LinkOptions options)
    {
        _socket = socket;
        _options = options;
        _acceptLoop = AcceptLoopAsync();
    }

    public EndPoint LocalEndPoint => _socket.LocalEndPoint!;

    /// <summary>Listens on all interfaces (IPv4 and IPv6) on <paramref name="port"/> (0 = any free port).</summary>
    public static LinkListener Start(int port, LinkOptions? options = null) => Start(new IPEndPoint(IPAddress.IPv6Any, port), options);

    public static LinkListener Start(IPEndPoint endpoint, LinkOptions? options = null)
    {
        var s = new Socket(endpoint.AddressFamily, SocketType.Stream, ProtocolType.Tcp);
        if (endpoint.AddressFamily == AddressFamily.InterNetworkV6)
        {
            s.DualMode = true;
        }
        s.Bind(endpoint);
        s.Listen(256);
        return new LinkListener(s, options ?? new LinkOptions());
    }

    /// <summary>The next link a peer opened to us.</summary>
    public ValueTask<Link> AcceptAsync(CancellationToken ct = default) => _accepted.Reader.ReadAsync(ct);

    private async Task AcceptLoopAsync()
    {
        try
        {
            while (!_stop.IsCancellationRequested)
            {
                var s = await _socket.AcceptAsync(_stop.Token).ConfigureAwait(false);
                _ = HandleAsync(s);
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch (ObjectDisposedException)
        {
        }
        catch (Exception e)
        {
            _accepted.Writer.TryComplete(e);
        }
    }

    private async Task HandleAsync(Socket s)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(_stop.Token);
        timeout.CancelAfter(_options.ConnectTimeout);
        RdmaOffer? offer = null;
        try
        {
            Wire.Tune(s, _options.SocketBufferBytes);
            var (kind, session, hello, stripe) = Wire.Decode(await Wire.ReceiveFramedAsync(s, timeout.Token).ConfigureAwait(false));
            if (kind == Wire.KindStripe)
            {
                if (!_sessions.TryGetValue(session, out var pending))
                {
                    throw new ClusterException("stripe for an unknown session");
                }
                pending.Add(stripe, s);
                return;
            }

            offer = RdmaOffer.Create(_options, s.LocalEndPoint, listen: true);
            var me = LinkFactory.Describe(_options, offer);
            // Registered before our Hello goes out: the peer opens its stripes as soon as it reads it.
            var wait = new PendingSession(Math.Min(me.Stripes, hello!.Stripes));
            _sessions[session] = wait;
            try
            {
                await Wire.SendFramedAsync(s, Wire.EncodeHello(session, me), timeout.Token).ConfigureAwait(false);
                var link = await LinkFactory.FinishAsync(s, offer, me, hello, _options, timeout.Token, async () =>
                {
                    var data = await wait.Ready.Task.WaitAsync(timeout.Token).ConfigureAwait(false);
                    await s.SendAsync(new byte[] { 1 }, SocketFlags.None, timeout.Token).ConfigureAwait(false);
                    return data;
                }).ConfigureAwait(false);
                offer = null;
                await _accepted.Writer.WriteAsync(link).ConfigureAwait(false);
            }
            finally
            {
                _sessions.TryRemove(session, out _);
            }
        }
        catch (Exception)
        {
            // A failed handshake only costs that connection; the listener carries on.
            offer?.Dispose();
            s.Dispose();
        }
    }

    public async ValueTask DisposeAsync()
    {
        _stop.Cancel();
        _socket.Dispose();
        try
        {
            await _acceptLoop.ConfigureAwait(false);
        }
        catch (Exception)
        {
        }
        _accepted.Writer.TryComplete();
    }

    private sealed class PendingSession(int stripes)
    {
        private readonly Socket?[] _data = new Socket?[stripes];
        private int _arrived;
        public TaskCompletionSource<Socket[]> Ready { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public void Add(int index, Socket s)
        {
            if (index < 0 || index >= _data.Length || Interlocked.CompareExchange(ref _data[index], s, null) != null)
            {
                throw new ClusterException($"bad stripe index {index}");
            }
            if (Interlocked.Increment(ref _arrived) == _data.Length)
            {
                Ready.TrySetResult(_data!);
            }
        }
    }
}
