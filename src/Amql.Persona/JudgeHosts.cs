using System.Net;
using System.Net.Sockets;

namespace Amql.Persona;

/// <summary>
/// Which judge (and generator) servers a persona run on someone else's behalf may reach: amql-server's
/// <c>--judge-hosts</c>, passed to amql-cli as <c>--judge-hosts</c> beside <c>--confine</c>. A list of exact host names
/// and addresses or CIDR ranges; the default is the server itself (<c>localhost</c>, 127.0.0.0/8, ::1). Every connection
/// is checked on the address it actually connects to (after resolution, so a name that later resolves elsewhere
/// is caught):
/// <list type="bullet">
/// <item>link-local (169.254.0.0/16, fe80::/10, where cloud metadata lives) and unspecified addresses: never;</item>
/// <item>an address inside a listed range or equal to a listed address: yes;</item>
/// <item>a listed host name: yes when it resolves to a public address; a loopback, private (10/8, 172.16/12,
/// 192.168/16, 100.64/10, fc00::/7) or other special address needs its range listed too;</item>
/// <item>anything else: no.</item>
/// </list>
/// </summary>
public sealed class JudgeHosts
{
    /// <summary>The server itself.</summary>
    public const string Default = "localhost,127.0.0.0/8,::1";

    private readonly HashSet<string> _names = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<(IPAddress Network, int Bits)> _ranges = new();

    private JudgeHosts()
    {
    }

    /// <summary>The list as given (for messages and for passing on).</summary>
    public string Text { get; private init; } = "";

    /// <summary>Reads a comma-separated list; throws <see cref="FormatException"/> naming an entry it cannot read.</summary>
    public static JudgeHosts Parse(string? list)
    {
        string text = string.IsNullOrWhiteSpace(list) ? Default : list.Trim();
        var hosts = new JudgeHosts { Text = text };
        foreach (string raw in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string entry = raw.Trim('[', ']');
            int slash = entry.IndexOf('/');
            if (slash >= 0)
            {
                if (!IPAddress.TryParse(entry[..slash], out var net) || !int.TryParse(entry[(slash + 1)..], out int bits) ||
                    bits < 0 || bits > (net.AddressFamily == AddressFamily.InterNetwork ? 32 : 128))
                {
                    throw new FormatException($"judge hosts: '{raw}' is not a range (address/bits)");
                }
                hosts._ranges.Add((Normal(net), bits));
            }
            else if (IPAddress.TryParse(entry, out var ip))
            {
                ip = Normal(ip);
                hosts._ranges.Add((ip, ip.AddressFamily == AddressFamily.InterNetwork ? 32 : 128));
            }
            else if (Uri.CheckHostName(entry) == UriHostNameType.Dns)
            {
                hosts._names.Add(entry.TrimEnd('.'));
            }
            else
            {
                throw new FormatException($"judge hosts: '{raw}' is not a host name, an address or a range");
            }
        }
        return hosts;
    }

    /// <summary>Why <paramref name="host"/> (as the URL names it) may not be reached at <paramref name="address"/>, or
    /// null when it may.</summary>
    public string? Problem(string host, IPAddress address)
    {
        var a = Normal(address);
        if (IsLinkLocal(a) || a.Equals(IPAddress.Any) || a.Equals(IPAddress.IPv6Any) || a.Equals(IPAddress.Broadcast))
        {
            return $"{host} resolves to a link-local or unspecified address, which a judge never is";
        }
        if (_ranges.Any(r => Contains(r.Network, r.Bits, a)))
        {
            return null;
        }
        if (_names.Contains(host.Trim('[', ']').TrimEnd('.')))
        {
            return IsSpecial(a) ? $"{host} resolves to a loopback or private address that the judge hosts do not list" : null;
        }
        return $"{host} is not one of this server's judge hosts";
    }

    /// <summary>Resolves <paramref name="host"/> and checks every address; the first problem, or null.</summary>
    public async Task<string?> CheckAsync(string host, CancellationToken cancel = default)
    {
        IPAddress[] addresses;
        try
        {
            addresses = IPAddress.TryParse(host.Trim('[', ']'), out var literal) ? [literal] : await Dns.GetHostAddressesAsync(host, cancel);
        }
        catch (SocketException)
        {
            return $"{host} does not resolve";
        }
        if (addresses.Length == 0)
        {
            return $"{host} does not resolve";
        }
        foreach (var a in addresses)
        {
            if (Problem(host, a) is { } why)
            {
                return why;
            }
        }
        return null;
    }

    /// <summary>
    /// A handler that connects only to addresses <see cref="Problem"/> allows: it resolves the host itself and connects
    /// to the address it checked (no second lookup to rebind), refusing any other; it follows no redirects.
    /// </summary>
    public SocketsHttpHandler Handler() => new()
    {
        AllowAutoRedirect = false,
        UseProxy = false,
        ConnectCallback = async (context, cancel) =>
        {
            string host = context.DnsEndPoint.Host;
            IPAddress[] addresses = IPAddress.TryParse(host.Trim('[', ']'), out var literal)
                ? [literal]
                : await Dns.GetHostAddressesAsync(host, cancel);
            Exception? last = null;
            foreach (var address in addresses)
            {
                if (Problem(host, address) is { } why)
                {
                    last = new HttpRequestException(why);
                    continue;
                }
                var socket = new Socket(address.AddressFamily, SocketType.Stream, ProtocolType.Tcp) { NoDelay = true };
                try
                {
                    await socket.ConnectAsync(new IPEndPoint(address, context.DnsEndPoint.Port), cancel);
                    return new NetworkStream(socket, ownsSocket: true);
                }
                catch (Exception e) when (e is SocketException or OperationCanceledException)
                {
                    socket.Dispose();
                    last = e;
                }
            }
            throw last ?? new HttpRequestException($"{host} does not resolve");
        },
    };

    private static IPAddress Normal(IPAddress a) => a.IsIPv4MappedToIPv6 ? a.MapToIPv4() : a;

    private static bool IsLinkLocal(IPAddress a) =>
        a.AddressFamily == AddressFamily.InterNetwork ? Contains(IPAddress.Parse("169.254.0.0"), 16, a) : a.IsIPv6LinkLocal;

    /// <summary>Loopback, private, shared (CGNAT), unique-local, site-local or multicast: not a public address.</summary>
    private static bool IsSpecial(IPAddress a)
    {
        if (IPAddress.IsLoopback(a))
        {
            return true;
        }
        if (a.AddressFamily == AddressFamily.InterNetwork)
        {
            return Contains(IPAddress.Parse("10.0.0.0"), 8, a) || Contains(IPAddress.Parse("172.16.0.0"), 12, a) ||
                   Contains(IPAddress.Parse("192.168.0.0"), 16, a) || Contains(IPAddress.Parse("100.64.0.0"), 10, a) ||
                   Contains(IPAddress.Parse("0.0.0.0"), 8, a) || Contains(IPAddress.Parse("224.0.0.0"), 4, a) ||
                   Contains(IPAddress.Parse("240.0.0.0"), 4, a);
        }
        return a.IsIPv6SiteLocal || a.IsIPv6Multicast || a.IsIPv6UniqueLocal || Contains(IPAddress.Parse("fc00::"), 7, a);
    }

    private static bool Contains(IPAddress network, int bits, IPAddress a)
    {
        if (network.AddressFamily != a.AddressFamily)
        {
            return false;
        }
        byte[] n = network.GetAddressBytes(), x = a.GetAddressBytes();
        for (int i = 0; i < n.Length && bits > 0; i++, bits -= 8)
        {
            int mask = bits >= 8 ? 0xff : (0xff << (8 - bits)) & 0xff;
            if ((n[i] & mask) != (x[i] & mask))
            {
                return false;
            }
        }
        return true;
    }
}
