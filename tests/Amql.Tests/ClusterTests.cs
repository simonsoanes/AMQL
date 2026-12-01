using System.Net;
using Amql.Cluster.Memory;
using Amql.Cluster.Storage;
using Amql.Cluster.Transport;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Amql.Cluster on host memory only (no GPU, no RDMA needed): a TCP link over
/// loopback and the unbuffered storage engine, each checked byte for byte with
/// ranges that straddle chunk and block boundaries.
/// </summary>
public class ClusterTests
{
    private static byte At(long p) => (byte)(p * 131 + (p >> 9) * 7 + 3);

    private static void Fill(NativeBuffer b, long origin)
    {
        var s = b.AsSpan(0, (int)b.Length);
        for (int i = 0; i < s.Length; i++)
        {
            s[i] = At(origin + i);
        }
    }

    private static void Expect(NativeBuffer b, long offset, long length, long origin)
    {
        var s = b.AsSpan(offset, (int)length);
        for (int i = 0; i < s.Length; i++)
        {
            if (s[i] != At(origin + i))
            {
                Assert.Fail($"byte {i} of {length}: {s[i]} != {At(origin + i)}");
            }
        }
    }

    [Fact]
    public async Task TcpLinkWritesReadsAndSendsBetweenRegisteredBuffers()
    {
        var options = new LinkOptions { Transport = TransportPreference.TcpOnly, Stripes = 3, ChunkBytes = 1 << 20 };
        await using var listener = LinkListener.Start(new IPEndPoint(IPAddress.Loopback, 0), options);
        var accept = listener.AcceptAsync().AsTask();
        await using var a = await LinkFactory.ConnectAsync(listener.LocalEndPoint, options);
        await using var b = await accept;
        Assert.Equal("tcp x3", a.Description);

        const int N = 5 << 20;
        using var src = NativeBuffer.AllocateHost(N);
        using var dst = NativeBuffer.AllocateHost(N);
        var rs = a.Register(src);
        var rd = b.Register(dst);
        var ea = a.ExchangeAsync(rs);
        var eb = b.ExchangeAsync(rd);
        var remoteDst = await ea;
        var remoteSrc = await eb;

        Fill(src, 0);
        long len = N - 9000;
        var note = b.WaitNotificationAsync().AsTask();
        await a.WriteAsync(rs, 4001, remoteDst, 17, len, notify: 77);
        Assert.Equal(77u, await note.WaitAsync(TimeSpan.FromSeconds(20)));
        Expect(dst, 17, len, 4001);

        dst.AsSpan(0, N).Clear();
        await b.ReadAsync(rd, 3, remoteSrc, 5, len);
        Expect(dst, 3, len, 5);

        dst.AsSpan(0, N).Clear();
        var recv = b.ReceiveAsync(rd, 100, N - 100);
        await a.SendAsync(rs, 9, 12345);
        Assert.Equal(12345, await recv.WaitAsync(TimeSpan.FromSeconds(20)));
        Expect(dst, 100, 12345, 9);

        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => a.WriteAsync(rs, 0, remoteDst, N - 10, 11));
    }

    /// <summary>
    /// On a machine with a NetworkDirect adapter (Windows RDMA NIC), a link
    /// whose TCP connection uses the adapter's address becomes RDMA, and the
    /// same writes, reads, notifications and sends work over it. Elsewhere
    /// there is nothing to test and it returns.
    /// </summary>
    [Fact]
    public async Task LinkOverNetworkDirectWritesReadsAndSends()
    {
        var ip = Amql.Cluster.ClusterCapabilities.NetworkDirectAddresses()
            .FirstOrDefault(a => a.AddressFamily == System.Net.Sockets.AddressFamily.InterNetwork && !a.IsIPv6LinkLocal);
        if (ip == null)
        {
            return;
        }
        var options = new LinkOptions { Transport = TransportPreference.RdmaOnly };
        await using var listener = LinkListener.Start(new IPEndPoint(ip, 0), options);
        var accept = listener.AcceptAsync().AsTask();
        await using var a = await LinkFactory.ConnectAsync(listener.LocalEndPoint, options);
        await using var b = await accept;
        Assert.StartsWith("rdma networkdirect", a.Description);
        Assert.StartsWith("rdma networkdirect", b.Description);

        const int N = 5 << 20;
        using var src = NativeBuffer.AllocateHost(N);
        using var dst = NativeBuffer.AllocateHost(N);
        var rs = a.Register(src);
        var rd = b.Register(dst);
        var ea = a.ExchangeAsync(rs);
        var eb = b.ExchangeAsync(rd);
        var remoteDst = await ea;
        var remoteSrc = await eb;

        Fill(src, 0);
        long len = N - 9000;
        var note = b.WaitNotificationAsync().AsTask();
        await a.WriteAsync(rs, 4001, remoteDst, 17, len, notify: 77);
        Assert.Equal(77u, await note.WaitAsync(TimeSpan.FromSeconds(20)));
        Expect(dst, 17, len, 4001);

        dst.AsSpan(0, N).Clear();
        await b.ReadAsync(rd, 3, remoteSrc, 5, len);
        Expect(dst, 3, len, 5);

        dst.AsSpan(0, N).Clear();
        var recv = b.ReceiveAsync(rd, 100, N - 100);
        await a.SendAsync(rs, 9, 12345);
        Assert.Equal(12345, await recv.WaitAsync(TimeSpan.FromSeconds(20)));
        Expect(dst, 100, 12345, 9);

        // Many small notified writes in a row: every notification arrives, in order.
        for (uint i = 0; i < 2000; i++)
        {
            await a.WriteAsync(rs, i, remoteDst, i, 64, notify: i);
            Assert.Equal(i, await b.WaitNotificationAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(20)));
        }
    }

    [Fact]
    public async Task StorageEngineMovesAlignedAndUnalignedRangesExactly()
    {
        string path = Path.Combine(Path.GetTempPath(), $"amql-cluster-{Guid.NewGuid():N}.bin");
        const int N = (6 << 20) + 777;
        using var engine = new StorageEngine(new StorageOptions { ChunkBytes = 1 << 20, StagingBytes = 1 << 20, StagingSlots = 3 });
        try
        {
            using (var src = NativeBuffer.AllocateHost(N))
            using (var f = DirectFile.Open(path, DirectFileMode.Create))
            {
                Fill(src, 0);
                await engine.WriteAsync(f, 0, src, 0, N);
            }
            Assert.Equal(N, new FileInfo(path).Length);

            using var file = DirectFile.Open(path);
            using var dst = NativeBuffer.AllocateHost(N + 8192);
            await engine.ReadAsync(file, 0, dst, 0, N);
            Expect(dst, 0, N, 0);

            await engine.ReadAsync(file, 4097, dst, 3, N - 4097 - 5);
            Expect(dst, 3, N - 4097 - 5, 4097);

            await engine.ReadAsync(file, N - 100, dst, 0, 100);
            Expect(dst, 0, 100, N - 100);

            // A patch at odd offsets keeps the bytes around it (partial blocks are read, merged, written).
            using (var rw = DirectFile.Open(path, DirectFileMode.ReadWrite))
            using (var patch = NativeBuffer.AllocateHost(10000))
            {
                Fill(patch, 123457);
                await engine.WriteAsync(rw, 123457, patch, 0, 10000);
            }
            using var again = DirectFile.Open(path);
            await engine.ReadAsync(again, 0, dst, 0, N);
            Expect(dst, 0, N, 0);

            await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => engine.ReadAsync(again, N - 10, dst, 0, 11));
        }
        finally
        {
            File.Delete(path);
        }
    }
}
