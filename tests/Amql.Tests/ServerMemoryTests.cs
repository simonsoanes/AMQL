using System.Text.Json;
using Amql.Inference.Memory;
using Amql.Server;

namespace Amql.Tests;

/// <summary>
/// Memory packs on the server: the <c>--memory-*</c> options, and a request's
/// <c>memory_packs</c> (off when absent, a name that is not loaded refused).
/// </summary>
public sealed class ServerMemoryTests
{
    private static string SmallPack()
    {
        const int width = 32, dim = 16, count = 300;
        var rng = new Random(1);
        var states = Enumerable.Range(0, count * width).Select(_ => (float)rng.NextDouble()).ToArray();
        var (mean, projection) = MemoryProjection.Fit(states, count, width, dim);
        var keys = new float[count * dim];
        for (int i = 0; i < count; i++)
        {
            MemoryProjection.Apply(mean, projection, dim, states.AsSpan(i * width, width), keys.AsSpan(i * dim, dim));
        }
        using var pack = MemoryPack.Create(new MemoryPackInfo("api", "test", "32:10:test"), width, dim, mean, projection, keys,
            Enumerable.Range(0, count).ToArray(), Enumerable.Range(0, count).Select(i => i % 10).Append(-1).ToArray());
        string path = Path.Combine(Path.GetTempPath(), $"amql-memory-{Guid.NewGuid():N}.mem");
        pack.Save(path);
        return path;
    }

    [Fact]
    public void Options_Load_Packs_And_Set_The_Defaults()
    {
        string path = SmallPack();
        try
        {
            var memory = new ServerMemory();
            var args = new Queue<string>(new[] { path, "0.4", "0.8", "16", "4", "2.5" });
            Assert.True(memory.Parse("--memory-pack", args.Dequeue));
            Assert.True(memory.Parse("--memory-lambda", args.Dequeue));
            Assert.True(memory.Parse("--memory-model-confident", args.Dequeue));
            Assert.True(memory.Parse("--memory-k", args.Dequeue));
            Assert.True(memory.Parse("--memory-probes", args.Dequeue));
            Assert.True(memory.Parse("--memory-far", args.Dequeue));
            Assert.False(memory.Parse("--memory-unknown", () => "x"));
            Assert.Equal(["api"], memory.Packs.Keys);
            var d = memory.Defaults;
            Assert.Equal((0.4, 0.8, 16, 4, 2.5), (d.Lambda, d.ModelConfident, d.K, d.Probes, d.Far));
            foreach (var pack in memory.Packs.Values) pack.Dispose();
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void A_Request_Has_No_Memory_Unless_It_Names_A_Loaded_Pack()
    {
        var memory = new ServerMemory();
        using var none = JsonDocument.Parse("""{"messages": []}""");
        Assert.Null(memory.For(none.RootElement, null!));
        using var empty = JsonDocument.Parse("""{"memory_packs": []}""");
        Assert.Null(memory.For(empty.RootElement, null!));
        using var unknown = JsonDocument.Parse("""{"memory_packs": ["docs"]}""");
        var e = Assert.Throws<ApiException>(() => memory.For(unknown.RootElement, null!));
        Assert.Equal(400, e.Status);
        Assert.Equal("memory_packs", e.Param);
        using var wrong = JsonDocument.Parse("""{"memory_packs": "docs"}""");
        Assert.Throws<ApiException>(() => memory.For(wrong.RootElement, null!));
    }
}
