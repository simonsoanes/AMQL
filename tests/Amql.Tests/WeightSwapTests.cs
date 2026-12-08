using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// Replacing a serving engine's weights in place (GpuEngine.Refresh.cs; docs/server.md, "Updating a container in
/// place"): the same plan over a container whose weights changed, staged beside the old weights and copied over, or
/// built straight over them, gives what an engine loaded afresh from the new container gives; weights of another
/// shape are refused and leave the old ones serving. On the GPU, with the tiny fixture; skipped without one.
/// </summary>
public sealed class WeightSwapTests : IDisposable
{
    private readonly TempDir _dir = new();
    private readonly string _old, _new, _other;

    public WeightSwapTests()
    {
        _old = Path.Combine(_dir.Path, "old");
        _new = Path.Combine(_dir.Path, "new");
        _other = Path.Combine(_dir.Path, "other");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), _old, "qwen-lm-engine");
        CopyDir(_old, _new);
        Perturb(_new);
    }

    public void Dispose() => _dir.Dispose();

    private static void CopyDir(string from, string to)
    {
        foreach (var f in Directory.EnumerateFiles(from, "*", SearchOption.AllDirectories))
        {
            string target = Path.Combine(to, Path.GetRelativePath(from, f));
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.Copy(f, target);
        }
    }

    /// <summary>New weights of the same shapes: a high mantissa bit of many values in every segment's
    /// payload flipped.</summary>
    internal static void Perturb(string container)
    {
        using var c = Vindex3Container.Open(container);
        foreach (var segment in c.Index.Representations.Values.Select(r => Path.Combine(container, r.Segment)).Distinct())
        {
            var bytes = File.ReadAllBytes(segment);
            long payload = 8 + BitConverter.ToInt64(bytes, 0);   // [u64 header length][header JSON][payload]
            for (long i = payload + 2; i < bytes.Length; i += 64)
            {
                bytes[i] ^= 0x20;   // a high mantissa bit, of a BF16 value or an F32 one alike
            }
            File.WriteAllBytes(segment, bytes);
        }
    }

    private static bool Gpu()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    private static readonly int[] Prompt = [1, 5, 9, 2, 7, 3, 11, 4];

    private static (GpuEngine Engine, Vindex3Container Container, OperandStore Store, ComponentOpPlan Plan) Load(string path)
    {
        var container = Vindex3Container.Open(path);
        var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store);
        var engine = GpuEngine.TryCreate(plan, new WeightLoader(store), out var reason) ?? throw new InvalidOperationException(reason);
        engine.ExactPrefill = true;
        return (engine, container, store, plan);
    }

    private static float[] Logits(GpuEngine engine)
    {
        var seq = engine.NewSequence();
        return engine.Prefill(seq, Prompt);
    }

    private static float MaxDiff(float[] a, float[] b) => a.Zip(b, (x, y) => Math.Abs(x - y)).Max();

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void New_weights_put_in_place_serve_as_a_fresh_load_of_them(bool staged)
    {
        if (!Gpu())
        {
            return;
        }
        var fresh = Load(_new);
        float[] expected;
        using (fresh.Engine)
        using (fresh.Store)
        using (fresh.Container)
        {
            expected = Logits(fresh.Engine);
        }
        var live = Load(_old);
        using var _e = live.Engine;
        using var _s = live.Store;
        using var _c = live.Container;
        float[] before = Logits(live.Engine);
        Assert.True(MaxDiff(before, expected) > 1e-4, "the perturbed weights should change the logits");
        Assert.Null(live.Engine.WeightRefreshRefusal);
        Assert.True(live.Engine.WeightBytes > 0);

        using var newContainer = Vindex3Container.Open(_new);
        using var newStore = newContainer.CreateOperandStore();
        if (staged)
        {
            using var stage = live.Engine.StageWeights(new WeightLoader(newStore));
            live.Engine.ApplyWeights(stage);
        }
        else
        {
            live.Engine.OverwriteWeights(new WeightLoader(newStore));
        }
        float[] after = Logits(live.Engine);
        Assert.True(MaxDiff(after, expected) < 1e-5, $"after the swap the logits differ from a fresh load by {MaxDiff(after, expected)}");
    }

    [Fact]
    public void Weights_of_another_shape_are_refused_and_the_old_ones_still_serve()
    {
        if (!Gpu())
        {
            return;
        }
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), _other, "qwen-lm-tiny");
        var live = Load(_old);
        using var _e = live.Engine;
        using var _s = live.Store;
        using var _c = live.Container;
        float[] before = Logits(live.Engine);
        using var other = Vindex3Container.Open(_other);
        using var otherStore = other.CreateOperandStore();
        Assert.ThrowsAny<Exception>(() => live.Engine.StageWeights(new WeightLoader(otherStore)).Dispose());
        Assert.True(MaxDiff(Logits(live.Engine), before) < 1e-6);
    }
}
