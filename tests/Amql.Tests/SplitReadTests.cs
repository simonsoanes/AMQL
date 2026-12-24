using System.Runtime.InteropServices;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>A prompt read by two sequences, one through the lower layers and one through the upper (GpuEngine.Split.cs),
/// against one read whole in the same chunks: the same bits, at the prompt's end and in the steps after it.</summary>
[Collection("gpu")]
public class SplitReadTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData("qwen3", false, "f32", 0)]
    [InlineData("qwen3_moe", false, "nvfp4", 0)]
    [InlineData("qwen3_5-gdn", false, "f32", 300)]
    [InlineData("qwen3_5-gdn", true, "nvfp4", 300)]
    [InlineData("qwen4_exp-gdn-tiny", false, "f32", 0)]
    [InlineData("qwen4_exp-gdn-tiny", false, "nvfp4", 300)]
    public void Two_Halves_Make_The_Sequence_One_Read_Makes(string family, bool mtp, string kv, int before)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            output.WriteLine("skipped: no CUDA device");
            return;
        }
        string saved = GpuEngine.RequestedKvFormat;
        GpuEngine.RequestedKvFormat = kv;
        try
        {
            using var dir = new TempDir();
            string path = Path.Combine(dir.Path, "c");
            ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", family), path, family,
                new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = mtp });
            if (mtp)
            {
                GenerateMtp.Transform(path, Path.Combine(dir.Path, "mtp"), Array.Empty<int>());
                path = Path.Combine(dir.Path, "mtp");
            }
            using var container = Vindex3Container.Open(path);
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, "target", store);
            var (ids, _) = ArchZooTests.Golden(family);
            using var host = new DecodeSession(plan, store);
            host.Prefill(new[] { ids[0] });
            var engine = host.DeviceEngine()!;
            Assert.Null(engine.SplitRefusal);
            int layer = engine.SplitLayer, chunk = Math.Min(700, engine.PromptChunkRows), end = before + 2 * chunk, length = end + 90;
            int[] text = Enumerable.Range(0, length).Select(i => ids[(i * 7 + i / 50) % ids.Length]).ToArray();

            List<float[]> Rest(GpuSequence s)
            {
                var outs = new List<float[]> { engine.PrefillSlice(s, text.AsSpan(end), produceLogits: true) };
                for (int i = 0; i < 4; i++)
                {
                    outs.Add(engine.Step(new[] { s }, new[] { ids[i + 1] })[0]);
                }
                return outs;
            }
            GpuSequence Begin()
            {
                var s = engine.NewSequence();
                engine.Reserve(s, length + 8);
                if (before > 0)
                {
                    engine.PrefillSlice(s, text.AsSpan(0, before), produceLogits: false);
                    engine.Mark(s);
                }
                return s;
            }
            void Same(List<float[]> a, List<float[]> b, string what)
            {
                for (int i = 0; i < a.Count; i++)
                {
                    Assert.All(a[i], v => Assert.True(float.IsFinite(v)));
                    Assert.True(MemoryMarshal.AsBytes(a[i].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(b[i].AsSpan())), $"{family} {what}: output {i} differs");
                }
            }

            var one = Begin();
            engine.PrefillSlice(one, text.AsSpan(before, chunk), false);
            engine.PrefillSlice(one, text.AsSpan(before + chunk, chunk), false);
            var expected = Rest(one);

            var upper = Begin();
            var lower = engine.NewSequence();
            engine.Reserve(lower, length + 8);
            if (before > 0)
            {
                var start = new MemoryStream();
                engine.SaveLower(upper, start, layer);
                start.Position = 0;
                engine.TakeLower(lower, start, layer, begin: true);
                Assert.Equal(before, lower.Position);
            }
            var rows = new byte[engine.SplitRowBytes(chunk)];
            for (int at = before; at < end; at += chunk)
            {
                engine.ReadLower(lower, text.AsSpan(at, chunk), layer, rows);
                engine.ReadUpper(upper, text.AsSpan(at, chunk), layer, rows);
            }
            var state = new MemoryStream();
            engine.SaveLower(lower, state, layer, before);
            state.Position = 0;
            engine.TakeLower(upper, state, layer);
            engine.Release(lower);
            Same(expected, Rest(upper), "split");

            // Given up part way: back to where both halves were, and read alone.
            if (before > 0)
            {
                engine.Rewind(upper);
                engine.ReadUpper(upper, text.AsSpan(before, chunk), layer, rows);
                engine.Rewind(upper);
            }
            else
            {
                engine.Reset(upper);
                engine.ReadUpper(upper, text.AsSpan(0, chunk), layer, rows);
                engine.Reset(upper);
            }
            engine.PrefillSlice(upper, text.AsSpan(before, chunk), false);
            engine.PrefillSlice(upper, text.AsSpan(before + chunk, chunk), false);
            Same(expected, Rest(upper), "after giving up");

            // The other half gone after the upper layers read both chunks: the lower ones read them here.
            var alone = Begin();
            for (int at = before; at < end; at += chunk)
            {
                engine.ReadLower(lower = LowerAt(at), text.AsSpan(at, chunk), layer, rows);
                engine.ReadUpper(alone, text.AsSpan(at, chunk), layer, rows);
                engine.Release(lower);
            }
            for (int at = before; at < end; at += chunk)
            {
                engine.ReadLowerAgain(alone, text.AsSpan(at, chunk), layer, at);
            }
            Same(expected, Rest(alone), "after the other went");

            GpuSequence LowerAt(int position)
            {
                var s = Begin();
                if (position > before)
                {
                    engine.PrefillSlice(s, text.AsSpan(before, position - before), false);
                }
                return s;
            }

            // A state that ends elsewhere is refused.
            state.Position = 0;
            Assert.Throws<InvalidDataException>(() => engine.TakeLower(upper, state, layer));
        }
        finally
        {
            GpuEngine.RequestedKvFormat = saved;
        }
    }

    [Fact]
    public void A_Peer_Is_Waited_For_As_Long_As_It_Can_Save()
    {
        static TimeSpan S(double s) => TimeSpan.FromSeconds(s);
        var pace = new Amql.Server.BatchScheduler.SplitPace(S(2));
        Assert.Equal(S(2), pace.Next(all: false));
        pace.Wait(S(1));
        pace.Read(S(1));
        Assert.Equal(S(2), pace.Next(all: false));   // the grace and a chunk's time, less what was waited
        for (int i = 0; i < 9; i++)
        {
            pace.Read(S(1));
        }
        Assert.Equal(S(4), pace.Next(all: false));   // one wait is no more than the grace and two chunks
        Assert.Equal(S(12), pace.Next(all: true));
        for (int i = 0; i < 6; i++)
        {
            pace.Wait(S(2));
        }
        Assert.True(pace.Next(all: false) <= S(0));   // slower than reading alone
    }

    /// <summary>The switches are the process's: a pass sets them and puts them back.</summary>
    [Fact]
    public void Four_Bit_Prompts_Are_Set_For_The_Pass_Alone()
    {
        CudaShim.Reset();
        if (!GpuEngine.FourBitPromptsRun)
        {
            output.WriteLine("skipped: no FP4 products here");
            return;
        }
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", "qwen4_exp-gdn-tiny"), path, "m",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        QuantiseContainer.Transform(path, Path.Combine(dir.Path, "q"), new QuantiseOptions(Fp4Format.Nvfp4) { Rounding = Fp4Rounding.Nearest });
        path = Path.Combine(dir.Path, "q");
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var host = new DecodeSession(plan, store);
        host.Prefill(new[] { 1 });
        var engine = host.DeviceEngine()!;
        int[] text = Enumerable.Range(0, 2048).Select(i => 1 + i * 7 % 40).ToArray();
        float[] Read(FourBitPrompts? four)
        {
            engine.PromptFourBit = four;
            var s = engine.NewSequence();
            var r = engine.PrefillSlice(s, text, produceLogits: true);
            engine.Release(s);
            return r;
        }
        var plain = Read(null);
        Assert.Equal(plain, Read(FourBitPrompts.None));
        foreach (var four in new[] { FourBitPrompts.Experts, FourBitPrompts.Experts | FourBitPrompts.Dense })
        {
            Assert.All(Read(four), v => Assert.True(float.IsFinite(v)));
            Assert.Equal(plain, Read(null));   // nothing left on
        }
    }
}
