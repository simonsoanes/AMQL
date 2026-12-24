using System.Runtime.InteropServices;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>Sequences whose cache rows wait in blocks (GpuEngine.Blocks.cs): they go on with the same bits, hold the rows
/// of a common beginning once, are saved as they were, and give everything back.</summary>
[Collection("gpu")]
public class KvBlockTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData("qwen3", false, "f32", 0)]
    [InlineData("qwen3", false, "nvfp4", 1500)]
    [InlineData("qwen3_5-gdn", true, "nvfp4", 100)]
    [InlineData("qwen3_5-gdn", false, "fp16", 0)]
    [InlineData("qwen4_exp-gdn-tiny", false, "f32", 0)]
    [InlineData("qwen4_exp-gdn-tiny", false, "nvfp4", 100)]
    public void Packed_Sequences_Share_Their_Beginning_And_Go_On_Unchanged(string family, bool mtp, string kv, int exact)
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
            Assert.True(engine.CanPack);
            const int Common = 2 * GpuEngine.BlockRows + 200, Early = Common, Late = Common + 900, Length = Late + 60;
            int[] Text(int salt) => Enumerable.Range(0, Length).Select(i => ids[(i * 7 + i / 50 + (i < Common ? 0 : salt)) % ids.Length]).ToArray();
            int[] mine = Text(0), other = Text(3);

            GpuSequence Read(int[] text)
            {
                var s = engine.NewSequence();
                engine.SetExactRows(s, exact, f16: false);
                engine.PrefillSlice(s, text.AsSpan(0, Early), false);
                engine.Mark(s);
                engine.PrefillSlice(s, text.AsSpan(Early, Late - Early), false);
                engine.Mark(s, keepEarlier: true);
                return s;
            }
            List<float[]> Rest(GpuSequence s, int[] text, bool earlier = false)
            {
                engine.Rewind(s, earlier, keepLater: false);
                var outs = new List<float[]> { engine.PrefillSlice(s, text.AsSpan(s.Position), true) };
                for (int i = 0; i < 3; i++)
                {
                    outs.Add(engine.Step(new[] { s }, new[] { ids[i + 1] })[0]);
                }
                return outs;
            }
            void Same(List<float[]> a, List<float[]> b, string what)
            {
                for (int i = 0; i < a.Count; i++)
                {
                    Assert.True(MemoryMarshal.AsBytes(a[i].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(b[i].AsSpan())), $"{family} {what}: output {i} differs");
                }
            }
            byte[] Saved(GpuSequence s, bool earlier)
            {
                var m = new MemoryStream();
                engine.SaveMark(s, m, earlier);
                return m.ToArray();
            }

            var one = Read(mine);
            var expected = Rest(one, mine);
            var again = Read(mine);
            var fromEarlier = Rest(again, mine, earlier: true);
            engine.Release(again);
            var two = Read(other);
            var expectedOther = Rest(two, other);
            Assert.False(MemoryMarshal.AsBytes(expected[0].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expectedOther[0].AsSpan())));
            byte[] late = Saved(one, false), early = Saved(one, true);
            long before = engine.DeviceBytes(one) + engine.DeviceBytes(two);

            // No room is no failure: too few tokens given, or ids that stand for an image.
            Assert.False(engine.Pack(one, mine.AsSpan(0, Late - 1)));
            var image = (int[])mine.Clone();
            image[5] = -1;
            Assert.False(engine.Pack(one, image));

            Assert.True(engine.Pack(one, mine));
            Assert.True(engine.Pack(two, other));
            Assert.True(one.IsPacked && two.IsPacked);
            var (blocks, bytes, unshared) = engine.SharedBlocks;
            Assert.Equal(4, blocks);   // three whole blocks each, the first two the same
            Assert.True(unshared > bytes);
            Assert.True(engine.DeviceBytes(one) + engine.DeviceBytes(two) < before);

            Assert.Equal(late, Saved(one, false));
            Assert.Equal(early, Saved(one, true));
            Assert.True(one.IsPacked);

            Same(expected, Rest(one, mine), "after its blocks");
            Assert.False(one.IsPacked);
            Same(expectedOther, Rest(two, other), "the other");
            Assert.Equal((0, 0L, 0L), engine.SharedBlocks);

            // From the earlier mark, with room for more, and beside a sequence that stays packed.
            Assert.True(engine.Pack(one, mine) && engine.Pack(two, other));
            engine.Reserve(one, 6000);
            Same(fromEarlier, Rest(one, mine, earlier: true), "from the earlier mark");
            engine.Release(two);
            Assert.Equal(0, engine.SharedBlocks.Blocks);
            engine.Release(one);
        }
        finally
        {
            GpuEngine.RequestedKvFormat = saved;
        }
    }
}
