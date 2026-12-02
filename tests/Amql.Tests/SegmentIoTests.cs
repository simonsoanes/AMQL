using Amql.Cluster.Memory;
using Amql.Safetensors;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Large segment reads through Amql.Cluster's storage engine (unbuffered) give
/// the same bytes and values as the memory map, for every reading path. The
/// switch (<see cref="SegmentIo.Direct"/>) is static, so every test here sets
/// it and puts it back; the class is one collection, run one test at a time.
/// </summary>
public class SegmentIoTests
{
    private const string Stack = "target.decoder_stack";

    // Sizes around 1 MiB, odd offsets: what once decided map or engine, and still a good spread.
    private const int Mib = 1 << 20;

    /// <summary>The synthetic container plus tensors large enough to cross the
    /// direct threshold, with odd shapes so payloads start off block alignment.</summary>
    internal static string WriteContainer(TempDir dir)
    {
        var spec = SyntheticModel.BuildSpec(new Dims());
        var rng = new Random(7);
        byte[] Bytes(long n)
        {
            var b = new byte[n];
            rng.NextBytes(b);
            return b;
        }
        byte[] Halves(long count, bool bf16)
        {
            // Finite values only (random exponent bits below the all-ones pattern).
            var b = new byte[count * 2];
            for (long i = 0; i < count; i++)
            {
                ushort v = (ushort)rng.Next(0, 0x10000);
                v = bf16 ? (ushort)(v & 0xBFFF) : (ushort)(v & 0xBBFF);
                b[2 * i] = (byte)v;
                b[2 * i + 1] = (byte)(v >> 8);
            }
            return b;
        }
        var stack = spec.Representations.Single(r => r.ObjectId == Stack);
        stack.Tensors.Add(new NamedTensorData { Name = "big.bf16", Dtype = Dtype.BF16, Shape = [1031, 1029], Data = Halves(1031L * 1029, true) });
        stack.Tensors.Add(new NamedTensorData { Name = "big.f16", Dtype = Dtype.F16, Shape = [517, 1023], Data = Halves(517L * 1023, false) });
        var f32 = new float[601 * 515];
        for (int i = 0; i < f32.Length; i++)
        {
            f32[i] = (float)(rng.NextDouble() * 2 - 1);
        }
        stack.Tensors.Add(new NamedTensorData { Name = "big.f32", Dtype = Dtype.F32, Shape = [601, 515], Data = SyntheticModel.ToBytes(f32) });
        // A raw NVFP4 matrix: packed elements over the threshold, small E4M3 scales, a tensor scale.
        stack.Tensors.Add(new NamedTensorData { Name = "big.fp4", Dtype = Dtype.FP4, Shape = [272, 8192], Data = Bytes(272L * 8192 / 2) });
        var scales = Bytes(272L * 8192 / 16);
        for (int i = 0; i < scales.Length; i++)
        {
            scales[i] &= 0x77;   // finite, positive E4M3
        }
        stack.Tensors.Add(new NamedTensorData { Name = "big.fp4_scale", Dtype = Dtype.F8_E4M3, Shape = [272, 512], Data = scales });
        stack.Tensors.Add(new NamedTensorData { Name = "big.fp4_scale_2", Dtype = Dtype.F32, Shape = [1], Data = SyntheticModel.ToBytes([0.375f]) });
        var root = Path.Combine(dir.Path, "container");
        ContainerEncoder.Encode(root, spec);
        return root;
    }

    private static T With<T>(bool direct, Func<T> read)
    {
        bool was = SegmentIo.Direct;
        long block = SegmentIo.WidenBlockBytes;
        try
        {
            SegmentIo.Direct = direct;
            // Small widening blocks, so a tensor crosses several, ending mid-block.
            SegmentIo.WidenBlockBytes = (1 << 20) + 6;
            return read();
        }
        finally
        {
            SegmentIo.Direct = was;
            SegmentIo.WidenBlockBytes = block;
        }
    }

    [Fact]
    public void ReadBytes_Direct_Equals_Map_Across_The_Threshold()
    {
        using var dir = new TempDir();
        var root = WriteContainer(dir);
        var segment = Path.Combine(root, "segments", Stack + ".bin");
        const string Name = "big.bf16";
        long len = 1031L * 1029 * 2;
        // (offset, count): below, at and above the threshold, aligned and not, to the very end.
        var ranges = new (long Offset, int Count)[]
        {
            (0, (int)len), (1, Mib - 1), (4096, Mib),
            (4097, Mib + 13), (3, (int)len - 3), (len - Mib - 5, Mib + 5),
        };
        List<byte[]> Read()
        {
            using var file = SegmentFile.Open(segment);
            var all = new List<byte[]> { file.ReadBytes(Name, SegmentRead.Once) };
            foreach (var (offset, count) in ranges)
            {
                all.Add(file.ReadBytes(Name, offset, count, SegmentRead.Once));
            }
            // ReadInto stays on the map, made on first use when the engine serves the rest.
            var into = new byte[Mib + 99];
            file.ReadInto(Name, 12345, into, Mib + 99);
            all.Add(into);
            all.Add(file.ReadPayload());
            return all;
        }
        var map = With(false, Read);
        var direct = With(true, () =>
        {
            using (var file = SegmentFile.Open(segment))
            {
                Assert.True(file.ReadsDirect);
            }
            return Read();
        });
        Assert.Equal(map.Count, direct.Count);
        for (int i = 0; i < map.Count; i++)
        {
            Assert.True(map[i].AsSpan().SequenceEqual(direct[i]), $"read {i} differs");
        }
    }

    [Fact]
    public void Once_Reads_Make_No_Map_And_Repeated_Reads_Use_It()
    {
        using var dir = new TempDir();
        var root = WriteContainer(dir);
        var segment = Path.Combine(root, "segments", Stack + ".bin");
        With(true, () =>
        {
            // Repeated reads alone never open the file unbuffered (that would drop
            // its cached pages) and map it once.
            int directBefore = SegmentIo.DirectOpened, mapsBefore = SegmentIo.MapsOpened;
            using (var container = Vindex3Container.Open(root))
            using (var store = container.CreateOperandStore())
            {
                store.ResolveBf16(Stack, "big.bf16");
                store.ResolveWidened(Stack, "big.f32");
                store.Resolve(Stack, "big.f16");
                store.ReadRowRange(new OperandRef(Stack, "big.f32"), 1, 5, new float[5 * 515]);
                store.ResolveRawFp4(Stack, "big.fp4");
                Assert.False(store.IsScaled(Stack, "big.f32"));
            }
            Assert.Equal(directBefore, SegmentIo.DirectOpened);
            Assert.Equal(mapsBefore + 1, SegmentIo.MapsOpened);

            using var file = SegmentFile.Open(segment);
            int before = SegmentIo.MapsOpened;
            var once = file.ReadBytes("big.bf16", SegmentRead.Once);
            Assert.Equal(directBefore + 1, SegmentIo.DirectOpened);
            file.ReadBytes("big.f32", 5, Mib, SegmentRead.Once);
            file.ReadPayload();
            Assert.Equal(before, SegmentIo.MapsOpened);   // a one-shot load never maps the file
            var repeated = file.ReadBytes("big.bf16");    // the default: may be read again
            Assert.Equal(before + 1, SegmentIo.MapsOpened);
            Assert.True(once.AsSpan().SequenceEqual(repeated));
            file.ReadBytes("big.f16", SegmentRead.Repeated);
            Assert.Equal(before + 1, SegmentIo.MapsOpened);   // mapped once, then reused
            return 0;
        });
        With(false, () =>
        {
            int before = SegmentIo.MapsOpened;
            using var file = SegmentFile.Open(segment);   // the old path maps on open
            Assert.Equal(before + 1, SegmentIo.MapsOpened);
            Assert.False(file.ReadsDirect);
            return 0;
        });
    }

    [Fact]
    public void ReadTo_Host_Memory_Matches_ReadBytes()
    {
        using var dir = new TempDir();
        var root = WriteContainer(dir);
        var segment = Path.Combine(root, "segments", Stack + ".bin");
        const string Name = "big.f16";
        long len = 517L * 1023 * 2;
        var expected = With(false, () =>
        {
            using var file = SegmentFile.Open(segment);
            return file.ReadBytes(Name);
        });
        foreach (bool direct in new[] { false, true })
        {
            With(direct, () =>
            {
                using var file = SegmentFile.Open(segment);
                using var buffer = NativeBuffer.AllocateHost(len + 8192);
                // Block-congruent with the file (the drive fills it), then not (staged).
                foreach (long at in new[] { file.FileOffsetOf(Name, 0) & 4095, 5L })
                {
                    buffer.AsSpan(0, 8192).Clear();
                    file.ReadTo(Name, 0, buffer, at, len);
                    var got = new byte[len];
                    buffer.Read(at, got);
                    Assert.True(expected.AsSpan().SequenceEqual(got), $"direct={direct} at={at}");
                }
                // A sub-range from an odd offset.
                file.ReadTo(Name, 777, buffer, 3, Mib + 1);
                var part = new byte[Mib + 1];
                buffer.Read(3, part);
                Assert.True(expected.AsSpan(777, part.Length).SequenceEqual(part), $"direct={direct} sub-range");
                return 0;
            });
        }
    }

    private sealed record StoreReads(
        ushort[] Bf16, float[] WideBf16, float[] WideF16, float[] WideF32,
        ushort[] RowsBits, float[] RowsF16, float[] RowsF32, byte[] Payload, byte[] Chunks,
        byte[] Fp4, byte[] Fp4Scales, float Fp4Global, byte[] Fp4Native, byte[] Fp4ScalesNative);

    private static StoreReads ReadStore(string root)
    {
        using var container = Vindex3Container.Open(root);
        using var store = container.CreateOperandStore();
        var rowsBits = new ushort[700 * 1029];
        store.ReadRowRange(new OperandRef(Stack, "big.bf16"), 3, 700, rowsBits);
        var rowsF16 = new float[400 * 1023];
        store.ReadRowRange(new OperandRef(Stack, "big.f16"), 117, 400, rowsF16);
        var rowsF32 = new float[599 * 515];
        store.ReadRowRange(new OperandRef(Stack, "big.f32"), 2, 599, rowsF32);
        var raw = store.ResolveRawFp4(Stack, "big.fp4", SegmentRead.Once)!.Value;
        var layout = store.RawFp4LayoutOf(Stack, "big.fp4")!.Value;
        Assert.Equal(raw.Global, layout.Global);
        Assert.Equal(raw.Elements.LongLength, layout.ElementBytes);
        Assert.Equal(raw.Scales.LongLength, layout.ScaleBytes);
        using var elements = NativeBuffer.AllocateHost(layout.ElementBytes + 64);
        using var scales = NativeBuffer.AllocateHost(layout.ScaleBytes + 64);
        store.ReadRawFp4To(Stack, "big.fp4", elements, 9, scales, 1);
        var elementsBack = new byte[layout.ElementBytes];
        elements.Read(9, elementsBack);
        var scalesBack = new byte[layout.ScaleBytes];
        scales.Read(1, scalesBack);
        return new StoreReads(
            store.ResolveBf16(Stack, "big.bf16", SegmentRead.Once).Bits,
            store.ResolveWidened(Stack, "big.bf16", SegmentRead.Once).Values,
            store.ResolveWidened(Stack, "big.f16", SegmentRead.Once).Values,
            store.ResolveWidened(Stack, "big.f32", SegmentRead.Once).Values,
            rowsBits, rowsF16, rowsF32,
            store.Resolve(Stack, "big.f32", SegmentRead.Once).Payload,
            store.ReadPayloadChunks(Stack, "big.bf16", chunkBytes: (1 << 20) + 3).SelectMany(c => c).ToArray(),
            raw.Elements, raw.Scales, raw.Global, elementsBack, scalesBack);
    }

    [Fact]
    public void OperandStore_Direct_Equals_Map_Byte_For_Byte()
    {
        using var dir = new TempDir();
        var root = WriteContainer(dir);
        var map = With(false, () => ReadStore(root));
        var direct = With(true, () => ReadStore(root));

        static void Same<T>(T[] a, T[] b, string what) where T : unmanaged =>
            Assert.True(System.Runtime.InteropServices.MemoryMarshal.AsBytes(a.AsSpan())
                .SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(b.AsSpan())), what);

        Same(map.Bf16, direct.Bf16, "ResolveBf16");
        Same(map.WideBf16, direct.WideBf16, "ResolveWidened BF16");
        Same(map.WideF16, direct.WideF16, "ResolveWidened F16");
        Same(map.WideF32, direct.WideF32, "ResolveWidened F32");
        Same(map.RowsBits, direct.RowsBits, "ReadRowRange BF16 bits");
        Same(map.RowsF16, direct.RowsF16, "ReadRowRange F16");
        Same(map.RowsF32, direct.RowsF32, "ReadRowRange F32");
        Same(map.Payload, direct.Payload, "Resolve");
        Same(map.Chunks, direct.Chunks, "ReadPayloadChunks");
        Same(map.Fp4, direct.Fp4, "ResolveRawFp4 elements");
        Same(map.Fp4Scales, direct.Fp4Scales, "ResolveRawFp4 scales");
        Assert.Equal(map.Fp4Global, direct.Fp4Global);
        Assert.Equal(0.375f, direct.Fp4Global);
        Same(map.Fp4, direct.Fp4Native, "ReadRawFp4To elements");
        Same(map.Fp4Scales, direct.Fp4ScalesNative, "ReadRawFp4To scales");
        Same(map.Fp4, map.Fp4Native, "ReadRawFp4To elements (map)");

        // And the widened values are the stored bits widened.
        for (int i = 0; i < 1000; i++)
        {
            Assert.Equal(BitConverter.Int32BitsToSingle(direct.Bf16[i] << 16), direct.WideBf16[i]);
        }
        Same(direct.Bf16.AsSpan(3 * 1029, 700 * 1029).ToArray(), direct.RowsBits, "rows are the slice");
    }
}
