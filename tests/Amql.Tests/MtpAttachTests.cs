using System.Security.Cryptography;
using System.Text.Json;
using Amql.Hf;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// <c>attach --mtp</c>: the drafter a model ships with takes the weights of a later revision of
/// its checkpoint. Only the drafter's segment and its index entry are written, and what the
/// container holds at 4 bits is rounded again as quantising the whole container rounds it, so
/// the same checkpoint gives back the segment that was there, byte for byte.
/// </summary>
public class MtpAttachTests
{
    private const string Family = "qwen4_exp-mtp-tiny";
    private static string Checkpoint => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", Family);

    private static string Encode(TempDir dir, bool quantised)
    {
        string source = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Checkpoint, source, Family, new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = true });
        if (!quantised)
        {
            return source;
        }
        string q = Path.Combine(dir.Path, "q");
        QuantiseContainer.Transform(source, q, new QuantiseOptions(Fp4Format.Nvfp4) { Rounding = Fp4Rounding.Nearest });
        return q;
    }

    private static Dictionary<string, string> Hashes(string containerDir) =>
        Directory.EnumerateFiles(Path.Combine(containerDir, "segments"))
            .ToDictionary(f => Path.GetFileName(f), f => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(f))), StringComparer.Ordinal);

    /// <summary>A revision's shard: the drafter's tensors alone, those named negated.</summary>
    private static string Revision(TempDir dir, Func<string, bool> negate)
    {
        string revision = Path.Combine(dir.Path, "revision");
        Directory.CreateDirectory(revision);
        using var model = ModelDirectory.Open(Checkpoint);
        var tensors = new List<TensorPayload>();
        foreach (string name in model.TensorNames.Where(n => n.StartsWith("mtp.", StringComparison.Ordinal)))
        {
            var info = model.Get(name).Info;
            byte[] data = model.ReadRawBytes(name);
            if (negate(name))
            {
                int width = checked((int)(data.Length / info.Shape.Aggregate(1L, (a, b) => a * b)));
                for (int i = width - 1; i < data.Length; i += width)
                {
                    data[i] ^= 0x80;
                }
            }
            tensors.Add(new TensorPayload { Name = name, Dtype = info.Dtype, Shape = info.Shape, Data = data });
        }
        SafetensorsWriter.Write(Path.Combine(revision, "model.safetensors"), tensors);
        return revision;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void The_Same_Checkpoint_Gives_Back_The_Segment_In_Place(bool quantised)
    {
        using var dir = new TempDir();
        string container = Encode(dir, quantised);
        var before = Hashes(container);
        var report = Attach.Mtp(container, Checkpoint);
        Assert.Equal(before, Hashes(container));
        Assert.Contains("0 of ", report.Notes[0]);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void A_Revision_Replaces_The_Drafter_And_Nothing_Else(bool quantised)
    {
        using var dir = new TempDir();
        string container = Encode(dir, quantised);
        string projection, norm = "pre_fc_norm_hidden.weight";
        float[] projectionWas, normWas;
        using (var c = Vindex3Container.Open(container))
        using (var store = c.CreateOperandStore())
        {
            using var segment = SegmentFile.Open(Path.Combine(container, "segments", "mtp.stack.bin"));
            projection = segment.Header.Tensors.First(t => t.Name.StartsWith("layers.", StringComparison.Ordinal) &&
                                                           t.Name.EndsWith("_proj.weight", StringComparison.Ordinal) && t.Shape.Length == 2).Name;
            Assert.Equal(quantised, segment.Contains(projection + "_scale"));
            projectionWas = store.ResolveWidened(new OperandRef(Attach.MtpStack, projection)).Values;
            normWas = store.ResolveWidened(new OperandRef(Attach.MtpStack, norm)).Values;
        }
        var before = Hashes(container);
        string revision = Revision(dir, n => n == "mtp." + projection || n == "mtp." + norm);

        var report = Attach.Mtp(container, revision);
        Assert.Contains("2 of ", report.Notes[0]);
        var after = Hashes(container);
        foreach (var (file, hash) in before)
        {
            Assert.Equal(file != "mtp.stack.bin", hash == after[file]);
        }
        // The index records the segment that is now there.
        using (var index = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(container, "index.json"))))
        {
            var rep = index.RootElement.GetProperty("representations").EnumerateObject().Single(r => r.Value.GetProperty("object").GetString() == Attach.MtpStack);
            Assert.Equal(after["mtp.stack.bin"], rep.Value.GetProperty("segment_sha256").GetString(), ignoreCase: true);
        }
        using var reopened = Vindex3Container.Open(container);
        using var now = reopened.CreateOperandStore();
        // Negating a weight negates its 4-bit codes and leaves its scales: exact either way.
        Assert.Equal(projectionWas.Select(v => -v), now.ResolveWidened(new OperandRef(Attach.MtpStack, projection)).Values);
        Assert.Equal(normWas.Select(v => -v), now.ResolveWidened(new OperandRef(Attach.MtpStack, norm)).Values);
    }

    [Fact]
    public void A_Checkpoint_With_Another_Drafter_Is_Refused_And_Nothing_Is_Written()
    {
        using var dir = new TempDir();
        string container = Encode(dir, quantised: false);
        var before = Hashes(container);
        string other = Path.Combine(dir.Path, "other");
        Directory.CreateDirectory(other);
        SafetensorsWriter.Write(Path.Combine(other, "model.safetensors"),
            [new TensorPayload { Name = "mtp.fc.weight", Dtype = Dtype.F32, Shape = [4, 8], Data = new byte[128] }]);
        Assert.Throws<MergeException>(() => Attach.Mtp(container, other));
        Assert.Equal(before, Hashes(container));
        Assert.Empty(Directory.EnumerateFiles(Path.Combine(container, "segments"), "*.new"));
    }
}
