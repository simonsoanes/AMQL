using System.Text;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// A tower of the merged form (TowerForm.MergedMlp; Qwen4's): images sized and cut as transformers'
/// Qwen2-VL processor cuts them, and on the GPU the features transformers' tower gives. The tower
/// checks run against the released Qwen4-35B-A3B's own tower when a slim container of it is on this
/// machine (AMQL_QWEN4_TOWER, default containers/Qwen4-vl-tower beside the repo) with its golden
/// (AMQL_QWEN4_TOWER_GOLDEN: picture.png, pixel_values.npy, image_features.npy made by
/// qwen4_tower_golden.py); without them they pass without checking.
/// </summary>
[Collection("gpu")]
public sealed class MergedVisionTests
{
    private static VisionPlan Plan(long min = 65536, long max = 16777216) => new()
    {
        Form = TowerForm.MergedMlp, HiddenSize = 8, Layers = 1, Heads = 2, HeadDim = 4, Intermediate = 8,
        PatchSize = 16, Side = 2, Positions = 4, GridSide = 2, Frames = 2, OutWidth = 8, Theta = 10000, Eps = 1e-6f,
        Standardise = false, MinPixels = min, MaxPixels = max, SoftTokens = 64, WholeImages = false,
        ImageToken = 5, BeginToken = -1, EndToken = -1,
    };

    [Fact]
    public void An_Image_Is_Sized_As_The_Processor_Sizes_It()
    {
        var plan = Plan();
        Assert.Equal((320, 224), plan.MergedSize(100, 72));          // grown to the least pixels: grid 20 x 14
        Assert.Equal((96, 64), Plan(min: 1024).MergedSize(100, 72));  // nearest multiple of 32 each side
        Assert.Equal((64, 64), Plan(min: 1024).MergedSize(80, 80));   // 2.5 rounds to even
        var (w, h) = Plan(max: 512 * 512).MergedSize(4000, 3000);
        Assert.True(w * h <= 512 * 512 && w % 32 == 0 && h % 32 == 0);
        Assert.Throws<ImageException>(() => plan.MergedSize(4000, 10));
    }

    [Fact]
    public void Patches_Lie_Square_By_Square_Each_Frame_The_Same_Picture()
    {
        var plan = Plan(min: 64 * 32);
        // 64 x 32: 4 x 2 patches, two squares side by side; each pixel's red value is its column.
        var pixels = new byte[64 * 32 * 3];
        for (int y = 0; y < 32; y++)
        {
            for (int x = 0; x < 64; x++)
            {
                pixels[3 * (y * 64 + x)] = (byte)x;
                pixels[3 * (y * 64 + x) + 1] = (byte)y;
            }
        }
        var image = plan.Prepare(new RgbImage(64, 32, pixels));
        Assert.Equal((4, 2, 2), (image.Across, image.Down, image.Tokens));
        int values = 3 * 2 * 16 * 16;
        float Red(int patch, int frame, int y, int x) => image.Patches[patch * values + (0 * 2 + frame) * 256 + y * 16 + x];
        float Green(int patch, int y, int x) => image.Patches[patch * values + (1 * 2 + 0) * 256 + y * 16 + x];
        static float Norm(int v) => v / 127.5f - 1f;
        // Square 0 holds patches (0,0) (0,1) (1,0) (1,1); square 1 the next two columns.
        Assert.Equal(Norm(0), Red(0, 0, 0, 0), 1e-6f);
        Assert.Equal(Norm(16), Red(1, 0, 0, 0), 1e-6f);
        Assert.Equal(Norm(16), Green(2, 0, 0), 1e-6f);           // the patch below, at row 16
        Assert.Equal(Norm(32), Red(4, 0, 0, 0), 1e-6f);          // square 1 starts at column 32
        Assert.Equal(Red(3, 0, 5, 7), Red(3, 1, 5, 7));          // both frames are the picture
        Assert.Equal((1, 1), GpuEngineCells(3));
        Assert.Equal((0, 2), GpuEngineCells(4));

        static (int, int) GpuEngineCells(int r) => GpuEngine.MergedCell(r, 4, 2);
    }

    private static string VlTiny => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", "qwen4_exp-vl-tiny");

    private static System.Text.Json.JsonElement VlGolden() =>
        System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(Path.Combine(VlTiny, "golden.json"))).RootElement;

    [Fact]
    public void Positions_In_A_Prompt_With_Images_Are_Transformers_Rope_Index()
    {
        // Two images (3 x 2 and 2 x 4 tokens) among text, as make_qwen4_exp_vl_tiny.py lays them out.
        var golden = VlGolden();
        var ids = golden.GetProperty("ids").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        var grids = golden.GetProperty("grid_thw").EnumerateArray().Select(g => g.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray();
        var spans = new List<ImageSpan>();
        for (int i = 0, k = 0; i < ids.Length; i++)
        {
            if (ids[i] == 125 && (i == 0 || ids[i - 1] != 125))
            {
                int across = grids[k][2] / 2, down = grids[k][1] / 2;
                spans.Add(new ImageSpan(i, across * down, [], across, down));
                k++;
            }
        }
        var (axes, rows, delta) = GpuEngine.RopePositions(spans);
        var expected = golden.GetProperty("positions").EnumerateArray().Select(a => a.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray();
        Assert.Equal(golden.GetProperty("delta").GetInt32(), delta);
        for (int r = 0; r < ids.Length; r++)
        {
            for (int axis = 0; axis < 3; axis++)
            {
                int position = r < rows ? axes[3 * r + axis] : r + delta;
                Assert.True(expected[axis][r] == position, $"row {r}, axis {axis}: {position}, transformers {expected[axis][r]}");
            }
        }
    }

    /// <summary>The tiny Qwen4 with its tower: the tower's tokens in place, their rotary positions on
    /// three axes, the text after each image counted on from the image's larger side, and every
    /// stream of the gated residual starting from the image, held to transformers' logits for the
    /// whole prompt, a prompt cut between its images, and steps through the text after them.</summary>
    [Fact]
    public void A_Prompt_With_Two_Images_Gives_What_Transformers_Gives()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        string before = GpuEngine.RequestedKvFormat;
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(VlTiny, containerDir, "qwen4-vl-tiny",
            new ArchMapper.EncodeOptions { IncludeVision = true, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        try
        {
            GpuEngine.RequestedKvFormat = "f32";
            var plan = Planner.Plan(container, "target", store);
            var vision = VisionPlan.Build(container, store, out string? reason);
            Assert.True(vision is not null, reason);
            Assert.Equal(TowerForm.MergedMlp, vision!.Form);
            Assert.Equal((-1, -1, 125), (vision.BeginToken, vision.EndToken, vision.ImageToken));
            using var host = new DecodeSession(plan, store);
            host.Prefill(new[] { 1 });
            var engine = host.DeviceEngine()!;
            engine.UseVision(vision, store);
            engine.ExactPrefill = true;   // random routers make much of BF16's rounding

            var golden = VlGolden();
            var expectedIds = golden.GetProperty("ids").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            var logits = golden.GetProperty("logits").EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();
            // The prompt as a server builds it: each image mark widened to the image's ids.
            var prompt = new List<int>();
            var spans = new List<ImageSpan>();
            int picture = 0;
            foreach (int id in expectedIds.Where((id, i) => id != 125 || expectedIds[i - 1] != 125))
            {
                if (id != 125)
                {
                    prompt.Add(id);
                    continue;
                }
                var image = vision.Prepare(File.ReadAllBytes(Path.Combine(VlTiny, $"picture{picture++}.png")));
                spans.Add(vision.Span(prompt.Count, image, engine.EncodeImage(image)));
                vision.Expand(prompt, image);
            }
            var ids = prompt.ToArray();
            Assert.Equal(expectedIds.Length, ids.Length);
            Assert.Equal(golden.GetProperty("image_tokens").EnumerateArray().Select(v => v.GetInt32()), spans.Select(s => s.Tokens));
            // The tower runs on BF16 weights (the golden in F32): 0.16% to 0.83% measured across these rows. A
            // text row given the wrong rotary offset was 6.9% off, so the bound still catches a position fault.
            static double Apart(float[] a, float[] b) => a.Zip(b).Max(p => Math.Abs(p.First - p.Second)) / b.Max(Math.Abs);

            var seq = engine.NewSequence();
            seq.Images = spans;
            var row = engine.Prefill(seq, ids);
            Assert.True(Apart(row, logits[^1]) < 1.5e-2, $"the whole prompt: {Apart(row, logits[^1]):P2}");

            // Cut after the first image's text; then step through the second image's tail text.
            int cut = spans[1].Start - 2, last = spans[1].Start + spans[1].Tokens + 1;
            engine.Reset(seq);
            row = engine.Prefill(seq, ids[..cut]);
            Assert.True(Apart(row, logits[cut - 1]) < 1.5e-2, $"to row {cut - 1}: {Apart(row, logits[cut - 1]):P2}");
            row = engine.Prefill(seq, ids[cut..last]);
            Assert.True(Apart(row, logits[last - 1]) < 1.5e-2, $"to row {last - 1}: {Apart(row, logits[last - 1]):P2}");
            for (int t = last; t < ids.Length; t++)
            {
                row = engine.Step(new[] { seq }, new[] { ids[t] })[0];
                Assert.True(Apart(row, logits[t]) < 1.5e-2, $"step to row {t}: {Apart(row, logits[t]):P2}");
            }
        }
        finally
        {
            GpuEngine.RequestedKvFormat = before;
        }
    }

    private static string? TowerDir()
    {
        string dir = Environment.GetEnvironmentVariable("AMQL_QWEN4_TOWER")
                     ?? Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "containers", "Qwen4-vl-tower"));
        return Directory.Exists(dir) ? dir : null;
    }

    private static string? GoldenDir()
    {
        string dir = Environment.GetEnvironmentVariable("AMQL_QWEN4_TOWER_GOLDEN") ?? @"D:\Models\Qwen\Qwen4-tower-golden";
        return File.Exists(Path.Combine(dir, "image_features.npy")) ? dir : null;
    }

    /// <summary>A little-endian f32 .npy: its shape and values.</summary>
    internal static (int[] Shape, float[] Values) Npy(string path)
    {
        var bytes = File.ReadAllBytes(path);
        int headerLength = bytes[8] | bytes[9] << 8;
        string header = Encoding.ASCII.GetString(bytes, 10, headerLength);
        Assert.Contains("'<f4'", header);
        int open = header.IndexOf("'shape': (", StringComparison.Ordinal) + 10;
        var shape = header[open..header.IndexOf(')', open)].Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(int.Parse).ToArray();
        var values = new float[(bytes.Length - 10 - headerLength) / 4];
        Buffer.BlockCopy(bytes, 10 + headerLength, values, 0, values.Length * 4);
        return (shape, values);
    }

    [Fact]
    public void The_Released_Tower_Cuts_The_Patches_And_Gives_The_Features_Transformers_Gives()
    {
        if (TowerDir() is not { } tower || GoldenDir() is not { } golden)
        {
            return;
        }
        using var container = Vindex3Container.Open(tower);
        using var store = container.CreateOperandStore();
        var vision = VisionPlan.Build(container, store, out string? reason);
        Assert.True(vision is not null, reason);
        Assert.Equal(TowerForm.MergedMlp, vision!.Form);
        var image = vision.Prepare(File.ReadAllBytes(Path.Combine(golden, "picture.png")));
        var (shape, patches) = Npy(Path.Combine(golden, "pixel_values.npy"));
        Assert.Equal(shape[0], image.Across * image.Down);
        Assert.Equal(patches.Length, image.Patches.Length);
        Assert.True(patches.Zip(image.Patches).Max(p => Math.Abs(p.First - p.Second)) < 1e-5f, "patches differ");

        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        var plan = Planner.Plan(container, "target", store);
        using var host = new DecodeSession(plan, store);
        host.Prefill(new[] { 1 });
        var engine = host.DeviceEngine()!;
        engine.UseVision(vision, store);
        var features = engine.EncodeImage(image);
        var (fShape, expected) = Npy(Path.Combine(golden, "image_features.npy"));
        Assert.Equal(fShape[0], image.Tokens);
        Assert.Equal(expected.Length, features.Length);
        double error = Math.Sqrt(expected.Zip(features).Sum(p => Math.Pow(p.First - p.Second, 2)) / expected.Sum(v => v * (double)v));
        // 2.7% measured. The golden is transformers in F32; transformers' own tower in BF16 lands 10.2% from
        // it on this picture, so a 4% bound leaves room for rounding over 27 blocks but not for a wiring fault.
        Assert.True(error < 0.04, $"features {error:P2} apart");
    }
}
