using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

// ── a tower of the merged form (TowerForm.MergedMlp) on the device ─────────────
//
// Patches of a few frames projected (with a bias) to the tower's width; the learned
// square position grid resampled bilinearly (corners aligned) to the image's grid and
// added; pre-LayerNorm layers (biased fused qkv, heads rotated as one by a patch's row
// and column, a biased tanh-GELU MLP); then each square of merge × merge patches, which
// the patches' order keeps together, LayerNormed, joined and taken through an
// erf-GELU MLP to the text model's width. The reference is transformers' Qwen4 (exp)
// vision model; the patches come from VisionPlan.Prepare in that order.

public sealed partial class GpuEngine
{
    private Lazy<MergedTower>? _merged;

    /// <summary>A merged-form tower's weights in host memory: matrices BF16, the rest f32.</summary>
    private sealed class MergedTower
    {
        public readonly VisionPlan Plan;
        public readonly ushort[] Patch, MergeUp, MergeDown;
        public readonly float[] PatchBias, Grid, MergeNorm, MergeNormBias, MergeUpBias, MergeDownBias;
        public readonly Block[] Blocks;

        public sealed record Block(ushort[] Qkv, float[] QkvBias, ushort[] Proj, float[] ProjBias, ushort[] Up, float[] UpBias,
            ushort[] Down, float[] DownBias, float[] Norm1, float[] Norm1Bias, float[] Norm2, float[] Norm2Bias);

        public MergedTower(VisionPlan plan, OperandStore store)
        {
            Plan = plan;
            int h = plan.HiddenSize, inter = plan.Intermediate, joined = h * plan.Side * plan.Side;
            ushort[] Bf16(string name, long elements)
            {
                var (shape, bits) = store.DtypeOf(VisionPlan.Tower, name) == Dtype.BF16
                    ? store.ResolveBf16(VisionPlan.Tower, name, SegmentRead.Once)
                    : Rounded(store.ResolveWidened(VisionPlan.Tower, name, SegmentRead.Once));
                long n = shape.Aggregate(1L, (a, b) => a * b);
                return n == elements ? bits
                    : throw new ContainerException($"the vision tower's '{name}' has {n} values, expected {elements}");
            }
            float[] F32(string name, long elements)
            {
                var v = store.ResolveWidened(VisionPlan.Tower, name, SegmentRead.Once).Values;
                return v.LongLength == elements ? v
                    : throw new ContainerException($"the vision tower's '{name}' has {v.LongLength} values, expected {elements}");
            }
            long values = 3L * plan.Frames * plan.PatchSize * plan.PatchSize;
            Patch = Bf16("patch_embed.proj.weight", h * values);
            PatchBias = F32("patch_embed.proj.bias", h);
            Grid = F32("pos_embed.weight", (long)plan.Positions * h);
            MergeNorm = F32("merger.norm.weight", h);
            MergeNormBias = F32("merger.norm.bias", h);
            MergeUp = Bf16("merger.linear_fc1.weight", (long)joined * joined);
            MergeUpBias = F32("merger.linear_fc1.bias", joined);
            MergeDown = Bf16("merger.linear_fc2.weight", (long)plan.OutWidth * joined);
            MergeDownBias = F32("merger.linear_fc2.bias", plan.OutWidth);
            Blocks = new Block[plan.Layers];
            for (int i = 0; i < Blocks.Length; i++)
            {
                string p = $"blocks.{i}.";
                Blocks[i] = new Block(
                    Bf16(p + "attn.qkv.weight", 3L * h * h), F32(p + "attn.qkv.bias", 3L * h),
                    Bf16(p + "attn.proj.weight", (long)h * h), F32(p + "attn.proj.bias", h),
                    Bf16(p + "mlp.linear_fc1.weight", (long)inter * h), F32(p + "mlp.linear_fc1.bias", inter),
                    Bf16(p + "mlp.linear_fc2.weight", (long)h * inter), F32(p + "mlp.linear_fc2.bias", h),
                    F32(p + "norm1.weight", h), F32(p + "norm1.bias", h), F32(p + "norm2.weight", h), F32(p + "norm2.bias", h));
            }
        }

        private static (long[] Shape, ushort[] Bits) Rounded(WidenedResolution wide) => (wide.Shape, Array.ConvertAll(wide.Values, v =>
        {
            uint b = BitConverter.SingleToUInt32Bits(v), low = b & 0xFFFF, up = b >> 16;
            return (ushort)(low > 0x8000 || (low == 0x8000 && (up & 1) == 1) ? up + 1 : up);
        }));
    }

    /// <summary>Each patch's row and column on the image's grid, for patches ordered square by square.</summary>
    internal static (int Row, int Col) MergedCell(int r, int across, int side)
    {
        int square = r / (side * side), within = r % (side * side), squaresAcross = across / side;
        return (square / squaresAcross * side + within / side, square % squaresAcross * side + within % side);
    }

    /// <summary>The learned square grid resampled to the image's grid (bilinear, corners aligned), one row per patch in
    /// the patches' order: [rows × hidden].</summary>
    internal static float[] MergedPositions(float[] grid, int side, int hidden, int across, int down, int merge)
    {
        int rows = across * down;
        var output = new float[(long)rows * hidden];
        static (int A, int B, float WA, float WB) Taps(int index, int size, int side)
        {
            float src = index * (float)(side - 1) / Math.Max(size - 1, 1);
            float floor = MathF.Floor(src);
            int a = Math.Clamp((int)floor, 0, side - 1), b = Math.Clamp((int)floor + 1, 0, side - 1);
            float wa = Math.Max(0f, 1f - Math.Abs(src - floor)), wb = Math.Max(0f, 1f - Math.Abs(src - floor - 1f));
            return (a, b, wa, wb);
        }
        Parallel.For(0, rows, r =>
        {
            var (row, col) = MergedCell(r, across, merge);
            var (ya, yb, wya, wyb) = Taps(row, down, side);
            var (xa, xb, wxa, wxb) = Taps(col, across, side);
            Span<(int Index, float Weight)> taps = [(ya * side + xa, wya * wxa), (ya * side + xb, wya * wxb), (yb * side + xa, wyb * wxa), (yb * side + xb, wyb * wxb)];
            var o = output.AsSpan((int)((long)r * hidden), hidden);
            foreach (var (index, weight) in taps)
            {
                var g = grid.AsSpan(index * hidden, hidden);
                for (int c = 0; c < hidden; c++)
                {
                    o[c] += g[c] * weight;
                }
            }
        });
        return output;
    }

    private const int ActGeluTanh = 2, ActGeluErf = 5;
    private const int VisionPrepNoNorm = 1, VisionPrepRotateHalf = 2;

    /// <summary>The image's tokens through a merged-form tower: [tokens × the text model's width].</summary>
    private float[] EncodeMerged(PreparedImage image)
    {
        var host = _merged?.Value ?? throw new InvalidOperationException("the engine has no vision tower");
        var plan = host.Plan;
        if (plan.OutWidth != _hidden)
        {
            throw new ContainerException($"the vision tower gives {plan.OutWidth}-wide tokens to a {_hidden}-wide model");
        }
        int rows = image.Across * image.Down, h = plan.HiddenSize, inter = plan.Intermediate, m = plan.Side;
        int tokens = rows / (m * m), joined = h * m * m, d = plan.HeadDim;
        int values = 3 * plan.Frames * plan.PatchSize * plan.PatchSize;
        var held = new List<IntPtr>();
        IntPtr Take(long bytes)
        {
            Check(Native.amqe_alloc(out var ptr, (nuint)Math.Max(16, bytes)), "vision memory");
            held.Add(ptr);
            return ptr;
        }
        IntPtr Put<T>(T[] data) where T : unmanaged
        {
            var ptr = Take(data.LongLength * System.Runtime.CompilerServices.Unsafe.SizeOf<T>());
            Upload(ptr, data);
            return ptr;
        }
        Check(Native.amqe_set_kv_format(_engine, 0), "vision");
        try
        {
            var position = new int[2 * rows];
            var reach = new int[rows];
            for (int r = 0; r < rows; r++)
            {
                var (row, col) = MergedCell(r, image.Across, m);
                position[2 * r] = col;
                position[2 * r + 1] = row;
                reach[r] = rows - 1 - r;   // every patch sees every patch of its image
            }
            var invFreq = Enumerable.Range(0, d / 4).Select(i => (float)(1.0 / Math.Pow(plan.Theta, 2.0 * i / (d / 2)))).ToArray();
            IntPtr pos = Put(position), ahead = Put(reach), freq = Put(invFreq);
            IntPtr x = Take(4L * rows * h), hn = Take(4L * rows * h), branch = Take(4L * rows * h);
            IntPtr qkv = Take(12L * rows * h), qs = Take(4L * rows * h), ks = Take(4L * rows * h), vs = Take(4L * rows * h), ctx = Take(4L * rows * h);
            IntPtr ffn = Take(4L * rows * Math.Max(inter, joined)), raw = Take(4L * rows * Math.Max(inter, 3 * h));

            void Mul(IntPtr w, int n, int k, IntPtr input, int r, IntPtr output, IntPtr bias, int act = 0) =>
                Check(Native.amqe_linear(_engine, w, BF16, n, k, input, k, r, output, n, bias, IntPtr.Zero, n, 1f,
                    act, 0, raw, IntPtr.Zero, 0f, IntPtr.Zero, 0f, 0, IntPtr.Zero, IntPtr.Zero), "vision projection");
            void LayerNorm(IntPtr input, IntPtr output, int r, IntPtr w, IntPtr b) =>
                Check(Native.amqe_norm(_engine, input, h, output, h, r, h, w, 0f, b, plan.Eps, 1), "vision norm");
            void Add(IntPtr y, IntPtr b, long count) => Check(Native.amqe_add_scaled(_engine, y, b, 1f, count), "vision residual");

            // Patches, their bias and their place on the grid.
            Mul(Put(host.Patch), h, values, Put(image.Patches), rows, x, Put(host.PatchBias));
            Add(x, Put(MergedPositions(host.Grid, plan.GridSide, h, image.Across, image.Down, m)), (long)rows * h);

            IntPtr wQkv = Take(2L * 3 * h * h), wProj = Take(2L * h * h), wUp = Take(2L * inter * h), wDown = Take(2L * h * inter);
            IntPtr bQkv = Take(12L * h), bProj = Take(4L * h), bUp = Take(4L * inter), bDown = Take(4L * h);
            IntPtr n1 = Take(4L * h), b1 = Take(4L * h), n2 = Take(4L * h), b2 = Take(4L * h);
            float scale = 1f / MathF.Sqrt(d);
            foreach (var l in host.Blocks)
            {
                Check(Native.amqe_sync(_engine), "vision");   // the block before is done with these buffers
                Upload(wQkv, l.Qkv); Upload(bQkv, l.QkvBias);
                Upload(wProj, l.Proj); Upload(bProj, l.ProjBias);
                Upload(wUp, l.Up); Upload(bUp, l.UpBias);
                Upload(wDown, l.Down); Upload(bDown, l.DownBias);
                Upload(n1, l.Norm1); Upload(b1, l.Norm1Bias);
                Upload(n2, l.Norm2); Upload(b2, l.Norm2Bias);
                LayerNorm(x, hn, rows, n1, b1);
                Mul(wQkv, 3 * h, h, hn, rows, qkv, bQkv);
                Check(Native.amqe_vision_prep(_engine, qkv, 3 * h, rows, plan.Heads, d, qs, ks, vs, pos, IntPtr.Zero, IntPtr.Zero, plan.Eps, freq,
                    VisionPrepNoNorm | VisionPrepRotateHalf), "vision heads");
                Check(Native.amqe_set_reach(_engine, ahead), "vision");
                Check(Native.amqe_attention_rows(_engine, qs, ks, vs, IntPtr.Zero, ctx, 0, rows, plan.Heads, plan.Heads, d, scale, 0f, 0, 0), "vision attention");
                Check(Native.amqe_set_reach(_engine, IntPtr.Zero), "vision");
                Mul(wProj, h, h, ctx, rows, branch, bProj);
                Add(x, branch, (long)rows * h);
                LayerNorm(x, hn, rows, n2, b2);
                Mul(wUp, inter, h, hn, rows, ffn, bUp, ActGeluTanh);
                Mul(wDown, h, inter, ffn, rows, branch, bDown);
                Add(x, branch, (long)rows * h);
            }
            // Each square's patches are consecutive rows: normed one by one, then read as one joined row.
            LayerNorm(x, hn, rows, Put(host.MergeNorm), Put(host.MergeNormBias));
            Mul(Put(host.MergeUp), joined, joined, hn, tokens, ffn, Put(host.MergeUpBias), ActGeluErf);
            IntPtr output = Take(4L * tokens * plan.OutWidth);
            Mul(Put(host.MergeDown), plan.OutWidth, joined, ffn, tokens, output, Put(host.MergeDownBias));
            var features = new float[(long)tokens * plan.OutWidth];
            Download(features, output);
            return features;
        }
        finally
        {
            Native.amqe_sync(_engine);
            Native.amqe_set_reach(_engine, IntPtr.Zero);
            Native.amqe_set_kv_format(_engine, _kvFp4 ? 1 : 0);
            foreach (var ptr in held)
            {
                Native.amqe_free(ptr);
            }
        }
    }
}
