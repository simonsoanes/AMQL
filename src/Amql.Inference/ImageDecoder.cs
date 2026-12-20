using Amql.Vindex3;

namespace Amql.Inference;

internal sealed partial class ImageOps
{
    // Single frame, NHWC throughout. At the initial frame the temporal path
    // has no history, so the upsampler only performs its spatial resampling.
    // Every tensor name comes from the judged decoder plan.
    public RgbImage Decode(DecoderPlan plan, float[] latent, int width, int height)
    {
        float[] mean = plan.LatentMean, std = plan.LatentStd;
        int blocks = plan.Stages, residuals = plan.Resnets;
        bool[] temporal = plan.TemporalUpsample;
        if (latent.Length != checked(width * height * mean.Length) || std.Length != mean.Length ||
            temporal.Length != blocks - 1 || blocks is < 1 or > 10 || 1 << (blocks - 1) != plan.Scale)
            throw new ImageException("Incompatible decoder geometry.");
        for (int i = 0; i < latent.Length; i++)
            latent[i] = latent[i] * std[i % std.Length] + mean[i % mean.Length];

        if (TryDeviceDecode(plan, latent, width, height) is { } decoded) return decoded;

        string Part(string stem, string role) => stem + plan.Tensors[role];
        float[] Gain(string norm) => Vector(norm + "." + plan.NormGain);
        float[] Conv(float[] input, string stem) => Convolve(input, width, height, stem);
        float[] Activate(float[] input, string norm)
        {
            var gains = Gain(norm);
            var normalized = Norm(input, gains.Length, 1e-24f, gains);
            for (int i = 0; i < normalized.Length; i++) normalized[i] = Silu(normalized[i]);
            return normalized;
        }
        float[] Residual(float[] input, string stem)
        {
            var hidden = Conv(Activate(input, Part(stem, "resnet_norm1")), Part(stem, "resnet_conv1"));
            hidden = Conv(Activate(hidden, Part(stem, "resnet_norm2")), Part(stem, "resnet_conv2"));
            var skip = input.Length == hidden.Length ? input : Conv(input, Part(stem, "resnet_shortcut"));
            return Add(hidden, skip);
        }

        var x = Conv(Conv(latent, plan.Stem("post_quant")), plan.Stem("conv_in"));
        x = Residual(x, plan.Stem("mid_resnet", resnet: 0));
        string mid = plan.Stem("mid_attention");
        int channels = x.Length / (width * height);
        var qkv = Conv(Norm(x, channels, 1e-24f, Gain(Part(mid, "attention_norm"))), Part(mid, "attention_qkv"));
        float[] Plane(int componentIndex)
        {
            var plane = new float[x.Length];
            for (int i = 0; i < width * height; i++)
                Array.Copy(qkv, (3 * i + componentIndex) * channels, plane, i * channels, channels);
            return plane;
        }
        var attention = Attention(Plane(0), Plane(1), Plane(2), 1, 1, channels, 0);
        Add(x, Conv(attention, Part(mid, "attention_proj")));
        x = Residual(x, plan.Stem("mid_resnet", resnet: 1));

        for (int block = 0; block < blocks; block++)
        {
            var original = x;
            for (int r = 0; r < residuals; r++) x = Residual(x, plan.Stem("stage_resnet", block, r));
            if (block == blocks - 1) break;
            int from = original.Length / (width * height), to = x.Length / (width * height);
            int frames = temporal[^(block + 1)] ? 2 : 1;
            int repeats = to * frames * 4 / from;
            if (repeats * from != to * frames * 4) throw new ImageException("Invalid residual upsampling ratio.");
            var expanded = new float[checked(4 * x.Length)];
            for (int i = 0; i < width * height; i++)
            for (int sub = 0; sub < 4; sub++)
            {
                int pixel = (2 * (i / width) + sub / 2) * (2 * width) + 2 * (i % width) + sub % 2;
                Array.Copy(x, i * to, expanded, pixel * to, to);
            }
            width *= 2;
            height *= 2;
            x = Conv(expanded, plan.Stem("stage_upsample", block));
            if (!plan.ResidualUpsample) continue;
            // The depth-to-space shortcut takes the last temporal slice of
            // the first chunk, with channel repeats before spatial shuffle.
            for (int i = 0; i < width * height; i++)
            {
                int source = (i / width / 2 * (width / 2) + (i % width) / 2) * from;
                int sub = (i / width % 2) * 2 + i % 2;
                for (int c = 0; c < to; c++)
                    x[i * to + c] += original[source + (((c + 1) * frames - 1) * 4 + sub) / repeats];
            }
        }
        x = Conv(Activate(x, plan.Stem("norm_out")), plan.Stem("conv_out"));
        int colors = x.Length / (width * height);
        if (colors is not (3 or 4)) throw new ImageException("Expected RGB or RGBA decoder output.");
        var pixels = new byte[checked(width * height * 3)];
        for (int i = 0; i < width * height; i++)
        for (int c = 0; c < 3; c++)
        {
            float value = x[i * colors + c];
            if (!float.IsFinite(value)) throw new ImageException("Nonfinite decoder output.");
            pixels[i * 3 + c] = (byte)MathF.Round(Math.Clamp(127.5f * (value + 1), 0, 255));
        }
        return new RgbImage(width, height, pixels);
    }

    // Pack an OIHW filter once, then tile im2col to bound temporary storage at
    // high resolutions. NHWC makes each input pixel a contiguous copy.
    private float[] Convolve(float[] input, int width, int height, string stem)
    {
        cancel.ThrowIfCancellationRequested();
        YieldToForeground();
        var bias = Vector(stem + ".bias");
        int n = width * height, ci = input.Length / n, co = bias.Length;
        // A filter kept on the device from an earlier tile or call is neither read nor repacked again.
        int size;
        float[]? weights = null;
        if (IsResident(stem))
            size = (int)Math.Round(Math.Sqrt(DenseCols(stem) / (double)ci));
        else
        {
            var tensor = store.ResolveWidened(component, stem + ".weight");
            size = checked((int)tensor.Shape[^1]);
            if (size is not (1 or 3) || !tensor.Shape.SequenceEqual(new long[] { co, ci, size, size }))
                throw new ImageException($"Invalid convolution {stem}.");
            weights = Repack(tensor.Values, co, ci, size);
        }
        int k = size * size * ci;
        if (size is not (1 or 3) || k != (weights?.Length ?? DenseCols(stem) * co) / co)
            throw new ImageException($"Invalid convolution {stem}.");
        var result = new float[checked(n * co)];
        int tile = Math.Max(1, (16 << 20) / k);
        for (int start = 0; start < n; start += tile)
        {
            cancel.ThrowIfCancellationRequested();
            int count = Math.Min(tile, n - start);
            var patch = new float[count * k];
            Parallel.For(0, count, i =>
            {
                int y = (start + i) / width, x = (start + i) % width;
                for (int ky = 0; ky < size; ky++)
                {
                    int row = y + ky - size / 2;
                    if ((uint)row >= (uint)height) continue;
                    int left = Math.Max(0, x - size / 2), right = Math.Min(width, x + size / 2 + 1);
                    Array.Copy(input, (row * width + left) * ci, patch,
                        i * k + (ky * size + left - x + size / 2) * ci, (right - left) * ci);
                }
            });
            var values = Multiply(patch, weights, co, k, stem);
            for (int i = 0; i < values.Length; i++) result[start * co + i] = values[i] + bias[i % co];
        }
        return result;
    }

    private int DenseCols(string key) => _dense[key].Cols;

    // OIHW to O(HW)I so each im2col row reads one input pixel's channels contiguously.
    private static float[] Repack(float[] values, int co, int ci, int size)
    {
        if (size == 1) return values;
        int k = size * size * ci;
        var weights = new float[values.Length];
        Parallel.For(0, co, o =>
        {
            for (int c = 0; c < ci; c++)
            for (int j = 0; j < size * size; j++)
                weights[o * k + j * ci + c] = values[o * k + c * size * size + j];
        });
        return weights;
    }
}
