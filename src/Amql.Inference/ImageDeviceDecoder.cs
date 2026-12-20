using System.Runtime.InteropServices;

namespace Amql.Inference;

internal sealed partial class ImageOps
{
    [DllImport("amql_cuda")]
    private static extern int amql_image_conv(nint x, nint y, int w, int h, int ci, int co, int size,
        float[] weight, float[] bias, float[]? gains, int silu, nint skip, int original, int frames);
    [DllImport("amql_cuda")]
    private static extern int amql_image_spatial_attention(nint input, nint output, int n, int channels);
    [DllImport("amql_cuda")]
    private static extern int amql_image_pixels(nint image, [Out] ushort[] pixels, int count);

    private readonly record struct Feature(nint Data, int Channels);

    private RgbImage? TryDeviceDecode(Amql.Vindex3.DecoderPlan plan, float[] latent, int width, int height)
    {
        int blocks = plan.Stages, residuals = plan.Resnets;
        bool[] temporal = plan.TemporalUpsample;
        if (!plan.ResidualUpsample && blocks > 1) return null; // the fused upsampler adds the depth-to-space shortcut
        string Part(string stem, string role) => stem + plan.Tensors[role];
        if (!CudaShim.Enabled || Environment.GetEnvironmentVariable("AMQL_IMAGE_REFERENCE") == "1") return null;
        var live = new HashSet<nint>();
        Feature Allocate(int channels)
        {
            int count = checked(width * height * channels);
            nint ptr = 0;
            turn(() => CudaShim.AllocDevice(count * 2L, out ptr));
            if (ptr == 0) throw new ImageException("Insufficient memory for image decoder activations.");
            live.Add(ptr);
            return new(ptr, channels);
        }
        void Free(Feature f)
        {
            if (live.Remove(f.Data)) turn(() => CudaShim.FreeDevice(f.Data));
        }

        Feature Conv(Feature x, string stem, string? norm = null, Feature skip = default, int frames = 0, bool silu = true)
        {
            cancel.ThrowIfCancellationRequested();
            YieldToForeground();
            var tensor = store.ResolveWidened(component, stem + ".weight");
            var bias = Vector(stem + ".bias");
            float[]? gains = norm == null ? null : Vector(norm + "." + plan.NormGain);
            int co = bias.Length, ci = x.Channels, size = checked((int)tensor.Shape[^1]);
            if (size is not (1 or 3) || co == 0 || !tensor.Shape.SequenceEqual(new long[] { co, ci, size, size }) ||
                tensor.Values.Length != checked(co * ci * size * size) || (gains != null && gains.Length != ci) ||
                (frames == 0 && skip.Data != 0 && skip.Channels != co) ||
                (frames != 0 && (size != 3 || gains != null || skip.Channels == 0 || co * frames * 4 % skip.Channels != 0)))
                throw new ImageException($"Incompatible decoder weights at {stem}.");
            var y = Allocate(co);
            turn(() =>
            {
                int status = amql_image_conv(x.Data, y.Data, width, height, ci, co, size, tensor.Values,
                    bias, gains, silu ? 1 : 0, skip.Data, skip.Channels, frames);
                if (status != 0) throw new ImageException($"Device convolution {stem} failed ({status}).");
            });
            return y;
        }

        Feature Residual(Feature x, string stem)
        {
            var h = Conv(x, Part(stem, "resnet_conv1"), Part(stem, "resnet_norm1"));
            var skip = h.Channels == x.Channels ? x : Conv(x, Part(stem, "resnet_shortcut"));
            var y = Conv(h, Part(stem, "resnet_conv2"), Part(stem, "resnet_norm2"), skip);
            Free(h);
            if (skip != x) Free(skip);
            return y;
        }

        try
        {
            nint ptr = 0;
            int channels = latent.Length / (width * height);
            turn(() => ptr = CudaShim.UploadActivationF16(latent, width * height, channels));
            if (ptr == 0) return null;
            live.Add(ptr);
            Feature x = new(ptr, channels);
            void Replace(Feature next)
            {
                Free(x);
                x = next;
            }
            Replace(Conv(x, plan.Stem("post_quant")));
            Replace(Conv(x, plan.Stem("conv_in")));
            Replace(Residual(x, plan.Stem("mid_resnet", resnet: 0)));
            string mid = plan.Stem("mid_attention");
            var qkv = Conv(x, Part(mid, "attention_qkv"), Part(mid, "attention_norm"), silu: false);
            if (qkv.Channels != 3 * x.Channels) throw new ImageException("Invalid decoder attention width.");
            var attention = Allocate(x.Channels);
            turn(() =>
            {
                int status = amql_image_spatial_attention(qkv.Data, attention.Data, width * height, x.Channels);
                if (status != 0) throw new ImageException($"Device spatial attention failed ({status}).");
            });
            Free(qkv);
            Replace(Conv(attention, Part(mid, "attention_proj"), skip: x));
            Free(attention);
            Replace(Residual(x, plan.Stem("mid_resnet", resnet: 1)));
            for (int block = 0; block < blocks; block++)
            {
                var original = x;
                bool up = block < blocks - 1;
                for (int r = 0; r < residuals; r++)
                {
                    var y = Residual(x, plan.Stem("stage_resnet", block, r));
                    if (!up || r > 0) Free(x);
                    x = y;
                }
                if (!up) break;
                width *= 2;
                height *= 2;
                Replace(Conv(x, plan.Stem("stage_upsample", block), skip: original, frames: temporal[^(block + 1)] ? 2 : 1));
                Free(original);
            }
            Replace(Conv(x, plan.Stem("conv_out"), plan.Stem("norm_out")));
            if (x.Channels is not (3 or 4)) throw new ImageException("Expected RGB or RGBA output.");
            var data = new ushort[width * height * x.Channels];
            turn(() =>
            {
                if (amql_image_pixels(x.Data, data, data.Length) != 0) throw new ImageException("Image readback failed.");
            });
            var pixels = new byte[width * height * 3];
            for (int i = 0; i < width * height; i++)
            for (int c = 0; c < 3; c++)
            {
                float value = (float)BitConverter.UInt16BitsToHalf(data[i * x.Channels + c]);
                if (!float.IsFinite(value)) throw new ImageException("Nonfinite decoder output.");
                pixels[i * 3 + c] = (byte)MathF.Round(Math.Clamp(127.5f * (value + 1), 0, 255));
            }
            return new RgbImage(width, height, pixels);
        }
        catch (EntryPointNotFoundException) { return null; }
        finally
        {
            foreach (var buffer in live) turn(() => CudaShim.FreeDevice(buffer));
        }
    }
}
