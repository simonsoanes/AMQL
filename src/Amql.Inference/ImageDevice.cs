using System.Runtime.InteropServices;

namespace Amql.Inference;

internal sealed partial class ImageOps
{
    [DllImport("amql_cuda")]
    private static extern int amql_image_flow_begin(out nint state, float[] x, float[] mod, float[] angles,
        int rows, int prefix, int heads, int dim, int inner, float eps);
    [DllImport("amql_cuda")]
    private static extern int amql_image_flow_block(nint state, nint[] weights, float[] scales, float[] q, float[] k);
    [DllImport("amql_cuda")]
    private static extern int amql_image_flow_end(nint state, [Out] float[]? x);

    // A failed fast path leaves the original input intact. A backend from before
    // the image ABI or a different storage format can still use the reference path.
    public bool TryJointBlocks(float[] x, float[] mod, float[] angles, int prefix, int heads, int dim,
        int layers, float eps, IReadOnlyDictionary<string, string> block)
    {
        if (!CudaShim.Enabled || Environment.GetEnvironmentVariable("AMQL_IMAGE_REFERENCE") == "1") return false;
        int width = checked(heads * dim), rows = x.Length / width;
        if (x.Length != rows * width || mod.Length != width * 8 || angles.Length != rows * dim) return false;
        string Name(string role, int layer) => Amql.Vindex3.ImagePlan.Layer(block[role], layer) + ".weight";
        var layout = store.RawFp4LayoutOf(component, Name("ffn_up", 0));
        if (layout is not { Mxfp4: false } first) return false;
        int inner = first.Rows;
        // The kernel's operand order: q, k, v, o, gate, up, down.
        (string Role, int Rows, int Cols)[] matrices =
        [
            ("q", width, width), ("k", width, width), ("v", width, width),
            ("o", width, width), ("ffn_gate", inner, width),
            ("ffn_up", inner, width), ("ffn_down", width, inner)
        ];
        nint state = 0;
        int status = 0;
        bool complete = false;
        try
        {
            turn(() => status = amql_image_flow_begin(out state, x, mod, angles, rows, prefix, heads, dim, inner, eps));
            if (status != 0) return false;
            var pointers = new nint[matrices.Length];
            var scales = new float[matrices.Length];
            for (int layer = 0; layer < layers; layer++)
            {
                YieldToForeground();
                for (int j = 0; j < matrices.Length; j++)
                {
                    var matrix = matrices[j];
                    // The fused kernel has no bias operand: a biased block takes the reference path.
                    if (HasBias(Name(matrix.Role, layer)[..^".weight".Length])) return false;
                    var packed = Packed(Name(matrix.Role, layer));
                    // The fused path needs every block resident; short of memory, the per-layer path streams.
                    if (_transient != null)
                    {
                        ReleaseTransient();
                        return false;
                    }
                    if (packed is not { } w ||
                        w.Rows != matrix.Rows || w.Cols != matrix.Cols) return false;
                    pointers[j] = w.Device;
                    scales[j] = w.Scale;
                }
                var q = Vector(Name("q_norm", layer));
                var k = Vector(Name("k_norm", layer));
                if (q.Length != dim || k.Length != dim) return false;
                turn(() => status = amql_image_flow_block(state, pointers, scales, q, k));
                if (status != 0) return false;
            }
            complete = true;
        }
        catch (EntryPointNotFoundException) when (state == 0) { return false; }
        finally
        {
            if (state != 0)
            {
                int end = 0;
                turn(() => end = amql_image_flow_end(state, complete ? x : null));
                if (end != 0) throw new ImageException($"Device flow synchronization failed ({end}).");
            }
            if (Environment.GetEnvironmentVariable("AMQL_IMAGE_PROFILE") == "1")
                Console.Error.WriteLine($"image device flow: {(complete ? "resident" : $"fallback ({status})")}");
        }
        return true;
    }
}
