using System.Runtime.InteropServices;
using Amql.Vindex3;

namespace Amql.Inference;

// ── short reads at four bits ─────────────────────────────────────────────────
//
// A pass over a few rows spends its time reading the weights, not multiplying: 6.5 GB of BF16 for a 4B
// model takes a DGX Spark some 40 ms whatever the rows. A model that only reads prompts can hold its
// projections a second time as NVFP4 and run its short passes on those, with the inputs rounded to
// NVFP4 too. Caches and recurrent states are the same either way, so a sequence may go from one to the
// other: a long state at 16 bits, then a short question at 4.

public sealed partial class GpuEngine
{
    private LayerDevice[]? _fourBitLayers;
    private int _fourBitRows;

    /// <summary>Rows up to which a prompt pass runs on 4-bit copies of the projections; 0 when none does.</summary>
    public int FourBitReads => _fourBitLayers is null ? 0 : _fourBitRows;

    /// <summary>Passes that ran on them.</summary>
    public long FourBitReadPasses { get; private set; }

    /// <summary>Device bytes of the 4-bit copies.</summary>
    public long FourBitReadBytes { get; private set; }

    /// <summary>The 4-bit copies, where the plan asks for them, only reads prompts, and the device has the products.
    /// Projections stored in 8 bits or fewer are shared, not copied.</summary>
    private void BuildFourBitReads(WeightLoader weights)
    {
        if (_plan is not { ReadsOnly: true, FourBitReads: > 0 and var most } || _shard is not null ||
            _streams > 1 || _moePairs > 0 || !FourBitReadNative.Present)
        {
            return;
        }
        (int matrices, long bytes, var format) = (Fp4Matrices, Fp4Bytes, _stackFormat);
        _stackFormat = GpuWeightFormat.Nvfp4;
        try
        {
            var layers = new LayerDevice[_layers.Length];
            for (int i = 0; i < layers.Length; i++)
            {
                layers[i] = FourBitCopy(weights, _layers[i]);
            }
            if (Fp4Matrices == matrices)
            {
                return;   // nothing here is wider than 8 bits
            }
            _fourBitLayers = layers;
            _fourBitRows = most;
            FourBitReadBytes = Fp4Bytes - bytes;
        }
        finally
        {
            _stackFormat = format;
            // What these count decides how the 16-bit passes are launched.
            (Fp4Matrices, Fp4Bytes) = (matrices, bytes);
        }
    }

    private LayerDevice FourBitCopy(WeightLoader weights, LayerDevice from)
    {
        var to = from.WithMatrices();
        DeviceMatrix? One(DeviceMatrix? held, OperandRef operand) =>
            held is { Type: BF16 or F32 } && FourBitFits(held) ? Matrix(weights, operand, held.Rows, held.Cols, project: true) : held;
        DeviceMatrix? Many(DeviceMatrix? held, params (OperandRef, int)[] parts) =>
            held is { Type: BF16 or F32 } && FourBitFits(held) ? Concat(weights, held.Cols, parts) : held;
        if (from.Plan.Attention is { } attn)
        {
            to.Qkv = Many(from.Qkv, (attn.QProj, attn.QProjWidth), (attn.KProj, attn.KvDim), (attn.VProj, attn.KvDim));
            to.O = One(from.O, attn.OProj);
        }
        else if (from.Plan.LinearAttention is { } lin)
        {
            to.In = Many(from.In, (lin.InProjQkv, lin.ConvDim), (lin.InProjZ, lin.ValueDim),
                (lin.InProjB, lin.NumVHeads), (lin.InProjA, lin.NumVHeads));
            to.Out = One(from.Out, lin.OutProj);
        }
        if (from.Plan.Ffn?.Dense is { } dense)
        {
            to.Up = dense.IsGated ? Many(from.Up, (dense.Gate!, dense.IntermediateSize), (dense.Up, dense.IntermediateSize))
                : One(from.Up, dense.Up);
            to.Down = One(from.Down, dense.Down);
        }
        return to;
    }

    /// <summary>The 4-bit product takes whole blocks of 128 columns and 16 rows (w4a4_dense_takes). A matrix of another
    /// shape would be widened to 16 bits and kept so, no faster and more memory, and is left as it is. For tests,
    /// whose models are small: copy those too.</summary>
    internal static bool FourBitReadsAnyShape { get; set; }

    private static bool FourBitFits(DeviceMatrix m) => FourBitReadsAnyShape || (m.Cols % 128 == 0 && m.Rows % 16 == 0);

    /// <summary>Runs the pass it wraps on the 4-bit copies when it has few enough rows. Nothing else of the engine
    /// may run inside it.</summary>
    private FewRowsScope FewRows(int rows)
    {
        if (_fourBitLayers is null || rows > _fourBitRows || _exactPrefill)
        {
            return default;
        }
        var scope = new FewRowsScope(this, _layers, FourBitReadNative.amqe_dense_w4a4_rows(GemmFrom));
        _layers = _fourBitLayers;
        FourBitReadPasses++;
        return scope;
    }

    private readonly record struct FewRowsScope(GpuEngine? Engine, LayerDevice[] Layers, int Before) : IDisposable
    {
        public void Dispose()
        {
            if (Engine is not null)
            {
                Engine._layers = Layers;
                FourBitReadNative.amqe_dense_w4a4_rows(Before);
            }
        }
    }

    private static class FourBitReadNative
    {
        /// <summary>Whether the library has the call and the device the instruction.</summary>
        public static readonly bool Present = Has();

        private static bool Has()
        {
            try
            {
                return amqe_dense_w4a4_rows(0) >= 0;
            }
            catch (EntryPointNotFoundException)
            {
                return false;
            }
        }

        [DllImport("amql_cuda")] public static extern int amqe_dense_w4a4_rows(int rows);
    }
}
