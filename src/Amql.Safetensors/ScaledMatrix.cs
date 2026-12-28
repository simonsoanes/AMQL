namespace Amql.Safetensors;

/// <summary>
/// A 2-D weight stored as low-precision elements times block scales: the
/// layouts quantised checkpoints ship (NVIDIA ModelOpt, DeepSeek/Qwen FP8,
/// OCP MX). The value of element (r, c) is
/// <c>element(r, c) × scale[r / BlockRows, c / BlockCols] × Global</c>.
/// <list type="bullet">
///   <item>NVFP4: FP4 E2M1 elements, an E4M3 scale per 16 columns, and an F32
///   tensor scale (<c>weight_scale_2</c>).</item>
///   <item>MXFP4: FP4 elements and an E8M0 scale per 32 columns.</item>
///   <item>MXFP8: E4M3 elements and an E8M0 scale per 32 columns.</item>
///   <item>FP8 block scales: E4M3 elements and a scale per 128×128 block
///   (<c>weight_scale_inv</c>, which despite the name multiplies).</item>
///   <item>FP8 per tensor: E4M3 elements and one scale.</item>
/// </list>
/// The elements stay as stored (FP4 two to a byte, low nibble first), so a
/// matrix held this way costs what the checkpoint does. Scales are kept
/// decoded, which for NVFP4 adds a quarter of a byte per element.
/// </summary>
public sealed class ScaledMatrix
{
    public ScaledMatrix(Dtype element, byte[] elements, int rows, int cols,
        float[] scales, int scaleRows, int scaleCols, float global)
    {
        if (element is not (Dtype.FP4 or Dtype.F8_E4M3 or Dtype.F8_E5M2 or Dtype.I8))
        {
            throw new SafetensorsException($"{element.Label()} is not a scaled element type");
        }
        if (element == Dtype.FP4 && cols % 2 != 0)
        {
            throw new SafetensorsException($"FP4 rows must hold an even number of elements, not {cols}");
        }
        long expected = element == Dtype.FP4 ? (long)rows * cols / 2 : (long)rows * cols;
        if (elements.LongLength != expected)
        {
            throw new SafetensorsException(
                $"{element.Label()} [{rows}, {cols}] needs {expected} bytes, the payload holds {elements.LongLength}");
        }
        if (scaleRows <= 0 || scaleCols <= 0 || scales.LongLength != (long)scaleRows * scaleCols)
        {
            throw new SafetensorsException($"scale grid [{scaleRows}, {scaleCols}] does not match {scales.LongLength} scales");
        }
        BlockRows = (rows + scaleRows - 1) / scaleRows;
        BlockCols = (cols + scaleCols - 1) / scaleCols;
        if ((rows + BlockRows - 1) / BlockRows != scaleRows || (cols + BlockCols - 1) / BlockCols != scaleCols)
        {
            throw new SafetensorsException(
                $"a [{scaleRows}, {scaleCols}] scale grid does not tile a [{rows}, {cols}] matrix in equal blocks");
        }
        Element = element;
        Elements = elements;
        Rows = rows;
        Cols = cols;
        Scales = scales;
        ScaleRows = scaleRows;
        ScaleCols = scaleCols;
        Global = global;
    }

    public Dtype Element { get; }
    public byte[] Elements { get; }
    public int Rows { get; }
    public int Cols { get; }
    public float[] Scales { get; }
    public int ScaleRows { get; }
    public int ScaleCols { get; }
    public int BlockRows { get; }
    public int BlockCols { get; }
    public float Global { get; }

    /// <summary>NVFP4 exactly: FP4 elements, one scale per 16 columns of a row,
    /// each an E4M3 value. Only these go to the GPU as packs.</summary>
    public bool IsNvfp4 => _isNvfp4 ??=
        Element == Dtype.FP4 && BlockRows == 1 && BlockCols == Nvfp4.BlockElements && ScaleCols * Nvfp4.BlockElements == Cols &&
        Scales.All(s => BitPattern.DecodeF8E4M3(BitPattern.EncodeF8E4M3(s)) == s);

    private bool? _isNvfp4;

    /// <summary>MXFP8 exactly: E4M3 elements, one power-of-two scale per 32
    /// columns of a row, no tensor scale. These go to the GPU as stored.</summary>
    public bool IsMxfp8 => _isMxfp8 ??=
        Element == Dtype.F8_E4M3 && BlockRows == 1 && BlockCols == Mxfp8.BlockElements &&
        ScaleCols * Mxfp8.BlockElements == Cols && Global == 1f &&
        Scales.All(s => s > 0 && BitPattern.DecodeF8E8M0(BitPattern.EncodeF8E8M0(s)) == s);

    private bool? _isMxfp8;

    /// <summary>int8 rows: an integer an element, one scale a row, no tensor scale. These
    /// go to the GPU as stored, the scales as each output row's.</summary>
    public bool IsInt8Rows => Element == Dtype.I8 && BlockRows == 1 && ScaleCols == 1 && ScaleRows == Rows && Global == 1f;

    /// <summary>MXFP8 block scales as E8M0 exponent bytes (exact: they are powers of two).</summary>
    public byte[] Mxfp8ScaleBytes()
    {
        var bytes = new byte[Scales.Length];
        for (int i = 0; i < bytes.Length; i++)
        {
            bytes[i] = BitPattern.EncodeF8E8M0(Scales[i]);
        }
        return bytes;
    }

    /// <summary>Bytes held: elements plus decoded scales.</summary>
    public long Bytes => Elements.LongLength + Scales.LongLength * 4;

    private static readonly float[] Fp4Table = Enumerable.Range(0, 16).Select(i => BitPattern.DecodeFp4((byte)i)).ToArray();
    private static readonly float[] E4M3Table = Enumerable.Range(0, 256).Select(i => BitPattern.DecodeF8E4M3((byte)i)).ToArray();
    private static readonly float[] E5M2Table = Enumerable.Range(0, 256).Select(i => BitPattern.DecodeF8E5M2((byte)i)).ToArray();

    /// <summary>Row <paramref name="row"/> as f32. Each value is computed as
    /// <c>(element × scale) × Global</c> in f32, the one definition every
    /// reader of a scaled tensor shares (see <see cref="DequantRowOf"/>).</summary>
    public void DequantRow(int row, Span<float> target)
    {
        long rowBytes = Element == Dtype.FP4 ? Cols / 2 : Cols;
        DequantRowOf(Element, Elements.AsSpan((int)(row * rowBytes), (int)rowBytes), Cols,
            Scales.AsSpan(row / BlockRows * ScaleCols, ScaleCols), BlockCols, Global, target);
    }

    /// <summary>
    /// Decodes one stored row: <paramref name="elements"/> are its bytes,
    /// <paramref name="scaleRow"/> the scales of its row block. Shared by the
    /// held matrix and by readers that take a few rows of a table straight
    /// from storage, so both produce the same values.
    /// </summary>
    public static void DequantRowOf(Dtype element, ReadOnlySpan<byte> elements, int cols,
        ReadOnlySpan<float> scaleRow, int blockCols, float global, Span<float> target)
    {
        if (target.Length < cols)
        {
            throw new ArgumentException($"row of {cols} values needs a larger target");
        }
        int blocks = (cols + blockCols - 1) / blockCols;
        for (int block = 0; block < blocks; block++)
        {
            float scale = scaleRow[block];
            int first = block * blockCols;
            int last = Math.Min(cols, first + blockCols);
            switch (element)
            {
                case Dtype.FP4:
                    for (int c = first; c < last; c++)
                    {
                        byte b = elements[c / 2];
                        int nibble = (c & 1) == 0 ? b & 0x0F : b >> 4;
                        target[c] = Fp4Table[nibble] * scale * global;
                    }
                    break;
                case Dtype.F8_E4M3:
                    for (int c = first; c < last; c++)
                    {
                        target[c] = E4M3Table[elements[c]] * scale * global;
                    }
                    break;
                case Dtype.F8_E5M2:
                    for (int c = first; c < last; c++)
                    {
                        target[c] = E5M2Table[elements[c]] * scale * global;
                    }
                    break;
                default:
                    for (int c = first; c < last; c++)
                    {
                        target[c] = (sbyte)elements[c] * scale * global;
                    }
                    break;
            }
        }
    }

    /// <summary>Rows <c>[first, first + count)</c> as f32 into <paramref name="target"/>,
    /// several rows per core.</summary>
    public void DequantRows(int first, int count, float[] target)
    {
        if (target.LongLength < (long)count * Cols)
        {
            throw new ArgumentException($"{count} rows of {Cols} need a larger target");
        }
        const int RowsPerTask = 16;
        int tasks = (count + RowsPerTask - 1) / RowsPerTask;
        Parallel.For(0, tasks, t =>
        {
            int end = Math.Min(count, (t + 1) * RowsPerTask);
            for (int r = t * RowsPerTask; r < end; r++)
            {
                DequantRow(first + r, target.AsSpan(r * Cols, Cols));
            }
        });
    }

    /// <summary>The whole matrix as f32.</summary>
    public float[] Dequant()
    {
        var values = GC.AllocateUninitializedArray<float>(checked(Rows * Cols));
        DequantRows(0, Rows, values);
        return values;
    }

    /// <summary>NVFP4 block scales re-encoded as E4M3 bytes (exact: they were
    /// E4M3 to begin with), the form the GPU kernel reads.</summary>
    public byte[] Nvfp4ScaleBytes()
    {
        var bytes = new byte[Scales.Length];
        for (int i = 0; i < bytes.Length; i++)
        {
            bytes[i] = BitPattern.EncodeF8E4M3(Scales[i]);
        }
        return bytes;
    }
}

/// <summary>
/// The NVFP4 weight codec, as NVIDIA ModelOpt writes it: FP4 E2M1 elements
/// two to a byte (the even column in the low nibble), one E4M3 scale per 16
/// columns, and an F32 tensor scale chosen so the largest block scale lands
/// at E4M3's top (448). Used to put a BF16 or F32 weight on the GPU at four
/// bits (<c>--gpu-format nvfp4</c>) and to build test checkpoints;
/// a checkpoint that is already NVFP4 is read as it is.
/// </summary>
public static class Nvfp4
{
    public const int BlockElements = 16;

    /// <summary>Quantises a row-major [rows × cols] matrix (cols a multiple of 16).</summary>
    public static ScaledMatrix Quantize(ReadOnlySpan<float> values, int rows, int cols)
    {
        if (cols % BlockElements != 0)
        {
            throw new SafetensorsException($"NVFP4 needs a multiple of {BlockElements} columns, not {cols}");
        }
        if (values.Length != (long)rows * cols)
        {
            throw new SafetensorsException($"NVFP4 quantize: {values.Length} values for [{rows}, {cols}]");
        }
        float amax = 0f;
        foreach (var v in values)
        {
            amax = MathF.Max(amax, MathF.Abs(v));
        }
        float global = amax > 0 ? amax / (BitPattern.Fp4MaxValue * 448f) : 1f;
        int blocksPerRow = cols / BlockElements;
        var scales = new float[(long)rows * blocksPerRow];
        var packed = new byte[(long)rows * cols / 2];
        QuantizeRows(values, 0, rows, cols, global, scales, packed);
        return new ScaledMatrix(Dtype.FP4, packed, rows, cols, scales, rows, blocksPerRow, global);
    }

    /// <summary><see cref="Quantize"/> on several threads: the same matrix, bit for bit.</summary>
    public static ScaledMatrix QuantizeParallel(float[] values, int rows, int cols, ParallelOptions options)
    {
        const int part = 64;   // rows
        if (rows <= part || cols % BlockElements != 0 || values.LongLength != (long)rows * cols)
        {
            return Quantize(values, rows, cols);
        }
        int parts = (rows + part - 1) / part;
        var most = new float[parts];
        Parallel.For(0, parts, options, p =>
        {
            float peak = 0f;
            foreach (float v in values.AsSpan(p * part * cols, (Math.Min(rows, (p + 1) * part) - p * part) * cols))
            {
                peak = MathF.Max(peak, MathF.Abs(v));
            }
            most[p] = peak;
        });
        float amax = 0f;
        foreach (float v in most)
        {
            amax = MathF.Max(amax, v);
        }
        float global = amax > 0 ? amax / (BitPattern.Fp4MaxValue * 448f) : 1f;
        int blocksPerRow = cols / BlockElements;
        var scales = new float[(long)rows * blocksPerRow];
        var packed = new byte[(long)rows * cols / 2];
        Parallel.For(0, parts, options, p => QuantizeRows(values, p * part, Math.Min(rows, (p + 1) * part), cols, global, scales, packed));
        return new ScaledMatrix(Dtype.FP4, packed, rows, cols, scales, rows, blocksPerRow, global);
    }

    private static void QuantizeRows(ReadOnlySpan<float> values, int from, int to, int cols, float global, float[] scales, byte[] packed)
    {
        int blocksPerRow = cols / BlockElements;
        for (int r = from; r < to; r++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int first = r * cols + b * BlockElements;
                float blockMax = 0f;
                for (int i = 0; i < BlockElements; i++)
                {
                    blockMax = MathF.Max(blockMax, MathF.Abs(values[first + i]));
                }
                float scale = BitPattern.DecodeF8E4M3(BitPattern.EncodeF8E4M3(blockMax / BitPattern.Fp4MaxValue / global));
                scales[r * blocksPerRow + b] = scale;
                float step = scale * global;
                for (int i = 0; i < BlockElements; i += 2)
                {
                    byte lo = step > 0 ? BitPattern.EncodeFp4(values[first + i] / step) : (byte)0;
                    byte hi = step > 0 ? BitPattern.EncodeFp4(values[first + i + 1] / step) : (byte)0;
                    packed[first / 2 + i / 2] = (byte)(lo | (hi << 4));
                }
            }
        }
    }

    /// <summary>The FP4 magnitude nearest <paramref name="a"/> (≥ 0, in steps), ties to the smaller one, as
    /// <see cref="BitPattern.EncodeFp4"/> chooses: the grid's midpoints as thresholds. Past 6 it is 6.
    /// The CUDA training kernel <c>k_nvfp4_round</c> uses the same thresholds.</summary>
    public static float NearestMagnitude(float a) =>
        a <= 0.25f ? 0f : a <= 0.75f ? 0.5f : a <= 1.25f ? 1f : a <= 1.75f ? 1.5f :
        a <= 2.5f ? 2f : a <= 3.5f ? 3f : a <= 5f ? 4f : 6f;

    /// <summary>
    /// NVFP4-aware training's rounding, on the host: each <paramref name="master"/> value is clamped to its
    /// block's range (±6 × scale × global, blocks of 16 consecutive values) in place, and
    /// <paramref name="value"/> is set to the nearest FP4 code times that block's scale, decoded as
    /// <see cref="ScaledMatrix.DequantRowOf"/> decodes it: <c>(code × scale) × global</c>. The scales stay
    /// as the container stores them, so the values are exactly what writing the codes back gives.
    /// </summary>
    public static void RoundMaster(Span<float> master, ReadOnlySpan<float> scales, float global, Span<float> value)
    {
        if (master.Length != value.Length || master.Length != scales.Length * BlockElements)
        {
            throw new SafetensorsException($"NVFP4 round: {master.Length} values, {value.Length} outputs, {scales.Length} block scales");
        }
        for (int i = 0; i < master.Length; i++)
        {
            float scale = scales[i / BlockElements];
            float step = scale * global;
            float top = BitPattern.Fp4MaxValue * scale * global; // the largest code decoded, in the decoder's order
            float x = Math.Clamp(master[i], -top, top);
            master[i] = x;
            float y = step > 0 ? NearestMagnitude(MathF.Abs(x) / step) * scale * global : 0f;
            value[i] = MathF.CopySign(y, x); // −0 stays −0, as code 8 decodes
        }
    }

    /// <summary>What <see cref="AddInPlace"/> did to one matrix: the squared size of the
    /// delta asked for, of what rounding missed of it, and of the weight; how many codes
    /// changed, how many blocks took a larger scale, and how many sums were clamped.</summary>
    public readonly record struct AddResult(double Wanted, double Missed, double Weight, long Changed, long Rescaled, long Clamped);

    /// <summary>
    /// Adds <paramref name="delta"/> (row-major, one value per element) to a stored NVFP4
    /// matrix in place, keeping its layout and its tensor scale. Each sum is rounded to
    /// the nearest FP4 code of its block. A block keeps its E4M3 scale unless the
    /// smallest scale that holds every sum of the block rounds them with less error, in
    /// which case it takes that one (448 at most; beyond it sums clamp). Where a block
    /// keeps its scale, an element whose delta is zero keeps its code, so a sparse delta
    /// leaves the rest of the matrix exactly as it was. Values are decoded as
    /// <see cref="ScaledMatrix.DequantRowOf"/> decodes them, the form training saw.
    /// </summary>
    public static AddResult AddInPlace(Span<byte> elements, Span<byte> scales, float global, int rows, int cols, ReadOnlySpan<float> delta)
    {
        if (cols % BlockElements != 0 || elements.Length != (long)rows * cols / 2 || scales.Length != (long)rows * cols / BlockElements ||
            delta.Length != (long)rows * cols)
        {
            throw new SafetensorsException(
                $"NVFP4 add: [{rows}, {cols}] does not match {elements.Length} element bytes, {scales.Length} scales and {delta.Length} deltas");
        }
        if (!(global > 0) || float.IsInfinity(global))
        {
            throw new SafetensorsException($"NVFP4 add: the tensor scale is {global}");
        }
        double wanted = 0, missed = 0, weight = 0;
        long changed = 0, rescaled = 0, clamped = 0;
        Span<float> w = stackalloc float[BlockElements], sum = stackalloc float[BlockElements];
        Span<byte> keep = stackalloc byte[BlockElements], raised = stackalloc byte[BlockElements];
        int blocks = rows * (cols / BlockElements);
        for (int block = 0; block < blocks; block++)
        {
            int first = block * BlockElements;
            float scale = BitPattern.DecodeF8E4M3(scales[block]);
            bool any = false;
            float peak = 0f;
            for (int i = 0; i < BlockElements; i++)
            {
                byte b = elements[(first + i) / 2];
                int nibble = ((first + i) & 1) == 0 ? b & 0x0F : b >> 4;
                w[i] = BitPattern.DecodeFp4((byte)nibble) * scale * global;
                float d = delta[first + i];
                any |= d != 0;
                sum[i] = w[i] + d;
                peak = MathF.Max(peak, MathF.Abs(sum[i]));
                weight += (double)w[i] * w[i];
                wanted += (double)d * d;
            }
            if (!any)
            {
                continue;
            }
            // Rounded under the block's own scale: untouched elements keep their codes.
            double keepError = Round(sum, delta.Slice(first, BlockElements), elements, first, scale * global, keep, keepUntouched: true);
            byte chosenScale = scales[block];
            var codes = keep;
            float chosen = scale, step = scale * global;
            if (peak > BitPattern.Fp4MaxValue * scale * global) // the largest code decoded, in the decoder's order
            {
                byte code = BitPattern.EncodeF8E4M3(peak / BitPattern.Fp4MaxValue / global);
                while (code < 0x7E && BitPattern.DecodeF8E4M3(code) * global * BitPattern.Fp4MaxValue < peak)
                {
                    code++;
                }
                float larger = BitPattern.DecodeF8E4M3(code);
                if (larger > scale &&
                    Round(sum, delta.Slice(first, BlockElements), elements, first, larger * global, raised, keepUntouched: false) < keepError)
                {
                    chosenScale = code;
                    codes = raised;
                    chosen = larger;
                    step = larger * global;
                    rescaled++;
                }
            }
            scales[block] = chosenScale;
            for (int i = 0; i < BlockElements; i++)
            {
                int at = first + i;
                ref byte b = ref elements[at / 2];
                int old = (at & 1) == 0 ? b & 0x0F : b >> 4;
                changed += codes[i] != old ? 1 : 0;
                b = (at & 1) == 0 ? (byte)((b & 0xF0) | codes[i]) : (byte)((b & 0x0F) | (codes[i] << 4));
                float got = BitPattern.DecodeFp4(codes[i]) * chosen * global - w[i];
                double miss = got - delta[at];
                missed += miss * miss;
                clamped += MathF.Abs(sum[i]) > BitPattern.Fp4MaxValue * chosen * global ? 1 : 0;
            }
        }
        return new AddResult(wanted, missed, weight, changed, rescaled, clamped);

        static double Round(ReadOnlySpan<float> sum, ReadOnlySpan<float> delta, ReadOnlySpan<byte> elements, int first, float step,
            Span<byte> codes, bool keepUntouched)
        {
            double error = 0;
            for (int i = 0; i < BlockElements; i++)
            {
                if (keepUntouched && delta[i] == 0)
                {
                    byte b = elements[(first + i) / 2];
                    codes[i] = (byte)(((first + i) & 1) == 0 ? b & 0x0F : b >> 4);
                    continue; // exactly the stored value: no error
                }
                codes[i] = step > 0 ? BitPattern.EncodeFp4(sum[i] / step) : (byte)0;
                double e = BitPattern.DecodeFp4(codes[i]) * step - sum[i];
                error += e * e;
            }
            return error;
        }
    }
}

/// <summary>
/// The int8-row weight codec: each row's scale is its peak / 127, and each
/// element is rounded to the nearest integer step (ties to even), clamped to
/// ±127. A byte an element and an f32 scale a row.
/// </summary>
public static class Int8Rows
{
    public static (byte[] Codes, float[] RowScale) Quantize(ReadOnlySpan<float> values, int rows, int cols)
    {
        if (values.Length != (long)rows * cols)
        {
            throw new SafetensorsException($"int8 rows need [{rows}, {cols}] values, got {values.Length}");
        }
        var codes = new byte[(long)rows * cols];
        var scales = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            var row = values.Slice(r * cols, cols);
            float peak = 0f;
            foreach (float v in row)
            {
                peak = MathF.Max(peak, MathF.Abs(v));
            }
            float scale = peak / 127f;
            scales[r] = scale;
            for (int c = 0; c < cols; c++)
            {
                float q = scale > 0f ? MathF.Round(row[c] / scale, MidpointRounding.ToEven) : 0f;
                codes[(long)r * cols + c] = (byte)(sbyte)Math.Clamp(q, -127f, 127f);
            }
        }
        return (codes, scales);
    }
}

/// <summary>
/// The MXFP8 weight codec (OCP MX, as ModelOpt writes it): E4M3 elements and
/// one E8M0 scale per 32 columns, the smallest power of two that keeps the
/// block's peak within E4M3's 448. Used to build test weights; a checkpoint
/// that is already MXFP8 is read as it is.
/// </summary>
public static class Mxfp8
{
    public const int BlockElements = 32;

    public static ScaledMatrix Quantize(ReadOnlySpan<float> values, int rows, int cols)
    {
        if (cols % BlockElements != 0 || values.Length != (long)rows * cols)
        {
            throw new SafetensorsException($"MXFP8 needs [{rows}, {cols}] with a multiple of {BlockElements} columns");
        }
        int blocksPerRow = cols / BlockElements;
        var scales = new float[(long)rows * blocksPerRow];
        var elements = new byte[(long)rows * cols];
        for (int r = 0; r < rows; r++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int first = r * cols + b * BlockElements;
                float peak = 0f;
                for (int i = 0; i < BlockElements; i++)
                {
                    peak = MathF.Max(peak, MathF.Abs(values[first + i]));
                }
                float scale = peak > 0 ? MathF.Pow(2f, MathF.Ceiling(MathF.Log2(peak / 448f))) : 1f;
                scales[r * blocksPerRow + b] = scale;
                for (int i = 0; i < BlockElements; i++)
                {
                    elements[first + i] = BitPattern.EncodeF8E4M3(values[first + i] / scale);
                }
            }
        }
        return new ScaledMatrix(Dtype.F8_E4M3, elements, rows, cols, scales, rows, blocksPerRow, 1f);
    }
}
