using System.Runtime.InteropServices;
using Amql.Gguf;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The GGUF block decoders against ggml itself. With a llama.cpp build to
/// hand (AMQL_GGML), every decoder is compared bit for bit with ggml's own
/// <c>dequantize_row_*</c> on arbitrary block bytes. Without one, the same
/// bytes are decoded and hashed against values recorded while that comparison
/// passed, so a regression still shows.
/// </summary>
public class GgmlDequantTests
{
    /// <summary>Each decodable ggml type and the name of its reference
    /// decoder in ggml-quants.c.</summary>
    public static readonly (GgufType Type, string Native)[] Types =
    {
        (GgufType.Q4_0, "q4_0"), (GgufType.Q4_1, "q4_1"), (GgufType.Q5_0, "q5_0"), (GgufType.Q5_1, "q5_1"),
        (GgufType.Q8_0, "q8_0"), (GgufType.Q2_K, "q2_K"), (GgufType.Q3_K, "q3_K"), (GgufType.Q4_K, "q4_K"),
        (GgufType.Q5_K, "q5_K"), (GgufType.Q6_K, "q6_K"), (GgufType.IQ1_S, "iq1_s"), (GgufType.IQ1_M, "iq1_m"),
        (GgufType.IQ2_XXS, "iq2_xxs"), (GgufType.IQ2_XS, "iq2_xs"), (GgufType.IQ2_S, "iq2_s"),
        (GgufType.IQ3_XXS, "iq3_xxs"), (GgufType.IQ3_S, "iq3_s"), (GgufType.IQ4_NL, "iq4_nl"),
        (GgufType.IQ4_XS, "iq4_xs"), (GgufType.TQ1_0, "tq1_0"), (GgufType.TQ2_0, "tq2_0"),
        (GgufType.Mxfp4, "mxfp4"), (GgufType.Nvfp4, "nvfp4"), (GgufType.Q1_0, "q1_0"), (GgufType.Q2_0, "q2_0"),
        (GgufType.F8_E4M3, "f8_e4m3"),
    };

    private const int Elements = 256 * 48;

    /// <summary>Arbitrary block bytes from a fixed generator. Every index,
    /// sign and scale field takes many values, which exercises more of a
    /// decoder than real quantised weights would.</summary>
    private static byte[] BlockBytes(GgufType type)
    {
        var bytes = new byte[GgufTypeSizing.DataBytes(type, (long)Elements)];
        ulong state = 0x9E3779B97F4A7C15UL ^ (ulong)type;
        for (int i = 0; i < bytes.Length; i++)
        {
            state = state * 6364136223846793005UL + 1442695040888963407UL;
            bytes[i] = (byte)(state >> 56);
        }
        return bytes;
    }

    /// <summary>FNV-1a over the float bit patterns, with every NaN folded to
    /// one pattern: a random FP16 scale can be NaN or infinite, and which NaN
    /// comes out is not part of the format.</summary>
    private static ulong Hash(float[] values)
    {
        ulong hash = 14695981039346656037UL;
        foreach (float v in values)
        {
            uint bits = float.IsNaN(v) ? 0x7FC00000u : BitConverter.SingleToUInt32Bits(v);
            for (int k = 0; k < 4; k++)
            {
                hash = (hash ^ (byte)(bits >> (8 * k))) * 1099511628211UL;
            }
        }
        return hash;
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void DequantizeRow(byte[] blocks, [Out] float[] values, long count);

    [Fact]
    public void Every_Decoder_Matches_Ggml_Bit_For_Bit()
    {
        // Needs a llama.cpp ggml-base library (AMQL_GGML); skipped without one.
        if (Environment.GetEnvironmentVariable("AMQL_GGML") is not { Length: > 0 } hint)
        {
            return;
        }
        string path = File.Exists(hint)
            ? hint
            : new[] { "ggml-base.dll", "libggml-base.so", "libggml-base.dylib" }
                .Select(n => Path.Combine(hint, n)).First(File.Exists);
        nint library = NativeLibrary.Load(Path.GetFullPath(path));

        var failures = new List<string>();
        foreach (var (type, native) in Types)
        {
            if (!NativeLibrary.TryGetExport(library, "dequantize_row_" + native, out nint export))
            {
                failures.Add($"{type}: ggml exports no dequantize_row_{native}");
                continue;
            }
            var reference = Marshal.GetDelegateForFunctionPointer<DequantizeRow>(export);
            byte[] packed = BlockBytes(type);
            var expected = new float[Elements];
            reference(packed, expected, Elements);

            float[] actual = GgmlDequant.Dequant(type, packed, Elements);

            for (int i = 0; i < Elements; i++)
            {
                bool same = float.IsNaN(expected[i])
                    ? float.IsNaN(actual[i])
                    : BitConverter.SingleToUInt32Bits(expected[i]) == BitConverter.SingleToUInt32Bits(actual[i]);
                if (!same)
                {
                    failures.Add($"{type}: element {i} is {actual[i]:R}, ggml gives {expected[i]:R}");
                    break;
                }
            }
        }
        Assert.Empty(failures);
    }

    [Theory]
    [MemberData(nameof(Recorded))]
    public void Decoder_Output_Is_Unchanged(GgufType type, ulong hash)
    {
        Assert.Equal(hash, Hash(GgmlDequant.Dequant(type, BlockBytes(type), Elements)));
    }

    /// <summary>Hashes recorded with <see cref="Every_Decoder_Matches_Ggml_Bit_For_Bit"/>
    /// passing against llama.cpp a91eab6.</summary>
    public static TheoryData<GgufType, ulong> Recorded() => new()
    {
        { GgufType.Q4_0, 0x077356040C306ADDUL },
        { GgufType.Q4_1, 0x2C4A5BAF1414F4CCUL },
        { GgufType.Q5_0, 0x55D4ED72B4BB4657UL },
        { GgufType.Q5_1, 0x1CDD07BC5C40EDCFUL },
        { GgufType.Q8_0, 0xBA91D16560B8EB5EUL },
        { GgufType.Q2_K, 0xBB6A141A765E8EEBUL },
        { GgufType.Q3_K, 0x0C7BC3C416248066UL },
        { GgufType.Q4_K, 0x70580DF94B84FF93UL },
        { GgufType.Q5_K, 0x98336B24C23F9577UL },
        { GgufType.Q6_K, 0x2F90CE2C2DC863F6UL },
        { GgufType.IQ1_S, 0xEAB7159642156B25UL },
        { GgufType.IQ1_M, 0xF3080F4882BA9DD6UL },
        { GgufType.IQ2_XXS, 0xA0FCC0DBA41CC6A8UL },
        { GgufType.IQ2_XS, 0xA8A95113BEAD3BAAUL },
        { GgufType.IQ2_S, 0x04E4199C8EEA881DUL },
        { GgufType.IQ3_XXS, 0x390E51B85CB0F0BEUL },
        { GgufType.IQ3_S, 0x204C130AB53F22ADUL },
        { GgufType.IQ4_NL, 0xAEB8A732157AC7F0UL },
        { GgufType.IQ4_XS, 0x89B58E2F351D7A41UL },
        { GgufType.TQ1_0, 0x38353CA25720663BUL },
        { GgufType.TQ2_0, 0x0A7AB0F25CF2610BUL },
        { GgufType.Mxfp4, 0xBFE925DDCFE13F7BUL },
        { GgufType.Nvfp4, 0xE5D179A6A3F62BB4UL },
        { GgufType.Q1_0, 0xC58EF511BE789025UL },
        { GgufType.Q2_0, 0x526A99D61ACE9982UL },
        { GgufType.F8_E4M3, 0xB6D2E73F5234B532UL },
    };

    [Theory]
    [InlineData(GgufType.F64, 8)]
    [InlineData(GgufType.I8, 1)]
    [InlineData(GgufType.I16, 2)]
    [InlineData(GgufType.I32, 4)]
    [InlineData(GgufType.I64, 8)]
    public void Plain_Types_Convert_Each_Value(GgufType type, int size)
    {
        long[] source = { 0, 1, -1, 100, -100, 127, -128, 5 };
        var packed = new byte[source.Length * size];
        for (int i = 0; i < source.Length; i++)
        {
            var slot = packed.AsSpan(i * size, size);
            switch (type)
            {
                case GgufType.F64: BitConverter.TryWriteBytes(slot, source[i] * 0.5); break;
                case GgufType.I8: slot[0] = unchecked((byte)(sbyte)source[i]); break;
                case GgufType.I16: BitConverter.TryWriteBytes(slot, (short)(source[i] * 200)); break;
                case GgufType.I32: BitConverter.TryWriteBytes(slot, (int)(source[i] * 70000)); break;
                default: BitConverter.TryWriteBytes(slot, source[i] * 70000); break;
            }
        }
        Assert.Equal(size, GgufTypeSizing.ElementSize(type));

        float[] actual = GgmlDequant.Dequant(type, packed, source.Length);

        float factor = type switch { GgufType.F64 => 0.5f, GgufType.I8 => 1f, GgufType.I16 => 200f, _ => 70000f };
        Assert.Equal(source.Select(v => v * factor).ToArray(), actual);
    }

    [Theory]
    [InlineData(GgufType.Ptq1_0)]
    [InlineData(GgufType.Pq2_0)]
    public void Bonsai_Ternary_Decodes_What_The_Encoder_Wrote(GgufType type)
    {
        const int rows = 4, cols = 1024;
        var rng = new Random(11);
        var values = new float[rows * cols];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = (float)(rng.NextDouble() + rng.NextDouble() + rng.NextDouble() - 1.5);
        }

        float[] decoded = GgmlDequant.Dequant(type, GgmlQuant.Encode(type, values, cols), values.Length, cols);

        // Ternary is lossy: on bell-shaped weights it keeps a bit over half
        // the energy. A wrong byte order or a missing rotation leaves none.
        double error = 0, energy = 0;
        for (int i = 0; i < values.Length; i++)
        {
            error += (values[i] - decoded[i]) * (double)(values[i] - decoded[i]);
            energy += values[i] * (double)values[i];
        }
        Assert.InRange(Math.Sqrt(error / energy), 0.0, 0.6);
    }

    [Fact]
    public void Block_Types_Refuse_Ragged_Or_Short_Tensors()
    {
        Assert.Throws<GgufException>(() => GgmlDequant.Dequant(GgufType.Q6_K, new byte[210], 200));
        Assert.Throws<GgufException>(() => GgmlDequant.Dequant(GgufType.Q6_K, new byte[209], 256));
    }

    /// <summary>Prints the table for <see cref="Recorded"/>; run it only
    /// with the bit-for-bit test passing.</summary>
    internal static string RecordedTable() => string.Join("\n", Types.Select(t =>
        $"        {{ GgufType.{t.Type}, 0x{Hash(GgmlDequant.Dequant(t.Type, BlockBytes(t.Type), Elements)):X16}UL }},"));
}
