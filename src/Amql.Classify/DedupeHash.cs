using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Amql.Classify;

/// <summary>A 128-bit hash as its two 64-bit halves, in the order MurmurHash3 writes them (<see cref="H1"/> first).</summary>
public readonly record struct Hash128(ulong H1, ulong H2)
{
    /// <summary>The 16 bytes as MurmurHash3 writes them (each half little-endian, <see cref="H1"/> first), in hex.</summary>
    public override string ToString()
    {
        Span<byte> b = stackalloc byte[16];
        BinaryPrimitives.WriteUInt64LittleEndian(b, H1);
        BinaryPrimitives.WriteUInt64LittleEndian(b[8..], H2);
        return Convert.ToHexStringLower(b);
    }
}

/// <summary>
/// The non-cryptographic hashes deduplication uses, written here so the library needs no package:
/// <see cref="Murmur3(ReadOnlySpan{byte}, uint)"/> (MurmurHash3 x64 128-bit, Austin Appleby's public-domain function, checked against
/// SMHasher's verification value), <see cref="Mix"/> (its 64-bit finaliser) and <see cref="Hash64"/> (a cheap hash of
/// a short span of characters, for shingles).
/// </summary>
public static class DedupeHash
{
    private const ulong C1 = 0x87c37b91114253d5UL;
    private const ulong C2 = 0x4cf5ad432745937fUL;

    /// <summary>MurmurHash3_x64_128 of the bytes with a 32-bit seed, exactly as the reference C++ computes it.</summary>
    public static Hash128 Murmur3(ReadOnlySpan<byte> data, uint seed = 0)
    {
        int length = data.Length;
        int blocks = length / 16;
        ulong h1 = seed, h2 = seed;
        for (int i = 0; i < blocks; i++)
        {
            ulong k1 = BinaryPrimitives.ReadUInt64LittleEndian(data.Slice(i * 16, 8));
            ulong k2 = BinaryPrimitives.ReadUInt64LittleEndian(data.Slice(i * 16 + 8, 8));
            k1 *= C1;
            k1 = BitOperations.RotateLeft(k1, 31);
            k1 *= C2;
            h1 ^= k1;
            h1 = BitOperations.RotateLeft(h1, 27);
            h1 += h2;
            h1 = h1 * 5 + 0x52dce729;
            k2 *= C2;
            k2 = BitOperations.RotateLeft(k2, 33);
            k2 *= C1;
            h2 ^= k2;
            h2 = BitOperations.RotateLeft(h2, 31);
            h2 += h1;
            h2 = h2 * 5 + 0x38495ab5;
        }
        var tail = data[(blocks * 16)..];
        int rest = tail.Length;
        if (rest > 8)
        {
            ulong k2 = 0;
            for (int j = rest - 1; j >= 8; j--)
            {
                k2 ^= (ulong)tail[j] << ((j - 8) * 8);
            }
            k2 *= C2;
            k2 = BitOperations.RotateLeft(k2, 33);
            k2 *= C1;
            h2 ^= k2;
        }
        if (rest > 0)
        {
            ulong k1 = 0;
            for (int j = Math.Min(rest, 8) - 1; j >= 0; j--)
            {
                k1 ^= (ulong)tail[j] << (j * 8);
            }
            k1 *= C1;
            k1 = BitOperations.RotateLeft(k1, 31);
            k1 *= C2;
            h1 ^= k1;
        }
        h1 ^= (ulong)length;
        h2 ^= (ulong)length;
        h1 += h2;
        h2 += h1;
        h1 = Mix(h1);
        h2 = Mix(h2);
        h1 += h2;
        h2 += h1;
        return new Hash128(h1, h2);
    }

    /// <summary>MurmurHash3 x64 128 of a text's UTF-16 code units (no encoding step: the text's own bytes).</summary>
    public static Hash128 Murmur3(ReadOnlySpan<char> text, uint seed = 0) => Murmur3(MemoryMarshal.AsBytes(text), seed);

    /// <summary>MurmurHash3's 64-bit finaliser (fmix64): every input bit affects every output bit.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ulong Mix(ulong k)
    {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdUL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53UL;
        k ^= k >> 33;
        return k;
    }

    /// <summary>A 64-bit hash of a short span of characters (a word or a few characters): FNV-1a over the code units,
    /// then <see cref="Mix"/>. Fast and well spread; not for long texts (use <see cref="Murmur3(ReadOnlySpan{char}, uint)"/>).</summary>
    public static ulong Hash64(ReadOnlySpan<char> text)
    {
        ulong h = 0xcbf29ce484222325UL;
        foreach (char c in text)
        {
            h ^= c;
            h *= 0x100000001b3UL;
        }
        return Mix(h ^ (ulong)text.Length);
    }

    /// <summary>The next value of a SplitMix64 sequence (for fixed pseudo-random constants).</summary>
    public static ulong SplitMix(ref ulong state)
    {
        ulong z = state += 0x9e3779b97f4a7c15UL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
        return z ^ (z >> 31);
    }
}
