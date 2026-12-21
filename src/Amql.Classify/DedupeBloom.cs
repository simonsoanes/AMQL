using System.Runtime.InteropServices;

namespace Amql.Classify;

/// <summary>
/// A blocked Bloom filter over 128-bit keys: "not seen" is certain; "maybe seen" is wrong about 1% of the time at its
/// design load. Each key sets <see cref="Hashes"/> bits inside one 512-bit block (one cache line), so a test costs one
/// memory read. Sized from a number of bytes, for <see cref="DesignKeys"/> keys at about ten bits a key; past that it
/// still never says "not seen" of a key it holds, it only says "maybe" more often (see
/// <see cref="ExpectedFalsePositiveRate"/>), which costs lookups, not wrong answers.
/// <para>Kept in memory; <see cref="Save"/> writes the 64 KiB chunks changed since the last save to its file and syncs
/// it. Bits set after the last save and lost in a crash belong to rows read after it, which a resume reads again.</para>
/// </summary>
public sealed class DedupeBloom
{
    public const int Hashes = 7;
    private const int BlockWords = 8;               // 512 bits
    private const int ChunkWords = 8192;            // 64 KiB

    private readonly ulong[] _words;
    private readonly ulong _blocks;
    private readonly bool[] _dirty;

    /// <summary>A filter of about <paramref name="bytes"/> bytes (at least one block).</summary>
    public DedupeBloom(long bytes)
    {
        _blocks = (ulong)Math.Max(1, bytes / (BlockWords * 8));
        _words = new ulong[_blocks * BlockWords];
        _dirty = new bool[(_words.Length + ChunkWords - 1) / ChunkWords];
    }

    private DedupeBloom(ulong[] words)
    {
        _words = words;
        _blocks = (ulong)(words.Length / BlockWords);
        _dirty = new bool[(_words.Length + ChunkWords - 1) / ChunkWords];
    }

    public long Bytes => _words.LongLength * 8;
    public long Bits => _words.LongLength * 64;

    /// <summary>The keys it is sized for: about ten bits a key, 1% false positives.</summary>
    public long DesignKeys => Bits / 10;

    /// <summary>Keys added (repeats counted).</summary>
    public long Count { get; private set; }

    public bool MayContain(Hash128 key)
    {
        ulong block = Block(key.H1);
        ulong bits = key.H2;
        for (int i = 0; i < Hashes; i++)
        {
            int bit = (int)(bits & 511);
            bits >>= 9;
            if ((_words[block + (ulong)(bit >> 6)] & (1UL << (bit & 63))) == 0)
            {
                return false;
            }
        }
        return true;
    }

    public void Add(Hash128 key)
    {
        ulong block = Block(key.H1);
        ulong bits = key.H2;
        for (int i = 0; i < Hashes; i++)
        {
            int bit = (int)(bits & 511);
            bits >>= 9;
            ulong w = block + (ulong)(bit >> 6);
            _words[w] |= 1UL << (bit & 63);
        }
        _dirty[block / ChunkWords] = true;
        Count++;
    }

    private ulong Block(ulong h) => Math.BigMul(h, _blocks, out _) * BlockWords;

    /// <summary>
    /// The chance that a key never added tests as "maybe", with <paramref name="keys"/> keys added: over the blocks'
    /// loads (Poisson with mean keys/blocks), the chance that all seven of its bits in its block are set.
    /// </summary>
    public double ExpectedFalsePositiveRate(long keys)
    {
        double mean = keys / (double)_blocks;
        double total = 0, p = Math.Exp(-mean);
        for (int load = 0; load < 10_000; load++)
        {
            if (load > 0)
            {
                p *= mean / load;
            }
            double set = 1 - Math.Pow(1 - 1.0 / 512, Hashes * (double)load);
            total += p * Math.Pow(set, Hashes);
            if (load > mean && p < 1e-12)
            {
                break;
            }
        }
        return total;
    }

    /// <summary>Reads a filter saved by <see cref="Save"/>.</summary>
    public static DedupeBloom Load(string path, long count)
    {
        using var handle = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        var words = new ulong[RandomAccess.GetLength(handle) / 8];
        for (int first = 0; first < words.Length; first += ChunkWords)
        {
            var span = MemoryMarshal.AsBytes(words.AsSpan(first, Math.Min(ChunkWords, words.Length - first)));
            int done = 0;
            while (done < span.Length)
            {
                int n = RandomAccess.Read(handle, span[done..], (long)first * 8 + done);
                if (n <= 0)
                {
                    throw new InvalidDataException($"{path} ends early.");
                }
                done += n;
            }
        }
        return new DedupeBloom(words) { Count = count };
    }

    /// <summary>Writes the chunks changed since the last save (all of them to a new file) and syncs the file.</summary>
    public void Save(string path)
    {
        bool fresh = !File.Exists(path) || new FileInfo(path).Length != Bytes;
        using var f = new FileStream(path, fresh ? FileMode.Create : FileMode.Open, FileAccess.Write, FileShare.Read | FileShare.Delete,
            1, FileOptions.None);
        if (fresh)
        {
            f.SetLength(Bytes);
        }
        for (int c = 0; c < _dirty.Length; c++)
        {
            if (!fresh && !_dirty[c])
            {
                continue;
            }
            int first = c * ChunkWords;
            int words = Math.Min(ChunkWords, _words.Length - first);
            RandomAccess.Write(f.SafeFileHandle, MemoryMarshal.AsBytes(_words.AsSpan(first, words)), (long)first * 8);
            _dirty[c] = false;
        }
        f.Flush(flushToDisk: true);
    }
}
