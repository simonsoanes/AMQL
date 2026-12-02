using System.IO.MemoryMappedFiles;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;

namespace Amql.Inference.Memory;

/// <summary>A stored state near a query: its entry and its squared distance in the pack's int8 units.</summary>
public readonly record struct MemoryNeighbour(int Entry, int Distance);

/// <summary>What a memory pack says about itself: its name, what it was built from, the model it
/// was built on (<see cref="MemoryPack.ModelKey(ComponentOpPlan, WeightLoader)"/>), and words that
/// describe it.</summary>
public sealed record MemoryPackInfo(string Name, string Source, string Model, IReadOnlyList<string>? Keywords = null);

/// <summary>
/// A hidden-state memory: for every position of a corpus the model read, the model's own state
/// there (the final-normed hidden state the head reads) as a key, and the token that came next.
/// Looked up by the state the model is in as it decodes (kNN-LM), it supplies what the corpus said
/// next in places like this one; <see cref="MemoryPrior"/> mixes that into the logits.
///
/// <para>Keys are reduced to <see cref="Dim"/> dimensions by a fixed projection fitted on the
/// corpus's states (the mean, then the top principal subspace: <see cref="MemoryProjection"/>),
/// and quantised to int8 with one scale for every dimension, so the int8 squared distance is the
/// projected L2 distance in units of scale² and needs no per-dimension weights. The entries are
/// grouped into k-means cells (an inverted file): a lookup ranks the cells' int8 centroids, scans
/// the nearest few, and keeps the k nearest entries.</para>
///
/// <para>One file, memory-mapped, little-endian: "AMQLMEM1", an int32 header length and the JSON
/// header, then 64-byte-aligned sections: the mean (float × width), the projection (float × dim ×
/// width, row-major), the cell centroids (int8 × cells × dim), each cell's first entry (int32 ×
/// cells + 1), the keys (int8 × count × dim, cell by cell), each entry's corpus position (int32 ×
/// count), and the corpus's next tokens (int32, a −1 after each document). An entry's next token
/// is <c>Corpus[Position]</c>, and what followed it is the corpus from there, so the pack can also
/// draft. At 64 dimensions an entry takes 72 bytes; the projection a few MB more.</para>
/// </summary>
public sealed unsafe class MemoryPack : IDisposable
{
    public const string Magic = "AMQLMEM1";
    private const int Align = 64;

    public string Name { get; }
    public string Source { get; }

    /// <summary>The model the states are from: its width, vocabulary and a hash of its final norm.</summary>
    public string Model { get; }

    public IReadOnlyList<string> Keywords { get; }

    /// <summary>The model's hidden width (a query's length).</summary>
    public int Width { get; }

    /// <summary>The projected, quantised key width (a multiple of 16).</summary>
    public int Dim { get; }

    public int Count { get; }
    public int Cells { get; }

    /// <summary>The projected value of one int8 step.</summary>
    public float Scale { get; }

    /// <summary>The median squared distance (int8 units) from a corpus state to its nearest other
    /// one: what "near" means for this pack. <see cref="MemoryPrior"/> measures distances in it.</summary>
    public double Typical { get; }

    public int CorpusLength { get; }

    /// <summary>The file's bytes (or the built image's).</summary>
    public long Bytes => _length;

    private readonly byte* _base;
    private readonly long _length;
    private readonly long _mean, _projection, _centroids, _cellStart, _keys, _positions, _corpus;
    private readonly float[] _projectedMean;
    private readonly byte[]? _image;   // a built pack's bytes, on the pinned heap
    private readonly MemoryMappedFile? _file;
    private readonly MemoryMappedViewAccessor? _view;
    private bool _disposed;

    public ReadOnlySpan<float> Mean => new(_base + _mean, Width);
    public ReadOnlySpan<float> Projection => new(_base + _projection, Dim * Width);
    public ReadOnlySpan<sbyte> Centroids => new(_base + _centroids, Cells * Dim);
    public ReadOnlySpan<int> CellStart => new(_base + _cellStart, Cells + 1);
    public ReadOnlySpan<sbyte> Keys => new(_base + _keys, checked(Count * Dim));
    public ReadOnlySpan<int> Positions => new(_base + _positions, Count);
    public ReadOnlySpan<int> Corpus => new(_base + _corpus, CorpusLength);

    public ReadOnlySpan<sbyte> Key(int entry) => new(_base + _keys + (long)entry * Dim, Dim);

    /// <summary>The token that followed the entry's state in the corpus.</summary>
    public int NextToken(int entry) => Corpus[Positions[entry]];

    private MemoryPack(byte* data, long length, byte[]? image, MemoryMappedFile? file, MemoryMappedViewAccessor? view)
    {
        _base = data;
        _length = length;
        _image = image;
        _file = file;
        _view = view;
        if (length < Magic.Length + 4 || Encoding.ASCII.GetString(data, Magic.Length) != Magic)
        {
            throw new InvalidDataException("not an AMQL memory pack");
        }
        int headerLength = *(int*)(data + Magic.Length);
        if (headerLength <= 0 || Magic.Length + 4L + headerLength > length)
        {
            throw new InvalidDataException("a memory pack's header runs past its end");
        }
        using var header = JsonDocument.Parse(new ReadOnlyMemory<byte>(new ReadOnlySpan<byte>(data + Magic.Length + 4, headerLength).ToArray()));
        var h = header.RootElement;
        Name = h.GetProperty("name").GetString() ?? "";
        Source = h.GetProperty("source").GetString() ?? "";
        Model = h.GetProperty("model").GetString() ?? "";
        Keywords = h.TryGetProperty("keywords", out var kw) ? kw.EnumerateArray().Select(x => x.GetString() ?? "").ToList() : [];
        Width = h.GetProperty("width").GetInt32();
        Dim = h.GetProperty("dim").GetInt32();
        Count = h.GetProperty("count").GetInt32();
        Cells = h.GetProperty("cells").GetInt32();
        Scale = h.GetProperty("scale").GetSingle();
        Typical = h.GetProperty("typical").GetDouble();
        CorpusLength = h.GetProperty("corpus").GetInt32();
        if (Width < 1 || Dim < 16 || Dim % 16 != 0 || Count < 1 || Cells < 1 || Cells > Count || CorpusLength < Count)
        {
            throw new InvalidDataException("a memory pack's header gives impossible sizes");
        }
        long dataStart = AlignUp(Magic.Length + 4L + headerLength);
        var o = h.GetProperty("offsets");
        long Section(string name, long bytes)
        {
            long at = dataStart + o.GetProperty(name).GetInt64();
            if (at < dataStart || at + bytes > length)
            {
                throw new InvalidDataException($"a memory pack's {name} runs past its end");
            }
            return at;
        }
        _mean = Section("mean", 4L * Width);
        _projection = Section("projection", 4L * Dim * Width);
        _centroids = Section("centroids", (long)Cells * Dim);
        _cellStart = Section("cell_start", 4L * (Cells + 1));
        _keys = Section("keys", (long)Count * Dim);
        _positions = Section("positions", 4L * Count);
        _corpus = Section("corpus", 4L * CorpusLength);
        var starts = CellStart;
        if (starts[0] != 0 || starts[Cells] != Count)
        {
            throw new InvalidDataException("a memory pack's cells do not cover its entries");
        }
        _projectedMean = new float[Dim];
        for (int j = 0; j < Dim; j++)
        {
            _projectedMean[j] = Dot(Projection.Slice(j * Width, Width), Mean);
        }
    }

    /// <summary>Opens a pack file, memory-mapped (nothing is read until it is looked up).</summary>
    public static MemoryPack Load(string path)
    {
        long length = new FileInfo(path).Length;
        var file = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        MemoryMappedViewAccessor? view = null;
        try
        {
            view = file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            byte* p = null;
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
            try
            {
                return new MemoryPack(p + view.PointerOffset, length, null, file, view);
            }
            catch
            {
                view.SafeMemoryMappedViewHandle.ReleasePointer();
                throw;
            }
        }
        catch
        {
            view?.Dispose();
            file.Dispose();
            throw;
        }
    }

    /// <summary>Reads a pack from bytes (a pack file's whole content).</summary>
    public static MemoryPack FromBytes(ReadOnlySpan<byte> bytes)
    {
        var image = GC.AllocateUninitializedArray<byte>(bytes.Length, pinned: true);
        bytes.CopyTo(image);
        return FromImage(image);
    }

    private static MemoryPack FromImage(byte[] image) =>
        new((byte*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(image)), image.LongLength, image, null, null);

    public void Save(string path)
    {
        using var f = File.Create(path);
        f.Write(new ReadOnlySpan<byte>(_base, checked((int)_length)));
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        if (_view is not null)
        {
            _view.SafeMemoryMappedViewHandle.ReleasePointer();
            _view.Dispose();
        }
        _file?.Dispose();
    }

    // ── the model a pack belongs to ───────────────────────────────────────

    /// <summary>A model's identity for a memory pack: its hidden width, its vocabulary and a hash
    /// of its final norm's weights. States from another model (or another fine-tune of the same
    /// one, whose final norm moved) are not comparable, and a pack built on one is refused on the other.</summary>
    public static string ModelKey(int width, int vocab, ReadOnlySpan<float> finalNorm)
    {
        ulong h = 14695981039346656037UL;
        foreach (float v in finalNorm)
        {
            uint bits = BitConverter.SingleToUInt32Bits(v);
            for (int b = 0; b < 4; b++)
            {
                h ^= (bits >> (8 * b)) & 0xff;
                h *= 1099511628211UL;
            }
        }
        return $"{width}:{vocab}:{h:x16}";
    }

    /// <summary>The model key of a plan's model (see <see cref="ModelKey(int, int, ReadOnlySpan{float})"/>).</summary>
    public static string ModelKey(ComponentOpPlan plan, WeightLoader weights)
    {
        var norm = plan.RequireFinalNorm("a memory pack");
        return ModelKey(plan.HiddenSize, plan.Output?.VocabSize ?? 0, weights.Vector(norm.Weight, norm.Width));
    }

    // ── lookup ────────────────────────────────────────────────────────────

    /// <summary>The query's projected key, in int8 units (unrounded) and quantised.</summary>
    public void Project(ReadOnlySpan<float> hidden, Span<float> projected, Span<sbyte> key)
    {
        if (hidden.Length != Width)
        {
            throw new ArgumentException($"the pack's states are {Width} wide, the query is {hidden.Length}");
        }
        var p = Projection;
        float inv = 1f / Scale;
        for (int j = 0; j < Dim; j++)
        {
            float z = (Dot(p.Slice(j * Width, Width), hidden) - _projectedMean[j]) * inv;
            projected[j] = z;
            key[j] = Quantise(z);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static sbyte Quantise(float z) => (sbyte)Math.Clamp(MathF.Round(z), -127f, 127f);

    private sealed class Scratch
    {
        public float[] Projected = [];
        public sbyte[] Key = [];
        public int[] CellDistance = [];
        public int[] CellOrder = [];
        public int[] TopEntry = [];
        public int[] TopDistance = [];
    }

    [ThreadStatic] private static Scratch? t_scratch;

    private static Scratch ScratchFor(int dim, int cells, int k)
    {
        var s = t_scratch ??= new Scratch();
        if (s.Projected.Length < dim)
        {
            s.Projected = new float[dim];
            s.Key = new sbyte[dim];
        }
        if (s.CellDistance.Length < cells)
        {
            s.CellDistance = new int[cells];
            s.CellOrder = new int[cells];
        }
        if (s.TopEntry.Length < k)
        {
            s.TopEntry = new int[k];
            s.TopDistance = new int[k];
        }
        return s;
    }

    /// <summary>
    /// The <paramref name="k"/> stored states nearest the hidden state (at most
    /// <paramref name="into"/>.Length), nearest first, ties to the lower entry: the
    /// <paramref name="probes"/> cells whose centroids are nearest are scanned. Returns how many
    /// were found. Deterministic, and safe to call from several threads.
    /// </summary>
    public int Search(ReadOnlySpan<float> hidden, int k, int probes, Span<MemoryNeighbour> into)
    {
        k = Math.Min(k, into.Length);
        var s = ScratchFor(Dim, Cells, k);
        Project(hidden, s.Projected.AsSpan(0, Dim), s.Key.AsSpan(0, Dim));
        return SearchKey(s.Key.AsSpan(0, Dim), k, probes, into, exclude: -1);
    }

    /// <summary><see cref="Search"/> for a key already in int8 units; <paramref name="exclude"/>
    /// is an entry left out (a stored key looking for its neighbours).</summary>
    public int SearchKey(ReadOnlySpan<sbyte> key, int k, int probes, Span<MemoryNeighbour> into, int exclude = -1)
    {
        k = Math.Min(k, into.Length);
        if (k <= 0)
        {
            return 0;
        }
        var s = ScratchFor(Dim, Cells, k);
        probes = Math.Clamp(probes, 1, Cells);
        var centroids = Centroids;
        var cellDistance = s.CellDistance.AsSpan(0, Cells);
        var order = s.CellOrder.AsSpan(0, Cells);
        for (int c = 0; c < Cells; c++)
        {
            cellDistance[c] = MemoryDistance.SquaredL2(key, centroids.Slice(c * Dim, Dim));
            order[c] = c;
        }
        // The nearest cells (ties to the lower cell): a partial selection, probes is small.
        for (int i = 0; i < probes; i++)
        {
            int best = i;
            for (int j = i + 1; j < Cells; j++)
            {
                int a = order[j], b = order[best];
                if (cellDistance[a] < cellDistance[b] || cellDistance[a] == cellDistance[b] && a < b)
                {
                    best = j;
                }
            }
            (order[i], order[best]) = (order[best], order[i]);
        }

        var topEntry = s.TopEntry.AsSpan(0, k);
        var topDistance = s.TopDistance.AsSpan(0, k);
        int found = 0;
        var starts = CellStart;
        for (int i = 0; i < probes; i++)
        {
            int cell = order[i];
            for (int e = starts[cell]; e < starts[cell + 1]; e++)
            {
                if (e == exclude)
                {
                    continue;
                }
                int d = MemoryDistance.SquaredL2(key, Key(e));
                found = Offer(topEntry, topDistance, found, e, d);
            }
        }
        for (int i = 0; i < found; i++)
        {
            into[i] = new MemoryNeighbour(topEntry[i], topDistance[i]);
        }
        return found;
    }

    /// <summary>Every entry scanned: the exact k nearest (the reference the index is measured against).</summary>
    public int SearchExact(ReadOnlySpan<sbyte> key, int k, Span<MemoryNeighbour> into, int exclude = -1)
    {
        k = Math.Min(k, into.Length);
        var topEntry = new int[k];
        var topDistance = new int[k];
        int found = 0;
        for (int e = 0; e < Count; e++)
        {
            if (e != exclude)
            {
                found = Offer(topEntry, topDistance, found, e, MemoryDistance.SquaredL2(key, Key(e)));
            }
        }
        for (int i = 0; i < found; i++)
        {
            into[i] = new MemoryNeighbour(topEntry[i], topDistance[i]);
        }
        return found;
    }

    /// <summary>Inserts (entry, distance) into a top list sorted by distance then entry; returns its new length.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Offer(Span<int> entries, Span<int> distances, int found, int entry, int distance)
    {
        int k = entries.Length;
        if (found == k && (distance > distances[k - 1] || distance == distances[k - 1] && entry > entries[k - 1]))
        {
            return found;
        }
        int at = found == k ? k - 1 : found;
        while (at > 0 && (distances[at - 1] > distance || distances[at - 1] == distance && entries[at - 1] > entry))
        {
            distances[at] = distances[at - 1];
            entries[at] = entries[at - 1];
            at--;
        }
        distances[at] = distance;
        entries[at] = entry;
        return found == k ? k : found + 1;
    }

    internal static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var sum = Vector<float>.Zero;
        int i = 0, width = Vector<float>.Count;
        for (; i <= a.Length - width; i += width)
        {
            sum += new Vector<float>(a.Slice(i, width)) * new Vector<float>(b.Slice(i, width));
        }
        float total = Vector.Sum(sum);
        for (; i < a.Length; i++)
        {
            total += a[i] * b[i];
        }
        return total;
    }

    // ── building ──────────────────────────────────────────────────────────

    /// <summary>
    /// A pack from projected keys (<paramref name="keys"/>: count × <paramref name="dim"/>, already
    /// through <paramref name="projection"/>, not yet scaled), each entry's corpus position and the
    /// corpus's next tokens. Picks the int8 scale (the 99.99th percentile of |z| maps to 127), fits
    /// <paramref name="cells"/> k-means cells (0: about √count) on a sample, sorts the entries into
    /// them and measures <see cref="Typical"/> on a sample of entries. Deterministic for a seed.
    /// </summary>
    public static MemoryPack Create(MemoryPackInfo info, int width, int dim, float[] mean, float[] projection,
        float[] keys, int[] positions, int[] corpus, int cells = 0, int seed = 1)
    {
        int count = positions.Length;
        if (dim < 16 || dim % 16 != 0)
        {
            throw new ArgumentException("a memory pack's key width is a multiple of 16, at least 16");
        }
        if (count < 1 || keys.Length != (long)count * dim || mean.Length != width || projection.Length != (long)dim * width)
        {
            throw new ArgumentException("a memory pack's keys, mean and projection do not agree with its sizes");
        }
        if (positions.Any(p => (uint)p >= (uint)corpus.Length || corpus[p] < 0))
        {
            throw new ArgumentException("an entry's corpus position is outside the corpus or at a document's end");
        }
        cells = cells > 0 ? Math.Min(cells, count) : Math.Clamp((int)Math.Round(Math.Sqrt(count)), 1, Math.Min(count, 1 << 16));

        // One scale for every dimension, so int8 distance is L2 distance.
        var sample = new float[Math.Min(keys.Length, 1 << 20)];
        long stride = Math.Max(1, keys.Length / sample.Length);
        for (int i = 0; i < sample.Length; i++)
        {
            sample[i] = Math.Abs(keys[i * stride]);
        }
        Array.Sort(sample);
        float top = sample[Math.Min(sample.Length - 1, (int)(sample.Length * 0.9999))];
        float scale = top > 0 ? top / 127f : 1f;
        var q = new sbyte[keys.Length];
        float inv = 1f / scale;   // as Project does it, so a stored state looked up finds itself at 0
        var options = new ParallelOptions { MaxDegreeOfParallelism = ComputeBudget.Cores };
        System.Threading.Tasks.Parallel.For(0, count, options, i =>
        {
            for (int j = 0; j < dim; j++)
            {
                q[(long)i * dim + j] = Quantise(keys[(long)i * dim + j] * inv);
            }
        });

        var centroids = KMeans(q, count, dim, cells, seed, options);
        var cellOf = new int[count];
        System.Threading.Tasks.Parallel.For(0, count, options, i => cellOf[i] = Nearest(q.AsSpan(i * dim, dim), centroids, cells, dim));
        var starts = new int[cells + 1];
        foreach (int c in cellOf)
        {
            starts[c + 1]++;
        }
        for (int c = 0; c < cells; c++)
        {
            starts[c + 1] += starts[c];
        }
        var next = starts[..cells].ToArray();
        var sortedKeys = new sbyte[q.Length];
        var sortedPositions = new int[count];
        for (int i = 0; i < count; i++)
        {
            int at = next[cellOf[i]]++;
            q.AsSpan(i * dim, dim).CopyTo(sortedKeys.AsSpan(at * dim, dim));
            sortedPositions[at] = positions[i];
        }

        byte[] Image(double typical) => WriteImage(info, width, dim, count, cells, scale, typical, mean, projection, centroids,
            starts, sortedKeys, sortedPositions, corpus);
        double measured;
        using (var draft = FromImage(Image(1)))
        {
            measured = draft.MeasureTypical(seed);
        }
        return FromImage(Image(measured));
    }

    /// <summary>The median squared distance from a sample of entries to their nearest other entry
    /// (exact, so the measure does not depend on the index), at least 1.</summary>
    private double MeasureTypical(int seed)
    {
        if (Count < 2)
        {
            return 1;
        }
        var rng = new Random(seed ^ 0x5eed);
        int samples = Math.Min(Count, 256);
        var nearest = new double[samples];
        var picks = Enumerable.Range(0, samples).Select(_ => rng.Next(Count)).ToArray();
        System.Threading.Tasks.Parallel.For(0, samples, new ParallelOptions { MaxDegreeOfParallelism = ComputeBudget.Cores }, i =>
        {
            Span<MemoryNeighbour> one = stackalloc MemoryNeighbour[1];
            nearest[i] = SearchExact(Key(picks[i]), 1, one, exclude: picks[i]) == 1 ? one[0].Distance : 0;
        });
        Array.Sort(nearest);
        double median = nearest[samples / 2];
        if (median <= 0)
        {
            median = nearest[Math.Min(samples - 1, samples * 3 / 4)];   // a corpus with much repeated text
        }
        return Math.Max(1, median);
    }

    private static int Nearest(ReadOnlySpan<sbyte> key, sbyte[] centroids, int cells, int dim)
    {
        int best = 0, bestDistance = int.MaxValue;
        for (int c = 0; c < cells; c++)
        {
            int d = MemoryDistance.SquaredL2(key, centroids.AsSpan(c * dim, dim));
            if (d < bestDistance)
            {
                best = c;
                bestDistance = d;
            }
        }
        return best;
    }

    /// <summary>Lloyd's k-means on a sample of the keys (64 a cell at most), int8 centroids
    /// (rounded means), seeded with distinct sample points. A cell left empty keeps its centroid.</summary>
    private static sbyte[] KMeans(sbyte[] keys, int count, int dim, int cells, int seed, ParallelOptions options, int iterations = 10)
    {
        var rng = new Random(seed);
        var order = Enumerable.Range(0, count).ToArray();
        rng.Shuffle(order);
        int n = Math.Min(count, Math.Max(cells, cells * 64));
        var sample = order[..n];
        Array.Sort(sample);
        var centroids = new sbyte[cells * dim];
        for (int c = 0; c < cells; c++)
        {
            keys.AsSpan(sample[c * n / cells] * dim, dim).CopyTo(centroids.AsSpan(c * dim, dim));
        }
        var assigned = new int[n];
        var sums = new long[cells * dim];
        var sizes = new int[cells];
        for (int it = 0; it < iterations; it++)
        {
            var current = centroids;
            System.Threading.Tasks.Parallel.For(0, n, options, i => assigned[i] = Nearest(keys.AsSpan(sample[i] * dim, dim), current, cells, dim));
            Array.Clear(sums);
            Array.Clear(sizes);
            for (int i = 0; i < n; i++)
            {
                int c = assigned[i];
                sizes[c]++;
                var key = keys.AsSpan(sample[i] * dim, dim);
                for (int j = 0; j < dim; j++)
                {
                    sums[c * dim + j] += key[j];
                }
            }
            var moved = new sbyte[cells * dim];
            for (int c = 0; c < cells; c++)
            {
                for (int j = 0; j < dim; j++)
                {
                    moved[c * dim + j] = sizes[c] == 0 ? current[c * dim + j] : Quantise((float)((double)sums[c * dim + j] / sizes[c]));
                }
            }
            centroids = moved;
        }
        return centroids;
    }

    private static long AlignUp(long at) => (at + Align - 1) / Align * Align;

    private static byte[] WriteImage(MemoryPackInfo info, int width, int dim, int count, int cells, float scale, double typical,
        float[] mean, float[] projection, sbyte[] centroids, int[] starts, sbyte[] keys, int[] positions, int[] corpus)
    {
        var sections = new (string Name, byte[] Bytes)[]
        {
            ("mean", MemoryMarshal.AsBytes(mean.AsSpan()).ToArray()),
            ("projection", MemoryMarshal.AsBytes(projection.AsSpan()).ToArray()),
            ("centroids", MemoryMarshal.AsBytes(centroids.AsSpan()).ToArray()),
            ("cell_start", MemoryMarshal.AsBytes(starts.AsSpan()).ToArray()),
            ("keys", MemoryMarshal.AsBytes(keys.AsSpan()).ToArray()),
            ("positions", MemoryMarshal.AsBytes(positions.AsSpan()).ToArray()),
            ("corpus", MemoryMarshal.AsBytes(corpus.AsSpan()).ToArray()),
        };
        var offsets = new Dictionary<string, long>();
        long at = 0;
        foreach (var (name, bytes) in sections)
        {
            offsets[name] = at;
            at = AlignUp(at + bytes.Length);
        }
        byte[] header = JsonSerializer.SerializeToUtf8Bytes(new Dictionary<string, object>
        {
            ["format"] = 1, ["name"] = info.Name, ["source"] = info.Source, ["model"] = info.Model,
            ["keywords"] = info.Keywords ?? [], ["width"] = width, ["dim"] = dim, ["count"] = count, ["cells"] = cells,
            ["scale"] = scale, ["typical"] = typical, ["corpus"] = corpus.Length, ["offsets"] = offsets,
        });
        long dataStart = AlignUp(Magic.Length + 4L + header.Length);
        var image = GC.AllocateArray<byte>(checked((int)(dataStart + at)), pinned: true);
        Encoding.ASCII.GetBytes(Magic).CopyTo(image, 0);
        BitConverter.TryWriteBytes(image.AsSpan(Magic.Length, 4), header.Length);
        header.CopyTo(image, Magic.Length + 4);
        foreach (var (name, bytes) in sections)
        {
            bytes.CopyTo(image, dataStart + offsets[name]);
        }
        return image;
    }
}
