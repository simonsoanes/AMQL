using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>Rows of f32 an engine holds: host memory or device memory, never
/// read here. A view (<see cref="At"/>) starts at a later row of the same rows.</summary>
internal sealed class RowBuf
{
    public float[]? Host;
    public int Offset;
    public IntPtr Device;
    public int Width;
    public int Rows;

    public RowBuf At(int row) => row == 0 ? this : new RowBuf
    {
        Host = Host,
        Offset = Offset + row * Width,
        Device = Device == IntPtr.Zero ? IntPtr.Zero : Device + (nint)((long)row * Width * 4),
        Width = Width,
        Rows = Rows - row,
    };

    public Span<float> Span(int rows) => Host.AsSpan(Offset, rows * Width);
}

/// <summary>
/// The row operations a stream-mixed stack is made of, as one engine computes
/// them: <see cref="GenericRuntime"/> on host arrays, <see cref="GpuEngine"/>
/// on device buffers. <see cref="WindowMemoryForward"/> walks the layers over
/// either, so both engines run one sequence of operations.
/// </summary>
internal abstract class RowOps
{
    /// <summary>Rows that live until <see cref="EndPass"/> (or <see cref="Release"/>).</summary>
    public abstract RowBuf Scratch(int rows, int width);
    public abstract void Release(RowBuf buffer);
    public abstract void EndPass();

    /// <summary>Rows that live until <see cref="Free"/>: a sequence's state.</summary>
    public abstract RowBuf Keep(int rows, int width);
    public abstract void Free(RowBuf buffer);

    public abstract void Upload(RowBuf target, ReadOnlySpan<float> values);
    public abstract void Download(RowBuf source, Span<float> values);
    public abstract void Copy(RowBuf source, RowBuf target, int rows);

    /// <summary>y = x · Wᵀ (the input as given: rounding is the caller's).</summary>
    public abstract void Product(ProductOp op, RowBuf x, RowBuf y, int rows);

    /// <summary>W is block-diagonal over <paramref name="groups"/>: each group of
    /// x's columns is projected by its own rows of W.</summary>
    public abstract void GroupedProduct(ProductOp op, RowBuf x, RowBuf y, int rows, int groups);

    /// <summary>y = x · rsqrt(mean(x²) + eps) · w, rows of <paramref name="width"/>; y may be x.</summary>
    public abstract void Norm(OperandRef weight, int width, double eps, RowBuf x, RowBuf y, int rows);

    public abstract void Round(RowBuf x, int rows, int width, BlockQuantSpec spec);

    /// <summary>Rotates the trailing <paramref name="tail"/> elements (adjacent
    /// pairs) of each of a row's <paramref name="groups"/> groups by the row's
    /// position (<paramref name="positions"/>, a value a row).</summary>
    public abstract void Rotate(RowBuf x, int rows, int groups, int groupWidth, int tail, float[] frequencies, RowBuf positions, bool inverse);

    public abstract void MixCoefficients(MixSiteOp site, StreamMixStack stack, RowBuf x, RowBuf projected, RowBuf read, RowBuf write, RowBuf mix, int rows);
    public abstract void StreamRead(RowBuf x, RowBuf read, RowBuf output, int rows, int streams, int hidden);
    public abstract void StreamWrite(RowBuf branch, RowBuf x, RowBuf write, RowBuf mix, RowBuf y, int rows, int streams, int hidden);

    /// <summary>Query row i attends to rows [max(0, first + i − span + 1), first + i]
    /// of <paramref name="window"/> and to the rows of <paramref name="memory"/>
    /// its list names (<paramref name="listed"/> a row, −1 for none). Every head
    /// reads the same rows as key and value; the sink logit joins each head's softmax.</summary>
    public abstract void Attend(RowBuf q, int rows, int heads, int dim, RowBuf window, int first, int span, RowBuf? memory,
        RowBuf? lists, int listed, OperandRef sink, float scale, RowBuf output);

    /// <summary>
    /// Each row's memory entries. Row i sees the first (position + i + 1) / ratio
    /// keys, scored <c>Σ_h w[i, h] · weightScale · relu(q[i, h] · key)</c>, and
    /// lists the best k in ascending order, then −1. <paramref name="within"/>,
    /// when given, is a list of blocks a row that it chooses inside;
    /// <paramref name="blocks"/>, when given, receives such a list: the best
    /// <paramref name="blocks"/>.Width blocks of <paramref name="blockSize"/>
    /// keys by their best key, the block of the newest visible key always among
    /// them. Entry and block numbers are held as f32.
    /// </summary>
    public abstract void Select(RowBuf q, RowBuf weights, int rows, int heads, int dim, RowBuf? keys, long position, int ratio,
        float weightScale, RowBuf? within, RowBuf? blocks, int blockSize, RowBuf lists);

    /// <summary>output[g] = Σ_i softmax_i(gates[g·ratio + i]) ⊙ values[g·ratio + i], per channel.</summary>
    public abstract void Pool(RowBuf values, RowBuf gates, int groups, int ratio, int width, RowBuf output);

    /// <summary>Chooses each row's experts from the router's logits: the indices
    /// (as f32) and the weights, [rows, k] each.</summary>
    public abstract void Route(ClampedExpertsOp op, RowBuf logits, RowBuf indices, RowBuf weights, int rows);

    /// <summary>y[r] = Σ_slot down_e(round(w · silu(min(gate_e·x, c)) · clamp(up_e·x, ±c))).</summary>
    public abstract void Experts(ClampedExpertsOp op, RowBuf x, RowBuf indices, RowBuf weights, RowBuf y, int rows, BlockQuantSpec? middle);

    public abstract void ClampedSwiglu(RowBuf gate, RowBuf up, RowBuf output, int rows, int width, float limit);
    public abstract void Add(RowBuf y, RowBuf z, int rows);

    /// <summary>Adds a layer's n-gram embedding into the streams, in place.</summary>
    public abstract void NgramAdd(NgramEmbeddingOp op, int layer, RowBuf x, int rows);
}

/// <summary>One sequence's state in a stream-mixed stack: each layer's window
/// of latents, each memory layer's entries, index keys and unfinished group.</summary>
internal sealed class WindowMemorySequence
{
    public sealed class LayerState
    {
        public RowBuf? Window;
        public int WindowStart;
        public int WindowRows;
        public RowBuf? Entries;
        public RowBuf? Keys;
        public int Count;
        public int Written;   // entries the buffers hold: more than Count after a restore, until rows are appended there
        public RowBuf? PendingValues;
        public RowBuf? PendingGates;
        public int Pending;

        public IEnumerable<RowBuf> Buffers()
        {
            foreach (var b in new[] { Window, Entries, Keys, PendingValues, PendingGates })
            {
                if (b is not null)
                {
                    yield return b;
                }
            }
        }
    }

    public WindowMemorySequence(int layers)
    {
        Layers = Enumerable.Range(0, layers).Select(_ => new LayerState()).ToArray();
    }

    public LayerState[] Layers { get; }
    public long Position { get; set; }

    /// <summary>What n-gram layers read back to: the last tokens, for an engine that keeps them here.</summary>
    public int[] TokenHistory { get; set; } = [];

    /// <summary>Position 0 again; the buffers are kept.</summary>
    public void Reset()
    {
        Position = 0;
        TokenHistory = [];
        foreach (var layer in Layers)
        {
            layer.WindowStart = layer.WindowRows = layer.Count = layer.Written = layer.Pending = 0;
        }
    }

    public void Free(RowOps ops)
    {
        foreach (var layer in Layers)
        {
            foreach (var b in layer.Buffers())
            {
                ops.Free(b);
            }
            layer.Window = layer.Entries = layer.Keys = layer.PendingValues = layer.PendingGates = null;
        }
        Reset();
    }

    /// <summary>A position to come back to: the rows later passes overwrite
    /// (a window's reach, an unfinished group), copied, and how many entries each
    /// memory held. Entries are only ever appended, so a count is enough.</summary>
    public sealed class Mark
    {
        internal long Position;
        internal int[] TokenHistory = [];
        internal readonly List<(LayerState Layer, RowBuf? Window, int WindowRows, int Count, RowBuf? Values, RowBuf? Gates, int Pending)> Layers = new();

        public long Bytes => Layers.Sum(l => new[] { l.Window, l.Values, l.Gates }.Sum(b => b is null ? 0L : (long)b.Rows * b.Width * 4));

        public void Free(RowOps ops)
        {
            foreach (var l in Layers)
            {
                foreach (var b in new[] { l.Window, l.Values, l.Gates })
                {
                    if (b is not null)
                    {
                        ops.Free(b);
                    }
                }
            }
            Layers.Clear();
        }
    }

    public Mark Take(RowOps ops)
    {
        RowBuf? Held(RowBuf? from, int start, int rows)
        {
            if (from is null || rows == 0)
            {
                return null;
            }
            var copy = ops.Keep(rows, from.Width);
            ops.Copy(from.At(start), copy, rows);
            return copy;
        }
        var mark = new Mark { Position = Position, TokenHistory = TokenHistory };
        try
        {
            foreach (var l in Layers)
            {
                var window = Held(l.Window, l.WindowStart, l.WindowRows);
                mark.Layers.Add((l, window, l.WindowRows, l.Count, null, null, l.Pending));
                var values = Held(l.PendingValues, 0, l.Pending);
                mark.Layers[^1] = (l, window, l.WindowRows, l.Count, values, null, l.Pending);
                mark.Layers[^1] = (l, window, l.WindowRows, l.Count, values, Held(l.PendingGates, 0, l.Pending), l.Pending);
            }
        }
        catch
        {
            mark.Free(ops);
            throw;
        }
        return mark;
    }

    /// <summary>Back to the mark, which stays usable. The sequence must not have been reset below it.</summary>
    public void Restore(Mark mark, RowOps ops)
    {
        foreach (var (l, window, rows, count, values, gates, pending) in mark.Layers)
        {
            if (l.Written < count)
            {
                throw new InvalidOperationException($"the memory holds {l.Written} entries, the mark was taken at {count}");
            }
            if (window is not null)
            {
                ops.Copy(window, l.Window!, rows);
            }
            if (values is not null)
            {
                ops.Copy(values, l.PendingValues!, pending);
            }
            if (gates is not null)
            {
                ops.Copy(gates, l.PendingGates!, pending);
            }
            l.WindowStart = 0;
            l.WindowRows = rows;
            l.Count = count;
            l.Pending = pending;
        }
        Position = mark.Position;
        TokenHistory = mark.TokenHistory;
    }

    public long Bytes => Layers.Sum(l => l.Buffers().Sum(b => (long)b.Rows * b.Width * 4));
}

/// <summary>
/// The layer walk of a stream-mixed stack (<see cref="StreamMixSurface"/>,
/// <see cref="WindowMemorySurface"/>): doubly-stochastic stream sites around
/// window-and-memory attention and clamped routed experts. A pass is rows of
/// one or more sequences (a prompt chunk of one, or one token each of
/// several); what a sequence carries between passes is in its
/// <see cref="WindowMemorySequence"/>.
/// </summary>
internal sealed class WindowMemoryForward
{
    public readonly record struct Segment(WindowMemorySequence Sequence, int Row, int Count);

    private readonly StreamMixStack _stack;
    private readonly RowOps _ops;
    private IReadOnlyList<Segment> _segments = [];
    private int _rows;
    private RowBuf? _positions;
    private RowBuf? _read;
    private readonly Dictionary<int, RowBuf> _lists = new();
    private RowBuf? _blocks;

    public WindowMemoryForward(StreamMixStack stack, RowOps ops)
    {
        _stack = stack;
        _ops = ops;
    }

    /// <summary>Called with each selecting layer's choice: the layer, the
    /// pass row, the entries. Diagnostics and tests.</summary>
    public Action<int, int, int[]>? SelectionTrace { get; set; }

    /// <summary>Called with each layer's routing: the layer, the pass row, the experts. Diagnostics and tests.</summary>
    public Action<int, int, int[]>? RoutingTrace { get; set; }

    public int Rows => _rows;
    public IReadOnlyList<Segment> Segments => _segments;

    /// <summary>Starts a pass over the segments' rows, each sequence from its position.</summary>
    public void Begin(IReadOnlyList<Segment> segments)
    {
        _segments = segments;
        _rows = segments.Sum(s => s.Count);
        var positions = new float[_rows];
        foreach (var s in segments)
        {
            for (int i = 0; i < s.Count; i++)
            {
                positions[s.Row + i] = s.Sequence.Position + i;   // exact in f32 to 16M
            }
        }
        _lists.Clear();
        _blocks = null;
        _positions = _ops.Scratch(_rows, 1);
        _ops.Upload(_positions, positions);
        // The first site reads stream 0 alone.
        int streams = _stack.Streams;
        var first = new float[_rows * streams];
        for (int r = 0; r < _rows; r++)
        {
            first[r * streams] = 1f;
        }
        _read = _ops.Scratch(_rows, streams);
        _ops.Upload(_read, first);
    }

    /// <summary>After the last layer: every sequence has advanced by its rows.</summary>
    public void Advance()
    {
        foreach (var s in _segments)
        {
            s.Sequence.Position += s.Count;
        }
        _segments = [];
    }

    /// <summary>Ends the pass: its scratch may be used again.</summary>
    public void End()
    {
        _segments = [];
        _read = _positions = _blocks = null;
        _lists.Clear();
        _ops.EndPass();
    }

    private RowBuf Lin(ProductOp op, RowBuf x, int rows)
    {
        var input = x;
        if (op.RoundInput && _stack.ProductInput is { } grid)
        {
            input = _ops.Scratch(rows, op.Cols);
            _ops.Copy(x, input, rows);
            _ops.Round(input, rows, op.Cols, grid);
        }
        var y = _ops.Scratch(rows, op.Rows);
        _ops.Product(op, input, y, rows);
        if (!ReferenceEquals(input, x))
        {
            _ops.Release(input);
        }
        return y;
    }

    private (RowBuf Read, RowBuf Write, RowBuf Mix) Coefficients(MixSiteOp site, RowBuf x)
    {
        int s = _stack.Streams;
        var projected = Lin(site.Projection, x, _rows);
        var read = _ops.Scratch(_rows, s);
        var write = _ops.Scratch(_rows, s);
        var mix = _ops.Scratch(_rows, s * s);
        _ops.MixCoefficients(site, _stack, x, projected, read, write, mix, _rows);
        _ops.Release(projected);
        return (read, write, mix);
    }

    /// <summary>One layer over the pass's rows: the streams in, the streams out.</summary>
    public RowBuf Layer(int layer, RowBuf x)
    {
        var op = _stack.Layers[layer];
        int s = _stack.Streams, h = _stack.HiddenSize;
        if (op.Ngram is { } ngram)
        {
            _ops.NgramAdd(ngram, layer, x, _rows);
        }

        var mixer = Coefficients(op.MixerSite, x);
        var state = _ops.Scratch(_rows, h);
        _ops.StreamRead(x, _read!, state, _rows, s, h);
        _ops.Norm(op.MixerSite.Norm, h, _stack.NormEps, state, state, _rows);
        var branch = Attention(layer, op.Attention, state);
        var y = _ops.Scratch(_rows, s * h);
        _ops.StreamWrite(branch, x, mixer.Write, mixer.Mix, y, _rows, s, h);
        _ops.Release(branch);
        _ops.Release(_read!);

        var ffn = Coefficients(op.FfnSite, y);
        _ops.StreamRead(y, mixer.Read, state, _rows, s, h);
        _ops.Norm(op.FfnSite.Norm, h, _stack.NormEps, state, state, _rows);
        branch = Experts(layer, op.Ffn, state);
        var z = _ops.Scratch(_rows, s * h);
        _ops.StreamWrite(branch, y, ffn.Write, ffn.Mix, z, _rows, s, h);
        foreach (var b in new[] { branch, state, y, mixer.Read, mixer.Write, mixer.Mix, ffn.Write, ffn.Mix })
        {
            _ops.Release(b);
        }
        _read = ffn.Read;
        return z;
    }

    /// <summary>The streams read into one state by the last site's read: what the final norm takes.</summary>
    /// <param name="x">The pass's last <paramref name="rows"/> rows of streams.</param>
    public RowBuf Final(RowBuf x, int rows)
    {
        var state = _ops.Scratch(rows, _stack.HiddenSize);
        _ops.StreamRead(x, _read!.At(_rows - rows), state, rows, _stack.Streams, _stack.HiddenSize);
        return state;
    }

    // ── attention ───────────────────────────────────────────────────────────

    private void Grow(ref RowBuf? buffer, int held, int needed, int width)
    {
        if (buffer is not null && buffer.Rows >= needed)
        {
            return;
        }
        var grown = _ops.Keep(Math.Max(needed, (buffer?.Rows ?? 0) * 2), width);
        if (buffer is not null)
        {
            if (held > 0)
            {
                _ops.Copy(buffer, grown, held);
            }
            _ops.Free(buffer);
        }
        buffer = grown;
    }

    /// <summary>Room for a pass's latents after the ones a window holds. The rows
    /// move back to the buffer's front only when its end is reached, so a step
    /// seldom copies more than its own.</summary>
    private void MakeRoom(WindowMemorySequence.LayerState st, int count, int window, int width)
    {
        int needed = st.WindowRows + count;
        if (st.Window is { } held && st.WindowStart + needed <= held.Rows)
        {
            return;
        }
        if (st.Window is { } old && needed <= old.Rows)
        {
            MoveToFront(old, st.WindowStart, st.WindowRows);
        }
        else
        {
            // Four windows, so steps seldom move rows; a long chunk's own size once.
            var grown = _ops.Keep(Math.Max(window - 1 + count, 4 * window), width);
            if (st.Window is { } small)
            {
                if (st.WindowRows > 0)
                {
                    _ops.Copy(small.At(st.WindowStart), grown, st.WindowRows);
                }
                _ops.Free(small);
            }
            st.Window = grown;
        }
        st.WindowStart = 0;
    }

    private void MoveToFront(RowBuf buffer, int from, int count)
    {
        if (count == 0 || from == 0)
        {
            return;
        }
        var held = _ops.Scratch(count, buffer.Width);
        _ops.Copy(buffer.At(from), held, count);
        _ops.Copy(held, buffer, count);
        _ops.Release(held);
    }

    private RowBuf Attention(int layer, WindowMemoryOp op, RowBuf x)
    {
        var g = _stack.Attention;
        int heads = g.Heads, d = g.HeadDim, tail = g.RotaryDim, window = g.Window;
        var down = Lin(op.QueryDown, x, _rows);
        _ops.Norm(op.QueryNorm, g.QueryRank, g.NormEps, down, down, _rows);
        var q = Lin(op.QueryUp, down, _rows);
        _ops.Rotate(q, _rows, heads, d, tail, op.Frequencies, _positions!, inverse: false);
        var latent = Lin(op.Latent, x, _rows);
        _ops.Norm(op.LatentNorm, d, g.NormEps, latent, latent, _rows);
        _ops.Rotate(latent, _rows, 1, d, tail, op.Frequencies, _positions!, inverse: false);
        if (g.WindowFormat is { } windowGrid)
        {
            _ops.Round(latent, _rows, d, windowGrid);
        }
        foreach (var seg in _segments)
        {
            var st = seg.Sequence.Layers[layer];
            MakeRoom(st, seg.Count, window, d);
            _ops.Copy(latent.At(seg.Row), st.Window!.At(st.WindowStart + st.WindowRows), seg.Count);
        }
        _ops.Release(latent);

        if (op.Make is { } make)
        {
            MakeMemory(layer, op, make, x);
        }
        if (op.Select is { } select)
        {
            SelectEntries(layer, op, select, x, down);
        }
        _ops.Release(down);

        var chosen = op.SelectionSource is { } from ? _lists[from] : null;
        var context = _ops.Scratch(_rows, heads * d);
        foreach (var seg in _segments)
        {
            var st = seg.Sequence.Layers[layer];
            int held = st.WindowRows, total = held + seg.Count;
            var memory = op.MemorySource is { } source ? seg.Sequence.Layers[source].Entries : null;
            _ops.Attend(q.At(seg.Row), seg.Count, heads, d, st.Window!.At(st.WindowStart), held, window,
                memory, memory is null ? null : chosen?.At(seg.Row), g.SelectTopK, op.Sink, (float)(1.0 / Math.Sqrt(d)), context.At(seg.Row));
            // The window keeps what the next pass's first query can still reach.
            int keep = Math.Min(window - 1, total);
            st.WindowStart += total - keep;
            st.WindowRows = keep;
        }
        _ops.Release(q);
        _ops.Rotate(context, _rows, heads, d, tail, op.Frequencies, _positions!, inverse: true);
        // The grouped projection reads the context rounded when its weight is block-scaled.
        if (op.OutputGroups.RoundInput && _stack.ProductInput is { } grid)
        {
            _ops.Round(context, _rows, heads * d, grid);
        }
        var grouped = _ops.Scratch(_rows, op.OutputGroups.Rows);
        _ops.GroupedProduct(op.OutputGroups, context, grouped, _rows, g.OutputGroups);
        _ops.Release(context);
        var output = Lin(op.Output, grouped, _rows);
        _ops.Release(grouped);
        return output;
    }

    private void MakeMemory(int layer, WindowMemoryOp op, MemoryMakeOp make, RowBuf x)
    {
        var g = _stack.Attention;
        int d = g.HeadDim, ratio = make.Ratio;
        var values = Lin(make.Values, x, _rows);
        var gates = make.Gates is { } gateOp ? Lin(gateOp, x, _rows) : null;
        foreach (var seg in _segments)
        {
            var st = seg.Sequence.Layers[layer];
            int total = st.Pending + seg.Count, groups = total / ratio;
            Grow(ref st.PendingValues, st.Pending, total, d);
            _ops.Copy(values.At(seg.Row), st.PendingValues!.At(st.Pending), seg.Count);
            if (gates is not null)
            {
                Grow(ref st.PendingGates, st.Pending, total, d);
                _ops.Copy(gates.At(seg.Row), st.PendingGates!.At(st.Pending), seg.Count);
            }
            if (groups > 0)
            {
                var entries = _ops.Scratch(groups, d);
                if (gates is not null)
                {
                    _ops.Pool(st.PendingValues!, st.PendingGates!, groups, ratio, d, entries);
                }
                else
                {
                    _ops.Copy(st.PendingValues!, entries, groups * ratio);
                }
                _ops.Norm(make.Norm, d, g.NormEps, entries, entries, groups);
                // An entry stands at its group's first position.
                var at = _ops.Scratch(groups, 1);
                _ops.Upload(at, Enumerable.Range(0, groups).Select(i => (float)((long)(st.Count + i) * ratio)).ToArray());
                var keys = Lin(make.Key, entries, groups);
                _ops.Norm(make.KeyNorm, g.SelectHeadDim, g.NormEps, keys, keys, groups);
                _ops.Rotate(keys, groups, 1, g.SelectHeadDim, g.RotaryDim, op.Frequencies, at, inverse: false);
                if (g.IndexFormat is { } indexGrid)
                {
                    _ops.Round(keys, groups, g.SelectHeadDim, indexGrid);
                }
                Grow(ref st.Keys, st.Count, st.Count + groups, g.SelectHeadDim);
                _ops.Copy(keys, st.Keys!.At(st.Count), groups);
                _ops.Release(keys);
                _ops.Rotate(entries, groups, 1, d, g.RotaryDim, op.Frequencies, at, inverse: false);
                if (g.MemoryFormat is { } memoryGrid)
                {
                    _ops.Round(entries, groups, d, memoryGrid);
                }
                Grow(ref st.Entries, st.Count, st.Count + groups, d);
                _ops.Copy(entries, st.Entries!.At(st.Count), groups);
                _ops.Release(entries);
                _ops.Release(at);
                st.Written = st.Count += groups;
                int left = total - groups * ratio;
                MoveToFront(st.PendingValues!, groups * ratio, left);
                if (gates is not null)
                {
                    MoveToFront(st.PendingGates!, groups * ratio, left);
                }
                total = left;
            }
            st.Pending = total;
            long expected = (seg.Sequence.Position + seg.Count) / ratio;
            if (st.Count != expected)
            {
                throw new InvalidOperationException($"layer {layer}: the memory holds {st.Count} entries at a position that implies {expected}");
            }
        }
        _ops.Release(values);
        if (gates is not null)
        {
            _ops.Release(gates);
        }
    }

    private void SelectEntries(int layer, WindowMemoryOp op, MemorySelectOp select, RowBuf x, RowBuf queryLatent)
    {
        var g = _stack.Attention;
        int heads = g.SelectHeads, dim = g.SelectHeadDim;
        int source = op.MemorySource ?? throw new InvalidOperationException($"layer {layer} selects entries of no memory");
        int ratio = _stack.Layers[source].Attention.Make!.Ratio;
        var q = Lin(select.Query, queryLatent, _rows);
        _ops.Rotate(q, _rows, heads, dim, g.RotaryDim, op.Frequencies, _positions!, inverse: false);
        if (g.IndexFormat is { } grid)
        {
            _ops.Round(q, _rows, heads * dim, grid);
        }
        var weights = Lin(select.HeadWeights, x, _rows);
        float weightScale = (float)(1.0 / Math.Sqrt(dim) / Math.Sqrt(heads));
        var lists = _ops.Scratch(_rows, g.SelectTopK);
        var within = select.UsesCandidates ? _blocks : null;
        if (select.MakesCandidates)
        {
            _blocks = _ops.Scratch(_rows, g.CandidateBlocks);
        }
        foreach (var seg in _segments)
        {
            var memory = seg.Sequence.Layers[source];
            // An entry is visible once its group's last token is at or before the query.
            _ops.Select(q.At(seg.Row), weights.At(seg.Row), seg.Count, heads, dim, memory.Count == 0 ? null : memory.Keys,
                seg.Sequence.Position, ratio, weightScale, within?.At(seg.Row), select.MakesCandidates ? _blocks!.At(seg.Row) : null,
                g.CandidateBlockSize, lists.At(seg.Row));
        }
        if (SelectionTrace is { } trace)
        {
            var host = new float[_rows * g.SelectTopK];
            _ops.Download(lists, host);
            for (int r = 0; r < _rows; r++)
            {
                trace(layer, r, host.AsSpan(r * g.SelectTopK, g.SelectTopK).ToArray().Where(v => v >= 0).Select(v => (int)v).ToArray());
            }
        }
        _lists[layer] = lists;
        _ops.Release(q);
        _ops.Release(weights);
    }

    // ── routed experts ──────────────────────────────────────────────────────

    private RowBuf Experts(int layer, ClampedExpertsOp op, RowBuf x)
    {
        int h = _stack.HiddenSize, k = op.TopK;
        var logits = Lin(op.Router, x, _rows);
        var indices = _ops.Scratch(_rows, k);
        var weights = _ops.Scratch(_rows, k);
        _ops.Route(op, logits, indices, weights, _rows);
        _ops.Release(logits);
        if (RoutingTrace is { } trace)
        {
            var host = new float[_rows * k];
            _ops.Download(indices, host);
            for (int r = 0; r < _rows; r++)
            {
                trace(layer, r, host.AsSpan(r * k, k).ToArray().Select(v => (int)v).ToArray());
            }
        }

        // Every expert reads the same input: rounded once when their weights are block-scaled.
        var grid = _stack.ProductInput;
        bool round = grid is not null && op.RoundInput;
        var input = x;
        if (round)
        {
            input = _ops.Scratch(_rows, h);
            _ops.Copy(x, input, _rows);
            _ops.Round(input, _rows, h, grid!);
        }
        var y = _ops.Scratch(_rows, h);
        _ops.Experts(op, input, indices, weights, y, _rows, op.RoundInput ? grid : null);
        _ops.Release(indices);
        _ops.Release(weights);
        if (round)
        {
            _ops.Release(input);
        }
        if (op.SharedGate is { } sharedGate && op.SharedUp is { } sharedUp && op.SharedDown is { } sharedDown)
        {
            var gate = Lin(sharedGate, x, _rows);
            var up = Lin(sharedUp, x, _rows);
            var middle = _ops.Scratch(_rows, op.Intermediate);
            _ops.ClampedSwiglu(gate, up, middle, _rows, op.Intermediate, op.Limit);
            var shared = Lin(sharedDown, middle, _rows);
            _ops.Add(y, shared, _rows);
            foreach (var b in new[] { gate, up, middle, shared })
            {
                _ops.Release(b);
            }
        }
        return y;
    }
}
