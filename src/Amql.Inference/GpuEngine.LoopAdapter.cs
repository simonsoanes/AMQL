using System.Runtime.InteropServices;
using Amql.Vindex3;

namespace Amql.Inference;

// ── a loop adapter on the device engine, chosen by each sequence ─────────────
//
// The adapter's tensors are on the device once (UseLoop). A sequence is made with its number of passes
// (NewSequence(passes)) and keeps it; one pass is the model, and such a sequence has no more and runs no
// more than it would on an engine without the adapter.
//
// Slots: the plan's layers, then, once an adapter is given, the loop's layers again for each further pass:
// the same LayerDevice objects (the weights are not copied) at indices of their own. _layers stays the plan's. What a
// sequence keeps by layer (caches, recurrent states, indexer rows, marks, snapshots) is as long as the slots
// its passes need, so each pass has its own and everything that walks a sequence's slots covers them.
// Pass 0 and the layers around the loop keep the plan's indices, whatever the passes.
//
// Sequences of different pass counts run in one pass of the engine: they are put in order, most passes first,
// so the rows still looping are always the first rows, and the others wait where the loop ended.

public sealed partial class GpuEngine
{
    private LayerDevice[]? _slots;      // the plan's layers and the loop's further passes; null without an adapter
    private LoopDevice? _loop;
    private int[]? _rowMap;             // the caller's row -> the pass's row, when a pass put its sequences in order

    private LayerDevice Slot(int i) => (_slots ?? _layers)[i];
    private int SlotCount => (_slots ?? _layers).Length;

    /// <summary>The loop adapter sequences of this engine can run, or null.</summary>
    public LoopAdapter? Loop => _loop?.Adapter;

    /// <summary>Device bytes the adapter's tensors and gates hold.</summary>
    public long LoopBytes => _loop?.Bytes ?? 0;

    private sealed class LoopDevice
    {
        public required LoopAdapter Adapter;
        public required IntPtr PreviousNorm, AnchorNorm;
        public required DeviceMatrix EntryDown, EntryUp;
        public required Dictionary<int, (IntPtr Norm, DeviceMatrix Down, DeviceMatrix Up)> Mixers;
        // tanh of the gates, by the slots of the pass and of the passes to come, and the site (-1: the entry).
        public readonly Dictionary<(int Pass, int Left, int Site), (IntPtr X, IntPtr U, IntPtr V)> Gates = new();
        public IntPtr Anchor, Previous, Normed, Low, Delta;   // scratch, made for the first sequence that loops
        public long Bytes;
    }

    // Rows the low-rank reads take at a time: their scratch is this many rows, not a prompt chunk's.
    private const int LoopSlice = 256;

    /// <summary>Why a loop adapter cannot run on this engine, or null.</summary>
    public string? LoopRefusal(LoopAdapter adapter) =>
        _shard is not null ? "a model spread over nodes"
        : _visits is not null ? "the model already runs by a schedule of visits"
        : _fourBitLayers is not null ? "a model that only reads prompts"
        : _loop is not null ? $"the engine has the loop adapter '{_loop.Adapter.Name}'"
        : !LoopNative.Present ? "the native library was built before loop adapters (amqe_rows_join_matched)"
        : adapter.Refusal(_plan);

    /// <summary>Puts a loop adapter's tensors on the device, for sequences that ask for its passes. Those that do not
    /// run as before.</summary>
    public void UseLoop(LoopAdapter adapter)
    {
        if (LoopRefusal(adapter) is { } why)
        {
            throw new UnsupportedOperatorException($"loop adapter '{adapter.Name}': {why}");
        }
        Check(Native.amqe_sync(_engine), "loop adapter");
        _graphReady = false;
        DropPasses();
        long bytes = 0;
        IntPtr Floats(float[] values)
        {
            bytes += values.LongLength * 4;
            var ptr = Alloc(values.LongLength * 4);
            Upload(ptr, values);
            return ptr;
        }
        DeviceMatrix Matrix(float[] values, int rows, int cols) => new() { Ptr = Floats(values), Type = F32, Rows = rows, Cols = cols };
        int width = adapter.Width;
        var loop = new LoopDevice
        {
            Adapter = adapter,
            PreviousNorm = Floats(adapter.PreviousNorm), AnchorNorm = Floats(adapter.AnchorNorm),
            EntryDown = Matrix(adapter.Entry.Down, adapter.Entry.Rank, 2 * width), EntryUp = Matrix(adapter.Entry.Up, width, adapter.Entry.Rank),
            Mixers = adapter.Mixers.ToDictionary(m => m.Key, m => (Floats(m.Value.Norm),
                Matrix(m.Value.Read.Down, m.Value.Read.Rank, width), Matrix(m.Value.Read.Up, width, m.Value.Read.Rank))),
        };
        var layers = new LayerDevice[_layers.Length + (LoopAdapter.MostPasses - 1) * adapter.Span];
        for (int i = 0; i < layers.Length; i++)
        {
            layers[i] = _layers[i < _layers.Length ? i : adapter.Start + (i - _layers.Length) % adapter.Span];
        }
        long[] Rows(long[] byLayer) => layers.Select((_, i) => byLayer[i < _layers.Length ? i : adapter.Start + (i - _layers.Length) % adapter.Span]).ToArray();
        (_kvRow, _kvRowF32) = (Rows(_kvRow), Rows(_kvRowF32));
        // The batch's pointers, by slot.
        IntPtr table = Alloc((long)layers.Length * TableKinds * MaxBatch * 8), index = _ixTable == IntPtr.Zero ? IntPtr.Zero : Alloc((long)layers.Length * IxTableKinds * MaxBatch * 8);
        Free(_batchTable);
        _batchTable = table;
        if (index != IntPtr.Zero)
        {
            Free(_ixTable);
            _ixTable = index;
        }
        _slots = layers;
        loop.Bytes = bytes;
        _loop = loop;
        if (_block is not null)
        {
            _block.TapSlot = LoopTaps(_block.TapSlot);
        }
    }

    // The block drafter reads a looped layer as its last pass leaves it: each pass writes the same tap.
    private int[] LoopTaps(int[] byLayer) => _loop is not { } loop ? byLayer
        : _slots!.Select((_, i) => byLayer[i < _layers.Length ? i : loop.Adapter.Start + (i - _layers.Length) % loop.Adapter.Span]).ToArray();

    // The slots a sequence of this many passes has.
    private int SlotsFor(int passes) => _layers.Length + (passes - 1) * (_loop?.Adapter.Span ?? 0);

    private void CheckPasses(int passes)
    {
        string? why = passes == 1 ? null
            : LoopAdapter.PassesRefusal(passes) ?? (_loop is null ? "no loop adapter is loaded" : _steering is not null ? "residual steering" : null);
        if (why is not null)
        {
            throw new UnsupportedOperatorException($"a sequence of {passes} passes: {why}");
        }
        if (passes > 1 && _loop!.Anchor == IntPtr.Zero)
        {
            // Outside any capture, and only once somebody loops.
            long rows = _chunkRows, slice = Math.Min(rows, LoopSlice), w = _resWidth * 4L;
            int rank = _loop.Mixers.Values.Select(m => m.Down.Rows).Append(_loop.EntryDown.Rows).Max();
            _loop.Normed = Alloc(slice * 2 * w);
            _loop.Low = Alloc(slice * rank * 4);
            _loop.Delta = Alloc(slice * w);
            _loop.Previous = Alloc(rows * w);
            _loop.Anchor = Alloc(rows * w);
        }
        for (int p = 1; p < passes; p++)
        {
            var (pass, left) = _loop!.Adapter.SlotsFor(p, passes);
            LoopGates(pass, left);
        }
    }

    // Every site's gates for one pair of slots, on the device before any pass is recorded with them.
    private void LoopGates(int pass, int left)
    {
        var loop = _loop!;
        if (loop.Gates.ContainsKey((pass, left, -1)))
        {
            return;
        }
        var a = loop.Adapter;
        IntPtr Up(float[] v)
        {
            loop.Bytes += v.LongLength * 4;
            var ptr = Alloc(v.LongLength * 4);
            Upload(ptr, v);
            return ptr;
        }
        foreach (var (layer, m) in a.Mixers)
        {
            loop.Gates[(pass, left, layer)] = (Up(m.Scale.At(pass, left)), IntPtr.Zero, Up(m.Gain.At(pass, left)));
        }
        var carry = a.Carry.At(pass, left);
        loop.Gates[(pass, left, -1)] = (Up(carry.Select(c => -c).ToArray()), Up(carry), Up(a.Inject.At(pass, left)));   // a + g(s - a)
    }

    /// <summary>A sequence with a number of passes of its own (1: the model alone). See <see cref="UseLoop"/>.</summary>
    public GpuSequence NewSequence(int passes)
    {
        CheckPasses(passes);
        return NewSequenceCore(passes);
    }

    /// <summary>The passes of the engine's own sequence (the one of the calls that take none). Another count is a new one, empty.</summary>
    public int MainPasses
    {
        get => _main.Passes;
        set
        {
            if (value != _main.Passes)
            {
                var old = _main;
                _main = NewSequence(value);
                Release(old);
            }
        }
    }

    /// <summary>The sequences in the order a pass runs them, most passes first, or as they are when none loops; and
    /// the same order of what goes with them.</summary>
    private GpuSequence[] LoopOrder(GpuSequence[] seqs, out int[]? order)
    {
        order = null;
        if (_loop is null || seqs.Length < 2 || Array.TrueForAll(seqs, s => s.Passes == seqs[0].Passes))
        {
            return seqs;
        }
        order = Enumerable.Range(0, seqs.Length).OrderByDescending(i => seqs[i].Passes).ToArray();
        return order.Select(i => seqs[i]).ToArray();
    }

    // For each row as the caller gave them, the pass's row (order: the pass's sequences, by the caller's index;
    // tokens: the caller's rows of each, or null for one each).
    private static int[] RowsAsked(int[] order, IReadOnlyList<int[]>? tokens)
    {
        int count = order.Length;
        var first = new int[count];
        for (int s = 0, at = 0; s < count; s++)
        {
            first[order[s]] = at;
            at += tokens?[order[s]].Length ?? 1;
        }
        return Enumerable.Range(0, count).SelectMany(i => Enumerable.Range(first[i], tokens?[i].Length ?? 1)).ToArray();
    }

    // Whether the pass over these sequences (in order) goes round the loop again.
    private bool Loops(GpuSequence[] seqs) => _loop is not null && seqs[0].Passes > 1;

    // Before the loop's first layer: the residual every later pass begins from.
    private void LoopBegin(GpuSequence[] seqs, int rows)
    {
        int looping = LoopingRows(seqs, rows, 1, out _);
        Check(Native.amqe_copy_async(_engine, _loop!.Anchor, _x, (nuint)((long)looping * _resWidth * 4), 3), "loop");
    }

    // The rows of the sequences with more than `pass` passes, and how many sequences those are.
    private int LoopingRows(GpuSequence[] seqs, int rows, int pass, out int count)
    {
        count = 0;
        int n = 0;
        while (count < seqs.Length && seqs[count].Passes > pass)
        {
            n += Segmented || seqs.Length == 1 ? SegRows(count, rows) : 1;
            count++;
        }
        return n;
    }

    // After the loop's last layer: every further pass, over the rows that still have one.
    private void LoopAgain(GpuSequence[] seqs, int rows, bool snap)
    {
        var loop = _loop!;
        var a = loop.Adapter;
        if (seqs.Any(s => s.Lora is not null && s.Passes > 1) || _steering is not null)
        {
            throw new UnsupportedOperatorException("a loop's further passes beside residual steering or a sequence's own LoRA");
        }
        for (int p = 1; p < seqs[0].Passes; p++)
        {
            int n = LoopingRows(seqs, rows, p, out int count);
            var members = count == seqs.Length ? seqs : seqs[..count];
            Check(Native.amqe_copy_async(_engine, loop.Previous, _x, (nuint)((long)n * _resWidth * 4), 3), "loop");
            LoopJoin(members, n, p, -1);
            for (int layer = a.Start; layer < a.End; layer++)
            {
                if (loop.Mixers.ContainsKey(layer))
                {
                    LoopJoin(members, n, p, layer);
                }
                int slot = _layers.Length + (p - 1) * a.Span + layer - a.Start;
                _hyDefer = _streams > 1 && layer + 1 < a.End && !loop.Mixers.ContainsKey(layer + 1) && HyperMayDefer(layer, n);
                Layer(Slot(slot), slot, members, n, null, snap);
                _hyDefer = false;
            }
        }
    }

    // The entry (site -1) or a mixer, over the rows of the sequences that run pass p: those of one pass count
    // together, since the gates also say how many passes are to come.
    private void LoopJoin(GpuSequence[] seqs, int rows, int p, int site)
    {
        for (int s = 0, from = 0; s < seqs.Length;)
        {
            int passes = seqs[s].Passes, n = 0;
            for (; s < seqs.Length && seqs[s].Passes == passes; s++)
            {
                n += Segmented || seqs.Length == 1 ? SegRows(s, rows) : 1;
            }
            var (pass, left) = _loop!.Adapter.SlotsFor(p, passes);
            for (int done = 0, take; done < n; done += take)
            {
                take = Math.Min(LoopSlice, n - done);
                LoopJoinRows(from + done, take, _loop.Gates[(pass, left, site)], site);
            }
            from += n;
        }
    }

    private void LoopJoinRows(int from, int rows, (IntPtr X, IntPtr U, IntPtr V) gates, int site)
    {
        var loop = _loop!;
        int w = _resWidth;
        float eps = loop.Adapter.Eps;
        nint at = (nint)((long)from * w * 4);
        IntPtr x = _x + at, previous = loop.Previous + at;
        bool entry = site < 0;
        long ld = entry ? 2L * w : w;
        IntPtr norm = entry ? loop.PreviousNorm : loop.Mixers[site].Norm;
        Check(Native.amqe_norm_grouped(_engine, previous, w, loop.Normed, ld, rows, w, _hidden, norm, 0f, eps), "loop norm");
        if (entry)
        {
            Check(Native.amqe_norm_grouped(_engine, loop.Anchor + at, w, loop.Normed + w * 4, ld, rows, w, _hidden, loop.AnchorNorm, 0f, eps), "loop norm");
        }
        var (down, up) = entry ? (loop.EntryDown, loop.EntryUp) : (loop.Mixers[site].Down, loop.Mixers[site].Up);
        Linear(down, loop.Normed, (int)ld, rows, loop.Low, down.Rows, IntPtr.Zero, what: "loop down");
        Linear(up, loop.Low, down.Rows, rows, loop.Delta, w, IntPtr.Zero, what: "loop up");
        IntPtr hat = IntPtr.Zero;
        if (entry)
        {
            // The normed previous rows, close together, where the entry's result is about to go.
            Check(Native.amqe_norm_grouped(_engine, previous, w, x, w, rows, w, _hidden, norm, 0f, eps), "loop norm");
            hat = x;
        }
        Check(LoopNative.amqe_rows_join_matched(_engine, entry ? loop.Anchor + at : x, hat, loop.Delta, x, w, rows, w, _hidden,
            gates.X, gates.U, gates.V, eps), "loop join");
    }

    private static class LoopNative
    {
        private const string Lib = "amql_cuda";

        /// <summary>Whether the native library has the call.</summary>
        public static readonly bool Present = Has();

        private static bool Has()
        {
            try
            {
                return amqe_rows_join_matched(IntPtr.Zero, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) == -100;   // no rows: refused before the device is touched
            }
            catch (Exception e) when (e is EntryPointNotFoundException or DllNotFoundException)
            {
                return false;
            }
        }

        [DllImport(Lib)] public static extern int amqe_rows_join_matched(IntPtr e, IntPtr x, IntPtr u, IntPtr v, IntPtr output, long ld,
            int rows, int width, int group, IntPtr kx, IntPtr ku, IntPtr kv, float eps);
    }
}
