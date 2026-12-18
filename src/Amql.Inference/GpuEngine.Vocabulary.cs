using System.Runtime.InteropServices;
using Amql.Inference.Distributed;
using Amql.Vindex3;

namespace Amql.Inference;

// ── the head and the embedding, divided by vocabulary (docs/tensor-parallel.md) ───
//
// With ShardPlan.Head set, each node holds rows [start, start + count) of the head's
// projection (ShardSlicer). The coordinator sends the rows that need logits (the
// residual, before the final norm) to the other holders; every holder runs the final
// norm and its rows of the head exactly as the single engine runs the whole head (the
// norm fused into the projection when it can be), and returns its logits, f32, which
// the coordinator places at their vocabulary offset in the logits buffer every reader
// uses. The multiplier and softcapping are applied once, to the assembled rows, with
// the single engine's kernel. A worker's reply buffer holds 8 rows (a batch, or a
// verify of the chosen token and seven drafts) of its vocabulary rows (TpWire.ReplyBufferBytes).
// The logits land in the same per-node receive buffers as the layers' partials (and a worker
// replies from the same outbox), so the captured segments' buffer guard (TpBuffers) covers them.
// With several worker holders their logits are placed as they arrive (ReceiveAny), as Exchange
// stages partials; each holder's rows have their own place, so the order cannot change them.
//
// The embedding: when the coordinator holds the table whole on its device (an untied
// table with room, or every row of a tied one) the lookup runs there as before;
// otherwise the coordinator reads each token's row on the host through the page-cached
// map, in the form the device would hold the table in (WeightLoader.RowForm), and runs
// the same lookup kernel over those rows: the same bytes into the same kernel, so the
// same bits (checked for every stored form by the tests).

public sealed partial class GpuEngine
{
    // The coordinator's other holders of the head (workers only), and its lookups on the host.
    private int[] _headHolders = [];
    private bool[] _headReceived = [];   // which of them have answered, in an exchange under way
    private HostEmbedding? _tpEmbedRows;

    // The token ids of the rows Forward embeds, on the host (a prefill chunk's, a step's).
    private IntPtr _tpTokenHost;

    /// <summary>The engine's head and embedding tables on a node of a model whose head is
    /// divided by vocabulary: the full vocabulary (the logits' width on the coordinator), the
    /// embedding table on the device or null (looked up on the host), the node's rows of the
    /// head or null, and the embedding scale.</summary>
    private (int Vocab, DeviceMatrix Embed, DeviceMatrix Head, bool HasEmbedScale, float EmbedScale) VocabularyTables(
        ShardRole role, ComponentOpPlan sliced, WeightLoader weights)
    {
        var full = role.Full.Output!;
        var head = sliced.Output is { } own ? HeadMatrix(weights, own.Projection, own.VocabSize, own.HiddenSize, linear: false,
            tied: full.ReusesEmbedding) : null;
        if (!role.IsCoordinator)
        {
            return (full.VocabSize, null!, head!, false, 1f);
        }
        var embedOp = sliced.Embedding!;
        DeviceMatrix? embed = null;
        if (full.ReusesEmbedding)
        {
            // A tied table: on the device only when this node holds every scored row.
            if (sliced.Output is { } rows && rows.VocabSize == full.VocabSize)
            {
                embed = Matrix(weights, embedOp.Table, rows.VocabSize, embedOp.HiddenSize);
            }
        }
        else if (role.Plan.Head!.EmbeddingOnDevice)
        {
            embed = Matrix(weights, embedOp.Table, embedOp.VocabSize, embedOp.HiddenSize);
        }
        return (full.VocabSize, embed!, head!, embedOp.Scale is not null, (float)(embedOp.Scale ?? 1.0));
    }

    /// <summary>After the scratch is allocated: the coordinator's head holders, and its
    /// lookups on the host when the embedding table is not on its device.</summary>
    private void VocabularySettle(ShardRole role, WeightLoader weights)
    {
        if (!role.IsCoordinator || role.Plan.Head is null)
        {
            return;
        }
        _headHolders = role.Plan.HeadHolders().ToArray();
        _headReceived = new bool[_headHolders.Length];
        if (_embed is null)
        {
            var e = role.Full.Embedding!;
            _tpEmbedRows = new HostEmbedding(this, weights, e.Table, e.VocabSize, e.HiddenSize, _chunkRows);
        }
    }

    private void FreeVocabulary()
    {
        _tpEmbedRows?.Dispose();
        _tpEmbedRows = null;
        HostFree(_tpDraftTokens);   // a draft's tokens read back for the host lookups (GpuEngine.Speculation.cs)
        _tpDraftTokens = IntPtr.Zero;
    }

    /// <summary>The embedding lookup on a coordinator without the table on its device: the
    /// tokens' rows read on the host (host work between a step's segments), then the device's
    /// own lookup kernel over them.</summary>
    private void ShardEmbed(int rows)
    {
        var table = _tpEmbedRows ?? throw NotDistributed("an embedding lookup without the table");
        IntPtr ids = _tpTokenHost;
        TpHost(() =>
        {
            Check(Native.amqe_sync(_engine), "embedding rows");   // the staging is not still being copied
            table.Stage(ids, rows);
        });
        table.Launch(rows, _x, _embedScale, _hasEmbedScale);
    }

    /// <summary>The head over <paramref name="rows"/> rows of the residual at <paramref name="first"/>
    /// on a coordinator: its own rows here, every other holder's over the links, each placed at its
    /// offset in <c>_logits</c> (rows × the full vocabulary).</summary>
    private void ShardHead(IntPtr first, int rows, (IntPtr W, IntPtr B, float Off, float Eps, int Kind) finalNorm)
    {
        var tp = _shard!.Coordinator!;
        var plan = _shard.Plan;
        if (rows > TpWire.MaxHeadRows)
        {
            throw new InvalidOperationException($"the head over {rows} rows: the links hold logits for {TpWire.MaxHeadRows}");
        }
        long bytes = (long)rows * _hidden * 4;
        var holders = _headHolders;
        if (holders.Length > 0)
        {
            Check(Native.amqe_copy_async(_engine, tp.SendData, first, (nuint)bytes, 2), "tp head input");
            TpHost(() =>
            {
                long t0 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                Check(Native.amqe_sync(_engine), "tp head input");
                long t1 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                tp.Send(TpWire.HeadLayer, false, rows, holders);
                if (TpTiming)
                {
                    _tpSent = System.Diagnostics.Stopwatch.GetTimestamp();
                    (_tpStage, _tpSend) = (t1 - t0, _tpSent - t1);
                }
            });
        }
        if (_head is not null)
        {
            HeadRows(first, rows, finalNorm, _logits, _vocab);   // the coordinator's rows start at 0
        }
        if (holders.Length > 1)
        {
            // Several workers, as Exchange takes them: each one's logits go to the device as they
            // come, whichever is first, launched by the host action (outside any captured segment).
            // Every holder's rows have their own place in the row, so where they land does not
            // depend on the order they came; nothing is summed.
            TpHost(() =>
            {
                long t3 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                Array.Clear(_headReceived);
                for (int n = 0; n < holders.Length; n++)
                {
                    int k = tp.ReceiveAny(holders, _headReceived, TpWire.HeadLayer, false, rows);
                    AfterLinkWait();
                    PlaceLogits(plan, holders[k], tp.PartialData(holders[k]), rows);
                }
                if (TpTiming)
                {
                    long now = System.Diagnostics.Stopwatch.GetTimestamp();
                    HeadTime(rows, _tpStage, _tpSend, t3 - _tpSent, now - t3, "coordinator: stage, send, own launch, wait (any order)");
                    _tpSent = now;
                }
            });
            return;
        }
        foreach (int node in holders)
        {
            IntPtr partial = IntPtr.Zero;
            TpHost(() =>
            {
                long t3 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                partial = tp.Receive(node, TpWire.HeadLayer, false, rows);
                AfterLinkWait();
                if (TpTiming)
                {
                    long now = System.Diagnostics.Stopwatch.GetTimestamp();
                    HeadTime(rows, _tpStage, _tpSend, t3 - _tpSent, now - t3, "coordinator: stage, send, own launch, wait");
                    _tpSent = now;
                }
            });
            PlaceLogits(plan, node, partial, rows);
        }
    }

    /// <summary>A holder's logits (rows × its vocabulary rows, f32, in host memory) into
    /// <c>_logits</c> at its vocabulary offset, a row at a time.</summary>
    private void PlaceLogits(ShardPlan plan, int node, IntPtr partial, int rows)
    {
        var (start, count) = plan.HeadRows(node);
        for (int r = 0; r < rows; r++)
        {
            Check(Native.amqe_copy_async(_engine, _logits + (nint)(((long)r * _vocab + start) * 4), partial + (nint)((long)r * count * 4),
                (nuint)((long)count * 4), 1), "tp logits");
        }
    }

    // AMQL_TP_TIMING=1 for the head's exchanges, apart from the layers' (as TpTime prints those).
    private readonly Dictionary<int, (long N, long A, long B, long C, long D)> _headTimes = new();

    private void HeadTime(int rows, long a, long b, long c, long d, string what)
    {
        var t = _headTimes.GetValueOrDefault(rows);
        t = (t.N + 1, t.A + a, t.B + b, t.C + c, t.D + d);
        _headTimes[rows] = t;
        if (t.N % 500 == 0)
        {
            double us(long x) => x * 1e6 / System.Diagnostics.Stopwatch.Frequency / t.N;
            Console.Error.WriteLine($"tp-timing node {_shard!.Node} head ({what}), {rows} rows, {t.N} exchanges: " +
                $"{us(t.A):F0} / {us(t.B):F0} / {us(t.C):F0} / {us(t.D):F0} us");
        }
    }

    /// <summary>The node's rows of the head over residual rows, as the single engine runs the
    /// whole head: the final norm inside the projection when it can be, otherwise first.</summary>
    private void HeadRows(IntPtr first, int rows, (IntPtr W, IntPtr B, float Off, float Eps, int Kind) finalNorm, IntPtr y, int ldy)
    {
        if (FusesNorm(rows, finalNorm))
        {
            Linear(_head, first, _hidden, rows, y, ldy, IntPtr.Zero, norm: finalNorm, what: "head");
        }
        else
        {
            ApplyNorm(finalNorm, first, _hn, rows);
            Linear(_head, _hn, _hidden, rows, y, ldy, IntPtr.Zero, what: "head");
        }
    }

    /// <summary>A worker's rows of the head, at the end of a pass that scores
    /// <paramref name="rows"/> rows: the residual rows in, its logits out.</summary>
    private void WorkerHead(ITpWorkerLinks tp, int rows)
    {
        int count = _head.Rows;
        IntPtr input = IntPtr.Zero;
        TpHost(() =>
        {
            long t0 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            input = tp.ReceiveData(TpWire.HeadLayer, false, rows);
            AfterLinkWait();
            _tpSent = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            _tpStage = _tpSent - t0;
        });
        Check(Native.amqe_copy_async(_engine, _x, input, (nuint)((long)rows * _hidden * 4), 1), "tp head input");
        HeadRows(_x, rows, (_finalNormW, _finalNormB, _finalNormOff, _finalNormEps, _finalNormKind), _logits, count);
        long bytes = (long)rows * count * 4;
        Check(Native.amqe_copy_async(_engine, tp.ReplyData, _logits, (nuint)bytes, 2), "tp logits");
        TpHost(() =>
        {
            Check(Native.amqe_sync(_engine), "tp logits");
            long t2 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            tp.ReplyBytes(TpWire.HeadLayer, false, rows, bytes);
            if (TpTiming)
            {
                HeadTime(rows, _tpStage, t2 - _tpSent, System.Diagnostics.Stopwatch.GetTimestamp() - t2, 0, "worker: wait, compute, reply");
            }
        });
    }

    /// <summary>Whether this worker scores rows of the head in its passes.</summary>
    private bool HoldsHead => _shard is { IsCoordinator: false } && _plan.Output is not null;

    /// <summary>
    /// An embedding table looked up on the host: each token's row read through the page-cached
    /// map in the table's device form into pinned staging, copied to the device, and looked up
    /// there by the engine's own kernel with the ids 0, 1, … of the staged rows.
    /// </summary>
    private sealed class HostEmbedding : IDisposable
    {
        private readonly GpuEngine _engine;
        private readonly WeightLoader _weights;
        private readonly OperandRef _table;
        private readonly DeviceRowForm _form;
        private readonly int _tableRows, _maxRows;
        private readonly IntPtr _host, _device, _ids;
        private readonly long _scalesAt, _rowScaleAt;

        public HostEmbedding(GpuEngine engine, WeightLoader weights, OperandRef table, int tableRows, int cols, int maxRows)
        {
            _engine = engine;
            _weights = weights;
            _table = table;
            _tableRows = tableRows;
            _maxRows = maxRows;
            _form = weights.RowForm(table, cols);
            _scalesAt = maxRows * _form.RowBytes;
            _rowScaleAt = _scalesAt + maxRows * _form.ScaleRowBytes;
            long bytes = _rowScaleAt + maxRows * 4L;
            _host = HostAlloc(bytes);
            _device = engine.Alloc(bytes);
            _ids = engine.Alloc(maxRows * 4L);
            var ids = Enumerable.Range(0, maxRows).ToArray();
            var handle = GCHandle.Alloc(ids, GCHandleType.Pinned);
            try
            {
                Check(Native.amqe_upload(engine._engine, _ids, handle.AddrOfPinnedObject(), (nuint)(maxRows * 4L)), "embedding ids");
            }
            finally
            {
                handle.Free();
            }
        }

        /// <summary>The rows of the <paramref name="rows"/> token ids at <paramref name="ids"/> (host
        /// memory) into the staging, in order.</summary>
        public unsafe void Stage(IntPtr ids, int rows)
        {
            if (rows > _maxRows)
            {
                throw new InvalidOperationException($"{rows} embedding rows at once; the staging holds {_maxRows}");
            }
            var host = (byte*)_host;
            for (int i = 0; i < rows; i++)
            {
                int token = Marshal.ReadInt32(ids, i * 4);
                if ((uint)token >= (uint)_tableRows)
                {
                    throw new ArgumentOutOfRangeException(nameof(ids), $"token {token} is outside the embedding table ({_tableRows} rows)");
                }
                _weights.ReadDeviceRow(_table, _form, token,
                    new Span<byte>(host + i * _form.RowBytes, (int)_form.RowBytes),
                    new Span<byte>(host + _scalesAt + i * _form.ScaleRowBytes, (int)_form.ScaleRowBytes));
                *(float*)(host + _rowScaleAt + i * 4L) = _form.Global;
            }
        }

        /// <summary>The staged rows to the device and the lookup kernel over them into <paramref name="output"/>.</summary>
        public void Launch(int rows, IntPtr output, float scale, bool hasScale)
        {
            var e = _engine._engine;
            Check(Native.amqe_copy_async(e, _device, _host, (nuint)(rows * _form.RowBytes), 1), "embedding rows");
            IntPtr scales = IntPtr.Zero, rowScale = IntPtr.Zero;
            if (_form.ScaleRowBytes > 0)
            {
                scales = _device + (nint)_scalesAt;
                Check(Native.amqe_copy_async(e, scales, _host + (nint)_scalesAt, (nuint)(rows * _form.ScaleRowBytes), 1), "embedding rows");
                if (_form.Global != 1f)
                {
                    rowScale = _device + (nint)_rowScaleAt;
                    Check(Native.amqe_copy_async(e, rowScale, _host + (nint)_rowScaleAt, (nuint)(rows * 4L), 1), "embedding rows");
                }
            }
            Check(Native.amqe_embed(e, _device, _form.Type, scales, rowScale, _ids, rows, _form.Cols, scale, hasScale ? 1 : 0, output), "embed");
        }

        public void Dispose() => HostFree(_host);
    }

    /// <summary>A check of the lookups on the host: <paramref name="ids"/> looked up in
    /// <paramref name="table"/> (any matrix) by the device kernel over the whole table uploaded as
    /// the engine uploads it, and over rows read on the host as a distributed coordinator reads them;
    /// both results, and the device form the rows were read in (0 BF16, 1 f32, 2 NVFP4, 3 MXFP4).</summary>
    internal static (float[] Device, float[] Host, int Form) EmbedBothWays(WeightLoader weights, OperandRef table, int rows, int cols, int[] ids, float? scale)
    {
        using var engine = new GpuEngine();
        var whole = engine.Matrix(weights, table, rows, cols);
        int n = ids.Length;
        var dIds = engine.Alloc(n * 4L);
        var a = engine.Alloc((long)n * cols * 4);
        var b = engine.Alloc((long)n * cols * 4);
        var handle = GCHandle.Alloc(ids, GCHandleType.Pinned);
        using var host = new HostEmbedding(engine, weights, table, rows, cols, n);
        try
        {
            Check(Native.amqe_upload(engine._engine, dIds, handle.AddrOfPinnedObject(), (nuint)(n * 4L)), "ids");
            Check(Native.amqe_embed(engine._engine, whole.Ptr, whole.Type, whole.Scales, whole.RowScale, dIds, n, cols,
                scale ?? 1f, scale is null ? 0 : 1, a), "embed");
            host.Stage(handle.AddrOfPinnedObject(), n);
            host.Launch(n, b, scale ?? 1f, scale is not null);
            Check(Native.amqe_sync(engine._engine), "embed");
        }
        finally
        {
            handle.Free();
        }
        var device = new float[(long)n * cols];
        var viaHost = new float[(long)n * cols];
        engine.Download(device, a);
        engine.Download(viaHost, b);
        return (device, viaHost, weights.RowForm(table, cols).Type);
    }
}
