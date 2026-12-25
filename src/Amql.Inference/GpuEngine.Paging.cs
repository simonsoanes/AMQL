using System.Globalization;
using System.Text;
using Amql.Inference.Distributed;

namespace Amql.Inference;

// ── KV paging across nodes (docs/tensor-parallel.md, "KV paging across nodes") ──────────────
//
// A distributed engine's sequence is spread over its nodes: each holds its own heads' KV, its
// linear-attention heads' recurrent state and conv history. Saving a mark has every node write
// its own part to its own disk (its page folder, TpPages), with the single engine's own save
// (SaveMarkCore) over its shard, which is an ordinary engine over a sliced plan; the file is that
// save behind a short header (the plan's fingerprint, the node's geometry, the payload's length).
// What the caller gets is the coordinator's record: the formation, the plan, the page's id and
// each node's bytes. Restoring asks every node first whether it holds that page whole under this
// plan (PreparePage, answered or declined without changing anything), refuses by name before any
// node has changed, and only then has every node restore (RestorePage); a node failing in that
// step fails the cluster as any failure mid-pass does. Dropping removes the page everywhere; a
// membership's end removes its folder.

public sealed partial class GpuEngine
{
    private const string PageMagic = "AMQLTPPG", RecordMagic = "AMQLTPMK";

    // This engine's formation (a distributed engine's saved marks are good only on it), the next
    // page id a coordinator gives, and the folder its own pages go in (set by TpCluster or TpNode).
    private readonly Guid _tpFormation = Guid.NewGuid();
    private int _tpPageIds;
    internal string? TpPageDir { get; set; }

    // A worker's answer to the operation it is running (taken by TpWorkerLinks.Run).
    private string? _tpAnswer;

    internal string? TakeAnswer()
    {
        var answer = _tpAnswer;
        _tpAnswer = null;
        return answer;
    }

    /// <summary>Bytes a saved mark's record says its pages hold on the nodes (the coordinator's own
    /// included): what a page store counts for it beside the record itself. 0 on a single engine,
    /// whose saved mark is all in the stream.</summary>
    public long PagedBytes(Stream record)
    {
        if (_shard is null)
        {
            return 0;
        }
        return ReadRecord(record).Bytes.Sum();
    }

    /// <summary>Removes a saved mark's pages from every node (a record the caller lets go of). A
    /// single engine's saved mark is all in the stream: nothing to do. Never throws for a cluster
    /// that has ended: its pages went with its memberships.</summary>
    public void DropSavedMark(Stream record)
    {
        if (_shard is null)
        {
            return;
        }
        var r = ReadRecord(record);
        if (r.Formation != _tpFormation)
        {
            return;
        }
        DropPage(r.Id);
        try
        {
            _shard.Coordinator?.Call(new TpCall(TpCallKind.DropPage, [], r.Id));
        }
        catch (Exception e) when (e is TpException or ObjectDisposedException)
        {
            // The cluster has failed: its members' folders go with it.
        }
    }

    // ── the coordinator ─────────────────────────────────────────────────────────

    private sealed record PageRecord(Guid Formation, string Fingerprint, int Id, int MarkedAt, long[] Bytes);

    private void ShardSaveMark(GpuSequence seq, Stream to)
    {
        var tp = _shard!.Coordinator ?? throw NotDistributed("saving a mark on a worker");
        Live(seq);
        if (seq.MarkedAt < 0 || seq.MarkState is null || seq.MarkConv is null)
        {
            throw new InvalidOperationException("the sequence has no mark");
        }
        int id = Interlocked.Increment(ref _tpPageIds);
        var plan = _shard.Plan;
        var bytes = new long[plan.Nodes];
        bytes[0] = SavePage(seq, id);   // nothing on the workers yet if this fails
        IReadOnlyList<TpAnswer> answers;
        try
        {
            answers = tp.Ask(new TpCall(TpCallKind.SavePage, [seq.TpId], id));
        }
        catch
        {
            DropPage(id);
            throw;
        }
        string? failed = null;
        for (int n = 1; n < plan.Nodes; n++)
        {
            var a = answers[n - 1];
            if (a.Declined is { } why)
            {
                failed ??= $"{tp.Describe(n)} could not save the mark: {why}";
            }
            else if (!long.TryParse(a.Text, NumberStyles.None, CultureInfo.InvariantCulture, out bytes[n]))
            {
                failed ??= $"{tp.Describe(n)} answered '{a.Text}' for a saved page";
            }
        }
        if (failed is not null)
        {
            DropPage(id);
            try
            {
                tp.Call(new TpCall(TpCallKind.DropPage, [], id));
            }
            catch (TpException)
            {
                // Failed meanwhile: the members' folders go with the cluster.
            }
            throw new IOException(failed);
        }
        using var w = new BinaryWriter(to, Encoding.UTF8, leaveOpen: true);
        w.Write(Encoding.ASCII.GetBytes(RecordMagic));
        w.Write(1);
        w.Write(_tpFormation.ToByteArray());
        w.Write(plan.Fingerprint);
        w.Write(id);
        w.Write(seq.MarkedAt);
        w.Write(plan.Nodes);
        foreach (long b in bytes)
        {
            w.Write(b);
        }
    }

    private static PageRecord ReadRecord(Stream from)
    {
        using var r = new BinaryReader(from, Encoding.UTF8, leaveOpen: true);
        if (Encoding.ASCII.GetString(r.ReadBytes(RecordMagic.Length)) != RecordMagic || r.ReadInt32() != 1)
        {
            throw new InvalidDataException("not the record of a distributed engine's saved mark");
        }
        var formation = new Guid(r.ReadBytes(16));
        string fingerprint = r.ReadString();
        int id = r.ReadInt32(), at = r.ReadInt32(), nodes = r.ReadInt32();
        if (nodes is < 1 or > 4096)
        {
            throw new InvalidDataException($"a saved mark's record of {nodes} nodes");
        }
        var bytes = new long[nodes];
        for (int n = 0; n < nodes; n++)
        {
            bytes[n] = r.ReadInt64();
        }
        return new PageRecord(formation, fingerprint, id, at, bytes);
    }

    private GpuSequence ShardRestoreMark(Stream from)
    {
        var tp = _shard!.Coordinator ?? throw NotDistributed("restoring a mark on a worker");
        var plan = _shard.Plan;
        var record = ReadRecord(from);
        if (record.Formation != _tpFormation)
        {
            throw new InvalidDataException("the mark was saved on another formation of the cluster: its pages went with that formation's memberships");
        }
        if (record.Fingerprint != plan.Fingerprint || record.Bytes.Length != plan.Nodes)
        {
            throw new InvalidDataException($"the mark was saved under plan {record.Fingerprint} over {record.Bytes.Length} nodes, not {plan.Fingerprint} over {plan.Nodes}");
        }
        // Every node holds its page whole, under this plan, before any of them changes.
        long own;
        try
        {
            own = PreparePage(record.Id);
        }
        catch (TpDeclinedException e)
        {
            throw new InvalidDataException($"{tp.Describe(0)}: {e.Message}");
        }
        if (own != record.Bytes[0])
        {
            throw new InvalidDataException($"{tp.Describe(0)}: page {record.Id} holds {own:N0} bytes where the record says {record.Bytes[0]:N0}");
        }
        var answers = tp.Ask(new TpCall(TpCallKind.PreparePage, [], record.Id));
        for (int n = 1; n < plan.Nodes; n++)
        {
            var a = answers[n - 1];
            if (a.Declined is { } why)
            {
                throw new InvalidDataException($"{tp.Describe(n)}: {why}");
            }
            if (!long.TryParse(a.Text, NumberStyles.None, CultureInfo.InvariantCulture, out long held) || held != record.Bytes[n])
            {
                throw new InvalidDataException($"{tp.Describe(n)}: page {record.Id} holds {a.Text} bytes where the record says {record.Bytes[n]:N0}");
            }
        }
        // The coordinator's own part first (a failure here has changed no worker), then every
        // worker's; a worker failing now leaves the nodes out of step, which fails the cluster.
        GpuSequence seq;
        _tpQuiet = true;
        try
        {
            seq = RestorePage(record.Id);
        }
        finally
        {
            _tpQuiet = false;
        }
        try
        {
            tp.Call(new TpCall(TpCallKind.RestorePage, [seq.TpId], record.Id));
        }
        catch
        {
            _tpQuiet = true;
            try
            {
                Release(seq);
            }
            finally
            {
                _tpQuiet = false;
            }
            throw;
        }
        return seq;
    }

    // ── a node's own page ──────────────────────────────────────────────────────

    private string PagePath(int id) =>
        Path.Combine(TpPageDir ?? throw new IOException("this node has no folder for saved marks"), $"{id.ToString("D8", CultureInfo.InvariantCulture)}.tppage");

    /// <summary>Writes this node's part of the sequence's mark as page <paramref name="id"/>; its bytes on disk.</summary>
    private long SavePage(GpuSequence seq, int id)
    {
        string file = PagePath(id), temp = file + ".tmp";
        try
        {
            using (var fs = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20))
            {
                long payload = MarkBytesCore(seq);
                using (var w = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: true))
                {
                    w.Write(Encoding.ASCII.GetBytes(PageMagic));
                    w.Write(1);
                    w.Write(_shard!.Plan.Fingerprint);
                    w.Write(MarkGeometry);
                    w.Write(_shard.Node);
                    w.Write(id);
                    w.Write(payload);
                }
                long start = fs.Position;
                SaveMarkCore(seq, fs);
                if (fs.Position - start != payload)
                {
                    throw new InvalidOperationException($"a saved mark of {fs.Position - start:N0} bytes where {payload:N0} were due");
                }
            }
            File.Move(temp, file, overwrite: true);
            return new FileInfo(file).Length;
        }
        catch
        {
            TryDelete(temp);
            throw;
        }
    }

    private long WorkerSavePage(GpuSequence seq, int id)
    {
        try
        {
            return SavePage(seq, id);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidOperationException)
        {
            throw new TpDeclinedException($"page {id}: {e.Message}");
        }
    }

    /// <summary>Reads and checks a page's header; the payload's length. Declines what this node cannot restore.</summary>
    private long ReadPageHeader(FileStream fs, int id)
    {
        using var r = new BinaryReader(fs, Encoding.UTF8, leaveOpen: true);
        try
        {
            if (Encoding.ASCII.GetString(r.ReadBytes(PageMagic.Length)) != PageMagic || r.ReadInt32() != 1)
            {
                throw new TpDeclinedException($"page {id} is not a saved mark's page");
            }
            string fingerprint = r.ReadString(), geometry = r.ReadString();
            int node = r.ReadInt32(), held = r.ReadInt32();
            long payload = r.ReadInt64();
            if (fingerprint != _shard!.Plan.Fingerprint)
            {
                throw new TpDeclinedException($"page {id} was saved under plan {fingerprint}; this node runs {_shard.Plan.Fingerprint}");
            }
            if (node != _shard.Node || held != id || geometry != MarkGeometry)
            {
                throw new TpDeclinedException($"page {id} was saved by another node or engine (node {node}, page {held})");
            }
            if (fs.Length - fs.Position != payload)
            {
                throw new TpDeclinedException($"page {id} is truncated: {fs.Length - fs.Position:N0} of its {payload:N0} bytes");
            }
            return payload;
        }
        catch (EndOfStreamException)
        {
            throw new TpDeclinedException($"page {id} is truncated (its header is cut short)");
        }
    }

    /// <summary>Whether this node holds page <paramref name="id"/> whole under its plan: its bytes on
    /// disk, or a <see cref="TpDeclinedException"/> saying why not. Changes nothing.</summary>
    private long PreparePage(int id)
    {
        try
        {
            string file = PagePath(id);
            if (!File.Exists(file))
            {
                throw new TpDeclinedException($"holds no page {id} (missing from {TpPageDir})");
            }
            using var fs = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read);
            ReadPageHeader(fs, id);
            return fs.Length;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            throw new TpDeclinedException($"page {id} cannot be read: {e.Message}");
        }
    }

    /// <summary>A new sequence from this node's page <paramref name="id"/> (as RestoreMark does on one engine).</summary>
    private GpuSequence RestorePage(int id)
    {
        using var fs = new FileStream(PagePath(id), FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, FileOptions.SequentialScan);
        try
        {
            ReadPageHeader(fs, id);
        }
        catch (TpDeclinedException e)
        {
            throw new InvalidDataException(e.Message);   // it was there at the prepare: changed since
        }
        return RestoreMarkCore(fs);
    }

    private void DropPage(int id)
    {
        if (TpPageDir is not null)
        {
            TryDelete(PagePath(id));
        }
    }

    private static void TryDelete(string file)
    {
        try
        {
            File.Delete(file);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // The folder goes at the membership's end.
        }
    }

    // ── device bytes of every node ──────────────────────────────────────────────

    /// <summary>A worker's per-sequence layout, as the coordinator works it out from the worker's
    /// sliced plan: per layer, a cache row's bytes (0 where it holds no attention) and at f32,
    /// whether the layer is windowed, and its recurrent state with conv history.</summary>
    private sealed record NodeLayout(long[] KvRow, long[] KvRowF32, bool[] Windowed, long[] State);

    private NodeLayout[]? _tpLayouts;

    private NodeLayout LayoutOf(ComponentOpPlan sliced)
    {
        int n = sliced.Layers.Count, fmt = _kvFp4 ? 1 : 0;
        var layout = new NodeLayout(new long[n], new long[n], new bool[n], new long[n]);
        for (int i = 0; i < n; i++)
        {
            var layer = sliced.Layers[i];
            if (layer.Attention is { NumKvHeads: > 0 } a)
            {
                layout.KvRow[i] = Native.amqe_kv_row_bytes(a.NumKvHeads, a.HeadDim, fmt);
                layout.KvRowF32[i] = 4L * a.KvDim;
                layout.Windowed[i] = a.Window is not null;
            }
            if (layer.LinearAttention is { NumVHeads: > 0 } lin)
            {
                layout.State[i] = (long)lin.NumVHeads * lin.HeadKDim * lin.HeadVDim * 4 + (long)lin.ConvDim * (lin.ConvKernel - 1) * 4;
            }
        }
        return layout;
    }

    /// <summary>Device memory a sequence holds on every node: the coordinator's own, counted as on one
    /// engine, and each worker's, counted the same way from its sliced plan.</summary>
    private long ShardDeviceBytes(GpuSequence seq)
    {
        var shard = _shard!;
        long bytes = OwnDeviceBytes(seq);
        _tpLayouts ??= Enumerable.Range(1, shard.Plan.Nodes - 1)
            .Select(n => LayoutOf(ShardSlicer.Slice(shard.Full, shard.Plan, n).Plan)).ToArray();
        long capacity = seq.KvCapacity;
        foreach (var g in _tpLayouts)
        {
            for (int i = 0; i < g.KvRow.Length; i++)
            {
                if (g.KvRow[i] > 0)
                {
                    if (g.Windowed[i])
                    {
                        long row = _kvAllF16 ? g.KvRowF32[i] / 2 : g.KvRow[i];
                        bytes += 2L * row * Math.Min(capacity, WinRows) + ((seq.MarkWinK is not null ? 1 : 0) + (seq.Earlier?.WinK is not null ? 1 : 0)) * 2L * row * WinKeep;
                    }
                    else
                    {
                        bytes += 2L * MixedBytes(capacity, seq, g.KvRow[i], g.KvRowF32[i]);
                    }
                }
                if (g.State[i] > 0)
                {
                    int copies = 1 + (seq.MarkState is not null ? 1 : 0) + (seq.Earlier?.State is not null ? 1 : 0) + (seq.SnapState is not null ? 2 : 0);   // a state, and what each of its rows does to it
                    bytes += copies * g.State[i];
                }
            }
        }
        return bytes;
    }
}
