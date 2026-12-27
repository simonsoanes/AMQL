using Amql.Inference.Distributed;
using Amql.Vindex3;

namespace Amql.Inference;

// ── speculative decoding on a distributed model (docs/tensor-parallel.md) ──────────
//
// The drafter runs whole on the coordinator: the model's MTP layer (its weights, its own KV
// cache) or a drafter that reads the model's caches (its weights; the layers whose caches it
// reads are placed whole on the coordinator by the planner, ShardOptions.CoordinatorMixers).
// Workers load nothing for it. What it shares with the model goes the way the model's own
// use of it does:
//   - the embedding: the coordinator's device table when it holds it whole, otherwise the
//     rows read on the host and looked up by the same kernel (HostEmbedding), the tokens a
//     draft feeds back read off the device first;
//   - the head (the MTP layer's): the coordinator's own rows, and a divided head's holders of
//     rows below the draft vocabulary score the row over the links (TpCallKind.DraftHead).
// Verify and accept already span the nodes, and every node keeps what a rewind needs (its
// own caches, recurrent states, snapshots and marks; the drafter's cache and pending hidden
// state on the coordinator alone).

public sealed partial class GpuEngine
{
    // A distributed coordinator's token ids read back from the device for a lookup on the host
    // (a draft fed back), in pinned host memory.
    private IntPtr _tpDraftTokens;

    /// <summary>
    /// What a distributed model's coordinator gives the drafter it will load (none with
    /// <c>AMQL_MTP=0</c>), for the planner (<see cref="ShardOptions.DrafterBytes"/>,
    /// <see cref="ShardOptions.CoordinatorMixers"/>): the device bytes of its weights as the planner
    /// counts any tensor (<paramref name="bytesOf"/>), an MTP layer's own KV cache at the planned
    /// context, and the scratch the engine allocates for drafting (the final-normed rows of a prompt
    /// chunk, the MTP layer's input, the draft logits, and the wider scratch its layer may need on a
    /// coordinator holding few heads); and the layers whose caches a drafter reads, which must be
    /// whole on the coordinator.
    /// </summary>
    internal static (long Bytes, int[] Mixers, string? What) DrafterPieces(ComponentOpPlan full, OperandStore store,
        Func<OperandRef, long> bytesOf, ShardOptions options)
    {
        if (Environment.GetEnvironmentVariable("AMQL_MTP") is "0" || TakesVisitPath(full) || full.Output is null || full.FinalNorm is null)
        {
            return (0, [], null);
        }
        bool Has(string id, string name)
        {
            try
            {
                return store.ContainsTensor(id, name);
            }
            catch (ContainerException)
            {
                return false;   // no such object in the container
            }
        }
        long Stack(string id)
        {
            long sum = 0;
            foreach (string name in store.TensorNames(id))
            {
                // A 4-bit tensor's block scales are counted with it.
                if (name.EndsWith("_scale", StringComparison.Ordinal) && Has(id, name[..^"_scale".Length]))
                {
                    continue;
                }
                sum += bytesOf(new OperandRef(id, name));
            }
            return sum;
        }
        long rows = ChunkRowsFor(full), hidden = full.HiddenSize, vocab = full.Output.VocabSize;
        long bytes = 0;
        var mixers = new List<int>();
        var what = new List<string>();
        const string mtp = "mtp.stack";
        if (Has(mtp, "fc_hidden.weight") && full.FinalMixer is not null)
        {
            // The multi-stream form: its layer is a copy of the last attention layer's structure
            // over its own weights, and it runs with the engine's scratch.
            long weights = Stack(mtp);
            long width = hidden * Math.Max(1, full.FinalMixer.Streams);
            bytes += weights + rows * 4 * (2 * width + 2 * hidden + width);   // _hfin, _cat
            int trunk = full.Layers.FindLastIndex(l => l.Attention is not null && l.MixerHyperConnection is not null);
            if (trunk >= 0)
            {
                long kv = ShardPlanner.KvBytes(full.Layers[trunk].Attention!, options);
                bytes += kv;
                what.Add($"an MTP layer ({Gb(weights)} and its KV cache {Gb(kv)})");
            }
        }
        else if (Has(mtp, "fc.weight"))
        {
            long weights = Stack(mtp);
            bytes += weights + rows * hidden * 4 * 3;   // its weights; _hfin and _cat (two rows' width)
            int trunk = full.Layers.FindLastIndex(l => l.Attention is not null && l.Ffn?.Dense is not null);
            if (Has(mtp, "layers.0.self_attn.q_proj.weight") && trunk >= 0)
            {
                var a = full.Layers[trunk].Attention!;
                var d = full.Layers[trunk].Ffn!.Dense!;
                long kv = ShardPlanner.KvBytes(a, options);
                // Its layer runs with the engine's scratch, which a coordinator holding few heads has narrower.
                long scratch = rows * 4 * (2L * (a.QProjWidth + 2L * a.KvDim) + 2L * a.QDim + 2L * d.IntermediateSize);
                bytes += kv + scratch;
                what.Add($"an MTP layer ({Gb(weights)} and its KV cache {Gb(kv)})");
            }
            else
            {
                what.Add($"an MTP projector ({Gb(weights)})");
            }
        }
        if (full.Drafter is { } drafter && full.FinalNorm.Kind == NormType.RmsNorm && drafter.VocabSize == vocab)
        {
            long weights = Stack(DrafterPlan.Stack);
            bytes += weights + rows * hidden * 4 + 4L * (4L * hidden + 4L * drafter.HiddenSize + 3L * drafter.IntermediateSize);
            mixers.AddRange(drafter.Layers.Select(l => l.Source).Distinct().Order());
            what.Add($"a drafter ({Gb(weights)}) reading the caches of layers {string.Join(", ", mixers)}");
        }
        if (bytes == 0)
        {
            return (0, [], null);
        }
        bytes += vocab * 4 + hidden * 4 * 4;   // the draft logits, its hidden states
        return (bytes, [.. mixers], string.Join("; ", what));

        static string Gb(long b) => (b / 1e9).ToString("F2", System.Globalization.CultureInfo.InvariantCulture) + " GB";
    }

    /// <summary>The scored vocabulary rows this node holds of a divided head (none: count 0).</summary>
    internal (int Start, int Count) ShardHeadRows => _shard is { } s ? s.Plan.HeadRows(s.Node) : (0, 0);

    /// <summary>Whether a drafter that reads the model's caches can run on this coordinator:
    /// every layer it reads is held whole here (the planner places them so).</summary>
    private static bool DrafterReadsHere(ShardRole role, DrafterPlan? drafter) =>
        drafter is not null && drafter.Layers.All(l => role.Plan.Mixer(l.Source, 0).Kind == ShardKind.Whole);

    /// <summary>The host copy of the last pass's tokens from <paramref name="offset"/> bytes on (a
    /// distributed coordinator's prompt chunk or verify), or zero on an engine that keeps none.</summary>
    private IntPtr HostTokens(int offset) => _tpTokenHost == IntPtr.Zero ? IntPtr.Zero : _tpTokenHost + offset;

    /// <summary>The embedding of <paramref name="rows"/> tokens at <paramref name="deviceTokens"/> into
    /// <paramref name="output"/>: the device table when this engine holds it, else (a distributed
    /// coordinator) rows read on the host, from <paramref name="hostTokens"/> or, when that is
    /// zero, from the device tokens read back first.</summary>
    private void EmbedRows(IntPtr deviceTokens, IntPtr hostTokens, int rows, IntPtr output, string what)
    {
        NoEmbedNorm("a drafter's lookup");   // GpuEngine.EmbedNorm.cs
        if (_embed is not null)
        {
            Check(Native.amqe_embed(_engine, _embed.Ptr, _embed.Type, _embed.Scales, _embed.RowScale, deviceTokens, rows, _hidden,
                _embedScale, _hasEmbedScale ? 1 : 0, output), what);
            return;
        }
        var table = _tpEmbedRows ?? throw NotDistributed("an embedding lookup without the table");
        if (hostTokens == IntPtr.Zero)
        {
            if (rows > MaxDrafts + 1)
            {
                throw new InvalidOperationException($"{rows} tokens read back for a lookup on the host");
            }
            if (_tpDraftTokens == IntPtr.Zero)
            {
                _tpDraftTokens = HostAlloc((MaxDrafts + 1) * 4L);
            }
            Check(Native.amqe_copy_async(_engine, _tpDraftTokens, deviceTokens, (nuint)(rows * 4), 2), what);
            hostTokens = _tpDraftTokens;
        }
        Check(Native.amqe_sync(_engine), what);   // the token is on the host and the staging is free
        table.Stage(hostTokens, rows);
        table.Launch(rows, output, _embedScale, _hasEmbedScale);
    }

    /// <summary>For tests: the logits the last draft chose among (the head's first
    /// <see cref="DraftVocab"/> rows).</summary>
    public float[] LastDraftLogits()
    {
        var logits = new float[Math.Min(DraftVocab, _vocab)];
        Download(logits, _mtpLogits);
        return logits;
    }

    /// <summary>The MTP layer's head: its normed hidden state (<c>_mtpH</c>) through the shared head's
    /// first <see cref="DraftVocab"/> rows into <c>_mtpLogits</c>. A divided head: the coordinator's
    /// own rows here, the rows of every other holder below the draft vocabulary over the links.</summary>
    private void DraftHeadRows()
    {
        if (_shard?.Plan.Head is null)
        {
            Linear(_head, MtpHeadInput, _hidden, 1, _mtpLogits, _vocab, IntPtr.Zero, n: DraftVocab);
            return;
        }
        var tp = _shard.Coordinator!;
        var plan = _shard.Plan;
        int vocab = DraftVocab;
        var holders = _headHolders.Where(n => plan.HeadRows(n).Start < vocab).ToArray();
        int own = Math.Min(plan.HeadRows(0).Count, vocab);   // the coordinator's rows start at 0
        if (holders.Length == 0)
        {
            Linear(_head, MtpHeadInput, _hidden, 1, _mtpLogits, _vocab, IntPtr.Zero, n: own);
            return;
        }
        tp.Call(new TpCall(TpCallKind.DraftHead, [], vocab));
        try
        {
            Check(Native.amqe_copy_async(_engine, tp.SendData, MtpHeadInput, (nuint)(_hidden * 4), 2), "tp draft head");
            Check(Native.amqe_sync(_engine), "tp draft head");
            tp.Send(TpWire.DraftHeadLayer, false, 1, holders);
            if (own > 0)
            {
                Linear(_head, MtpHeadInput, _hidden, 1, _mtpLogits, _vocab, IntPtr.Zero, n: own);
            }
            foreach (int node in holders)
            {
                IntPtr logits = tp.Receive(node, TpWire.DraftHeadLayer, false, 1);
                AfterLinkWait();
                var (start, count) = plan.HeadRows(node);
                int n = Math.Min(count, vocab - start);
                // Read before the next draft's send: that one waits for this copy (its sync).
                Check(Native.amqe_copy_async(_engine, _mtpLogits + (nint)(start * 4L), logits, (nuint)(n * 4L), 1), "tp draft logits");
            }
        }
        catch (Exception e)
        {
            tp.Fault(e);
            throw;
        }
        finally
        {
            tp.EndPass();
        }
    }

    /// <summary>A worker's rows of a divided head below <paramref name="vocab"/> over a draft's
    /// normed row (<see cref="TpCallKind.DraftHead"/>): the row in, its logits out. A worker with
    /// no such rows takes no part (its acknowledgement says so).</summary>
    private void WorkerDraftHead(int vocab)
    {
        var (start, count) = ShardHeadRows;
        int n = Math.Min(count, vocab - start);
        if (n <= 0)
        {
            return;
        }
        var tp = _shard!.Worker!;
        IntPtr input = tp.ReceiveData(TpWire.DraftHeadLayer, false, 1);
        AfterLinkWait();
        Check(Native.amqe_copy_async(_engine, _x, input, (nuint)(_hidden * 4), 1), "tp draft head");
        Linear(_head, _x, _hidden, 1, _logits, count, IntPtr.Zero, n: n);
        long bytes = n * 4L;
        Check(Native.amqe_copy_async(_engine, tp.ReplyData, _logits, (nuint)bytes, 2), "tp draft logits");
        Check(Native.amqe_sync(_engine), "tp draft logits");
        tp.ReplyBytes(TpWire.DraftHeadLayer, false, 1, bytes);
    }
}
