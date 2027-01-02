namespace Amql.Inference;

// ── virtual tokens on the device engine (docs/prompt-prefix-tuning.md, "Serving") ───────────────────────────────
//
// A prompt- or prefix-tuning adapter before a sequence's prompt, as GenericRuntime.PrimeVirtualTokens puts it on the
// managed runtime (the reference these must match):
//
// - A prompt adapter's P rows are a span over the embeddings (an ImageSpan with Virtual set) at positions 0 to P−1,
//   under the ids VirtualTokenAdapter.Ids gives. Forward places spans after the embedding's scale and norm, so the rows
//   enter layer 0 as they are; every layer then reads them as it reads tokens. A span on no grid (Across = Down = 0)
//   takes ordinary positions under multi-axis rotary, as an audio clip's does; a virtual span is read causally even
//   where a model lets an image's rows see the whole image (PlaceImages).
// - A prefix adapter's keys and values go straight into each softmax-attention layer's cache at positions 0 to P−1
//   (PrimeVirtualPrefix). The engine's cache holds keys after the key norm and the rotary turn and values after the
//   value norm, with no other scale (amqe_attn_prep); GenericRuntime caches the same (AppendRows after
//   ApplyWeightedQkNorm, ApplyParameterFreeQkNorm and Rope.Apply), and the adapter's rows are in that space. They are
//   written by the engine's own cache-append kernel with the norm and the rotary turned off, so every cache format and
//   layout (f32, FP16, NVFP4 with its exact rows, a windowed ring) is the kernel's own.
// - Under hyper-connections a prompt adapter's rows are placed before the embedding is repeated into the streams, so
//   every stream starts as a copy of them (PlaceImages on the pre-repeat rows). An n-gram embedding reads a virtual
//   position as the end-of-sequence id its history starts with (PrefillCore); a prefix runs no virtual position, and
//   the sequence's n-gram history stays as a reset left it.
// - Over block-sparse attention a prefix is a whole number of the indexer's blocks (VirtualTokenAdapter.PrefixRefusal),
//   kept by every query on top of its budget and never scored, as GenericRuntime.SelectSparseKeys keeps it: the
//   sequence holds P (GpuSequence.SparsePrefix), its index keys and block keys there are zeros, and the lists grow by
//   its blocks (GpuEngine.Indexed.cs). A sequence restored from a saved mark gets P back from its caller, which knows
//   the reply's adapter (HoldVirtualPrefix); a fork carries it.

public sealed partial class GpuEngine
{
    private int? _virtualStandIn;   // VirtualTokenAdapter.NgramStandIn of the plan

    /// <summary>Why this engine runs no virtual tokens of kind <paramref name="tuning"/>; null when it runs them. Besides
    /// what neither the trainer nor the runtime applies them to (<see cref="VirtualTokenAdapter.PlanRefusal"/>): a model
    /// run by visit schedule here, split over several devices, or read whole (both ways); for a prompt adapter, an
    /// embedding table on another device.</summary>
    public string? VirtualTokensRefusal(VirtualTuning tuning)
    {
        if (VirtualTokenAdapter.PlanRefusal(_plan, tuning) is { } why)
        {
            return why;
        }
        if (_visits is not null)
        {
            return "the device engine runs this model by visit schedule, which virtual tokens are not built for";
        }
        if (_shard is not null)
        {
            return "the model is split over several devices (tensor parallel), which virtual tokens are not built for";
        }
        if (_plan.ReadsWhole)
        {
            return "the model reads a prompt whole, attending both ways";
        }
        if (tuning == VirtualTuning.Prompt && _embed is null)
        {
            return "the embedding table is not on this device";
        }
        return null;
    }

    /// <summary>A prompt adapter's rows as a span over the embeddings at <paramref name="start"/> (0 before a prompt).
    /// <paramref name="read"/> false: its rows are already in the sequence's state, and only its place is wanted.</summary>
    public static ImageSpan VirtualPromptSpan(VirtualTokenAdapter adapter, int start = 0, bool read = true) =>
        adapter.Tuning != VirtualTuning.Prompt
            ? throw new ArgumentException($"virtual-token adapter '{adapter.Name}' is a prefix, not prompt rows")
            : new ImageSpan(start, adapter.Tokens, read ? adapter.Prompt! : [], Virtual: true);

    /// <summary>
    /// Writes a prefix adapter's keys and values into the caches of a sequence that holds nothing yet, at positions 0
    /// to P−1, and leaves it at position P (as <see cref="GenericRuntime.PrimeVirtualTokens"/> leaves a session).
    /// Layers without softmax attention keep their initial state. <paramref name="plannedPositions"/>: how far the
    /// sequence may go, which settles its rotary frequencies as <see cref="Plan"/> does (the prefix's keys were turned
    /// at the trained ones, so a sequence that would run at a context extension's is refused).
    /// <para>
    /// On an NVFP4 cache the sequence first keeps at least P exact rows, so the prefix is held at f32 (FP16 when the
    /// sequence's exact rows are) as the adapter gives it; a windowed layer keeps no exact rows, and there the kernel
    /// rounds the prefix to NVFP4 as it rounds a token's rows. An MTP drafter's cache gets zero rows there (finite, and
    /// drafts are only ever proposals); a block drafter begins its caches again at P.
    /// </para>
    /// </summary>
    public void PrimeVirtualPrefix(GpuSequence seq, VirtualTokenAdapter adapter, long plannedPositions)
    {
        if (adapter.Tuning != VirtualTuning.Prefix)
        {
            throw new ArgumentException($"virtual-token adapter '{adapter.Name}' is prompt rows, not a prefix: it is read as a span (VirtualPromptSpan)");
        }
        if ((VirtualTokensRefusal(VirtualTuning.Prefix) ?? adapter.Refusal(_plan, model: null)) is { } why)
        {
            throw new UnsupportedOperatorException($"virtual-token adapter '{adapter.Name}': {why}");
        }
        Live(seq);
        if (seq.Position != 0)
        {
            throw new InvalidOperationException($"a prefix goes before anything else: this sequence is at position {seq.Position}");
        }
        if (seq.WinBase != 0)
        {
            throw new InvalidOperationException("a prefix goes into windowed caches whose ring starts at row 0: reset the sequence first");
        }
        if (seq.Passes != 1 || seq.Slots < _layers.Length)
        {
            throw new UnsupportedOperatorException($"virtual-token adapter '{adapter.Name}': a prefix has no rows for a loop adapter's further passes");
        }
        int p = adapter.Tokens;
        ChooseRope(seq, Math.Max(plannedPositions, p + 1));
        if (seq.Extended)
        {
            throw new UnsupportedOperatorException($"virtual-token adapter '{adapter.Name}': this conversation runs past the trained length at a context " +
                "extension's rotary frequencies, and a prefix's keys were turned at the trained ones");
        }
        if (_window > 0 && p > WinRows)
        {
            throw new UnsupportedOperatorException($"virtual-token adapter '{adapter.Name}': {p} prefix rows do not fit the windowed caches' {WinRows}");
        }
        if (_kvFp4 && !_kvAllF16 && seq.ExactRows < p)
        {
            SetExactRows(seq, p, seq.ExactF16);   // at position 0: the layout is laid out again, empty
        }
        if (EnsureKv(seq, p + 1))
        {
            _graphReady = false;
        }
        bool sparse = SparseLayers;
        if (sparse)
        {
            EnsureIndexPrefix(p);   // lists of the budget plus the prefix's blocks
        }
        // Each layer's rows as the kernel reads a projection: [P, keys | values].
        long total = adapter.Layers.Sum(l => (long)p * 2 * l.KvDim);
        var host = new float[total];
        var offsets = new long[adapter.Layers.Count];
        long at = 0;
        for (int n = 0; n < adapter.Layers.Count; n++)
        {
            var layer = adapter.Layers[n];
            var attn = _layers[layer.Layer].Plan.Attention;
            if (attn is null || attn.KvDim != layer.KvDim || seq.K[layer.Layer] == IntPtr.Zero)
            {
                throw new InvalidOperationException($"virtual-token adapter '{adapter.Name}': layer {layer.Layer} has no cache of width {layer.KvDim} on the device");
            }
            offsets[n] = at;
            int kv = layer.KvDim;
            for (int r = 0; r < p; r++)
            {
                Array.Copy(layer.Keys, (long)r * kv, host, at + (long)r * 2 * kv, kv);
                Array.Copy(layer.Values, (long)r * kv, host, at + (long)r * 2 * kv + kv, kv);
            }
            at += (long)p * 2 * kv;
        }
        IntPtr rows = Alloc(total * 4);
        try
        {
            Upload(rows, host);
            for (int n = 0; n < adapter.Layers.Count; n++)
            {
                var layer = adapter.Layers[n];
                int i = layer.Layer;
                var attn = _layers[i].Plan.Attention!;
                // No query heads, no key norm, no rotary turn, no value norm: the rows go in as they are, at the
                // sequence's position 0 (row 0 of a windowed ring, whose base is 0 at position 0), in the cache's format.
                Check(Native.amqe_attn_prep(_engine, rows + (nint)(offsets[n] * 4), 2 * layer.KvDim, p, 0, attn.NumKvHeads, attn.HeadDim, 0,
                    IntPtr.Zero, IntPtr.Zero, seq.K[i], seq.V[i], PosOf(seq, i),
                    IntPtr.Zero, 0f, 0f, IntPtr.Zero, 0f, 0f,
                    IntPtr.Zero, 0, 1.0, 0, 0, 0f), "virtual prefix");
            }
            ZeroIndexPrefix(seq, p);   // an indexer's keys there: zeros, which no query scores
            if (_mtp is not null && seq.MtpK != IntPtr.Zero)
            {
                if (_mtp.Layer?.Index is not null)
                {
                    seq.MtpValid = false;   // its indexer's rows would be missing too: no drafts for this sequence
                }
                else
                {
                    nuint bytes = (nuint)MtpKvBytes(p, seq);
                    Check(Native.amqe_memset(_engine, seq.MtpK, 0, bytes), "virtual prefix");
                    Check(Native.amqe_memset(_engine, seq.MtpV, 0, bytes), "virtual prefix");
                }
            }
            if (_block is not null)
            {
                seq.MtpValid = false;   // its caches begin again at the prompt's first row (BlockPlace)
            }
            Check(Native.amqe_sync(_engine), "virtual prefix");
        }
        finally
        {
            Free(rows);
        }
        seq.Position = p;
        seq.VerifyRows = 0;
        seq.SparsePrefix = sparse ? p : 0;   // the graph was dropped above (EnsureKv or this pass's first capture)
        _graphReady = false;
        UploadPos(seq.Pos, p, ExactSpec(seq), ropeDelta: seq.RopeDelta);
        UploadWinPos(seq, p);
    }

    /// <summary>Whether any layer's attention chooses its keys by block (a <see cref="SparseIndexerOp"/>).</summary>
    private bool SparseLayers => _layers.Any(l => l.Plan.Attention?.Indexer is not null);

    /// <summary>An indexer's raw keys at positions 0 to P−1 and its block keys of the prefix's blocks, as zeros: defined
    /// values that no query scores (they are kept, not chosen). Nothing without an indexer.</summary>
    private void ZeroIndexPrefix(GpuSequence seq, int p)
    {
        for (int i = 0; HasIndex && i < seq.Slots; i++)
        {
            if (Slot(i).Index is { } ix && seq.IxKeys?[i] is { } keys && keys != IntPtr.Zero)
            {
                Check(Native.amqe_memset(_engine, keys, 0, (nuint)IndexKeyBytes(ix, p)), "virtual prefix");
                if (IndexBlockBytes(ix, p) > 0)
                {
                    Check(Native.amqe_memset(_engine, seq.IxBlocks![i], 0, (nuint)IndexBlockBytes(ix, p)), "virtual prefix");
                }
            }
        }
        if (_mtp?.Layer?.Index is { } mix && seq.MtpIxKeys != IntPtr.Zero)
        {
            Check(Native.amqe_memset(_engine, seq.MtpIxKeys, 0, (nuint)IndexKeyBytes(mix, p)), "virtual prefix");
            if (IndexBlockBytes(mix, p) > 0)
            {
                Check(Native.amqe_memset(_engine, seq.MtpIxBlocks, 0, (nuint)IndexBlockBytes(mix, p)), "virtual prefix");
            }
        }
    }

    /// <summary>
    /// Tells the engine that <paramref name="seq"/>, which stands at P or further, holds <paramref name="adapter"/>'s prefix
    /// at positions 0 to P−1: a sequence restored from a saved mark (from disk or a peer), whose record does not say so.
    /// Over block-sparse attention its queries then keep the prefix's blocks as they did where it was written; elsewhere
    /// nothing changes. A sequence the prefix was written into (<see cref="PrimeVirtualPrefix"/>), or forked from one,
    /// holds it already.
    /// </summary>
    public void HoldVirtualPrefix(GpuSequence seq, VirtualTokenAdapter adapter)
    {
        if (adapter.Tuning != VirtualTuning.Prefix)
        {
            throw new ArgumentException($"virtual-token adapter '{adapter.Name}' is prompt rows, not a prefix");
        }
        Live(seq);
        int p = adapter.Tokens;
        if (seq.Position < p)
        {
            throw new InvalidOperationException($"a sequence at position {seq.Position} does not hold a prefix of {p} rows");
        }
        if (!SparseLayers || seq.SparsePrefix == p)
        {
            return;
        }
        if (VirtualTokenAdapter.PrefixRefusal(_plan, p) is { } why)
        {
            throw new UnsupportedOperatorException($"virtual-token adapter '{adapter.Name}': {why}");
        }
        EnsureIndexPrefix(p);
        seq.SparsePrefix = p;
        _graphReady = false;   // a captured pass holds its sequences' list widths
    }

    /// <summary>
    /// The single-sequence form, for tools and tests: puts <paramref name="adapter"/> before <paramref name="tokens"/>
    /// on a sequence that holds nothing yet and reads them, returning the last token's logits. A prompt adapter's rows
    /// are read with the prompt (its ids first), a prefix's written first; either way the prompt stands at P onwards.
    /// </summary>
    public float[] PrefillVirtual(GpuSequence seq, VirtualTokenAdapter adapter, ReadOnlySpan<int> tokens, long plannedPositions = 0)
    {
        if (seq.Position != 0)
        {
            throw new InvalidOperationException($"virtual tokens go before anything else: this sequence is at position {seq.Position}");
        }
        long planned = Math.Max(plannedPositions, (long)adapter.Tokens + tokens.Length + 1);
        if (adapter.Tuning == VirtualTuning.Prefix)
        {
            PrimeVirtualPrefix(seq, adapter, planned);
            return Prefill(seq, tokens);
        }
        if ((VirtualTokensRefusal(VirtualTuning.Prompt) ?? adapter.Refusal(_plan, model: null)) is { } why)
        {
            throw new UnsupportedOperatorException($"virtual-token adapter '{adapter.Name}': {why}");
        }
        if (seq.Images is { Count: > 0 })
        {
            throw new InvalidOperationException("a prompt adapter before a prompt with images: give the spans together");
        }
        var ids = new int[adapter.Tokens + tokens.Length];
        adapter.Ids().CopyTo(ids, 0);
        tokens.CopyTo(ids.AsSpan(adapter.Tokens));
        var before = seq.Images;
        seq.Images = [VirtualPromptSpan(adapter)];
        try
        {
            Plan(seq, planned);
            return Prefill(seq, ids);
        }
        finally
        {
            seq.Images = before;
        }
    }
}
