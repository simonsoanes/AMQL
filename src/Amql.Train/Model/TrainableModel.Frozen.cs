namespace Amql.Train;

public sealed partial class TrainableModel
{
    // LoadAll visits every expert, including ones the first batch might miss.
    // Observe every use of a tied tensor, including its use in a hyper-connection.
    private int _frozenEnd;
    private readonly long _frozenBudget;
    private long _frozenBytes;
    private long _frozenReads;
    public int FrozenLayers => _frozenEnd;
    public long FrozenHits { get; private set; }

    private void LimitFrozenPrefix(string scope)
    {
        if (scope is FinalUnit or HeadUnit) return;
        int dot = scope.IndexOf('.');
        if (scope.StartsWith('L') && int.TryParse(scope.AsSpan(1, (dot < 0 ? scope.Length : dot) - 1), out int layer))
            _frozenEnd = Math.Min(_frozenEnd, layer);
        else
            _frozenEnd = 0; // embedding or unknown dependency
    }

    // One run, one activation boundary. Compare the entire padded sequence,
    // including its length. Labels and objective weights only enter above it.
    // A sequence is kept with the read it came from and its place in it, and
    // is used only to give that read again: on the device a product's rounding
    // follows its row count (cuBLAS picks its kernel by size) and, for some
    // shapes, a row's place in it, and routed experts run each expert over the
    // rows the whole batch sends it. So a sequence read beside others can round
    // otherwise than beside the ones it was kept with.
    private sealed record KeptExample(int Hash, long Read, int Batch, int Index, int[] Ids, float[] Values)
    {
        public long Bytes => 4L * (Ids.LongLength + Values.LongLength);
    }

    private readonly Dictionary<int, LinkedListNode<KeptExample>> _frozenCache = new();
    private readonly LinkedList<KeptExample> _frozenOrder = new();

    private void RememberExample(int key, long read, int batch, int index, ReadOnlySpan<int> ids, ReadOnlySpan<float> values)
    {
        if (_frozenCache.Remove(key, out var old)) // the same sequence at this place in an earlier read, or a collision
        {
            _frozenBytes -= old.Value.Bytes;
            _frozenOrder.Remove(old);
        }
        long bytes = 4L * (ids.Length + (long)values.Length);
        while (_frozenBytes + bytes > _frozenBudget && _frozenOrder.Last is { } last)
        {
            _frozenBytes -= last.Value.Bytes;
            _frozenCache.Remove(last.Value.Hash);
            _frozenOrder.RemoveLast();
        }
        var kept = new KeptExample(key, read, batch, index, ids.ToArray(), values.ToArray());
        _frozenCache.Add(key, _frozenOrder.AddFirst(kept));
        _frozenBytes += kept.Bytes;
    }

    private Var FrozenInput(Tape tape, TokenBatch batch)
    {
        int rows = checked(batch.Batch * batch.Seq);
        int width = checked(_plan.HiddenSize * (_plan.FinalMixer is null ? 1 : _plan.ResidualStreams));
        var result = tape.Scratch(rows, width);
        if (result.Length > Array.MaxLength || 4L * batch.Seq * (width + 1L) > _frozenBudget)
            ReadFrozen(batch, result);
        else
            FillExamples(batch, result, width);
        tape.StoreActivation(result);
        return Var.Constant(result);
    }

    // A batch whose sequences were all kept from one read, each at its place
    // here, is that read again and is put together from them. Any other batch
    // is read whole, as without the reuse, and its sequences are kept as this
    // read (see KeptExample).
    private void FillExamples(TokenBatch batch, Tensor result, int width)
    {
        int size = checked(batch.Seq * width);
        var missing = new List<(int Index, int Hash)>();
        var hits = new List<(int Index, LinkedListNode<KeptExample> Hit)>();
        for (int i = 0; i < batch.Batch; i++)
        {
            var ids = batch.Ids.AsSpan(i * batch.Seq, batch.Seq);
            var hash = new HashCode();
            hash.Add(batch.Batch);
            hash.Add(i);
            hash.AddBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(ids));
            int key = hash.ToHashCode();
            if (_frozenCache.TryGetValue(key, out var hit) && hit.Value.Batch == batch.Batch && hit.Value.Index == i && ids.SequenceEqual(hit.Value.Ids))
                hits.Add((i, hit));
            else
                missing.Add((i, key));
        }
        if (missing.Count > 0 || hits.Any(h => h.Hit.Value.Read != hits[0].Hit.Value.Read))
        {
            ReadFrozen(batch, result);
            var values = result.ToArray();
            long read = ++_frozenReads;
            foreach (var (index, key) in missing.Concat(hits.Select(h => (h.Index, h.Hit.Value.Hash))))
                RememberExample(key, read, batch.Batch, index, batch.Ids.AsSpan(index * batch.Seq, batch.Seq), values.AsSpan(index * size, size));
            return;
        }
        var assembled = new float[result.Length];
        foreach (var (index, hit) in hits)
        {
            _frozenOrder.Remove(hit);
            _frozenOrder.AddFirst(hit);
            hit.Value.Values.CopyTo(assembled, index * size);
            FrozenHits++;
        }
        _b.Upload(result, assembled);
    }

    // No backward tape for the frozen prefix, even on a cache miss. Only the
    // boundary residual survives each layer. Copy before freeing its scratch.
    private void ReadFrozen(TokenBatch batch, Tensor result)
    {
        using (var embedding = new Tape(_b) { Recording = false })
        {
            var x = EmbedBatch(embedding, batch);
            if (_plan.FinalMixer is not null) x = ExpandStreams(embedding, x);
            _b.Copy(x.Value, result);
        }
        for (int l = 0; l < _frozenEnd; l++)
        {
            using var layer = new Tape(_b) { Recording = false };
            var input = Var.Constant(result);
            var output = _plan.FinalMixer is null
                ? Layer(layer, input, l, batch.Batch, batch.Seq, batch.Ids)
                : HyperLayer(layer, input, l, batch, batch.Ids);
            _b.Copy(output.Value, result);
        }
    }
}
