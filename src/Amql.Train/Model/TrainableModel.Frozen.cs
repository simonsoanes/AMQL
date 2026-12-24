namespace Amql.Train;

public sealed partial class TrainableModel
{
    // LoadAll visits every expert, including ones the first batch might miss.
    // Observe every use of a tied tensor, including its use in a hyper-connection.
    private int _frozenEnd;
    private readonly long _frozenBudget;
    private long _frozenBytes;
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
    private sealed record KeptExample(int Hash, int[] Ids, float[] Values)
    {
        public long Bytes => 4L * (Ids.LongLength + Values.LongLength);
    }

    private readonly Dictionary<int, LinkedListNode<KeptExample>> _frozenCache = new();
    private readonly LinkedList<KeptExample> _frozenOrder = new();

    private void RememberExample(int key, ReadOnlySpan<int> ids, ReadOnlySpan<float> values)
    {
        if (_frozenCache.ContainsKey(key)) return; // duplicate or collision
        long bytes = 4L * (ids.Length + (long)values.Length);
        while (_frozenBytes + bytes > _frozenBudget && _frozenOrder.Last is { } last)
        {
            _frozenBytes -= last.Value.Bytes;
            _frozenCache.Remove(last.Value.Hash);
            _frozenOrder.RemoveLast();
        }
        var kept = new KeptExample(key, ids.ToArray(), values.ToArray());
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

    private void FillExamples(TokenBatch batch, Tensor result, int width)
    {
        int size = checked(batch.Seq * width);
        var missing = new List<(int Index, int Hash)>();
        float[]? assembled = null;
        for (int i = 0; i < batch.Batch; i++)
        {
            var ids = batch.Ids.AsSpan(i * batch.Seq, batch.Seq);
            var hash = new HashCode();
            hash.AddBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(ids));
            int key = hash.ToHashCode();
            if (!_frozenCache.TryGetValue(key, out var hit) || !ids.SequenceEqual(hit.Value.Ids))
            {
                missing.Add((i, key));
                continue;
            }
            _frozenOrder.Remove(hit);
            _frozenOrder.AddFirst(hit);
            assembled ??= new float[result.Length];
            hit.Value.Values.CopyTo(assembled, i * size);
            FrozenHits++;
        }
        if (assembled is null)
        {
            ReadFrozen(batch, result);
            var values = result.ToArray();
            foreach (var (index, key) in missing)
                RememberExample(key, batch.Ids.AsSpan(index * batch.Seq, batch.Seq), values.AsSpan(index * size, size));
            return;
        }
        if (missing.Count > 0)
        {
            int[] ids = new int[missing.Count * batch.Seq];
            for (int j = 0; j < missing.Count; j++)
                Array.Copy(batch.Ids, missing[j].Index * batch.Seq, ids, j * batch.Seq, batch.Seq);
            using var part = _b.Alloc(ids.Length, width);
            ReadFrozen(new TokenBatch { Batch = missing.Count, Seq = batch.Seq, Ids = ids, Targets = Array.Empty<int>() }, part);
            var values = part.ToArray();
            for (int j = 0; j < missing.Count; j++)
            {
                var (index, key) = missing[j];
                var value = values.AsSpan(j * size, size);
                value.CopyTo(assembled.AsSpan(index * size));
                RememberExample(key, ids.AsSpan(j * batch.Seq, batch.Seq), value);
            }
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
