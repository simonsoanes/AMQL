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

    // A model belongs to one run. Targets and loss weights only affect the head.
    // Exact ids and batch geometry matter for attention, n-grams and MoE grouping.
    private sealed record KeptBatch(int Hash, int Seq, int[] Ids, float[] Values)
    {
        public long Bytes => 4L * (Ids.LongLength + Values.LongLength);
    }

    private readonly Dictionary<int, LinkedListNode<KeptBatch>> _frozenCache = new();
    private readonly LinkedList<KeptBatch> _frozenOrder = new();

    private Var FrozenInput(Tape tape, TokenBatch batch)
    {
        int rows = checked(batch.Batch * batch.Seq);
        int width = checked(_plan.HiddenSize * (_plan.FinalMixer is null ? 1 : _plan.ResidualStreams));
        long bytes = 4L * ((long)rows * width + batch.Ids.Length);
        var hash = new HashCode();
        hash.Add(batch.Seq);
        hash.Add(batch.Batch);
        hash.AddBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(batch.Ids.AsSpan()));
        int key = hash.ToHashCode();
        var result = tape.Scratch(rows, width);
        if (_frozenCache.TryGetValue(key, out var hit) && hit.Value.Seq == batch.Seq &&
            hit.Value.Values.LongLength == result.Length && batch.Ids.AsSpan().SequenceEqual(hit.Value.Ids))
        {
            _frozenOrder.Remove(hit);
            _frozenOrder.AddFirst(hit);
            _b.Upload(result, hit.Value.Values);
            FrozenHits++;
        }
        else
        {
            ReadFrozen(batch, result);
            if (bytes <= _frozenBudget && hit is null && result.Length <= Array.MaxLength)
            {
                while (_frozenBytes + bytes > _frozenBudget && _frozenOrder.Last is { } last)
                {
                    _frozenBytes -= last.Value.Bytes;
                    _frozenCache.Remove(last.Value.Hash);
                    _frozenOrder.RemoveLast();
                }
                var kept = new KeptBatch(key, batch.Seq, (int[])batch.Ids.Clone(), result.ToArray());
                _frozenCache.Add(key, _frozenOrder.AddFirst(kept));
                _frozenBytes += kept.Bytes;
            }
        }
        tape.StoreActivation(result);
        return Var.Constant(result);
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
