namespace Caching;

/// <summary>A fixed-size cache that evicts the least recently used key.</summary>
public sealed class LruCache<TKey, TValue> where TKey : notnull
{
    private readonly int _capacity;
    private readonly Dictionary<TKey, TValue> _values = new();
    private readonly LinkedList<TKey> _order = new(); // first = most recently used

    public LruCache(int capacity)
    {
        if (capacity <= 0) throw new ArgumentOutOfRangeException(nameof(capacity));
        _capacity = capacity;
    }

    public int Count => _values.Count;

    /// <summary>Keys from the most to the least recently used.</summary>
    public IEnumerable<TKey> KeysByRecency => _order;

    public bool TryGet(TKey key, out TValue value) => _values.TryGetValue(key, out value!);

    public void Put(TKey key, TValue value)
    {
        if (_values.Count >= _capacity)
        {
            var oldest = _order.Last!.Value;
            _order.RemoveLast();
            _values.Remove(oldest);
        }
        _values[key] = value;
        _order.AddFirst(key);
    }
}
