namespace Exchange;

/// <summary>Stop and stop-limit orders of one instrument that are waiting for their trigger.</summary>
public sealed class StopBook
{
    private sealed class ByStopPrice : IComparer<Order>
    {
        public int Compare(Order? a, Order? b)
        {
            int c = a!.StopPrice.CompareTo(b!.StopPrice);
            return c != 0 ? c : a.Seq.CompareTo(b.Seq);
        }
    }

    private readonly SortedSet<Order> _buys = new(new ByStopPrice());
    private readonly SortedSet<Order> _sells = new(new ByStopPrice());

    public int Count => _buys.Count + _sells.Count;

    public void Add(Order order) => (order.Side == Side.Buy ? _buys : _sells).Add(order);

    public void Remove(Order order) => (order.Side == Side.Buy ? _buys : _sells).Remove(order);

    public List<Order> AllOrders()
    {
        var all = new List<Order>(Count);
        all.AddRange(_buys);
        all.AddRange(_sells);
        return all;
    }

    /// <summary>
    /// Removes and returns the stops that the last trade price triggers: buy stops at or below it,
    /// sell stops at or above it. The result is in acceptance order.
    /// </summary>
    public List<Order> TakeTriggered(int last)
    {
        var hit = new List<Order>();
        while (_buys.Count > 0 && _buys.Min!.StopPrice <= last)
        {
            var order = _buys.Min;
            _buys.Remove(order);
            hit.Add(order);
        }
        while (_sells.Count > 0 && _sells.Max!.StopPrice >= last)
        {
            var order = _sells.Max;
            _sells.Remove(order);
            hit.Add(order);
        }
        if (hit.Count > 1)
        {
            hit.Sort((a, b) => a.Seq.CompareTo(b.Seq));
        }
        return hit;
    }
}
