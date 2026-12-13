namespace Exchange;

/// <summary>Stop and stop-limit orders of one instrument that are waiting for their trigger.</summary>
public sealed class StopBook
{
    // In acceptance order.
    private readonly List<Order> _stops = new();

    public int Count => _stops.Count;

    public void Add(Order order) => _stops.Add(order);

    public void Remove(Order order) => _stops.Remove(order);

    public List<Order> AllOrders() => new List<Order>(_stops);

    /// <summary>
    /// Removes and returns the stops that the last trade price triggers: buy stops at or below it,
    /// sell stops at or above it. The result is in acceptance order.
    /// </summary>
    public List<Order> TakeTriggered(int last)
    {
        var hit = new List<Order>();
        for (int i = 0; i < _stops.Count; i++)
        {
            var order = _stops[i];
            if (order.Side == Side.Buy ? order.StopPrice <= last : order.StopPrice >= last)
            {
                hit.Add(order);
            }
        }
        foreach (var order in hit)
        {
            _stops.Remove(order);
        }
        return hit;
    }
}
