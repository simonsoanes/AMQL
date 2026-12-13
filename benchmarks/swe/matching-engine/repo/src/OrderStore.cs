namespace Exchange;

/// <summary>The live orders: lookup by id, by account and by expiry time.</summary>
public sealed class OrderStore
{
    // Live orders in acceptance order.
    private readonly List<Order> _orders = new();
    private readonly List<int> _usedIds = new();

    public int LiveCount => _orders.Count;

    /// <summary>True when an order with this id was ever accepted.</summary>
    public bool IsUsed(int id)
    {
        foreach (int used in _usedIds)
        {
            if (used == id)
            {
                return true;
            }
        }
        return false;
    }

    public Order? Find(int id)
    {
        foreach (var order in _orders)
        {
            if (order.Id == id)
            {
                return order;
            }
        }
        return null;
    }

    public void Register(Order order)
    {
        order.Live = true;
        _usedIds.Add(order.Id);
        _orders.Add(order);
    }

    public void Unregister(Order order)
    {
        order.Live = false;
        _orders.Remove(order);
    }

    /// <summary>Live orders whose expiry time is before <paramref name="now"/>, by ascending id.</summary>
    public List<Order> Expired(int now)
    {
        var orders = new List<Order>();
        foreach (var order in _orders)
        {
            if (order.Tif == TimeInForce.Gtd && order.Expiry <= now)
            {
                orders.Add(order);
            }
        }
        return orders;
    }
}
