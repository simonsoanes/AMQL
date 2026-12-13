namespace Exchange;

/// <summary>The live orders: lookup by id, by account and by expiry time.</summary>
public sealed class OrderStore
{
    private readonly Dictionary<int, Order> _live = new();
    private readonly HashSet<int> _used = new();
    private readonly SortedSet<(int Expiry, int Id)> _expiries = new();
    private readonly Dictionary<string, SortedSet<int>> _byAccount = new();

    public int LiveCount => _live.Count;

    /// <summary>True when an order with this id was ever accepted.</summary>
    public bool IsUsed(int id) => _used.Contains(id);

    public Order? Find(int id) => _live.TryGetValue(id, out var order) ? order : null;

    public void Register(Order order)
    {
        order.Live = true;
        _used.Add(order.Id);
        _live[order.Id] = order;
        if (order.Tif == TimeInForce.Gtd)
        {
            _expiries.Add((order.Expiry, order.Id));
        }
        if (!_byAccount.TryGetValue(order.Account.Name, out var ids))
        {
            ids = new SortedSet<int>();
            _byAccount[order.Account.Name] = ids;
        }
        ids.Add(order.Id);
    }

    public void Unregister(Order order)
    {
        order.Live = false;
        _live.Remove(order.Id);
        if (order.Tif == TimeInForce.Gtd)
        {
            _expiries.Remove((order.Expiry, order.Id));
        }
        _byAccount[order.Account.Name].Remove(order.Id);
    }

    /// <summary>Live orders whose expiry time is before <paramref name="now"/>, by ascending id.</summary>
    public List<Order> Expired(int now)
    {
        var ids = new List<int>();
        foreach (var entry in _expiries)
        {
            if (entry.Expiry >= now)
            {
                break;
            }
            ids.Add(entry.Id);
        }
        ids.Sort();
        var orders = new List<Order>(ids.Count);
        foreach (int id in ids)
        {
            orders.Add(_live[id]);
        }
        return orders;
    }

    /// <summary>Live orders of an account (optionally of one symbol), by ascending id.</summary>
    public List<Order> OfAccount(Account account, string? symbol)
    {
        var orders = new List<Order>();
        if (_byAccount.TryGetValue(account.Name, out var ids))
        {
            foreach (int id in ids)
            {
                var order = _live[id];
                if (symbol is null || order.Instrument.Symbol == symbol)
                {
                    orders.Add(order);
                }
            }
        }
        return orders;
    }
}
