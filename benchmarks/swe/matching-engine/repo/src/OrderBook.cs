namespace Exchange;

/// <summary>All resting orders at one price on one side, in time priority (first = oldest).</summary>
public sealed class Level
{
    public int Price;
    public Side Side;
    public readonly List<Order> Orders = new();

    /// <summary>Open quantity of the level, hidden quantity included.</summary>
    public long TotalQty
    {
        get
        {
            long total = 0;
            foreach (var order in Orders)
            {
                total += order.Qty;
            }
            return total;
        }
    }

    /// <summary>Displayed quantity of the level.</summary>
    public long DisplayQty
    {
        get
        {
            long total = 0;
            foreach (var order in Orders)
            {
                total += order.Display;
            }
            return total;
        }
    }

    /// <summary>The order with the highest time priority.</summary>
    public Order Front() => Orders[0];
}

/// <summary>The resting orders of one instrument, as price levels kept in price priority.</summary>
public sealed class OrderBook
{
    // Best price first: highest bid, lowest ask.
    private readonly List<Level> _bids = new();
    private readonly List<Level> _asks = new();

    public int Count
    {
        get
        {
            int count = 0;
            foreach (var level in _bids)
            {
                count += level.Orders.Count;
            }
            foreach (var level in _asks)
            {
                count += level.Orders.Count;
            }
            return count;
        }
    }

    /// <summary>The best level of a side (highest bid, lowest ask), or null.</summary>
    public Level? Best(Side side)
    {
        var levels = side == Side.Buy ? _bids : _asks;
        return levels.Count == 0 ? null : levels[0];
    }

    /// <summary>The levels of a side, best price first.</summary>
    public List<Level> Levels(Side side) => new List<Level>(side == Side.Buy ? _bids : _asks);

    /// <summary>Every resting order, in no particular order.</summary>
    public List<Order> AllOrders()
    {
        var all = new List<Order>();
        foreach (var level in _bids)
        {
            all.AddRange(level.Orders);
        }
        foreach (var level in _asks)
        {
            all.AddRange(level.Orders);
        }
        return all;
    }

    /// <summary>Puts an order at the back of the queue of its price.</summary>
    public void Add(Order order)
    {
        var levels = order.Side == Side.Buy ? _bids : _asks;
        int at = 0;
        while (at < levels.Count &&
               (order.Side == Side.Buy ? levels[at].Price > order.Price : levels[at].Price < order.Price))
        {
            at++;
        }
        Level level;
        if (at < levels.Count && levels[at].Price == order.Price)
        {
            level = levels[at];
        }
        else
        {
            level = new Level { Price = order.Price, Side = order.Side };
            levels.Insert(at, level);
        }
        order.Level = level;
        level.Orders.Add(order);
    }

    public void Remove(Order order)
    {
        var level = order.Level!;
        level.Orders.Remove(order);
        order.Level = null;
        if (level.Orders.Count == 0)
        {
            (level.Side == Side.Buy ? _bids : _asks).Remove(level);
        }
    }

    /// <summary>Takes quantity off the displayed part of a resting order.</summary>
    public void Fill(Order order, int qty)
    {
        order.Qty -= qty;
        order.Display -= qty;
    }

    /// <summary>Sets the open and displayed quantity of a resting order; its place in the queue is kept.</summary>
    public void SetQuantity(Order order, int qty, int display)
    {
        order.Qty = qty;
        order.Display = display;
    }

    /// <summary>Moves a resting order to the back of the queue of its price.</summary>
    public void MoveToBack(Order order)
    {
        var level = order.Level!;
        level.Orders.Remove(order);
        level.Orders.Add(order);
    }
}
