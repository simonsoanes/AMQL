namespace Exchange;

/// <summary>All resting orders at one price on one side, in time priority (first = oldest).</summary>
public sealed class Level
{
    public int Price;
    public Side Side;
    public readonly LinkedList<Order> Orders = new();

    /// <summary>Open quantity of the level, hidden quantity included.</summary>
    public long TotalQty;

    /// <summary>Displayed quantity of the level.</summary>
    public long DisplayQty;

    /// <summary>The order with the highest time priority.</summary>
    public Order Front() => Orders.First!.Value;
}

/// <summary>
/// The resting orders of one instrument. Every change to a resting order's quantity goes
/// through this class so that the level totals stay right.
/// </summary>
public sealed class OrderBook
{
    private readonly SortedSet<int> _bidPrices = new();
    private readonly SortedSet<int> _askPrices = new();
    private readonly Dictionary<int, Level> _bids = new();
    private readonly Dictionary<int, Level> _asks = new();

    public int Count { get; private set; }

    /// <summary>The best level of a side (highest bid, lowest ask), or null.</summary>
    public Level? Best(Side side)
    {
        if (side == Side.Buy)
        {
            return _bidPrices.Count == 0 ? null : _bids[_bidPrices.Max];
        }
        return _askPrices.Count == 0 ? null : _asks[_askPrices.Min];
    }

    /// <summary>The levels of a side, best price first.</summary>
    public List<Level> Levels(Side side)
    {
        var levels = new List<Level>();
        if (side == Side.Buy)
        {
            foreach (int price in _bidPrices.Reverse())
            {
                levels.Add(_bids[price]);
            }
        }
        else
        {
            foreach (int price in _askPrices)
            {
                levels.Add(_asks[price]);
            }
        }
        return levels;
    }

    /// <summary>Every resting order, in no particular order.</summary>
    public List<Order> AllOrders()
    {
        var all = new List<Order>(Count);
        foreach (var level in _bids.Values)
        {
            all.AddRange(level.Orders);
        }
        foreach (var level in _asks.Values)
        {
            all.AddRange(level.Orders);
        }
        return all;
    }

    /// <summary>Puts an order at the back of the queue of its price.</summary>
    public void Add(Order order)
    {
        var levels = order.Side == Side.Buy ? _bids : _asks;
        if (!levels.TryGetValue(order.Price, out var level))
        {
            level = new Level { Price = order.Price, Side = order.Side };
            levels[order.Price] = level;
            (order.Side == Side.Buy ? _bidPrices : _askPrices).Add(order.Price);
        }
        order.Level = level;
        order.Node = level.Orders.AddLast(order);
        level.TotalQty += order.Qty;
        level.DisplayQty += order.Display;
        Count++;
    }

    public void Remove(Order order)
    {
        var level = order.Level!;
        level.Orders.Remove(order.Node!);
        level.TotalQty -= order.Qty;
        level.DisplayQty -= order.Display;
        order.Level = null;
        order.Node = null;
        Count--;
        if (level.Orders.Count == 0)
        {
            if (level.Side == Side.Buy)
            {
                _bids.Remove(level.Price);
                _bidPrices.Remove(level.Price);
            }
            else
            {
                _asks.Remove(level.Price);
                _askPrices.Remove(level.Price);
            }
        }
    }

    /// <summary>Takes quantity off the displayed part of a resting order.</summary>
    public void Fill(Order order, int qty)
    {
        order.Qty -= qty;
        order.Display -= qty;
        order.Level!.TotalQty -= qty;
        order.Level.DisplayQty -= qty;
    }

    /// <summary>Sets the open and displayed quantity of a resting order; its place in the queue is kept.</summary>
    public void SetQuantity(Order order, int qty, int display)
    {
        var level = order.Level!;
        level.TotalQty += qty - order.Qty;
        level.DisplayQty += display - order.Display;
        order.Qty = qty;
        order.Display = display;
    }

    /// <summary>Moves a resting order to the back of the queue of its price.</summary>
    public void MoveToBack(Order order)
    {
        var level = order.Level!;
        level.Orders.Remove(order.Node!);
        order.Node = level.Orders.AddLast(order);
    }
}
