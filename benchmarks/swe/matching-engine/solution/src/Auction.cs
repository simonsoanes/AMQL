namespace Exchange;

/// <summary>The call auction: one price at which the crossed book is uncrossed.</summary>
public sealed class Auction
{
    private readonly Engine _engine;
    private readonly EventLog _log;
    private readonly Matcher _matcher;

    public Auction(Engine engine, EventLog log, Matcher matcher)
    {
        _engine = engine;
        _log = log;
        _matcher = matcher;
    }

    /// <summary>Uncrosses the book. Returns the auction price, or 0 when nothing traded.</summary>
    public int Uncross(Instrument instrument)
    {
        var book = instrument.Book;
        var bids = book.Levels(Side.Buy);
        var asks = book.Levels(Side.Sell);
        int price = ChoosePrice(instrument, bids, asks, out long volume);
        _log.Uncross(instrument.Symbol, price, volume);
        if (price == 0)
        {
            return 0;
        }

        var buyLevels = new List<Level>();
        foreach (var level in bids)
        {
            if (level.Price >= price)
            {
                buyLevels.Add(level);
            }
        }
        var sellLevels = new List<Level>();
        foreach (var level in asks)
        {
            if (level.Price <= price)
            {
                sellLevels.Add(level);
            }
        }
        var buys = Allocate(buyLevels, volume, instrument.Lot);
        var sells = Allocate(sellLevels, volume, instrument.Lot);

        // Pair the two allocation lists from the front.
        int b = 0, s = 0;
        int buyLeft = buys.Count > 0 ? buys[0].Qty : 0;
        int sellLeft = sells.Count > 0 ? sells[0].Qty : 0;
        while (b < buys.Count && s < sells.Count)
        {
            int qty = Math.Min(buyLeft, sellLeft);
            _matcher.Trade(buys[b].Order, sells[s].Order, qty, price, 'A');
            buyLeft -= qty;
            sellLeft -= qty;
            if (buyLeft == 0 && ++b < buys.Count)
            {
                buyLeft = buys[b].Qty;
            }
            if (sellLeft == 0 && ++s < sells.Count)
            {
                sellLeft = sells[s].Qty;
            }
        }

        foreach (var fill in buys)
        {
            Settle(book, fill.Order, fill.Qty);
        }
        foreach (var fill in sells)
        {
            Settle(book, fill.Order, fill.Qty);
        }

        instrument.Last = price;
        instrument.Ref = price;
        var outside = new List<Order>();
        foreach (var order in book.AllOrders())
        {
            if (!instrument.InBand(order.Price))
            {
                outside.Add(order);
            }
        }
        outside.Sort((x, y) => x.Id.CompareTo(y.Id));
        foreach (var order in outside)
        {
            _engine.Cancel(order, "BAND");
        }
        return price;
    }

    private void Settle(OrderBook book, Order order, int filled)
    {
        int left = order.Qty - filled;
        if (left == 0)
        {
            book.SetQuantity(order, 0, 0);
            _engine.Retire(order);
            return;
        }
        int display = order.DisplaySize > 0 ? Math.Min(order.DisplaySize, left) : left;
        book.SetQuantity(order, left, display);
    }

    /// <summary>
    /// The auction price among the prices of the resting orders: most volume, then least imbalance,
    /// then nearest to the reference price, then the higher price. 0 when no price trades.
    /// </summary>
    private static int ChoosePrice(Instrument instrument, List<Level> bids, List<Level> asks, out long volume)
    {
        var prices = new SortedSet<int>();
        long buyAbove = 0;
        foreach (var level in bids)
        {
            prices.Add(level.Price);
            buyAbove += level.TotalQty;
        }
        foreach (var level in asks)
        {
            prices.Add(level.Price);
        }

        // Walk the candidate prices upwards. buyAbove is the buy quantity at or above the candidate,
        // sellBelow the sell quantity at or below it.
        int bidAt = bids.Count - 1;
        int askAt = 0;
        long sellBelow = 0;
        int best = 0;
        long bestVolume = 0;
        long bestImbalance = 0;
        foreach (int price in prices)
        {
            while (bidAt >= 0 && bids[bidAt].Price < price)
            {
                buyAbove -= bids[bidAt].TotalQty;
                bidAt--;
            }
            while (askAt < asks.Count && asks[askAt].Price <= price)
            {
                sellBelow += asks[askAt].TotalQty;
                askAt++;
            }
            long traded = Math.Min(buyAbove, sellBelow);
            if (traded == 0)
            {
                continue;
            }
            long imbalance = Math.Abs(buyAbove - sellBelow);
            bool better;
            if (best == 0 || traded != bestVolume)
            {
                better = best == 0 || traded > bestVolume;
            }
            else if (imbalance != bestImbalance)
            {
                better = imbalance < bestImbalance;
            }
            else
            {
                // Candidates come in ascending order, so on equal distance the later (higher) one wins.
                better = Math.Abs(price - instrument.Ref) <= Math.Abs(best - instrument.Ref);
            }
            if (better)
            {
                best = price;
                bestVolume = traded;
                bestImbalance = imbalance;
            }
        }
        volume = bestVolume;
        return best;
    }

    public readonly struct Allocation
    {
        public readonly Order Order;
        public readonly int Qty;

        public Allocation(Order order, int qty)
        {
            Order = order;
            Qty = qty;
        }
    }

    /// <summary>
    /// Shares <paramref name="volume"/> among the orders of the levels given (best price first).
    /// Levels are filled in price priority; the one level that cannot be filled completely is
    /// shared pro rata.
    /// </summary>
    private static List<Allocation> Allocate(List<Level> levels, long volume, int lot)
    {
        var result = new List<Allocation>();
        long left = volume;
        foreach (var level in levels)
        {
            if (left == 0)
            {
                break;
            }
            if (level.TotalQty <= left)
            {
                foreach (var order in level.Orders)
                {
                    result.Add(new Allocation(order, order.Qty));
                }
                left -= level.TotalQty;
                continue;
            }

            var orders = new List<Order>(level.Orders);
            var shares = new int[orders.Count];
            long given = 0;
            for (int i = 0; i < orders.Count; i++)
            {
                long share = left * orders[i].Qty / level.TotalQty;
                share -= share % lot;
                shares[i] = (int)share;
                given += share;
            }
            long spare = left - given;
            while (spare > 0)
            {
                for (int i = 0; i < orders.Count && spare > 0; i++)
                {
                    if (shares[i] < orders[i].Qty)
                    {
                        shares[i] += lot;
                        spare -= lot;
                    }
                }
            }
            for (int i = 0; i < orders.Count; i++)
            {
                if (shares[i] > 0)
                {
                    result.Add(new Allocation(orders[i], shares[i]));
                }
            }
            left = 0;
        }
        return result;
    }
}
