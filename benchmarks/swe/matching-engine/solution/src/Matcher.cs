namespace Exchange;

/// <summary>Continuous matching: an incoming (aggressor) order against the resting book.</summary>
public sealed class Matcher
{
    private readonly Engine _engine;
    private readonly EventLog _log;
    private readonly RiskManager _risk;
    private readonly FeeSchedule _fees;

    public Matcher(Engine engine, EventLog log, RiskManager risk, FeeSchedule fees)
    {
        _engine = engine;
        _log = log;
        _risk = risk;
        _fees = fees;
    }

    private static Side Opposite(Side side) => side == Side.Buy ? Side.Sell : Side.Buy;

    /// <summary>True when the aggressor may trade at this resting price.</summary>
    public static bool Acceptable(Order aggressor, int price)
    {
        if (aggressor.Type == OrderType.Market)
        {
            return true;
        }
        return aggressor.Side == Side.Buy ? price <= aggressor.Price : price >= aggressor.Price;
    }

    /// <summary>
    /// The quantity the aggressor could trade right now: the open quantity (hidden included) of
    /// the opposite orders at acceptable prices. Orders of its own account do not count when the
    /// aggressor has a self-trade prevention mode.
    /// </summary>
    public long Available(Order aggressor, long enough)
    {
        long total = 0;
        foreach (var level in aggressor.Instrument.Book.Levels(Opposite(aggressor.Side)))
        {
            if (!Acceptable(aggressor, level.Price) || total >= enough)
            {
                break;
            }
            if (aggressor.Stp == StpMode.None)
            {
                total += level.TotalQty;
                continue;
            }
            foreach (var resting in level.Orders)
            {
                if (resting.Account != aggressor.Account)
                {
                    total += resting.Qty;
                }
            }
        }
        return total;
    }

    /// <summary>
    /// Trades the aggressor against the book until it is done, the book has no acceptable price
    /// left, or self-trade prevention stops it. Returns the number of trades.
    /// </summary>
    public int Sweep(Order aggressor)
    {
        var book = aggressor.Instrument.Book;
        Side opposite = Opposite(aggressor.Side);
        int trades = 0;
        while (aggressor.Qty > 0)
        {
            var level = book.Best(opposite);
            if (level is null || !Acceptable(aggressor, level.Price))
            {
                break;
            }
            var resting = level.Front();
            if (aggressor.Stp != StpMode.None && resting.Account == aggressor.Account)
            {
                if (aggressor.Stp == StpMode.CancelResting)
                {
                    _engine.Cancel(resting, "STP");
                    continue;
                }
                if (aggressor.Stp == StpMode.CancelAggressor)
                {
                    _engine.Cancel(aggressor, "STP");
                    break;
                }
                int cut = Math.Min(aggressor.Qty, resting.Display);
                _log.StpDecrement(aggressor.Id, resting.Id, cut);
                _risk.Adjust(aggressor, -cut);
                _risk.Adjust(resting, -cut);
                aggressor.Qty -= cut;
                book.Fill(resting, cut);
                AfterDisplayReduced(resting);
                continue;
            }
            int qty = Math.Min(aggressor.Qty, resting.Display);
            if (aggressor.Side == Side.Buy)
            {
                Trade(aggressor, resting, qty, level.Price, 'B');
            }
            else
            {
                Trade(resting, aggressor, qty, level.Price, 'S');
            }
            trades++;
            aggressor.Qty -= qty;
            book.Fill(resting, qty);
            AfterDisplayReduced(resting);
        }
        return trades;
    }

    /// <summary>A resting order whose displayed quantity ran out is refreshed from its reserve or leaves.</summary>
    private void AfterDisplayReduced(Order resting)
    {
        if (resting.Display > 0)
        {
            return;
        }
        if (resting.Qty == 0)
        {
            _engine.Retire(resting);
            return;
        }
        var book = resting.Instrument.Book;
        book.SetQuantity(resting, resting.Qty, Math.Min(resting.DisplaySize, resting.Qty));
        book.MoveToBack(resting);
        _log.Refresh(resting.Id, resting.Display);
    }

    /// <summary>
    /// Books one fill: fees, volumes, positions, open totals, the last price and the TRADE event.
    /// The orders' own quantities are changed by the caller. <paramref name="aggressor"/> is 'B',
    /// 'S' or 'A' (auction: nobody is the maker).
    /// </summary>
    public void Trade(Order buy, Order sell, int qty, int price, char aggressor)
    {
        int buyRate = _fees.Rate(buy.Account.Volume, maker: aggressor == 'S');
        int sellRate = _fees.Rate(sell.Account.Volume, maker: aggressor == 'B');
        long buyFee = FeeSchedule.Fee(price, qty, buyRate);
        long sellFee = FeeSchedule.Fee(price, qty, sellRate);
        buy.Account.Volume += qty;
        sell.Account.Volume += qty;
        buy.Account.Fees += buyFee;
        sell.Account.Fees += sellFee;
        _risk.OnFill(buy, sell, qty);
        _risk.Adjust(buy, -qty);
        _risk.Adjust(sell, -qty);
        buy.Filled += qty;
        sell.Filled += qty;
        buy.Instrument.Last = price;
        _log.Trade(buy.Instrument.Symbol, price, qty, buy.Id, sell.Id, aggressor, buyFee, sellFee);
    }
}
