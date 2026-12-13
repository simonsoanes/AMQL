namespace Exchange;

/// <summary>Positions and the pre-trade position limit.</summary>
public sealed class RiskManager
{
    /// <summary>
    /// True when the account may add <paramref name="qty"/> of open quantity on this side:
    /// the position it would have if all its open orders on that side traded stays within MaxPos.
    /// </summary>
    public bool Allows(Account account, Instrument instrument, Side side, long qty)
    {
        var record = account.For(instrument);
        if (side == Side.Buy)
        {
            return record.Position + record.OpenBuy + qty <= account.MaxPos;
        }
        return -record.Position + record.OpenSell + qty <= account.MaxPos;
    }

    /// <summary>Starts counting an order's open quantity.</summary>
    public void Count(Order order)
    {
        order.Counted = true;
        Adjust(order, order.Qty);
    }

    /// <summary>Stops counting an order (it left the market with <c>order.Qty</c> still open).</summary>
    public void Uncount(Order order)
    {
        if (order.Counted)
        {
            Adjust(order, -order.Qty);
            order.Counted = false;
        }
    }

    /// <summary>Changes the counted open quantity of an order by <paramref name="delta"/>.</summary>
    public void Adjust(Order order, long delta)
    {
        if (!order.Counted)
        {
            return;
        }
        var record = order.Account.For(order.Instrument);
        if (order.Side == Side.Buy)
        {
            record.OpenBuy += delta;
        }
        else
        {
            record.OpenSell += delta;
        }
    }

    /// <summary>Books a fill into both positions. The orders' open totals are adjusted by the caller.</summary>
    public void OnFill(Order buy, Order sell, int qty)
    {
        buy.Account.For(buy.Instrument).Position += qty;
        sell.Account.For(sell.Instrument).Position -= qty;
    }
}
