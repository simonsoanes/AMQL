namespace Exchange;

public enum Side { Buy, Sell }

public enum OrderType { Limit, Market, Stop, StopLimit }

public enum TimeInForce { Gtc, Ioc, Fok, Gtd }

public enum PostMode { None, Reject, Slide }

public enum StpMode { None, CancelResting, CancelAggressor, DecrementBoth }

public enum Phase { Call, Continuous, Halt, Closed }

/// <summary>One order. Quantities are what is still open, not what was entered.</summary>
public sealed class Order
{
    public int Id;
    public Account Account = null!;
    public Instrument Instrument = null!;
    public Side Side;
    public OrderType Type;
    public TimeInForce Tif;
    public PostMode Post;
    public StpMode Stp;

    /// <summary>Limit price; 0 for a market order.</summary>
    public int Price;
    public int StopPrice;
    public int Expiry;

    /// <summary>Iceberg peak size; 0 when the order is not an iceberg.</summary>
    public int DisplaySize;
    public int MinQty;

    /// <summary>Quantity entered (or last set by an amend).</summary>
    public int OriginalQty;

    /// <summary>Open quantity: displayed plus hidden.</summary>
    public int Qty;

    /// <summary>Displayed part of <see cref="Qty"/> while the order rests.</summary>
    public int Display;

    /// <summary>Quantity traded so far (carried over a REPLACE).</summary>
    public int Filled;

    /// <summary>Acceptance sequence number (the order of the ACK events).</summary>
    public long Seq;

    public bool Live;

    /// <summary>A stop or stop-limit order that has not been triggered yet.</summary>
    public bool PendingStop;

    /// <summary>The open quantity is included in the account's open-order totals.</summary>
    public bool Counted;

    /// <summary>The price level the order rests in, or null when it is not in the book.</summary>
    public Level? Level;
    public LinkedListNode<Order>? Node;
}

public sealed class PositionRecord
{
    public long Position;
    public long OpenBuy;
    public long OpenSell;
}

public sealed class Account
{
    public string Name = "";
    public long MaxQty;
    public long MaxPos;

    /// <summary>Quantity traded in this session, over every symbol, both sides.</summary>
    public long Volume;

    /// <summary>Fees charged so far (rebates make it smaller).</summary>
    public long Fees;

    public readonly Dictionary<string, PositionRecord> Positions = new();

    public PositionRecord For(Instrument instrument)
    {
        if (!Positions.TryGetValue(instrument.Symbol, out var record))
        {
            record = new PositionRecord();
            Positions[instrument.Symbol] = record;
        }
        return record;
    }
}

public sealed class Instrument
{
    public string Symbol = "";
    public int Tick;
    public int Lot;

    /// <summary>Reference price: the centre of the price band and the auction tie-break.</summary>
    public int Ref;

    /// <summary>Half-width of the price band; 0 switches the band off.</summary>
    public int Band;
    public Phase Phase = Phase.Call;

    /// <summary>Last trade price; 0 until the first trade.</summary>
    public int Last;

    public readonly OrderBook Book = new();
    public readonly StopBook Stops = new();
    public string PublishedBbo = "bid=- ask=-";

    public bool InBand(int price) => Band == 0 || (price >= Ref - Band && price <= Ref + Band);
}
