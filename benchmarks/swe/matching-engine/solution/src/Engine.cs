namespace Exchange;

/// <summary>
/// The exchange. Commands come in as text lines (docs/RULES.md); everything that happens is
/// written to the event log, in order.
/// </summary>
public sealed class Engine
{
    private readonly EventLog _log = new();
    private readonly RiskManager _risk = new();
    private readonly FeeSchedule _fees = new();
    private readonly OrderStore _store = new();
    private readonly Matcher _matcher;
    private readonly Auction _auction;
    private readonly Dictionary<string, Instrument> _symbols = new(StringComparer.Ordinal);
    private readonly List<Instrument> _symbolOrder = new();
    private readonly Dictionary<string, Account> _accounts = new(StringComparer.Ordinal);
    private long _seq;
    private int _now;

    public Engine()
    {
        _matcher = new Matcher(this, _log, _risk, _fees);
        _auction = new Auction(this, _log, _matcher);
    }

    /// <summary>The whole event log so far.</summary>
    public IReadOnlyList<string> Log => _log.Lines;

    /// <summary>Runs one command and returns the events it produced.</summary>
    public List<string> Submit(string line)
    {
        int before = _log.Count;
        var c = Command.Parse(line);
        switch (c.Verb)
        {
            case "SYMBOL": HandleSymbol(c); break;
            case "ACCOUNT": HandleAccount(c); break;
            case "TIER": _fees.SetTier(c.Int("vol"), c.Int("maker"), c.Int("taker")); break;
            case "NEW": HandleNew(c); break;
            case "CANCEL": HandleCancel(c); break;
            case "CANCELALL": HandleCancelAll(c); break;
            case "AMEND": HandleAmend(c); break;
            case "REPLACE": HandleReplace(c); break;
            case "TIME": HandleTime(c); break;
            case "QUERY": HandleQuery(c); break;
            case "OPEN":
            case "CALL":
            case "HALT":
            case "RESUME":
            case "CLOSE":
                HandlePhase(c);
                break;
            default:
                throw new FormatException($"unknown command '{c.Verb}'");
        }
        PublishBbo();
        var produced = new List<string>(_log.Count - before);
        for (int i = before; i < _log.Count; i++)
        {
            produced.Add(_log.Lines[i]);
        }
        return produced;
    }

    /// <summary>Runs a script, one command per line, and returns the whole log.</summary>
    public IReadOnlyList<string> Run(IEnumerable<string> lines)
    {
        foreach (string line in lines)
        {
            Submit(line);
        }
        return Log;
    }

    // ---------------------------------------------------------------- set-up

    private void HandleSymbol(Command c)
    {
        string symbol = c.Str("sym");
        if (_symbols.ContainsKey(symbol))
        {
            _log.RejectSymbol("SYMBOL", symbol, "DUPLICATE");
            return;
        }
        var instrument = new Instrument
        {
            Symbol = symbol, Tick = c.Int("tick"), Lot = c.Int("lot"), Ref = c.Int("ref"), Band = c.IntOr("band", 0),
        };
        _symbols[symbol] = instrument;
        _symbolOrder.Add(instrument);
    }

    private void HandleAccount(Command c)
    {
        string name = c.Str("acct");
        if (_accounts.ContainsKey(name))
        {
            _log.RejectAccount("ACCOUNT", name, "DUPLICATE");
            return;
        }
        _accounts[name] = new Account { Name = name, MaxQty = c.Int("maxqty"), MaxPos = c.Int("maxpos") };
    }

    // ---------------------------------------------------------------- new orders

    private void HandleNew(Command c)
    {
        int id = c.Int("id");
        if (!_symbols.TryGetValue(c.Str("sym"), out var instrument))
        {
            _log.Reject("NEW", id, "UNKNOWN_SYMBOL");
            return;
        }
        if (!_accounts.TryGetValue(c.Str("acct"), out var account))
        {
            _log.Reject("NEW", id, "UNKNOWN_ACCOUNT");
            return;
        }
        if (_store.IsUsed(id))
        {
            _log.Reject("NEW", id, "DUPLICATE_ID");
            return;
        }

        Side side = c.SideArg();
        OrderType type = c.TypeArg();
        TimeInForce? givenTif = c.TifArg();
        PostMode post = c.PostArg();
        StpMode stp = c.StpArg();
        string? reason = Validation.Combination(c, type, givenTif, post, stp)
                         ?? Validation.Quantities(c, instrument)
                         ?? Validation.Prices(c, instrument);
        TimeInForce tif = givenTif ?? (type == OrderType.Market ? TimeInForce.Ioc : TimeInForce.Gtc);
        if (reason is null && tif == TimeInForce.Gtd && c.Int("exp") < _now)
        {
            reason = "BAD_EXPIRY";
        }
        reason ??= Validation.PhaseAllows(instrument, type, tif, c.Has("minq"));
        if (reason is not null)
        {
            _log.Reject("NEW", id, reason);
            return;
        }

        int qty = c.Int("qty");
        int price = c.IntOr("px", 0);
        int stop = c.IntOr("stop", 0);
        bool isStop = type == OrderType.Stop || type == OrderType.StopLimit;
        if (price != 0 && !instrument.InBand(price))
        {
            reason = "BAND";
        }
        else if (isStop && instrument.Last != 0 && (side == Side.Buy ? instrument.Last >= stop : instrument.Last <= stop))
        {
            reason = "STOP_TRIGGERED";
        }
        else if (qty > account.MaxQty)
        {
            reason = "MAX_QTY";
        }
        else if (!isStop && !_risk.Allows(account, instrument, side, qty))
        {
            reason = "RISK";
        }
        int slid = 0;
        if (reason is null && post != PostMode.None && instrument.Phase == Phase.Continuous && WouldCross(instrument, side, price))
        {
            slid = post == PostMode.Slide ? SlidPrice(instrument, side) : 0;
            if (slid == 0)
            {
                reason = "POST_WOULD_CROSS";
            }
        }
        if (reason is not null)
        {
            _log.Reject("NEW", id, reason);
            return;
        }

        var order = new Order
        {
            Id = id, Account = account, Instrument = instrument, Side = side, Type = type, Tif = tif, Post = post, Stp = stp,
            Price = price, StopPrice = stop, Expiry = c.IntOr("exp", 0), DisplaySize = c.IntOr("disp", 0),
            MinQty = c.IntOr("minq", 0), OriginalQty = qty, Qty = qty, Seq = ++_seq,
        };
        _store.Register(order);
        _log.Ack(id);
        if (isStop)
        {
            order.PendingStop = true;
            instrument.Stops.Add(order);
            return;
        }
        _risk.Count(order);
        if (slid != 0)
        {
            order.Price = slid;
            _log.Slide(id, slid);
        }
        if (instrument.Phase == Phase.Call)
        {
            Rest(order);
            return;
        }
        if (order.Tif == TimeInForce.Fok && _matcher.Available(order, order.Qty) < order.Qty)
        {
            Cancel(order, "FOK");
            return;
        }
        if (order.MinQty > 0 && _matcher.Available(order, order.MinQty) < order.MinQty)
        {
            Cancel(order, "MINQTY");
            return;
        }
        bool traded = Enter(order);
        Cascade(instrument, traded);
    }

    private static bool WouldCross(Instrument instrument, Side side, int price)
    {
        var best = instrument.Book.Best(side == Side.Buy ? Side.Sell : Side.Buy);
        if (best is null)
        {
            return false;
        }
        return side == Side.Buy ? price >= best.Price : price <= best.Price;
    }

    /// <summary>One tick away from the best opposite price, or 0 when that is not a valid price.</summary>
    private static int SlidPrice(Instrument instrument, Side side)
    {
        var best = instrument.Book.Best(side == Side.Buy ? Side.Sell : Side.Buy)!;
        int price = side == Side.Buy ? best.Price - instrument.Tick : best.Price + instrument.Tick;
        return price > 0 && instrument.InBand(price) ? price : 0;
    }

    /// <summary>
    /// Matches an order against the book and deals with what is left of it. Returns true when it
    /// traded. The caller runs the stop cascade.
    /// </summary>
    private bool Enter(Order order)
    {
        bool traded = _matcher.Sweep(order) > 0;
        if (!order.Live)
        {
            return traded;
        }
        if (order.Qty == 0)
        {
            Retire(order);
        }
        else if (order.Type == OrderType.Market)
        {
            Cancel(order, "MARKET");
        }
        else if (order.Tif == TimeInForce.Ioc)
        {
            Cancel(order, "IOC");
        }
        else if (order.Tif == TimeInForce.Fok)
        {
            Cancel(order, "FOK");
        }
        else
        {
            Rest(order);
        }
        return traded;
    }

    private void Rest(Order order)
    {
        order.Display = order.DisplaySize > 0 ? Math.Min(order.DisplaySize, order.Qty) : order.Qty;
        order.Instrument.Book.Add(order);
    }

    // ---------------------------------------------------------------- stops

    /// <summary>
    /// Triggers stops after trading. Triggered stops wait in a queue and are entered one by one;
    /// stops triggered by their trades join the back of the queue.
    /// </summary>
    private void Cascade(Instrument instrument, bool traded)
    {
        if (!traded || instrument.Phase != Phase.Continuous)
        {
            return;
        }
        var queue = new Queue<Order>();
        Detect(instrument, queue);
        while (queue.Count > 0)
        {
            var order = queue.Dequeue();
            if (EnterTriggered(order))
            {
                Detect(instrument, queue);
            }
        }
    }

    private void Detect(Instrument instrument, Queue<Order> queue)
    {
        foreach (var order in instrument.Stops.TakeTriggered(instrument.Last))
        {
            order.PendingStop = false;
            _log.Trigger(order.Id);
            queue.Enqueue(order);
        }
    }

    private bool EnterTriggered(Order order)
    {
        var instrument = order.Instrument;
        if (order.Type == OrderType.StopLimit && !instrument.InBand(order.Price))
        {
            Cancel(order, "BAND");
            return false;
        }
        if (!_risk.Allows(order.Account, instrument, order.Side, order.Qty))
        {
            Cancel(order, "RISK");
            return false;
        }
        order.Type = order.Type == OrderType.Stop ? OrderType.Market : OrderType.Limit;
        _risk.Count(order);
        return Enter(order);
    }

    // ---------------------------------------------------------------- leaving the market

    /// <summary>Reports the cancellation of what is open of an order and removes the order.</summary>
    public void Cancel(Order order, string reason)
    {
        _log.Cancel(order.Id, order.Qty, reason);
        Retire(order);
    }

    /// <summary>Removes an order from the book, the stop book and the indexes, without an event.</summary>
    public void Retire(Order order)
    {
        if (order.PendingStop)
        {
            order.Instrument.Stops.Remove(order);
            order.PendingStop = false;
        }
        if (order.Level is not null)
        {
            order.Instrument.Book.Remove(order);
        }
        _risk.Uncount(order);
        _store.Unregister(order);
    }

    private void HandleCancel(Command c)
    {
        int id = c.Int("id");
        var order = _store.Find(id);
        if (order is null)
        {
            _log.Reject("CANCEL", id, "UNKNOWN_ORDER");
            return;
        }
        Cancel(order, "USER");
    }

    private void HandleCancelAll(Command c)
    {
        string name = c.Str("acct");
        if (!_accounts.TryGetValue(name, out var account))
        {
            _log.RejectAccount("CANCELALL", name, "UNKNOWN_ACCOUNT");
            return;
        }
        string? symbol = c.Has("sym") ? c.Str("sym") : null;
        if (symbol is not null && !_symbols.ContainsKey(symbol))
        {
            _log.RejectAccount("CANCELALL", name, "UNKNOWN_SYMBOL");
            return;
        }
        foreach (var order in _store.OfAccount(account, symbol))
        {
            Cancel(order, "USER");
        }
    }

    // ---------------------------------------------------------------- amend and replace

    private void HandleAmend(Command c)
    {
        int id = c.Int("id");
        var order = _store.Find(id);
        string? reason = null;
        if (order is null)
        {
            _log.Reject("AMEND", id, "UNKNOWN_ORDER");
            return;
        }
        var instrument = order.Instrument;
        int newPrice = c.IntOr("px", order.Price);
        int newQty = c.IntOr("qty", order.Qty);
        int slid = 0;
        if (order.PendingStop)
        {
            reason = "NOT_AMENDABLE";
        }
        else if (instrument.Phase == Phase.Halt)
        {
            reason = "BAD_PHASE";
        }
        else if (!Validation.IsQuantity(newQty, instrument))
        {
            reason = "BAD_QTY";
        }
        else if (!Validation.IsPrice(newPrice, instrument))
        {
            reason = "BAD_PRICE";
        }
        else if (newPrice == order.Price && newQty == order.Qty)
        {
            reason = "NO_CHANGE";
        }
        else if (!instrument.InBand(newPrice))
        {
            reason = "BAND";
        }
        else if (newQty > order.Qty && newQty > order.Account.MaxQty)
        {
            reason = "MAX_QTY";
        }
        else if (newQty > order.Qty && !_risk.Allows(order.Account, instrument, order.Side, newQty - order.Qty))
        {
            reason = "RISK";
        }
        else if (order.Post != PostMode.None && newPrice != order.Price && instrument.Phase == Phase.Continuous &&
                 WouldCross(instrument, order.Side, newPrice))
        {
            slid = order.Post == PostMode.Slide ? SlidPrice(instrument, order.Side) : 0;
            if (slid == 0)
            {
                reason = "POST_WOULD_CROSS";
            }
        }
        if (reason is not null)
        {
            _log.Reject("AMEND", id, reason);
            return;
        }

        _log.Amended(id, newPrice, newQty);
        if (newPrice == order.Price && newQty < order.Qty)
        {
            // A pure reduction keeps the place in the queue; the hidden part shrinks first.
            _risk.Adjust(order, newQty - order.Qty);
            instrument.Book.SetQuantity(order, newQty, Math.Min(order.Display, newQty));
            order.OriginalQty = newQty;
            return;
        }

        // A new price or a larger quantity: the order leaves the book and comes back as a new arrival.
        instrument.Book.Remove(order);
        _risk.Adjust(order, newQty - order.Qty);
        order.Qty = newQty;
        order.OriginalQty = newQty;
        order.Price = newPrice;
        if (slid != 0)
        {
            order.Price = slid;
            _log.Slide(id, slid);
        }
        if (instrument.Phase == Phase.Call)
        {
            Rest(order);
            return;
        }
        bool traded = Enter(order);
        Cascade(instrument, traded);
    }

    private void HandleReplace(Command c)
    {
        int id = c.Int("id");
        int newId = c.Int("newid");
        var old = _store.Find(id);
        if (old is null)
        {
            _log.Reject("REPLACE", id, "UNKNOWN_ORDER");
            return;
        }
        var instrument = old.Instrument;
        var account = old.Account;
        int newPrice = c.IntOr("px", old.Price);
        int total = c.Int("qty");
        int open = total - old.Filled;
        string? reason = null;
        int slid = 0;
        if (old.PendingStop)
        {
            reason = "NOT_AMENDABLE";
        }
        else if (_store.IsUsed(newId))
        {
            reason = "DUPLICATE_ID";
        }
        else if (instrument.Phase == Phase.Halt)
        {
            reason = "BAD_PHASE";
        }
        else if (!Validation.IsQuantity(total, instrument))
        {
            reason = "BAD_QTY";
        }
        else if (!Validation.IsPrice(newPrice, instrument))
        {
            reason = "BAD_PRICE";
        }
        else if (open <= 0)
        {
            reason = "OVERFILLED";
        }
        else if (!instrument.InBand(newPrice))
        {
            reason = "BAND";
        }
        else if (open > account.MaxQty)
        {
            reason = "MAX_QTY";
        }
        else if (!_risk.Allows(account, instrument, old.Side, (long)open - old.Qty))
        {
            reason = "RISK";
        }
        else if (old.Post != PostMode.None && instrument.Phase == Phase.Continuous && WouldCross(instrument, old.Side, newPrice))
        {
            slid = old.Post == PostMode.Slide ? SlidPrice(instrument, old.Side) : 0;
            if (slid == 0)
            {
                reason = "POST_WOULD_CROSS";
            }
        }
        if (reason is not null)
        {
            _log.Reject("REPLACE", id, reason);
            return;
        }

        Cancel(old, "REPLACED");
        var order = new Order
        {
            Id = newId, Account = account, Instrument = instrument, Side = old.Side, Type = OrderType.Limit, Tif = old.Tif,
            Post = old.Post, Stp = old.Stp, Price = newPrice, Expiry = old.Expiry, DisplaySize = old.DisplaySize,
            OriginalQty = open, Qty = open, Filled = old.Filled, Seq = ++_seq,
        };
        _store.Register(order);
        _log.Ack(newId);
        _risk.Count(order);
        if (slid != 0)
        {
            order.Price = slid;
            _log.Slide(newId, slid);
        }
        if (instrument.Phase == Phase.Call)
        {
            Rest(order);
            return;
        }
        bool traded = Enter(order);
        Cascade(instrument, traded);
    }

    // ---------------------------------------------------------------- session

    private void HandleTime(Command c)
    {
        int t = c.Int("t");
        if (t < _now)
        {
            _log.RejectPlain("TIME", "BAD_TIME");
            return;
        }
        _now = t;
        foreach (var order in _store.Expired(_now))
        {
            Cancel(order, "EXPIRED");
        }
    }

    private void HandleQuery(Command c)
    {
        string name = c.Str("acct");
        if (!_accounts.TryGetValue(name, out var account))
        {
            _log.RejectAccount("QUERY", name, "UNKNOWN_ACCOUNT");
            return;
        }
        _log.AccountSummary(account);
        foreach (var instrument in _symbolOrder)
        {
            _log.Position(account, instrument.Symbol, account.For(instrument));
        }
    }

    private void HandlePhase(Command c)
    {
        string symbol = c.Str("sym");
        if (!_symbols.TryGetValue(symbol, out var instrument))
        {
            _log.RejectSymbol(c.Verb, symbol, "UNKNOWN_SYMBOL");
            return;
        }
        Phase phase = instrument.Phase;
        bool allowed = c.Verb switch
        {
            "OPEN" => phase == Phase.Call,
            "CALL" => phase == Phase.Continuous,
            "HALT" => phase == Phase.Continuous,
            "RESUME" => phase == Phase.Halt,
            _ => phase != Phase.Closed,
        };
        if (!allowed)
        {
            _log.RejectSymbol(c.Verb, symbol, "BAD_PHASE");
            return;
        }
        switch (c.Verb)
        {
            case "OPEN":
                int price = _auction.Uncross(instrument);
                SetPhase(instrument, Phase.Continuous);
                Cascade(instrument, price != 0);
                break;
            case "CALL":
                SetPhase(instrument, Phase.Call);
                break;
            case "HALT":
                SetPhase(instrument, Phase.Halt);
                break;
            case "RESUME":
                SetPhase(instrument, Phase.Continuous);
                break;
            default:
                if (phase == Phase.Call)
                {
                    _auction.Uncross(instrument);
                }
                var left = instrument.Book.AllOrders();
                left.AddRange(instrument.Stops.AllOrders());
                left.Sort((x, y) => x.Id.CompareTo(y.Id));
                foreach (var order in left)
                {
                    Cancel(order, "CLOSE");
                }
                SetPhase(instrument, Phase.Closed);
                break;
        }
    }

    private void SetPhase(Instrument instrument, Phase phase)
    {
        instrument.Phase = phase;
        _log.PhaseChange(instrument.Symbol, phase);
    }

    // ---------------------------------------------------------------- market data

    /// <summary>Reports the best bid and ask of every symbol whose top of book changed.</summary>
    private void PublishBbo()
    {
        foreach (var instrument in _symbolOrder)
        {
            var bid = instrument.Book.Best(Side.Buy);
            var ask = instrument.Book.Best(Side.Sell);
            string sides = "bid=" + (bid is null ? "-" : bid.Price + "x" + bid.DisplayQty) +
                           " ask=" + (ask is null ? "-" : ask.Price + "x" + ask.DisplayQty);
            if (sides != instrument.PublishedBbo)
            {
                instrument.PublishedBbo = sides;
                _log.Bbo(instrument.Symbol, sides);
            }
        }
    }
}
