namespace Exchange;

/// <summary>Static checks of a NEW command. Each returns a reject reason, or null when the check passes.</summary>
public static class Validation
{
    /// <summary>Which optional attributes go with which order type and time in force.</summary>
    public static string? Combination(Command c, OrderType type, TimeInForce? tif, PostMode post, StpMode stp)
    {
        bool hasPx = c.Has("px"), hasStop = c.Has("stop"), hasExp = c.Has("exp");
        bool hasDisp = c.Has("disp"), hasMinq = c.Has("minq");
        bool ok;
        switch (type)
        {
            case OrderType.Market:
                ok = !hasPx && !hasStop && !hasDisp && post == PostMode.None &&
                     (tif is null || tif == TimeInForce.Ioc || tif == TimeInForce.Fok);
                break;
            case OrderType.Limit:
                ok = hasPx && !hasStop;
                break;
            case OrderType.Stop:
                ok = hasStop && !hasPx && !hasDisp && !hasMinq && post == PostMode.None &&
                     (tif is null || tif == TimeInForce.Gtc || tif == TimeInForce.Gtd);
                break;
            default:
                ok = hasStop && hasPx && !hasDisp && !hasMinq && post == PostMode.None && tif != TimeInForce.Fok;
                break;
        }
        if (!ok)
        {
            return "BAD_COMBINATION";
        }
        if (hasExp != (tif == TimeInForce.Gtd))
        {
            return "BAD_COMBINATION";
        }
        bool restingTif = tif is null || tif == TimeInForce.Gtc || tif == TimeInForce.Gtd;
        if ((hasDisp || post != PostMode.None) && !restingTif)
        {
            return "BAD_COMBINATION";
        }
        if (hasMinq && (post != PostMode.None || tif == TimeInForce.Fok))
        {
            return "BAD_COMBINATION";
        }
        if ((stp == StpMode.CancelAggressor || stp == StpMode.DecrementBoth) && (hasMinq || tif == TimeInForce.Fok))
        {
            return "BAD_COMBINATION";
        }
        return null;
    }

    public static string? Quantities(Command c, Instrument instrument)
    {
        int qty = c.Int("qty");
        if (!IsQuantity(qty, instrument))
        {
            return "BAD_QTY";
        }
        if (c.Has("disp") && (!IsQuantity(c.Int("disp"), instrument) || c.Int("disp") > qty))
        {
            return "BAD_QTY";
        }
        if (c.Has("minq") && (!IsQuantity(c.Int("minq"), instrument) || c.Int("minq") > qty))
        {
            return "BAD_QTY";
        }
        return null;
    }

    public static string? Prices(Command c, Instrument instrument)
    {
        if (c.Has("px") && !IsPrice(c.Int("px"), instrument))
        {
            return "BAD_PRICE";
        }
        if (c.Has("stop") && !IsPrice(c.Int("stop"), instrument))
        {
            return "BAD_PRICE";
        }
        return null;
    }

    public static bool IsQuantity(int qty, Instrument instrument) => qty > 0 && qty % instrument.Lot == 0;

    public static bool IsPrice(int price, Instrument instrument) => price > 0 && price % instrument.Tick == 0;

    /// <summary>What a phase lets in. Stops may wait in a call phase; nothing that must trade at once may enter it.</summary>
    public static string? PhaseAllows(Instrument instrument, OrderType type, TimeInForce tif, bool hasMinQty)
    {
        if (instrument.Phase == Phase.Closed || instrument.Phase == Phase.Halt)
        {
            return "BAD_PHASE";
        }
        if (instrument.Phase == Phase.Call)
        {
            if (type == OrderType.Market || tif == TimeInForce.Ioc || tif == TimeInForce.Fok || hasMinQty)
            {
                return "BAD_PHASE";
            }
        }
        return null;
    }
}
