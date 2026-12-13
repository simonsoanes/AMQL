using Xunit;

namespace Exchange.Tests;

public class EngineTests
{
    private static Engine Open(params string[] extra)
    {
        var engine = new Engine();
        engine.Submit("SYMBOL sym=X tick=1 lot=1 ref=100 band=20");
        engine.Submit("ACCOUNT acct=A maxqty=1000 maxpos=1000");
        engine.Submit("ACCOUNT acct=B maxqty=1000 maxpos=1000");
        engine.Submit("ACCOUNT acct=C maxqty=1000 maxpos=1000");
        foreach (string line in extra)
        {
            engine.Submit(line);
        }
        engine.Submit("OPEN sym=X");
        return engine;
    }

    private static void Expect(Engine engine, string command, params string[] events) =>
        Assert.Equal(events, engine.Submit(command).ToArray());

    [Fact]
    public void LimitOrdersTradeAtTheRestingPrice()
    {
        var engine = Open();
        Expect(engine, "NEW id=1 acct=A sym=X side=S px=101 qty=10", "ACK id=1", "BBO sym=X bid=- ask=101x10");
        Expect(engine, "NEW id=2 acct=B sym=X side=B px=103 qty=4",
            "ACK id=2",
            "TRADE sym=X px=101 qty=4 buy=2 sell=1 aggr=B bfee=0 sfee=0",
            "BBO sym=X bid=- ask=101x6");
        Expect(engine, "NEW id=3 acct=B sym=X side=B px=101 qty=10",
            "ACK id=3",
            "TRADE sym=X px=101 qty=6 buy=3 sell=1 aggr=B bfee=0 sfee=0",
            "BBO sym=X bid=101x4 ask=-");
    }

    [Fact]
    public void PriceThenTimePriority()
    {
        var engine = Open();
        engine.Submit("NEW id=1 acct=A sym=X side=B px=99 qty=5");
        engine.Submit("NEW id=2 acct=B sym=X side=B px=100 qty=5");
        engine.Submit("NEW id=3 acct=A sym=X side=B px=100 qty=5");
        Expect(engine, "NEW id=4 acct=C sym=X side=S px=99 qty=12",
            "ACK id=4",
            "TRADE sym=X px=100 qty=5 buy=2 sell=4 aggr=S bfee=0 sfee=0",
            "TRADE sym=X px=100 qty=5 buy=3 sell=4 aggr=S bfee=0 sfee=0",
            "TRADE sym=X px=99 qty=2 buy=1 sell=4 aggr=S bfee=0 sfee=0",
            "BBO sym=X bid=99x3 ask=-");
    }

    [Fact]
    public void MarketAndIocCancelWhatIsLeft()
    {
        var engine = Open();
        engine.Submit("NEW id=1 acct=A sym=X side=S px=101 qty=10");
        Expect(engine, "NEW id=2 acct=B sym=X side=B type=MARKET qty=15",
            "ACK id=2",
            "TRADE sym=X px=101 qty=10 buy=2 sell=1 aggr=B bfee=0 sfee=0",
            "CANCEL id=2 qty=5 reason=MARKET",
            "BBO sym=X bid=- ask=-");
        Expect(engine, "NEW id=3 acct=B sym=X side=B px=100 qty=15 tif=IOC", "ACK id=3", "CANCEL id=3 qty=15 reason=IOC");
        Expect(engine, "NEW id=4 acct=B sym=X side=B px=100 qty=15 tif=FOK", "ACK id=4", "CANCEL id=4 qty=15 reason=FOK");
    }

    [Fact]
    public void AnIcebergShowsOneSliceAtATime()
    {
        var engine = Open();
        Expect(engine, "NEW id=1 acct=A sym=X side=S px=100 qty=25 disp=10", "ACK id=1", "BBO sym=X bid=- ask=100x10");
        Expect(engine, "NEW id=2 acct=B sym=X side=B px=100 qty=10",
            "ACK id=2",
            "TRADE sym=X px=100 qty=10 buy=2 sell=1 aggr=B bfee=0 sfee=0",
            "REFRESH id=1 qty=10");
        Expect(engine, "NEW id=3 acct=B sym=X side=B px=100 qty=12",
            "ACK id=3",
            "TRADE sym=X px=100 qty=10 buy=3 sell=1 aggr=B bfee=0 sfee=0",
            "REFRESH id=1 qty=5",
            "TRADE sym=X px=100 qty=2 buy=3 sell=1 aggr=B bfee=0 sfee=0",
            "BBO sym=X bid=- ask=100x3");
    }

    [Fact]
    public void AStopWaitsForItsTrigger()
    {
        var engine = Open();
        engine.Submit("NEW id=1 acct=A sym=X side=S px=101 qty=10");
        engine.Submit("NEW id=2 acct=A sym=X side=S px=102 qty=10");
        Expect(engine, "NEW id=3 acct=B sym=X side=B type=STOP stop=101 qty=4", "ACK id=3");
        Expect(engine, "NEW id=4 acct=C sym=X side=B px=101 qty=10",
            "ACK id=4",
            "TRADE sym=X px=101 qty=10 buy=4 sell=1 aggr=B bfee=0 sfee=0",
            "TRIGGER id=3",
            "TRADE sym=X px=102 qty=4 buy=3 sell=2 aggr=B bfee=0 sfee=0",
            "BBO sym=X bid=- ask=102x6");
        Expect(engine, "NEW id=5 acct=B sym=X side=B type=STOP stop=102 qty=4", "REJECT NEW id=5 reason=STOP_TRIGGERED");
    }

    [Fact]
    public void TheOpeningAuctionTradesAtOnePrice()
    {
        var engine = new Engine();
        engine.Submit("SYMBOL sym=X tick=1 lot=1 ref=100 band=20");
        engine.Submit("ACCOUNT acct=A maxqty=1000 maxpos=1000");
        engine.Submit("ACCOUNT acct=B maxqty=1000 maxpos=1000");
        engine.Submit("NEW id=1 acct=A sym=X side=B px=102 qty=10");
        engine.Submit("NEW id=2 acct=A sym=X side=B px=100 qty=10");
        Expect(engine, "NEW id=3 acct=B sym=X side=S px=99 qty=15", "ACK id=3", "BBO sym=X bid=102x10 ask=99x15");
        var events = engine.Submit("OPEN sym=X");
        Assert.Contains("UNCROSS sym=X px=100 qty=15", events);
        Assert.Contains("PHASE sym=X phase=CONT", events);
        Assert.Equal(new[]
        {
            "TRADE sym=X px=100 qty=10 buy=1 sell=3 aggr=A bfee=0 sfee=0",
            "TRADE sym=X px=100 qty=5 buy=2 sell=3 aggr=A bfee=0 sfee=0",
        }, events.Where(e => e.StartsWith("TRADE")).ToArray());
        Assert.Equal("BBO sym=X bid=100x5 ask=-", events[events.Count - 1]);
    }

    [Fact]
    public void CancelAndAmend()
    {
        var engine = Open();
        engine.Submit("NEW id=1 acct=A sym=X side=B px=100 qty=30");
        engine.Submit("NEW id=2 acct=B sym=X side=B px=100 qty=30");
        Expect(engine, "AMEND id=1 qty=10", "AMENDED id=1 px=100 qty=10", "BBO sym=X bid=100x40 ask=-");
        Expect(engine, "NEW id=3 acct=C sym=X side=S px=100 qty=5",
            "ACK id=3",
            "TRADE sym=X px=100 qty=5 buy=1 sell=3 aggr=S bfee=0 sfee=0",
            "BBO sym=X bid=100x35 ask=-");
        Expect(engine, "AMEND id=1 px=99", "AMENDED id=1 px=99 qty=5", "BBO sym=X bid=100x30 ask=-");
        Expect(engine, "CANCEL id=2", "CANCEL id=2 qty=30 reason=USER", "BBO sym=X bid=99x5 ask=-");
        Expect(engine, "CANCEL id=2", "REJECT CANCEL id=2 reason=UNKNOWN_ORDER");
        Expect(engine, "AMEND id=1 px=99 qty=5", "REJECT AMEND id=1 reason=NO_CHANGE");
    }

    [Theory]
    [InlineData("NEW id=1 acct=A sym=Q side=B px=100 qty=10", "UNKNOWN_SYMBOL")]
    [InlineData("NEW id=1 acct=Q sym=X side=B px=100 qty=10", "UNKNOWN_ACCOUNT")]
    [InlineData("NEW id=9 acct=A sym=X side=B px=100 qty=10", "DUPLICATE_ID")]
    [InlineData("NEW id=1 acct=A sym=X side=B type=MARKET px=100 qty=10", "BAD_COMBINATION")]
    [InlineData("NEW id=1 acct=A sym=X side=B px=100 qty=10 tif=IOC post=REJECT", "BAD_COMBINATION")]
    [InlineData("NEW id=1 acct=A sym=X side=B px=100 qty=10 exp=5", "BAD_COMBINATION")]
    [InlineData("NEW id=1 acct=A sym=X side=B px=100 qty=0", "BAD_QTY")]
    [InlineData("NEW id=1 acct=A sym=X side=B px=100 qty=10 disp=20", "BAD_QTY")]
    [InlineData("NEW id=1 acct=A sym=X side=B px=-5 qty=10", "BAD_PRICE")]
    [InlineData("NEW id=1 acct=A sym=X side=B px=121 qty=10", "BAND")]
    [InlineData("NEW id=1 acct=A sym=X side=B px=100 qty=1001", "MAX_QTY")]
    public void RejectedOrders(string command, string reason)
    {
        var engine = Open();
        engine.Submit("NEW id=9 acct=A sym=X side=B px=90 qty=1");
        Expect(engine, command, "REJECT NEW id=" + (reason == "DUPLICATE_ID" ? 9 : 1) + " reason=" + reason);
    }

    [Fact]
    public void FeesOnAWholeNumber()
    {
        var engine = Open("TIER vol=0 maker=-2 taker=5");
        engine.Submit("NEW id=1 acct=A sym=X side=S px=100 qty=100");
        Expect(engine, "NEW id=2 acct=B sym=X side=B px=100 qty=100",
            "ACK id=2",
            "TRADE sym=X px=100 qty=100 buy=2 sell=1 aggr=B bfee=5 sfee=-2",
            "BBO sym=X bid=- ask=-");
        Expect(engine, "QUERY acct=B", "ACCOUNT acct=B vol=100 fees=5", "POSITION acct=B sym=X pos=100 buy=0 sell=0");
        Expect(engine, "QUERY acct=A", "ACCOUNT acct=A vol=100 fees=-2", "POSITION acct=A sym=X pos=-100 buy=0 sell=0");
    }

    [Fact]
    public void GoodTillDateOrdersExpire()
    {
        var engine = Open();
        Expect(engine, "NEW id=1 acct=A sym=X side=B px=100 qty=10 tif=GTD exp=10", "ACK id=1", "BBO sym=X bid=100x10 ask=-");
        Expect(engine, "TIME t=5");
        Expect(engine, "TIME t=20", "CANCEL id=1 qty=10 reason=EXPIRED", "BBO sym=X bid=- ask=-");
        Expect(engine, "TIME t=19", "REJECT TIME reason=BAD_TIME");
    }

    [Fact]
    public void ThePositionLimitCountsOpenOrders()
    {
        var engine = new Engine();
        engine.Submit("SYMBOL sym=X tick=1 lot=1 ref=100");
        engine.Submit("ACCOUNT acct=A maxqty=100 maxpos=150");
        engine.Submit("ACCOUNT acct=B maxqty=100 maxpos=150");
        engine.Submit("OPEN sym=X");
        engine.Submit("NEW id=1 acct=A sym=X side=B px=100 qty=100");
        Expect(engine, "NEW id=2 acct=A sym=X side=B px=99 qty=60", "REJECT NEW id=2 reason=RISK");
        Expect(engine, "NEW id=3 acct=B sym=X side=S px=100 qty=100",
            "ACK id=3",
            "TRADE sym=X px=100 qty=100 buy=1 sell=3 aggr=S bfee=0 sfee=0",
            "BBO sym=X bid=- ask=-");
        Expect(engine, "NEW id=4 acct=A sym=X side=B px=99 qty=60", "REJECT NEW id=4 reason=RISK");
        Expect(engine, "NEW id=5 acct=A sym=X side=B px=99 qty=50", "ACK id=5", "BBO sym=X bid=99x50 ask=-");
        Expect(engine, "QUERY acct=A", "ACCOUNT acct=A vol=100 fees=0", "POSITION acct=A sym=X pos=100 buy=50 sell=0");
    }

    [Fact]
    public void AHaltStopsOrderEntry()
    {
        var engine = Open();
        engine.Submit("NEW id=1 acct=A sym=X side=B px=100 qty=10");
        Expect(engine, "HALT sym=X", "PHASE sym=X phase=HALT");
        Expect(engine, "NEW id=2 acct=A sym=X side=B px=100 qty=10", "REJECT NEW id=2 reason=BAD_PHASE");
        Expect(engine, "OPEN sym=X", "REJECT OPEN sym=X reason=BAD_PHASE");
        Expect(engine, "RESUME sym=X", "PHASE sym=X phase=CONT");
        Expect(engine, "CLOSE sym=X", "CANCEL id=1 qty=10 reason=CLOSE", "PHASE sym=X phase=CLOSED", "BBO sym=X bid=- ask=-");
    }

    [Fact]
    public void SelfTradePreventionCancelsTheRestingOrder()
    {
        var engine = Open();
        engine.Submit("NEW id=1 acct=A sym=X side=S px=100 qty=10 stp=CR");
        engine.Submit("NEW id=2 acct=B sym=X side=S px=100 qty=10");
        Expect(engine, "NEW id=3 acct=A sym=X side=B px=100 qty=10 stp=CR",
            "ACK id=3",
            "CANCEL id=1 qty=10 reason=STP",
            "TRADE sym=X px=100 qty=10 buy=3 sell=2 aggr=B bfee=0 sfee=0",
            "BBO sym=X bid=- ask=-");
    }

    [Fact]
    public void MalformedCommandsThrow()
    {
        var engine = Open();
        Assert.Throws<FormatException>(() => engine.Submit("NEW id=x acct=A sym=X side=B px=100 qty=10"));
        Assert.Throws<FormatException>(() => engine.Submit("NEW id=1 acct=A sym=X side=Q px=100 qty=10"));
        Assert.Throws<FormatException>(() => engine.Submit("FROB id=1"));
        Assert.Throws<FormatException>(() => engine.Submit(""));
    }
}
