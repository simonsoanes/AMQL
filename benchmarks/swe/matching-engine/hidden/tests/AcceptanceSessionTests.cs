using Xunit;

namespace Exchange.Tests;

/// <summary>
/// Whole generated sessions. The expected event count and log hash come from the reference engine;
/// every event of the log has to match.
/// </summary>
public class AcceptanceSessionTests
{
    [Fact]
    public void PlainOrderSession() =>
        AcceptanceScripts.AssertDigest(561, 15866951810838180674UL, AcceptanceScripts.Run(AcceptanceScripts.Session(20UL, 300, new AcceptanceMix { Stop = 0, Iceberg = 0, Stp = 0, MinQty = 0, CancelAll = 0 })));

    [Fact]
    public void IcebergAndStopSession() =>
        AcceptanceScripts.AssertDigest(1026, 9001870739891135873UL, AcceptanceScripts.Run(AcceptanceScripts.Session(29UL, 500, new AcceptanceMix { Iceberg = 25, Stop = 20, Fok = 10, Stp = 0 })));

    [Fact]
    public void SelfTradePreventionSession() =>
        AcceptanceScripts.AssertDigest(902, 13312414183804845983UL, AcceptanceScripts.Run(AcceptanceScripts.Session(24UL, 500, new AcceptanceMix { Stp = 70 })));

    [Fact]
    public void AuctionSession() =>
        AcceptanceScripts.AssertDigest(1153, 7419514226658367179UL, AcceptanceScripts.Run(AcceptanceScripts.Session(23UL, 600, new AcceptanceMix { PhaseFlip = 7, Symbols = 2 })));

    [Fact]
    public void TightRiskSession() =>
        AcceptanceScripts.AssertDigest(1041, 2846802580594322200UL, AcceptanceScripts.Run(AcceptanceScripts.Session(27UL, 600, new AcceptanceMix { MaxPos = 400 })));

    [Fact]
    public void TwoSymbolSession() =>
        AcceptanceScripts.AssertDigest(1660, 11346086397714847677UL, AcceptanceScripts.Run(AcceptanceScripts.Session(23UL, 800, new AcceptanceMix { Symbols = 2 })));

    [Fact]
    public void EverythingSession() =>
        AcceptanceScripts.AssertDigest(2107, 10168930463935167863UL, AcceptanceScripts.Run(AcceptanceScripts.Session(32UL, 1000, new AcceptanceMix { Symbols = 2, Iceberg = 12, Stop = 14, Stp = 35, PhaseFlip = 3 })));

    /// <summary>About 49,000 commands on a book of 20,000 orders over 10,000 price levels with 7,000 waiting stops.</summary>
    [Fact]
    public void LargeSession() =>
        AcceptanceScripts.AssertDigest(90239, 1944030389651646269UL, AcceptanceScripts.Run(AcceptanceScripts.Large(7UL, 5000, 7000, 22000)));
}
