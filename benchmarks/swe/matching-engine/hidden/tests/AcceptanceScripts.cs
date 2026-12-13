using Xunit;

namespace Exchange.Tests;

/// <summary>A small fixed generator so the scripts are the same everywhere.</summary>
internal sealed class AcceptanceRng
{
    private ulong _state;

    public AcceptanceRng(ulong seed)
    {
        _state = seed * 2862933555777941757UL + 3037000493UL;
        Next(2);
        Next(2);
    }

    public int Next(int n)
    {
        _state = _state * 6364136223846793005UL + 1442695040888963407UL;
        return (int)((_state >> 33) % (ulong)n);
    }

    public bool Chance(int percent) => Next(100) < percent;
}

/// <summary>What a generated session contains, in percent of the commands or of the new orders.</summary>
internal sealed class AcceptanceMix
{
    // Share of the commands.
    public int Cancel = 8, Amend = 10, Replace = 5, CancelAll = 1, Query = 2, Time = 3, PhaseFlip = 2;

    // Share of the new orders.
    public int Stop = 10, Market = 6, Iceberg = 9, Ioc = 7, Fok = 5, Post = 6, MinQty = 3, Gtd = 9;

    // Share of the new orders that carry a self-trade prevention mode, and that are malformed on purpose.
    public int Stp = 25, Bad = 2;

    public int Symbols = 1;
    public int MaxPos = 1500;
    public bool Fees = true;
    public int Spread = 6;
}

internal static class AcceptanceScripts
{
    private sealed class Sym
    {
        public string Name = "";
        public int Tick, Lot, Mid, Ref, Band;
        public int Phase; // 0 call, 1 continuous, 2 halt
        public int ReopenAt = -1;
    }

    /// <summary>A whole trading session: set-up, opening auction, continuous trading with halts and intraday auctions, close.</summary>
    public static List<string> Session(ulong seed, int commands, AcceptanceMix mix)
    {
        var rng = new AcceptanceRng(seed);
        var lines = new List<string>(commands + 40);
        var syms = new List<Sym> { new Sym { Name = "X", Tick = 5, Lot = 10, Mid = 1000, Ref = 1000, Band = 100 } };
        lines.Add("SYMBOL sym=X tick=5 lot=10 ref=1000 band=100");
        if (mix.Symbols > 1)
        {
            syms.Add(new Sym { Name = "Y", Tick = 1, Lot = 1, Mid = 250 });
            lines.Add("SYMBOL sym=Y tick=1 lot=1 ref=250");
        }
        string[] accounts = { "A", "B", "C", "D" };
        lines.Add("ACCOUNT acct=A maxqty=1000 maxpos=" + mix.MaxPos);
        lines.Add("ACCOUNT acct=B maxqty=170 maxpos=" + mix.MaxPos);
        lines.Add("ACCOUNT acct=C maxqty=1000 maxpos=" + mix.MaxPos / 2);
        lines.Add("ACCOUNT acct=D maxqty=1000 maxpos=100000");
        if (mix.Fees)
        {
            lines.Add("TIER vol=0 maker=-3 taker=11");
            lines.Add("TIER vol=500 maker=-7 taker=8");
            lines.Add("TIER vol=3000 maker=-11 taker=4");
        }

        var issued = new List<int>();
        var passive = new List<int>();
        int counter = 0;
        int clock = 0;
        int openAt = 12 + rng.Next(12);
        int cut1 = mix.Cancel, cut2 = cut1 + mix.Amend, cut3 = cut2 + mix.Replace, cut4 = cut3 + mix.CancelAll;
        int cut5 = cut4 + mix.Query, cut6 = cut5 + mix.Time, cut7 = cut6 + mix.PhaseFlip;

        for (int i = 0; i < commands; i++)
        {
            var sym = syms[rng.Next(syms.Count)];
            if (i == openAt)
            {
                foreach (var s in syms)
                {
                    lines.Add("OPEN sym=" + s.Name);
                    s.Phase = 1;
                    s.Ref = s.Mid;
                }
                continue;
            }
            bool reopened = false;
            foreach (var s in syms)
            {
                if (s.ReopenAt == i)
                {
                    lines.Add((s.Phase == 2 ? "RESUME sym=" : "OPEN sym=") + s.Name);
                    if (s.Phase == 0)
                    {
                        // The auction price becomes the reference price; the mid is a fair guess of it.
                        s.Ref = s.Mid;
                    }
                    s.Phase = 1;
                    s.ReopenAt = -1;
                    reopened = true;
                }
            }
            if (reopened)
            {
                continue;
            }
            if (rng.Chance(10))
            {
                sym.Mid += (rng.Next(3) - 1) * sym.Tick;
            }

            int roll = rng.Next(100);
            if (roll < cut1)
            {
                lines.Add("CANCEL id=" + (rng.Chance(40) ? Recent(rng, passive) : Recent(rng, issued)));
            }
            else if (roll < cut2)
            {
                string line = "AMEND id=" + (rng.Chance(75) ? Recent(rng, passive) : Recent(rng, issued));
                int what = rng.Next(10);
                if (what < 7)
                {
                    line += " qty=" + sym.Lot * (1 + rng.Next(20));
                }
                if (what >= 4)
                {
                    line += " px=" + (sym.Mid + (rng.Next(2 * mix.Spread + 1) - mix.Spread) * sym.Tick);
                }
                lines.Add(line);
            }
            else if (roll < cut3)
            {
                string line = "REPLACE id=" + (rng.Chance(45) ? Recent(rng, passive) : Recent(rng, issued)) + " newid=" + NewId(ref counter, issued) +
                              " qty=" + sym.Lot * (1 + rng.Next(24));
                if (rng.Chance(60))
                {
                    line += " px=" + (sym.Mid + (rng.Next(2 * mix.Spread + 1) - mix.Spread) * sym.Tick);
                }
                lines.Add(line);
            }
            else if (roll < cut4)
            {
                lines.Add("CANCELALL acct=" + accounts[rng.Next(4)] + (rng.Chance(50) ? " sym=" + sym.Name : ""));
            }
            else if (roll < cut5)
            {
                lines.Add("QUERY acct=" + accounts[rng.Next(4)]);
            }
            else if (roll < cut6)
            {
                if (rng.Chance(6))
                {
                    lines.Add("TIME t=" + Math.Max(0, clock - 1 - rng.Next(3)));
                }
                else
                {
                    clock += rng.Next(9);
                    lines.Add("TIME t=" + clock);
                }
            }
            else if (roll < cut7 && sym.Phase == 1 && i > openAt)
            {
                if (rng.Chance(40))
                {
                    lines.Add("HALT sym=" + sym.Name);
                    sym.Phase = 2;
                    sym.ReopenAt = i + 3 + rng.Next(8);
                }
                else
                {
                    lines.Add("CALL sym=" + sym.Name);
                    sym.Phase = 0;
                    sym.ReopenAt = i + 6 + rng.Next(14);
                }
            }
            else
            {
                lines.Add(NewOrder(rng, mix, sym, accounts, ref counter, issued, passive, clock));
            }
        }

        foreach (var s in syms)
        {
            if (s.Phase == 1 && rng.Chance(70))
            {
                lines.Add("CALL sym=" + s.Name);
                for (int k = 0; k < 6; k++)
                {
                    lines.Add(NewOrder(rng, mix, s, accounts, ref counter, issued, passive, clock));
                }
                s.Phase = 0;
            }
            lines.Add("CLOSE sym=" + s.Name);
        }
        foreach (string account in accounts)
        {
            lines.Add("QUERY acct=" + account);
        }
        return lines;
    }

    private static int NewId(ref int counter, List<int> issued)
    {
        // Ids are unique but not in ascending order of arrival.
        int id = (counter ^ 5) + 1;
        counter++;
        issued.Add(id);
        return id;
    }

    private static int Recent(AcceptanceRng rng, List<int> ids)
    {
        if (ids.Count == 0)
        {
            return 999999;
        }
        int back = 1 + rng.Next(Math.Min(14, ids.Count));
        return ids[ids.Count - back];
    }

    private static string NewOrder(AcceptanceRng rng, AcceptanceMix mix, Sym sym, string[] accounts, ref int counter, List<int> issued, List<int> passive, int clock)
    {
        bool buy = rng.Chance(50);
        string account = rng.Chance(1) ? "Z" : accounts[rng.Next(4)];
        int id = rng.Chance(1) && issued.Count > 0 ? Recent(rng, issued) : NewId(ref counter, issued);
        int qty = sym.Lot * (1 + rng.Next(20));
        // Distance from the mid: negative crosses the other side.
        int away = rng.Next(mix.Spread + 3) - 2;
        int price = buy ? sym.Mid - away * sym.Tick : sym.Mid + away * sym.Tick;
        bool bad = rng.Chance(mix.Bad);
        if (bad)
        {
            int which = rng.Next(4);
            if (which == 0)
            {
                price += 1 + (sym.Tick > 2 ? 1 : 0) + (sym.Tick == 1 ? 100000 : 0);
            }
            else if (which == 1)
            {
                qty = sym.Lot > 1 ? qty + 3 : 0;
            }
            else if (which == 2)
            {
                price = sym.Mid + (buy ? 60 : -60) * sym.Tick;
            }
            else
            {
                qty = 5000 * sym.Lot;
            }
        }
        string head = "NEW id=" + id + " acct=" + account + " sym=" + sym.Name + " side=" + (buy ? "B" : "S");
        string stp = "";
        if (rng.Chance(mix.Stp))
        {
            int mode = rng.Next(3);
            stp = mode == 0 ? " stp=CR" : mode == 1 ? " stp=CA" : " stp=DB";
        }

        int kind = rng.Next(100);
        if (sym.Phase == 0 && rng.Chance(75))
        {
            // Mostly orders a call phase accepts.
            kind = 100 - rng.Next(30);
        }
        int at = mix.Stop;
        if (kind < at)
        {
            int stop = buy ? sym.Mid + (rng.Next(6) - 1) * sym.Tick : sym.Mid - (rng.Next(6) - 1) * sym.Tick;
            string line = head;
            if (rng.Chance(45))
            {
                int limit = buy ? stop + (rng.Next(4) - 1) * sym.Tick : stop - (rng.Next(4) - 1) * sym.Tick;
                if (sym.Band > 0 && rng.Chance(30))
                {
                    // A limit at the edge of the price band: it may be outside the band by the time the stop is triggered.
                    limit = buy ? sym.Ref + sym.Band - rng.Next(3) * sym.Tick : sym.Ref - sym.Band + rng.Next(3) * sym.Tick;
                }
                line += " type=STOPLIMIT stop=" + stop + " px=" + limit;
                if (rng.Chance(15))
                {
                    line += " tif=IOC";
                }
            }
            else
            {
                line += " type=STOP stop=" + stop;
            }
            line += " qty=" + qty;
            if (!line.Contains("tif=") && rng.Chance(15))
            {
                line += " tif=GTD exp=" + (clock + rng.Next(25));
            }
            return line + stp;
        }
        at += mix.Market;
        if (kind < at)
        {
            string line = head + " type=MARKET qty=" + qty;
            if (rng.Chance(20))
            {
                line += " tif=FOK";
            }
            else if (rng.Chance(15))
            {
                line += " minq=" + sym.Lot * (1 + rng.Next(Math.Max(1, qty / sym.Lot)));
            }
            return line + stp;
        }
        string limitHead = head + " px=" + price + " qty=" + qty;
        if (away >= 1 && !bad)
        {
            // Probably rests for a while: a good target for amends and replaces.
            passive.Add(id);
        }
        at += mix.Iceberg;
        if (kind < at)
        {
            string line = limitHead + " disp=" + sym.Lot * (1 + rng.Next(Math.Max(1, qty / sym.Lot / 2 + 1)));
            if (rng.Chance(20))
            {
                line += " tif=GTD exp=" + (clock + rng.Next(25));
            }
            if (rng.Chance(15))
            {
                line += rng.Chance(50) ? " post=SLIDE" : " post=REJECT";
            }
            return line + stp;
        }
        at += mix.Ioc;
        if (kind < at)
        {
            return limitHead + " tif=IOC" + stp;
        }
        at += mix.Fok;
        if (kind < at)
        {
            return limitHead + " tif=FOK" + stp;
        }
        at += mix.Post;
        if (kind < at)
        {
            return limitHead + (rng.Chance(50) ? " post=SLIDE" : " post=REJECT") + stp;
        }
        at += mix.MinQty;
        if (kind < at)
        {
            string line = limitHead + " minq=" + sym.Lot * (1 + rng.Next(Math.Max(1, qty / sym.Lot)));
            if (rng.Chance(40))
            {
                line += " tif=IOC";
            }
            return line + stp;
        }
        at += mix.Gtd;
        if (kind < at)
        {
            return limitHead + " tif=GTD exp=" + (clock + rng.Next(25) - (rng.Chance(5) ? 30 : 0)) + stp;
        }
        return limitHead + stp;
    }

    /// <summary>
    /// A large session: a deep book over thousands of price levels, thousands of waiting stops and
    /// dated orders, then a long stream of orders, cancels, amends and small trades at the touch.
    /// </summary>
    public static List<string> Large(ulong seed, int levels, int stops, int stream)
    {
        var rng = new AcceptanceRng(seed);
        var lines = new List<string>(levels * 4 + stops + stream + 16);
        lines.Add("SYMBOL sym=X tick=1 lot=1 ref=50000");
        lines.Add("ACCOUNT acct=M maxqty=100000 maxpos=100000000");
        lines.Add("ACCOUNT acct=T maxqty=100000 maxpos=100000000");
        lines.Add("ACCOUNT acct=S maxqty=100000 maxpos=100000000");
        lines.Add("TIER vol=0 maker=-2 taker=9");
        lines.Add("TIER vol=20000 maker=-4 taker=6");
        lines.Add("OPEN sym=X");
        int next = 1;
        int clock = 0;
        var deep = new List<int>();
        // The deep book: two orders on every level, entered in a scattered order of prices.
        for (int i = 0; i < levels * 4; i++)
        {
            bool buy = (i & 1) == 0;
            int depth = 20 + rng.Next(levels);
            int price = buy ? 50000 - depth : 50000 + depth;
            string line = "NEW id=" + next + " acct=M sym=X side=" + (buy ? "B" : "S") + " px=" + price + " qty=" + (1 + rng.Next(50));
            if (rng.Chance(20))
            {
                line += " tif=GTD exp=" + (5 + rng.Next(400));
            }
            else if (rng.Chance(10))
            {
                line += " disp=1";
            }
            lines.Add(line);
            deep.Add(next++);
        }
        for (int i = 0; i < stops; i++)
        {
            bool buy = (i & 1) == 0;
            int stop = buy ? 50012 + rng.Next(3000) : 49988 - rng.Next(3000);
            lines.Add("NEW id=" + next++ + " acct=S sym=X side=" + (buy ? "B" : "S") + " type=STOP stop=" + stop + " qty=" + (1 + rng.Next(5)));
        }
        // A touch that the stream trades against and refills.
        for (int k = 1; k <= 8; k++)
        {
            lines.Add("NEW id=" + next++ + " acct=M sym=X side=B px=" + (50000 - k) + " qty=400");
            lines.Add("NEW id=" + next++ + " acct=M sym=X side=S px=" + (50000 + k) + " qty=400");
        }
        for (int i = 0; i < stream; i++)
        {
            int roll = rng.Next(100);
            if (roll < 30)
            {
                bool buy = rng.Chance(50);
                int depth = 20 + rng.Next(levels);
                lines.Add("NEW id=" + next + " acct=M sym=X side=" + (buy ? "B" : "S") + " px=" + (buy ? 50000 - depth : 50000 + depth) +
                          " qty=" + (1 + rng.Next(50)));
                deep.Add(next++);
            }
            else if (roll < 55)
            {
                int at = rng.Next(deep.Count);
                lines.Add("CANCEL id=" + deep[at]);
                deep[at] = deep[deep.Count - 1];
                deep.RemoveAt(deep.Count - 1);
            }
            else if (roll < 67)
            {
                int id = deep[rng.Next(deep.Count)];
                if (rng.Chance(50))
                {
                    lines.Add("AMEND id=" + id + " qty=" + (1 + rng.Next(60)));
                }
                else
                {
                    lines.Add("REPLACE id=" + id + " newid=" + next + " qty=" + (1 + rng.Next(60)));
                    deep.Add(next++);
                }
            }
            else if (roll < 85)
            {
                bool buy = rng.Chance(50);
                lines.Add("NEW id=" + next++ + " acct=T sym=X side=" + (buy ? "B" : "S") + " px=" + (buy ? 50000 + 1 + rng.Next(3) : 50000 - 1 - rng.Next(3)) +
                          " qty=" + (1 + rng.Next(6)) + " tif=IOC" + (rng.Chance(20) ? " stp=CR" : ""));
            }
            else if (roll < 93)
            {
                bool buy = rng.Chance(50);
                int k = 1 + rng.Next(4);
                lines.Add("NEW id=" + next++ + " acct=M sym=X side=" + (buy ? "B" : "S") + " px=" + (buy ? 50000 - k : 50000 + k) +
                          " qty=" + (5 + rng.Next(20)) + (rng.Chance(30) ? " disp=3" : ""));
            }
            else if (roll < 96)
            {
                bool buy = rng.Chance(50);
                int stop = buy ? 50002 + rng.Next(6) : 49998 - rng.Next(6);
                lines.Add("NEW id=" + next++ + " acct=S sym=X side=" + (buy ? "B" : "S") + " type=STOP stop=" + stop + " qty=" + (1 + rng.Next(3)));
            }
            else if (roll < 98)
            {
                clock += rng.Next(3);
                lines.Add("TIME t=" + clock);
            }
            else
            {
                lines.Add("QUERY acct=" + (rng.Chance(50) ? "M" : "T"));
            }
        }
        lines.Add("CANCELALL acct=S");
        lines.Add("CLOSE sym=X");
        lines.Add("QUERY acct=M");
        lines.Add("QUERY acct=T");
        lines.Add("QUERY acct=S");
        return lines;
    }

    /// <summary>FNV-1a over the lines of a log, each followed by a line feed.</summary>
    public static ulong Hash(IReadOnlyList<string> log)
    {
        ulong hash = 14695981039346656037UL;
        foreach (string line in log)
        {
            foreach (char ch in line)
            {
                hash = (hash ^ ch) * 1099511628211UL;
            }
            hash = (hash ^ 10) * 1099511628211UL;
        }
        return hash;
    }

    /// <summary>Runs a script on a fresh engine and returns its whole event log.</summary>
    public static IReadOnlyList<string> Run(IEnumerable<string> script)
    {
        var engine = new Engine();
        foreach (string line in script)
        {
            engine.Submit(line);
        }
        return engine.Log;
    }

    /// <summary>Compares a log with the expected one, line by line, and names the first difference.</summary>
    public static void AssertLog(string[] expected, IReadOnlyList<string> actual)
    {
        int n = Math.Min(expected.Length, actual.Count);
        for (int i = 0; i < n; i++)
        {
            if (expected[i] != actual[i])
            {
                Assert.Fail("event " + i + ": expected '" + expected[i] + "' but was '" + actual[i] + "'\n" + string.Join("\n", actual));
            }
        }
        if (expected.Length != actual.Count)
        {
            Assert.Fail("expected " + expected.Length + " events but there were " + actual.Count + "\n" + string.Join("\n", actual));
        }
    }

    public static void AssertDigest(int expectedEvents, ulong expectedHash, IReadOnlyList<string> actual)
    {
        ulong hash = Hash(actual);
        if (expectedEvents != actual.Count || expectedHash != hash)
        {
            Assert.Fail("log digest differs: " + actual.Count + " events, hash " + hash + "UL (expected " + expectedEvents +
                        " events, hash " + expectedHash + "UL)");
        }
    }
}
