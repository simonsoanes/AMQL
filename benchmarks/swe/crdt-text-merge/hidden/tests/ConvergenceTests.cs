using Xunit;

namespace Crdt.Acceptance;

/// <summary>
/// Replicas edit at random, exchange operations out of order, in part and more than once, and merge now and
/// then. At the end every replica gets everything, in a different order each, and all must show exactly the
/// document that docs/SPEC.md defines for that set of operations.
/// </summary>
public class ConvergenceTests
{
    private static readonly string[] Names = { "bold", "italic", "code" };

    /// <summary>Weights: insert, run, delete, format, undo, redo, deliver one, deliver a shuffled part, merge.</summary>
    private static void Run(ulong seed, int replicaCount, int steps, int[] w, int expectedOps, string expectedCounts,
        uint expectedMidway, string expected)
    {
        var rng = new Lcg(seed);
        var replicas = new Replica[replicaCount];
        for (int i = 0; i < replicaCount; i++)
        {
            replicas[i] = new Replica(i + 1);
        }
        var all = new List<Op>();
        int total = w.Sum();
        for (int step = 0; step < steps; step++)
        {
            Replica r = replicas[rng.Next(replicaCount)];
            int roll = rng.Next(total);
            if (roll < w[0])
            {
                int index = rng.Next(r.Length + 1);
                char ch = (char)('a' + rng.Next(26));
                all.Add(r.Insert(index, ch));
                continue;
            }
            roll -= w[0];
            if (roll < w[1])
            {
                int index = rng.Next(r.Length + 1);
                int n = 2 + rng.Next(4);
                string text = "";
                for (int k = 0; k < n; k++)
                {
                    text += (char)('A' + rng.Next(26));
                }
                all.AddRange(r.InsertText(index, text));
                continue;
            }
            roll -= w[1];
            if (roll < w[2])
            {
                if (r.Length > 0)
                {
                    all.Add(r.Delete(rng.Next(r.Length)));
                }
                continue;
            }
            roll -= w[2];
            if (roll < w[3])
            {
                if (r.Length > 0)
                {
                    int start = rng.Next(r.Length);
                    int length = 1 + rng.Next(Math.Min(r.Length - start, 8));
                    string name = Names[rng.Next(3)];
                    bool on = rng.Next(4) != 0;
                    bool expand = rng.Next(2) == 0;
                    all.Add(r.Format(start, length, name, on, expand));
                }
                continue;
            }
            roll -= w[3];
            if (roll < w[4])
            {
                Op? op = r.Undo();
                if (op is not null)
                {
                    all.Add(op);
                }
                continue;
            }
            roll -= w[4];
            if (roll < w[5])
            {
                Op? op = r.Redo();
                if (op is not null)
                {
                    all.Add(op);
                }
                continue;
            }
            roll -= w[5];
            if (roll < w[6])
            {
                if (all.Count > 0)
                {
                    r.Receive(all[rng.Next(all.Count)]);
                }
                continue;
            }
            roll -= w[6];
            if (roll < w[7])
            {
                if (all.Count > 0)
                {
                    var order = rng.Shuffle(all);
                    int keep = order.Count - order.Count / 4;
                    for (int k = 0; k < keep; k++)
                    {
                        r.Receive(order[k]);
                    }
                }
                continue;
            }
            r.Merge(replicas[rng.Next(replicaCount)]);
        }

        // Midway: each replica has applied exactly the operations whose dependencies it has, and shows their document.
        Assert.Equal(expectedOps, all.Count);
        Assert.Equal(expectedCounts, string.Join(",", replicas.Select(r => r.AppliedCount + "/" + r.PendingCount)));
        Assert.Equal(expectedMidway, Net.Hash(string.Join("\n", replicas.Select(r => r.Snapshot()))));

        foreach (Replica r in replicas)
        {
            var order = rng.Shuffle(all);
            foreach (Op op in order)
            {
                r.Receive(op);
                if (rng.Next(3) == 0)
                {
                    r.Receive(order[rng.Next(order.Count)]);
                }
            }
            Assert.Equal(0, r.PendingCount);
            Assert.Equal(all.Count, r.AppliedCount);
            Assert.Equal(expected, r.Snapshot());
        }
        var late = new Replica(99);
        for (int i = all.Count - 1; i >= 0; i--)
        {
            late.Receive(all[i]);
        }
        Assert.Equal(expected, late.Snapshot());
        Assert.Equal(replicas[0].Text, late.Text);
        Assert.Equal(late.Text.Length, late.Length);
        var merged = new Replica(98);
        merged.Merge(replicas[replicaCount - 1]);
        Assert.Equal(expected, merged.Snapshot());
        Assert.Equal(all.Count, merged.AppliedCount);
    }

    [Fact]
    public void Random_InsertsAndDeletes() => Run(0x1001, 3, 500, new[] { 40, 12, 16, 0, 0, 0, 10, 14, 4 }, 526, "521/0,492/12,483/13", 79648971u,
        "qHVLnSOpGcAuwnGhWhohHazVImSBTRNicSpIfILMajHSUXITpdOUGFZKMjBHBBzBkGkBCESQXfkDCzVVDZLAnsMggYwVWUmrVptyHBZCOlCDNUjgexXtFLVdjCiUQCUWZWUzEKtciEVQIPsZnkgYryuuxVoFUtCHLMLTLXiZCfCnTDdDhidwovlxDdLKguSDCHaClkCQGQRxJqJJlCFUPODjeoiISMUSnphhNXpeghLilKTQlihpadECyUWCIwxDrpIByQQGfBeSJFVYxHKtGHGAquTJqgLLsAkmvMrTPSDaVZOvlCAujcQxypPPVNYNPZfrKHPPTurKvySeMspwkouLLxshJBtUnicuOpTMVEbFXILUCMRun");

    [Fact]
    public void Random_WithMarks() => Run(0x2002, 4, 500, new[] { 30, 10, 10, 22, 0, 0, 8, 12, 4 }, 530, "495/3,462/16,456/35,470/27", 2479235868u,
        "smKmYEzG{bold:wq}{code:trjq}{code,italic:QoPLuk}{bold,code,italic:ul}{bold,italic:Q}{italic:wdAtPkHMg}{code,italic:q}{italic:RA}{bold,italic:SUpE}{italic:IDVEJLLPBTShjhKSFPu}{code:ig}o{code:qZ}{bold,code:D}{code:Sk}{italic:kfIFx}ocALZEGwW{italic:PYaZXhzU}{code,italic:CSF}{bold,code,italic:QZZo}{bold,code:gHV}{bold,code,italic:TSAcYkR}{bold,code:pt}{bold,code,italic:zNDJRITZLYrwANOwshDNCsuFPRiLSqQrGOxCTiLPyG}{bold,code:tIOHBGb}{code:qkqNEQmZKnlskK}{code,italic:NMZmtm}{italic:OX}{bold,italic:k}w{code:L}tcpSiGGXP{code:D}{bold,code,italic:XcCHcBRHDQWjv}{bold,italic:IJAWSDA}{bold,code,italic:PWBNotLuX}{bold,code:udcEQ}{bold,code,italic:dcsFo}{bold,italic:EI}{bold,code,italic:oZIUhyzvlCFlHeVcUDfjMibPf}{code,italic:LbRBTlKOCMSIyZ}{bold,code,italic:TSxrXuVUZYVPveXDERJHmKkV}{bold,code:cjMtx}{bold,code,italic:mKW}{bold,italic:QUfttmJPZlB}{bold,code,italic:an}{code,italic:xMW}");

    [Fact]
    public void Random_WithUndo() => Run(0x3003, 3, 600, new[] { 30, 8, 12, 0, 18, 10, 8, 10, 3 }, 540, "501/26,502/30,460/32", 651167233u,
        "RhGqSdKvmHqSGFNWTTxeUvPEwOleGRJIhcibWFMFzCAxQYVEgPFJXlkCUDIqTISTZXYZEekqtxcOHwxFTJgUsAVBdWAfgghzeOvsLooxnnfNwnaXhUcOZXryfRRVnRHRAVusYuzBNNsjnkbrkwIIrGNAGgBqiZaFTFSYglJPLEAplWSDvURBhZJUcPFUaaWPRPWVBViqUvsrrhvowtitvsp");

    [Fact]
    public void Random_Everything() => Run(0x4004, 5, 800, new[] { 26, 8, 10, 16, 12, 7, 8, 9, 4 }, 775, "723/4,673/0,723/4,691/0,750/17", 3812979326u,
        "{code:idLBLl}UZugDqb{code:ieWQT}{bold,code:COggYVHLY}{bold,code,italic:ZBBRqZQH}{bold,italic:Nl}{italic:eWqDtZzhmqFmJfvcmrjUPGCARFhPha}jq{code:iH}dAjXJVVEzR{code:AON}{bold:ZUrNXTSD}{bold,code:SUTZ}{bold:XPOE}{bold,italic:G}{italic:BzSgtLd}MGIEThCRENwyRCJdK{code:iRNX}FtsJEGLP{italic:SogeekekZGKYQZYK}{bold,italic:GaH}{italic:ZaGW}VsjfT{code:zOL}{italic:wqSyHs}{code,italic:YCabHxXNpThB}{code:G}{code,italic:ZE}{bold,code,italic:E}{code,italic:n}{bold,code,italic:Qr}{code,italic:PUTUHNdpl}{bold,code,italic:do}{bold:CBinJSSDsBtmyMzngUPF}{bold,italic:b}{bold:il}{bold,code,italic:ahl}{italic:okDYONLzqxZjdpedOHDISSYJZN}{bold,italic:sql}{bold,code,italic:vIRIAURCx}{code,italic:fGHKXD}{bold,code,italic:VON}{code,italic:BGUZ}{italic:fHgxSJzWRCIyhOUOl}{bold,italic:qPj}{italic:Sc}{bold,code,italic:W}{code,italic:qbvPLEXBXDzNAhPG}{code:TMy}{code,italic:IiMBbUYY}{bold,code:M}{bold,code,italic:xP}{bold,italic:qVCZCxWQbX}{italic:vrNftRFKYETAoCMQORbxSCRy}{bold,italic:Iskr}{italic:hvTf}");

    [Fact]
    public void Random_MostlyConcurrent() => Run(0x5005, 5, 600, new[] { 30, 16, 10, 16, 10, 6, 3, 2, 1 }, 778, "343/245,356/263,289/363,192/173,482/159", 154207708u,
        "mvuxgMJGUFFCHLVVro{italic:J}{code,italic:yR}{italic:h}{code:LVVQJSDbZNQIBhIYNVUNK}{bold,code,italic:VCYVZ}{bold,italic:nKgIJ}GgiaYmAAJENKAN{italic:ICJN}PRUSFDTVAZQSemItqERFm{code:IHONO}Fm{italic:fIRHyy}OsO{bold:pWDfVJSq}{bold,italic:GNJEVRtZNRSmuO}uWTDBFXQinThFy{code:rr}{bold,code:WJAwKxO}{bold:tpjQK}{bold,code:Y}{code:zHEIAXN}USphcwnLaZgg{bold,code:jDDDmpZ}{bold:D}fgDSGDquZkEHlHWoDTUVHUHjWCIeZlsDT{italic:C}{code,italic:YheyfdHNCkeqSGYCAOLS}{bold,code,italic:rx}{bold,code:MsLFq}{bold:oIYypqZSJZR}{bold,italic:UJIPuQ}{bold:M}{bold,code:DLPOGQxKboaAEFYpLPTOhWyUIXANXMRBfAddGlei}{bold:WFgKPEXLhEODClNHXg}{bold,code,italic:igUWHTcV}{bold,code:UAL}{bold,code,italic:mgcGppMO}{bold,code:A}{bold,code,italic:CE}{bold,code:LCVBnuX}{code:paQhNOmjzXKRlJP}{bold,code:QPSWN}{code:RFxp}ASBkhUPa{bold:RcPwnqzfxXAYpGBCLJyGZHvgHOVU}{bold,code,italic:ohkkuTTDfgU}{bold,italic:vg}{bold,code:uGlEDU}{bold,code,italic:VQVfVE}{code,italic:xCWPNFZcfxae}{italic:ZCTfJBMJOFDB}{code,italic:WEdonh}{italic:FfwvPBYxrpl}");
}
