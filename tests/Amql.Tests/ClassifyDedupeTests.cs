using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using Amql.Classify;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>The parts of deduplication on their own (docs/classify.md, part E): the hashes against published values,
/// the Bloom filter's false positives against its design, the partitioned store through spills and a reopening, and
/// the deduplicator against brute force on generated data with planted duplicates, in memory and with a budget small
/// enough to put the tables on disk.</summary>
public sealed class ClassifyDedupeTests(ITestOutputHelper output)
{
    // ── hashes ───────────────────────────────────────────────────────────

    /// <summary>SMHasher's verification of MurmurHash3_x64_128 ("Murmur3F", 0x6384BA69): the keys {}, {0}, {0,1}, …
    /// {0..254} hashed with seeds 256, 255, … 1, the 256 results hashed with seed 0, the first four bytes of that
    /// read as a little-endian number.</summary>
    [Fact]
    public void Murmur3_PassesSmHashersVerification()
    {
        var key = new byte[256];
        var hashes = new byte[16 * 256];
        for (int i = 0; i < 256; i++)
        {
            key[i] = (byte)i;
            var h = DedupeHash.Murmur3(key.AsSpan(0, i), (uint)(256 - i));
            BitConverter.TryWriteBytes(hashes.AsSpan(i * 16), h.H1);
            BitConverter.TryWriteBytes(hashes.AsSpan(i * 16 + 8), h.H2);
        }
        var final = DedupeHash.Murmur3(hashes, 0);
        Assert.Equal(0x6384BA69u, (uint)final.H1);
    }

    [Fact]
    public void Murmur3_KnownValues()
    {
        Assert.Equal(new Hash128(0, 0), DedupeHash.Murmur3(ReadOnlySpan<byte>.Empty));
        // mmh3.hash_bytes(b"foo") in the Python mmh3 package's documentation.
        Assert.Equal("6145f501578671e2877dba2be487af7e", DedupeHash.Murmur3("foo"u8).ToString());
        // Every tail length gives a different value, and the char overload hashes the UTF-16 bytes.
        var seen = new HashSet<Hash128>();
        for (int n = 0; n <= 40; n++)
        {
            Assert.True(seen.Add(DedupeHash.Murmur3(Encoding.ASCII.GetBytes(new string('x', n)))));
        }
        Assert.Equal(DedupeHash.Murmur3(Encoding.Unicode.GetBytes("héllo")), DedupeHash.Murmur3("héllo".AsSpan()));
        Assert.NotEqual(DedupeHash.Mix(1), DedupeHash.Mix(2));
        Assert.Equal(0UL, DedupeHash.Mix(0));
    }

    // ── normalising and shingles ─────────────────────────────────────────

    [Fact]
    public void Normalise_DoesWhatEachBoxSays()
    {
        var all = new DedupeNormalise { Case = true, Whitespace = true, Punctuation = true, Unicode = true };
        Assert.Equal("hello world", DedupeText.Normalise("  Hello,\t  WORLD!  ", all));
        Assert.Equal("ﬁne ²", DedupeText.Normalise("ﬁne ²", new DedupeNormalise { Case = false, Whitespace = false, Unicode = false }));
        Assert.Equal("fine 2", DedupeText.Normalise("ﬁne ²", new DedupeNormalise { Case = false, Whitespace = false, Unicode = true }));
        Assert.Equal("A  b", DedupeText.Normalise("A  b", new DedupeNormalise { Case = false, Whitespace = false, Unicode = false }));
        Assert.Equal("dont stop", DedupeText.Normalise("Don't  stop.", all));
        Assert.Equal("don't stop.", DedupeText.Normalise("Don't  stop.", new DedupeNormalise { Punctuation = false }));
        Assert.Equal("", DedupeText.Normalise(null, all));

        // Columns are joined so that moving text between them is not the same row.
        var spec = new DedupeSpec { Fields = ["a", "b"] };
        var text = new DedupeText(spec);
        string ab = text.Text(new Row(["a", "b"], ["ab", "c"]));
        string a_bc = text.Text(new Row(["a", "b"], ["a", "bc"]));
        Assert.NotEqual(ab, a_bc);
        // A template, and every column when none is named.
        Assert.Equal("x - y", new DedupeText(new DedupeSpec { Template = "{a} - {b}" }).Text(new Row(["a", "b"], ["X", " Y"])));
        Assert.Equal("x\u001Fy\u001F", new DedupeText(new DedupeSpec()).Text(new Row(["a", "b", "c"], ["X", "y", null])));
    }

    [Fact]
    public void MinHash_EstimatesJaccard_AndBandsFollowTheThreshold()
    {
        Assert.Equal(6, DedupeText.BandRows(0.9));
        Assert.Equal(3, DedupeText.BandRows(0.8));
        Assert.Equal(16, DedupeText.BandRows(1.0));
        var spec = new DedupeSpec { Fuzzy = new DedupeFuzzy { Enabled = true, Threshold = 0.9 } };
        var text = new DedupeText(spec);
        Assert.True(text.CandidateChance(0.9) >= 0.995);
        Assert.True(text.CandidateChance(0.5) < 0.15);

        var random = new Random(5);
        string Words(int n) => string.Join(' ', Enumerable.Range(0, n).Select(_ => "w" + random.Next(100_000)));
        Span<ulong> a = stackalloc ulong[DedupeText.Permutations];
        Span<ulong> b = stackalloc ulong[DedupeText.Permutations];
        var sa = new byte[DedupeText.Permutations];
        var sb = new byte[DedupeText.Permutations];
        double worst = 0;
        for (int trial = 0; trial < 40; trial++)
        {
            var words = Words(200).Split(' ');
            var other = words.ToArray();
            int edits = trial % 20;
            for (int e = 0; e < edits; e++)
            {
                other[random.Next(other.Length)] = "x" + random.Next(100_000);
            }
            double truth = Jaccard(Shingles(string.Join(' ', words), 3), Shingles(string.Join(' ', other), 3));
            Assert.True(text.MinHash(string.Join(' ', words), a));
            Assert.True(text.MinHash(string.Join(' ', other), b));
            DedupeText.Signature(a, sa);
            DedupeText.Signature(b, sb);
            worst = Math.Max(worst, Math.Abs(DedupeText.Similarity(sa, sb) - truth));
        }
        output.WriteLine($"largest error of the 128-value 8-bit estimate over 40 pairs: {worst:F3}");
        Assert.True(worst < 0.15, $"estimate off by {worst}");
        Assert.False(text.MinHash("", a));
        Assert.True(text.MinHash("one", a));   // fewer words than a shingle: one shingle
    }

    // ── the Bloom filter ─────────────────────────────────────────────────

    [Fact]
    public void Bloom_NeverMissesAKey_AndItsFalsePositivesMatchItsDesign()
    {
        var bloom = new DedupeBloom(256 * 1024);      // 2 Mbit: about 210,000 keys at 1%
        var random = new Random(11);
        Hash128 Key() => new((ulong)random.NextInt64(long.MinValue, long.MaxValue), (ulong)random.NextInt64(long.MinValue, long.MaxValue));
        var added = new List<Hash128>();
        void Fill(long target)
        {
            while (added.Count < target)
            {
                var k = Key();
                bloom.Add(k);
                added.Add(k);
            }
        }
        foreach (double load in new[] { 1.0, 4.0 })
        {
            Fill((long)(bloom.DesignKeys * load));
            Assert.All(added, k => Assert.True(bloom.MayContain(k)));
            int trials = 400_000, hits = 0;
            for (int i = 0; i < trials; i++)
            {
                if (bloom.MayContain(Key()))
                {
                    hits++;
                }
            }
            double measured = hits / (double)trials;
            double expected = bloom.ExpectedFalsePositiveRate(added.Count);
            output.WriteLine($"{load}x design ({added.Count:N0} keys in {bloom.Bits:N0} bits): false positives {measured:P2}, expected {expected:P2}");
            Assert.InRange(measured, expected * 0.85, expected * 1.15);
            if (load == 1.0)
            {
                Assert.InRange(measured, 0.005, 0.02);
            }
        }
    }

    [Fact]
    public void Bloom_SavesItsChangedChunks_AndLoadsThemBack()
    {
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "bloom.bin");
        var bloom = new DedupeBloom(1 << 20);
        var keys = Enumerable.Range(0, 5000).Select(i => new Hash128(DedupeHash.Mix((ulong)i + 1), DedupeHash.Mix((ulong)i + 77))).ToList();
        foreach (var k in keys.Take(2500))
        {
            bloom.Add(k);
        }
        bloom.Save(path);
        foreach (var k in keys.Skip(2500))
        {
            bloom.Add(k);
        }
        bloom.Save(path);   // only the changed chunks
        var back = DedupeBloom.Load(path, 5000);
        Assert.All(keys, k => Assert.True(back.MayContain(k)));
        Assert.Equal(bloom.Bytes, back.Bytes);
    }

    // ── the store ────────────────────────────────────────────────────────

    [Fact]
    public void Store_FindsEveryEntry_ThroughSpillsMergesAndAReopening()
    {
        using var dir = new TempDir();
        var random = new Random(3);
        var keys = Enumerable.Range(0, 30_000).Select(_ => (ulong)random.NextInt64(1, long.MaxValue)).ToArray();
        var store = new DedupeStore<ExactEntry>(dir.Path, "exact", 256 * 1024, null);
        var reference = new Dictionary<(ulong, ulong), List<ulong>>();
        for (int i = 0; i < 60_000; i++)
        {
            ulong k = keys[random.Next(keys.Length)];   // repeats: a key can hold several entries
            var e = new ExactEntry(k, k ^ 0x55, (ulong)i);
            store.Add(e);
            reference.TryAdd((e.H1, e.H2), new List<ulong>());
            reference[(e.H1, e.H2)].Add((ulong)i);
        }
        Assert.True(store.Spills >= 4, $"{store.Spills} spills");
        Assert.True(store.RunCount < store.Spills * DedupeStore<ExactEntry>.Partitions, "runs were merged");
        void Check(DedupeStore<ExactEntry> s)
        {
            var found = new List<ExactEntry>();
            foreach (var ((h1, h2), ids) in reference)
            {
                found.Clear();
                s.Find(new ExactEntry(h1, h2, 0), found);
                Assert.Equal(ids.Order(), found.Select(f => f.Id).Order());
            }
            found.Clear();
            s.Find(new ExactEntry(12345, 678, 0), found);
            Assert.Empty(found);
        }
        Check(store);
        long blocksPerLookup = store.BlocksRead / Math.Max(1, store.RunSearches);
        Assert.True(blocksPerLookup <= 2, $"{blocksPerLookup} blocks a run search");
        store.Commit();
        string committed = store.State().ToJsonString();
        // Entries after the commit (still buffered or written) are not part of a reopened store.
        store.Add(new ExactEntry(999, 999, 999_999));
        store.Dispose();
        var reopened = new DedupeStore<ExactEntry>(dir.Path, "exact", 256 * 1024, (System.Text.Json.Nodes.JsonObject)System.Text.Json.Nodes.JsonNode.Parse(committed)!);
        Check(reopened);
        var none = new List<ExactEntry>();
        reopened.Find(new ExactEntry(999, 999, 0), none);
        Assert.Empty(none);
        reopened.Dispose();
    }

    // ── the deduplicator against brute force ─────────────────────────────

    private static readonly string[] Vocabulary = Enumerable.Range(0, 3000).Select(i => "w" + i.ToString(CultureInfo.InvariantCulture)).ToArray();

    /// <summary>Rows of a question and an answer; about one in five repeats an earlier row with its case and spacing
    /// changed (the same after normalising).</summary>
    internal static List<Row> ExactRows(int n, int seed)
    {
        var random = new Random(seed);
        var rows = new List<Row>(n);
        string[] columns = ["id", "question", "answer"];
        string Words(int count) => string.Join(' ', Enumerable.Range(0, count).Select(_ => Vocabulary[random.Next(Vocabulary.Length)]));
        for (int i = 0; i < n; i++)
        {
            string q, a;
            if (i > 0 && random.NextDouble() < 0.2)
            {
                var from = rows[random.Next(i)];
                q = Vary(from["question"]!, random);
                a = Vary(from["answer"]!, random);
            }
            else
            {
                q = Words(random.Next(3, 9));
                a = Words(random.Next(5, 20));
            }
            rows.Add(new Row(columns, [i.ToString(CultureInfo.InvariantCulture), q, a], i, 0));
        }
        return rows;
    }

    private static string Vary(string s, Random random) => random.Next(3) switch
    {
        0 => s.ToUpperInvariant(),
        1 => "  " + s.Replace(" ", "   ") + "\t",
        _ => s,
    };

    private static string Reference(string s) => Regex.Replace(s.ToLowerInvariant(), @"\s+", " ").Trim();

    private static List<DedupeResult> Run(Deduper d, IReadOnlyList<Row> rows) => rows.Select(r => d.Check(r, 0)).ToList();

    [Theory]
    [InlineData(512)]   // all in memory
    [InlineData(1)]     // 1 MB: the fingerprint table holds about 24,000 rows, so most are on disk
    public void Exact_FindsEveryDuplicate_AndNothingElse(int megabytes)
    {
        using var dir = new TempDir();
        var rows = ExactRows(120_000, 17);
        using var d = new Deduper(new DedupeSpec { Fields = ["question", "answer"], MemoryMegabytes = megabytes }, Path.Combine(dir.Path, "dedupe"));
        var results = Run(d, rows);

        var first = new Dictionary<string, int>();
        int planted = 0;
        for (int i = 0; i < rows.Count; i++)
        {
            string key = Reference(rows[i]["question"]!) + "\u001F" + Reference(rows[i]["answer"]!);
            if (first.TryGetValue(key, out int j))
            {
                planted++;
                Assert.Equal(DedupeKind.Exact, results[i].Kind);
                Assert.Equal(j, results[i].Ordinal);
                Assert.Equal(1, results[i].Similarity);
            }
            else
            {
                Assert.Equal(DedupeKind.New, results[i].Kind);
                first[key] = i;
            }
        }
        var s = d.Stats;
        output.WriteLine($"{megabytes} MB: {planted:N0} duplicates of {rows.Count:N0}; filter said maybe {s.BloomMaybe:N0}; " +
                         $"in memory {s.ExactInMemory:N0}, on disk {s.ExactOnDisk:N0}, spills {s.Spills}, run searches {s.RunSearches:N0}, blocks read {s.BlocksRead:N0}");
        Assert.True(planted > 20_000);
        Assert.Equal(planted, d.ExactDuplicates);
        if (megabytes == 1)
        {
            Assert.True(s.ExactOnDisk > 60_000, "the budget put the table on disk");
        }
        // Unique rows mostly stop at the filter: its "maybe"s are the duplicates and about 1% of the rest.
        Assert.True(s.BloomMaybe - planted < (rows.Count - planted) * 0.03, $"{s.BloomMaybe - planted} false maybes");
    }

    /// <summary>Documents of 100 to 140 words; about a third copy an earlier row with 0 to 6 words changed, put in or
    /// taken out, so the true similarity of the planted pairs spreads either side of the threshold.</summary>
    internal static List<Row> FuzzyRows(int n, int seed, double share = 0.35)
    {
        var random = new Random(seed);
        var rows = new List<Row>(n);
        for (int i = 0; i < n; i++)
        {
            List<string> words;
            if (i > 0 && random.NextDouble() < share)
            {
                words = rows[random.Next(i)]["text"]!.Split(' ').ToList();
                int edits = random.Next(0, 7);
                for (int e = 0; e < edits; e++)
                {
                    int at = random.Next(words.Count);
                    switch (random.Next(3))
                    {
                        case 0: words[at] = Vocabulary[random.Next(Vocabulary.Length)]; break;
                        case 1: words.RemoveAt(at); break;
                        default: words.Insert(at, Vocabulary[random.Next(Vocabulary.Length)]); break;
                    }
                }
            }
            else
            {
                words = Enumerable.Range(0, random.Next(100, 141)).Select(_ => Vocabulary[random.Next(Vocabulary.Length)]).ToList();
            }
            rows.Add(new Row(["text"], [string.Join(' ', words)], i, 0));
        }
        return rows;
    }

    internal static HashSet<string> Shingles(string text, int size)
    {
        var w = text.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        var set = new HashSet<string>();
        for (int i = 0; i + size <= w.Length; i++)
        {
            set.Add(string.Join(' ', w, i, size));
        }
        if (w.Length < size && w.Length > 0)
        {
            set.Add(string.Join(' ', w));
        }
        return set;
    }

    internal static double Jaccard(HashSet<string> a, HashSet<string> b)
    {
        int both = a.Count(b.Contains);
        int union = a.Count + b.Count - both;
        return union == 0 ? 1 : both / (double)union;
    }

    /// <summary>Recall and precision of the fuzzy stage at the threshold, against the exact Jaccard similarity of the
    /// word 3-shingle sets computed by brute force against every earlier kept row.</summary>
    internal static (int Tp, int Fp, int Fn, int TpHigh, int FnHigh, int FpLow) Score(IReadOnlyList<Row> rows, IReadOnlyList<DedupeResult> results, double threshold)
    {
        var kept = new List<(int Index, HashSet<string> Set)>();
        var sets = new Dictionary<int, HashSet<string>>();
        int tp = 0, fp = 0, fn = 0, tpHigh = 0, fnHigh = 0, fpLow = 0;
        for (int i = 0; i < rows.Count; i++)
        {
            var set = Shingles(rows[i]["text"]!, 3);
            var r = results[i];
            if (r.Kind == DedupeKind.Exact)
            {
                continue;
            }
            if (r.Kind == DedupeKind.Fuzzy)
            {
                double j = Jaccard(set, sets[(int)r.Ordinal]);
                if (j >= threshold)
                {
                    tp++;
                    if (j >= threshold + 0.05)
                    {
                        tpHigh++;
                    }
                }
                else
                {
                    fp++;
                    if (j < threshold - 0.05)
                    {
                        fpLow++;
                    }
                }
                continue;
            }
            double best = kept.Count == 0 ? 0 : kept.Max(k => Jaccard(set, k.Set));
            if (best >= threshold)
            {
                fn++;
                if (best >= threshold + 0.05)
                {
                    fnHigh++;
                }
            }
            kept.Add((i, set));
            sets[i] = set;
        }
        return (tp, fp, fn, tpHigh, fnHigh, fpLow);
    }

    /// <summary>
    /// Fuzzy matches against the true Jaccard similarity of every pair. The similarity the deduper decides on is an
    /// estimate from 128 one-byte MinHash values (its spread is about 0.027 at 0.9), so pairs within about 0.05 of the
    /// threshold go either way: the bounds here are what was measured near the threshold, with a little room, and the
    /// strict ones are for pairs well clear of it.
    /// </summary>
    [Fact]
    public void Fuzzy_RecallAndPrecisionAtTheThreshold_AgainstBruteForce()
    {
        var rows = FuzzyRows(3000, 23, share: 0.5);
        using var d = new Deduper(new DedupeSpec
        {
            Fields = ["text"], Exact = true, Fuzzy = new DedupeFuzzy { Enabled = true, Threshold = 0.9, Shingle = "words", Size = 3 },
        }, null);
        var results = Run(d, rows);
        var (tp, fp, fn, tpHigh, fnHigh, fpLow) = Score(rows, results, 0.9);
        double recall = tp / (double)(tp + fn), precision = tp / (double)(tp + fp);
        double recallHigh = tpHigh / (double)(tpHigh + fnHigh);
        var s = d.Stats;
        output.WriteLine($"3,000 rows, threshold 0.9, word 3-shingles: {d.ExactDuplicates} exact, {d.FuzzyDuplicates} fuzzy; " +
                         $"true positives {tp}, false positives {fp}, missed {fn}: recall {recall:P1}, precision {precision:P1}; " +
                         $"recall at similarity 0.95 and above {recallHigh:P1} ({tpHigh} of {tpHigh + fnHigh}); " +
                         $"false positives below 0.85: {fpLow}; " +
                         $"candidates {s.Candidates:N0}, verified {s.Verified:N0}");
        Assert.True(tp + fn > 300, "enough pairs above the threshold to measure");
        Assert.True(recall >= 0.8, $"recall {recall}");
        Assert.True(precision >= 0.8, $"precision {precision}");
        Assert.True(recallHigh >= 0.97, $"recall well above the threshold {recallHigh}");
        Assert.True(fpLow <= fp / 4 + 1, $"{fpLow} false positives well below the threshold");
    }

    [Fact]
    public void KeepFirst_IsTheSame_InMemoryAndOnDisk_AndOnASecondRun()
    {
        using var dir = new TempDir();
        var rows = FuzzyRows(12_000, 31).Concat(FuzzyRows(12_000, 31).Select(r => new Row(r.Columns, r.Values, r.Ordinal + 12_000, 0))).ToList();
        DedupeSpec Spec(int mb) => new()
        {
            Fields = ["text"], Fuzzy = new DedupeFuzzy { Enabled = true, Threshold = 0.85 }, MemoryMegabytes = mb,
        };
        using var memory = new Deduper(Spec(512), null);
        var a = Run(memory, rows);
        using var disk = new Deduper(Spec(1), Path.Combine(dir.Path, "d"));
        var b = Run(disk, rows);
        Assert.True(disk.Stats.BandsOnDisk > 0, "the band table went to disk");
        Assert.Equal(a, b);
        // The second copy of the data repeats the first exactly: every row of it is a duplicate of an earlier row.
        Assert.All(b.Skip(12_000), r => Assert.True(r.IsDuplicate));
        Assert.All(b.Take(12_000).Where(r => r.IsDuplicate), r => Assert.True(r.Ordinal < 12_000));
    }

    [Fact]
    public void ARowReadAgainAfterACrash_IsNeverItsOwnDuplicate_AndDecidesAsAnUnbrokenRunWould()
    {
        using var dir = new TempDir();
        var rows = FuzzyRows(20_000, 41);
        DedupeSpec Spec() => new() { Fields = ["text"], Fuzzy = new DedupeFuzzy { Enabled = true, Threshold = 0.85 }, MemoryMegabytes = 1 };
        using var unbroken = new Deduper(Spec(), null);
        var expected = Run(unbroken, rows);

        // Commit at row 8000; carry on to 15000 with spills in between; snapshot the folder at the next spill (runs
        // written, state not) and at the next commit (files synced, state not replaced): each is a crash there.
        string folder = Path.Combine(dir.Path, "live");
        var snapshots = new Dictionary<string, string>();
        var d = new Deduper(Spec(), folder);
        d.Fault = point =>
        {
            if (!snapshots.ContainsKey(point) && d.Stats.Rows > 8000)
            {
                string to = Path.Combine(dir.Path, point);
                Copy(folder, to);
                snapshots[point] = to;
            }
        };
        for (int i = 0; i < 8000; i++)
        {
            Assert.Equal(expected[i], d.Check(rows[i], 0));
        }
        d.Commit();
        for (int i = 8000; i < 15_000; i++)
        {
            Assert.Equal(expected[i], d.Check(rows[i], 0));
        }
        d.Commit();     // snapshots "commit"
        d.Dispose();
        Assert.Contains("spill", snapshots.Keys);
        Assert.Contains("commit", snapshots.Keys);

        foreach (var (point, copy) in snapshots)
        {
            // The last commit either snapshot holds is the one at row 8000: rows 8000.. are read again.
            using var resumed = new Deduper(Spec(), copy);
            for (int i = 8000; i < rows.Count; i++)
            {
                var r = resumed.Check(rows[i], 0);
                Assert.False(r.IsDuplicate && r.Ordinal >= i, $"{point}: row {i} a duplicate of {r.Ordinal}");
                Assert.True(expected[i] == r, $"{point}: row {i} is {r}, unbroken {expected[i]}");
            }
        }

        // And a plain reopening after the last commit carries on from row 15000.
        using var after = new Deduper(Spec(), folder);
        for (int i = 15_000; i < rows.Count; i++)
        {
            Assert.Equal(expected[i], after.Check(rows[i], 0));
        }
    }

    [Fact]
    public void OnlyRowsThatCanBeRead_AreCompared()
    {
        using var d = new Deduper(new DedupeSpec(), null);
        var bad = new Row(["line"], ["not json"], 0, 0, "not JSON");
        Assert.Equal(DedupeKind.New, d.Check(bad, 0).Kind);
        Assert.Equal(DedupeKind.New, d.Check(new Row(["line"], ["not json"], 1, 0, "not JSON"), 0).Kind);
        Assert.Equal(DedupeKind.New, d.Check(new Row(["a"], ["x"], 2), 0).Kind);
        var again = d.Check(new Row(["a"], [" X "], 3), 1);
        Assert.Equal(DedupeKind.Exact, again.Kind);
        Assert.Equal((0, 2L), (again.Input, again.Ordinal));
    }

    internal static void Copy(string from, string to)
    {
        foreach (var file in Directory.GetFiles(from, "*", SearchOption.AllDirectories))
        {
            string target = Path.Combine(to, Path.GetRelativePath(from, file));
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            using var src = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var dst = File.Create(target);
            src.CopyTo(dst);
        }
    }
}
