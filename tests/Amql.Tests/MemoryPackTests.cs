using Amql.Inference.Memory;

namespace Amql.Tests;

/// <summary>
/// Memory packs (a hidden-state kNN memory): the int8 distance kernels against the scalar
/// reference, the file round trip, the cell index against brute force (recall at k), the
/// projection, the mixing rule (λ = 0 is the identity, a mask applied after is never escaped,
/// far neighbours and a sure model change nothing), drafting from the corpus, and the build
/// pipeline behind its seam with a synthetic "model".
/// </summary>
public sealed class MemoryPackTests
{
    // ── synthetic data ──────────────────────────────────────────────────────

    /// <summary>A pack from random clustered keys of the given width, straight through Create
    /// (identity-like projection: the first dim coordinates).</summary>
    private static MemoryPack ClusteredPack(int count, int width, int dim, int clusters, int seed, out float[] states, int cells = 0)
    {
        var rng = new Random(seed);
        var centres = new float[clusters * width];
        for (int i = 0; i < centres.Length; i++)
        {
            centres[i] = (float)(rng.NextDouble() * 2 - 1) * 4;
        }
        states = new float[count * width];
        for (int i = 0; i < count; i++)
        {
            int c = rng.Next(clusters);
            for (int j = 0; j < width; j++)
            {
                states[i * width + j] = centres[c * width + j] + (float)(rng.NextDouble() * 2 - 1);
            }
        }
        var (mean, projection) = MemoryProjection.Fit(states, Math.Min(count, 4096), width, dim, seed);
        var keys = new float[count * dim];
        for (int i = 0; i < count; i++)
        {
            MemoryProjection.Apply(mean, projection, dim, states.AsSpan(i * width, width), keys.AsSpan(i * dim, dim));
        }
        // One document: entry i at corpus position i, next token i % 50.
        var corpus = Enumerable.Range(0, count).Select(i => i % 50).Append(-1).ToArray();
        return MemoryPack.Create(new MemoryPackInfo("synthetic", "test", "64:100:0", ["test"]), width, dim, mean, projection,
            keys, Enumerable.Range(0, count).ToArray(), corpus, cells, seed);
    }

    /// <summary>A toy model: the state after token t with the token before it p is a fixed random
    /// vector for the pair (p, t) plus a little of t alone, so the text decides the state and equal
    /// contexts give equal states, as a real model's would.</summary>
    private sealed class PairModel(int width, int vocab) : IHiddenStates
    {
        public int Width => width;
        public int Reads { get; private set; }

        public float[] Read(ReadOnlySpan<int> tokens)
        {
            Reads++;
            var states = new float[tokens.Length * width];
            for (int i = 0; i < tokens.Length; i++)
            {
                int before = i > 0 ? tokens[i - 1] : vocab;
                var rng = new Random(before * 7919 + tokens[i]);
                var own = new Random(tokens[i] + 104729);
                for (int j = 0; j < width; j++)
                {
                    states[i * width + j] = (float)(rng.NextDouble() * 2 - 1) + 0.2f * (float)(own.NextDouble() * 2 - 1);
                }
            }
            return states;
        }
    }

    // ── the distance kernel ─────────────────────────────────────────────────

    [Fact]
    public void Simd_Distance_Equals_The_Scalar_Reference_At_The_Extremes()
    {
        var rng = new Random(3);
        foreach (int dim in new[] { 16, 32, 64, 96, 128 })
        {
            for (int trial = 0; trial < 50; trial++)
            {
                var a = new sbyte[dim];
                var b = new sbyte[dim];
                for (int i = 0; i < dim; i++)
                {
                    a[i] = trial == 0 ? (sbyte)127 : (sbyte)rng.Next(-127, 128);
                    b[i] = trial == 0 ? (sbyte)-127 : (sbyte)rng.Next(-127, 128);
                }
                Assert.Equal(MemoryDistance.Scalar(a, b), MemoryDistance.SquaredL2(a, b));
            }
        }
        // A width that is not a multiple of 16 takes the scalar path.
        Assert.Equal(1 + 4 + 9, MemoryDistance.SquaredL2(new sbyte[] { 1, 2, 3 }, new sbyte[] { 0, 0, 0 }));
    }

    // ── the file ────────────────────────────────────────────────────────────

    [Fact]
    public void A_Pack_Saved_And_Loaded_Is_The_Same_Pack()
    {
        using var pack = ClusteredPack(3000, 48, 32, 20, seed: 5, out var states);
        string path = Path.Combine(Path.GetTempPath(), $"amql-memory-{Guid.NewGuid():N}.mem");
        try
        {
            pack.Save(path);
            using var loaded = MemoryPack.Load(path);
            Assert.Equal(pack.Name, loaded.Name);
            Assert.Equal(pack.Source, loaded.Source);
            Assert.Equal(pack.Model, loaded.Model);
            Assert.Equal(pack.Keywords, loaded.Keywords);
            Assert.Equal((pack.Width, pack.Dim, pack.Count, pack.Cells, pack.Scale, pack.Typical, pack.CorpusLength),
                (loaded.Width, loaded.Dim, loaded.Count, loaded.Cells, loaded.Scale, loaded.Typical, loaded.CorpusLength));
            Assert.True(pack.Mean.SequenceEqual(loaded.Mean));
            Assert.True(pack.Projection.SequenceEqual(loaded.Projection));
            Assert.True(pack.Centroids.SequenceEqual(loaded.Centroids));
            Assert.True(pack.CellStart.SequenceEqual(loaded.CellStart));
            Assert.True(pack.Keys.SequenceEqual(loaded.Keys));
            Assert.True(pack.Positions.SequenceEqual(loaded.Positions));
            Assert.True(pack.Corpus.SequenceEqual(loaded.Corpus));
            var a = new MemoryNeighbour[16];
            var b = new MemoryNeighbour[16];
            for (int i = 0; i < 20; i++)
            {
                var q = states.AsSpan(i * 97 * 48, 48);
                int na = pack.Search(q, 16, 4, a), nb = loaded.Search(q, 16, 4, b);
                Assert.Equal(a[..na], b[..nb]);
            }
            // At 32 dimensions, an entry is its key, its position and its corpus token: 40 bytes and change.
            Assert.True(new FileInfo(path).Length < 3000 * 40 + 48 * 32 * 4 + 48 * 4 + 4096 + pack.Cells * 36);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void A_File_That_Is_Not_A_Pack_Is_Refused()
    {
        Assert.Throws<InvalidDataException>(() => MemoryPack.FromBytes(System.Text.Encoding.ASCII.GetBytes("AMQLNGR1 not a memory pack at all")));
        using var pack = ClusteredPack(500, 32, 16, 5, seed: 1, out _);
        string path = Path.Combine(Path.GetTempPath(), $"amql-memory-{Guid.NewGuid():N}.mem");
        try
        {
            pack.Save(path);
            var bytes = File.ReadAllBytes(path);
            Assert.Throws<InvalidDataException>(() => MemoryPack.FromBytes(bytes.AsSpan(0, bytes.Length / 2)));   // cut short
        }
        finally
        {
            File.Delete(path);
        }
    }

    // ── the index ───────────────────────────────────────────────────────────

    [Fact]
    public void The_Cell_Index_Finds_What_Brute_Force_Finds()
    {
        const int width = 64, dim = 32, k = 16;
        using var pack = ClusteredPack(20000, width, dim, 60, seed: 11, out var states);
        Assert.InRange(pack.Cells, 100, 200);   // about √count
        var rng = new Random(2);
        int hits = 0, total = 0;
        var fast = new MemoryNeighbour[k];
        var exact = new MemoryNeighbour[k];
        var projected = new float[dim];
        var key = new sbyte[dim];
        for (int trial = 0; trial < 200; trial++)
        {
            // A query near a stored state, not one of them.
            var query = states.AsSpan(rng.Next(20000) * width, width).ToArray();
            for (int j = 0; j < width; j++)
            {
                query[j] += (float)(rng.NextDouble() - 0.5) * 0.3f;
            }
            pack.Project(query, projected, key);
            int nf = pack.Search(query, k, 8, fast);
            int ne = pack.SearchExact(key, k, exact);
            Assert.Equal(k, nf);
            Assert.Equal(k, ne);
            var truth = exact.Select(n => n.Entry).ToHashSet();
            hits += fast.Count(n => truth.Contains(n.Entry));
            total += k;
            // Nearest first, ties to the lower entry.
            for (int i = 1; i < nf; i++)
            {
                Assert.True(fast[i - 1].Distance < fast[i].Distance || fast[i - 1].Distance == fast[i].Distance && fast[i - 1].Entry < fast[i].Entry);
            }
        }
        double recall = (double)hits / total;
        Assert.True(recall >= 0.9, $"recall at {k} with 8 of {pack.Cells} cells: {recall:F3}");

        // Every cell probed is brute force exactly.
        pack.Project(states.AsSpan(0, width), projected, key);
        int all = pack.SearchKey(key, k, pack.Cells, fast);
        pack.SearchExact(key, k, exact);
        Assert.Equal(exact[..k], fast[..all]);
    }

    [Fact]
    public void Lookups_Are_Deterministic_And_A_Stored_State_Finds_Itself()
    {
        using var a = ClusteredPack(4000, 32, 16, 30, seed: 7, out var states);
        using var b = ClusteredPack(4000, 32, 16, 30, seed: 7, out _);
        Assert.True(a.Keys.SequenceEqual(b.Keys));
        Assert.True(a.Centroids.SequenceEqual(b.Centroids));
        var found = new MemoryNeighbour[4];
        for (int i = 0; i < 4000; i += 397)
        {
            Assert.True(a.Search(states.AsSpan(i * 32, 32), 4, a.Cells, found) > 0);
            // Entry order is cell order; the corpus position says which state it was.
            Assert.Equal(0, found[0].Distance);
            Assert.Equal(i % 50, a.NextToken(found[0].Entry));
        }
    }

    // ── the projection ──────────────────────────────────────────────────────

    [Fact]
    public void The_Projection_Keeps_The_Directions_The_States_Vary_In()
    {
        // States on a 16-dimensional subspace of a 96-wide space, around a large mean.
        const int width = 96, dim = 16, m = 2000;
        var rng = new Random(4);
        var basis = new float[dim * width];
        for (int i = 0; i < basis.Length; i++) basis[i] = (float)(rng.NextDouble() * 2 - 1);
        var offset = Enumerable.Range(0, width).Select(_ => 50f).ToArray();
        var rows = new float[m * width];
        for (int i = 0; i < m; i++)
        {
            for (int d = 0; d < dim; d++)
            {
                float c = (float)(rng.NextDouble() * 2 - 1);
                for (int j = 0; j < width; j++) rows[i * width + j] += c * basis[d * width + j];
            }
            for (int j = 0; j < width; j++) rows[i * width + j] += offset[j];
        }
        var (mean, projection) = MemoryProjection.Fit(rows, m, width, dim, seed: 1);
        // Rows orthonormal.
        for (int a = 0; a < dim; a++)
        {
            for (int b = 0; b < dim; b++)
            {
                double dot = 0;
                for (int j = 0; j < width; j++) dot += projection[a * width + j] * projection[b * width + j];
                Assert.Equal(a == b ? 1.0 : 0.0, dot, 3);
            }
        }
        // Distances between states survive the projection: the subspace is all there is.
        var za = new float[dim];
        var zb = new float[dim];
        for (int t = 0; t < 20; t++)
        {
            int i = rng.Next(m), j = rng.Next(m);
            MemoryProjection.Apply(mean, projection, dim, rows.AsSpan(i * width, width), za);
            MemoryProjection.Apply(mean, projection, dim, rows.AsSpan(j * width, width), zb);
            double full = 0, reduced = 0;
            for (int c = 0; c < width; c++) full += Math.Pow(rows[i * width + c] - rows[j * width + c], 2);
            for (int c = 0; c < dim; c++) reduced += Math.Pow(za[c] - zb[c], 2);
            Assert.Equal(full, reduced, full * 1e-3 + 1e-3);
        }
    }

    // ── the mix ─────────────────────────────────────────────────────────────

    private static float[] Logits(int vocab, int seed, float spread = 2f)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, vocab).Select(_ => (float)(rng.NextDouble() * spread)).ToArray();
    }

    private static double[] Probabilities(ReadOnlySpan<float> logits)
    {
        var (_, logZ) = MemoryPrior.Softmax(logits);
        var p = new double[logits.Length];
        for (int i = 0; i < p.Length; i++) p[i] = Math.Exp(logits[i] - logZ);
        return p;
    }

    [Fact]
    public void Lambda_Zero_Is_The_Identity()
    {
        var logits = Logits(100, 1);
        var output = new float[100];
        MemoryPrior.Mix(logits, MemoryPrior.Softmax(logits).LogZ, new[] { 3, 7 }, new[] { 0.5, 0.5 }, 0, output);
        Assert.Equal(logits, output);
        // A prior whose cap is 0 never speaks, however near the neighbours.
        using var pack = ClusteredPack(2000, 32, 16, 10, seed: 3, out var states);
        var prior = new MemoryPrior([pack]) { Lambda = 0, ModelConfident = 1 };
        var untouched = Enumerable.Repeat(-1f, 100).ToArray();
        Assert.Null(prior.Apply(Logits(100, 2), states.AsSpan(0, 32), untouched));
        Assert.All(untouched, v => Assert.Equal(-1f, v));
    }

    [Fact]
    public void The_Mix_Is_The_Stated_Mixture_And_Leaves_Other_Odds_Alone()
    {
        var logits = Logits(50, 9);
        var output = new float[50];
        int[] tokens = { 4, 11 };
        double[] p = { 0.75, 0.25 };
        const double lambda = 0.3;
        MemoryPrior.Mix(logits, MemoryPrior.Softmax(logits).LogZ, tokens, p, lambda, output);
        var before = Probabilities(logits);
        var after = Probabilities(output);
        for (int t = 0; t < 50; t++)
        {
            double memory = t == 4 ? 0.75 : t == 11 ? 0.25 : 0;
            Assert.Equal((1 - lambda) * before[t] + lambda * memory, after[t], 6);
        }
        // Tokens the memory does not name keep their logits (their odds against each other).
        Assert.Equal(logits[0], output[0]);
        Assert.Equal(logits[49], output[49]);
    }

    [Fact]
    public void A_Mask_Applied_After_The_Mix_Is_Never_Escaped()
    {
        var logits = Logits(64, 5);
        var output = new float[64];
        // The memory is all for token 9, which the grammar forbids.
        MemoryPrior.Mix(logits, MemoryPrior.Softmax(logits).LogZ, new[] { 9 }, new[] { 1.0 }, 0.95, output);
        Assert.Equal(9, Array.IndexOf(output, output.Max()));
        var allowed = new HashSet<int> { 2, 3, 40 };
        for (int t = 0; t < 64; t++)
        {
            if (!allowed.Contains(t)) output[t] = float.NegativeInfinity;
        }
        int chosen = Array.IndexOf(output, output.Max());
        Assert.Contains(chosen, allowed);
        // And among what is allowed, the model's own order stands (the memory said nothing of them).
        Assert.Equal(allowed.MaxBy(t => logits[t]), chosen);
    }

    [Fact]
    public void Far_Neighbours_Do_Nothing_And_Near_Ones_Speak()
    {
        using var pack = ClusteredPack(4000, 32, 16, 20, seed: 13, out var states);
        var prior = new MemoryPrior([pack]) { Lambda = 0.4, ModelConfident = 1, Near = 1, Far = 3 };
        var logits = Logits(60, 3);
        var output = Enumerable.Repeat(-7f, 60).ToArray();
        var stats = new MemoryStats();

        // A state far from everything stored: no λ, the logits untouched.
        var far = Enumerable.Range(0, 32).Select(i => 1e3f * (i % 2 == 0 ? 1 : -1)).ToArray();
        Assert.Null(prior.Apply(logits, far, output, stats));
        Assert.All(output, v => Assert.Equal(-7f, v));
        Assert.Equal(0, prior.LambdaAt(3));
        Assert.Equal(0, prior.LambdaAt(10));

        // A stored state: the full cap, and the memory's token gains.
        var hit = prior.Apply(logits, states.AsSpan(5 * 32, 32), output, stats);
        Assert.NotNull(hit);
        Assert.Equal(0.4, hit!.Lambda, 9);
        Assert.Equal(0, hit.Nearest);
        Assert.Equal(1, hit.Probabilities.Sum(), 9);
        int best = hit.Tokens[Array.IndexOf(hit.Probabilities, hit.Probabilities.Max())];
        Assert.True(output[best] > logits[best]);
        Assert.Equal((2, 0, 2, 1), (stats.Steps, stats.Sure, stats.Looked, stats.Spoke));

        // In between, λ falls linearly.
        Assert.Equal(0.4, prior.LambdaAt(0.5), 9);
        Assert.Equal(0.2, prior.LambdaAt(2), 9);
    }

    [Fact]
    public void A_Sure_Model_Skips_The_Lookup()
    {
        using var pack = ClusteredPack(1000, 32, 16, 10, seed: 2, out var states);
        var prior = new MemoryPrior([pack]) { ModelConfident = 0.9 };
        var logits = new float[40];
        logits[7] = 20;   // the model is all but certain
        var stats = new MemoryStats();
        var output = new float[40];
        Assert.Null(prior.Apply(logits, states.AsSpan(0, 32), output, stats));
        Assert.Equal((1, 1, 0), (stats.Steps, stats.Sure, stats.Looked));
    }

    // ── the build pipeline and drafts ───────────────────────────────────────

    [Fact]
    public void A_Pack_Built_From_Documents_Remembers_What_Came_Next()
    {
        const int width = 64, vocab = 200;
        var model = new PairModel(width, vocab);
        var rng = new Random(21);
        var docs = Enumerable.Range(0, 30).Select(_ => Enumerable.Range(0, rng.Next(50, 300)).Select(_ => rng.Next(vocab)).ToArray()).ToList();
        var builder = new MemoryBuilder(model, dim: 32, window: 64, overlap: 16, fitRows: 500, seed: 3);
        foreach (var doc in docs)
        {
            builder.Add(doc);
        }
        // Every position but each document's last is stored once, windows and all.
        Assert.Equal(docs.Sum(d => d.Length - 1), builder.Count);
        Assert.True(model.Reads > docs.Count);   // the long ones were read in windows
        using var pack = builder.Finish(new MemoryPackInfo("docs", $"{docs.Count} documents", "64:200:test"));
        Assert.Equal(builder.Count, pack.Count);
        Assert.Equal(docs.Sum(d => d.Length), pack.CorpusLength);   // next tokens and a −1 after each document

        // Read the text again: at each position, the memory's choice is what followed in the corpus
        // (the pair model's state depends on the last two tokens, so a pair seen with two different
        // next tokens is ambiguous; count agreement where the pair is unique).
        var next = new Dictionary<(int, int), HashSet<int>>();
        foreach (var d in docs)
        {
            for (int i = 0; i + 1 < d.Length; i++)
            {
                var key = (i > 0 ? d[i - 1] : vocab, d[i]);
                (next.TryGetValue(key, out var s) ? s : next[key] = new HashSet<int>()).Add(d[i + 1]);
            }
        }
        var prior = new MemoryPrior([pack]) { K = 4, Probes = 4, ModelConfident = 1 };
        int unique = 0, right = 0;
        var doc0 = docs[3];
        var states = model.Read(doc0);
        for (int i = 0; i + 1 < doc0.Length; i++)
        {
            var key = (i > 0 ? doc0[i - 1] : vocab, doc0[i]);
            if (next[key].Count != 1) continue;
            unique++;
            var hit = prior.Lookup(states.AsSpan(i * width, width))!;
            int best = hit.Tokens[Array.IndexOf(hit.Probabilities, hit.Probabilities.Max())];
            right += best == doc0[i + 1] ? 1 : 0;
            Assert.True(hit.Lambda > 0);
        }
        Assert.True(unique > 20);
        Assert.True(right >= unique * 0.95, $"{right} of {unique}");
    }

    [Fact]
    public void Only_The_Answer_Is_Stored_From_A_Question_And_Answer()
    {
        var model = new PairModel(32, 20);
        var builder = new MemoryBuilder(model, dim: 16, window: 32, overlap: 8, fitRows: 10_000, seed: 1);
        int[] pair = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 };
        for (int i = 0; i < 4; i++)
        {
            builder.Add(pair, from: 11);   // positions 11..17 predict the answer's tokens 12..18
        }
        Assert.Equal(4 * 7, builder.Count);
        using var pack = builder.Finish(new MemoryPackInfo("qa", "test", "32:20:test"));
        Assert.All(Enumerable.Range(0, pack.Count), e => Assert.InRange(pack.NextToken(e), 13, 19));
    }

    [Fact]
    public void Neighbours_That_Chose_The_Token_Draft_What_Followed_It()
    {
        const int width = 32;
        var model = new PairModel(width, 30);
        var builder = new MemoryBuilder(model, dim: 16, window: 256, overlap: 32, fitRows: 64, seed: 2);
        int[] doc = { 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24 };
        builder.Add(doc);
        builder.Add(doc.Reverse().ToArray());
        builder.Add(Enumerable.Range(0, 120).Select(i => (i * 7) % 30).ToArray());
        using var pack = builder.Finish(new MemoryPackInfo("draft", "test", "32:30:test"));
        // The toy's states are all about equally far apart, so only an exact match counts as near here.
        var prior = new MemoryPrior([pack]) { K = 4, Probes = pack.Cells, ModelConfident = 1, Near = 0.25, Far = 0.5 };
        var neighbours = new List<(int Pack, int Entry, double Distance)>();
        // The state after "6 7" predicted 8; with 8 chosen, the corpus goes on 9, 10, 11.
        var states = model.Read(doc);
        var hit = prior.Lookup(states.AsSpan(2 * width, width), neighbours);
        Assert.NotNull(hit);
        Assert.Equal(new[] { 9, 10, 11 }, prior.Draft(neighbours, 8, 3));
        // A choice no near neighbour made drafts nothing; the draft stops at the document's end.
        Assert.Null(prior.Draft(neighbours, 29, 3));
        prior.Lookup(states.AsSpan(17 * width, width), neighbours);
        Assert.Equal(new[] { 24 }, prior.Draft(neighbours, 23, 7));
    }

    [Fact]
    public void The_Model_Key_Tells_Models_Apart()
    {
        var norm = Enumerable.Range(0, 64).Select(i => 1f + i * 1e-3f).ToArray();
        string a = MemoryPack.ModelKey(64, 1000, norm);
        Assert.Equal(a, MemoryPack.ModelKey(64, 1000, norm.ToArray()));
        norm[10] += 1e-4f;   // a fine-tune that moved the final norm
        Assert.NotEqual(a, MemoryPack.ModelKey(64, 1000, norm));
        Assert.NotEqual(a, MemoryPack.ModelKey(64, 1001, norm));
        Assert.StartsWith("64:1000:", a);
    }
}
