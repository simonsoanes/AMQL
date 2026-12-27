using System.Globalization;
using Amql.Entail;
using Amql.Inference;

namespace Amql.Server;

// Copy drafts and draft branches, the scheduler's side (docs/batched-speculation.md, "Copy drafts
// and branches"). A reply's context (prompt and every token run since) is indexed as it grows
// (CopyDraftIndex); when its latest tokens occurred before, what followed them there is drafted,
// on any model, with or without an MTP drafter. With more than one branch, a reply whose copy draft
// has a rival (the drafter's draft, or another occurrence that went on differently) verifies both
// in the same pass, the rival on a twin of its sequence (DraftBranches), and keeps whichever held
// longer. Every token is still the one plain decode gives: a draft only saves a pass.
internal sealed partial class BatchScheduler
{
    private sealed partial class Job
    {
        public CopyDraftIndex? PreviousContext;
        public long? TrainingAtAdmission;
        public BatchPace.Reply? Together;  // how its drafts have held while others ran beside it
        public CopyPace? CopyPace;          // how long its next copy draft is
        public DraftBranches? Branches;     // its twins, once it has branched
    }

    private static int? EnvInt(string name) =>
        int.TryParse(Environment.GetEnvironmentVariable(name), NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) ? v : null;

    /// <summary>Copy drafts: when the reply's latest <c>CopyDraftKey</c> tokens (default 8; 0 turns
    /// copy drafts off) occurred earlier in the prompt or the reply, what followed them there is drafted
    /// before the drafter is asked (<c>--copy-draft N</c>, <c>AMQL_COPY_DRAFT</c>; the older
    /// <c>AMQL_SUFFIX_DRAFT</c> is read too). Shorter keys fire on prose's common phrases.</summary>
    internal static int CopyDraftKey = Math.Clamp(EnvInt("AMQL_COPY_DRAFT") ?? EnvInt("AMQL_SUFFIX_DRAFT") ?? 8, 0, CopyDraftIndex.LongestMatch);

    /// <summary>Drafts a reply verifies side by side in one pass (<c>--draft-branches N</c>,
    /// <c>AMQL_DRAFT_BRANCHES</c>): 1 (the default) verifies one draft, as before; 2 or 3 verify the
    /// copy draft beside its rivals, each extra branch on a twin of the reply's sequence.</summary>
    internal static int DraftBranchCount = Math.Clamp(EnvInt("AMQL_DRAFT_BRANCHES") ?? 1, 1, DraftBranches.HardCap);

    /// <summary>Tokens an extra branch must win per verify row it takes, over a window of branched
    /// steps, for branching to go on (<c>AMQL_DRAFT_BRANCH_MIN_GAIN</c>, default 0.25).</summary>
    internal static double BranchMinGain =
        double.TryParse(Environment.GetEnvironmentVariable("AMQL_DRAFT_BRANCH_MIN_GAIN"), NumberStyles.Float, CultureInfo.InvariantCulture, out double g) ? g : 0.25;

    /// <summary>Device memory a twin must leave free (<c>AMQL_DRAFT_BRANCH_RESERVE_GB</c>, default 4).</summary>
    internal static long BranchReserveBytes =
        (long)((double.TryParse(Environment.GetEnvironmentVariable("AMQL_DRAFT_BRANCH_RESERVE_GB"), NumberStyles.Float, CultureInfo.InvariantCulture, out double gb) ? gb : 4) * (1L << 30));

    private BranchGate? _gate;
    private BranchGate Gate => _gate ??= new BranchGate(BranchMinGain);

    /// <summary>Branched steps, the extra rows they verified, the tokens they won and the pauses, since the start.</summary>
    internal (long Steps, long Rows, long Gained, long Pauses) BranchCounts => Gate.Totals;

    /// <summary>Steps that verified a copy draft, its tokens drafted and kept, since the start.</summary>
    internal (long Steps, long Drafted, long Kept) CopyCounts => (Interlocked.Read(ref _copyStepsTotal), Interlocked.Read(ref _copyDraftedTotal), Interlocked.Read(ref _copyKeptTotal));
    private long _copyStepsTotal, _copyDraftedTotal, _copyKeptTotal;

    private void CountCopy(int drafted, int kept)
    {
        Interlocked.Increment(ref _copyStepsTotal);
        Interlocked.Add(ref _copyDraftedTotal, drafted);
        Interlocked.Add(ref _copyKeptTotal, kept);
    }

    /// <summary>The reply's context index, made the first time it is wanted: the prompt and every
    /// token run since, but for the one just chosen (the caller adds it).</summary>
    private CopyDraftIndex? NewContext(Job job)
    {
        if (CopyKey <= 0) return null;
        var index = ContinueContext(job.PreviousContext, CopyKey, job.Run.Prompt, job.Run.CachedTokens,
            job.Run.Generated, job.Run.Trace);
        job.PreviousContext = null;
        return index;
    }

    // Only idle, marked, in-memory sequences own an index. Rewind transfers ownership to one job.
    private readonly Dictionary<GpuSequence, CopyDraftIndex> _copyIndexes = new();

    internal static CopyDraftIndex ContinueContext(CopyDraftIndex? previous, int key, int[] prompt,
        int validated, IReadOnlyList<int> generated, RequestTrace? trace)
    {
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        // Reusable already compared these exact tokens and checked the LoRA. Never trust a generated
        // suffix, a disk restore, or an index built with another match length.
        int reuse = previous is not null && previous.KeyLength == key && previous.Count >= validated
            && validated > 0 && validated <= prompt.Length ? validated : 0;
        var index = reuse == 0 ? new CopyDraftIndex(key) : previous!;
        index.Truncate(reuse);
        for (int i = reuse; i < prompt.Length; ++i) index.Add(prompt[i]);
        for (int i = 0; i < generated.Count - 1; ++i) index.Add(generated[i]);
        trace?.Indexed(reuse, index.Count - reuse, System.Diagnostics.Stopwatch.GetTimestamp() - start);
        return index;
    }

    /// <summary>Copy drafts after the reply's latest token (already in its context), best first:
    /// up to <paramref name="branches"/>, each at most <paramref name="max"/> and its pace.</summary>
    private static IReadOnlyList<int[]> CopyDrafts(Job job, int max, int branches)
    {
        if (job.Context is not { } index || max < 1)
        {
            return [];
        }
        job.CopyPace ??= new CopyPace(GpuEngine.MaxDrafts);
        var found = index.Find(Math.Min(max, job.CopyPace.Next), branches);
        return found.Count == 0 ? [] : found.Select(m => m.Continuation).ToArray();
    }

    /// <summary>
    /// Draft lengths for branches sharing <paramref name="rows"/> verify rows, each also running the
    /// chosen token: the first branch (<paramref name="wants"/>[0], possibly 0) as much as it wants
    /// once each other branch has up to 2 drafts, then the others in order. A branch other than the
    /// first that gets no draft is dropped (the result is shorter).
    /// </summary>
    internal static int[] Allot(IReadOnlyList<int> wants, int rows)
    {
        int n = wants.Count;
        while (n > 1 && rows - n < (wants[0] > 0 ? 1 : 0) + (n - 1))
        {
            n--;   // no room for another branch with a draft
        }
        var len = new int[n];
        int left = rows - n;
        int reserved = 0;
        for (int b = 1; b < n; b++)
        {
            reserved += Math.Min(wants[b], 2);
        }
        len[0] = Math.Max(0, Math.Min(wants[0], left - reserved));
        left -= len[0];
        for (int b = 1; b < n; b++)
        {
            len[b] = Math.Min(wants[b], left);
            left -= len[b];
        }
        int kept = n;
        while (kept > 1 && len[kept - 1] == 0)
        {
            kept--;
        }
        return len[..kept];
    }

    /// <summary>Whether a drafter's draft adds anything to the copy draft: it is not a prefix of it.</summary>
    private static bool Rival(int[] copy, int[] other) =>
        other.Length > 0 && (other.Length > copy.Length || !other.AsSpan().SequenceEqual(copy.AsSpan(0, other.Length)));

    /// <summary>The rivals of a reply's copy draft worth a branch: the drafter's own draft (when it
    /// differs) and the copy drafts that went on differently, in that order. Runs the drafter, so on
    /// the device thread. Empty when the reply may not branch.</summary>
    private List<int[]> Rivals(Job job, int token, int[] copy, IReadOnlyList<int[]> otherCopies, int most)
    {
        var rivals = new List<int[]>();
        if (most < 1)
        {
            return rivals;
        }
        // The drafter costs a pass a draft: it is asked only while the copy is unsure (its pace
        // has not grown back since a copy draft broke), where a copied reply departs from its source.
        if (Drafts > 0 && _engine.HasDrafter && job.CopyPace is { } pace && pace.Next < pace.Most)
        {
            job.Pace ??= _engine.NewPace(Drafts);
            var mtp = _engine.Draft(job.Seq!, token, Math.Min(job.Pace.Next, GpuEngine.MaxDrafts));
            if (DraftsSet is null && mtp.Length > 0)
            {
                mtp = mtp[..Math.Min(mtp.Length, job.Pace.Worth(_engine.LastDraftShares))];
            }
            if (Rival(copy, mtp))
            {
                rivals.Add(mtp);
            }
        }
        rivals.AddRange(otherCopies.Where(c => Rival(copy, c)));
        return rivals.Take(most).ToList();
    }

    /// <summary>Whether a reply may verify more than one branch now: branching is on and paying,
    /// the reply has no adapters and no contrast, and its sequence can be followed.</summary>
    private bool MayBranch(Job job) =>
        DraftBranchCount > 1 && job.Adapters.Length == 0 && job.Without is null && !job.Run.WantsContrast && _engine.CanFollow &&
        _engine.VerifiesTogether;

    /// <summary>Twins for the reply's rivals, made and brought level with its sequence; how many it has (0: none could be made).</summary>
    private int ReadyTwins(Job job, int wanted)
    {
        job.Branches ??= new DraftBranches();
        int have = wanted;
        try
        {
            if (!job.Branches.Ensure(_engine, job.Seq!, wanted, BranchReserveBytes))
            {
                have = job.Branches.Count;
            }
        }
        catch (InvalidOperationException e)
        {
            _log?.Invoke($"draft branches: no twin for a reply ({e.Message})");
            have = job.Branches.Count;
        }
        have = Math.Min(have, wanted);
        if (have > 0)
        {
            job.Branches.Ready(_engine, job.Seq!, have);
        }
        return have;
    }

    /// <summary>
    /// A lone reply's step with draft branches: its copy draft on its own sequence and the rivals
    /// on twins, all in one verify (<see cref="GpuEngine.VerifyMany"/>); the reply reads the rows of
    /// whichever branch agrees with what it chooses. Null when the step does not branch (no rival,
    /// branching paused or not allowed, no twin): the caller runs it unbranched. Otherwise whether
    /// the reply goes on.
    /// </summary>
    private bool? SpeculateBranched(Job job, int token, IReadOnlyList<int[]> copies, long t0)
    {
        if (copies.Count == 0 || !MayBranch(job) || !(_engine.HasDrafter && Drafts > 0 || copies.Count > 1) || !Gate.Open())
        {
            return null;
        }
        var seq = job.Seq!;
        long verifyTicks = 0;
        var plan = Device(() =>
        {
            var rivals = Rivals(job, token, copies[0], copies.Skip(1).ToList(), DraftBranchCount - 1);
            if (rivals.Count == 0)
            {
                return null;
            }
            var len = Allot([copies[0].Length, .. rivals.Select(r => r.Length)], GpuEngine.MaxBatch);
            int twins = ReadyTwins(job, len.Length - 1);
            if (twins == 0)
            {
                return null;
            }
            var branches = new int[twins + 1][];
            branches[0] = [token, .. copies[0][..len[0]]];
            for (int b = 1; b <= twins; b++)
            {
                branches[b] = [token, .. rivals[b - 1][..len[b]]];
            }
            var seqs = new List<GpuSequence> { seq };
            for (int b = 0; b < twins; b++)
            {
                seqs.Add(job.Branches![b]);
            }
            long verifyStart = System.Diagnostics.Stopwatch.GetTimestamp();
            _engine.VerifyMany(seqs, branches);
            verifyTicks = System.Diagnostics.Stopwatch.GetTimestamp() - verifyStart;
            return branches;
        });
        if (plan is null)
        {
            return null;
        }
        long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
        _tDraft += t1 - t0;
        var at = new int[plan.Length];
        for (int b = 1; b < plan.Length; b++)
        {
            at[b] = at[b - 1] + plan[b - 1].Length;
        }
        int from = seq.Position - plan[0].Length;
        var walked = DraftBranches.Walk(plan, at, row =>
        {
            job.Row = row;
            job.Run.Fed(() => _engine.HostLogits(job.Row), EntailVerdict.Merge([]));
            bool contrasted = ContrastBegins(job);
            return (job.Run.Next(), contrasted);
        });
        var won = plan[walked.Winner];
        for (int r = 1; r < walked.Kept; r++)
        {
            job.Context!.Add(won[r]);
        }
        Device(() =>
        {
            job.Branches!.Settle(_engine, seq, plan.Length - 1, walked.Winner, walked.Kept, from);
            return 0;
        });
        job.Pending = walked.Pending;
        job.Run.Trace?.Verified(plan.Sum(p => p.Length - 1), walked.Kept - 1, verifyTicks);
        _tVerify += System.Diagnostics.Stopwatch.GetTimestamp() - t1;
        SawBranches(job, plan, walked);
        return walked.Pending is not null;
    }

    /// <summary>The paces and counts after a branched step.</summary>
    private void SawBranches(Job job, int[][] plan, DraftBranches.Walked walked)
    {
        var won = plan[walked.Winner];
        int lead = DraftBranches.Agreeing(plan[0], won, walked.Kept);
        job.CopyPace!.Saw(plan[0].Length - 1, lead - 1);
        CountCopy(plan[0].Length - 1, lead - 1);
        int extraRows = plan.Skip(1).Sum(p => p.Length);
        Gate.Saw(extraRows, walked.Kept - lead);
        _specCycles++;
        _specDrafted += plan.Sum(p => p.Length - 1);
        _specKept += walked.Kept - 1;
        _specTokens += walked.Kept;
        Interlocked.Increment(ref _specStepsTotal);
        Interlocked.Add(ref _specDraftedTotal, plan.Sum(p => p.Length - 1));
        Interlocked.Add(ref _specKeptTotal, walked.Kept - 1);
        if (Timing && Gate.Totals.Steps % 100 == 0)
        {
            var t = Gate.Totals;
            Console.Error.WriteLine($"draft branches: {t.Steps} branched steps, {t.Rows} extra rows won {t.Gained} tokens " +
                $"({(double)t.Gained / Math.Max(1, t.Rows):F2} a row); paused {t.Pauses} times");
        }
    }

    private readonly BatchPace _batchPace = new();
    private static double Milliseconds(long ticks) => ticks * 1e3 / System.Diagnostics.Stopwatch.Frequency;

    /// <summary><see cref="StepAll"/> for replies running together that could have drafted, timed for their pace.</summary>
    private void StepAllPaced(List<Job> active)
    {
        int n = active.Count;
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        StepAll(active);
        if (n > 1 && n == active.Count && _engine.DraftsInBlocks)
        {
            double ms = Milliseconds(System.Diagnostics.Stopwatch.GetTimestamp() - start);
            if (_engine.LastPassReplayed)
            {
                _batchPace.Plain(n, ms);
            }
            else
            {
                _batchPace.First(drafted: false, ms);
            }
        }
    }

    /// <summary>What asking the drafter brought this step, by reply: whether it was asked, and how many of the drafts
    /// checked should have held by the drafter's own chances.</summary>
    private readonly record struct Asked(bool Was, double Hoped);

    /// <summary>The drafts of replies running together from a block drafter: one pass for every reply that is asked
    /// for (<see cref="BatchPace.Ask"/>: those whose drafts pay) and has no copy draft, then the verify's
    /// <paramref name="room"/> rows to the likeliest drafts. False when a plain step is better than checking them.</summary>
    private bool DraftTogether(List<Job> active, IReadOnlyList<int[]>[] copies, int room, int[][] proposals, Asked[] asked)
    {
        int n = active.Count;
        var together = active.Select(j => j.Together ??= new BatchPace.Reply()).ToList();
        var wanted = _batchPace.Ask(together);
        var ask = BlockCandidates(together, wanted, copies, room);
        var chances = new float[n][];
        for (int i = 0; i < n; i++)
        {
            proposals[i] = copies[i].Count > 0 ? copies[i][0] : [];
            chances[i] = Enumerable.Repeat(CopyChance, proposals[i].Length).ToArray();
        }
        if (ask.Count > 0)
        {
            var made = _engine.DraftMany(ask.Select(i => active[i].Seq!).ToList(), ask.Select(i => active[i].Token).ToList(),
                Math.Min(Math.Max(1, room / Math.Max(1, chances.Count(c => c.Length > 0) + ask.Count)), Drafts));   // no more than its share is checked
            for (int k = 0; k < ask.Count; k++)
            {
                active[ask[k]].Pace ??= _engine.NewPace(Drafts);
                (proposals[ask[k]], chances[ask[k]]) = made[k];
                if (chances[ask[k]].Length > 0)
                {
                    chances[ask[k]][0] *= together[ask[k]].Trust;   // and so every chance after it
                }
            }
        }
        var (take, expected) = AllotRows(chances, room, rows => _batchPace.Floor(n, rows));
        foreach (int i in ask)
        {
            double hoped = 0, chance = 1 / together[i].Trust;
            for (int d = 0; d < take[i]; d++)
            {
                hoped += chance *= chances[i][d];
            }
            asked[i] = new Asked(true, hoped);
        }
        for (int i = 0; i < n; i++)
        {
            proposals[i] = proposals[i][..take[i]];
        }
        int drafts = take.Sum();
        if (drafts > 0 && _batchPace.Pays(n, n + drafts, n + expected))
        {
            return true;
        }
        foreach (int i in ask)
        {
            together[i].Drafted(0, 0, 0);   // the drafter's time brought nothing
        }
        return false;
    }

    // A verify needs at least one free row per draft source. Reserve one for
    // each available copy, then rotate trials among the least tried replies.
    internal static List<int> BlockCandidates(IReadOnlyList<BatchPace.Reply> replies, bool[] wanted,
        IReadOnlyList<int[]>[] copies, int room)
    {
        int slots = room - copies.Count(c => c.Count > 0 && c[0].Length > 0);
        return Enumerable.Range(0, wanted.Length)
            .Where(i => wanted[i] && copies[i].Count == 0)
            .OrderBy(i => replies[i].Asked)
            .Take(slots).ToList();
    }

    // What a copy draft's token is taken to be worth beside a drafter's: about seven in ten were kept on live servers,
    // most of the misses being whole tails after one wrong token.
    private const float CopyChance = 0.9f;

    /// <summary>
    /// How many of each reply's drafts a verify of <paramref name="room"/> draft rows checks: one at a time, always the
    /// likeliest next (its chance times that of every draft before it), while that is at least
    /// <paramref name="floor"/> of the rows the pass has; then an even share for each reply that drafts. And how many should hold.
    /// </summary>
    internal static (int[] Take, double Expected) AllotRows(IReadOnlyList<float[]> chances, int room, Func<int, float> floor)
    {
        double expected = 0;
        int n = chances.Count;
        var take = new int[n];
        var held = Enumerable.Repeat(1f, n).ToArray();
        for (int row = 0; row < room; row++)
        {
            int best = -1;
            float top = 0;
            for (int i = 0; i < n; i++)
            {
                if (take[i] < chances[i].Length && held[i] * chances[i][take[i]] > top)
                {
                    (best, top) = (i, held[i] * chances[i][take[i]]);
                }
            }
            if (best < 0 || top < floor(n + row))
            {
                break;
            }
            held[best] = top;
            take[best]++;
            expected += top;
        }
        // Few mixes of rows, since the first pass of each takes about twice as long (it is recorded): a reply's drafts are
        // none or an even share of the room, or all of it when no other reply drafts.
        int share = Math.Max(1, room / Math.Max(1, chances.Count(c => c.Length > 0)));
        int drafting = take.Count(t => t > 0), left = room;
        foreach (int i in Enumerable.Range(0, n).OrderByDescending(i => held[i] * take[i]))
        {
            int want = take[i] == 0 ? 0 : drafting == 1 && take[i] > share ? room : share;
            want = Math.Min(Math.Min(want, left), chances[i].Length);
            left -= want;
            take[i] = want;
        }
        expected = 0;
        for (int i = 0; i < n; i++)
        {
            float chance = 1;
            for (int d = 0; d < take[i]; d++)
            {
                expected += chance *= chances[i][d];
            }
        }
        return (take, expected);
    }

    /// <summary>An adapted reply's verdicts on every row of its drafts, worked out while the device verifies them: a
    /// row's verdict depends only on the rows before it, and the rows not kept are taken back afterwards. Null without
    /// adapters, or when one cannot go back that far (it is then stepped row by row after the verify).</summary>
    private static Task<EntailVerdict[]>? RuleAhead(IReadOnlyList<IEntailAdapter> adapters, int[] rows)
    {
        if (adapters.Count == 0 || !adapters.All(a => a.CanRewind(rows.Length - 1)))
        {
            return null;
        }
        return Task.Run(() =>
        {
            var perAdapter = new EntailVerdict[adapters.Count][];
            Parallel.For(0, adapters.Count, a =>
            {
                var verdicts = new EntailVerdict[rows.Length];
                for (int r = 0; r < rows.Length; r++)
                {
                    verdicts[r] = adapters[a].Step(rows[r]);
                }
                perAdapter[a] = verdicts;
            });
            return Enumerable.Range(0, rows.Length)
                .Select(r => EntailVerdict.Merge(perAdapter.Select(v => v[r]).ToList()))
                .ToArray();
        });
    }

    /// <summary>
    /// Speculative steps for replies running TOGETHER: each drafts tokens to follow the one chosen
    /// (its copy draft, else the drafter's), all their rows verify in one pass
    /// (<see cref="GpuEngine.VerifyMany"/>: the weights read once for the whole batch), and each
    /// reply takes the prefix it would have chosen anyway, its first other choice becoming the next
    /// step's token. Rows no reply's own draft took may go to draft branches. Exactly what plain
    /// batched steps give, sampled or greedy. A block drafter drafts for all of them in one pass
    /// (<see cref="GpuEngine.DraftMany"/>) and the verify's rows go to the likeliest drafts of any
    /// reply (<see cref="AllotRows"/>). Returns false (the caller runs <see cref="StepAll"/>)
    /// for a contrasted reply, which the lone-reply <see cref="Speculate"/> handles,
    /// and when no reply has a draft on a model without a drafter; finished replies are completed here.
    /// </summary>
    private bool SpeculateAll(List<Job> active)
    {
        // Verified one after another (a distributed model), only the last reply's rows are there to be read: plain steps.
        if (active.Any(j => j.Run.WantsContrast) || !_engine.VerifiesTogether)
        {
            return false;
        }
        var (drafter, copying) = MayDraft(together: true);
        if (!drafter && !copying)
        {
            return false;
        }
        // The verify scores every draft row in one pass; keep it within MaxBatch rows so it
        // runs in the same f32 GEMV regime as plain batched steps (a larger pass crosses into
        // the bf16 GEMM, whose rounding moves a near-tie token). A full batch has no draft room.
        int room = GpuEngine.MaxBatch - active.Count;
        if (room <= 0)
        {
            return false;
        }
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        var next = new int?[active.Count];
        for (int i = 0; i < active.Count; i++)
        {
            var pending = active[i].Pending;
            active[i].Pending = null;
            next[i] = pending ?? active[i].Run.Next();
        }
        var joining = new List<Job>();
        for (int i = active.Count - 1; i >= 0; i--)
        {
            if (next[i] is { } token)
            {
                active[i].Token = token;
            }
            else
            {
                var job = active[i];
                active.RemoveAt(i);
                Finished(job, joining, active.Count);
            }
        }
        if (active.Count == 0)
        {
            active.AddRange(joining);
            return true;
        }
        try
        {
            int n = active.Count;
            room = GpuEngine.MaxBatch - n;   // a reply may have ended just now
            bool blocks = drafter && _engine.DraftsInBlocks;
            var asked = new Asked[n];
            int perSeq = blocks ? room : room / n, extra = blocks ? 0 : room % n;
            // Copy drafts first, on the host: what the context says comes next.
            var copies = new IReadOnlyList<int[]>[n];
            for (int i = 0; i < n; i++)
            {
                var job = active[i];
                job.Context ??= NewContext(job);
                job.Context?.Add(job.Token);
                int cap = perSeq + (i < extra ? 1 : 0);
                copies[i] = copying ? CopyDrafts(job, GpuEngine.MaxDrafts, MayBranch(job) ? DraftBranchCount : 1) : [];
                if (copies[i].Count > 0 && copies[i][0].Length > cap)
                {
                    copies[i] = [copies[i][0][..cap], .. copies[i].Skip(1)];
                }
            }
            if (!drafter && copies.All(c => c.Count == 0 || c[0].Length == 0))
            {
                // Nothing to verify: plain batched steps, with the tokens already chosen.
                foreach (var job in active)
                {
                    job.Context?.Truncate(job.Context.Count - 1);
                    job.Pending = job.Token;
                }
                return false;
            }
            var proposals = new int[n][];
            var rulings = new Task<EntailVerdict[]>?[n];
            var plans = new int[n][][];
            var starts = new int[n][];
            var seqs = new List<GpuSequence>();
            var rows = new List<int[]>();
            if (blocks)
            {
                if (!Device(() => DraftTogether(active, copies, room, proposals, asked)))
                {
                    // Plain steps are the faster now, with the tokens already chosen.
                    foreach (var job in active)
                    {
                        job.Context?.Truncate(job.Context.Count - 1);
                        job.Pending = job.Token;
                    }
                    return false;
                }
            }
            long verifyTicks = 0;
            long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
            Device(() =>
            {
                int used = blocks ? n + proposals.Sum(p => p.Length) : 0;
                for (int i = 0; i < n && !blocks; i++)
                {
                    var job = active[i];
                    int cap = perSeq + (i < extra ? 1 : 0);
                    if (copies[i].Count > 0)
                    {
                        proposals[i] = copies[i][0];
                    }
                    else if (drafter)
                    {
                        job.Pace ??= _engine.NewPace(Drafts);
                        var proposal = _engine.Draft(job.Seq!, job.Token, Math.Min(job.Pace.Next, cap));
                        proposals[i] = proposal[..Math.Min(proposal.Length, job.Pace.Worth(_engine.LastDraftShares))];
                    }
                    else
                    {
                        proposals[i] = [];
                    }
                    used += 1 + proposals[i].Length;
                }
                // Rows left over: draft branches for replies whose copy draft has a rival.
                int left = GpuEngine.MaxBatch - used;
                var twins = new List<(int Job, GpuSequence Seq, int[] Rows)>();
                for (int i = 0; i < n; i++)
                {
                    var job = active[i];
                    plans[i] = [[job.Token, .. proposals[i]]];
                    if (left < 2 || copies[i].Count == 0 || !MayBranch(job) || !(drafter || copies[i].Count > 1) || !Gate.Open())
                    {
                        continue;
                    }
                    var rivals = Rivals(job, job.Token, copies[i][0], copies[i].Skip(1).ToList(), DraftBranchCount - 1);
                    var len = new List<int>();
                    foreach (var r in rivals)
                    {
                        int l = Math.Min(r.Length, left - 1);
                        if (l < 1)
                        {
                            break;
                        }
                        len.Add(l);
                        left -= 1 + l;
                    }
                    int made = len.Count == 0 ? 0 : ReadyTwins(job, len.Count);
                    for (int b = len.Count - 1; b >= made; b--)
                    {
                        left += 1 + len[b];   // no twin for it: the rows go back
                    }
                    for (int b = 0; b < made; b++)
                    {
                        int[] branch = [job.Token, .. rivals[b][..len[b]]];
                        plans[i] = [.. plans[i], branch];
                        twins.Add((i, job.Branches![b], branch));
                    }
                }
                // Each reply's own rows first, in order, then the twins' (a reply's branches need not be adjacent).
                for (int i = 0; i < n; i++)
                {
                    seqs.Add(active[i].Seq!);
                    rows.Add(plans[i][0]);
                }
                foreach (var (_, seq, branch) in twins)
                {
                    seqs.Add(seq);
                    rows.Add(branch);
                }
                int at = 0;
                var rowAt = new int[rows.Count];
                for (int s = 0; s < rows.Count; s++)
                {
                    rowAt[s] = at;
                    at += rows[s].Length;
                }
                int t = n;
                for (int i = 0; i < n; i++)
                {
                    starts[i] = new int[plans[i].Length];
                    starts[i][0] = rowAt[i];
                    for (int b = 1; b < plans[i].Length; b++)
                    {
                        starts[i][b] = rowAt[t++];
                    }
                }
                for (int i = 0; i < n; i++)
                {
                    rulings[i] = RuleAhead(active[i].Adapters, plans[i][0]);   // an adapted reply has no branches
                }
                long verifyStart = System.Diagnostics.Stopwatch.GetTimestamp();
                _engine.VerifyMany(seqs, rows);
                verifyTicks = System.Diagnostics.Stopwatch.GetTimestamp() - verifyStart;
                return 0;
            });
            long t2 = System.Diagnostics.Stopwatch.GetTimestamp();
            _tDraft += t1 - t0;
            _tVerify += t2 - t1;
            var done = new List<Job>();
            bool replayed = _engine.LastPassReplayed;
            for (int i = 0; i < n; i++)
            {
                var job = active[i];
                var plan = plans[i];
                int from = job.Seq!.Position - plan[0].Length, first = starts[i][0];
                var ruled = rulings[i]?.GetAwaiter().GetResult();
                var walked = DraftBranches.Walk(plan, starts[i], row =>
                {
                    job.Row = row;
                    var verdict = job.Adapters.Length == 0 ? EntailVerdict.Merge([])
                        : ruled is not null ? ruled[row - first]
                        : EntailVerdict.Merge(job.Adapters.Select(a => a.Step(plan[0][row - first])).ToList());
                    job.Run.Fed(() => _engine.HostLogits(job.Row), verdict);
                    return (job.Run.Next(), false);
                });
                if (ruled is not null && walked.Kept < plan[0].Length)
                {
                    foreach (var adapter in job.Adapters)
                    {
                        adapter.Rewind(plan[0].Length - walked.Kept);
                    }
                }
                if (asked[i].Was)
                {
                    job.Together!.Drafted(proposals[i].Length, asked[i].Hoped, walked.Kept - 1);
                }
                int drafted = plan.Length == 1 ? plan[0].Length - 1 : plan.Sum(p => p.Length - 1);
                job.Run.Trace?.Verified(drafted, walked.Kept - 1, verifyTicks);
                var won = plan[walked.Winner];
                for (int r = 1; r < walked.Kept; r++)
                {
                    job.Context?.Add(won[r]);
                }
                job.Pending = walked.Pending;
                Device(() =>
                {
                    if (plan.Length > 1)
                    {
                        job.Branches!.Settle(_engine, job.Seq!, plan.Length - 1, walked.Winner, walked.Kept, from);
                    }
                    else
                    {
                        _engine.Accept(job.Seq!, walked.Kept);
                    }
                    return 0;
                });
                if (plan.Length > 1)
                {
                    SawBranches(job, plan, walked);
                }
                else
                {
                    int kept = walked.Kept;
                    if (copies[i].Count > 0)
                    {
                        job.CopyPace!.Saw(proposals[i].Length, kept - 1);
                        CountCopy(proposals[i].Length, kept - 1);
                    }
                    else if (proposals[i].Length > 0)
                    {
                        job.Pace!.Saw(proposals[i].Length, kept - 1);
                    }
                    _specCycles++;
                    _specDrafted += proposals[i].Length;
                    _specKept += kept - 1;
                    _specTokens += kept;
                    Interlocked.Increment(ref _specStepsTotal);
                    Interlocked.Add(ref _specDraftedTotal, proposals[i].Length);
                    Interlocked.Add(ref _specKeptTotal, kept - 1);
                }
                if (walked.Pending is null)
                {
                    done.Add(job);
                }
            }
            _tSpecFeed += System.Diagnostics.Stopwatch.GetTimestamp() - t2;
            if (blocks && replayed)
            {
                _batchPace.Drafted(n, rows.Sum(r => r.Length), Milliseconds(verifyTicks),
                    Milliseconds(System.Diagnostics.Stopwatch.GetTimestamp() - t0), asked.Any(a => a.Was));
            }
            else if (blocks)
            {
                _batchPace.First(drafted: true, Milliseconds(System.Diagnostics.Stopwatch.GetTimestamp() - t0));
            }
            foreach (var job in done)
            {
                active.Remove(job);
                Finished(job, joining, active.Count);
            }
            if (Timing && _specCycles >= 200)
            {
                double ms(long t) => t * 1e3 / System.Diagnostics.Stopwatch.Frequency / _specCycles;
                Console.Error.WriteLine($"batched speculative: {_specCycles} steps, {(double)_specTokens / _specCycles:F2} tokens/step, " +
                    $"{100.0 * _specKept / Math.Max(1, _specDrafted):F0}% of drafts kept; per step draft {ms(_tDraft):F2} ms, " +
                    $"verify {ms(_tVerify):F2} ms, choose {ms(_tSpecFeed):F2} ms" + (blocks ? $"; {_batchPace.Describe(n)}; {_engine.ManyPassesRecorded} passes recorded" : ""));
                _specCycles = _specDrafted = _specKept = _specTokens = 0;
                _tDraft = _tVerify = _tSpecFeed = 0;
            }
        }
        finally
        {
            active.AddRange(joining);
        }
        return true;
    }
}
