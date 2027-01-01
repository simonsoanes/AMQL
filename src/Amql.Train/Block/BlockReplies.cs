using Amql.Inference;

namespace Amql.Train.Block;

/// <summary>One prompt for <see cref="BlockReplies"/>: <see cref="Index"/> names it in the output and seeds its own
/// random source, so a reply is the same whatever else is made beside it or whether the run was resumed.
/// <see cref="Temperature"/>, when given, is this prompt's own in place of <see cref="BlockReplies.Temperature"/>.</summary>
public readonly record struct ReplyPrompt(long Index, int[] Prompt, int MaxTokens, double? Temperature = null);

/// <summary>A finished reply: its tokens, a stop token last when it ended on one.</summary>
public readonly record struct MadeReply(long Index, int[] Prompt, int[] Reply, bool Stopped);

/// <summary>
/// The model's replies to many prompts, several sequences at a time on one engine, for a block drafter's data (the
/// recipes regenerate a dataset's replies with the model being drafted for). Up to <see cref="Batch"/> sequences are
/// live; each step runs them together in passes of at most <see cref="IReplyEngine.PassRows"/>, and a finished one
/// makes room for the next prompt. Each reply follows <see cref="BlockTapSource.Greedy"/>'s rule: a token is taken
/// (the best at temperature 0, else drawn from softmax(logits / temperature)), kept, and the reply ends on a stop
/// token or at its length. Nothing is tapped and nothing is written here.
/// <para>When the engine drafts (<see cref="IReplyEngine.Drafts"/>), a pass of n sequences checks up to
/// PassRows / n − 1 drafts each (none past four sequences in a pass of eight, when it steps plainly): each verify row
/// is read by the same rule, in order, from the model's own logits for that row, and a draft is kept only when the
/// token taken there equals it, since only then is the next row's context the reply's own. So a reply is always
/// the model's own: at temperature 0 its best token at each place, as a plain decode takes; above it a draw from the
/// model's distribution at each place. Each token taken uses one draw of the prompt's random source, as in a plain
/// decode, so with verify rows equal to a step's (the engine's row invariance) the tokens are a plain decode's own at
/// any temperature, with the same seed.</para>
/// </summary>
public sealed class BlockReplies(IReplyEngine engine)
{
    /// <summary>On a <see cref="GpuEngine"/>: plain decode, or drafting with its block drafter when
    /// <paramref name="draft"/> (<see cref="GpuReplyEngine"/> says when it cannot).</summary>
    public BlockReplies(GpuEngine engine, bool draft = false) : this(new GpuReplyEngine(engine, draft))
    {
    }

    /// <summary>Sequences live at once.</summary>
    public int Batch { get; init; } = 8;

    public double Temperature { get; init; }

    /// <summary>Folded into every prompt's own random source.</summary>
    public int Seed { get; init; } = 1;

    /// <summary>Runs the engine's work (a server's guest turn); null runs it in place.</summary>
    public Action<Action>? Turn { get; init; }

    /// <summary>Passes run so far: steps and verifies (a prefill is not counted).</summary>
    public long Passes { get; private set; }

    /// <summary>Drafts checked so far, and of them those kept.</summary>
    public long Drafted { get; private set; }

    public long Kept { get; private set; }

    /// <summary>A prompt's random source: from the seed and its index alone.</summary>
    public static Random RandomFor(int seed, long index) => new(unchecked((int)(index * 0x9E3779B1L ^ (long)seed * 0x85EBCA6BL ^ 0x5bd1e995L)));

    private sealed class Live(ReplyPrompt p, object seq, Random rng)
    {
        public ReplyPrompt P { get; } = p;
        public object Seq { get; } = seq;
        public Random Rng { get; } = rng;
        public List<int> Reply { get; } = [];

        /// <summary>Tokens taken and not yet kept in the reply; the last is fed to the next pass.</summary>
        public List<int> Taken { get; } = [];
        public double T;
        public bool Stopped;
    }

    private void Run(Action work)
    {
        if (Turn is { } turn)
        {
            turn(work);
        }
        else
        {
            work();
        }
    }

    /// <summary>Replies to <paramref name="prompts"/>, each as it finishes (not in the prompts' order).</summary>
    public IEnumerable<MadeReply> Make(IEnumerable<ReplyPrompt> prompts, IReadOnlySet<int> stop, CancellationToken cancel = default)
    {
        if (Batch < 1)
        {
            throw new ArgumentException("a batch holds at least one sequence");
        }
        using var source = prompts.GetEnumerator();
        bool more = true;
        var live = new List<Live>();
        var done = new List<MadeReply>();
        try
        {
            while (!cancel.IsCancellationRequested)
            {
                // Fill the batch: each new prompt's prefill gives its first token.
                while (more && live.Count < Batch && !cancel.IsCancellationRequested)
                {
                    if (!source.MoveNext())
                    {
                        more = false;
                        break;
                    }
                    var p = source.Current;
                    if (p.MaxTokens < 1)
                    {
                        continue;
                    }
                    Live? l = null;
                    Run(() =>
                    {
                        var seq = engine.NewSequence();
                        l = new Live(p, seq, RandomFor(Seed, p.Index)) { T = p.Temperature ?? Temperature };
                        try
                        {
                            l.Taken.Add(BlockTapSource.Pick(engine.Prefill(seq, p.Prompt), l.T, l.Rng));
                        }
                        catch
                        {
                            engine.Release(seq);
                            throw;
                        }
                    });
                    live.Add(l!);
                }
                if (live.Count == 0)
                {
                    yield break;
                }
                // Keep each sequence's tokens taken, up to a stop token or its length; those that end leave before the step.
                foreach (var l in live)
                {
                    foreach (int t in l.Taken)
                    {
                        l.Reply.Add(t);
                        if (stop.Contains(t))
                        {
                            l.Stopped = true;
                            break;
                        }
                        if (l.Reply.Count >= l.P.MaxTokens)
                        {
                            break;
                        }
                    }
                    int next = l.Taken[^1];
                    l.Taken.Clear();
                    l.Taken.Add(next);
                }
                var ending = live.Where(l => l.Stopped || l.Reply.Count >= l.P.MaxTokens).ToList();
                foreach (var l in ending)
                {
                    live.Remove(l);
                    Run(() => engine.Release(l.Seq));
                    done.Add(new MadeReply(l.P.Index, l.P.Prompt, [.. l.Reply], l.Stopped));
                }
                // The rest step together, a pass of at most PassRows sequences at a time.
                for (int from = 0; from < live.Count; from += engine.PassRows)
                {
                    var group = live.Skip(from).Take(engine.PassRows).ToList();
                    Run(() => Pass(group, stop));
                }
                foreach (var r in done)
                {
                    yield return r;
                }
                done.Clear();
            }
        }
        finally
        {
            foreach (var l in live)
            {
                Run(() => engine.Release(l.Seq));
            }
        }
    }

    /// <summary>One pass for <paramref name="group"/>: a verify of each one's token and drafts when it drafts and
    /// any draft was made, else a step. Leaves each one's tokens taken in <see cref="Live.Taken"/>.</summary>
    private void Pass(List<Live> group, IReadOnlySet<int> stop)
    {
        var seqs = group.Select(l => l.Seq).ToList();
        var tokens = group.Select(l => l.Taken[^1]).ToArray();
        int each = Math.Min(GpuEngine.MaxDrafts, engine.PassRows / group.Count - 1);
        var drafts = engine.Drafts && each >= 1 ? engine.Draft(seqs, tokens, each) : null;
        Passes++;
        if (drafts is null || drafts.All(d => d.Length == 0))
        {
            engine.Step(seqs, tokens);
            for (int i = 0; i < group.Count; i++)
            {
                group[i].Taken[0] = BlockTapSource.Pick(engine.Logits(i), group[i].T, group[i].Rng);
            }
            return;
        }
        var rows = group.Select((l, i) => (int[])[tokens[i], .. drafts[i].Take(each)]).ToList();
        engine.Verify(seqs, rows);
        int at = 0;
        for (int i = 0; i < group.Count; i++)
        {
            var l = group[i];
            var r = rows[i];
            l.Taken.Clear();
            // Row k's logits are the reply's own while every draft before it was the token taken there.
            int used = 0;
            while (true)
            {
                int t = BlockTapSource.Pick(engine.Logits(at + used), l.T, l.Rng);
                used++;
                l.Taken.Add(t);
                if (used == r.Length || r[used] != t || stop.Contains(t) || l.Reply.Count + l.Taken.Count >= l.P.MaxTokens)
                {
                    break;
                }
            }
            Drafted += r.Length - 1;
            Kept += used - 1;
            at += r.Length;
        }
        for (int i = 0; i < group.Count; i++)
        {
            engine.Accept(group[i].Seq, group[i].Taken.Count);
        }
    }
}
