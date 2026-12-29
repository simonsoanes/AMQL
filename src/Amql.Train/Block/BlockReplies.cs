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
/// live; each step runs them together in passes of at most <see cref="GpuEngine.MaxBatch"/>, and a finished one
/// makes room for the next prompt. Each reply follows <see cref="BlockTapSource.Greedy"/>'s rule: a token is taken
/// (the best at temperature 0, else drawn from softmax(logits / temperature)), kept, and the reply ends on a stop
/// token or at its length. Nothing is tapped and nothing is written here.
/// </summary>
public sealed class BlockReplies(GpuEngine engine)
{
    /// <summary>Sequences live at once.</summary>
    public int Batch { get; init; } = 8;

    public double Temperature { get; init; }

    /// <summary>Folded into every prompt's own random source.</summary>
    public int Seed { get; init; } = 1;

    /// <summary>Runs the engine's work (a server's guest turn); null runs it in place.</summary>
    public Action<Action>? Turn { get; init; }

    /// <summary>A prompt's random source: from the seed and its index alone.</summary>
    public static Random RandomFor(int seed, long index) => new(unchecked((int)(index * 0x9E3779B1L ^ (long)seed * 0x85EBCA6BL ^ 0x5bd1e995L)));

    private sealed class Live(ReplyPrompt p, GpuSequence seq, Random rng)
    {
        public ReplyPrompt P { get; } = p;
        public GpuSequence Seq { get; } = seq;
        public Random Rng { get; } = rng;
        public List<int> Reply { get; } = [];
        public int Next;
        public double T;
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
                            l.Next = BlockTapSource.Pick(engine.Prefill(seq, p.Prompt), l.T, l.Rng);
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
                // Keep each sequence's token; those that end leave before the step.
                foreach (var l in live)
                {
                    l.Reply.Add(l.Next);
                }
                var ending = live.Where(l => stop.Contains(l.Next) || l.Reply.Count >= l.P.MaxTokens).ToList();
                foreach (var l in ending)
                {
                    live.Remove(l);
                    Run(() => engine.Release(l.Seq));
                    done.Add(new MadeReply(l.P.Index, l.P.Prompt, [.. l.Reply], stop.Contains(l.Next)));
                }
                // The rest step together, a pass of at most MaxBatch sequences at a time.
                for (int from = 0; from < live.Count; from += GpuEngine.MaxBatch)
                {
                    var group = live.Skip(from).Take(GpuEngine.MaxBatch).ToList();
                    Run(() =>
                    {
                        var logits = engine.Step(group.Select(l => l.Seq).ToList(), group.Select(l => l.Next).ToArray());
                        for (int i = 0; i < group.Count; i++)
                        {
                            group[i].Next = BlockTapSource.Pick(logits[i], group[i].T, group[i].Rng);
                        }
                    });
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
}
