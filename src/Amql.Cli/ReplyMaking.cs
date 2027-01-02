namespace Amql.Cli;

/// <summary>One prompt for a reply maker: <see cref="Index"/> names it in the output and, with the job's seed and
/// <see cref="Temperature"/>, seeds its draws (<see cref="ReplyMaking.SeedFor"/>). <see cref="User"/> is the user message
/// the prompt renders, for a maker that sends the message rather than the tokens (<see cref="HttpReplyMaker"/>).</summary>
public readonly record struct ReplyPrompt(long Index, int[] Prompt, int MaxTokens, double Temperature, string? User = null);

/// <summary>A finished reply: its tokens, the stop token last when it ended on one.</summary>
public readonly record struct MadeReply(long Index, int[] Prompt, int[] Reply, bool Stopped);

/// <summary>
/// What makes the replies for <c>drafter replies</c>: the inference pipeline a container is served with. The CLI
/// supplies the prompts and writes the exact tokens; it adds no generation of its own. amql-server sets
/// <see cref="ReplyMaking.Open"/> and runs the command as <c>amql-server drafter-replies</c>.
/// </summary>
public interface IReplyMaker : IDisposable
{
    /// <summary>What it runs, for the log (drafting, batching, where the weights went).</summary>
    string Describe { get; }

    /// <summary>Replies to <paramref name="prompts"/>, up to <paramref name="batch"/> at once, each as it finishes (not in
    /// the prompts' order). A prompt's draws come from <see cref="ReplyMaking.SeedFor"/>(<paramref name="seed"/>, its
    /// index, its temperature) alone. The prompts are read one at a time from one thread at a time. A reply broken off
    /// by <paramref name="cancel"/> is not given.</summary>
    IEnumerable<MadeReply> Make(IEnumerable<ReplyPrompt> prompts, int batch, int seed, CancellationToken cancel);
}

/// <summary>The hook between <c>drafter replies</c> and the pipeline that makes its replies.</summary>
public static class ReplyMaking
{
    /// <summary>Opens a container's pipeline for replies; null where the command runs without one (plain amql-cli).</summary>
    public static Func<string, IReplyMaker>? Open { get; set; }

    /// <summary>A prompt's seed: from the job's seed, the record's index and the temperature alone, so a resumed job or
    /// another batch gives it the same seed.</summary>
    public static int SeedFor(int seed, long index, double temperature)
    {
        ulong h = 0xcbf29ce484222325UL;
        foreach (ulong part in new[] { (ulong)(uint)seed, (ulong)index, (ulong)BitConverter.DoubleToInt64Bits(temperature) })
        {
            h = (h ^ part) * 0x100000001b3UL;
            h ^= h >> 29;
        }
        return (int)(h & 0x7fffffff);
    }

    /// <summary>Runs an amql-cli command line in this process (amql-server's subcommands).</summary>
    public static int Run(string[] args) => Program.Run(args);
}
