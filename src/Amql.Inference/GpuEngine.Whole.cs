namespace Amql.Inference;

// ── prompts read whole ───────────────────────────────────────────────────────
//
// A stack whose softmax layers attend both ways (ComponentOpPlan.ReadsWhole)
// needs every key of a prompt before its first query, so the prompt is one
// chunk: a layer writes all its keys, then each row sees to the prompt's end
// (amqe_set_reach, as an image's rows do). Recurrent layers run forwards as
// always. Such a sequence starts at 0 and is read once: no fork, no step.

public sealed partial class GpuEngine
{
    /// <summary>The longest prompt, in tokens, a model that reads prompts whole takes: the scratch is
    /// sized by it when the engine is built. AMQL_WHOLE_PROMPT sets it.</summary>
    public static int WholePromptRows { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("AMQL_WHOLE_PROMPT"), out int set) && set > 0 ? Math.Clamp(set, 64, 32768) : 4096;

    /// <summary>The longest prompt this engine reads, or null when only the context limits it.</summary>
    public int? LongestPrompt => _plan.ReadsWhole ? _chunkRows : null;

    private static int WholeRowsFor(bool distributed) => !distributed
        ? WholePromptRows
        : throw new UnsupportedOperatorException("attention both ways on a distributed model");

    private void CheckWhole(GpuSequence seq, int tokens)
    {
        if (seq.Position != 0 || seq.Images is not null)
        {
            throw new InvalidOperationException("a model that attends both ways reads a text prompt whole, from its first token");
        }
        if (tokens > _chunkRows)
        {
            throw new ArgumentException($"a prompt of {tokens} tokens: this model reads prompts whole, up to {_chunkRows} tokens (AMQL_WHOLE_PROMPT)");
        }
    }

    private void NotWhole(string what)
    {
        if (_plan.ReadsWhole)
        {
            throw new InvalidOperationException($"{what}: a model that attends both ways keeps no state a later token could follow");
        }
    }

    private void NotReadout(string what)
    {
        if (_plan.Output is { Readout: true })
        {
            throw new InvalidOperationException($"{what}: the head scores answers, not tokens, so this model generates nothing");
        }
    }

    /// <summary>Before a pass of a model that reads prompts whole: each row sees to the end of its own segment.</summary>
    private void SeeWhole(int[] start, int[] rows)
    {
        if (!_plan.ReadsWhole)
        {
            return;
        }
        var reach = new int[start[^1] + rows[^1]];
        for (int s = 0; s < start.Length; s++)
        {
            for (int r = 0; r < rows[s]; r++)
            {
                reach[start[s] + r] = rows[s] - 1 - r;
            }
        }
        if (_reach == IntPtr.Zero)
        {
            _reach = Alloc(_chunkRows * 4L);
        }
        Upload(_reach, reach);
    }
}
