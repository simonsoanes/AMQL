using Amql.Inference;
using Amql.Safetensors;

namespace Amql.Train.Block;

/// <summary>
/// Makes training sequences for a block drafter on the model's engine (4.1 of
/// docs/block-drafter-generation.md). The engine must hold a block drafter, which decides the layers
/// tapped. Two sources:
/// <list type="bullet">
/// <item><see cref="Greedy"/>: the model answers a prompt greedily (a decode), then prompt and reply run
/// through one prefill with every chunk tapped. Every row of an anchor in the reply is valid.</item>
/// <item><see cref="Text"/>: any tokens run through one prefill with every chunk tapped and every row's
/// final hidden state kept; the model's top token at each position comes from the drafter trainer's
/// head (<see cref="BlockDrafterTrainer.Predict"/>), and rows are weighed by agreement (4.2).</item>
/// </list>
/// The sequences stay in memory; nothing is written.
/// </summary>
public sealed class BlockTapSource(GpuEngine engine, int block, Func<float[], int, int[]> predict)
{
    private readonly int _width = (engine.BlockTapLayers ?? throw new ArgumentException("the engine has no block drafter to say which layers to tap")).Count
                                  * engine.HiddenWidth;

    public int TapWidth => _width;

    /// <summary>Rows a block (the anchor and its drafts).</summary>
    public int Block => block;

    /// <summary>The share of a sequence's positions kept as anchors (a random sample): training then sees more
    /// tokens for the same steps.</summary>
    public double AnchorShare { get; set; } = 1.0;

    /// <summary>Keep the model's final-normed hidden state at every position (BF16) on each sequence, for the
    /// distributional losses: a greedy reply's prefill then computes it too.</summary>
    public bool KeepHidden { get; set; }

    /// <summary>Runs the engine's work: a server makes each call a guest turn between its requests' iterations (the
    /// engine is the one it serves from), so a reply is made a few steps at a time. Null runs it in place. A step's
    /// logits are read inside the turn that made them: the engine's host buffers are the batch's again after it.</summary>
    public Action<Action>? Turn { get; set; }

    /// <summary>Steps of a greedy reply in one <see cref="Turn"/>.</summary>
    public int StepsATurn { get; set; } = 16;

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

    private static int ArgMax(float[] logits)
    {
        int best = 0;
        for (int v = 1; v < logits.Length; v++)
        {
            if (logits[v] > logits[best]) best = v;
        }
        return best;
    }

    /// <summary>The model's greedy reply to <paramref name="prompt"/> (up to <paramref name="maxTokens"/>, ending at a
    /// stop token), tapped; anchors in the reply. Null when the reply is shorter than a block.</summary>
    public BlockSequence? Greedy(int[] prompt, IReadOnlySet<int> stop, int maxTokens, Random rng, CancellationToken cancel = default)
    {
        var reply = new List<int>();
        GpuSequence? seq = null;
        try
        {
            int next = 0;
            Run(() =>
            {
                seq = engine.NewSequence();
                next = ArgMax(engine.Prefill(seq, prompt));
            });
            bool ended = false;
            while (!ended && reply.Count < maxTokens && !cancel.IsCancellationRequested)
            {
                Run(() =>
                {
                    for (int i = 0; i < StepsATurn && reply.Count < maxTokens; i++)
                    {
                        reply.Add(next);
                        if (stop.Contains(next) || reply.Count >= maxTokens)
                        {
                            ended = true;
                            return;
                        }
                        next = ArgMax(engine.Step([seq!], [next])[0]);
                    }
                });
            }
        }
        finally
        {
            if (seq is not null)
            {
                Run(() => engine.Release(seq));
            }
        }
        if (reply.Count <= block || cancel.IsCancellationRequested)
        {
            return null;
        }
        int[] all = [.. prompt, .. reply];
        (ushort[] Taps, float[]? Hidden) tapped = default;
        Run(() => tapped = Tapped(all, hidden: KeepHidden));
        var (taps, hidden) = tapped;
        return new BlockSequence { Tokens = all, Taps = taps, Hidden = KeepHidden ? Bf16(hidden!) : null, Source = "greedy" }
            .WithAnchors(prompt.Length, block, rng, AnchorShare);
    }

    /// <summary><paramref name="tokens"/> as they are, tapped, with the model's own choice at every position;
    /// anchors from <paramref name="from"/> on. Null when there is no room for a block after it.</summary>
    public BlockSequence? Text(int[] tokens, int from, Random rng)
    {
        if (tokens.Length - Math.Max(1, from) <= block)
        {
            return null;
        }
        (ushort[] Taps, float[]? Hidden) tapped = default;
        Run(() => tapped = Tapped(tokens, hidden: true));
        var (taps, hidden) = tapped;
        // Row i of the hidden states predicts token i + 1 (the trainer's head, on its own device: a turn too).
        int[] choice = [];
        Run(() => choice = predict(hidden!, tokens.Length));
        var predicted = new int[tokens.Length];
        for (int i = 1; i < tokens.Length; i++)
        {
            predicted[i] = choice[i - 1];
        }
        return new BlockSequence { Tokens = tokens, Taps = taps, Predicted = predicted, Hidden = KeepHidden ? Bf16(hidden!) : null, Source = "text" }
            .WithAnchors(from, block, rng, AnchorShare);
    }

    private static ushort[] Bf16(float[] values)
    {
        var bf = new ushort[values.LongLength];
        for (long i = 0; i < values.LongLength; i++)
        {
            bf[i] = BitPattern.EncodeBf16(values[i]);
        }
        return bf;
    }

    /// <summary>One prefill of <paramref name="tokens"/> with every chunk tapped (and every row's final hidden state).</summary>
    private (ushort[] Taps, float[]? Hidden) Tapped(int[] tokens, bool hidden)
    {
        var taps = new ushort[(long)tokens.Length * _width];
        int seen = 0;
        engine.BlockTapProbe = (position, rows, values) =>
        {
            for (long i = 0; i < (long)rows * _width; i++)
            {
                taps[(long)position * _width + i] = BitPattern.EncodeBf16(values[i]);
            }
            seen += rows;
        };
        var seq = engine.NewSequence();
        float[]? states = null;
        try
        {
            if (hidden)
            {
                states = engine.PrefillHidden(seq, tokens);
            }
            else
            {
                engine.Prefill(seq, tokens);
            }
        }
        finally
        {
            engine.BlockTapProbe = null;
            engine.Release(seq);
        }
        if (seen != tokens.Length)
        {
            throw new InvalidOperationException($"the prefill tapped {seen} of {tokens.Length} rows");
        }
        return (taps, states);
    }
}
