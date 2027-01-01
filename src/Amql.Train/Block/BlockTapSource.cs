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
    /// <summary>Where the taps come from (<see cref="BlockTapMode"/>); <see cref="BlockTapMode.Whole"/> unless set.</summary>
    public BlockTapMode Mode { get; set; } = BlockTapMode.Whole;

    /// <summary>Rows a pass in <see cref="BlockTapMode.Serving"/> for a text's reply: a verify pass's (the block's)
    /// unless set.</summary>
    public int ServingRows { get; set; } = block;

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

    /// <summary>The temperature a reply from <see cref="Greedy"/> is sampled at: 0 (the default) takes the model's best
    /// token at every step; above it, a token drawn from the model's distribution at that temperature (no top-p or
    /// top-k), with the caller's random source. A sampled reply's targets are its own tokens.</summary>
    public double Temperature { get; set; }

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

    /// <summary>The token a reply takes after <paramref name="logits"/>: the best at temperature 0, else one drawn
    /// from softmax(logits / temperature).</summary>
    internal static int Pick(ReadOnlySpan<float> logits, double temperature, Random rng)
    {
        if (temperature <= 0)
        {
            return ArgMax(logits);
        }
        float top = logits[0];
        foreach (float x in logits)
        {
            top = Math.Max(top, x);
        }
        double max = top, sum = 0;
        var p = new double[logits.Length];
        for (int v = 0; v < logits.Length; v++)
        {
            p[v] = Math.Exp((logits[v] - max) / temperature);
            sum += p[v];
        }
        double u = rng.NextDouble() * sum;
        for (int v = 0; v < logits.Length; v++)
        {
            u -= p[v];
            if (u <= 0)
            {
                return v;
            }
        }
        return ArgMax(logits);
    }

    private static int ArgMax(ReadOnlySpan<float> logits)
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
        bool serving = Mode == BlockTapMode.Serving;
        // Serving: the prompt's taps from its pass as served, the reply's from the decode's own steps (each row its
        // step's, the last token stepped once more for its own).
        var taps = serving ? new ushort[(long)(prompt.Length + maxTokens) * _width] : null;
        int tapped = 0;
        GpuSequence? seq = null;
        void Keep(int position, int rows, float[] values)
        {
            if (position + rows > prompt.Length + maxTokens)
            {
                throw new InvalidOperationException($"a tap at {position} past the {prompt.Length + maxTokens} rows kept");
            }
            for (long i = 0; i < (long)rows * _width; i++)
            {
                taps![(long)position * _width + i] = BitPattern.EncodeBf16(values[i]);
            }
            tapped += rows;
        }
        void StepTap(GpuSequence s, int position, float[] values)
        {
            if (ReferenceEquals(s, seq)) Keep(position, 1, values);
        }
        // Probes are set inside a turn and put back in it: between turns the engine serves others.
        void Probed(Action work)
        {
            if (!serving)
            {
                work();
                return;
            }
            engine.BlockTapProbe = Keep;
            engine.BlockStepTapProbe = StepTap;
            try
            {
                work();
            }
            finally
            {
                engine.BlockTapProbe = null;
                engine.BlockStepTapProbe = null;
            }
        }
        try
        {
            int next = 0;
            Run(() => Probed(() =>
            {
                seq = engine.NewSequence();
                next = Pick(engine.Prefill(seq, prompt), Temperature, rng);
            }));
            bool ended = false;
            while (!ended && reply.Count < maxTokens && !cancel.IsCancellationRequested)
            {
                Run(() => Probed(() =>
                {
                    for (int i = 0; i < StepsATurn && reply.Count < maxTokens; i++)
                    {
                        reply.Add(next);
                        if (stop.Contains(next) || reply.Count >= maxTokens)
                        {
                            ended = true;
                            if (serving)
                            {
                                engine.Step([seq!], [next]);
                            }
                            return;
                        }
                        next = Pick(engine.Step([seq!], [next])[0], Temperature, rng);
                    }
                }));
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
        float[]? hidden = null;
        if (serving)
        {
            if (tapped != all.Length)
            {
                throw new InvalidOperationException($"the prompt and the decode tapped {tapped} of {all.Length} rows");
            }
            Array.Resize(ref taps, all.Length * _width);
            if (KeepHidden)
            {
                // The hidden states (for the distributional losses) from a pass over the whole sequence: they are the
                // targets, not what the drafter reads.
                Run(() => hidden = HiddenOnly(all));
            }
        }
        else
        {
            (ushort[] Taps, float[]? Hidden) made = default;
            Run(() => made = Tapped(all, hidden: KeepHidden, exact: Mode == BlockTapMode.Exact));
            (taps, hidden) = made;
        }
        return new BlockSequence { Tokens = all, Taps = taps!, Hidden = KeepHidden ? Bf16(hidden!) : null, Source = "greedy" }
            .WithAnchors(prompt.Length, block, rng, AnchorShare);
    }

    /// <summary><paramref name="tokens"/> as they are, tapped, with the model's own choice at every position;
    /// anchors from <paramref name="from"/> on. Null when there is no room for a block after it.</summary>
    /// <remarks>With <paramref name="ownTargets"/>, the sequence's own tokens are its targets, as for a reply the model
    /// made (<see cref="BlockSequence.Predicted"/> left null, so no row is weighed by agreement and the head is not
    /// run for it).</remarks>
    public BlockSequence? Text(int[] tokens, int from, Random rng, bool ownTargets = false)
    {
        if (tokens.Length - Math.Max(1, from) <= block)
        {
            return null;
        }
        var (taps, hidden) = Mode == BlockTapMode.Serving ? ServingTapped(tokens, Math.Max(1, from)) : TappedInTurn(tokens);
        if (ownTargets)
        {
            return new BlockSequence { Tokens = tokens, Taps = taps, Hidden = KeepHidden ? Bf16(hidden!) : null, Source = "text, own targets" }
                .WithAnchors(from, block, rng, AnchorShare);
        }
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

    private (ushort[] Taps, float[] Hidden) TappedInTurn(int[] tokens)
    {
        (ushort[] Taps, float[]? Hidden) made = default;
        Run(() => made = Tapped(tokens, hidden: true, exact: Mode == BlockTapMode.Exact));
        return (made.Taps, made.Hidden!);
    }

    /// <summary>Every row's final hidden state from one prefill of <paramref name="tokens"/>, nothing tapped.</summary>
    private float[] HiddenOnly(int[] tokens)
    {
        var seq = engine.NewSequence();
        try
        {
            return engine.PrefillHidden(seq, tokens);
        }
        finally
        {
            engine.Release(seq);
        }
    }

    /// <summary>
    /// <see cref="BlockTapMode.Serving"/> for a text: the tokens before <paramref name="from"/> (its prompt) in one
    /// prefill as served, the rest in passes of <see cref="ServingRows"/> as a verify reads them, a few passes a turn;
    /// every row tapped and its final hidden state kept.
    /// </summary>
    private (ushort[] Taps, float[] Hidden) ServingTapped(int[] tokens, int from)
    {
        var taps = new ushort[(long)tokens.Length * _width];
        var states = new float[(long)tokens.Length * engine.HiddenWidth];
        int seen = 0;
        void Keep(int position, int rows, float[] values)
        {
            for (long i = 0; i < (long)rows * _width; i++)
            {
                taps[(long)position * _width + i] = BitPattern.EncodeBf16(values[i]);
            }
            seen += rows;
        }
        GpuSequence? seq = null;
        void Pass(int start, int end)
        {
            engine.BlockTapProbe = Keep;
            try
            {
                var h = engine.PrefillHidden(seq!, tokens.AsSpan(start, end - start));
                Array.Copy(h, 0, states, (long)start * engine.HiddenWidth, h.LongLength);
            }
            finally
            {
                engine.BlockTapProbe = null;
            }
        }
        int rows = Math.Max(1, ServingRows);
        try
        {
            Run(() =>
            {
                seq = engine.NewSequence();
                Pass(0, from);
            });
            for (int at = from; at < tokens.Length;)
            {
                Run(() =>
                {
                    for (int i = 0; i < StepsATurn && at < tokens.Length; i++)
                    {
                        int end = Math.Min(tokens.Length, at + rows);
                        Pass(at, end);
                        at = end;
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
        if (seen != tokens.Length)
        {
            throw new InvalidOperationException($"the passes tapped {seen} of {tokens.Length} rows");
        }
        return (taps, states);
    }

    /// <summary>One prefill of <paramref name="tokens"/> with every chunk tapped (and every row's final hidden state);
    /// <paramref name="exact"/> runs it with f32 products (<see cref="GpuEngine.ExactPrefill"/>), as decode's are.</summary>
    private (ushort[] Taps, float[]? Hidden) Tapped(int[] tokens, bool hidden, bool exact = false)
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
        bool wasExact = engine.ExactPrefill;
        try
        {
            if (exact)
            {
                engine.ExactPrefill = true;
            }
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
            if (exact)
            {
                engine.ExactPrefill = wasExact;
            }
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

/// <summary>Where a block drafter's training taps come from (docs/block-drafter-generation.md, section 8).</summary>
public enum BlockTapMode
{
    /// <summary>One prefill of the whole sequence, as fast as the engine's prompt passes go (BF16 products from 9
    /// rows a chunk).</summary>
    Whole,

    /// <summary>One prefill of the whole sequence with f32 products, as decode's are
    /// (<see cref="GpuEngine.ExactPrefill"/>); slower.</summary>
    Exact,

    /// <summary>As serving makes them: the prompt's from its prefill; a greedy reply's from its own decode steps; a
    /// text's reply from passes of a verify's rows. Free for greedy replies, slow for texts.</summary>
    Serving,
}
