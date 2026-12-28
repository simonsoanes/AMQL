using System.Diagnostics;
using Amql.Hf.Datasets;
using Amql.Inference;
using Amql.Train;
using Amql.Train.Block;
using Amql.Vindex3;

namespace Amql.Cli;

/// <summary>What a block drafter run is asked for (docs/block-drafter-generation.md 4): the CLI's <c>drafter train</c>
/// options and a server's <c>/amql/drafter-runs</c> request both come to this.</summary>
public sealed class DrafterJobOptions
{
    /// <summary>Conversations: local JSONL or Parquet files, or Hub datasets (<c>hf://datasets/owner/name</c>).</summary>
    public IReadOnlyList<string> Data { get; init; } = [DrafterJob.DefaultData];

    /// <summary>Records whose <c>source</c> holds one of these are left out.</summary>
    public IReadOnlyList<string> Skips { get; init; } = DrafterJob.DefaultSkips;

    public long Tokens { get; init; } = 5_000_000;
    public double GreedyShare { get; init; } = 0.25;
    public int MaxTokens { get; init; } = 768;
    public int MaxPositions { get; init; } = 4096;
    public int Held { get; init; } = 32;
    public BlockWeighting Weighting { get; init; } = BlockWeighting.Decay;
    public double DpaceAlpha { get; init; } = 0.5;
    public BlockTokenLoss TokenLoss { get; init; } = BlockTokenLoss.CrossEntropy;
    public double LkEta { get; init; } = 3.0;
    public bool SelectorStopGradient { get; init; }

    /// <summary>Anchors a step; null takes what fits, at most 512.</summary>
    public int? Anchors { get; init; }

    public double AnchorShare { get; init; } = 0.25;
    public int PerSequence { get; init; } = 32;
    public double LearningRate { get; init; } = 3e-4;
    public int Warmup { get; init; } = 200;
    public long ScheduleTokens { get; init; }
    public bool ConstantRate { get; init; }
    public double SelectorWeight { get; init; } = 1.0;
    public double SelectorWarmup { get; init; } = 0.0005;
    public double SelectorRamp { get; init; } = 0.0005;
    public long EvalEvery { get; init; } = 250_000;
    public int SaveEvery { get; init; } = 1000;
    public double BufferGb { get; init; } = 4;
    public double TrainMemoryGb { get; init; } = 8;
    public double HeadroomGb { get; init; } = 1.5;
    public int Seed { get; init; } = 1;
}

/// <summary>The trainer of a container's block drafter, with what was read to make it.</summary>
public sealed class DrafterTrainerParts : IDisposable
{
    public required BlockDrafterTrainer Trainer { get; init; }
    public required BlockDraftPolicy Policy { get; init; }
    public required BlockDrafterMemory Memory { get; init; }
    public required KvRounding KvFormat { get; init; }
    public required int Hidden { get; init; }
    public required int Vocab { get; init; }
    public required int Layers { get; init; }

    public string Describe() =>
        $"{Layers} layers, window {Policy.Window}, block {Policy.Block}, taps {string.Join(", ", Policy.TapLayers)}, KV {KvFormat}, " +
        $"{Trainer.Parameters.Sum(p => p.Var.Value.Length):N0} weights; rows weighed by {Trainer.Weighting}, scored by {Trainer.TokenLoss}" +
        (Policy.Rank > 0 ? $"; a path selector of rank {Policy.Rank} over the top {Policy.TopK}" : "");

    public void Dispose() => Trainer.Dispose();
}

/// <summary>Where the engine and the trainer agree on the held-out anchors (section 6's first check).</summary>
public sealed record DrafterAgreement(long Same, long All, int WholeBlocks, int Blocks, double EngineKept, double TrainerKept,
    IReadOnlyDictionary<string, (int Same, int All)> ByPlace, IReadOnlyList<(int Same, int All)> ByRow,
    IReadOnlyList<(float From, float To, int Same, int All)> RowOneByMargin, int Differences, double? MarginMedian, double? MarginMax);

/// <summary>A greedy bench: tokens a second of plain decode and with the drafter, and replies that differ.</summary>
public sealed record DrafterBench(int Replies, int Mismatches, double Plain, double Drafted, double TokensAStep);

/// <summary>Counts of the data a run's stream read.</summary>
public sealed class DrafterDataCounts
{
    public long Greedy, Text, Skipped;
    public int Files;
    public long Rows;
    public Func<int> GroupsRead = () => 0;
}

/// <summary>
/// The pieces of a block drafter run that the CLI (<c>amql-cli drafter train</c>, <c>drafter measure</c>) and a server's
/// drafter runs share: the trainer from a container's drafter, the stream of sequences made on an engine from
/// conversations, the held-out set, the engine-against-trainer agreement and a lossless speed bench.
/// </summary>
public static class DrafterJob
{
    /// <summary>The conversations read when none are given: a public instruction set of chat, code and maths replies
    /// (ODC-BY), streamed from the Hub, with its refusal and multilingual parts left out.</summary>
    public const string DefaultData = "hf://datasets/allenai/tulu-3-sft-mixture";
    public static readonly string[] DefaultSkips = ["wildjailbreak", "wildguard", "coconot", "aya"];

    /// <summary>A small fixed bench (code, JSON, prose), the same everywhere, for the gate's speed and lossless check.</summary>
    public static readonly string[] BenchPrompts =
    [
        "Write a Python function that merges two sorted lists into one sorted list, with a short docstring.",
        "Write a C# method that counts the words in a string, ignoring punctuation.",
        "Return a JSON object describing a book with fields title, author, year and a list of three tags.",
        "Give a JSON array of four planets, each an object with name and number of moons.",
        "Explain in two paragraphs why the sky looks blue during the day and red at sunset.",
        "Write a short story of about one hundred words about a lighthouse keeper.",
    ];

    /// <summary>The trainer of the block drafter in <paramref name="dir"/> on <paramref name="backend"/>, for sequences of
    /// up to <see cref="DrafterJobOptions.MaxPositions"/>. Throws <see cref="CliException"/> when the container has no
    /// block drafter, or a model it cannot draft for.</summary>
    public static DrafterTrainerParts OpenTrainer(string dir, IBackend backend, DrafterJobOptions o)
    {
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var drafter = BlockDrafterPlan.Build(container.Graph ?? throw new CliException("the container has no graph"), store, plan)
            ?? throw new CliException("the container has no block drafter to train (amql-cli attach --block-from-mtp)");
        var policy = drafter.Policy;
        int hidden = plan.HiddenSize, layers = drafter.Layers.Count;
        var output = plan.Output ?? throw new CliException("the model has no output head");
        var embedding = plan.Embedding ?? throw new CliException("the model has no embedding");
        if (embedding.Norm is not null)
        {
            throw new CliException("the model norms its embedding, which a block draft does not");
        }
        int vocab = output.VocabSize;
        var embedTable = store.ResolveWidened(embedding.Table).Values;
        float scaleE = (float)(embedding.Scale ?? 1.0);
        float[] EmbedRows(int[] ids)
        {
            var rows = new float[(long)ids.Length * hidden];
            for (int i = 0; i < ids.Length; i++)
            {
                for (int c = 0; c < hidden; c++)
                {
                    rows[(long)i * hidden + c] = embedTable[(long)ids[i] * hidden + c] * scaleE;
                }
            }
            return rows;
        }
        var weights = store.TensorNames(BlockDrafterPlan.Stack)
            .Where(n => !n.EndsWith("_scale", StringComparison.Ordinal) && !n.EndsWith("_scale_2", StringComparison.Ordinal))
            .ToDictionary(n => n, n => store.ResolveWidened(BlockDrafterPlan.Stack, n).Values, StringComparer.Ordinal);
        var kvFormat = KvRound.Parse(GpuEngine.BlockKvFormatFor(plan, policy.HeadDim));
        var head = store.ResolveWidened(output.Projection).Values.AsSpan(0, checked(vocab * hidden)).ToArray();
        var trainer = new BlockDrafterTrainer(backend, policy, hidden, policy.TapLayers.Count, weights, head, vocab, output.Multiplier,
            output.LogitSoftcapping, EmbedRows, layers, o.MaxPositions + policy.Block, bf16Head: true)
        {
            KvFormat = kvFormat, Weighting = o.Weighting, WeightAlpha = o.DpaceAlpha,
            TokenLoss = o.TokenLoss, LkEta = o.LkEta, SelectorStopGradient = o.SelectorStopGradient,
        };
        var memory = BlockDrafterMemory.Of(policy, hidden, policy.TapLayers.Count, vocab, layers, o.MaxPositions + policy.Block,
            output.LogitSoftcapping is not null, bf16Head: true);
        return new DrafterTrainerParts { Trainer = trainer, Policy = policy, Memory = memory, KvFormat = kvFormat, Hidden = hidden, Vocab = vocab, Layers = layers };
    }

    /// <summary>Anchors a step: what <paramref name="stepBudget"/> bytes hold past the trainer's fixed part, capped by the
    /// options (at most 512 when they name none).</summary>
    public static (int Fit, int Taken) Anchors(DrafterTrainerParts parts, long stepBudget, DrafterJobOptions o)
    {
        int fit = parts.Memory.AnchorsWithin(stepBudget, o.MaxPositions);
        return (fit, o.Anchors is { } a ? Math.Min(a, fit) : Math.Min(fit, 512));
    }

    public static BlockRunOptions RunOptions(DrafterJobOptions o, int anchors) => new()
    {
        Tokens = o.Tokens, Anchors = anchors, PerSequence = o.PerSequence, LearningRate = o.LearningRate, Warmup = o.Warmup,
        ScheduleTokens = o.ScheduleTokens, ConstantRate = o.ConstantRate, SelectorCoefficient = o.SelectorWeight,
        SelectorWarmup = o.SelectorWarmup, SelectorRamp = o.SelectorRamp, EvalEvery = o.EvalEvery, SaveEvery = o.SaveEvery,
    };

    /// <summary>A row weighting by name (decay, dpace, dpace-cumulative, dpace-continuation); throws <see cref="ArgumentException"/>.</summary>
    public static BlockWeighting Weighting(string name) => Named(() => Program.DrafterWeighting(name));

    /// <summary>A token loss by name (ce, kl, tv, lk, lk-alpha, renyi); throws <see cref="ArgumentException"/>.</summary>
    public static BlockTokenLoss TokenLoss(string name) => Named(() => Program.DrafterTokenLoss(name));

    private static T Named<T>(Func<T> read)
    {
        try
        {
            return read();
        }
        catch (CliException e)
        {
            throw new ArgumentException(e.Message);
        }
    }

    /// <summary>The chat prompt of a first user turn in <paramref name="dir"/>'s template.</summary>
    public static Func<string, int[]> Prompter(string dir) => Program.DrafterPrompter(dir).Prompt;

    /// <summary>The container's stop tokens.</summary>
    public static IReadOnlySet<int> StopTokens(string dir) => Program.DrafterPrompter(dir).Stop;

    /// <summary>The held-out set: greedy replies to <paramref name="prompts"/>, up to 48 anchors a reply, the same every
    /// time for the same replies.</summary>
    public static List<BlockExample> HeldOut(BlockTapSource source, IReadOnlyList<string> prompts, Func<string, int[]> prompt,
        IReadOnlySet<int> stop, int maxTokens, CancellationToken cancel = default)
    {
        var examples = new List<BlockExample>();
        var rng = new Random(12345);
        foreach (var p in prompts)
        {
            cancel.ThrowIfCancellationRequested();
            if (source.Greedy(prompt(p), stop, maxTokens, rng, cancel) is { } s)
            {
                examples.Add(s.With(s.Take(48, source.TapWidth).Anchors));
            }
        }
        return examples;
    }

    /// <summary>The first <paramref name="count"/> user turns the data gives, in its order: a held-out set when none is
    /// named. They are left out of the stream.</summary>
    public static List<string> PromptsFromData(IReadOnlyList<string> files, IReadOnlyList<string> skips, int count, int seed)
    {
        var sampler = new RecordSampler(files, new Random(seed));
        var prompts = new List<string>();
        while (prompts.Count < count && sampler.Next() is { } record)
        {
            var messages = Program.DrafterConversation(record, skips);
            int u = messages?.FindIndex(m => m.Role == "user") ?? -1;
            if (u >= 0 && messages![u].Content.Length > 0 && !prompts.Contains(messages[u].Content))
            {
                prompts.Add(messages[u].Content);
            }
        }
        return prompts;
    }

    /// <summary>The data's files, a Hub dataset's expanded to its Parquet files (read in place, not downloaded).</summary>
    public static List<string> Files(IReadOnlyList<string> data, Action<string>? log)
    {
        List<string> files;
        try
        {
            files = DataFiles.Expand(data, n => log?.Invoke($"dataset:    {n}"));
        }
        catch (HfDatasetException e)
        {
            throw new CliException(e.Message);
        }
        if (files.FirstOrDefault(f => !DataFiles.Exists(f)) is { } missing)
        {
            throw new CliException($"no data file at {missing}");
        }
        return files;
    }

    /// <summary>
    /// The stream's producer: conversations from <paramref name="files"/> in a random order (a Hub dataset a row group
    /// at a time), a share of them answered greedily by the model on <paramref name="source"/>'s engine, the rest the
    /// data's own replies through the chat template. Prompts in <paramref name="held"/> are left out. Null once the data
    /// has run out. <paramref name="before"/> runs before each sequence is made (the CLI trims the trainer's cache there).
    /// </summary>
    public static Func<Random, BlockSequence?> Producer(string dir, BlockTapSource source, IReadOnlyList<string> files, DrafterJobOptions o,
        IReadOnlySet<string> held, Random rng, DrafterDataCounts counts, Action? before = null, CancellationToken cancel = default)
    {
        var (prompt, stop, tokenizer, endOfTurn) = Program.DrafterPrompter(dir);
        int block = source.Block;
        var sampler = new RecordSampler(files, new Random(rng.Next()));
        counts.Files = files.Count;
        counts.Rows = sampler.RowsKnown;
        counts.GroupsRead = () => sampler.GroupsRead;
        return r =>
        {
            before?.Invoke();
            while (!cancel.IsCancellationRequested && sampler.Next() is { } record)
            {
                var messages = Program.DrafterConversation(record, o.Skips);
                int u = messages?.FindIndex(m => m.Role == "user") ?? -1;
                if (messages is null || u < 0 || held.Contains(messages[u].Content))
                {
                    counts.Skipped++;
                    continue;
                }
                var ids = prompt(messages[u].Content);
                if (ids.Length + block * 2 > o.MaxPositions)
                {
                    continue;
                }
                bool greedy = counts.Greedy < o.GreedyShare * Math.Max(1, counts.Greedy + counts.Text) || u + 1 >= messages.Count || messages[u + 1].Role != "assistant";
                if (greedy)
                {
                    var s = source.Greedy(ids, stop, Math.Min(o.MaxTokens, o.MaxPositions - ids.Length), r, cancel);
                    if (s is not null)
                    {
                        counts.Greedy += s.Tokens.Length;
                        return s;
                    }
                    continue;
                }
                var reply = tokenizer.EncodeToIds(messages[u + 1].Content).ToArray();
                int[] all = [.. ids, .. reply];
                if (endOfTurn >= 0)
                {
                    all = [.. all, endOfTurn];
                }
                if (all.Length > o.MaxPositions)
                {
                    all = all[..o.MaxPositions];
                }
                if (source.Text(all, ids.Length, r) is { } t)
                {
                    counts.Text += t.Tokens.Length;
                    return t;
                }
            }
            return null;
        };
    }

    /// <summary>
    /// Section 6's first check on the held-out anchors: the engine's own drafts (the sequence prefilled to the anchor,
    /// then <see cref="GpuEngine.Draft"/>; its drafter must hold <paramref name="trainer"/>'s weights) against the
    /// trainer's from the same taps, split by the anchor's place against the window and the ring, by row, and by the
    /// trainer's row-1 margin (best logit less second). <paramref name="turn"/> runs each anchor's engine work.
    /// </summary>
    public static DrafterAgreement Agreement(GpuEngine engine, BlockDrafterTrainer trainer, BlockDraftPolicy policy, IReadOnlyList<BlockExample> heldOut,
        Action<Action>? turn = null, CancellationToken cancel = default)
    {
        turn ??= a => a();
        int drafts = policy.Block - 1, window = policy.Window, capacity = GpuEngine.BlockRingCapacity(policy) - policy.Block;
        string Place(int s0) => s0 < window ? "under the window" : s0 < capacity ? "past the window" : "past a ring move";
        long same = 0, all = 0;
        int whole = 0, blocks = 0;
        long engineKept = 0, trainerKept = 0;
        var byPlace = new SortedDictionary<string, (int Same, int All)>(StringComparer.Ordinal);
        var byRow = new (int Same, int All)[drafts];
        var firstMargins = new List<(float Margin, bool Same)>();
        foreach (var ex in heldOut)
        {
            var (mine, margins) = trainer.CroppedDraftsWithMargins(ex);
            for (int a = 0; a < ex.Anchors.Length; a++)
            {
                cancel.ThrowIfCancellationRequested();
                int s0 = ex.Anchors[a];
                int[] got = [];
                turn(() =>
                {
                    var seq = engine.NewSequence();
                    try
                    {
                        engine.Prefill(seq, ex.Tokens[..s0]);
                        got = engine.Draft(seq, ex.Tokens[s0], drafts);
                    }
                    finally
                    {
                        engine.Release(seq);
                    }
                });
                int rowsSame = 0;
                for (int j = 0; j < drafts; j++)
                {
                    bool eq = j < got.Length && got[j] == mine[a * drafts + j];
                    rowsSame += eq ? 1 : 0;
                    byRow[j] = (byRow[j].Same + (eq ? 1 : 0), byRow[j].All + 1);
                    // Row 1 depends on nothing drafted before it: its margin says whether a difference is a near-tie.
                    if (j == 0) firstMargins.Add((margins[a * drafts], eq));
                }
                same += rowsSame;
                all += drafts;
                whole += rowsSame == drafts ? 1 : 0;
                blocks++;
                var place = byPlace.GetValueOrDefault(Place(s0));
                byPlace[Place(s0)] = (place.Same + rowsSame, place.All + drafts);
                int k = 0;
                while (k < drafts && k < got.Length && s0 + 1 + k < ex.Tokens.Length && got[k] == ex.Tokens[s0 + 1 + k]) k++;
                engineKept += k;
                k = 0;
                while (k < drafts && s0 + 1 + k < ex.Tokens.Length && mine[a * drafts + k] == ex.Tokens[s0 + 1 + k]) k++;
                trainerKept += k;
            }
        }
        float[] edges = [0.05f, 0.1f, 0.25f, 0.5f, 1f, 2f, float.PositiveInfinity];
        var bins = edges.Select((e, i) =>
        {
            float lo = i == 0 ? 0 : edges[i - 1];
            var bin = firstMargins.Where(m => m.Margin >= lo && m.Margin < e).ToList();
            return (lo, e, bin.Count(m => m.Same), bin.Count);
        }).ToList();
        var diff = firstMargins.Where(m => !m.Same).Select(m => (double)m.Margin).Order().ToList();
        return new DrafterAgreement(same, all, whole, blocks, (double)engineKept / Math.Max(1, blocks), (double)trainerKept / Math.Max(1, blocks),
            byPlace, byRow, bins, diff.Count, diff.Count > 0 ? diff[diff.Count / 2] : null, diff.Count > 0 ? diff[^1] : null);
    }

    /// <summary>Greedy decode of <paramref name="steps"/> tokens for each prompt, plainly and with the engine's drafter
    /// (its drafts a step paced as the server paces them), timed apart; a reply that differs from plain decode in any
    /// token is a mismatch. <paramref name="drafting"/> false times plain decode alone.</summary>
    public static DrafterBench Bench(GpuEngine engine, IReadOnlyList<int[]> prompts, int steps, bool drafting = true, CancellationToken cancel = default)
    {
        double plainSeconds = 0, draftSeconds = 0;
        long plainTokens = 0, draftTokens = 0, cycles = 0;
        int mismatches = 0;
        foreach (var prompt in prompts)
        {
            cancel.ThrowIfCancellationRequested();
            var plain = engine.NewSequence();
            List<int> expected;
            try
            {
                expected = [Sampler.ArgMax(engine.Prefill(plain, prompt))];
                var sw = Stopwatch.StartNew();
                while (expected.Count < steps)
                {
                    engine.StepInPlace([plain], [expected[^1]]);
                    expected.Add(Sampler.ArgMax(engine.HostLogits(0)));
                }
                plainSeconds += sw.Elapsed.TotalSeconds;
                plainTokens += expected.Count - 1;
            }
            finally
            {
                engine.Release(plain);
            }
            if (!drafting || !engine.HasDrafter)
            {
                continue;
            }
            var pace = engine.NewPace(engine.DraftsThatPay);
            var seq = engine.NewSequence();
            try
            {
                var reply = new List<int> { Sampler.ArgMax(engine.Prefill(seq, prompt)) };
                var sw = Stopwatch.StartNew();
                while (reply.Count < steps)
                {
                    var proposal = engine.Draft(seq, reply[^1], pace.Next);
                    proposal = proposal[..Math.Min(proposal.Length, pace.Worth(engine.LastDraftShares))];
                    engine.Verify(seq, [reply[^1], .. proposal]);
                    int rows = 0;
                    while (true)
                    {
                        int choice = Sampler.ArgMax(engine.HostLogits(rows));
                        reply.Add(choice);
                        rows++;
                        if (rows > proposal.Length || proposal[rows - 1] != choice)
                        {
                            break;
                        }
                    }
                    engine.Accept(seq, rows);
                    pace.Saw(proposal.Length, rows - 1);
                    cycles++;
                }
                draftSeconds += sw.Elapsed.TotalSeconds;
                draftTokens += reply.Count - 1;
                if (!reply.Take(steps).SequenceEqual(expected.Take(steps)))
                {
                    mismatches++;
                }
            }
            finally
            {
                engine.Release(seq);
            }
        }
        return new DrafterBench(prompts.Count, mismatches, plainTokens / Math.Max(1e-9, plainSeconds),
            draftTokens / Math.Max(1e-9, draftSeconds), (double)draftTokens / Math.Max(1, cycles));
    }
}
