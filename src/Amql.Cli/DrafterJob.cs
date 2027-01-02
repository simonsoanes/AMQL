using System.Text.Json;
using System.Diagnostics;
using Amql.Hf.Datasets;
using Amql.Inference;
using Amql.Safetensors;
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

    /// <summary>Where the training taps come from (<see cref="BlockTapMode"/>).</summary>
    public BlockTapMode Taps { get; init; } = BlockTapMode.Whole;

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

    /// <summary>Anchor counts kept as checkpoints of their own (<see cref="BlockRunOptions.KeepAtAnchors"/>).</summary>
    public IReadOnlyList<long> KeepAtAnchors { get; init; } = [];
    public double BufferGb { get; init; } = 4;
    public double TrainMemoryGb { get; init; } = 8;
    public double HeadroomGb { get; init; } = 1.5;
    public int Seed { get; init; } = 1;

    /// <summary>The temperature the model's own replies in the stream are sampled at (<see cref="BlockTapSource.Temperature"/>):
    /// 0, the default, answers greedily. The held-out set stays greedy.</summary>
    public double Temperature { get; init; }

    /// <summary>Train every row of a text's anchor, not only those up to its first row the model would not have written
    /// (<see cref="BlockDrafterTrainer.MaskAfterMismatch"/> off). Off by default.</summary>
    public bool AllRows { get; init; }

    /// <summary>The fused block attention (<see cref="BlockDrafterTrainer.FusedAttention"/>), with the memory plan sized for it.</summary>
    public bool FusedAttention { get; init; }

    /// <summary>A diagnostic (<c>--head int8</c>): the trainer's head rounded to int8 rows with a scale a row, as the engine
    /// holds an untied head by default (<see cref="Int8Rows"/>), then widened back; for measuring what scoring drafts
    /// through the served head changes. Off: the head as stored.</summary>
    public bool HeadInt8Rows { get; init; }

    /// <summary>Pieces a step (<see cref="BlockRunOptions.Accumulate"/>): each piece holds <see cref="Anchors"/> or
    /// what fits, and the optimiser steps once over them all.</summary>
    public int Accumulate { get; init; } = 1;

    /// <summary>Whole sequences a step (<see cref="BlockRunOptions.SequencesAStep"/>), 0 for anchors drawn across sequences.</summary>
    public int SequencesAStep { get; init; }

    /// <summary>Anchors drawn across sequences, each drawn sequence's context made once (<see cref="BlockRunOptions.ContextOnce"/>).</summary>
    public bool ContextOnce { get; init; }

    /// <summary>The optimiser (<see cref="BlockDrafterTrainer.Optimizer"/>), Rowan by default, and Rowan's trust region.</summary>
    public BlockOptimizer Optimizer { get; init; } = BlockOptimizer.Rowan;
    public double RowanTrust { get; init; } = 0.01;

    public double Beta1 { get; init; } = 0.9;
    public double Beta2 { get; init; } = 0.95;

    /// <summary>The row weights' decay (<see cref="BlockDrafterTrainer.Decay"/>): row j weighs exp(-(j-1)/decay).</summary>
    public double Decay { get; init; } = 7.0;

    /// <summary>A text's targets are its own tokens (<see cref="BlockTapSource.Text"/>'s ownTargets), not the model's
    /// top token after each prefix: the recipes' cross-entropy on the sequence, for replies the model made. Off by
    /// default.</summary>
    public bool OwnTargets { get; init; }
}

/// <summary>The trainer of a container's block drafter, with what was read to make it.</summary>
public sealed class DrafterTrainerParts : IDisposable
{
    public required BlockDrafterTrainer Trainer { get; init; }
    public required BlockDraftPolicy Policy { get; init; }
    /// <summary>The trainer's memory plan for the optimiser state it holds now (the Rowan exemptions are settled when
    /// the optimiser is prepared or a state is loaded).</summary>
    public BlockDrafterMemory Memory => Plan(Trainer);
    public required Func<BlockDrafterTrainer, BlockDrafterMemory> Plan { get; init; }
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
    IReadOnlyList<(float From, float To, int Same, int All)> RowOneByMargin, int Differences, double? MarginMedian, double? MarginMax)
{
    /// <summary>How far the held-out set's taps (one prompt pass of the whole sequence, BF16: training's with
    /// <c>--taps whole</c>) are from the engine's own at each anchor (what
    /// its draft reads, and what the trainer is compared from): relative RMS over the positions the anchors' windows
    /// read. Shown, not gated; null where the check compared from the held-out set's taps.</summary>
    public double? TapsApart { get; init; }
}

/// <summary>The engine against the trainer from four sets of taps (<see cref="DrafterJob.TapAgreement"/>), and how far the
/// tap sets are apart over the windows read: the stored BF16 against the whole prefill's f32, and the prefill to each
/// anchor against the whole prefill (relative RMS, and the largest difference).</summary>
public sealed record DrafterTapAgreement(DrafterAgreement Stored, DrafterAgreement WholeF32, DrafterAgreement AnchorF32,
    DrafterAgreement AnchorBf16, double StoredVsWhole, double AnchorVsWhole, double AnchorVsWholeMax);

/// <summary>A greedy bench: tokens a second of plain decode and with the drafter, and replies that differ.</summary>
public sealed record DrafterBench(int Replies, int Mismatches, double Plain, double Drafted, double TokensAStep);

/// <summary>Counts of the data a run's stream read.</summary>
public sealed class DrafterDataCounts
{
    /// <summary>The greedy and text token counts a resumed run carries on from (they set the greedy share's next choice).</summary>
    internal void From(BlockRunProgress p)
    {
        Greedy = p.TokensBySource.GetValueOrDefault("greedy");
        Text = p.TokensBySource.Where(kv => kv.Key.StartsWith("text", StringComparison.Ordinal)).Sum(kv => kv.Value);
    }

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
    /// <summary>The optimiser a run steps with: <paramref name="asked"/> (rowan or adamw) when given; otherwise the one
    /// the state in <paramref name="resumeState"/> was saved under, when resuming one; otherwise Rowan. Null for a name
    /// that is neither.</summary>
    public static BlockOptimizer? OptimizerFor(string? asked, string? resumeState) => asked?.ToLowerInvariant() switch
    {
        null => (resumeState is null ? null : BlockDrafterTrainer.SavedOptimizer(resumeState)) ?? BlockOptimizer.Rowan,
        "rowan" => BlockOptimizer.Rowan,
        "adamw" => BlockOptimizer.AdamW,
        _ => null,
    };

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
    /// <param name="forwardOnly">The drafter's weights and the head alone, for scoring (<see cref="BlockDrafterTrainer.ForwardOnly"/>).</param>
    public static DrafterTrainerParts OpenTrainer(string dir, IBackend backend, DrafterJobOptions o, bool forwardOnly = false, GpuEngine? onlineEngine = null)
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
        var teacher = onlineEngine is null ? null : BlockTeacher.FromEngine(onlineEngine, backend, vocab, hidden);
        var embedTable = teacher is null ? store.ResolveWidened(embedding.Table).Values : [];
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
        float[] Load(string name) => store.ResolveWidened(BlockDrafterPlan.Stack, name, SegmentRead.Once).Values;
        var kvFormat = KvRound.Parse(GpuEngine.BlockKvFormatFor(plan, policy.HeadDim));
        var head = teacher is null ? store.ResolveWidened(output.Projection).Values.AsSpan(0, checked(vocab * hidden)).ToArray() : [];
        if (teacher is null && o.HeadInt8Rows)
        {
            head = Int8RowsRounded(head, vocab, hidden);
        }
        var trainer = new BlockDrafterTrainer(backend, policy, hidden, policy.TapLayers.Count, Load, head, vocab, output.Multiplier,
            output.LogitSoftcapping, EmbedRows, layers, o.MaxPositions + policy.Block, bf16Head: true, forwardOnly: forwardOnly, teacher: teacher)
        {
            KvFormat = kvFormat, Weighting = o.Weighting, WeightAlpha = o.DpaceAlpha,
            TokenLoss = o.TokenLoss, LkEta = o.LkEta, SelectorStopGradient = o.SelectorStopGradient, MaskAfterMismatch = !o.AllRows, Decay = o.Decay,
            Optimizer = o.Optimizer, RowanTrust = o.RowanTrust, FusedAttention = o.FusedAttention, RowanAll = onlineEngine is not null,
        };
        bool softcap = output.LogitSoftcapping is not null;
        BlockDrafterMemory Plan(BlockDrafterTrainer t) => BlockDrafterMemory.Of(policy, hidden, policy.TapLayers.Count, vocab, layers, o.MaxPositions + policy.Block,
            softcap, bf16Head: true, fusedAttention: o.FusedAttention, optimizer: t.Optimizer, rowanExempt: t.RowanExempt.ToHashSet(StringComparer.Ordinal),
            forwardOnly: t.ForwardOnly, headTileRows: teacher?.TileRows, rowanAll: t.RowanAll);
        return new DrafterTrainerParts { Trainer = trainer, Policy = policy, Plan = Plan, KvFormat = kvFormat, Hidden = hidden, Vocab = vocab, Layers = layers };
    }

    /// <summary>[rows, cols] values rounded to int8 rows with a scale a row, as the engine quantises an untied head
    /// (<see cref="Int8Rows.Quantize"/>), and widened back: code × scale, as the engine reads them.</summary>
    public static float[] Int8RowsRounded(float[] values, int rows, int cols)
    {
        var (codes, scales) = Int8Rows.Quantize(values, rows, cols);
        var rounded = new float[values.Length];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                rounded[(long)r * cols + c] = (sbyte)codes[(long)r * cols + c] * scales[r];
            }
        }
        return rounded;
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
        Accumulate = o.Accumulate, SequencesAStep = o.SequencesAStep, ContextOnce = o.ContextOnce, Beta1 = (float)o.Beta1, Beta2 = (float)o.Beta2,
        KeepAtAnchors = o.KeepAtAnchors,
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

    public static (Func<string, int[]> Prompt, IReadOnlySet<int> Stop, Func<int[], string> Decode) OnlineTokenizer(string dir)
    {
        var (prompt, stop, tokenizer, _) = Program.DrafterPrompter(dir);
        return (prompt, stop, ids => tokenizer.DecodeText(ids));
    }

    /// <summary>The container's stop tokens.</summary>
    public static IReadOnlySet<int> StopTokens(string dir) => Program.DrafterPrompter(dir).Stop;

    /// <summary>The held-out set: greedy replies to <paramref name="prompts"/>, up to 48 anchors a reply, the same every
    /// time for the same replies.</summary>
    /// <remarks>With <paramref name="cache"/>, the replies' token ids are kept in that file under a key of the prompts,
    /// the model (<paramref name="modelKey"/>), the reply length, the temperature, the block and the tap mode; a later
    /// call with the same key taps them again by one prefill each (<see cref="BlockTapSource.Text"/>) in place of
    /// decoding them: the same tokens, anchors (the same seeded draws; a greedy decode draws none) and taps, since in
    /// the Whole and Exact modes a greedy reply is tapped by that same prefill. Serving taps come from the decode
    /// itself, so in that mode the cache is not used.</remarks>
    public static List<BlockExample> HeldOut(BlockTapSource source, IReadOnlyList<string> prompts, Func<string, int[]> prompt,
        IReadOnlySet<int> stop, int maxTokens, CancellationToken cancel = default, string? cache = null, string? modelKey = null,
        Action<string>? log = null)
    {
        var examples = new List<BlockExample>();
        var rng = new Random(12345);
        bool cached = cache is not null && modelKey is not null && source.Mode != BlockTapMode.Serving;
        string key = cached ? HeldOutKey(prompts, modelKey!, maxTokens, source) : "";
        if (cached && File.Exists(cache) && JsonSerializer.Deserialize<HeldOutReplies>(File.ReadAllText(cache!)) is { } kept && kept.Key == key)
        {
            foreach (var r in kept.Replies)
            {
                cancel.ThrowIfCancellationRequested();
                var s = source.Text(r.Tokens, r.From, rng, ownTargets: true)
                    ?? throw new InvalidOperationException($"{cache}: a kept reply of {r.Tokens.Length - r.From} tokens has no room for a block");
                examples.Add(s.With(s.Take(48, source.TapWidth).Anchors));
            }
            log?.Invoke($"held out:   {kept.Replies.Count} greedy replies read from {cache} and tapped again");
            return examples;
        }
        var replies = new List<HeldOutReply>();
        foreach (var p in prompts)
        {
            cancel.ThrowIfCancellationRequested();
            var ids = prompt(p);
            if (source.Greedy(ids, stop, maxTokens, rng, cancel) is { } s)
            {
                examples.Add(s.With(s.Take(48, source.TapWidth).Anchors));
                replies.Add(new HeldOutReply(ids.Length, s.Tokens));
            }
        }
        if (cached && !cancel.IsCancellationRequested)
        {
            var tmp = cache + ".tmp";
            File.WriteAllText(tmp, JsonSerializer.Serialize(new HeldOutReplies(key, replies)));
            File.Move(tmp, cache!, overwrite: true);
        }
        return examples;
    }

    /// <summary>The held-out set from greedy replies made by the inference pipeline (<c>amql-server drafter-replies
    /// --held-out-only</c>): record i is the reply to <paramref name="prompts"/>[i], its prompt tokens the ones
    /// <paramref name="prompt"/> renders, and it is tapped by one prefill as a kept reply is in
    /// <see cref="HeldOut"/> (up to 48 anchors a reply, the same draws). A reply longer than
    /// <paramref name="maxTokens"/> is cut to it (a greedy reply's start is still greedy).</summary>
    public static List<BlockExample> HeldOutFromReplies(BlockTapSource source, string path, IReadOnlyList<string> prompts, Func<string, int[]> prompt,
        int maxTokens, CancellationToken cancel = default, Action<string>? log = null)
    {
        var byIndex = new Dictionary<long, (int[] Prompt, int[] Reply, double Temperature)>();
        foreach (var line in File.ReadLines(path))
        {
            if (line.Length == 0 || ReplyTokens(line) is not { } made)
            {
                continue;
            }
            using var doc = JsonDocument.Parse(line);
            long index = doc.RootElement.GetProperty("index").GetInt64();
            double t = doc.RootElement.TryGetProperty("temperature", out var te) ? te.GetDouble() : 0;
            byIndex[index] = (made.Prompt, made.Reply, t);
        }
        var examples = new List<BlockExample>();
        var rng = new Random(12345);
        for (int i = 0; i < prompts.Count; i++)
        {
            cancel.ThrowIfCancellationRequested();
            if (!byIndex.TryGetValue(i, out var r))
            {
                throw new InvalidOperationException($"{path} has no reply to held-out prompt {i}: make it with --held-out-only and the same --held-out and --held");
            }
            if (r.Temperature != 0)
            {
                throw new InvalidOperationException($"{path}: the reply to held-out prompt {i} was drawn at temperature {r.Temperature}, not greedy");
            }
            if (!r.Prompt.AsSpan().SequenceEqual(prompt(prompts[i])))
            {
                throw new InvalidOperationException($"{path}: the reply to held-out prompt {i} answers another rendering of it " +
                    "(another prompt, template or thinking setting than this run's)");
            }
            int[] reply = r.Reply.Length > maxTokens ? r.Reply[..maxTokens] : r.Reply;
            if (source.Text([.. r.Prompt, .. reply], r.Prompt.Length, rng, ownTargets: true) is { } s)
            {
                examples.Add(s.With(s.Take(48, source.TapWidth).Anchors));
            }
        }
        log?.Invoke($"held out:   {examples.Count} greedy replies read from {path} and tapped");
        return examples;
    }

    private sealed record HeldOutReply(int From, int[] Tokens);

    private sealed record HeldOutReplies(string Key, List<HeldOutReply> Replies);

    private static string HeldOutKey(IReadOnlyList<string> prompts, string modelKey, int maxTokens, BlockTapSource source)
    {
        var text = string.Join("\u0000", prompts) + $"\u0001{modelKey}\u0001{maxTokens}\u0001{source.Temperature:R}\u0001{source.Block}\u0001{source.Mode}";
        return Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(text)));
    }

    /// <summary>A model container's identity for a cache key: its full path and each top-level file's name, size and
    /// last write time (a stat each, nothing read).</summary>
    public static string ModelKey(string dir) =>
        Path.GetFullPath(dir) + "|" + string.Join("|", new DirectoryInfo(dir).EnumerateFiles().OrderBy(f => f.Name, StringComparer.Ordinal)
            .Select(f => $"{f.Name}:{f.Length}:{f.LastWriteTimeUtc.Ticks}"));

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

    /// <summary>The field of a made reply's record holding its exact tokens (<c>drafter replies</c>), which
    /// <see cref="Producer"/> reads in place of the reply's text, and the length of the prompt it was made after.</summary>
    public const string ReplyTokensField = "reply_tokens";

    public const string PromptTokensField = "prompt_tokens";

    /// <summary>A made reply's exact prompt and reply tokens from its record (<c>drafter replies</c>): the prompt as it
    /// was rendered then (with or without thinking), the reply with its stop token when it ended on one. Null when the
    /// record holds none, and its text is read instead.</summary>
    public static (int[] Prompt, int[] Reply)? ReplyTokens(string record)
    {
        using var doc = JsonDocument.Parse(record);
        var root = doc.RootElement;
        if (!root.TryGetProperty(ReplyTokensField, out var r) || r.ValueKind != JsonValueKind.Array
            || !root.TryGetProperty(PromptTokensField, out var p) || p.ValueKind != JsonValueKind.Array || p.GetArrayLength() == 0)
        {
            return null;
        }
        return (p.EnumerateArray().Select(x => x.GetInt32()).ToArray(), r.EnumerateArray().Select(x => x.GetInt32()).ToArray());
    }

    /// <summary>
    /// The stream's producer: conversations from <paramref name="files"/> in a random order (a Hub dataset a row group
    /// at a time), a share of them answered greedily by the model on <paramref name="source"/>'s engine, the rest the
    /// data's own replies through the chat template. Prompts in <paramref name="held"/> are left out. Null once the data
    /// has run out. <paramref name="before"/> runs before each sequence is made (the CLI trims the trainer's cache there).
    /// The record order is fixed by <paramref name="rng"/> alone, and each record's randomness (its anchors, a sampled
    /// reply) by <see cref="BlockProducerCursor.RecordRandom"/>, not by the random source the run passes in: so
    /// <paramref name="cursor"/>, kept by the run's saves, can pass over the records already made on a resume, and a
    /// record made again makes the same sequence.
    /// </summary>
    /// <summary>
    /// What a resume carries on from a save: a paused run's progress always; a finished run's only with
    /// <paramref name="extend"/> (its step, counts, held-out evals and place in the data go on, so a larger
    /// <paramref name="tokens"/> trains on the records after those already made), and then only when
    /// <paramref name="tokens"/> is above what it made. Without <paramref name="extend"/> a finished run's weights go on
    /// but its counts and data start over, as when training on a new set of data. Null: nothing to carry on.
    /// </summary>
    public static BlockRunProgress? ResumeFrom(BlockRunProgress? p, bool extend, long tokens, Action<string>? log = null)
    {
        if (p is null)
        {
            if (extend)
            {
                throw new ArgumentException("--extend: no saved progress to extend");
            }
            return null;
        }
        if (!p.Finished)
        {
            return p;
        }
        if (!extend)
        {
            log?.Invoke($"resume:     the save is of a finished run ({p.Tokens:N0} tokens, {p.Anchors:N0} anchors): its weights go on, " +
                "its counts and data start over (--extend carries them on)");
            return null;
        }
        if (tokens <= p.Tokens)
        {
            throw new ArgumentException($"--extend: --tokens {tokens:N0} is not above the {p.Tokens:N0} the finished run made");
        }
        log?.Invoke($"resume:     extending a finished run from {p.Tokens:N0} to {tokens:N0} tokens");
        return p;
    }

    /// <summary>Carries <paramref name="counts"/> on from the progress a resume restores (<see cref="ResumeFrom"/>;
    /// nothing for null).</summary>
    public static void CountsFrom(DrafterDataCounts counts, BlockRunProgress? p)
    {
        if (p is not null)
        {
            counts.From(p);
        }
    }

    public static Func<Random, BlockSequence?> Producer(string dir, BlockTapSource source, IReadOnlyList<string> files, DrafterJobOptions o,
        IReadOnlySet<string> held, Random rng, DrafterDataCounts counts, Action? before = null, CancellationToken cancel = default,
        BlockProducerCursor? cursor = null)
    {
        var (prompt, stop, tokenizer, endOfTurn) = Program.DrafterPrompter(dir);
        int block = source.Block;
        var sampler = new RecordSampler(files, new Random(rng.Next()));
        int recordSeed = rng.Next();
        var place = cursor ?? new BlockProducerCursor();
        counts.Files = files.Count;
        counts.Rows = sampler.RowsKnown;
        counts.GroupsRead = () => sampler.GroupsRead;
        return _ =>
        {
            before?.Invoke();
            while (place.Records < place.Skip && !cancel.IsCancellationRequested && sampler.Next() is not null)
            {
                place.Records++;
            }
            while (!cancel.IsCancellationRequested && sampler.Next() is { } record)
            {
                long index = place.Records++;
                var r = BlockProducerCursor.RecordRandom(recordSeed, index);
                var messages = Program.DrafterConversation(record, o.Skips);
                int u = messages?.FindIndex(m => m.Role == "user") ?? -1;
                if (messages is null || u < 0 || held.Contains(messages[u].Content))
                {
                    counts.Skipped++;
                    continue;
                }
                var madeReply = ReplyTokens(record);
                var ids = madeReply?.Prompt ?? prompt(messages[u].Content);
                if (ids.Length + block * 2 > o.MaxPositions)
                {
                    continue;
                }
                bool greedy = counts.Greedy < o.GreedyShare * Math.Max(1, counts.Greedy + counts.Text) || u + 1 >= messages.Count || messages[u + 1].Role != "assistant";
                if (greedy)
                {
                    // Sampled at the run's temperature; the source goes back to greedy for anything else (the held-out set).
                    BlockSequence? s;
                    source.Temperature = o.Temperature;
                    try
                    {
                        s = source.Greedy(ids, stop, Math.Min(o.MaxTokens, o.MaxPositions - ids.Length), r, cancel);
                    }
                    finally
                    {
                        source.Temperature = 0;
                    }
                    if (s is not null)
                    {
                        counts.Greedy += s.Tokens.Length;
                        s.Record = index;
                        return s;
                    }
                    continue;
                }
                int[] all;
                if (madeReply is { } made)
                {
                    // A reply drafter replies made: its exact prompt and reply, its stop token included when it ended on one.
                    all = [.. ids, .. made.Reply];
                }
                else
                {
                    var reply = tokenizer.EncodeToIds(messages[u + 1].Content).ToArray();
                    all = [.. ids, .. reply];
                    if (endOfTurn >= 0)
                    {
                        all = [.. all, endOfTurn];
                    }
                }
                if (all.Length > o.MaxPositions)
                {
                    all = all[..o.MaxPositions];
                }
                if (source.Text(all, ids.Length, r, o.OwnTargets) is { } t)
                {
                    counts.Text += t.Tokens.Length;
                    t.Record = index;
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
        int drafts = policy.Block - 1, window = policy.Window, block = policy.Block;
        var tally = new AgreementTally(policy);
        var apart = new RmsTally();
        foreach (var ex in heldOut)
        {
            int width = ex.Taps.Length / ex.Tokens.Length;
            for (int a = 0; a < ex.Anchors.Length; a++)
            {
                cancel.ThrowIfCancellationRequested();
                int s0 = ex.Anchors[a], from = Math.Max(0, s0 - window), to = s0 + block;
                // The trainer reads the taps the engine's draft read: those of the engine's prefill to the anchor, over
                // the window the draft reads. (The rows from the anchor on are never read as context.)
                var part = ex.Taps.AsSpan(from * width, (to - from) * width).ToArray();
                int[] got = [];
                turn(() => got = EngineDraft(engine, ex.Tokens, s0, drafts, from, width, part));
                apart.Add(ex.Taps.AsSpan(from * width, (s0 - from) * width), part.AsSpan(0, (s0 - from) * width));
                var (mine, margins) = trainer.DraftsWithMargins(new BlockExample
                {
                    Tokens = ex.Tokens[from..to], Taps = part, Anchors = [s0 - from], Predicted = ex.Predicted?[from..to],
                    Hidden = Crop(ex, from, to),
                });
                tally.Add(ex.Tokens, s0, got, mine, margins[0]);
            }
        }
        return tally.Result() with { TapsApart = apart.Relative };
    }

    /// <summary>The example's hidden rows (the distributional losses' targets) for positions from..to, or null.</summary>
    private static float[]? Crop(BlockExample ex, int from, int to)
    {
        if (ex.Hidden is not { } h)
        {
            return null;
        }
        int width = h.Length / ex.Tokens.Length;
        return h.AsSpan(from * width, (to - from) * width).ToArray();
    }

    /// <summary>The engine's draft at <paramref name="s0"/> (the sequence prefilled to it, then
    /// <see cref="GpuEngine.Draft"/>), its prefill's taps for positions <paramref name="from"/>..<paramref name="s0"/>
    /// written into <paramref name="part"/> from its row 0.</summary>
    internal static int[] EngineDraft(GpuEngine engine, int[] tokens, int s0, int drafts, int from, int width, float[] part)
    {
        int seen = 0;
        GpuSequence? seq = null;
        try
        {
            engine.BlockTapProbe = (position, rows, values) =>
            {
                for (int r = 0; r < rows; r++)
                {
                    int p = position + r;
                    if (p >= from && p < s0)
                    {
                        Array.Copy(values, (long)r * width, part, (long)(p - from) * width, width);
                        seen++;
                    }
                }
            };
            seq = engine.NewSequence();
            engine.Prefill(seq, tokens[..s0]);
            engine.BlockTapProbe = null;
            if (seen != s0 - from)
            {
                throw new InvalidOperationException($"the prefill to {s0} tapped {seen} of the {s0 - from} rows its window reads");
            }
            return engine.Draft(seq, tokens[s0], drafts);
        }
        finally
        {
            engine.BlockTapProbe = null;
            if (seq is not null) engine.Release(seq);
        }
    }

    /// <summary>
    /// The engine's drafts against the trainer's from four sets of taps, to find where the two sides part
    /// (docs/block-drafter-generation.md 7.3): the held-out set's own (one prefill of the whole sequence, rounded to
    /// BF16 as training stores them); the same prefill's taps kept in f32; the taps of the engine's own prefill to
    /// each anchor (the one its draft reads), in f32; and those rounded to BF16. Each anchor's engine draft is made
    /// once. Also the relative RMS between tap sets over the positions an anchor's window reads.
    /// </summary>
    public static DrafterTapAgreement TapAgreement(GpuEngine engine, BlockDrafterTrainer trainer, BlockDraftPolicy policy,
        IReadOnlyList<BlockExample> heldOut, Action<string>? log = null, CancellationToken cancel = default)
    {
        int drafts = policy.Block - 1, window = policy.Window, block = policy.Block;
        var stored = new AgreementTally(policy);
        var wholeF32 = new AgreementTally(policy);
        var anchorF32 = new AgreementTally(policy);
        var anchorBf16 = new AgreementTally(policy);
        var storedVsWhole = new RmsTally();
        var anchorVsWhole = new RmsTally();
        int done = 0;
        foreach (var ex in heldOut)
        {
            int n = ex.Tokens.Length, width = ex.Taps.Length / n;
            // The whole sequence's taps in f32, from the same one prefill the held-out set's taps came from.
            var whole = new float[(long)n * width];
            int seen = 0;
            engine.BlockTapProbe = (position, rows, values) =>
            {
                Array.Copy(values, 0, whole, (long)position * width, (long)rows * width);
                seen += rows;
            };
            var wseq = engine.NewSequence();
            try
            {
                engine.Prefill(wseq, ex.Tokens);
            }
            finally
            {
                engine.BlockTapProbe = null;
                engine.Release(wseq);
            }
            if (seen != n)
            {
                throw new InvalidOperationException($"the prefill tapped {seen} of {n} rows");
            }
            var (mine, margins) = trainer.CroppedDraftsWithMargins(ex);
            var wholeEx = new BlockExample { Tokens = ex.Tokens, Taps = whole, Anchors = ex.Anchors, Predicted = ex.Predicted, Hidden = ex.Hidden };
            var (mineW, marginsW) = trainer.CroppedDraftsWithMargins(wholeEx);
            for (int a = 0; a < ex.Anchors.Length; a++)
            {
                cancel.ThrowIfCancellationRequested();
                int s0 = ex.Anchors[a], from = Math.Max(0, s0 - window), to = s0 + block;
                // The engine's own prefill to the anchor, its taps kept over the window the draft reads.
                var part = whole.AsSpan(from * width, (to - from) * width).ToArray();
                int got0 = 0;
                engine.BlockTapProbe = (position, rows, values) =>
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int p = position + r;
                        if (p >= from && p < s0)
                        {
                            Array.Copy(values, (long)r * width, part, (long)(p - from) * width, width);
                            got0++;
                        }
                    }
                };
                int[] got;
                var seq = engine.NewSequence();
                try
                {
                    engine.Prefill(seq, ex.Tokens[..s0]);
                    engine.BlockTapProbe = null;
                    got = engine.Draft(seq, ex.Tokens[s0], drafts);
                }
                finally
                {
                    engine.BlockTapProbe = null;
                    engine.Release(seq);
                }
                if (got0 != s0 - from)
                {
                    throw new InvalidOperationException($"the prefill to {s0} tapped {got0} of the {s0 - from} rows its window reads");
                }
                storedVsWhole.Add(ex.Taps.AsSpan(from * width, (s0 - from) * width), whole.AsSpan(from * width, (s0 - from) * width));
                anchorVsWhole.Add(part.AsSpan(0, (s0 - from) * width), whole.AsSpan(from * width, (s0 - from) * width));
                var one = new BlockExample
                {
                    Tokens = ex.Tokens[from..to], Taps = part, Anchors = [s0 - from], Predicted = ex.Predicted?[from..to],
                    Hidden = Crop(ex, from, to),
                };
                var (mineA, marginsA) = trainer.DraftsWithMargins(one);
                var rounded = new float[part.Length];
                for (int i = 0; i < part.Length; i++)
                {
                    rounded[i] = BitPattern.DecodeBf16(BitPattern.EncodeBf16(part[i]));
                }
                var (mineB, marginsB) = trainer.DraftsWithMargins(new BlockExample
                {
                    Tokens = one.Tokens, Taps = rounded, Anchors = one.Anchors, Predicted = one.Predicted, Hidden = one.Hidden,
                });
                stored.Add(ex.Tokens, s0, got, mine.AsSpan(a * drafts, drafts), margins[a * drafts]);
                wholeF32.Add(ex.Tokens, s0, got, mineW.AsSpan(a * drafts, drafts), marginsW[a * drafts]);
                anchorF32.Add(ex.Tokens, s0, got, mineA, marginsA[0]);
                anchorBf16.Add(ex.Tokens, s0, got, mineB, marginsB[0]);
            }
            log?.Invoke($"taps:       {++done} of {heldOut.Count} examples; the same so far: stored {stored.Share:P1}, whole f32 {wholeF32.Share:P1}, " +
                $"to each anchor f32 {anchorF32.Share:P1}, BF16 {anchorBf16.Share:P1}; taps apart {anchorVsWhole.Relative:E2}");
        }
        return new DrafterTapAgreement(stored.Result(), wholeF32.Result(), anchorF32.Result(), anchorBf16.Result(),
            storedVsWhole.Relative, anchorVsWhole.Relative, anchorVsWhole.MaxAbs);
    }

    private sealed class RmsTally
    {
        private double _diff, _ref, _max;

        public void Add(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        {
            for (int i = 0; i < a.Length; i++)
            {
                double d = a[i] - b[i];
                _diff += d * d;
                _ref += (double)b[i] * b[i];
                _max = Math.Max(_max, Math.Abs(d));
            }
        }

        public double Relative => _ref > 0 ? Math.Sqrt(_diff / _ref) : 0;
        public double MaxAbs => _max;
    }

    /// <summary>Counts the engine's drafts against the trainer's, by the anchor's place, by row, and by the trainer's
    /// row-1 margin.</summary>
    private sealed class AgreementTally(BlockDraftPolicy policy)
    {
        private readonly int _drafts = policy.Block - 1, _window = policy.Window,
            _capacity = GpuEngine.BlockRingCapacity(policy) - policy.Block;
        private long _same, _all, _engineKept, _trainerKept;
        private int _whole, _blocks;
        private readonly SortedDictionary<string, (int Same, int All)> _byPlace = new(StringComparer.Ordinal);
        private readonly (int Same, int All)[] _byRow = new (int Same, int All)[policy.Block - 1];
        private readonly List<(float Margin, bool Same)> _firstMargins = new();

        public double Share => (double)_same / Math.Max(1, _all);

        private string Place(int s0) => s0 < _window ? "under the window" : s0 < _capacity ? "past the window" : "past a ring move";

        public void Add(int[] tokens, int s0, int[] got, ReadOnlySpan<int> mine, float firstMargin)
        {
            int drafts = _drafts, rowsSame = 0;
            for (int j = 0; j < drafts; j++)
            {
                bool eq = j < got.Length && got[j] == mine[j];
                rowsSame += eq ? 1 : 0;
                _byRow[j] = (_byRow[j].Same + (eq ? 1 : 0), _byRow[j].All + 1);
                // Row 1 depends on nothing drafted before it: its margin says whether a difference is a near-tie.
                if (j == 0) _firstMargins.Add((firstMargin, eq));
            }
            _same += rowsSame;
            _all += drafts;
            _whole += rowsSame == drafts ? 1 : 0;
            _blocks++;
            var place = _byPlace.GetValueOrDefault(Place(s0));
            _byPlace[Place(s0)] = (place.Same + rowsSame, place.All + drafts);
            int k = 0;
            while (k < drafts && k < got.Length && s0 + 1 + k < tokens.Length && got[k] == tokens[s0 + 1 + k]) k++;
            _engineKept += k;
            k = 0;
            while (k < drafts && s0 + 1 + k < tokens.Length && mine[k] == tokens[s0 + 1 + k]) k++;
            _trainerKept += k;
        }

        public DrafterAgreement Result()
        {
            float[] edges = [0.05f, 0.1f, 0.25f, 0.5f, 1f, 2f, float.PositiveInfinity];
            var bins = edges.Select((e, i) =>
            {
                float lo = i == 0 ? 0 : edges[i - 1];
                var bin = _firstMargins.Where(m => m.Margin >= lo && m.Margin < e).ToList();
                return (lo, e, bin.Count(m => m.Same), bin.Count);
            }).ToList();
            var diff = _firstMargins.Where(m => !m.Same).Select(m => (double)m.Margin).Order().ToList();
            return new DrafterAgreement(_same, _all, _whole, _blocks, (double)_engineKept / Math.Max(1, _blocks),
                (double)_trainerKept / Math.Max(1, _blocks), _byPlace, _byRow, bins, diff.Count,
                diff.Count > 0 ? diff[diff.Count / 2] : null, diff.Count > 0 ? diff[^1] : null);
        }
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
