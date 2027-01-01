namespace Amql.Inference;

// What a serving engine allocates on the device after its weights, from the model's widths alone.
// Expert stacks are placed before any of it exists, so under --gpu-memory their placement has to know
// what is still to come (GpuEngine.Headroom.cs).

/// <summary>The widths a prompt chunk's scratch is sized by: the widest any layer needs.</summary>
internal sealed record ScratchWidths
{
    public required int Hidden { get; init; }

    /// <summary>The residual's width: <see cref="Hidden"/> times its streams.</summary>
    public required int Residual { get; init; }
    public int Streams { get; init; } = 1;
    public int Lowrank { get; init; }
    public required int Projection { get; init; }
    public int Query { get; init; } = 1;
    public int Context { get; init; } = 1;
    public int Conv { get; init; } = 1;
    public int Value { get; init; } = 1;
    public int Key { get; init; } = 1;
    public int ValueHeads { get; init; } = 1;
    public int Ffn { get; init; } = 1;
    public bool Gated { get; init; }
    public int NgramHeads { get; init; }
    public int NgramEmbed { get; init; }

    /// <summary>Experts a row picks, experts a layer has and their intermediate width; 0 without routed experts.</summary>
    public int Picks { get; init; }
    public int Experts { get; init; }
    public int ExpertInter { get; init; }
}

/// <summary>The bytes of each scratch buffer the engine makes for prompt chunks of some number of rows. The engine
/// allocates from these figures, so what placement keeps free for them cannot drift from what they take.</summary>
internal readonly record struct PromptScratch
{
    public PromptScratch(ScratchWidths w, long rows)
    {
        Tokens = rows * 4;
        Residual = rows * w.Residual * 4;
        Hidden = rows * w.Hidden * 4;
        Projection = rows * w.Projection * 4;
        Query = rows * w.Query * 4;
        Gate = w.Gated ? Query : 16;
        Context = rows * w.Context * 4;
        Conv = rows * w.Conv * 4;
        Value = rows * w.Value * 4;
        QueryKey = rows * 2 * w.Key * 4;
        HeadGates = rows * 2 * w.ValueHeads * 4;
        Ffn = rows * w.Ffn * 4;
        if (w.Streams > 1)
        {
            StreamMix = rows * Math.Max(1, w.Lowrank + w.Streams) * 4;   // the write gates' rows stacked beside it
            StreamInject = rows * w.Streams * 4;
        }
        if (w.NgramHeads > 0)
        {
            NgramIds = rows * w.NgramHeads * 8;
            NgramEmbed = rows * w.NgramEmbed * 4;
        }
        if (w.Picks > 0)
        {
            Route = rows * w.Picks * 4;
            RouteGroups = (rows * w.Picks + w.Experts) * 3 * 4;
            ExpertGlu = rows * w.Picks * w.ExpertInter * 4;
            ExpertSlots = rows * w.Picks * w.Hidden * 4;
        }
    }

    public long Tokens { get; }
    public long Residual { get; }
    public long Hidden { get; }
    public long Projection { get; }
    public long Query { get; }
    public long Gate { get; }
    public long Context { get; }
    public long Conv { get; }
    public long Value { get; }
    public long QueryKey { get; }
    public long HeadGates { get; }
    public long Ffn { get; }
    public long StreamMix { get; }
    public long StreamInject { get; }
    public long NgramIds { get; }
    public long NgramEmbed { get; }
    public long Route { get; }
    public long RouteGroups { get; }
    public long ExpertGlu { get; }
    public long ExpertSlots { get; }

    /// <summary>Every buffer, each as many times as the engine makes one of its size.</summary>
    public long Total
    {
        get
        {
            long total = 0;
            void Add(long bytes, int count = 1) => total += count * DeviceNeeds.Granted(bytes);
            Add(Tokens); Add(Residual); Add(Query); Add(Gate); Add(Context); Add(Conv); Add(Value); Add(QueryKey); Add(HeadGates); Add(Ffn);
            Add(Hidden, 3);          // normed rows and two branches
            Add(Projection, 2);      // projected rows, and a GEMM's raw output
            if (StreamInject > 0)
            {
                Add(Residual, 2);    // normed streams, gates
                Add(StreamMix); Add(StreamInject);
            }
            if (NgramIds > 0)
            {
                Add(Residual, 3);    // keys, gated rows, the convolution's input
                Add(Hidden); Add(NgramIds); Add(NgramEmbed);
            }
            if (Route > 0)
            {
                Add(Route, 3);       // picks, weights, order
                Add(Hidden); Add(RouteGroups); Add(ExpertGlu); Add(ExpertSlots);
            }
            return total;
        }
    }
}

/// <summary>What is still to be allocated when the expert stacks are placed. <paramref name="Scratch"/>: made with the
/// engine. <paramref name="Grown"/>: the native library's own scratch, made as the first prompts need it.
/// <paramref name="PerSequence"/>: one reply's state, caches and copies, <paramref name="Batch"/> of them together.</summary>
internal readonly record struct DeviceNeeds(long Scratch, long Grown, long PerSequence, int Batch)
{
    /// <summary>What requests take once the engine stands.</summary>
    public long Requests => Grown + Batch * PerSequence;

    /// <summary>The room to leave past the weights, with <paramref name="working"/> for what no estimate covers:
    /// kept conversations, longer contexts, library workspaces.</summary>
    public long Reserve(long working) => Scratch + Requests + working;

    private const long MiB = 1L << 20;

    /// <summary>What an allocation takes of the device: past a mebibyte, whole 2 MiB pages.</summary>
    public static long Granted(long bytes) => bytes < MiB ? Math.Max(16, bytes) : (bytes + 2 * MiB - 1) / (2 * MiB) * (2 * MiB);

    /// <summary>The native scratch of a prompt's routed experts (amql_moe.cu, MoePrompt): the picked rows gathered in
    /// blocks of 32, an expert's last block part empty, as BF16, and the products over them.</summary>
    public static long ExpertPromptBytes(long rows, ScratchWidths w)
    {
        if (w.Picks == 0)
        {
            return 0;
        }
        const int block = 32, decoded = 8;   // MOE_BLOCK, MOE_DECODE_EXPERTS
        long pairs = rows * w.Picks;
        long gathered = (pairs + (block - 1) * Math.Min(w.Experts, pairs)) / block * block;
        long input = Math.Max(w.Hidden, w.ExpertInter), output = Math.Max(w.Hidden, 2L * w.ExpertInter);
        return Granted(gathered * input * 2) + Granted(gathered * output * 4) + Granted(decoded * 2L * w.ExpertInter * w.Hidden * 2);
    }

    /// <summary>The native scratch of a prompt chunk through a recurrent layer: the chunked scan for 128-wide keys
    /// (amql_gdn.cu), else the older one (amql_engine.cu, gdn_chunked).</summary>
    public static long RecurrentPromptBytes(long rows, int valueHeads, int keyDim, int valueDim)
    {
        if (keyDim == 128)
        {
            const int c = 32;
            return Granted(valueHeads * ((rows + c - 1) / c) * (2 * c * c + 4 * c) * 4);
        }
        const int chunk = 64;
        long chunks = (rows + chunk - 1) / chunk, padded = chunks * chunk;
        return Granted(valueHeads * (padded * (3L * keyDim + valueDim + 1) + chunks * ((long)chunk * chunk + (long)keyDim * valueDim)) * 4);
    }

    /// <summary>The native scratch of a prompt chunk's attention through cuBLAS (amqe_attention_rows): the scores over
    /// <paramref name="keys"/> keys and the span widened to f32, or past the budget a segment's at a time.</summary>
    public static long AttentionPromptBytes(long rows, long keys, int heads, int kvHeads, int headDim)
    {
        const long budget = 1L << 28, segment = 8192;   // ROWS_BUDGET, SEG_KEYS_DEFAULT
        long group = heads / kvHeads, kv = (long)kvHeads * headDim;
        long scores = group * rows * keys;
        bool segmented = Math.Max(scores, 2 * keys * kv) * 4 > budget;
        if (segmented)
        {
            scores = group * rows * segment + rows * heads * (headDim + 4L);
            keys = Math.Min(keys, segment);
        }
        return Granted(scores * 4) + Granted(keys * kv * (group + 1) * 4);
    }

    /// <summary>The warning after a load when the cap leaves less than a full batch of replies needs; null when it
    /// leaves enough. Without it the load succeeds and the first requests fail.</summary>
    public string? HeadroomWarning(long cap, long held)
    {
        long left = Math.Max(0, cap - held);
        if (left >= Requests)
        {
            return null;
        }
        long fit = PerSequence > 0 ? Math.Clamp((left - Grown) / PerSequence, 0, Batch) : 0;
        // Rounded up to a tenth: the figure is to be typed in.
        double enough = Math.Ceiling((held + Requests) / (double)(1L << 30) * 10) / 10;
        return $"gpu: warning: --gpu-memory leaves {DeviceBudget.Gib(left)} for requests, and {Batch} replies together need about " +
               $"{DeviceBudget.Gib(Requests)} ({DeviceBudget.Gib(PerSequence)} each, {DeviceBudget.Gib(Grown)} of scratch for prompts): there is room for about " +
               $"{fit}, and requests past that can fail for want of memory. With the weights placed as they are it takes --gpu-memory " +
               enough.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture) +
               "; or keep more expert stacks in host memory (a larger AMQL_GPU_RESERVE_GB, or AMQL_EXPERTS=host), or set a smaller prompt chunk (AMQL_PROMPT_CHUNK)";
    }
}
