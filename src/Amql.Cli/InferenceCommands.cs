using Amql.Inference;
using Amql.Inference.Tracing;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Cli;

/// <summary>A sampled generation step: the produced token plus (optionally)
/// the top-k candidate window with probabilities and statistical outputs.</summary>
public sealed record StepOutcome(int Token, int Position, IReadOnlyList<Candidate>? Candidates,
    IReadOnlyList<LayerTraceLine>? Trace)
{
    /// <summary>Per-token logprobs, entropy, and top-K with log-probabilities.
    /// Populated when <c>--logprobs K</c> is active.</summary>
    public LogprobsResult? Logprobs { get; init; }
}

public sealed record LayerTraceLine(int Layer, float ResidualNorm, float DeltaNorm);

public sealed record Candidate(int Token, float Logit, float Probability);

public sealed record TensorTraceLine(string ObjectId, string TensorName, long[] Shape, bool CacheHit);

/// <summary>
/// Drives autoregressive generation against a VINDEX3 container: plan the
/// component, prefill the context, then sample step by step with greedy or
/// temperature/top-k/top-p decoding. The session RNG is created once per
/// run — repeated samples are draws, not replays.
/// </summary>
public static class InferenceRunner
{
    public sealed record GenerateOptions(
        bool Trace,
        bool TraceTensors,
        WeightWorkingSet? WeightWorkingSet = null,
        string? TraceJsonPath = null,
        string? TraceStreamPath = null,
        Func<int, string>? TokenText = null,
        Action<TensorTraceLine>? OnTensorLoad = null,
        bool Attribute = false,
        int AttributeSourceRow = -1,
        int AttributeCorruptTokenId = -1,
        int AttributeLayerEnd = -1,
        bool LogitLens = false,
        bool TraceAttention = false,
        IReadOnlyList<string>? Images = null,
        ResidualSteering? Steering = null);

    /// <summary>The prompt with each image's mark replaced by the tokens the image takes, and the
    /// images given to the engine that reads it.</summary>
    private static int[] WithImages(Vindex3Container container, OperandStore store, DecodeSession session, int[] tokens, IReadOnlyList<string> files)
    {
        var vision = VisionPlan.Build(container, store, out string? reason) ?? throw new CliException($"--image: {reason}");
        var engine = session.DeviceEngine() ?? throw new CliException($"--image needs the GPU engine ({session.GpuRefusal})");
        if (tokens.Count(t => t == vision.ImageToken) != files.Count)
        {
            throw new CliException("the prompt's text holds the mark that stands for an image");
        }
        engine.UseVision(vision, store);
        var prompt = new List<int>();
        var spans = new List<ImageSpan>();
        foreach (int token in tokens)
        {
            if (token != vision.ImageToken)
            {
                prompt.Add(token);
                continue;
            }
            var image = vision.Prepare(File.ReadAllBytes(files[spans.Count]));
            int start = prompt.Count + (vision.BeginToken >= 0 ? 1 : 0);
            spans.Add(vision.Span(start, image, engine.EncodeImage(image)));
            vision.Expand(prompt, image);
        }
        engine.Images = spans;
        return prompt.ToArray();
    }

    /// <summary>How many top candidates a traced step records.</summary>
    private const int TraceTopK = 10;

    /// <summary>How the last <see cref="Generate"/> ran: where, and how long its
    /// prompt and its steps took (the device engine's upload is not counted).</summary>
    public sealed record Speed(string Backend, int PromptTokens, double PrefillSeconds, int Steps, double DecodeSeconds);

    public static Speed? LastSpeed { get; private set; }

    /// <summary>The loop adapter and passes the next <see cref="Generate"/> runs with (generate --loop N).</summary>
    internal static (LoopAdapter Adapter, int Passes)? Loop { get; set; }

    public static (int[] Prefill, List<StepOutcome> Steps) Generate(
        Vindex3Container container, string componentId, int[] tokens,
        int steps, SamplingConfig config, int? showTopK = null,
        int? logprobsTopK = null,
        WeightPatch? patch = null,
        GenerateOptions? options = null,
        IReadOnlySet<int>? stopTokens = null,
        int? maxContextLength = null)
    {
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, componentId, store);

        var vocab = plan.Embedding?.VocabSize ?? plan.Output?.VocabSize ?? 0;
        foreach (var token in tokens)
        {
            if (token < 0 || token >= vocab)
            {
                throw new CliException(
                    $"token {token} is outside the vocabulary [0, {vocab})");
            }
        }

        if (Loop is { } managed && !CudaShim.Enabled)
        {
            plan = managed.Adapter.Unroll(plan, managed.Passes);   // the managed runtime runs the passes as layers
        }
        var session = new DecodeSession(plan, store, patch, options?.WeightWorkingSet);
        if (Loop is { } loop && plan.LoopRun is null)
        {
            session.UseLoop(loop.Adapter, loop.Passes);
        }
        if (Program.DistributedEngine is { } distributed)
        {
            if ((patch is null) != (Program.DistributedPatch is null))
            {
                // The cluster's weights are what it formed with: --patch on the command reaches every node then.
                throw new CliException("a distributed engine runs the patch it was formed with, and this command's patch is another");
            }
            session.UseDeviceEngine(distributed, owns: false);   // the cluster owns it
        }
        if (options?.Steering is { } steering)
        {
            try
            {
                session.Steering = steering;
            }
            catch (UnsupportedOperatorException e)
            {
                throw new CliException(e.Message);
            }
        }
        var rng = new Random(config.Seed);
        bool tracing = options is { Trace: true } or { TraceTensors: true };

        // --trace-tensors forwards every weight load to the caller. This used
        // to collect into a local list that was never returned and never
        // printed, so the flag ran, cost the lock, and showed nothing.
        if (options is { TraceTensors: true, OnTensorLoad: { } onTensorLoad })
        {
            session.Runtime.Weights.LoadTrace = (objId, tensor, shape, hit) =>
                onTensorLoad(new TensorTraceLine(objId, tensor, shape, hit));
        }

        // The device engine uploads its weights on first use: before the clock.
        session.DeviceEngine();
        var clock = System.Diagnostics.Stopwatch.StartNew();
        var promptIds = options?.Images is { Count: > 0 } images ? WithImages(container, store, session, tokens, images) : tokens;
        session.ResponseStart = promptIds.Length;   // response-only steering: the rows of the generated tokens
        session.Prefill(promptIds);
        double prefillSeconds = clock.Elapsed.TotalSeconds;

        // Recorded once and reused, so the stream header and the finished
        // document cannot drift apart.
        string sampling =
            $"temperature={config.Temperature} top_k={config.TopK} top_p={config.TopP} seed={config.Seed}";

        // The operator trace is attached only after prefill: the recorder's
        // step buffer is what gives an observation its context, and prefill
        // runs before any step exists.
        var recorder = options?.TraceJsonPath is not null || options?.TraceStreamPath is not null
            ? new TraceRecorder()
            : null;
        if (recorder is not null)
        {
            if (options?.TraceStreamPath is { } streamPath)
            {
                // The stream header has to carry the same identity the finished
                // document will, or a live view and a saved one disagree about
                // what they are showing.
                recorder.AttachStream(streamPath, new RunHeader(
                    container.Index.Model, componentId, container.Root, plan.HiddenSize,
                    plan.Layers.Count, tokens, sampling,
                    (options.WeightWorkingSet ?? WeightWorkingSetExtensions.FromEnv()).ToString()!));
            }
            session.Runtime.OpTrace = recorder.Observe;
            session.Runtime.ExpertRoutingTrace = (_, experts) => recorder.ObserveExperts(experts);
            if (options is { LogitLens: true })
            {
                session.Runtime.LogitLensTrace = (layer, logits) =>
                {
                    var top = CandidatesForTrace(logits, options.TokenText);
                    if (top.Count > 0)
                    {
                        recorder.ObserveLens(layer, top[0].Id, top[0].Probability, top);
                    }
                };
            }
            if (options is { TraceAttention: true })
            {
                // One list, drained after every step: the runtime appends the
                // final query row's post-softmax weights per head as it goes.
                session.Runtime.AttentionTrace = new List<GenericRuntime.LayerHeadAttention>();
            }
        }

        int effectiveSteps = steps < 0
            ? Math.Min(maxContextLength ?? (tokens.Length + 2048), tokens.Length + 8192) - tokens.Length
            : steps;
        if (effectiveSteps < 0)
            effectiveSteps = 0;

        var outcomes = new List<StepOutcome>(Math.Max(effectiveSteps, 0));
        clock.Restart();
        int forwards = 0;
        bool greedyBlocks = config.Temperature <= 0 && !tracing && recorder is null &&
            showTopK is null && logprobsTopK is null && session.Backend == "gpu" &&
            plan.BlockDrafter is not null && options?.Steering is null &&
            Environment.GetEnvironmentVariable("AMQL_MTP_DRAFTS") != "0";
        for (int step = 0; step < effectiveSteps; step++)
        {
            var logits = session.LastLogits;
            int token;
            LogprobsResult? stepLogprobs = null;

            if (logprobsTopK is { } lpTk && lpTk > 0)
            {
                (token, stepLogprobs) = Sampler.SampleWithLogprobs(
                    logits, config, rng, lpTk);
            }
            else
            {
                token = config.Temperature <= 0f
                    ? Sampler.ArgMax(logits)
                    : Sampler.Sample(logits, config, rng);
            }

            bool isStop = stopTokens is not null && stopTokens.Contains(token);
            if (isStop && steps < 0)
            {
                outcomes.Add(new StepOutcome(
                    token,
                    session.Position,
                    CandidatesFor(logits, showTopK),
                    null)
                {
                    Logprobs = stepLogprobs,
                });
                break;
            }

            if (greedyBlocks)
            {
                int position = session.Position;
                var fed = session.StepGreedyBlock(token, effectiveSteps - step, steps < 0 ? stopTokens : null);
                foreach (int id in fed)
                {
                    outcomes.Add(new StepOutcome(id, ++position, null, null));
                }
                forwards += fed.Length;
                step += fed.Length - 1;
                continue;
            }

            recorder?.BeginStep(session.Position);

            // Enable trace for the forward pass that produces the next logits.
            if (tracing) { session.Runtime.BeginTrace(); }

            session.Step(token);
            forwards++;

            List<LayerTraceLine>? trace = null;
            if (tracing)
            {
                session.Runtime.EndTrace();
                trace = session.Runtime.Trace
                    .Select(t => new LayerTraceLine(t.Layer, t.R, t.D))
                    .ToList();
            }

            if (recorder is not null)
            {
                // The distribution recorded is the one this forward produced,
                // not the one the input token was drawn from: a step reads
                // "fed this token, these operators ran, this came out".
                var produced = session.LastLogits;
                var topK = CandidatesForTrace(produced, options?.TokenText);
                if (session.Runtime.AttentionTrace is { } attention)
                {
                    foreach (var row in attention)
                    {
                        recorder.ObserveAttention(row.Layer, row.Head, row.Weights);
                    }
                    attention.Clear();
                }
                float producedEntropy = SoftmaxEntropy(produced);
                float producedMargin = topK.Count >= 2
                    ? topK[0].Probability - topK[1].Probability
                    : topK.Count == 1 ? topK[0].Probability : 0f;
                recorder.EndStep(token, options?.TokenText?.Invoke(token), topK,
                    producedEntropy, producedMargin);
            }

            outcomes.Add(new StepOutcome(
                token,
                session.Position,
                CandidatesFor(logits, showTopK),
                trace)
            {
                Logprobs = stepLogprobs,
            });
        }

        LastSpeed = new Speed(session.Backend, tokens.Length, prefillSeconds, forwards, clock.Elapsed.TotalSeconds);

        // Detach before attribution. CausalTracer replays the whole context
        // once per traced layer, and leaving the operator hook attached would
        // fill the trace with samples from forwards that are not the generation
        // the user asked about.
        if (recorder is not null)
        {
            session.Runtime.OpTrace = null;
            session.Runtime.ExpertRoutingTrace = null;
            session.Runtime.LogitLensTrace = null;
            // CausalTracer assigns AttentionTrace itself; leaving ours attached
            // would collect rows from the replay forwards into the generation's
            // steps.
            session.Runtime.AttentionTrace = null;
        }

        CausalInfo? causal = null;
        if (options is { Attribute: true })
        {
            if (recorder is null || (options.TraceJsonPath is null && options.TraceStreamPath is null))
            {
                throw new CliException(
                    "--attribute records into the operator trace, so it also needs "
                    + "--trace-json <path> or --trace-stream <path>");
            }
            if (options.AttributeCorruptTokenId < 0)
            {
                throw new CliException(
                    "--attribute needs --attribute-corrupt <text>. Attribution measures how much each "
                    + "layer recovers the target token's probability after one prompt token is "
                    + "replaced, so the replacement has to be chosen deliberately.");
            }
            if (outcomes.Count == 0)
            {
                throw new CliException(
                    "--attribute needs at least one generated step, to have a target token to attribute");
            }

            int sourceRow = options.AttributeSourceRow >= 0
                ? Math.Min(options.AttributeSourceRow, tokens.Length - 1)
                : tokens.Length - 1;
            int targetId = outcomes[0].Token;
            int layerEnd = options.AttributeLayerEnd < 0
                ? plan.Layers.Count
                : Math.Clamp(options.AttributeLayerEnd, 1, plan.Layers.Count);

            var attribution = CausalTracer.Trace(
                session.Runtime, plan, tokens, sourceRow, new[] { targetId },
                options.AttributeCorruptTokenId, 0, layerEnd);

            causal = new CausalInfo(
                sourceRow, tokens[sourceRow], options.AttributeCorruptTokenId, targetId,
                attribution.CleanProbability, attribution.CorruptProbability,
                attribution.LayerDelta, attribution.LayerShare);
        }

        if (recorder is not null && options?.TraceJsonPath is { } tracePath)
        {
            TraceRecorder.WriteJson(
                recorder.ToRunTrace(
                    container.Index.Model, componentId, plan.HiddenSize, plan.Layers.Count, tokens,
                    sampling,
                    (options?.WeightWorkingSet ?? WeightWorkingSetExtensions.FromEnv()).ToString()!,
                    container.Root,
                    causal),
                tracePath);
        }

        if (causal is not null)
        {
            recorder?.StreamCausal(causal);
        }
        recorder?.CloseStream();

        return (tokens, outcomes);
    }

    private static IReadOnlyList<TokenCandidate> CandidatesForTrace(Tensor2D logits, Func<int, string>? tokenText)
        => (CandidatesFor(logits, TraceTopK) ?? Array.Empty<Candidate>())
            .Select(c => new TokenCandidate(c.Token, c.Logit, c.Probability, tokenText?.Invoke(c.Token)))
            .ToArray();

    /// <summary>Shannon entropy (nats) of the next-token distribution. A low
    /// entropy step is one the model was certain about, which is where an
    /// edit to a weight is least likely to show up; a high one is where the
    /// map is worth reading.</summary>
    private static float SoftmaxEntropy(Tensor2D logits)
    {
        var row = logits.FirstRow();
        float max = float.NegativeInfinity;
        for (int i = 0; i < row.Length; i++)
        {
            if (row[i] > max)
            {
                max = row[i];
            }
        }
        double sum = 0.0, entropy = 0.0;
        for (int i = 0; i < row.Length; i++)
        {
            double e = Math.Exp(row[i] - max);
            sum += e;
            entropy += e * (row[i] - max);
        }
        if (sum <= 0.0)
        {
            return 0f;
        }
        // H = log(sum) - (1/sum) * Σ e_i * (x_i - max)
        return (float)(Math.Log(sum) - entropy / sum);
    }

    private static IReadOnlyList<Candidate>? CandidatesFor(Tensor2D logits, int? showTopK)
    {
        if (showTopK is not { } k || k <= 0)
        {
            return null;
        }
        var row = logits.FirstRow().ToArray();

        // Softmax over the full row for probabilities.
        float max = float.NegativeInfinity;
        for (int i = 0; i < row.Length; i++)
        {
            if (row[i] > max)
            {
                max = row[i];
            }
        }
        var probs = new float[row.Length];
        float sum = 0f;
        for (int i = 0; i < row.Length; i++)
        {
            probs[i] = MathF.Exp(row[i] - max);
            sum += probs[i];
        }
        float inv = 1f / sum;
        for (int i = 0; i < row.Length; i++)
        {
            probs[i] *= inv;
        }

        var order = Enumerable.Range(0, row.Length).ToArray();
        Array.Sort(order, (a, b) => row[b].CompareTo(row[a]));
        return order.Take(k).Select(i => new Candidate(i, row[i], probs[i])).ToArray();
    }
}

/// <summary>Inspects a specific token in vocabulary space: where it sits in
/// the embedding table, its numeric profile, and its nearest neighbours by
/// cosine similarity. When a context is given AND the component plans, the
/// model's own logit/rank for the token at the last position is reported
/// too.</summary>
public static class TokenInspector
{
    public const int DefaultNeighbors = 5;

    public sealed record EmbeddingProfile(
        int Token,
        int Vocab,
        int Dim,
        string StoredDtype,
        float[] Row,
        float Min,
        float Max,
        float Mean,
        double Norm,
        IReadOnlyList<Neighbor> Neighbors);

    public sealed record Neighbor(int Token, double Cosine);

    public sealed record LogitReport(int Token, int Rank, double Logit, double Probability,
        IReadOnlyList<Candidate> Top);

    public static EmbeddingProfile InspectEmbedding(Vindex3Container container, string componentId, int token, int neighborCount, WeightPatch? patch = null)
    {
        var graph = container.Graph ??
            throw new CliException("container records no system graph — cannot locate the embedding object");
        var embedding = graph.Objects.FirstOrDefault(o =>
            o.Component == componentId && o.Kind == ObjectKind.Embedding)
            ?? throw new CliException(
                $"component '{componentId}' owns no embedding object — nothing to inspect");

        using var store = container.CreateOperandStore();
        var resolution = store.ResolveWidened(embedding.Id, "weight");
        if (resolution.Shape.Length != 2)
        {
            throw new CliException(
                $"embedding '{embedding.Id}' resolves to shape [{string.Join("x", resolution.Shape)}], expected [vocab, dim]");
        }
        int vocab = checked((int)resolution.Shape[0]);
        int dim = checked((int)resolution.Shape[1]);
        if (token < 0 || token >= vocab)
        {
            throw new CliException($"token {token} is outside the vocabulary [0, {vocab})");
        }

        var table = resolution.Values;
        ApplyEmbeddingPatch(table, embedding.Id, patch);
        var row = new float[dim];
        Array.Copy(table, token * dim, row, 0, dim);

        float min = row.Min();
        float max = row.Max();
        float mean = (float)row.Average();
        double norm = Math.Sqrt(TensorOps.Dot(row, row));

        var neighbors = Neighbours(table, vocab, dim, token, neighborCount);

        return new EmbeddingProfile(token, vocab, dim, resolution.Dtype.Label(), row, min, max, mean, norm, neighbors);
    }

    /// <summary>Logit-space verdict for the same token at the end of
    /// <c>context</c>: its rank and probability among the vocabulary.</summary>
    public static LogitReport InspectLogits(Vindex3Container container, string componentId, int token, int[] context, int topK, WeightPatch? patch = null)
    {
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, componentId, store);
        var session = new DecodeSession(plan, store, patch);
        var logits = session.Prefill(context);
        var row = logits.FirstRow().ToArray();

        var order = Enumerable.Range(0, row.Length).ToArray();
        Array.Sort(order, (a, b) => row[b].CompareTo(row[a]));
        int rank = Array.IndexOf(order, token);
        var top = order.Take(Math.Max(1, topK)).Select(i => new Candidate(i, row[i], 0f)).ToArray();

        float max = float.NegativeInfinity;
        for (int i = 0; i < row.Length; i++)
        {
            if (row[i] > max)
            {
                max = row[i];
            }
        }
        double sum = 0;
        for (int i = 0; i < row.Length; i++)
        {
            sum += Math.Exp(row[i] - max);
        }
        double probability = Math.Exp(row[token] - max) / sum;
        return new LogitReport(token, rank, row[token], probability, top);
    }

    /// <summary>Merges a patched embedding delta into the widened
    /// embedding table — the inspection path reads the table directly
    /// (neighbours + profile) instead of through the weight loader.</summary>
    private static void ApplyEmbeddingPatch(float[] table, string embeddingId, WeightPatch? patch)
    {
        if (patch is null || !patch.TryGet(embeddingId, "weight", out var entry))
        {
            return;
        }
        if (entry.Delta.Length != table.Length)
        {
            throw new CliException(
                $"patch entry '{entry.Key}' holds {entry.Delta.Length} deltas but the embedding " +
                $"'{embeddingId}' has {table.Length} elements");
        }
        for (int i = 0; i < table.Length; i++)
        {
            table[i] += entry.Delta[i];
        }
    }

    private static List<Neighbor> Neighbours(float[] table, int vocab, int dim, int token, int count)
    {
        var target = table.AsSpan(token * dim, dim);
        double targetNorm = Math.Sqrt(TensorOps.Dot(target, target));

        var scored = new List<(int Token, double Cosine)>();
        for (int t = 0; t < vocab; t++)
        {
            if (t == token)
            {
                continue;
            }
            var other = table.AsSpan(t * dim, dim);
            double otherNorm = Math.Sqrt(TensorOps.Dot(other, other));
            if (otherNorm == 0 || targetNorm == 0)
            {
                continue;
            }
            scored.Add((t, TensorOps.Dot(target, other) / (targetNorm * otherNorm)));
        }

        return scored
            .OrderByDescending(p => p.Cosine)
            .Take(Math.Min(count, scored.Count))
            .Select(p => new Neighbor(p.Token, p.Cosine))
            .ToList();
    }
}
