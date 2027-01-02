using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// The token-level driver over a planned component. Execution mode follows
/// the plan: a fully softmax component prefills in one batched pass (every
/// position through every layer), while a component containing stateful
/// (linear-attention) layers prefills position-major — one token forward
/// through all layers at a time — because recurrent state must advance
/// sequentially. Both modes expose the same
/// <c>prefill → step → position</c> contract.
/// </summary>
public sealed class DecodeSession : IDisposable
{
    private readonly GenericRuntime _runtime;

    // The device engine (see GpuEngine): built on the first prefill that can
    // use it, kept for the session's life. _onGpu says whether the current
    // sequence is running there — decided at prefill, so a sequence never
    // splits between the two paths.
    private GpuEngine? _gpu;
    private bool _gpuRefused;
    private bool _onGpu;

    public DecodeSession(ComponentOpPlan plan, OperandStore store, WeightPatch? patch = null, WeightWorkingSet? workingSet = null)
    {
        _runtime = new GenericRuntime(plan, store, patch, workingSet);
    }

    private DecodeSession(GenericRuntime runtime) => _runtime = runtime;

    /// <summary>
    /// The session for a container's component: its plan, run on the device
    /// engine when it can be (see <see cref="GpuEngine.Unsupported"/>), else on
    /// the managed runtime. The one place callers that only need a session
    /// should open it from.
    /// </summary>
    public static DecodeSession Open(Vindex3Container container, string component, OperandStore store, WeightWorkingSet? workingSet = null) =>
        new(Planner.Plan(container, component, store), store, null, workingSet);

    /// <summary>
    /// A second session over the same weights, so sequences can run on separate
    /// threads without a copy of the model each. It needs a resident or disk
    /// working set and a session that has already prefilled and stepped: the
    /// resident caches are not safe to write from two threads, and from then on
    /// they are only read (the disk working set locks its own).
    /// It also needs the CPU. GEMMs from several threads on the CUDA path corrupt
    /// each other with no error, so the answers would simply be wrong.
    /// </summary>
    public DecodeSession Sibling()
    {
        if (CudaShim.Enabled)
        {
            throw new InvalidOperationException("sessions can only share weights on the CPU");
        }
        if (_runtime.Weights.WorkingSet is not (WeightWorkingSet.ResidentF32 or WeightWorkingSet.Disk or WeightWorkingSet.Lean))
        {
            throw new InvalidOperationException("sessions can only share resident f32, disk or lean weights");
        }
        if (LastLogits is null)
        {
            throw new InvalidOperationException("run this session once before sharing its weights");
        }
        return new DecodeSession(new GenericRuntime(_runtime.Plan, _runtime.Weights));
    }

    public GenericRuntime Runtime => _runtime;

    /// <summary>Tokens consumed so far — the next token's absolute position.
    /// Independent of the KV cache shape (mixed plans may have no key/value
    /// rows at layer 0).</summary>
    public int Position => _runtime.SessionPosition;

    public Tensor2D LastLogits { get; private set; } = null!;

    private VirtualTokenAdapter? _virtual;
    private int _primed;

    /// <summary>
    /// A prompt-tuning or prefix-tuning adapter (docs/prompt-prefix-tuning.md) put before every prompt this session
    /// reads from a fresh start: the next prefill first primes it (<see cref="GenericRuntime.PrimeVirtualTokens"/>), so the
    /// prompt stands at positions P onwards. Null (the default) puts nothing there. Set only between sequences
    /// (at position 0). A primed sequence runs on the managed runtime, never on this session's device engine (the
    /// batch scheduler runs virtual tokens on the device: GpuEngine.VirtualTokens.cs).
    /// </summary>
    public VirtualTokenAdapter? VirtualTokens
    {
        get => _virtual;
        set
        {
            if (_runtime.SessionPosition != 0)
            {
                throw new InvalidOperationException("virtual tokens change only between sequences (reset the session first)");
            }
            if (value?.Refusal(_runtime.Plan, model: null) is { } why)
            {
                throw new UnsupportedOperatorException($"virtual-token adapter '{value.Name}': {why}");
            }
            _virtual = value;
        }
    }

    /// <summary>Primes <see cref="VirtualTokens"/> when a fresh sequence starts.</summary>
    private void PrimeIfSet()
    {
        if (_virtual is { } adapter && _runtime.SessionPosition == 0 && !_onGpu)
        {
            _runtime.PrimeVirtualTokens(adapter);
            _primed = adapter.Tokens;
        }
    }

    /// <summary>
    /// Forward pass over a token sequence. Batched when every layer is
    /// stateless; position-major otherwise. Returns the logits of the last
    /// position.
    /// </summary>
    public Tensor2D Prefill(int[] tokens)
    {
        if (tokens.Length > 0)
        {
            PrimeIfSet();   // virtual tokens first: the session is then past position 0, so it stays off the device
        }
        if (tokens.Length > 0 && _runtime.SessionPosition == 0 && Gpu() is { } gpu)
        {
            if (gpu.ExactPrefill != ExactGpuPrefill)
            {
                gpu.ExactPrefill = ExactGpuPrefill;
            }
            LastLogits = new Tensor2D(gpu.Prefill(tokens), 1, _runtime.Plan.Output!.VocabSize);
            _runtime.SessionPosition = tokens.Length;
            _onGpu = true;
            return LastLogits;
        }
        var lastHidden = RunPrefill(tokens);
        // The logits-session contract (mirroring the reference) returns the
        // last position's row — the one `Step` continues from. Only that row
        // goes through the final norm and head: each row's norm and logits are
        // independent of the others, so this is the same row as slicing the
        // full [T × vocabulary] result, without computing the other T − 1.
        var last = new float[lastHidden.Cols];
        lastHidden.Row(lastHidden.Rows - 1).CopyTo(last);
        LastLogits = _runtime.FinalNormAndHead(new Tensor2D(last, 1, lastHidden.Cols));
        return LastLogits;
    }

    /// <summary>
    /// Forward pass returning the logits of EVERY position (T × vocabulary):
    /// what the model would say next at each token of the sequence.
    /// </summary>
    public Tensor2D PrefillLogits(int[] tokens)
    {
        var allLogits = _runtime.FinalNormAndHead(RunPrefill(tokens));
        LastLogits = SliceLastRow(allLogits);
        return allLogits;
    }

    /// <summary>
    /// Forward pass over a token sequence that stops at the final norm: the
    /// post-norm hidden state of the LAST position (1 × hidden), the row a
    /// last-token pooled head reads. No vocabulary projection is computed.
    /// The session is left advanced, as after <see cref="Prefill"/>.
    /// </summary>
    public Tensor2D PrefillHidden(int[] tokens)
    {
        var hidden = RunPrefill(tokens);
        var last = new float[hidden.Cols];
        hidden.Row(hidden.Rows - 1).CopyTo(last);
        return _runtime.FinalNorm(new Tensor2D(last, 1, hidden.Cols));
    }

    /// <summary>
    /// Forward pass returning EVERY position's post-final-norm hidden state
    /// (T × hidden) — what a pooled embedding (mean over tokens) reads. No
    /// vocabulary projection is computed.
    /// </summary>
    public Tensor2D PrefillHiddenStates(int[] tokens)
    {
        var rows = new List<float[]>(tokens.Length);
        var hidden = RunPrefill(tokens, rows);
        var all = rows.Count > 0
            ? new Tensor2D(rows.SelectMany(r => r).ToArray(), rows.Count, hidden.Cols)
            : hidden;
        return _runtime.FinalNorm(all);
    }

    private Tensor2D RunPrefill(int[] tokens, List<float[]>? everyRow = null)
    {
        if (tokens.Length == 0)
        {
            throw new ArgumentException("prefill requires at least one token", nameof(tokens));
        }
        PrimeIfSet();
        // A fresh session, or one primed with virtual tokens and nothing since: the prompt follows them.
        int start = _runtime.SessionPosition;
        if (start != 0 && start != _primed)
        {
            throw new InvalidOperationException(
                $"cannot prefill a session that already consumed {_runtime.SessionPosition} tokens");
        }
        _primed = 0;

        Tensor2D lastHidden;
        // GatedDeltaNet layers process a whole sequence in order inside the
        // layer (the conv and the recurrence both loop over positions), so a
        // plan whose only state is theirs runs layer-major like a softmax
        // plan: the projections become real GEMMs instead of one matrix-vector
        // product per token. Verified bit-identical to position-major on
        // Qwen3.5. The LFM gated short conv likewise convolves a whole
        // sequence against its carried history, so every plan runs layer-major —
        // except one that runs by visit schedule (a depth loop or a block
        // residual), whose row-exact path takes one token at a time.
        bool layerMajor = !_runtime.Plan.RunsByVisit;
        if (!layerMajor)
        {
            // Position-major: one token through every layer at a time, so
            // recurrent state advances in sequence. The softmax layers'
            // KV rows accumulate per step exactly as they would in the
            // batched pass.
            lastHidden = null!;
            foreach (var token in tokens)
            {
                lastHidden = _runtime.StepForward(token);
                everyRow?.Add(lastHidden.Row(lastHidden.Rows - 1).ToArray());
            }
        }
        else
        {
            // Batched: every position through every layer, layer by layer.
            var hidden = _runtime.Embed(tokens);
            var positions = Enumerable.Range(start, tokens.Length).ToArray();
            // The keys span the virtual rows too (none in a fresh session): 0 to the last position.
            var kvPositions = start == 0 ? positions : Enumerable.Range(0, start + tokens.Length).ToArray();
            for (int layer = 0; layer < _runtime.Plan.Layers.Count; layer++)
            {
                hidden = _runtime.RunLayerInternal(hidden, layer, positions, kvPositions, appendKv: true);
            }
            _runtime.SessionPosition = start + tokens.Length;
            lastHidden = hidden;
        }
        return lastHidden;
    }

    private static Tensor2D SliceLastRow(Tensor2D logits)
    {
        var row = new float[logits.Cols];
        logits.Row(logits.Rows - 1).CopyTo(row);
        return new Tensor2D(row, 1, logits.Cols);
    }

    /// <summary>
    /// One-token forward pass at the current position: the new key/value
    /// rows are cached and recurrent state advances, then the token attends
    /// to its span. A session resumed from a prefill continues exactly
    /// where prefill's last logits left off.
    /// </summary>
    public Tensor2D Step(int token)
    {
        if (_onGpu)
        {
            LastLogits = new Tensor2D(_gpu!.Step(token), 1, _runtime.Plan.Output!.VocabSize);
            _runtime.SessionPosition++;
            return LastLogits;
        }
        var hidden = _runtime.StepForward(token);
        LastLogits = _runtime.FinalNormAndHead(hidden);
        return LastLogits;
    }

    /// <summary>Feed a chosen token and any matching greedy drafts, leaving the
    /// next logits ready for Step. Stop tokens following the first token stay
    /// unconsumed so the caller handles them exactly as in single-token decode.</summary>
    public int[] StepGreedyBlock(int token, int remaining, IReadOnlySet<int>? stopTokens = null)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(remaining, 1);
        if (remaining == 1 || !_onGpu || _gpu?.DraftableMain is not { } seq)
        {
            Step(token);
            return [token];
        }
        var pace = _gpu.NewPace(Math.Min(remaining - 1, _gpu.DraftsThatPay));
        var proposal = _gpu.Draft(seq, token, pace.Next);
        int n = Math.Min(proposal.Length, pace.Worth(_gpu.LastDraftShares));
        int[] rows = [token, .. proposal.AsSpan(0, n)];
        _gpu.Verify(seq, rows);
        int kept = 1;
        while (kept < rows.Length && stopTokens?.Contains(rows[kept]) != true &&
               rows[kept] == Sampler.ArgMax(_gpu.HostLogits(kept - 1)))
        {
            kept++;
        }
        _gpu.Accept(seq, kept);
        LastLogits = new Tensor2D(_gpu.HostLogits(kept - 1).ToArray(), 1, _runtime.Plan.Output!.VocabSize);
        _runtime.SessionPosition += kept;
        return rows[..kept];
    }

    /// <summary>Resets the KV cache and the recurrent state, starting a
    /// fresh session.</summary>
    public void Reset()
    {
        _primed = 0;
        _runtime.Kv.Reset();
        _runtime.ResetSession();
        LastLogits = null!;
        if (_onGpu)
        {
            _gpu!.Reset();
            _onGpu = false;
        }
    }

    /// <summary>The device engine this session would run on, built on first
    /// use; null without one (see <see cref="GpuRefusal"/>). Its own sequences
    /// (<see cref="GpuEngine.NewSequence"/>) run beside this session's, over the
    /// same uploaded weights, and can step together in one batch.</summary>
    public GpuEngine? DeviceEngine() => Gpu();

    /// <summary>Build a new generation over the same base model. The caller
    /// pins the previous engine and excludes changes during construction.</summary>
    internal GpuEngine? OpenGeneration(GpuEngine previous) => Gpu(previous);

    /// <summary>The weights the session reads (and its device engine was built from).</summary>
    public WeightLoader Weights => _runtime.Weights;

    /// <summary>Which path the current sequence runs on: <c>gpu</c> for the
    /// device engine, <c>cpu</c> otherwise.</summary>
    public string Backend => _onGpu ? "gpu" : "cpu";

    /// <summary>Why the device engine is not in use, once a prefill has
    /// decided; null when it is.</summary>
    public string? GpuRefusal { get; private set; }

    /// <summary>The device engine for a new sequence, or null to run it on the
    /// managed path: no CUDA device, <c>AMQL_GPU_ENGINE=0</c>, a compact
    /// working set (MXFP4, disk), a plan the engine does not cover, or a trace,
    /// capture or patch on the runtime, which only the managed path has.</summary>
    private GpuEngine? Gpu(GpuEngine? previous = null)
    {
        if (_runtime.HasObservers)
        {
            return null;
        }
        if (_gpu is not null && _gpu.WeightsVersion != _runtime.Weights.Version)
        {
            // A delta was added since the upload: the device copy is stale.
            if (_ownsGpu)
            {
                _gpu.Dispose();
            }
            else
            {
                _gpuRefused = true;   // an engine given to the session is not rebuilt here
                GpuRefusal = "the weights changed under a device engine this session does not own";
            }
            _gpu = null;
        }
        if (_gpu is null && !_gpuRefused)
        {
            GpuRefusal = EngineRefusal();
            if (GpuRefusal is null)
            {
                _gpu = GpuEngine.TryCreate(_runtime.Plan, _runtime.Weights, out var reason, previous);
                GpuRefusal = reason;
            }
            _gpuRefused = _gpu is null;
        }
        if (_loop is { } loop)
        {
            if (_gpu is null)
            {
                throw new UnsupportedOperatorException($"a loop adapter on the managed runtime runs a plan written out for its passes (LoopAdapter.Unroll); not on the device engine because: {GpuRefusal}");
            }
            if (_gpu.Loop is null)
            {
                _gpu.UseLoop(loop.Adapter);
            }
            _gpu.MainPasses = loop.Passes;
        }
        return _gpu is null ? null : Steered(_gpu);
    }

    private (LoopAdapter Adapter, int Passes)? _loop;

    /// <summary>Runs the session's own sequence with a loop adapter's passes, on the device engine, from its next prefill.</summary>
    public void UseLoop(LoopAdapter adapter, int passes) => _loop = (adapter, passes);

    /// <summary>The engine with this session's steering on it, or null (and why) when it cannot run that steering:
    /// the sequence then runs on the managed runtime, which runs any steering the plan takes.</summary>
    private GpuEngine? Steered(GpuEngine gpu)
    {
        if (_steering is not null && gpu.SteeringRefusal(_steering) is { } why)
        {
            GpuRefusal = $"residual steering: {why}";
            return null;
        }
        gpu.Steering = _steering;
        gpu.ResponseStart = _runtime.ResponseStart;
        return gpu;
    }

    private ResidualSteering? _steering;

    /// <summary>
    /// Residual steering for this session's sequences (<see cref="ResidualSteering"/>): on the managed runtime and on
    /// the device engine alike. Null, the default, steers nothing. Refused for a plan it does not fit. Set between
    /// sequences (after <see cref="Reset"/>); a change mid-sequence applies from the next pass.
    /// </summary>
    public ResidualSteering? Steering
    {
        get => _steering;
        set
        {
            _runtime.Steering = value;   // throws for a plan it does not fit
            _steering = value;
            if (_onGpu && _gpu is not null && Steered(_gpu) is null)
            {
                throw new UnsupportedOperatorException($"{GpuRefusal}, and this sequence is already on the device engine");
            }
        }
    }

    /// <summary>The first position of the response: steering ops limited to response rows change rows from here on
    /// (<see cref="GenericRuntime.ResponseStart"/>); 0, the default, is every row.</summary>
    public int ResponseStart
    {
        get => _runtime.ResponseStart;
        set
        {
            _runtime.ResponseStart = value;
            if (_gpu is not null)
            {
                _gpu.ResponseStart = value;
            }
        }
    }

    /// <summary>False keeps this session on the managed path even where the
    /// device engine could run it (a reference to compare the engine with).</summary>
    public bool AllowGpuEngine { get; set; } = true;

    /// <summary>On the device engine, true keeps prompt projections at f32
    /// (FP32 SGEMM); false, the default, rounds their activations to BF16 for
    /// tensor-core GEMMs, which is several times faster on long prompts and
    /// agrees with the managed path to BF16 rounding rather than f32.
    /// <c>AMQL_GPU_PREFILL=f32</c> makes true the default.</summary>
    public bool ExactGpuPrefill { get; set; } =
        Environment.GetEnvironmentVariable("AMQL_GPU_PREFILL")?.Trim().ToLowerInvariant() is "f32" or "exact";

    private string? EngineRefusal()
    {
        if (!AllowGpuEngine)
        {
            return "disabled for this session";
        }
        string? mode = Environment.GetEnvironmentVariable("AMQL_GPU_ENGINE")?.Trim().ToLowerInvariant();
        if (mode is "0" or "off" or "false")
        {
            return "AMQL_GPU_ENGINE=0";
        }
        if (!CudaShim.Enabled)
        {
            return "no CUDA device";
        }
        if (_runtime.Weights.WorkingSet is not (WeightWorkingSet.ResidentF32 or WeightWorkingSet.OnDemandBf16))
        {
            return $"{_runtime.Weights.WorkingSet} working set";
        }
        return null;
    }

    private bool _ownsGpu = true;

    /// <summary>
    /// Runs this session on an engine built elsewhere: a distributed model's
    /// (<see cref="Parallel.TpCluster.Engine"/>), say, which is a <see cref="GpuEngine"/> like
    /// any other. With <paramref name="owns"/> false the session leaves it to its owner when
    /// disposed. Call before the first prefill.
    /// </summary>
    public void UseDeviceEngine(GpuEngine engine, bool owns)
    {
        if (_gpu is not null && !ReferenceEquals(_gpu, engine) && _ownsGpu)
        {
            _gpu.Dispose();
        }
        _gpu = engine;
        _ownsGpu = owns;
        _gpuRefused = false;
        GpuRefusal = null;
        _onGpu = false;
        if (engine.ExactPrefillByDefault)
        {
            // The cluster has already resolved any override and negotiated device support.
            ExactGpuPrefill = true;
        }
    }

    /// <summary>Releases the device engine's memory.</summary>
    public void Dispose()
    {
        if (_ownsGpu)
        {
            _gpu?.Dispose();
        }
        _gpu = null;
        _onGpu = false;
    }
}
