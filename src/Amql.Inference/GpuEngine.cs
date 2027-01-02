using System.Runtime.InteropServices;
using Amql.Inference.Distributed;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// The device-resident decode engine: the whole forward pass of a planned
/// component on the GPU. Weights are uploaded once (BF16 as stored, f32 where
/// the container or a patch makes them f32), and activations, the KV cache and
/// the recurrent state never leave the device. A decode step is captured
/// once into a CUDA graph and replayed, so a token costs one graph launch plus
/// the token id going up and the logits coming back.
/// <para>
/// This is what <see cref="DecodeSession"/> runs when CUDA is available and
/// the plan is within reach (see <see cref="Unsupported"/>): dense FFNs, routed
/// experts (alone or beside a dense FFN), softmax attention (GQA, output gate,
/// weighted per-head QK norm, rotary, sliding window, softcap), Gated DeltaNet
/// linear attention, RMS/LayerNorm in any placement, parallel residuals and
/// residual scaling. Everything else — short convs, traces, captures, residual
/// patches — stays on the managed path.
/// </para>
/// <para>
/// Numerics: f32 activations and accumulation, the container's weights
/// exactly. The order of floating-point reductions differs from the managed
/// kernels, so results agree to rounding rather than bit for bit.
/// </para>
/// </summary>
public sealed partial class GpuEngine : IDisposable
{
    /// <summary>Rows a prefill pushes through the layers at once; longer
    /// prompts run in chunks (the recurrent state and KV cache carry over).</summary>
    public const int ChunkRows = 512;

    /// <summary>
    /// Routed model fallback when the container has no prompt_chunk. A process
    /// override takes precedence over automatic sizing. Distributed engines
    /// must agree before allocating their exchange buffers.
    /// </summary>
    public static int MoeChunkRows
    {
        get
        {
            if (_configuredRows is int rows) return rows;
            CudaShim.TryMemoryInfo(out _, out long total);
            return AutomaticMoeRows(Math.Min(total, DeviceBudget.Cap ?? long.MaxValue), long.MaxValue);
        }
        set => _configuredRows = value;
    }

    private static int? _configuredRows = ConfiguredMoeChunkRows();

    private static int? ConfiguredMoeChunkRows()
    {
        if (int.TryParse(Environment.GetEnvironmentVariable("AMQL_PROMPT_CHUNK"), out int set) && set > 0)
        {
            return Math.Clamp(set / 64 * 64, 512, 16384);
        }
        return null;
    }

    // For local models sample after weight placement, leaving space for KV growth.
    // Shards use total memory only: free memory varies between nodes and passes.
    internal static int AutomaticMoeRows(long total, long free)
        => total >= 64L << 30 && free >= 6L << 30 ? 4096 : 1024;

    private static int LocalMoeRows()
    {
        if (_configuredRows is int rows) return rows;
        return AutomaticMoeRows(Math.Min(DeviceMemoryTotal(), DeviceBudget.Cap ?? long.MaxValue), DeviceMemoryAvailable());
    }

    private readonly int _chunkRows = ChunkRows;

    /// <summary>Rows of one prompt chunk on this engine.</summary>
    public int PromptChunkRows => _chunkRows;

    private const int BF16 = 0, F32 = 1;

    private readonly ComponentOpPlan _plan;
    private readonly IntPtr _engine;
    /// <summary>A private low-priority stream for a dense, local, prompt-only engine.</summary>
    public bool BackgroundReads { get; }

    private static bool TryBackgroundReads(ComponentOpPlan plan, out IntPtr engine)
    {
        engine = IntPtr.Zero;
        if (!plan.ReadsOnly || TakesVisitPath(plan) || plan.Layers.Any(l => l.Ffn?.Routed is not null)
            || Environment.GetEnvironmentVariable("AMQL_BACKGROUND_READS") == "0")
            return false;
        try { return Native.amqe_create_background(out engine) == 0; }
        catch (EntryPointNotFoundException) { return false; } // older library
    }
    private readonly List<IntPtr> _allocations = new();
    private readonly Dictionary<(string, string), DeviceMatrix> _matrixCache = new();
    private readonly Dictionary<(string, string), IntPtr> _vectorCache = new();
    private LayerDevice[] _layers;   // a short pass swaps in its 4-bit copies (GpuEngine.FourBitReads.cs)
    private readonly int _hidden;
    private readonly int _vocab;

    private readonly DeviceMatrix _embed;
    private readonly float _embedScale;
    private readonly bool _hasEmbedScale;
    private readonly DeviceMatrix _head;
    private readonly IntPtr _finalNormW, _finalNormB;
    private readonly float _finalNormOff, _finalNormEps;
    private readonly int _finalNormKind;

    // Activations, [ChunkRows × width] each.
    private readonly IntPtr _tokens, _x, _hn, _proj, _q, _gate, _ctx, _conv, _gdn, _qk, _gb, _ffn, _branch, _branch2, _raw, _logits;
    private readonly IntPtr _routeIdx, _routeW, _moeOrder, _moeGroups, _moeGlu, _moeSlots, _moeIn;
    private int _moePairs, _moeInter, _moeExperts;   // the most experts a row picks in any layer, the widest, and the most there are
    private int _window;                // the longest sliding window of any layer, 0 without one
    private IntPtr _attnPart;
    private int _attnPartSplits;
    private int _maxHeads, _maxHeadDim;
    private readonly IntPtr _hostToken, _hostLogits, _hostPrefillLogits;

    // The MTP drafter (null without one): its layer, and scratch for its passes.
    private readonly MtpDevice? _mtp;
    private readonly IntPtr _hfin, _cat, _mtpH, _mtpLogits, _mtpTok, _drafts, _hostDrafts;

    /// <summary>The multi-stream drafter's head input (its mixer's read of <c>_mtpH</c>) and a
    /// stream gate of 1 per row and stream (its embedding joins every stream whole).</summary>
    private readonly IntPtr _mtpRead, _mtpOnes;

    /// <summary>What the drafter reads of a main row, in floats: the residual's streams before the
    /// final mixer (the multi-stream drafter), else the final-normed hidden state.</summary>
    private int MtpWidth => _mtp is { Streams: true } ? _resWidth : _hidden;

    /// <summary>What the shared head reads for a draft: the drafter's normed hidden state, or its mixer's read.</summary>
    private IntPtr MtpHeadInput => _mtp is { Streams: true } ? _mtpRead : _mtpH;

    /// <summary>The most drafts one <see cref="Draft"/> proposes; a verify is
    /// the chosen token and up to this many drafts, within the 8-row GEMV.</summary>
    public const int MaxDrafts = 7;

    /// <summary>Whether the container carries a drafter the engine runs: the model's own MTP
    /// layer, or one that reads its caches (<c>AMQL_MTP=0</c> turns it off).</summary>
    public bool HasDrafter => _mtp is not null || _drafter is not null || _block is not null;

    internal GpuSequence? DraftableMain => _block is not null && _shard is null && RowInvariant && _main.MtpValid
        ? _main : null;

    /// <summary>True makes every decode projection sum each row in the order
    /// one-row decode does, so a <see cref="Verify"/> row's logits equal a
    /// <see cref="Step(int)"/>'s exactly. On by default with a drafter.</summary>
    public bool RowInvariant
    {
        get => _rowInvariant;
        set
        {
            _rowInvariant = value;
            Check(Native.amqe_set_row_invariant(_engine, value ? 1 : 0), "row invariant");
            _graphReady = false;
            if (_shard is not null)
            {
                Mirror(TpCallKind.RowInvariant, null, value ? 1 : 0);
            }
        }
    }

    private bool _rowInvariant;

    /// <summary>The head rows a draft chooses among: the first ones (a BPE
    /// vocabulary runs roughly from common to rare), so a draft reads a slice
    /// of the head instead of all of it. A rarer token is never drafted, which
    /// costs a draft, not a token. <c>AMQL_MTP_VOCAB</c>; 32,768 by default: on
    /// Qwen 3.5 4B as many drafts held as with all 248k rows, at a third of the
    /// cost per draft.</summary>
    public int DraftVocab
    {
        get => _draftVocab;
        set
        {
            int rows = Math.Clamp(value, 1, _vocab);
            if (rows != _draftVocab)
            {
                _draftVocab = rows;
                DropPasses();   // a recorded draft run holds the head's row count
            }
        }
    }

    private int _draftVocab = int.TryParse(Environment.GetEnvironmentVariable("AMQL_MTP_VOCAB"), out int dv) && dv > 0 ? dv : 32768;

    /// <summary>The most sequences one <see cref="Step(IReadOnlyList{GpuSequence}, ReadOnlySpan{int})"/>
    /// advances together: the decode GEMV reads each weight once for up to 8 rows.</summary>
    public const int MaxBatch = 8;

    // The sequence the single-sequence API (Prefill, Step, Reset, Position) runs.
    private GpuSequence _main;
    private readonly List<GpuSequence> _sequences = new();

    // The captured decode graph and the sequences it was captured for, in order.
    private GpuSequence[]? _graphFor;

    // A batch's per-sequence pointers, by layer: K caches, V caches, positions,
    // recurrent states, conv histories, MaxBatch of each (see BatchTable).
    private IntPtr _batchTable;
    private const int TableKinds = 6;
    private bool _graphReady
    {
        get;
        set
        {
            field = value;
            if (!value)
            {
                DropPasses();   // what makes the step's graph stale makes the others so
            }
        }
    }
    private bool _disposed;

    /// <summary>The <see cref="WeightLoader.Version"/> the uploaded weights
    /// were read at.</summary>
    internal int WeightsVersion { get; }

    public int Position => _main.Position;

    private static readonly bool RowsAttention = Environment.GetEnvironmentVariable("AMQE_ATTN_ROWS") is not "0";
    private static readonly bool Timing = Environment.GetEnvironmentVariable("AMQL_GPU_ENGINE_TIMING") is "1";
    private long _launchTicks, _syncTicks, _copyTicks, _timedSteps;

    private GpuEngine(ComponentOpPlan plan, WeightLoader weights) : this(plan, weights, null)
    {
    }

    /// <param name="shard">A node of a distributed model (GpuEngine.Shard.cs): <paramref name="plan"/>
    /// is then its sliced plan and <paramref name="weights"/> serves the slices; null for a local engine.</param>
    private GpuEngine(ComponentOpPlan plan, WeightLoader weights, ShardRole? shard)
        : this(plan, weights, shard, WeightBuild.Serving, null)
    {
    }

    /// <param name="build">How much to build: a serving engine, or only the weights (GpuEngine.Refresh.cs).</param>
    /// <param name="adopt">With <see cref="WeightBuild.Adopt"/>: the device memory the weights are written into,
    /// in the order the build allocates it, instead of allocating its own.</param>
    private GpuEngine(ComponentOpPlan plan, WeightLoader weights, ShardRole? shard, WeightBuild build,
        IReadOnlyList<(IntPtr Ptr, long Bytes)>? adopt, GpuEngine? previous = null)
    {
        _plan = plan;
        _shard = shard;
        _hidden = plan.HiddenSize;
        DeviceBudget.NoteStart();   // before this engine allocates: the base an estimate of what the process holds counts from
        DeviceBudget.ShareCap();
        BackgroundReads = build == WeightBuild.Serving && shard is null && previous is null &&
            TryBackgroundReads(plan, out _engine);
        if (!BackgroundReads) Check(Native.amqe_create(out _engine), "create");
        WeightsVersion = weights.Version;
        _adopt = adopt is null ? null : new Queue<(IntPtr, long)>(adopt);
        _recordingWeights = true;
        _mapExperts = build == WeightBuild.Serving && shard is null &&
            Environment.GetEnvironmentVariable("AMQL_EXPERT_VMM") != "0";
        try
        {
            if (previous is not null) StartGeneration(previous, weights);
            BeginDeferredReads();
            if (build == WeightBuild.Replay)
            {
                return;   // a targeted LoRA change rebuilds chosen buffers into it (GpuEngine.Patch.cs)
            }
            StartProbing(weights);
            if (TakesVisitPath(plan))
            {
                // The visit path (GpuEngine.Visits.cs): its own layers, scratch and sequences.
                _vocab = plan.Output!.VocabSize;
                _resWidth = plan.ResidualWidth;   // what a residual tap copies
                _layers = [];
                _embed = _head = null!;   // the visit path's own (VisitDevice)
                _pendingStacks = shard is null ? new() : null;   // latent experts are placed last
                BuildVisitDevice(plan, weights);
                FinishDeferredReads();
                _recordingWeights = false;
                CapDenseCache();
                StopProbing(weights);
                if (build != WeightBuild.Serving)
                {
                    EndAdopt();
                    return;
                }
                Check(Native.amqe_host_alloc(out _hostLogits, (nuint)((long)MaxBatch * _vocab * 4)), "host alloc");   // a row a sequence of a batch step
                if (_visits?.Walk is not null)
                {
                    _chunkRows = WalkChunkRows = plan.PromptChunkRows ?? LocalMoeRows();
                }
                _main = NewSequence();
                CapDenseCache();
                ReportDeviceMemory();
                return;
            }
            bool worker = shard is { IsCoordinator: false };
            if (shard is null)
            {
                _pendingStacks = new();   // expert stacks are placed once every other weight is built
            }
            _streams = worker ? 1 : plan.ResidualStreams;
            _resWidth = _streams * _hidden;
            if (plan.FinalMixer is not null && shard?.Plan.Head is not null)
            {
                throw new UnsupportedOperatorException("tensor parallelism: a divided head beside a multi-stream gated residual");
            }
            if (shard?.Plan.Head is not null)
            {
                // The head (and a tied table) divided by vocabulary (GpuEngine.Vocabulary.cs).
                (_vocab, _embed, _head, _hasEmbedScale, _embedScale) = VocabularyTables(shard, plan, weights);
                if (!worker || plan.Output is not null)   // a worker holding rows of the head norms them as the coordinator would
                {
                    (_finalNormW, _finalNormB, _finalNormOff, _finalNormEps, _finalNormKind) = Norm(weights, plan.RequireFinalNorm("the GPU engine"));
                }
            }
            else if (worker)
            {
                // A worker holds no embedding, head or final norm: the coordinator does.
                _vocab = shard!.Full.Output!.VocabSize;
                _embed = _head = null!;
            }
            else
            {
                var embedOp = plan.Embedding!;
                _vocab = plan.Output!.VocabSize;
                _embed = Matrix(weights, embedOp.Table, embedOp.VocabSize, embedOp.HiddenSize);
                _hasEmbedScale = embedOp.Scale is not null;
                _embedScale = (float)(embedOp.Scale ?? 1.0);
                BindEmbedNorm(weights, embedOp);
                _head = HeadMatrix(weights, plan.Output.Projection, plan.Output.StoredRows, plan.Output.HiddenSize, linear: true,
                    tied: plan.Output.ReusesEmbedding);
                if (plan.FinalMixer is { } fm)
                {
                    _finalMixer = UploadHyper(weights, fm);
                }
                else
                {
                    (_finalNormW, _finalNormB, _finalNormOff, _finalNormEps, _finalNormKind) = Norm(weights, plan.RequireFinalNorm("the GPU engine"));
                }
            }

            _layers = new LayerDevice[plan.Layers.Count];
            _projWidth = _hidden;
            for (int i = 0; i < plan.Layers.Count; i++)
            {
                _layers[i] = UploadLayer(weights, plan.Layers[i]);
                if (shard is not null)
                {
                    ShardUploadLayer(weights, shard, i, _layers[i]);
                }
            }
            // A distributed model's drafter runs whole on its coordinator, shaped by the full plan
            // (GpuEngine.Speculation.cs); its workers load none.
            if (shard is null)
            {
                // A block drafter, when the container has one, drafts instead of any other
                // (AMQL_BLOCK_DRAFTER=0 keeps to the others).
                bool drafting = Environment.GetEnvironmentVariable("AMQL_MTP") is not "0" && plan.DrafterChoice is not "none";
                _block = drafting && plan.DrafterChoice is not "mtp" && Environment.GetEnvironmentVariable("AMQL_BLOCK_DRAFTER") is not "0" && _visits is null
                    ? BlockDrafterDevice.TryUpload(this, weights, plan.BlockDrafter) : null;
                _mtp = drafting && _block is null ? MtpDevice.TryUpload(this, weights, plan) : null;
                if (drafting && _block is null)
                {
                    _drafter = DrafterDevice.TryUpload(this, weights, plan.Drafter);
                }
            }
            else if (shard.IsCoordinator && Environment.GetEnvironmentVariable("AMQL_MTP") is not "0" && shard.Full.DrafterChoice is not "none")
            {
                _mtp = MtpDevice.TryUpload(this, weights, shard.Full);
                if (DrafterReadsHere(shard, shard.Full.Drafter))
                {
                    _drafter = DrafterDevice.TryUpload(this, weights, shard.Full.Drafter);
                }
            }
            BuildFourBitReads(weights);   // GpuEngine.FourBitReads.cs
            if (build == WeightBuild.Serving)
            {
                ChooseKvFormat();
                if (_mtp?.Layer is { } mtpLayer)
                {
                    _projWidth = Math.Max(_projWidth, mtpLayer.Qkv?.Rows ?? 0);
                    _projWidth = Math.Max(_projWidth, mtpLayer.Up?.Rows ?? 0);   // a routed FFN has none: its experts use the routed scratch
                }
                if (shard is null && previous is null)
                {
                    PlanServingRoom();   // GpuEngine.Headroom.cs
                }
            }
            PlaceExpertStacks();
            FinishDeferredReads();
            PlaceNgramTables();
            _parentWeights = null;
            _changedWeights = null;
            _recordingWeights = false;
            CapDenseCache();
            StopProbing(weights);
            if (build != WeightBuild.Serving)
            {
                EndAdopt();
                return;
            }
            if (long.TryParse(Environment.GetEnvironmentVariable("AMQL_ATTENTION_SCRATCH_MB"), out long scratch) && scratch > 0)
            {
                SetAttentionSegments(0, 0, scratch << 20);
            }
            // Every node of a distributed model chunks a prompt alike: from the whole model.
            if (shard is not null)
            {
                _chunkRows = ChunkRowsFor(shard.Full);
            }
            else
            {
                _chunkRows = LocalChunkRows();
            }
            if (shard is null && Environment.GetEnvironmentVariable("AMQL_PROMPT_AUTOTUNE")?.Trim().ToLowerInvariant() is not ("0" or "off" or "false"))
            {
                _promptTuner = new PromptChunkTuner(_chunkRows);
            }
            if (plan.ReadsWhole)
            {
                _chunkRows = WholeRowsFor(shard is not null);   // GpuEngine.Whole.cs
            }
            long rows = _chunkRows;
            var scratchOf = new PromptScratch(Widths(), rows);   // DeviceNeeds.cs: what placement kept room for
            _tokens = Alloc(scratchOf.Tokens);
            _x = Alloc(scratchOf.Residual);
            _hn = Alloc(scratchOf.Hidden);
            _proj = Alloc(scratchOf.Projection);
            _q = Alloc(scratchOf.Query);
            _gate = Alloc(scratchOf.Gate);
            _ctx = Alloc(scratchOf.Context);
            _conv = Alloc(scratchOf.Conv);
            _gdn = Alloc(scratchOf.Value);
            _qk = Alloc(scratchOf.QueryKey);
            _gb = Alloc(scratchOf.HeadGates);
            _ffn = Alloc(scratchOf.Ffn);
            _branch = Alloc(scratchOf.Hidden);
            _branch2 = Alloc(scratchOf.Hidden);
            _raw = Alloc(scratchOf.Projection);
            if (_streams > 1)
            {
                _hyNormed = Alloc(scratchOf.Residual);
                _hyGates = Alloc(scratchOf.Residual);
                _hyGatesFloats = (long)rows * _resWidth;
                _hyMix = Alloc(scratchOf.StreamMix);
                _hyInj = Alloc(scratchOf.StreamInject);
            }
            if (_ngHeads > 0)
            {
                _ngIds = Alloc(scratchOf.NgramIds);
                _ngEmbed = Alloc(scratchOf.NgramEmbed);
                _ngKey = Alloc(scratchOf.Residual);
                _ngValue = Alloc(scratchOf.Hidden);
                _ngGated = Alloc(scratchOf.Residual);
                _ngConvIn = Alloc(scratchOf.Residual);
                _ngTable = Alloc((long)_layers.Length * NgTableKinds * MaxBatch * 8);
            }
            if (_moePairs > 0)
            {
                _pairRoom = (long)rows * _moePairs;   // GpuEngine.ExpertLimits.cs
                _routeIdx = Alloc(scratchOf.Route);
                _routeW = Alloc(scratchOf.Route);
                _moeOrder = Alloc(scratchOf.Route);
                _moeGroups = Alloc(scratchOf.RouteGroups);
                _moeGlu = Alloc(scratchOf.ExpertGlu);
                _moeSlots = Alloc(scratchOf.ExpertSlots);
                _moeIn = Alloc(scratchOf.Hidden);
            }
            long logitRows = worker ? plan.Output?.VocabSize ?? 0 : _vocab;   // a worker: its rows of a divided head, if any
            // A batched verify scores every row of every sequence's drafts: up to MaxBatch
            // sequences of MaxDrafts+1 rows each (GpuEngine.VerifyMany). Without a drafter,
            // a pass scores at most MaxBatch rows (a batch step, or a shared prefill's last rows).
            long logitCap = HasDrafter ? (long)MaxBatch * (MaxDrafts + 1) : MaxBatch;
            _logits = Alloc(logitCap * logitRows * 4);
            _batchTable = Alloc((long)_layers.Length * TableKinds * MaxBatch * 8);
            AllocIndexScratch(rows);   // a layer with a block-sparse indexer only (GpuEngine.Indexed.cs)
            Check(Native.amqe_host_alloc(out _hostToken, MaxBatch * 4), "host alloc");
            Check(Native.amqe_host_alloc(out _hostLogits, (nuint)Math.Max(16, logitCap * logitRows * 4)), "host alloc");
            Check(Native.amqe_host_alloc(out _hostPrefillLogits, (nuint)Math.Max(16, logitRows * 4)), "host alloc");
            if (shard is not null)
            {
                _tpScratch = Alloc(rows * _hidden * 4);
                ShardSettle(shard);
                VocabularySettle(shard, weights);
            }
            _block?.Allocate(this, (int)rows);
            if (HasDrafter)
            {
                _hfin = Alloc(rows * MtpWidth * 4L);
                // One-stream form: [embedding ; hidden] rows. Streams: the normed embeddings, the
                // normed streams and the embeddings' projection.
                _cat = Alloc(_mtp is null ? 16 : _mtp.Streams ? rows * (MtpWidth + 2L * _hidden) * 4 : rows * 2L * _hidden * 4);
                _mtpH = Alloc(MtpWidth * 4);
                if (_mtp is { Streams: true })
                {
                    _mtpRead = Alloc(_hidden * 4);
                    _mtpOnes = Alloc(rows * (long)_streams * 4);
                    Upload(_mtpOnes, Enumerable.Repeat(1f, (int)(rows * _streams)).ToArray());
                }
                _mtpLogits = Alloc((long)_vocab * 4);
                _mtpTok = Alloc((MaxDrafts + 1) * 4);
                // The drafts, then the drafter's share of its softmax on each; on the host, the token drafted from too.
                _drafts = Alloc(2 * MaxDrafts * 4);
                Check(Native.amqe_host_alloc(out _hostDrafts, DraftTokenAt + 4), "host alloc");
                RowInvariant = true;
                DraftVocab = _drafter is not null && Environment.GetEnvironmentVariable("AMQL_MTP_VOCAB") is null ? _vocab : _draftVocab;
            }
            _main = NewSequence();
            CapDenseCache();   // again, now the scratch and the first sequence are on the device
            ReportDeviceMemory();
        }
        catch
        {
            StopProbing(weights);
            Dispose();
            throw;
        }
    }

    // Scratch widths, the widest any uploaded layer needs.
    private int _projWidth, _qWidth = 1, _ctxWidth = 1, _convWidth = 1, _gdnWidth = 1, _ffnWidth = 1, _keyWidth = 1, _vHeads = 1;

    private LayerDevice UploadLayer(WeightLoader weights, LayerPlan lp)
    {
        int projWidth = _projWidth, qWidth = _qWidth, ctxWidth = _ctxWidth, convWidth = _convWidth, gdnWidth = _gdnWidth,
            ffnWidth = _ffnWidth, keyWidth = _keyWidth, vHeads = _vHeads;
        {
            {
                var ld = new LayerDevice { Plan = lp };
                ld.PreAttn = lp.PreAttentionNorm is { } n1 ? Norm(weights, n1) : null;
                ld.PostAttn = lp.PostAttentionNorm is { } n2 ? Norm(weights, n2) : null;
                ld.PreFfn = lp.PreFfnNorm is { } n3 ? Norm(weights, n3) : null;
                ld.PostFfn = lp.PostFfnNorm is { } n4 ? Norm(weights, n4) : null;
                ld.MixerHc = lp.MixerHyperConnection is { } mh ? UploadHyper(weights, mh) : null;
                ld.FfnHc = lp.FfnHyperConnection is { } fh ? UploadHyper(weights, fh) : null;
                ld.Ngram = lp.Ngram is { } ng ? UploadNgram(weights, ng) : null;

                if (lp.Attention is { } attn)
                {
                    ld.Qkv = Concat(weights, _hidden,
                        (attn.QProj, attn.QProjWidth), (attn.KProj, attn.KvDim), (attn.VProj, attn.KvDim));
                    ld.QkvBias = ConcatBias(weights,
                        (attn.QBias, attn.QProjWidth), (attn.KBias, attn.KvDim), (attn.VBias, attn.KvDim));
                    ld.O = Matrix(weights, attn.OProj, _hidden, attn.QDim, project: true);
                    ld.OBias = OptionalVector(weights, attn.OBias, _hidden);
                    if (attn.QNorm is { } qn)
                    {
                        ld.QNormW = Vector(weights, qn.Weight, qn.Width);
                        ld.QNormOff = qn.WeightOffset;
                        ld.QNormEps = (float)qn.Eps;
                        ld.QNormRow = qn.Width != attn.HeadDim;
                    }
                    if (attn.KNorm is { } kn)
                    {
                        ld.KNormW = Vector(weights, kn.Weight, kn.Width);
                        ld.KNormOff = kn.WeightOffset;
                        ld.KNormEps = (float)kn.Eps;
                        ld.KNormRow = kn.Width != attn.HeadDim;
                    }
                    if (attn.QNorm is null && attn.ParameterFreeQkNorm.Q)
                    {
                        ld.QNormW = UnitVector(attn.HeadDim);   // the weightless norm, as the weighted kernel's
                        ld.QNormEps = (float)attn.ParameterFreeQkNormEps;
                    }
                    if (attn.KNorm is null && attn.ParameterFreeQkNorm.K)
                    {
                        ld.KNormW = UnitVector(attn.HeadDim);
                        ld.KNormEps = (float)attn.ParameterFreeQkNormEps;
                    }
                    if (attn.ParameterFreeQkNorm.V)
                    {
                        ld.VNormEps = (float)attn.ParameterFreeQkNormEps;
                    }
                    if (attn.Window is { } window)
                    {
                        _window = Math.Max(_window, (int)window);
                    }
                    var rope = RopeFor(attn);
                    if (rope is { } r)
                    {
                        ld.InvFreq = UploadFloats(r.InvFreq.Select(f => (float)f).ToArray());
                        ld.RopePairs = r.InvFreq.Length;
                        ld.RopeScale = r.Scale;
                        if (attn.Position switch { PositionRope pr => pr.Mrope, PositionPartialRope pp => pp.Mrope, _ => null } is { } axes)
                        {
                            _ropePairAxis ??= Enumerable.Range(0, ld.RopePairs).Select(pair => (sbyte)axes.StreamOf(pair)).ToArray();
                        }
                        ld.InvFreqLong = ld.InvFreq;
                        if (ExtensionOf(attn) is { } beyond && RopeFor(attn, extended: true) is { } longer)
                        {
                            ld.InvFreqLong = UploadFloats(longer.InvFreq.Select(f => (float)f).ToArray());
                            RopeExtendsBeyond = Math.Min(RopeExtendsBeyond ?? long.MaxValue, beyond);
                        }
                    }
                    projWidth = Math.Max(projWidth, ld.Qkv.Rows);
                    qWidth = Math.Max(qWidth, attn.QDim);
                    _maxHeads = Math.Max(_maxHeads, attn.NumQHeads);
                    _maxHeadDim = Math.Max(_maxHeadDim, attn.HeadDim);
                    ctxWidth = Math.Max(ctxWidth, attn.QDim);
                    if (attn.Indexer is { } indexer && UploadsIndexerWith(lp))
                    {
                        ld.Index = UploadIndexer(weights, indexer);
                    }
                }
                else if (lp.LinearAttention is { } lin)
                {
                    ld.In = Concat(weights, _hidden,
                        (lin.InProjQkv, lin.ConvDim), (lin.InProjZ, lin.ValueDim),
                        (lin.InProjB, lin.NumVHeads), (lin.InProjA, lin.NumVHeads));
                    ld.ConvW = Vector(weights, lin.Conv1d, lin.ConvDim * lin.ConvKernel);
                    ld.ALog = Vector(weights, lin.ALog, lin.NumVHeads);
                    ld.DtBias = Vector(weights, lin.DtBias, lin.NumVHeads);
                    ld.GdnNormW = Vector(weights, lin.NormWeight, lin.HeadVDim);
                    ld.Out = Matrix(weights, lin.OutProj, _hidden, lin.ValueDim, project: true);
                    ld.StateBytes = (long)lin.NumVHeads * lin.HeadKDim * lin.HeadVDim * 4;
                    ld.ConvHistoryBytes = (long)lin.ConvDim * (lin.ConvKernel - 1) * 4;
                    projWidth = Math.Max(projWidth, ld.In.Rows);
                    convWidth = Math.Max(convWidth, lin.ConvDim);
                    gdnWidth = Math.Max(gdnWidth, lin.ValueDim);
                    keyWidth = Math.Max(keyWidth, lin.KeyDim);
                    vHeads = Math.Max(vHeads, lin.NumVHeads);
                }

                if (lp.OutputScale is { } outputScale)
                {
                    ld.OutScale = weights.Vector(outputScale, 1)[0];
                }
                if (lp.Ffn?.Routed is { } routed)
                {
                    ld.Moe = UploadExperts(weights, routed);
                    _moePairs = Math.Max(_moePairs, routed.TopK);
                    _moeInter = Math.Max(_moeInter, routed.ExpertIntermediateSize);
                    _moeExperts = Math.Max(_moeExperts, routed.NumExperts);
                    ffnWidth = Math.Max(ffnWidth, routed.SharedExpert?.IntermediateSize ?? 0);
                }
                if ((lp.Ffn?.Dense ?? lp.Ffn?.Routed?.Hybrid?.Dense) is { } dense)
                {
                    if (dense.IsGated)
                    {
                        ld.Up = Concat(weights, _hidden, (dense.Gate!, dense.IntermediateSize), (dense.Up, dense.IntermediateSize));
                        ld.UpBias = ConcatBias(weights, (dense.GateBias, dense.IntermediateSize), (dense.UpBias, dense.IntermediateSize));
                    }
                    else
                    {
                        ld.Up = Matrix(weights, dense.Up, dense.IntermediateSize, _hidden, project: true);
                        ld.UpBias = OptionalVector(weights, dense.UpBias, dense.IntermediateSize);
                    }
                    ld.Down = Matrix(weights, dense.Down, _hidden, dense.IntermediateSize, project: true);
                    ld.DownBias = OptionalVector(weights, dense.DownBias, _hidden);
                    ld.Act = dense.Activation switch
                    {
                        Activation.Silu => 1,
                        Activation.Gelu or Activation.GeluTanh => 2,
                        Activation.Relu => 3,
                        _ => throw new UnsupportedOperatorException($"activation {dense.Activation}"),
                    };
                    projWidth = Math.Max(projWidth, ld.Up.Rows);
                    ffnWidth = Math.Max(ffnWidth, dense.IntermediateSize);
                }
                (_projWidth, _qWidth, _ctxWidth, _convWidth, _gdnWidth, _ffnWidth, _keyWidth, _vHeads) =
                    (projWidth, qWidth, ctxWidth, convWidth, gdnWidth, ffnWidth, keyWidth, vHeads);
                return ld;
            }
        }
    }

    private MoeDevice UploadExperts(WeightLoader weights, RoutedFfnOp op)
    {
        string stack = op.Router.ObjectId;
        OperandRef Expert(string prefix, int e, string stem) => new(stack, $"{prefix}{e}.{stem}");
        var gateUp = new List<(OperandRef, int)>(2 * op.NumExperts);
        var down = new List<(OperandRef, int)>(op.NumExperts);
        for (int e = op.FirstExpert; e < op.FirstExpert + op.NumExperts; e++)
        {
            gateUp.Add((Expert(op.ExpertGatePrefix, e, op.ExpertGateStem), op.ExpertIntermediateSize));
            gateUp.Add((Expert(op.ExpertUpPrefix, e, op.ExpertUpStem), op.ExpertIntermediateSize));
            down.Add((Expert(op.ExpertDownPrefix, e, op.ExpertDownStem), op.HiddenSize));
        }
        MoeDevice? made = null;
        made = new MoeDevice
        {
            Op = op,
            // A tensor-parallel holder's share has no router: the coordinator routes (GpuEngine.Shard.cs).
            Router = op.StackOnly ? new DeviceMatrix { Ptr = IntPtr.Zero, Type = 0, Rows = 0, Cols = op.HiddenSize }
                : Matrix(weights, op.Router, op.NumExperts, op.HiddenSize),
            RouterScale = OptionalVector(weights, op.RouterScale, op.HiddenSize),
            ExpertScale = OptionalVector(weights, op.ExpertScale, op.NumExperts),
            // The stacks come last when they may be placed in host memory (GpuEngine.HostExperts.cs);
            // the router, its scales and the shared expert stay on the device.
            GateUp = ExpertStack(() => made!, true, weights, op.HiddenSize, gateUp),
            Down = ExpertStack(() => made!, false, weights, op.ExpertIntermediateSize, down),
            Act = ActivationCode(op.Activation),
            DenseOut = op.Hybrid?.DenseOut is { } n1 ? Norm(weights, n1) : null,
            RoutedIn = op.Hybrid?.RoutedIn is { } n2 ? Norm(weights, n2) : null,
            RoutedOut = op.Hybrid?.RoutedOut is { } n3 ? Norm(weights, n3) : null,
            SharedGateUp = op.SharedExpert is not { } se ? null
                : se.IsGated ? Concat(weights, se.HiddenSize, (se.Gate!, se.IntermediateSize), (se.Up, se.IntermediateSize))
                : Matrix(weights, se.Up, se.IntermediateSize, se.HiddenSize, project: true),
            SharedUpBias = op.SharedExpert is not { } se2 ? IntPtr.Zero
                : se2.IsGated ? ConcatBias(weights, (se2.GateBias, se2.IntermediateSize), (se2.UpBias, se2.IntermediateSize))
                : OptionalVector(weights, se2.UpBias, se2.IntermediateSize),
            SharedDown = op.SharedExpert is not { } se3 ? null : Matrix(weights, se3.Down, se3.HiddenSize, se3.IntermediateSize, project: true),
            SharedDownBias = op.SharedExpert is not { } se4 ? IntPtr.Zero : OptionalVector(weights, se4.DownBias, se4.HiddenSize),
            SharedGateW = OptionalVector(weights, op.SharedExpertGate, op.HiddenSize),
            SharedAct = op.SharedExpert is { } se5 ? ActivationCode(se5.Activation) : 0,
            SharedGated = op.SharedExpert?.IsGated ?? false,
        };
        return made;
    }

    private static int ActivationCode(Activation activation) => activation switch
    {
        Activation.Silu => 1,
        Activation.Gelu or Activation.GeluTanh => 2,
        Activation.Relu => 3,
        _ => throw new UnsupportedOperatorException($"activation {activation}"),
    };

    /// <summary>Many small matrices as one, rows end to end (a layer's experts):
    /// what <see cref="Concat"/> gives, uploaded a part at a time so the host never
    /// holds the whole. Parts that are not all 4-bit in one format go the other way.</summary>
    private DeviceMatrix Stack(WeightLoader weights, int cols, IReadOnlyList<(OperandRef Operand, int Rows)> parts)
    {
        int before = _scopes.Count;
        DeviceMatrix matrix;
        _inExpertStack = true;
        try { matrix = Leaf(weights, parts.Select(p => p.Operand), (e, w) => e.BuildStack(w, cols, parts)); }
        finally { _inExpertStack = false; }
        if (_scopes.Count == before + 1) _scopes[before].ExpertRows = parts;
        return RememberRows(matrix, parts);
    }

    private DeviceMatrix BuildStack(WeightLoader weights, int cols, IReadOnlyList<(OperandRef Operand, int Rows)> parts)
    {
        if (DirectRawFp4(weights, cols, parts) is { } layouts)
        {
            return ReadRawFp4(weights, cols, parts, layouts, alwaysRowScale: true);
        }
        var first = Fp4Of(weights, parts[0].Operand, parts[0].Rows, cols, project: true);
        if (first is null)
        {
            return Concat(weights, cols, stored8: false, parts.ToArray());   // the expert kernels take no MXFP8 here
        }
        int rows = parts.Sum(p => p.Rows);
        int block = first.Type == NVFP4 ? 16 : 32;
        var matrix = new DeviceMatrix
        {
            Ptr = Alloc((long)rows * cols / 2),
            Scales = Alloc((long)rows * cols / block),
            RowScale = Alloc(rows * 4L),
            Type = first.Type,
            Rows = rows,
            Cols = cols,
        };
        long at = 0;
        for (int i = 0; i < parts.Count; i++)
        {
            var source = i == 0 ? first : Fp4Of(weights, parts[i].Operand, parts[i].Rows, cols, project: true);
            if (source is null || source.Type != first.Type)
            {
                throw new ContainerException($"'{parts[i].Operand.TensorName}' is not 4-bit in the form of the experts beside it");
            }
            Upload(matrix.Ptr + (nint)(at * cols / 2), source.Packed);
            Upload(matrix.Scales + (nint)(at * cols / block), source.Scales);
            Upload(matrix.RowScale + (nint)(at * 4), source.RowScale);
            at += parts[i].Rows;
        }
        Fp4Matrices += parts.Count;
        Fp4Bytes += (long)rows * cols / 2 + (long)rows * cols / block + rows * 4L;
        return matrix;
    }

    /// <summary>The engine for this plan, or null with the reason it cannot
    /// run it. Building uploads every weight.</summary>
    public static GpuEngine? TryCreate(ComponentOpPlan plan, WeightLoader weights, out string? reason) =>
        TryCreate(plan, weights, out reason, null);

    internal static GpuEngine? TryCreate(ComponentOpPlan plan, WeightLoader weights, out string? reason, GpuEngine? previous)
    {
        reason = Unsupported(plan);
        if (reason is not null)
        {
            return null;
        }
        try
        {
            long started = System.Diagnostics.Stopwatch.GetTimestamp();
            bool timed = Timing || Environment.GetEnvironmentVariable("AMQL_LOAD_TIMING") is "1";
            double since = timed ? (DateTime.Now - System.Diagnostics.Process.GetCurrentProcess().StartTime).TotalSeconds : 0;
            var engine = new GpuEngine(plan, weights, null, WeightBuild.Serving, null, previous);
            foreach (var placed in engine.NgramPlacements)
            {
                Console.Error.WriteLine($"gpu: n-gram table in {placed}");
            }
            if (timed)
            {
                Console.Error.WriteLine($"gpu-load: weights on the device in {System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalSeconds:F2} s" +
                    $" ({engine.DirectBytes / 1e9:F2} GB read straight to the device, {engine.DirectWaitSeconds:F2} s waiting on reads, {SegmentIo.Describe()}, {SegmentIo.MapsOpened} segments mapped; began {since:F2} s after process start)");
            }
            return engine;
        }
        catch (Exception ex) when (ex is InvalidOperationException or DllNotFoundException or EntryPointNotFoundException)
        {
            reason = ex.Message;
            return null;
        }
    }

    /// <summary>Why the engine cannot run this plan, or null when it can.</summary>
    public static string? Unsupported(ComponentOpPlan plan)
    {
        if (TakesVisitPath(plan))
        {
            return VisitUnsupported(plan);
        }
        if (plan.LoopRun is not null)
        {
            return "a loop adapter written out over the layers (the engine takes the adapter itself)";
        }
        if (plan.Diffusion is not null)
        {
            return "masked diffusion";
        }
        if (plan.FinalMixer is not null && HyperRefusal(plan) is { } hyper)
        {
            return hyper;
        }
        // Ops the device engine has no kernels for: the managed runtime runs them.
        if (plan.Layers.Any(l => l.LinearAttention is { DeltaSteps: > 1 } or { GateBeforeNorm: true }))
        {
            return "linear attention with several delta steps per token or a gate before its norm outside a multi-stream residual";
        }
        if (plan.Layers.Any(l => l.Attention?.TokenIndexer is not null))
        {
            return "a token top-k attention indexer outside a multi-stream residual";
        }
        if (plan.Layers.Any(l => l.Ffn?.Dense is { Activation: Activation.ClampedReluSquared }))
        {
            return "a clamped squared-ReLU FFN outside a multi-stream residual";
        }
        // The visit path's ops (above) run only there.
        foreach (var layer in plan.Layers)
        {
            if (layer.Attention is { Indexer: { } indexer } indexed && IndexRefusal(indexed, indexer) is { } why)
            {
                return why;
            }
        }
        if (plan.Embedding is not { } embed || plan.Output is null)
        {
            return "no embedding or output head";
        }
        if (EmbedNormRefusal(embed) is { } embedNormRefusal)   // GpuEngine.EmbedNorm.cs
        {
            return embedNormRefusal;
        }
        if (plan.Output.HiddenSize != plan.HiddenSize || embed.HiddenSize != plan.HiddenSize)
        {
            return "head width differs from the residual";
        }
        foreach (var layer in plan.Layers)
        {
            if (layer.Conv is not null)
            {
                return "short-conv layer";
            }
            if (layer.Ffn?.Routed is { } experts)
            {
                if (experts.SharedExpert is not null && experts.Hybrid is not null)
                {
                    return "a shared expert beside a dense FFN";
                }
                if (experts.TopK > 64 || experts.NumExperts > 2048 || experts.HiddenSize + experts.NumExperts > 11 * 1024)
                {
                    return "routed experts beyond the router kernel";
                }
                if (experts.Hybrid is { } hybrid && (layer.ParallelResidual || (hybrid.Dense.IsGated && hybrid.Dense.Activation == Activation.Relu)))
                {
                    return "experts beside a dense FFN in this form";
                }
                if (layer.ParallelResidual)
                {
                    return "routed experts in a parallel block";
                }
            }
            if (layer.Attention is { } attn)
            {
                if ((!attn.Causal && (attn.Window is not null || attn.Indexer is not null)) || attn.VFromK || attn.HeadGate is not null ||
                    // Run per head with a weight of ones; over the whole projection, or beside a learned weight, it is not.
                    ((attn.ParameterFreeQkNorm.Q || attn.ParameterFreeQkNorm.K) &&
                     (attn.QkNormScope != QkNormScope.PerHead || attn.QNorm is not null || attn.KNorm is not null)))
                {
                    return "attention variant";
                }
                if (attn.HeadDim is < 2 or (> 256 and not 512) || attn.NumQHeads % attn.NumKvHeads != 0)
                {
                    return $"attention head dim {attn.HeadDim}";
                }
                if ((attn.QNorm is { } qn && qn.Width != attn.HeadDim && (qn.Width != attn.QDim || attn.OutputGate)) ||
                    (attn.KNorm is { } kn && kn.Width != attn.HeadDim && kn.Width != attn.KvDim))
                {
                    return "QK norm width";
                }
                if ((attn.QNorm is { Kind: not NormType.RmsNorm }) || (attn.KNorm is { Kind: not NormType.RmsNorm }))
                {
                    return "QK LayerNorm";
                }
                if (attn.Window is > int.MaxValue)
                {
                    return "window";
                }
                try
                {
                    RopeFor(attn);
                }
                catch (UnsupportedOperatorException ex)
                {
                    return ex.Message;
                }
            }
            else if (layer.LinearAttention is { } lin)
            {
                if (LinearGeometryRefusal(lin.NumKHeads, lin.HeadKDim, lin.NumVHeads, lin.HeadVDim, lin.ConvKernel) is not null)
                {
                    return "linear-attention geometry";
                }
            }
            else
            {
                return "layer without a token mixer";
            }
            if (layer.Ffn?.Dense is { } dense && dense.IsGated && dense.Activation == Activation.Relu)
            {
                return "gated ReLU";
            }
        }
        return null;
    }

    /// <summary>Why the engine's gated-delta kernels cannot take this layout, or null: key heads of 64 or 128, value
    /// heads a multiple of 32 up to 256, value heads a multiple of key heads, a conv of 1 to 9 taps.</summary>
    public static string? LinearGeometryRefusal(int keyHeads, int keyHeadDim, int valueHeads, int valueHeadDim, int convKernel)
    {
        if (keyHeadDim is not (64 or 128)) return $"key head dim {keyHeadDim} (the engine takes 64 or 128)";
        if (valueHeadDim % 32 != 0 || valueHeadDim > 256) return $"value head dim {valueHeadDim} (the engine takes a multiple of 32 up to 256)";
        if (keyHeads < 1 || valueHeads % keyHeads != 0) return $"{valueHeads} value heads over {keyHeads} key heads";
        if (convKernel is < 1 or > 9) return $"a {convKernel}-tap conv (the engine takes 1 to 9)";
        return null;
    }

    private static long? ExtensionOf(AttentionOp attn) => attn.Position switch
    {
        PositionRope r => r.Scaling?.EngageBeyond,
        PositionPartialRope p => p.Scaling?.EngageBeyond,
        _ => null,
    };

    /// <summary>The length past which a sequence runs at the model's extended
    /// rotary frequencies (see <see cref="ContextExtension"/>), or null when
    /// every sequence rotates alike. Which it is is settled while the sequence
    /// is empty, from the length <see cref="Reserve"/> or the first prefill
    /// gives it, and holds until it is reset: keys are stored rotated.</summary>
    public long? RopeExtendsBeyond { get; private set; }

    /// <summary>Whether a sequence to reach <paramref name="positions"/> runs extended.</summary>
    public bool Extends(long positions) => RopeExtendsBeyond is { } beyond && positions > beyond;

    private void ChooseRope(GpuSequence seq, long positions)
    {
        if (seq.Position != 0 || seq.RopeChosen)
        {
            return;
        }
        seq.RopeChosen = true;
        bool extended = Extends(positions);
        if (seq.Extended != extended)
        {
            seq.Extended = extended;
            if ((_graphFor is not null && _graphFor.Contains(seq)) || PassesHold(seq))
            {
                _graphReady = false;   // a captured graph holds the frequencies' address
            }
        }
    }

    private static IntPtr InvFreq(LayerDevice l, GpuSequence seq) => seq.Extended ? l.InvFreqLong : l.InvFreq;

    /// <summary>Rotary tables for a layer: the inverse frequencies and the
    /// cos/sin multiplier, or null for a NoPE layer. Length-dependent scaling
    /// (dynamic, longrope) would need the tables rebuilt as the sequence grows,
    /// so it is refused.</summary>
    /// <param name="extended">The frequencies of a sequence past the length a
    /// context extension is for; without one, the same.</param>
    private static (double[] InvFreq, double Scale)? RopeFor(AttentionOp attn, bool extended = false) =>
        RopeFor(attn.Position, attn.HeadDim, attn.RopeInterleaved, extended);

    /// <summary><see cref="RopeFor(AttentionOp, bool)"/> for any head of <paramref name="headDim"/>
    /// under <paramref name="position"/> (a block-sparse indexer's, too).</summary>
    private static (double[] InvFreq, double Scale)? RopeFor(PositionPolicy position, int headDim, bool interleaved, bool extended = false)
    {
        if (position is PositionNone)
        {
            return null;
        }
        if (position is PositionZeroTailRope zeroTail && !interleaved)
        {
            // Pairs (i, i + d/2) over the whole head; the tail's frequency is zero,
            // which rotates it by nothing.
            var tail = new double[headDim / 2];
            for (int i = 0; i < zeroTail.RotatedPairs(headDim); i++)
            {
                tail[i] = 1.0 / Math.Pow(zeroTail.Theta, 2.0 * i / headDim);
            }
            return (tail, 1.0);
        }
        (double theta, int width, RopeScaling? scaling) = position switch
        {
            PositionRope r => (r.Theta, headDim, r.Scaling),
            PositionPartialRope p => (p.Theta, p.RotaryWidth(headDim), p.Scaling),
            _ => throw new UnsupportedOperatorException($"position policy {position.GetType().Name}"),
        };
        var shortSeq = RopeScaling.Frequencies(theta, width, scaling, 1);
        var longSeq = RopeScaling.Frequencies(theta, width, scaling, 1L << 22);
        if (scaling?.EngageBeyond is not null && scaling.Type is "ntk" or "linear" && shortSeq.AttentionScale == longSeq.AttentionScale)
        {
            return extended ? longSeq : shortSeq;   // which of the two is settled as a sequence starts
        }
        if (shortSeq.AttentionScale != longSeq.AttentionScale || !shortSeq.InvFreq.SequenceEqual(longSeq.InvFreq))
        {
            throw new UnsupportedOperatorException("length-dependent rope scaling");
        }
        return (shortSeq.InvFreq, shortSeq.AttentionScale);
    }

    // ── session ───────────────────────────────────────────────────────────

    /// <summary>A fresh sequence: position 0, zero recurrent state.</summary>
    public void Reset() => Reset(_main);

    /// <summary>A sequence of its own beside the others: its KV cache,
    /// recurrent state and position, over the engine's one copy of the weights.
    /// Release it when done.</summary>
    public GpuSequence NewSequence() => NewSequenceCore(1);

    private GpuSequence NewSequenceCore(int passes)
    {
        var limit = LimitOf(ExpertLimit.Requested);   // refused where the engine has none to give
        if (_visits is not null)
        {
            var depth = new GpuSequence(0) { Depth = NewDepthSequence(DepthStartRows) };
            _sequences.Add(depth);
            return depth;
        }
        var seq = new GpuSequence(SlotsFor(passes)) { Pos = Alloc(16), Passes = passes, ExpertLimit = limit };
        for (int i = 0; i < seq.Slots; i++)
        {
            if (Slot(i).StateBytes > 0)
            {
                seq.State[i] = Alloc(Slot(i).StateBytes);
                seq.Conv[i] = Slot(i).ConvHistoryBytes > 0 ? Alloc(Slot(i).ConvHistoryBytes) : IntPtr.Zero;
            }
            if (Slot(i).Ngram is { } ng)
            {
                seq.NgramTok[i] = Alloc(ng.TokBytes);
                seq.NgramConv[i] = Alloc(ng.ConvBytes);
            }
        }
        if (_window > 0)
        {
            seq.WinPos = Alloc(16);
        }
        if (_mtp is not null)
        {
            seq.MtpPos = Alloc(16);
        }
        if (HasDrafter)
        {
            seq.MtpPending = Alloc(MtpWidth * 4);
        }
        _sequences.Add(seq);
        if (_kvAllF16)
        {
            seq.ExactRows = AllRows;
            seq.ExactF16 = true;
        }
        EnsureKv(seq, 1024);
        Reset(seq);
        if (_shard is not null)
        {
            MirrorNew(seq);
        }
        return seq;
    }

    /// <summary>Frees a sequence's state.</summary>
    public void Release(GpuSequence seq)
    {
        if (_visits is not null)
        {
            if (!ReferenceEquals(seq, _main) && _sequences.Remove(seq) && seq.Depth is { } s)
            {
                ReleaseDepth(s);
                seq.Released = true;
            }
            return;
        }
        if (ReferenceEquals(seq, _main) || !_sequences.Remove(seq))
        {
            return;
        }
        Check(Native.amqe_sync(_engine), "release");
        if (seq.Packed is { } packed)
        {
            seq.Packed = null;
            Drop(packed);
        }
        if ((_graphFor is not null && _graphFor.Contains(seq)) || PassesHold(seq))
        {
            _graphReady = false;
        }
        foreach (var ptr in seq.K.Concat(seq.V).Concat(seq.State).Concat(seq.Conv).Concat(seq.MarkState ?? []).Concat(seq.MarkConv ?? [])
                     .Concat(seq.Earlier?.Buffers() ?? [])
                     .Concat((seq.Restarts ?? []).SelectMany(p => p.Buffers()))
                     .Concat(seq.SnapState ?? []).Concat(seq.SnapConv ?? [])
                     .Concat(seq.NgramTok).Concat(seq.NgramConv)
                     .Concat(seq.MarkNgramTok ?? []).Concat(seq.MarkNgramConv ?? [])
                     .Concat(seq.SnapNgramTok ?? []).Concat(seq.SnapNgramConv ?? [])
                     .Concat(seq.MarkWinK ?? []).Concat(seq.MarkWinV ?? [])
                     .Concat(seq.IxKeys ?? []).Concat(seq.IxBlocks ?? [])
                     .Concat([seq.Pos, seq.WinPos, seq.MtpK, seq.MtpV, seq.MtpPos, seq.MtpPending, seq.MarkMtpPending, seq.RopeAxes, seq.MtpIxKeys, seq.MtpIxBlocks]))
        {
            if (ptr != IntPtr.Zero)
            {
                Free(ptr);
            }
        }
        FreeBlockRing(seq);
        seq.Released = true;
        if (_shard is not null)
        {
            Mirror(TpCallKind.Release, seq);
        }
    }

    /// <summary>Starts a sequence again: position 0, zero recurrent state.</summary>
    public void Reset(GpuSequence seq)
    {
        if (_visits is not null)
        {
            // Every row and history is written before it is read; a recurrence's carried state starts from zero.
            Live(seq);
            seq.Position = 0;
            DepthForgetMarks(seq);
            ZeroBranchState(seq.Depth!);
            ResetWalk(seq.Depth!);   // GpuEngine.WindowMemory.cs
            return;
        }
        Live(seq);
        // Position 0, the sequence's exact rows kept (see SetExactRows).
        seq.RopeDelta = 0;
        seq.RopeImages = null;   // the offset is written again with the images' axes
        UploadPos(seq.Pos, 0, ExactSpec(seq));
        seq.WinBase = 0;
        seq.MarkWinRows = 0;
        seq.Earlier?.Forget();
        ForgetRestartsPast(seq, 0);
        UploadWinPos(seq, 0);
        if (seq.MtpPos != IntPtr.Zero)
        {
            UploadPos(seq.MtpPos, 0, ExactSpec(seq));
        }
        for (int i = 0; i < seq.Slots; i++)
        {
            if (seq.State[i] != IntPtr.Zero)
            {
                Check(Native.amqe_memset(_engine, seq.State[i], 0, (nuint)Slot(i).StateBytes), "reset");
                if (seq.Conv[i] != IntPtr.Zero)
                {
                    Check(Native.amqe_memset(_engine, seq.Conv[i], 0, (nuint)Slot(i).ConvHistoryBytes), "reset");
                }
            }
            if (seq.NgramTok[i] != IntPtr.Zero)
            {
                var ng = Slot(i).Ngram!;
                Check(Native.amqe_ngram_init(_engine, seq.NgramTok[i], ng.Eos, ng.N - 1, seq.NgramConv[i], (nuint)ng.ConvBytes), "reset ngram");
            }
        }
        Check(Native.amqe_sync(_engine), "reset");
        seq.Position = 0;
        if (seq.SparsePrefix != 0)
        {
            seq.SparsePrefix = 0;
            _graphReady = false;   // a captured pass holds its sequences' list widths
        }
        seq.RopeChosen = false;
        seq.MarkedAt = -1;
        seq.MtpValid = _mtp is not null || _block is not null;
        seq.BlockBase = 0;
        seq.VerifyRows = 0;
        if (_shard is not null)
        {
            Mirror(TpCallKind.Reset, seq);
        }
    }

    /// <summary>Saves the sequence's recurrent state at its present position,
    /// so a later prompt that starts with the same tokens can <see cref="Rewind"/>
    /// here instead of prefilling them again. The KV cache needs no copy: its
    /// entries before the mark stay as they are until the sequence passes the
    /// mark again. With <paramref name="keepEarlier"/> the mark the sequence had stays beside the new one
    /// (<see cref="GpuSequence.EarlierMarkedAt"/>), for the memory of one more recurrent state.</summary>
    public void Mark(GpuSequence seq, bool keepEarlier = false)
    {
        if (_visits is not null)
        {
            DepthMarkHere(seq, keepEarlier);   // GpuEngine.VisitBatch.cs
            return;
        }
        Live(seq);
        keepEarlier &= seq.MarkedAt > 0 && seq.MarkedAt < seq.Position;
        if (keepEarlier)
        {
            seq.SwapMarks();
        }
        else if (seq.EarlierMarkedAt >= seq.Position)
        {
            seq.Earlier!.Forget();
        }
        seq.MarkState ??= new IntPtr[seq.Slots];
        seq.MarkConv ??= new IntPtr[seq.Slots];
        for (int i = 0; i < seq.Slots; i++)
        {
            if (seq.State[i] == IntPtr.Zero)
            {
                continue;
            }
            if (seq.MarkState[i] == IntPtr.Zero)
            {
                seq.MarkState[i] = Alloc(Slot(i).StateBytes);
            }
            Check(Native.amqe_copy_async(_engine, seq.MarkState[i], seq.State[i], (nuint)Slot(i).StateBytes, 3), "mark");
            if (seq.Conv[i] != IntPtr.Zero)
            {
                if (seq.MarkConv[i] == IntPtr.Zero)
                {
                    seq.MarkConv[i] = Alloc(Slot(i).ConvHistoryBytes);
                }
                Check(Native.amqe_copy_async(_engine, seq.MarkConv[i], seq.Conv[i], (nuint)Slot(i).ConvHistoryBytes, 3), "mark");
            }
        }
        for (int i = 0; i < seq.Slots; i++)
        {
            if (seq.NgramTok[i] == IntPtr.Zero)
            {
                continue;
            }
            var ng = Slot(i).Ngram!;
            seq.MarkNgramTok ??= new IntPtr[seq.Slots];
            seq.MarkNgramConv ??= new IntPtr[seq.Slots];
            if (seq.MarkNgramTok[i] == IntPtr.Zero)
            {
                seq.MarkNgramTok[i] = Alloc(ng.TokBytes);
            }
            if (seq.MarkNgramConv[i] == IntPtr.Zero)
            {
                seq.MarkNgramConv[i] = Alloc(ng.ConvBytes);
            }
            Check(Native.amqe_copy_async(_engine, seq.MarkNgramTok[i], seq.NgramTok[i], (nuint)ng.TokBytes, 3), "mark");
            Check(Native.amqe_copy_async(_engine, seq.MarkNgramConv[i], seq.NgramConv[i], (nuint)ng.ConvBytes, 3), "mark");
        }
        if (_mtp is not null)
        {
            // The drafter's cache holds every pair before the mark; the hidden
            // state at the mark's last position waits for the token after it.
            if (seq.MarkMtpPending == IntPtr.Zero)
            {
                seq.MarkMtpPending = Alloc(MtpWidth * 4);
            }
            Check(Native.amqe_copy_async(_engine, seq.MarkMtpPending, seq.MtpPending, (nuint)(MtpWidth * 4), 3), "mark");
            seq.MarkMtpValid = seq.MtpValid;
        }
        else if (_block is not null)
        {
            CommitWaitingTaps(seq, seq.Position);
            seq.MarkMtpValid = seq.MtpValid;   // its caches hold the rows before the mark until they slide
        }
        Check(Native.amqe_sync(_engine), "mark");
        seq.MarkedAt = seq.Position;
        seq.MarkWinRows = 0;   // the windowed rows before it are in the cache until it slides
        if (_shard is not null)
        {
            Mirror(TpCallKind.Mark, seq, keepEarlier ? 1 : 0);
        }
    }

    /// <summary>Takes the sequence back to its <see cref="Mark"/>: the recurrent
    /// state saved there and its position, with the KV cache as it was. With <paramref name="earlier"/>, to
    /// the mark kept beside it (<see cref="Mark"/>), which becomes the sequence's one mark: the rows read next
    /// overwrite those the later one stands on. With <paramref name="keepLater"/> too both marks stay, for a
    /// sequence that is only to be <see cref="Fork"/>ed there and reads nothing before its next rewind.</summary>
    public void Rewind(GpuSequence seq, bool earlier = false, bool keepLater = false)
    {
        if (_visits is not null)
        {
            DepthRewind(seq, earlier, keepLater);   // GpuEngine.VisitBatch.cs
            return;
        }
        Live(seq);
        if (earlier)
        {
            if (seq.EarlierMarkedAt <= 0)
            {
                throw new InvalidOperationException("the sequence has no earlier mark");
            }
            seq.SwapMarks();
            if (!keepLater)
            {
                seq.Earlier!.Forget();
            }
        }
        if (seq.MarkedAt < 0 || seq.MarkState is null || seq.MarkConv is null)
        {
            throw new InvalidOperationException("the sequence has no mark");
        }
        for (int i = 0; i < seq.Slots; i++)
        {
            if (seq.State[i] == IntPtr.Zero)
            {
                continue;
            }
            Check(Native.amqe_copy_async(_engine, seq.State[i], seq.MarkState[i], (nuint)Slot(i).StateBytes, 3), "rewind");
            if (seq.Conv[i] != IntPtr.Zero)
            {
                Check(Native.amqe_copy_async(_engine, seq.Conv[i], seq.MarkConv[i], (nuint)Slot(i).ConvHistoryBytes, 3), "rewind");
            }
        }
        for (int i = 0; i < seq.Slots; i++)
        {
            if (seq.NgramTok[i] == IntPtr.Zero || seq.MarkNgramTok is null || seq.MarkNgramTok[i] == IntPtr.Zero)
            {
                continue;
            }
            var ng = Slot(i).Ngram!;
            Check(Native.amqe_copy_async(_engine, seq.NgramTok[i], seq.MarkNgramTok[i], (nuint)ng.TokBytes, 3), "rewind");
            Check(Native.amqe_copy_async(_engine, seq.NgramConv[i], seq.MarkNgramConv![i], (nuint)ng.ConvBytes, 3), "rewind");
        }
        if (_mtp is not null && seq.MarkMtpPending != IntPtr.Zero)
        {
            Check(Native.amqe_copy_async(_engine, seq.MtpPending, seq.MarkMtpPending, (nuint)(MtpWidth * 4), 3), "rewind");
            seq.MtpValid = seq.MarkMtpValid;
        }
        else if (_block is not null)
        {
            // Its caches still hold the rows before the mark, unless they have slid past it.
            seq.MtpValid = seq.MarkMtpValid && seq.BlockK is not null && seq.MarkedAt >= seq.BlockBase;
        }
        else
        {
            seq.MtpValid = false;   // its hidden state is the next prompt's to write
        }
        seq.VerifyRows = 0;
        if (_window > 0 && seq.MarkWinRows > 0 && seq.WinBase != seq.MarkedAt - seq.MarkWinRows)
        {
            // The windowed caches have slid past the mark: the rows it needs, put back. They go over
            // rows the mark beside it may still read there, which are kept aside first.
            KeepOtherMarkWindow(seq);
            for (int i = 0; i < seq.Slots; i++)
            {
                if (Windowed(i))
                {
                    long bytes = WinBytes(i, seq.MarkWinRows);
                    Check(Native.amqe_copy_async(_engine, seq.K[i], seq.MarkWinK![i], (nuint)bytes, 3), "rewind");
                    Check(Native.amqe_copy_async(_engine, seq.V[i], seq.MarkWinV![i], (nuint)bytes, 3), "rewind");
                }
            }
            seq.WinBase = seq.MarkedAt - seq.MarkWinRows;
        }
        UploadPos(seq.Pos, seq.MarkedAt, ExactSpec(seq), ropeDelta: seq.RopeDelta);
        UploadWinPos(seq, seq.MarkedAt);
        Check(Native.amqe_sync(_engine), "rewind");
        seq.Position = seq.MarkedAt;
        if (seq.Position < seq.SparsePrefix)
        {
            seq.SparsePrefix = 0;   // back before a prefix's end: it holds none whole
            _graphReady = false;
        }
        if (!keepLater)
        {
            ForgetRestartsPast(seq, seq.Position);
        }
        if (_shard is not null)
        {
            Mirror(TpCallKind.Rewind, seq, earlier ? 1 : 0, keepLater ? 1 : 0);
        }
        if (earlier && keepLater)
        {
            seq.SwapMarks();
        }
    }

    // ── KV cache format ──────────────────────────────────────────────────

    /// <summary>The KV format engines created from now on use: <c>"fp16"</c>
    /// (the default), <c>"f32"</c> or <c>"nvfp4"</c> (also <c>AMQL_KV_FORMAT</c>).
    /// FP16 rows are each value rounded to nearest FP16: half f32's memory, and
    /// on Qwen 3.5 4B no measurable difference from f32. F32 rows are the values
    /// as computed.
    /// NVFP4 rows hold E2M1 codes, an E4M3 scale per 16 values and an f32
    /// scale per head: 592 bytes instead of 4,096 a position on Qwen 3.5 4B.
    /// Every path (prompt, decode, batch, verify, drafter) writes and reads the
    /// same rows, so a reply does not depend on which path ran it, but it
    /// differs from f32's.</summary>
    public static string RequestedKvFormat
    {
        get => _askedKvFormat ?? "fp16";
        set => _askedKvFormat = value;
    }

    // Null until somebody asks (the variable, or a caller that sets the property).
    private static string? _askedKvFormat = Environment.GetEnvironmentVariable("AMQL_KV_FORMAT")?.Trim().ToLowerInvariant() switch
    {
        "nvfp4" or "fp4" => "nvfp4",
        "f32" or "fp32" => "f32",
        "fp16" or "f16" => "fp16",
        _ => null,
    };

    /// <summary>Whether a KV format was asked for (<c>AMQL_KV_FORMAT</c>, <c>--kv-format</c>); otherwise an engine
    /// stores the one its container was tuned with, and FP16 where the container records none.</summary>
    public static bool KvFormatAsked => _askedKvFormat is not null;

    /// <summary>The format an engine stores: a cluster's plan first, then what was asked for, then the format the
    /// container was tuned with, then FP16.</summary>
    public static string ResolveKvFormat(string? planned, string? asked, string? tuned) => planned ?? asked ?? tuned ?? "fp16";

    /// <summary>The format engines over this plan store on this process's settings (no cluster plan).</summary>
    public static string KvFormatFor(ComponentOpPlan plan) => ResolveKvFormat(null, _askedKvFormat, plan.KvFormat);

    /// <summary>The format the block drafter's own cache stores (<see cref="BlockKvFormatFor"/>): the
    /// engine's, but f32 for NVFP4 when the drafter's heads are not a multiple of 16 wide.</summary>
    public string BlockKvFormat => _kvAllF16 ? "fp16" : _kvFp4 && _block is { HeadDim: var hd } && hd % 16 == 0 ? "nvfp4" : "f32";

    /// <summary>The format an engine over this plan on this process's settings stores a block drafter's
    /// cache in (as <see cref="BlockKvFormat"/>): f32 where the engine refuses the asked format (a model
    /// head not a multiple of 16 wide), f32 for NVFP4 when the drafter's heads are not a multiple of 16.</summary>
    public static string BlockKvFormatFor(ComponentOpPlan plan, int drafterHeadDim)
    {
        string format = KvFormatFor(plan);
        if (format is "nvfp4" or "fp16" && plan.Layers.Any(l => l.Attention is { } a && a.HeadDim % 16 != 0))
        {
            return "f32";
        }
        return format == "nvfp4" && drafterHeadDim % 16 != 0 ? "f32" : format;
    }

    /// <summary>The KV format this engine stores: <c>"f32"</c>, <c>"fp16"</c> or <c>"nvfp4"</c>.</summary>
    public string KvFormat => _kvAllF16 ? "fp16" : _kvFp4 ? "nvfp4" : "f32";

    /// <summary>Why the requested KV format was not used, or null.</summary>
    public string? KvFormatRefusal { get; private set; }

    // NVFP4 caches use the mixed layout (exact rows, then NVFP4 rows); an FP16
    // cache is that layout with every row exact at FP16.
    private bool _kvFp4, _kvAllF16;
    private const int AllRows = (1 << 30) - 1;
    private long[] _kvRow = Array.Empty<long>();   // bytes per cache row, by layer (0 without attention)
    private long[] _kvRowF32 = Array.Empty<long>();   // the same row at f32 (a sequence's exact rows)
    private long _mtpKvRow, _mtpKvRowF32;

    private void ChooseKvFormat()
    {
        var heads = _layers.Select(l => l.Plan.Attention).Append(_mtp?.Layer?.Plan.Attention).OfType<AttentionOp>().ToList();
        // A distributed model's nodes store the format the coordinator planned for, whatever each process asks.
        string requested = ResolveKvFormat(_shard?.Plan.KvFormat, _askedKvFormat, _plan.KvFormat);
        if (_shard is not null)
        {
            heads = _shard.Full.Layers.Select(l => l.Attention).OfType<AttentionOp>().ToList();   // every node refuses alike
        }
        if (requested is "nvfp4" or "fp16")
        {
            if (heads.FirstOrDefault(a => a.HeadDim % 16 != 0) is { } odd)
            {
                KvFormatRefusal = $"{requested.ToUpperInvariant()} KV needs heads a multiple of 16 wide, not {odd.HeadDim}";
            }
            else
            {
                _kvFp4 = true;
                _kvAllF16 = requested == "fp16";
            }
        }
        int fmt = _kvFp4 ? 1 : 0;
        Check(Native.amqe_set_kv_format(_engine, fmt), "kv format");
        _kvRow = _layers.Select(l => l.Plan.Attention is { } a ? Native.amqe_kv_row_bytes(a.NumKvHeads, a.HeadDim, fmt) : 0L).ToArray();
        _mtpKvRow = _mtp?.Layer?.Plan.Attention is { } m ? Native.amqe_kv_row_bytes(m.NumKvHeads, m.HeadDim, fmt) : _mtp is null ? 0L : 4L;
        _kvRowF32 = _layers.Select(l => l.Plan.Attention is { } a ? 4L * a.KvDim : 0L).ToArray();
        _mtpKvRowF32 = _mtp?.Layer?.Plan.Attention is { } mf ? 4L * mf.KvDim : _mtp is null ? 0L : 4L;
    }

    /// <summary>Bytes a cache row (one position, K or V) takes in layer i.</summary>
    public long KvRowBytes(int layer) => _kvAllF16 ? _kvRowF32[layer] / 2 : _kvRow[layer];

    // Bytes of a layer's first `rows` cache rows when the first `exact` stay f32.
    private long KvBytes(int layer, long rows, GpuSequence seq) => MixedBytes(rows, seq, _kvRow[layer], _kvRowF32[layer]);
    private long MtpKvBytes(long rows, GpuSequence seq) => MixedBytes(rows, seq, _mtpKvRow, _mtpKvRowF32);
    private long MixedBytes(long rows, GpuSequence seq, long row, long rowF32) => MixedBytes(rows, seq.ExactRows, seq.ExactF16, row, rowF32);
    private long MixedBytes(long rows, int exact, bool f16, long row, long rowF32) =>
        _kvFp4 ? Math.Min(rows, exact) * (f16 ? rowF32 / 2 : rowF32) + Math.Max(0, rows - exact) * row : rows * row;

    /// <summary>What the caches of a sequence reserved for <paramref name="positions"/> positions take on this
    /// engine's device, the first <paramref name="exact"/> kept out of NVFP4. An estimate made before there is a
    /// sequence: its recurrent state is not in it. 0 for an engine whose sequences hold full slots.</summary>
    public long CacheBytes(int positions, int exact, bool f16, int passes = 1) => CapacityBytes(GrownCapacity(0, positions), exact, f16, SlotsFor(passes));

    /// <summary>What <see cref="Reserve"/> would add to a sequence's caches.</summary>
    public long GrowthBytes(GpuSequence seq, int positions) => positions <= seq.KvCapacity ? 0
        : CapacityBytes(GrownCapacity(seq.KvCapacity, positions), seq.ExactRows, seq.ExactF16, seq.Slots) - CapacityBytes(seq.KvCapacity, seq.ExactRows, seq.ExactF16, seq.Slots);

    private long CapacityBytes(long rows, int exact, bool f16, int slots)
    {
        if (_visits is not null)
        {
            return 0;
        }
        long bytes = _mtp is null ? 0 : 2L * MixedBytes(rows, exact, f16, _mtpKvRow, _mtpKvRowF32);
        for (int i = 0; i < slots; i++)
        {
            if (Slot(i).Plan.Attention is not null)
            {
                bytes += 2L * (Windowed(i) ? WinBytes(i, Math.Min(rows, WinRows)) : MixedBytes(rows, exact, f16, _kvRow[i], _kvRowF32[i]));
            }
        }
        return bytes;
    }

    // The exact rows as the kernels read them: the count, and bit 30 for FP16.
    private static int ExactSpec(GpuSequence seq) => seq.ExactRows | (seq.ExactF16 ? 1 << 30 : 0);

    /// <summary>Keeps the sequence's first <paramref name="rows"/> positions
    /// at f32 in an NVFP4 cache (a system prompt and first instruction, say),
    /// and NVFP4 after them. Set while the sequence is empty; it holds until
    /// <see cref="Reset(GpuSequence)"/>, through rewinds, paging and batches.
    /// No effect on f32 caches. With <paramref name="f16"/> the exact rows are
    /// FP16 (half the memory, ~2e-4 relative rounding) rather than f32.</summary>
    public void SetExactRows(GpuSequence seq, int rows, bool f16 = false)
    {
        if (_visits is not null)
        {
            return;   // a full slot holds every row in one format
        }
        Live(seq);
        if (seq.Position != 0)
        {
            throw new InvalidOperationException("exact rows are set before the sequence holds any");
        }
        if (_shard is not null)
        {
            Mirror(TpCallKind.ExactRows, seq, rows, f16 ? 1 : 0);   // every node lays its caches out alike
        }
        if (_kvAllF16)
        {
            return;   // every row is FP16 already
        }
        rows = _kvFp4 ? Math.Clamp(rows, 0, AllRows) : 0;
        f16 &= rows > 0;
        if (rows == seq.ExactRows && f16 == seq.ExactF16)
        {
            return;
        }
        Check(Native.amqe_sync(_engine), "exact rows");
        // The layout changes: buffers are laid out again from empty.
        seq.ExactRows = rows;
        seq.ExactF16 = f16;
        int capacity = seq.KvCapacity;
        seq.KvCapacity = 0;
        for (int i = 0; i < seq.Slots; i++)
        {
            if (seq.K[i] != IntPtr.Zero)
            {
                Free(seq.K[i]);
                Free(seq.V[i]);
                seq.K[i] = seq.V[i] = IntPtr.Zero;
            }
        }
        if (seq.MtpK != IntPtr.Zero)
        {
            Free(seq.MtpK);
            Free(seq.MtpV);
            seq.MtpK = seq.MtpV = IntPtr.Zero;
        }
        if ((_graphFor is not null && _graphFor.Contains(seq)) || PassesHold(seq))
        {
            _graphReady = false;
        }
        EnsureKv(seq, Math.Max(capacity, 1024));
        seq.RopeDelta = 0;
        seq.RopeImages = null;   // the offset is written again with the images' axes
        UploadPos(seq.Pos, 0, ExactSpec(seq));
        UploadWinPos(seq, 0);
        if (seq.MtpPos != IntPtr.Zero)
        {
            UploadPos(seq.MtpPos, 0, ExactSpec(seq));
        }
    }

    // ── windowed caches ──────────────────────────────────────────────────

    /// <summary>A layer with a sliding window needs only the window's rows, so its
    /// cache stops growing at <see cref="WinRows"/> and slides: when it is full its
    /// last <see cref="WinKeep"/> rows move to the front. Those layers count rows
    /// from the sequence's <c>WinBase</c> (in the third int of their position
    /// counter; the rotary position adds it back), and nothing else differs.</summary>
    private bool Windowed(int layer) => layer >= 0 && Slot(layer).Plan.Attention?.Window is not null;

    private const int WinMargin = 64;   // rows a verify may take back, and alignment
    private int WinKeep => _window + WinMargin;
    private int WinRows => 2 * WinKeep + _chunkRows;

    private int WinCapacity(GpuSequence seq) => Math.Min(seq.KvCapacity, WinRows);

    // Bytes of a windowed layer's cache rows: FP16 or NVFP4 throughout (a kept exact
    // prefix leaves the window, so it stays NVFP4 there), or f32.
    private long WinBytes(int layer, long rows) => rows * KvRowBytes(layer);

    // Cache rows a layer holds for this many positions.
    private long LayerBytes(int layer, long positions, GpuSequence seq) =>
        Windowed(layer) ? WinBytes(layer, Math.Min(positions, WinRows)) : KvBytes(layer, positions, seq);

    private IntPtr PosOf(GpuSequence seq, int layer) => Windowed(layer) ? seq.WinPos : seq.Pos;
    private int RowOf(GpuSequence seq, int layer) => Windowed(layer) ? seq.Position - seq.WinBase : seq.Position;
    private int LayerExact(GpuSequence seq, int layer) => Windowed(layer) ? WinExact(seq) : ExactSpec(seq);
    private int WinExact(GpuSequence seq) => _kvAllF16 ? ExactSpec(seq) : 0;

    private void UploadWinPos(GpuSequence seq, int position)
    {
        if (seq.WinPos != IntPtr.Zero)
        {
            UploadPos(seq.WinPos, position - seq.WinBase, WinExact(seq), seq.WinBase, seq.RopeDelta);
        }
    }

    /// <summary>Makes room in the windowed caches for the next rows, sliding them
    /// when they are full. The buffers stay where they are.</summary>
    private void Slide(GpuSequence seq, int rows)
    {
        if (_window == 0 || seq.Position - seq.WinBase + rows <= WinCapacity(seq))
        {
            return;
        }
        int row = seq.Position - seq.WinBase, from = row - WinKeep;
        if (from < WinKeep)
        {
            throw new InvalidOperationException($"windowed caches of {WinCapacity(seq)} rows cannot take {rows} more at row {row}");
        }
        // What the marks need is about to go: kept aside until the next mark.
        KeepMarkWindow(seq);
        KeepOtherMarkWindow(seq);
        for (int i = 0; i < seq.Slots; i++)
        {
            if (Windowed(i))
            {
                nint at = (nint)WinBytes(i, from);
                nuint bytes = (nuint)WinBytes(i, WinKeep);
                Check(Native.amqe_copy_async(_engine, seq.K[i], seq.K[i] + at, bytes, 3), "slide");
                Check(Native.amqe_copy_async(_engine, seq.V[i], seq.V[i] + at, bytes, 3), "slide");
            }
        }
        seq.WinBase += from;
        UploadWinPos(seq, seq.Position);
    }

    private void KeepOtherMarkWindow(GpuSequence seq)
    {
        if (seq.EarlierMarkedAt > 0)
        {
            seq.SwapMarks();
            KeepMarkWindow(seq);
            seq.SwapMarks();
        }
    }

    /// <summary>Keeps aside the windowed rows the last mark needs, unless they are already.</summary>
    private void KeepMarkWindow(GpuSequence seq)
    {
        if (seq.MarkedAt >= 0 && seq.MarkWinRows == 0 && seq.MarkedAt > 0)
        {
            int kept = Math.Min(seq.MarkedAt - seq.WinBase, WinKeep);
            seq.MarkWinK ??= new IntPtr[seq.Slots];
            seq.MarkWinV ??= new IntPtr[seq.Slots];
            for (int i = 0; i < seq.Slots; i++)
            {
                if (!Windowed(i))
                {
                    continue;
                }
                if (seq.MarkWinK[i] == IntPtr.Zero)
                {
                    (seq.MarkWinK[i], seq.MarkWinV[i]) = AllocPair(WinBytes(i, WinKeep));
                }
                nint at = (nint)WinBytes(i, seq.MarkedAt - seq.WinBase - kept);
                Check(Native.amqe_copy_async(_engine, seq.MarkWinK[i], seq.K[i] + at, (nuint)WinBytes(i, kept), 3), "slide");
                Check(Native.amqe_copy_async(_engine, seq.MarkWinV[i], seq.V[i] + at, (nuint)WinBytes(i, kept), 3), "slide");
            }
            seq.MarkWinRows = kept;
        }
    }

    private void UploadPos(IntPtr pos, int position, int exact, int rowBase = 0, int ropeDelta = 0)
    {
        var values = new[] { position, exact, rowBase, ropeDelta };
        var handle = GCHandle.Alloc(values, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, pos, handle.AddrOfPinnedObject(), 16), "position");
        }
        finally
        {
            handle.Free();
        }
    }

    /// <summary>Research hook: when set, every softmax-attention layer of the
    /// stack hands out its query rows as a prompt chunk runs (layer, position
    /// of the chunk's first row, rows, [rows × heads × headDim] after norm and
    /// rope). Not called for decode steps, verifies or the drafter.</summary>
    public Action<int, int, int, float[]>? QueryProbe { get; set; }
    private int _probeFrom = -1;

    /// <summary>A layer's first <paramref name="rows"/> cache rows as stored
    /// (f32 values, or NVFP4 rows of <see cref="KvRowBytes"/> bytes).</summary>
    public byte[] DownloadKvRows(GpuSequence seq, int layer, bool values, int rows)
    {
        RefuseDistributed("reading cache rows");
        if (_visits is not null)
        {
            throw NotOnVisits("reading cache rows");
        }
        Live(seq);
        var host = new byte[KvBytes(layer, rows, seq)];
        var h = GCHandle.Alloc(host, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_download(_engine, h.AddrOfPinnedObject(), values ? seq.V[layer] : seq.K[layer], (nuint)host.LongLength), "kv download");
        }
        finally
        {
            h.Free();
        }
        return host;
    }

    /// <summary>Research hook: a layer's first <paramref name="rows"/> cached
    /// keys (or values) as f32, [rows × kvDim]. F32 caches only.</summary>
    public float[] DownloadKv(GpuSequence seq, int layer, bool values, int rows)
    {
        RefuseDistributed("reading cache rows");
        if (_visits is not null)
        {
            throw NotOnVisits("reading cache rows");
        }
        Live(seq);
        if (_kvFp4)
        {
            throw new InvalidOperationException("DownloadKv reads f32 caches");
        }
        var host = new float[rows * _kvRow[layer] / 4];
        var h = GCHandle.Alloc(host, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_download(_engine, h.AddrOfPinnedObject(), values ? seq.V[layer] : seq.K[layer], (nuint)(host.LongLength * 4)), "kv download");
        }
        finally
        {
            h.Free();
        }
        return host;
    }

    // ── paging a mark out and back ───────────────────────────────────────

    /// <summary>What a saved mark depends on besides the weights: each layer's
    /// cache and state sizes, the drafter's, and the prefill precision. A mark
    /// saved under one geometry is only restored under the same.</summary>
    public string MarkGeometry
    {
        get
        {
            var sb = new System.Text.StringBuilder($"h{_hidden};");
            foreach (var layer in _layers)
            {
                sb.Append(layer.Plan.Attention is { } attn ? $"a{attn.KvDim}" : "").Append($"s{layer.StateBytes}c{layer.ConvHistoryBytes};");
            }
            sb.Append(_mtp is null ? "mtp-" : $"mtp{_mtp.KvDim}").Append(_exactPrefill ? ";f32" : ";bf16").Append(";kv-").Append(KvFormat);
            if (_window > 0)
            {
                sb.Append(";win").Append(_window);
            }
            sb.Append(IndexGeometry());   // "" without a block-sparse indexer
            // Keys are stored rotated, so state is only good under the rotation that made it
            // (a context extension changes it without changing the container).
            var rope = new System.Text.StringBuilder();
            foreach (var layer in _layers)
            {
                foreach (bool extended in new[] { false, true })
                if (layer.Plan.Attention is { } attn && RopeFor(attn, extended) is { } r)
                {
                    rope.Append(r.Scale.ToString("R", System.Globalization.CultureInfo.InvariantCulture));
                    foreach (var f in r.InvFreq)
                    {
                        rope.Append(',').Append(f.ToString("R", System.Globalization.CultureInfo.InvariantCulture));
                    }
                    rope.Append(';');
                }
            }
            sb.Append(";rope-").Append(Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.ASCII.GetBytes(rope.ToString()))).AsSpan(0, 16));
            sb.Append(SteeringGeometry());   // "" without residual steering (GpuEngine.Steering.cs)
            if (_shard is not null)
            {
                // A distributed engine's saved marks are pages on this formation's nodes: good only here.
                sb.Append(";tp-").Append(_shard.Plan.Fingerprint).Append('-').Append(_tpFormation.ToString("N"));
            }
            return sb.ToString();
        }
    }

    /// <summary>Device memory a sequence holds: its KV caches at their
    /// capacity, its recurrent state, the copy saved at its mark and a
    /// verify's snapshots. On a distributed engine's coordinator, every node's.</summary>
    public long DeviceBytes(GpuSequence seq) => _shard?.Coordinator is not null ? ShardDeviceBytes(seq) : OwnDeviceBytes(seq);

    private long OwnDeviceBytes(GpuSequence seq)
    {
        if (_visits is not null)
        {
            return seq.Depth?.Bytes ?? 0;
        }
        long bytes = 0;
        for (int i = 0; i < seq.Slots; i++)
        {
            if (Slot(i).Plan.Attention is { } attn)
            {
                bytes += 2L * LayerBytes(i, seq.KvCapacity, seq);
                foreach (var kept in new[] { seq.MarkWinK, seq.Earlier?.WinK })
                {
                    if (kept?[i] is { } aside && aside != IntPtr.Zero)
                    {
                        bytes += 2L * WinBytes(i, WinKeep);
                    }
                }
            }
            if (seq.State[i] != IntPtr.Zero)
            {
                long state = Slot(i).StateBytes + Slot(i).ConvHistoryBytes;
                int copies = 1 + (seq.MarkState?[i] is { } m && m != IntPtr.Zero ? 1 : 0) + (seq.Earlier?.State?[i] is { } e && e != IntPtr.Zero ? 1 : 0);
                bytes += copies * state;
                if (seq.SnapState?[i] is { } s && s != IntPtr.Zero)
                {
                    bytes += SnapStateBytes(Slot(i)) + seq.SnapRows * Slot(i).ConvHistoryBytes;
                }
            }
        }
        if (_mtp is not null)
        {
            bytes += 2L * MtpKvBytes(seq.KvCapacity, seq) + 2L * MtpWidth * 4;
        }
        else if (_drafter is not null && seq.MtpPending != IntPtr.Zero)
        {
            bytes += _hidden * 4L;   // the hidden state a drafter that reads the caches drafts from
        }
        return bytes + IndexDeviceBytes(seq) + PackedBytes(seq) + RestartBytes(seq);
    }

    // A saved mark's header: its position, whether the drafter kept up, the exact rows.
    // Byte 7 is 1 for a part (SaveMark's from): the first row it holds follows the header, in four bytes.
    private const int MarkHeader = 16;

    // The windowed rows a mark needs, however far the caches have slid since.
    private int MarkWindow(GpuSequence seq) =>
        seq.MarkWinRows > 0 ? seq.MarkWinRows : Math.Min(Math.Max(0, seq.MarkedAt) - seq.WinBase, WinKeep);

    /// <summary>Bytes <see cref="SaveMark"/> writes for the sequence (a single engine's; a
    /// distributed engine's are on its nodes, see <see cref="PagedBytes"/>).</summary>
    public long MarkBytes(GpuSequence seq, bool earlier = false)
    {
        RefuseDistributed("MarkBytes (a saved mark's bytes are on its nodes: PagedBytes)");
        if (!earlier)
        {
            return MarkBytesCore(seq);
        }
        seq.SwapMarks();
        try
        {
            return MarkBytesCore(seq);
        }
        finally
        {
            seq.SwapMarks();
        }
    }

    private long MarkBytesCore(GpuSequence seq)
    {
        if (_visits is not null)
        {
            throw NotOnVisits("a mark");
        }
        long at = Math.Max(0, seq.MarkedAt);
        long bytes = MarkHeader;
        for (int i = 0; i < seq.Slots; i++)
        {
            if (Slot(i).Plan.Attention is { } attn)
            {
                bytes += 2 * (Windowed(i) ? WinBytes(i, MarkWindow(seq)) : KvBytes(i, at, seq));
            }
            bytes += IndexMarkBytes(i, at);
            if (seq.State[i] != IntPtr.Zero)
            {
                bytes += Slot(i).StateBytes + Slot(i).ConvHistoryBytes;
            }
            if (seq.NgramTok[i] != IntPtr.Zero)
            {
                var ng = Slot(i).Ngram!;
                bytes += ng.TokBytes + ng.ConvBytes;
            }
        }
        if (_mtp is not null)
        {
            bytes += 2 * MtpKvBytes(at, seq) + MtpWidth * 4L;
        }
        return bytes;
    }

    /// <summary>Writes what <see cref="Rewind"/> needs to take the sequence
    /// back to its mark: the KV rows before the mark, the recurrent state
    /// saved there and the drafter's side. Rows after the mark are left out;
    /// <see cref="RestoreMark"/> rebuilds the sequence from what is written,
    /// bit for bit, under the same <see cref="MarkGeometry"/>. (A windowed layer
    /// saves its window alone and comes back with it at the front of its cache:
    /// its rows are the same bytes, its steps the same to f32 rounding.)</summary>
    /// <para>On a distributed engine each node writes its own part to its own disk and what is
    /// written to <paramref name="to"/> is the record of where (see GpuEngine.Paging.cs).</para>
    /// <para>With <paramref name="earlier"/>, the mark kept beside the last one. The sequence is left as it was either
    /// way, both its marks included. Not on a distributed engine.</para>
    /// <para><paramref name="from"/>: leave out the cache rows before that position, for a sequence elsewhere that
    /// stands there after the same tokens (<see cref="ExtendMark"/>); only where <see cref="ExtendsMarks"/>.</para>
    public void SaveMark(GpuSequence seq, Stream to, bool earlier = false, int from = 0)
    {
        if (from > 0 && !ExtendsMarks)
        {
            throw new InvalidOperationException("this engine saves whole marks only");
        }
        using var rows = RowsFor(seq);   // a packed sequence stays packed
        if (earlier)
        {
            RefuseDistributed("saving the earlier of two marks");
            if (seq.EarlierMarkedAt <= 0)
            {
                throw new InvalidOperationException("the sequence has no earlier mark");
            }
            seq.SwapMarks();
            try
            {
                SaveMarkCore(seq, to, from);
            }
            finally
            {
                seq.SwapMarks();
            }
            return;
        }
        if (_shard is not null)
        {
            ShardSaveMark(seq, to);
            return;
        }
        SaveMarkCore(seq, to, from);
    }

    /// <summary>Whether a saved mark can be a part, put on a sequence that has the rows before it: not where the
    /// caches slide or are spread over nodes.</summary>
    public bool ExtendsMarks => _visits is null && _shard is null && _window == 0;

    /// <summary>How a sequence's first rows are kept, for <see cref="SameLayout"/>.</summary>
    public static int LayoutOf(GpuSequence seq) => ExactSpec(seq);

    /// <summary>Whether two sequences' rows before <paramref name="at"/> are stored alike.</summary>
    public bool SameLayout(int a, int b, int at)
    {
        if (!_kvFp4 || _kvAllF16)
        {
            return true;
        }
        const int F16 = 1 << 30;
        int x = Math.Min(at, a & ~F16), y = Math.Min(at, b & ~F16);
        return x == y && (x == 0 || (a & F16) == (b & F16));
    }

    /// <summary>The bytes of a saved mark that do not grow with its rows: the recurrent state and the drafter's.</summary>
    public long MarkFixedBytes(GpuSequence seq, bool earlier = false) =>
        MarkBytes(seq, earlier) - CacheRowBytes(seq, Math.Max(0, earlier ? seq.EarlierMarkedAt : seq.MarkedAt));

    // The drafter's row of a mark's last position is written with the token after it: a copy that stands at a mark
    // does not have it, so a part from there brings it.
    private static int MtpRowsAt(int mark) => Math.Max(0, mark - 1);

    private long CacheRowBytes(GpuSequence seq, long rows)
    {
        long bytes = _mtp is null ? 0 : 2 * MtpKvBytes(rows, seq);
        for (int i = 0; i < seq.Slots; i++)
        {
            bytes += Slot(i).Plan.Attention is not null && !Windowed(i) ? 2 * KvBytes(i, rows, seq) : 0;
            bytes += IndexMarkBytes(i, rows);
        }
        return bytes;
    }

    /// <summary>The position a saved mark's rows begin at (0: a whole one). The stream is left at its start.</summary>
    public static int MarkFrom(Stream state)
    {
        var head = new byte[MarkHeader + 4];
        state.Position = 0;
        int read = state.ReadAtLeast(head, head.Length, throwOnEndOfStream: false);
        state.Position = 0;
        return read == head.Length && head[7] == 1 ? BitConverter.ToInt32(head, MarkHeader) : 0;
    }

    /// <summary>Takes a sequence that stands at its mark on to a later one, from the part <see cref="SaveMark"/>
    /// wrote after the same tokens: the rows between the two and the state at the later, which becomes its mark, with
    /// the one it had beside it. Refused (<see cref="InvalidDataException"/>) when the part begins elsewhere or its
    /// rows are laid out otherwise; on any failure the sequence is left at the mark it had.</summary>
    public void ExtendMark(GpuSequence seq, Stream part)
    {
        if (!ExtendsMarks)
        {
            throw new InvalidOperationException("this engine restores whole marks only");
        }
        Live(seq);
        if (seq.Position <= 0 || seq.Position != seq.MarkedAt || seq.RopeDelta != 0)
        {
            throw new InvalidOperationException("the sequence is not at a mark that can be extended");
        }
        int from = MarkFrom(part), here = seq.Position;
        var head = new byte[MarkHeader + 4];
        part.ReadExactly(head);
        int at = BitConverter.ToInt32(head, 0);
        int layout = BitConverter.ToInt32(head, 8) | (head[5] != 0 ? 1 << 30 : 0);
        if (from != here || at <= from || head[6] >> 1 != seq.Passes - 1 || (head[6] & 1) != 0 != seq.Extended || !SameLayout(layout, ExactSpec(seq), at))
        {
            throw new InvalidDataException($"the part from {from} to {at} does not go on from this sequence at {here}");
        }
        try
        {
            if (EnsureKv(seq, at + 1))
            {
                _graphReady = false;
            }
            Check(Native.amqe_sync(_engine), "extend mark");
            var buffer = new byte[16 << 20];
            var handle = GCHandle.Alloc(buffer, GCHandleType.Pinned);
            try
            {
                void In(IntPtr device, long bytes)
                {
                    for (long done = 0; done < bytes;)
                    {
                        int n = (int)Math.Min(buffer.Length, bytes - done);
                        part.ReadExactly(buffer, 0, n);
                        Check(Native.amqe_upload(_engine, device + (nint)done, handle.AddrOfPinnedObject(), (nuint)n), "extend mark");
                        done += n;
                    }
                }
                for (int i = 0; i < seq.Slots; i++)
                {
                    if (Slot(i).Plan.Attention is not null)
                    {
                        long skip = KvBytes(i, from, seq), rows = KvBytes(i, at, seq) - skip;
                        In(seq.K[i] + (nint)skip, rows);
                        In(seq.V[i] + (nint)skip, rows);
                    }
                    IndexMarkRows(seq, i, from, at, In);
                    if (seq.State[i] != IntPtr.Zero)
                    {
                        In(seq.State[i], Slot(i).StateBytes);
                        if (Slot(i).ConvHistoryBytes > 0)
                        {
                            In(seq.Conv[i], Slot(i).ConvHistoryBytes);
                        }
                    }
                    if (seq.NgramTok[i] != IntPtr.Zero)
                    {
                        var ng = Slot(i).Ngram!;
                        In(seq.NgramTok[i], ng.TokBytes);
                        In(seq.NgramConv[i], ng.ConvBytes);
                    }
                }
                if (_mtp is not null)
                {
                    long skip = MtpKvBytes(MtpRowsAt(from), seq), rows = MtpKvBytes(at, seq) - skip;
                    In(seq.MtpK + (nint)skip, rows);
                    In(seq.MtpV + (nint)skip, rows);
                    In(seq.MtpPending, MtpWidth * 4L);
                }
            }
            finally
            {
                handle.Free();
            }
            seq.MtpValid = _mtp is not null && head[4] != 0;   // a block drafter's caches do not travel
            if (_block is not null)
            {
                seq.BlockBase = at;   // and begin again here: they were never given the rows between the marks
            }
            seq.VerifyRows = 0;
            UploadPos(seq.Pos, at, ExactSpec(seq), ropeDelta: seq.RopeDelta);
            UploadWinPos(seq, at);
            Check(Native.amqe_sync(_engine), "extend mark");
            seq.Position = at;
            Mark(seq, keepEarlier: true);
        }
        catch when (seq.Position == here)
        {
            Rewind(seq);
            throw;
        }
    }

    private void SaveMarkCore(GpuSequence seq, Stream to, int from = 0, int layers = int.MaxValue)
    {
        if (_visits is not null)
        {
            throw NotOnVisits("a saved mark");
        }
        Live(seq);
        if (seq.MarkedAt < 0 || seq.MarkState is null || seq.MarkConv is null)
        {
            throw new InvalidOperationException("the sequence has no mark");
        }
        Check(Native.amqe_sync(_engine), "save mark");
        int at = seq.MarkedAt;
        if (from < 0 || from >= at)
        {
            throw new ArgumentOutOfRangeException(nameof(from), $"a part of a mark at {at} cannot begin at {from}");
        }
        var head = new byte[MarkHeader + (from > 0 ? 4 : 0)];
        if (from > 0)
        {
            head[7] = 1;
            BitConverter.TryWriteBytes(head.AsSpan(MarkHeader, 4), from);
        }
        BitConverter.TryWriteBytes(head.AsSpan(0, 4), at);
        head[4] = (byte)(seq.MarkMtpValid ? 1 : 0);
        BitConverter.TryWriteBytes(head.AsSpan(8, 4), seq.ExactRows);
        head[5] = (byte)(seq.ExactF16 ? 1 : 0);
        head[6] = (byte)((seq.Extended ? 1 : 0) | (seq.Passes - 1) << 1);   // 0 further passes: as marks were before loops
        int winRows = _window > 0 ? MarkWindow(seq) : 0;
        BitConverter.TryWriteBytes(head.AsSpan(12, 4), winRows);
        to.Write(head);
        var buffer = new byte[Math.Min(16 << 20, Math.Max(1 << 16, MarkBytesCore(seq)))];
        var handle = GCHandle.Alloc(buffer, GCHandleType.Pinned);
        try
        {
            void Out(IntPtr device, long bytes)
            {
                for (long done = 0; done < bytes;)
                {
                    int n = (int)Math.Min(buffer.Length, bytes - done);
                    Check(Native.amqe_download(_engine, handle.AddrOfPinnedObject(), device + (nint)done, (nuint)n), "save mark");
                    to.Write(buffer, 0, n);
                    done += n;
                }
            }
            for (int i = 0; i < Math.Min(seq.Slots, layers); i++)
            {
                if (Windowed(i))
                {
                    nint skip = (nint)(seq.MarkWinRows > 0 ? 0 : WinBytes(i, at - seq.WinBase - winRows));
                    Out((seq.MarkWinRows > 0 ? seq.MarkWinK![i] : seq.K[i]) + skip, WinBytes(i, winRows));
                    Out((seq.MarkWinRows > 0 ? seq.MarkWinV![i] : seq.V[i]) + skip, WinBytes(i, winRows));
                }
                else if (Slot(i).Plan.Attention is { } attn)
                {
                    long skip = KvBytes(i, from, seq), rows = KvBytes(i, at, seq) - skip;
                    Out(seq.K[i] + (nint)skip, rows);
                    Out(seq.V[i] + (nint)skip, rows);
                }
                IndexMarkRows(seq, i, from, at, Out);   // a block-sparse indexer's rows; nothing without one
                if (seq.State[i] != IntPtr.Zero)
                {
                    Out(seq.MarkState[i], Slot(i).StateBytes);
                    if (Slot(i).ConvHistoryBytes > 0)
                    {
                        Out(seq.MarkConv[i], Slot(i).ConvHistoryBytes);
                    }
                }
                if (seq.NgramTok[i] != IntPtr.Zero)
                {
                    var ng = Slot(i).Ngram!;
                    Out(seq.MarkNgramTok![i], ng.TokBytes);
                    Out(seq.MarkNgramConv![i], ng.ConvBytes);
                }
            }
            if (_mtp is not null && layers >= seq.Slots)
            {
                long skip = MtpKvBytes(MtpRowsAt(from), seq), rows = MtpKvBytes(at, seq) - skip;
                Out(seq.MtpK + (nint)skip, rows);
                Out(seq.MtpV + (nint)skip, rows);
                if (seq.MarkMtpPending != IntPtr.Zero)
                {
                    Out(seq.MarkMtpPending, MtpWidth * 4L);
                }
                else
                {
                    to.Write(new byte[_hidden * 4]);
                }
            }
        }
        finally
        {
            handle.Free();
        }
    }

    /// <summary>A new sequence at the mark <see cref="SaveMark"/> wrote: its
    /// position at the mark, the mark saved there again, so it continues (and
    /// rewinds) exactly as the sequence that was saved.</summary>
    /// <para>On a distributed engine <paramref name="from"/> is the record SaveMark wrote: every
    /// node is asked for its part first, and the restore is refused, naming the node, before any
    /// node has changed when one lacks it (see GpuEngine.Paging.cs).</para>
    /// <para><paramref name="exactRows"/>: the exact rows the new sequence keeps in an NVFP4 cache, in place of
    /// the saved sequence's, for a later prompt that shares only the saved rows (its first message differs). The
    /// saved rows must lie in the same format under both (both counts at or past the mark, or equal), or it is
    /// refused (<see cref="InvalidDataException"/>), or with <paramref name="orSaved"/> restored in the saved
    /// layout, as a kept sequence that is taken up again stays in its own. Not on a distributed engine.</para>
    public GpuSequence RestoreMark(Stream from, int? exactRows = null, bool orSaved = false)
    {
        if (_shard is not null)
        {
            if (exactRows is not null)
            {
                throw new InvalidOperationException("a distributed engine restores a mark with its saved exact rows");
            }
            return ShardRestoreMark(from);
        }
        return RestoreMarkCore(from, exactRows, orSaved);
    }

    private GpuSequence RestoreMarkCore(Stream from, int? exactRows = null, bool orSaved = false)
    {
        if (_visits is not null)
        {
            throw NotOnVisits("a restored mark");
        }
        var head = new byte[MarkHeader];
        from.ReadExactly(head);
        int at = BitConverter.ToInt32(head, 0);
        if (at <= 0)
        {
            throw new InvalidDataException("a saved mark at position 0");
        }
        if (head[7] != 0)
        {
            throw new InvalidDataException("a part of a saved mark, for a sequence that has the rows before it");
        }
        int rows = BitConverter.ToInt32(head, 8);
        if (exactRows is { } want && _kvFp4 && !_kvAllF16)
        {
            // The saved rows' bytes are laid out by the exact count: the same under both only when
            // the mark falls inside (or past) the exact rows of each alike.
            bool same = Math.Min(at, Math.Clamp(want, 0, AllRows)) == Math.Min(at, rows);
            if (!same && !orSaved)
            {
                throw new InvalidDataException($"a mark saved with {rows} exact rows cannot be restored with {want} at position {at}");
            }
            rows = same ? want : rows;
        }
        var seq = NewSequence((head[6] >> 1) + 1);
        try
        {
            SetExactRows(seq, rows, head[5] != 0);
            seq.Extended = (head[6] & 1) != 0;
            seq.RopeChosen = true;
            EnsureKv(seq, at + 1);
            int winRows = BitConverter.ToInt32(head, 12);
            seq.WinBase = _window > 0 ? at - winRows : 0;
            seq.MarkState = new IntPtr[seq.Slots];
            seq.MarkConv = new IntPtr[seq.Slots];
            var buffer = new byte[16 << 20];
            var handle = GCHandle.Alloc(buffer, GCHandleType.Pinned);
            try
            {
                void In(IntPtr device, long bytes)
                {
                    for (long done = 0; done < bytes;)
                    {
                        int n = (int)Math.Min(buffer.Length, bytes - done);
                        from.ReadExactly(buffer, 0, n);
                        Check(Native.amqe_upload(_engine, device + (nint)done, handle.AddrOfPinnedObject(), (nuint)n), "restore mark");
                        done += n;
                    }
                }
                for (int i = 0; i < seq.Slots; i++)
                {
                    if (Windowed(i))
                    {
                        In(seq.K[i], WinBytes(i, winRows));
                        In(seq.V[i], WinBytes(i, winRows));
                    }
                    else if (Slot(i).Plan.Attention is { } attn)
                    {
                        In(seq.K[i], KvBytes(i, at, seq));
                        In(seq.V[i], KvBytes(i, at, seq));
                    }
                    IndexMarkRows(seq, i, 0, at, In);
                    if (seq.State[i] != IntPtr.Zero)
                    {
                        seq.MarkState[i] = Alloc(Slot(i).StateBytes);
                        In(seq.MarkState[i], Slot(i).StateBytes);
                        if (Slot(i).ConvHistoryBytes > 0)
                        {
                            seq.MarkConv[i] = Alloc(Slot(i).ConvHistoryBytes);
                            In(seq.MarkConv[i], Slot(i).ConvHistoryBytes);
                        }
                    }
                    if (seq.NgramTok[i] != IntPtr.Zero)
                    {
                        var ng = Slot(i).Ngram!;
                        seq.MarkNgramTok ??= new IntPtr[seq.Slots];
                        seq.MarkNgramConv ??= new IntPtr[seq.Slots];
                        seq.MarkNgramTok[i] = Alloc(ng.TokBytes);
                        In(seq.MarkNgramTok[i], ng.TokBytes);
                        seq.MarkNgramConv[i] = Alloc(ng.ConvBytes);
                        In(seq.MarkNgramConv[i], ng.ConvBytes);
                    }
                }
                if (_mtp is not null)
                {
                    In(seq.MtpK, MtpKvBytes(at, seq));
                    In(seq.MtpV, MtpKvBytes(at, seq));
                    seq.MarkMtpPending = Alloc(MtpWidth * 4);
                    In(seq.MarkMtpPending, MtpWidth * 4L);
                    seq.MarkMtpValid = head[4] != 0;
                }
            }
            finally
            {
                handle.Free();
            }
            seq.MarkedAt = at;
            Rewind(seq);
            return seq;
        }
        catch
        {
            Release(seq);
            throw;
        }
    }

    private void Live(GpuSequence seq)
    {
        if (seq.Released)
        {
            throw new InvalidOperationException("the sequence was released");
        }
        Unpack(seq);   // GpuEngine.Blocks.cs: nothing for one that has its caches
    }

    /// <summary>True runs prompt projections as FP32 SGEMM over widened
    /// weights, keeping activations at f32; false (the default) rounds them to
    /// BF16 for tensor-core GEMMs, accumulating in f32. Decode steps are f32
    /// either way.</summary>
    public bool ExactPrefill
    {
        get => _exactPrefill;
        set
        {
            _exactPrefill = value;
            Check(Native.amqe_set_prefill_f32(_engine, value ? 1 : 0), "prefill precision");
            if (_shard is not null)
            {
                Mirror(TpCallKind.ExactPrefill, null, value ? 1 : 0);
            }
        }
    }

    private bool _exactPrefill;

    /// <summary>Runs the tokens through every layer from the current position
    /// and returns the last token's logits.</summary>
    public float[] Prefill(ReadOnlySpan<int> tokens) => Prefill(_main, tokens);

    /// <summary>Runs the tokens through every layer from the sequence's
    /// position and returns the last token's logits.</summary>
    public float[] Prefill(GpuSequence seq, ReadOnlySpan<int> tokens) => PrefillCore(seq, tokens, true, null);

    private readonly PromptChunkTuner? _promptTuner;
    internal PromptChunkTuner? PromptTuner => _promptTuner;

    /// <summary>Advance a prompt slice. Returns no logits when only the state is needed.</summary>
    public float[] PrefillSlice(GpuSequence seq, ReadOnlySpan<int> tokens, bool produceLogits)
    {
        using var four = FourBit(PromptFourBit);   // GpuEngine.Split.cs
        return PrefillCore(seq, tokens, produceLogits, _promptTuner);
    }

    // Keep training, calibration and direct prefill calls on their configured chunk boundaries.
    internal float[] PrefillCore(GpuSequence seq, ReadOnlySpan<int> tokens, bool produceLogits, PromptChunkTuner? tuner)
    {
        if (_visits is not null)
        {
            Live(seq);
            if (tokens.Length == 0)
            {
                throw new ArgumentException("prefill requires at least one token", nameof(tokens));
            }
            var depth = DepthPrefill(seq, tokens, every: false, produceLogits: produceLogits);
            return produceLogits ? depth[0] : [];
        }
        Live(seq);
        if (tokens.Length == 0)
        {
            throw new ArgumentException("prefill requires at least one token", nameof(tokens));
        }
        if (_shard is not null)
        {
            return ShardPrefill(seq, tokens, produceLogits);
        }
        if (_plan.ReadsWhole)
        {
            CheckWhole(seq, tokens.Length);
            tuner = null;   // one chunk, whatever its length
        }
        ChooseRope(seq, tokens.Length);
        using var keeping = KeepingPrefill();   // KeepHidden: the last row to its own buffer
        // Growing moves the KV buffers, and the captured decode graph holds their old
        // addresses: replaying it after a long prefill read freed memory (status -700).
        if (EnsureKv(seq, seq.Position + tokens.Length))
        {
            _graphReady = false;
        }
        var ids = tokens.ToArray();
        for (int i = 0; i < ids.Length; i++)
        {
            // An image's ids stand for no token: its rows are written over the embeddings. What reads
            // ids beside the embedding (an n-gram embedding, a drafter) sees the image token there, as
            // in the checkpoint's own prompts.
            if (ids[i] < 0)
            {
                int at = seq.Position + i;
                if (seq.Images?.Any(s => at >= s.Start && at < s.Start + s.Tokens) != true)
                {
                    throw new ArgumentException(VirtualTokenAdapter.IsVirtualId(ids[i])
                        ? $"the prompt's position {at} stands for a virtual token whose rows were not given (GpuEngine.VirtualTokens.cs)"
                        : $"the prompt's position {at} stands for an image that was not given", nameof(tokens));
                }
                // A virtual token's position (GpuEngine.VirtualTokens.cs) reads as the end-of-sequence id an n-gram
                // embedding's history starts with, as the runtime and the trainer read it.
                ids[i] = VirtualTokenAdapter.IsVirtualId(ids[i]) ? _virtualStandIn ??= VirtualTokenAdapter.NgramStandIn(_plan)
                    : _visionPlan is { ImageToken: >= 0 } plan ? plan.ImageToken : 0;
            }
        }
        int promptEnd = seq.Position + ids.Length;
        if (seq.Images is not null || _lowerLayer >= 0 || _exactPrefill)
        {
            tuner = null;
        }
        int chunk = tuner?.Choose(ids.Length, produceLogits) ?? _chunkRows;
        long started = tuner?.Sampling(ids.Length, produceLogits) == true ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        for (int start = 0, rows; start < ids.Length; start += rows)
        {
            rows = WholeImages(seq, seq.Position, Math.Min(chunk, ids.Length - start));
            _passRow = start;   // where a kept residual's rows stand for this chunk (GpuEngine.LoraLower.cs)
            Slide(seq, rows);
            var handle = GCHandle.Alloc(ids, GCHandleType.Pinned);
            try
            {
                Check(Native.amqe_upload(_engine, _tokens, handle.AddrOfPinnedObject() + start * 4, (nuint)(rows * 4)), "tokens");
            }
            finally
            {
                handle.Free();
            }
            // A pass from or keeping a trainer's kept residual (GpuEngine.LoraLower.cs) feeds no block drafter's or
            // attached drafter's caches: the trainer's sequence never drafts (LowerUndrafted).
            bool drafting = _toLayer >= _layers.Length && (_mtp is not null ? seq.MtpValid : _drafter is not null && start + rows == ids.Length && _lowerLayer < 0);
            _probeFrom = QueryProbe is null && BlockListProbe is null ? -1 : seq.Position;
            try
            {
                if (_massOut != IntPtr.Zero)
                {
                    Check(Native.amqe_set_attention_mass(_engine, _massOut, _massScratch, _massSplits), "attention mass");
                }
                _tapping = _lowerLayer < 0 && _toLayer >= _layers.Length && (BlockReaches(seq.Position + rows, promptEnd) || (BlockTapProbe is not null && _block is not null));
                // Before the prompt's end, and at it when only the state is wanted, the last residual has no reader.
                bool ends = start + rows == ids.Length;
                if (_onlineCapture is { } capture) capture.Position = seq.Position;
                SeeWhole([0], [rows]);
                using var few = FewRows(rows);
                Forward(new[] { seq }, rows, head: produceLogits && ends, hidden: drafting, images: seq.Images is not null,
                    unread: !ends || (!produceLogits && !_keepHidden));
                if (!produceLogits && _keepHidden && start + rows == ids.Length)
                {
                    KeepHeadRows(_x + (rows - 1) * _resWidth * 4, 1);
                }
                if (_tapping)
                {
                    ProbeBlockTaps(seq.Position, rows);
                    BlockCatchUp(seq, 0, seq.Position, rows);
                }
            }
            finally
            {
                _tapping = false;
                _reaching = false;
                _probeFrom = -1;
                if (_massOut != IntPtr.Zero)
                {
                    Check(Native.amqe_set_attention_mass(_engine, IntPtr.Zero, IntPtr.Zero, 0), "attention mass");
                }
            }
            if (drafting)
            {
                seq.VerifySegStart = 0;   // a prompt's rows are this sequence's alone
                CatchUp(seq, seq.Position, rows);
            }
            seq.Position += rows;
        }
        if (_lowerLayer >= 0 && _mtp is null && HasDrafter)
        {
            seq.MtpValid = false;   // its drafter's caches were not fed these rows (LowerUndrafted)
        }
        Check(Native.amqe_sync(_engine), "prefill");
        seq.VerifyRows = 0;
        if (started != 0)
        {
            tuner!.Observe(System.Diagnostics.Stopwatch.GetTimestamp() - started);
        }
        return produceLogits && _onlineCapture is null ? ReadLogits(0, fromDevice: true) : [];
    }

    // ── speculative decoding ────────────────────────────────────────────────

    /// <summary>
    /// The chosen next token and drafts after it, as rows at the sequence's
    /// position in one pass: row i's logits (<see cref="HostLogits"/>(i)) are
    /// the next token's after <paramref name="tokens"/>[0..i]. With
    /// <see cref="RowInvariant"/> each row equals what a <see cref="Step(int)"/>
    /// there gives, so drafts the model would have chosen are free tokens.
    /// <see cref="Accept"/> then keeps the rows whose drafts held.
    /// </summary>
    public void Verify(GpuSequence seq, ReadOnlySpan<int> tokens)
    {
        NotReadout("a verify");
        if (_visits is not null)
        {
            throw NotOnVisits("a verify");
        }
        if (_shard is not null)
        {
            ShardVerify(seq, tokens);
            return;
        }
        Live(seq);
        int n = tokens.Length;
        if (n < 1 || n > MaxDrafts + 1)
        {
            throw new ArgumentException($"a verify takes 1 to {MaxDrafts + 1} rows");
        }
        if (EnsureKv(seq, seq.Position + n + MaxDrafts))
        {
            _graphReady = false;
        }
        EnsureSnapshots(seq, n - 1);
        Slide(seq, n);
        for (int i = 0; i < n; i++)
        {
            Marshal.WriteInt32(_hostToken, i * 4, tokens[i]);
        }
        bool drafting = _drafter is not null || (_mtp is not null && seq.MtpValid);
        _tapping = _block is not null;
        try
        {
            void LaunchVerify()
            {
                Check(Native.amqe_copy_async(_engine, _tokens, _hostToken, (nuint)(n * 4), 1), "tokens");
                Forward(new[] { seq }, n, head: true, allRows: true, hidden: drafting, snap: n > 1);
                if (_onlineCapture is null)
                    Check(Native.amqe_copy_async(_engine, _hostLogits, _logits, (nuint)((long)n * _vocab * 4), 2), "logits");
            }
            if (_onlineCapture is null)
                Pass(seq, n + (drafting ? 16 : 0) + (_tapping ? BlockVerifyKeys : 0), LaunchVerify);
            else
                LaunchVerify();
        }
        finally
        {
            _tapping = false;
        }
        Check(Native.amqe_sync(_engine), "verify");
        seq.VerifyFrom = seq.Position;
        seq.VerifyRows = n;
        seq.VerifySegStart = 0;
        seq.Position += n;
        _rowMap = null;
        _lastRows = n;
        Kept(n);
    }

    /// <summary>Keeps the first <paramref name="rows"/> rows of the last
    /// <see cref="Verify"/>: the sequence stands after them, its recurrent
    /// state as it was there, and the drafter catches up on them.</summary>
    public void Accept(GpuSequence seq, int rows)
    {
        if (_visits is not null)
        {
            throw NotOnVisits("accepting drafts");
        }
        Live(seq);
        int n = seq.VerifyRows;
        if (n == 0 || rows < 1 || rows > n)
        {
            throw new ArgumentException($"accept 1 to {n} rows of the last verify");
        }
        if (rows < n)
        {
            // Every layer's state and history in one launch: apart, the copies' calls take the host
            // longer than the device takes to move them.
            List<IntPtr> to = [], from = [];
            List<nuint> sizes = [];
            List<IntPtr> states = [], snaps = [];
            List<int> shapes = [];
            void Restore(IntPtr dst, IntPtr snap, long size)
            {
                to.Add(dst);
                from.Add(snap + (nint)((rows - 1) * size));
                sizes.Add((nuint)size);
            }
            for (int i = 0; i < seq.Slots; i++)
            {
                if (seq.State[i] == IntPtr.Zero)
                {
                    continue;
                }
                long cb = Slot(i).ConvHistoryBytes;
                states.Add(seq.State[i]);
                snaps.Add(seq.SnapState![i]);
                shapes.AddRange(GdnShape(Slot(i)));
                if (seq.Conv[i] != IntPtr.Zero)
                {
                    Restore(seq.Conv[i], seq.SnapConv![i], cb);
                }
            }
            for (int i = 0; i < seq.Slots; i++)
            {
                if (seq.NgramTok[i] == IntPtr.Zero)
                {
                    continue;
                }
                var ng = Slot(i).Ngram!;
                Restore(seq.NgramTok[i], seq.SnapNgramTok![i], ng.TokBytes);
                Restore(seq.NgramConv[i], seq.SnapNgramConv![i], ng.ConvBytes);
            }
            if (states.Count > 0)
            {
                Check(Native.amqe_gdn_restore(_engine, [.. states], [.. snaps], [.. shapes], states.Count, rows), "accept");
            }
            Check(Native.amqe_copy_many(_engine, [.. to], [.. from], [.. sizes], to.Count), "accept");
            Check(Native.amqe_set_int(_engine, seq.Pos, seq.VerifyFrom + rows), "accept");
            if (seq.WinPos != IntPtr.Zero)
            {
                Check(Native.amqe_set_int(_engine, seq.WinPos, seq.VerifyFrom + rows - seq.WinBase), "accept");
            }
            seq.Position = seq.VerifyFrom + rows;
        }
        if (_drafter is null && _mtp is not null && seq.MtpValid && ReplaysMtp && seq.VerifySegStart == 0 && seq.VerifyFrom > 0)
        {
            // A lone verify's rows (or a segmented verify's first sequence's, at the same offsets).
            Pass(seq, rows + MtpCatchUpKeys, () => MtpCatchUpRun(seq, rows), onRepeat: true);
        }
        else if (_block is not null)
        {
            BlockCatchUp(seq, seq.VerifySegStart, seq.VerifyFrom, rows, capture: true);
        }
        else if (_drafter is not null || (_mtp is not null && seq.MtpValid))
        {
            CatchUp(seq, seq.VerifyFrom, rows);
        }
        seq.VerifyRows = 0;
        if (_shard is not null)
        {
            Mirror(TpCallKind.Accept, seq, rows);
        }
    }

    /// <summary>
    /// Verifies each sequence's rows — its chosen token then its drafts — in ONE segmented
    /// pass: the projections, the experts and the head read every weight once for all of them,
    /// while attention, the indexer, Gated DeltaNet and the n-gram run per sequence over its own
    /// cache and state (<see cref="PrefillMany"/> for prompts). Each sequence stands after its
    /// rows, its snapshots kept for <see cref="Accept"/>; row <c>r</c> of sequence <c>s</c> is
    /// <see cref="HostLogits"/>(<c>VerifySegStart_s + r</c>). Where a shared pass is not available
    /// (a looped or distributed model, a probe, one sequence) it verifies them one at a time.
    /// </summary>
    public void VerifyMany(IReadOnlyList<GpuSequence> seqs, IReadOnlyList<int[]> tokens)
    {
        if (seqs.Count != tokens.Count)
        {
            throw new ArgumentException("one row-set per sequence");
        }
        if (seqs.Count < 2 || seqs.Count > MaxBatch || _visits is not null || _shard is not null ||
            SelectionProbe is not null || RoutingTap is not null || QueryProbe is not null || BlockListProbe is not null ||
            ResidualTap is not null || MixerInputTap is not null || _massOut != IntPtr.Zero ||
            _keepHidden || _allHidden is not null || _gramLayer >= 0 || seqs.Distinct().Count() != seqs.Count)
        {
            for (int s = 0; s < seqs.Count; s++)
            {
                Verify(seqs[s], tokens[s]);
            }
            return;
        }
        if (LoopOrder(seqs.ToArray(), out var order) is var ordered && order is not null)
        {
            _rowMap = RowsAsked(order, tokens);
            (seqs, tokens) = (ordered, order.Select(i => tokens[i]).ToArray());
        }
        else
        {
            _rowMap = null;
        }
        int count = seqs.Count, rows = 0;
        var start = new int[count];
        var segRows = new int[count];
        for (int s = 0; s < count; s++)
        {
            if (tokens[s].Length < 1 || tokens[s].Length > MaxDrafts + 1)
            {
                throw new ArgumentException($"a verify takes 1 to {MaxDrafts + 1} rows");
            }
            start[s] = rows;
            segRows[s] = tokens[s].Length;
            rows += segRows[s];
        }
        bool drafting = _drafter is not null || _mtp is not null;
        for (int s = 0; s < count; s++)
        {
            var seq = seqs[s];
            Live(seq);
            if (EnsureKv(seq, seq.Position + segRows[s] + MaxDrafts))
            {
                _graphReady = false;
            }
            EnsureSnapshots(seq, segRows[s] - 1);
            ChooseRope(seq, segRows[s]);
            Slide(seq, segRows[s]);
        }
        var ids = new int[rows];
        for (int s = 0; s < count; s++)
        {
            tokens[s].CopyTo(ids, start[s]);
        }
        var batch = seqs.ToArray();
        bool recorded = rows <= MaxBatch && _steering is null && !NgramOnHost;
        LastPassReplayed = true;   // PassMany says otherwise when it has to record
        if (recorded)
        {
            Marshal.Copy(ids, 0, _hostToken, rows);
        }
        else
        {
            var handle = GCHandle.Alloc(ids, GCHandleType.Pinned);
            try
            {
                Check(Native.amqe_upload(_engine, _tokens, handle.AddrOfPinnedObject(), (nuint)(rows * 4)), "tokens");
            }
            finally
            {
                handle.Free();
            }
            _graphReady = false;   // the next plain step re-captures
        }
        _segStart = start;
        _segRows = segRows;
        _tapping = _block is not null;
        void Run()
        {
            Forward(batch, rows, head: true, allRows: true, hidden: drafting, snap: true);
            Check(Native.amqe_copy_async(_engine, _hostLogits, _logits, (nuint)((long)rows * _vocab * 4), 2), "logits");
        }
        try
        {
            if (recorded)
            {
                PassMany(batch, segRows, () =>
                {
                    Check(Native.amqe_copy_async(_engine, _tokens, _hostToken, (nuint)(rows * 4), 1), "tokens");
                    Run();
                });
            }
            else
            {
                Run();
            }
        }
        finally
        {
            _tapping = false;
            _segStart = _segRows = null;
        }
        Check(Native.amqe_sync(_engine), "verify many");
        for (int s = 0; s < count; s++)
        {
            var seq = seqs[s];
            seq.VerifyFrom = seq.Position;
            seq.VerifyRows = segRows[s];
            seq.VerifySegStart = start[s];
            seq.Position += segRows[s];
        }
        _lastRows = rows;
        Kept(rows);
    }

    /// <summary>
    /// Up to <paramref name="count"/> draft tokens to follow
    /// <paramref name="token"/> (the token chosen after the sequence's last
    /// position), from the MTP drafter, greedily, each fed back for the next.
    /// Empty without a drafter, or when the drafter has not kept up with the
    /// sequence (a batch step passes an MTP layer by; a block drafter reads it later). The sequence itself is unchanged.
    /// </summary>
    public int[] Draft(GpuSequence seq, int token, int count)
    {
        if (_visits is not null)
        {
            throw NotOnVisits("a draft");
        }
        Live(seq);
        count = Math.Min(count, MaxDrafts);
        if (_block is not null)
        {
            CommitWaitingTaps(seq, seq.Position);
        }
        if (!HasDrafter || !seq.MtpValid || seq.Position < 1 || count < 1)
        {
            return Array.Empty<int>();
        }
        if (EnsureKv(seq, seq.Position + count + MaxDrafts + 1))
        {
            _graphReady = false;
        }
        if (_block is not null)
        {
            Marshal.WriteInt32(_hostDrafts, DraftTokenAt, token);
            BlockDraft(seq);
        }
        else if (_drafter is not null)
        {
            Marshal.WriteInt32(_hostDrafts, DraftTokenAt, token);
            if (_embed is null)
            {
                DraftShared(seq, count);   // a distributed coordinator reading rows on the host between drafts: not captured
            }
            else
            {
                Pass(seq, count + 32, () => DraftShared(seq, count));
            }
        }
        else if (ReplaysMtp)
        {
            Marshal.WriteInt32(_hostDrafts, DraftTokenAt, token);   // copied in by the pass
            Pass(seq, count + MtpDraftKeys, () => MtpDraftRun(seq, count), onRepeat: true);
        }
        else
        {
            Check(Native.amqe_set_int(_engine, _mtpTok, token), "draft");
            if (_embed is null)
            {
                Marshal.WriteInt32(_hostDrafts, DraftTokenAt, token);   // the first draft's lookup on the host
            }
            for (int i = 0; i < count; i++)
            {
                MtpPass(seq, 1, _mtpTok + i * 4, i == 0 ? seq.MtpPending : _mtpH, IntPtr.Zero, seq.Position - 1 + i,
                    draftTo: _drafts + i * 4, nextToken: _mtpTok + (i + 1) * 4, hostTokens: i == 0 ? _hostDrafts + DraftTokenAt : IntPtr.Zero);
            }
        }
        Check(Native.amqe_copy_async(_engine, _hostDrafts, _drafts, 2 * MaxDrafts * 4, 2), "draft");
        Check(Native.amqe_sync(_engine), "draft");
        var drafts = new int[count];
        Marshal.Copy(_hostDrafts, drafts, 0, count);
        DraftShares = new float[count];
        Marshal.Copy(_hostDrafts + MaxDrafts * 4, DraftShares, 0, count);
        return drafts;
    }

    /// <summary>The drafter over the main rows just run at positions
    /// <paramref name="from"/>.., whose tokens are in <c>_tokens</c> and whose
    /// final-normed hidden states are in <c>_hfin</c>: pairs (hidden at p − 1,
    /// token at p) fill its cache at p − 1, and the last row's hidden state
    /// waits for the token chosen after it.</summary>
    private void CatchUp(GpuSequence seq, int from, int rows)
    {
        // A batched verify holds every sequence's rows in one pass: this sequence's
        // segment starts at VerifySegStart (0 for a lone verify or a prompt).
        int o = seq.VerifySegStart;
        IntPtr tokens = _tokens + (nint)(o * 4);
        IntPtr hfin = _hfin + (nint)((long)o * MtpWidth * 4);
        if (_drafter is not null)
        {
            seq.MtpValid = true;   // it reads the model's caches and has nothing of its own to fill
        }
        else if (_mtp!.Layer is null)
        {
            // No layer, so no cache to fill: only the last hidden state is kept, below.
        }
        else if (from == 0)
        {
            if (rows > 1)
            {
                MtpPass(seq, rows - 1, tokens + 4, hfin, hfin + MtpWidth * 4, 0, hostTokens: HostTokens((o + 1) * 4));
            }
        }
        else
        {
            MtpPass(seq, rows, tokens, seq.MtpPending, hfin, from - 1, hostTokens: HostTokens(o * 4));
        }
        Check(Native.amqe_copy_async(_engine, seq.MtpPending, hfin + (nint)((long)(rows - 1) * MtpWidth * 4), (nuint)(MtpWidth * 4), 3), "mtp");
    }

    /// <summary>Whether the MTP drafter's draft runs and its catch-ups after an <see cref="Accept"/>
    /// are recorded once per sequence and count and replayed as one launch
    /// (<c>AMQL_DRAFT_GRAPHS=0</c> launches every kernel of them each time, as before).</summary>
    public bool DraftGraphs
    {
        get;
        set
        {
            if (field != value)
            {
                field = value;
                DropPasses();
            }
        }
    } = Environment.GetEnvironmentVariable("AMQL_DRAFT_GRAPHS")?.Trim() is not "0";

    /// <summary>Whether the MTP drafter's runs go through <see cref="Pass"/>: not where the host
    /// takes part mid-run (a distributed coordinator's lookups and links, an n-gram table read
    /// on the host), nor under a probe or tap that reads the device as the pass runs.</summary>
    private bool ReplaysMtp => DraftGraphs && _mtp is not null && _embed is not null && _shard is null && !NgramOnHost &&
        SelectionProbe is null && RoutingTap is null && QueryProbe is null && BlockListProbe is null && ResidualTap is null && MixerInputTap is null &&
        _massOut == IntPtr.Zero && _gramLayer < 0;

    /// <summary>The drafter's position block from the sequence's, on the device: its position
    /// <paramref name="by"/> from the sequence's, and (the multi-stream drafter) its rotary offset.
    /// What <see cref="MtpPass"/> otherwise writes from the host, so a recorded run reads the
    /// position the sequence stands at when it is replayed.</summary>
    private void MtpPositionFromSequence(GpuSequence seq, int by)
    {
        Check(Native.amqe_copy_async(_engine, seq.MtpPos, seq.Pos, 4, 3), "mtp position");
        Check(Native.amqe_advance(_engine, seq.MtpPos, by), "mtp position");
        if (_mtp!.Streams)
        {
            Check(Native.amqe_copy_async(_engine, seq.MtpPos + 12, seq.Pos + 12, 4, 3), "mtp rope offset");
        }
    }

    /// <summary><paramref name="count"/> drafts after the token staged at <c>_hostDrafts</c>, with
    /// every value that changes between calls read on the device: the token copied in from the
    /// pinned stage, the positions from the sequence's own (see <see cref="Pass"/>).</summary>
    private void MtpDraftRun(GpuSequence seq, int count)
    {
        Native.amqe_set_pdl(Fp4Matrices == 0 ? 1 : 0);   // as a decode-sized pass sets it, whatever ran last
        Check(Native.amqe_copy_async(_engine, _mtpTok, _hostDrafts + DraftTokenAt, 4, 1), "draft");
        MtpPositionFromSequence(seq, -1);   // the first draft pairs at the sequence's last position
        for (int i = 0; i < count; i++)
        {
            if (i > 0)
            {
                Check(Native.amqe_advance(_engine, seq.MtpPos, 1), "mtp position");
            }
            MtpPass(seq, 1, _mtpTok + i * 4, i == 0 ? seq.MtpPending : _mtpH, IntPtr.Zero, seq.Position - 1 + i,
                draftTo: _drafts + i * 4, nextToken: _mtpTok + (i + 1) * 4, posOnDevice: true);
        }
    }

    /// <summary><see cref="CatchUp"/> after <see cref="Accept"/> kept <paramref name="rows"/> rows
    /// of a verify whose rows start at <c>_tokens</c> and <c>_hfin</c>: the sequence's position on
    /// the device already stands after them, so the drafter's first pair sits rows + 1 before it.</summary>
    private void MtpCatchUpRun(GpuSequence seq, int rows)
    {
        Native.amqe_set_pdl(Fp4Matrices == 0 ? 1 : 0);
        if (_mtp!.Layer is not null)
        {
            MtpPositionFromSequence(seq, -(rows + 1));
            MtpPass(seq, rows, _tokens, seq.MtpPending, _hfin, seq.VerifyFrom - 1, posOnDevice: true);
        }
        Check(Native.amqe_copy_async(_engine, seq.MtpPending, _hfin + (nint)((long)(rows - 1) * MtpWidth * 4), (nuint)(MtpWidth * 4), 3), "mtp");
    }

    /// <summary>One drafter pass over <paramref name="rows"/> pairs at
    /// positions <paramref name="pos"/>..: row r pairs the token at
    /// <paramref name="tokens"/>[r] with a hidden state, <paramref name="hidden0"/>
    /// for row 0 and <paramref name="hiddenRest"/>[r − 1] after. With
    /// <paramref name="draftTo"/>, the last row goes on through the drafter's norm
    /// and the head, and its argmax is written there and to <paramref name="nextToken"/>,
    /// its normed hidden state to <c>_mtpH</c>.</summary>
    /// <param name="hostTokens">The tokens on the host, for a distributed coordinator that looks
    /// the embedding up there (zero: read back from <paramref name="tokens"/> when needed).</param>
    /// <param name="posOnDevice">The drafter's position block already holds <paramref name="pos"/>
    /// (<see cref="MtpPositionFromSequence"/>): nothing is written from the host, and <paramref name="pos"/>
    /// is only the host's note of it, which passes of up to 8 rows do not read.</param>
    private void MtpPass(GpuSequence seq, int rows, IntPtr tokens, IntPtr hidden0, IntPtr hiddenRest, int pos,
        IntPtr draftTo = default, IntPtr nextToken = default, IntPtr hostTokens = default, bool posOnDevice = false)
    {
        var m = _mtp!;
        if (posOnDevice && rows > MaxDrafts + 1)
        {
            throw new InvalidOperationException($"a drafter pass of {rows} rows reads its position on the host");
        }
        if (m.Streams)
        {
            MtpStreamsPass(m, seq, rows, tokens, hidden0, hiddenRest, pos, draftTo, nextToken, hostTokens, posOnDevice);
            return;
        }
        int h = _hidden;
        long ld = 2L * h;
        EmbedRows(tokens, hostTokens, rows, _hn, "mtp embed");   // amqe_embed over the device table, or rows read on the host
        Check(Native.amqe_norm(_engine, _hn, h, _cat, ld, rows, h, m.PreEmbed.W, m.PreEmbed.Off, m.PreEmbed.B, m.PreEmbed.Eps, m.PreEmbed.Kind), "mtp norm");
        Check(Native.amqe_norm(_engine, hidden0, h, _cat + h * 4, ld, 1, h, m.PreHidden.W, m.PreHidden.Off, m.PreHidden.B, m.PreHidden.Eps, m.PreHidden.Kind), "mtp norm");
        if (rows > 1)
        {
            Check(Native.amqe_norm(_engine, hiddenRest, h, _cat + (nint)(ld * 4) + h * 4, ld, rows - 1, h,
                m.PreHidden.W, m.PreHidden.Off, m.PreHidden.B, m.PreHidden.Eps, m.PreHidden.Kind), "mtp norm");
        }
        Linear(m.Fc!, _cat, (int)ld, rows, _x, h, IntPtr.Zero);
        if (m.Layer is not null)
        {
            if (!posOnDevice)
            {
                Check(Native.amqe_set_int(_engine, seq.MtpPos, pos), "mtp position");
            }
            Layer(m.Layer, -1, new[] { seq }, rows, new KvTarget(seq.MtpK, seq.MtpV, seq.MtpPos, pos), snap: false);
        }
        if (draftTo != IntPtr.Zero)
        {
            Check(Native.amqe_norm(_engine, _x + (nint)((long)(rows - 1) * h * 4), h, _mtpH, h, 1, h,
                m.Norm.W, m.Norm.Off, m.Norm.B, m.Norm.Eps, m.Norm.Kind), "mtp norm");
            DraftHeadRows();   // the shared head's first DraftVocab rows; a divided head's over the links
            Check(Native.amqe_draft_pick(_engine, _mtpLogits, DraftVocab, draftTo, nextToken, draftTo + MaxDrafts * 4), "mtp argmax");
        }
    }

    /// <summary><see cref="MtpPass"/> for the multi-stream drafter (<see cref="MtpDevice.Streams"/>): row r's
    /// streams are <c>fc_hidden</c> of each of its hidden streams (normed over all of them together)
    /// plus <c>fc_embedding</c> of its token's normed embedding, then the drafter's layer over them.
    /// A draft keeps the last row's streams in <c>_mtpH</c> for the next and reads them through the
    /// drafter's mixer into <c>_mtpRead</c> for the head.</summary>
    private void MtpStreamsPass(MtpDevice m, GpuSequence seq, int rows, IntPtr tokens, IntPtr hidden0, IntPtr hiddenRest, int pos,
        IntPtr draftTo, IntPtr nextToken, IntPtr hostTokens, bool posOnDevice)
    {
        int h = _hidden, w = _resWidth;
        IntPtr normedEmbed = _cat, normedStreams = _cat + (nint)((long)rows * h * 4), embed = normedStreams + (nint)((long)rows * w * 4);
        EmbedRows(tokens, hostTokens, rows, _hn, "mtp embed");
        Check(Native.amqe_norm(_engine, _hn, h, normedEmbed, h, rows, h, m.PreEmbed.W, m.PreEmbed.Off, m.PreEmbed.B, m.PreEmbed.Eps, m.PreEmbed.Kind), "mtp norm");
        Linear(m.FcEmbed!, normedEmbed, h, rows, embed, h, IntPtr.Zero, what: "mtp embedding");
        Check(Native.amqe_norm(_engine, hidden0, w, normedStreams, w, 1, w, m.PreHidden.W, m.PreHidden.Off, m.PreHidden.B, m.PreHidden.Eps, m.PreHidden.Kind), "mtp norm");
        if (rows > 1)
        {
            Check(Native.amqe_norm(_engine, hiddenRest, w, normedStreams + (nint)((long)w * 4), w, rows - 1, w,
                m.PreHidden.W, m.PreHidden.Off, m.PreHidden.B, m.PreHidden.Eps, m.PreHidden.Kind), "mtp norm");
        }
        // Every stream of every row through the same projection: [rows x streams] rows of hidden.
        Linear(m.FcHidden!, normedStreams, h, rows * _streams, _x, h, IntPtr.Zero, what: "mtp hidden");
        Check(Native.amqe_hyper_write(_engine, _x, w, embed, _mtpOnes, rows, _streams, h), "mtp streams");
        if (!posOnDevice)
        {
            Check(Native.amqe_set_int(_engine, seq.MtpPos, pos), "mtp position");
            Check(Native.amqe_set_int(_engine, seq.MtpPos + 12, seq.RopeDelta), "mtp rope offset");
        }
        Layer(m.Layer!, -1, new[] { seq }, rows, new KvTarget(seq.MtpK, seq.MtpV, seq.MtpPos, pos, seq.MtpIxKeys, seq.MtpIxBlocks), snap: false);
        if (draftTo != IntPtr.Zero)
        {
            Check(Native.amqe_copy_async(_engine, _mtpH, _x + (nint)((long)(rows - 1) * w * 4), (nuint)(w * 4), 3), "mtp streams");
            HyperRead(m.Mixer!, _mtpH, 1, _mtpRead, _hyInj);
            DraftHeadRows();
            Check(Native.amqe_draft_pick(_engine, _mtpLogits, DraftVocab, draftTo, nextToken, draftTo + MaxDrafts * 4), "mtp argmax");
        }
    }

    /// <summary>Frees what a sequence needs only while it generates: the recurrent-state
    /// snapshots its verify passes write (a copy of every Gated DeltaNet layer's state, and
    /// what each row did to it). A sequence kept for its prefix needs its state at the mark, not these;
    /// the next verify allocates them again.</summary>
    public void Slim(GpuSequence seq)
    {
        if (seq.SnapRows == 0 || _shard is not null)
        {
            return;
        }
        Check(Native.amqe_sync(_engine), "slim");
        void FreeAll(IntPtr[]? ptrs)
        {
            if (ptrs is null)
            {
                return;
            }
            for (int i = 0; i < ptrs.Length; i++)
            {
                if (ptrs[i] != IntPtr.Zero)
                {
                    Free(ptrs[i]);
                    ptrs[i] = IntPtr.Zero;
                }
            }
        }
        FreeAll(seq.SnapState);
        FreeAll(seq.SnapConv);
        FreeAll(seq.SnapNgramTok);
        FreeAll(seq.SnapNgramConv);
        seq.SnapRows = 0;
        _graphReady = false;
    }

    private static int[] GdnShape(LayerDevice l) =>
        l.Plan.LinearAttention is { } lin ? [lin.NumKHeads, lin.NumVHeads, lin.HeadKDim, lin.HeadVDim]
            : throw new InvalidOperationException("a recurrent state without its layer's plan");

    /// <summary>A layer's state before a verify, and what each of its rows does to it.</summary>
    private static long SnapStateBytes(LayerDevice l) =>
        GdnShape(l) is var s ? Native.amqe_gdn_snap_bytes(s[0], s[1], s[2], s[3]) : 0;

    /// <summary>Room to go back to the recurrent state after any of a verify's first
    /// <paramref name="rows"/> rows.</summary>
    private void EnsureSnapshots(GpuSequence seq, int rows)
    {
        // The arrays must exist even for a zero-row verify (a reply carrying no drafts):
        // the segmented pass reads snap[i] for every sequence, and a null array there is a
        // NullReferenceException. A zero element means "no snapshot", which the kernels accept.
        seq.SnapState ??= new IntPtr[seq.Slots];
        seq.SnapConv ??= new IntPtr[seq.Slots];
        seq.SnapNgramTok ??= new IntPtr[seq.Slots];
        seq.SnapNgramConv ??= new IntPtr[seq.Slots];
        if (rows <= seq.SnapRows)
        {
            return;
        }
        _graphReady = false;
        for (int i = 0; i < seq.Slots; i++)
        {
            if (seq.State[i] == IntPtr.Zero)
            {
                continue;
            }
            if (seq.SnapState[i] == IntPtr.Zero)
            {
                seq.SnapState[i] = Alloc(SnapStateBytes(Slot(i)));   // as large for any verify
            }
            if (seq.Conv[i] != IntPtr.Zero)
            {
                if (seq.SnapConv[i] != IntPtr.Zero)
                {
                    Free(seq.SnapConv[i]);
                }
                seq.SnapConv[i] = Alloc(rows * Slot(i).ConvHistoryBytes);
            }
        }
        for (int i = 0; i < seq.Slots; i++)
        {
            if (seq.NgramTok[i] == IntPtr.Zero)
            {
                continue;
            }
            var ng = Slot(i).Ngram!;
            if (seq.SnapNgramTok[i] != IntPtr.Zero)
            {
                Free(seq.SnapNgramTok[i]);
            }
            seq.SnapNgramTok[i] = Alloc(rows * ng.TokBytes);
            if (seq.SnapNgramConv[i] != IntPtr.Zero)
            {
                Free(seq.SnapNgramConv[i]);
            }
            seq.SnapNgramConv[i] = Alloc(rows * ng.ConvBytes);
        }
        seq.SnapRows = rows;
    }

    /// <summary>One token at the current position; returns its logits.</summary>
    public float[] Step(int token) => Step(new[] { _main }, new[] { token })[0];

    /// <summary>
    /// One token for each of up to <see cref="MaxBatch"/> sequences, in one pass:
    /// the projections and the head read every weight once for all of them, while
    /// attention and the recurrence run per sequence over its own state. Returns
    /// each sequence's logits, in order. The pass is captured as a graph and
    /// replayed while the same sequences step together.
    /// </summary>
    public float[][] Step(IReadOnlyList<GpuSequence> seqs, ReadOnlySpan<int> tokens)
    {
        StepInPlace(seqs, tokens);
        var logits = new float[seqs.Count][];
        for (int i = 0; i < logits.Length; i++)
        {
            logits[i] = HostLogits(i).ToArray();
        }
        return logits;
    }

    /// <summary>
    /// <see cref="Step(IReadOnlyList{GpuSequence}, ReadOnlySpan{int})"/> without copying the
    /// logits out: row i of the step is <see cref="HostLogits"/>(i), read where the device
    /// wrote it, until the next step on this engine. (A prefill writes elsewhere.)
    /// </summary>
    public void StepInPlace(IReadOnlyList<GpuSequence> seqs, ReadOnlySpan<int> tokens)
    {
        NotReadout("a step");
        if (_visits is not null)
        {
            if (seqs.Count != 1 || tokens.Length != 1)
            {
                DepthStepBatch(seqs, tokens);   // GpuEngine.VisitBatch.cs
                return;
            }
            Live(seqs[0]);
            DepthStep(seqs[0], tokens[0]);
            return;
        }
        if (_shard is not null)
        {
            ShardStep(seqs, tokens);
            return;
        }
        int b = seqs.Count;
        if (b < 1 || b > MaxBatch || tokens.Length != b)
        {
            throw new ArgumentException($"a step takes 1 to {MaxBatch} sequences, one token each");
        }
        if (seqs.Distinct().Count() != b)
        {
            throw new ArgumentException("a sequence can only step once per pass");
        }
        var batch = LoopOrder(seqs.ToArray(), out _rowMap);
        foreach (var seq in batch)
        {
            Live(seq);
            if (EnsureKv(seq, seq.Position + 1))
            {
                _graphReady = false;
            }
            Slide(seq, 1);
        }
        if (_graphFor is null || !_graphFor.SequenceEqual(batch))
        {
            _graphReady = false;
        }
        // Outside any capture: a changed image list rebuilds its axis table here (it syncs and
        // allocates), and a graph captured with the old table's address must not be replayed.
        foreach (var seq in batch)
        {
            if (PrepareRopeAxes(seq))
            {
                _graphReady = false;
            }
        }
        for (int i = 0; i < b; i++)
        {
            Marshal.WriteInt32(_hostToken, i * 4, tokens[_rowMap?[i] ?? i]);
        }
        if (_rowMap is { } order)
        {
            _rowMap = RowsAsked(order, null);
        }
        LastPassReplayed = _graphReady || NgramOnHost || SelectionProbe is not null || RoutingTap is not null;
        PrepareSteer(batch, b);   // before a capture or a replay: the graph reads the response table as it stands
        if (SelectionProbe is not null || RoutingTap is not null || NgramOnHost)
        {
            // The probe, or an n-gram table read from the host, waits for the
            // device inside the pass: the step runs uncaptured.
            if (b > 1)
            {
                UploadBatchTable(batch);
            }
            Check(Native.amqe_copy_async(_engine, _tokens, _hostToken, (nuint)(b * 4), 1), "token");
            _tapping = _block is not null;
            try
            {
                Forward(batch, b, head: true);
            }
            finally
            {
                _tapping = false;
            }
            Check(Native.amqe_copy_async(_engine, _hostLogits, _logits, (nuint)((long)b * _vocab * 4), 2), "logits");
            _graphReady = false;
        }
        else if (!_graphReady)
        {
            if (b > 1)
            {
                UploadBatchTable(batch);
            }
            Check(Native.amqe_capture_begin(_engine), "capture");
            _steerCapturing = true;
            _tapping = _block is not null;   // copied out in the graph, for KeepStepTaps below
            try
            {
                Check(Native.amqe_copy_async(_engine, _tokens, _hostToken, (nuint)(b * 4), 1), "token");
                Forward(batch, b, head: true);
                Check(Native.amqe_copy_async(_engine, _hostLogits, _logits, (nuint)((long)b * _vocab * 4), 2), "logits");
            }
            catch
            {
                Native.amqe_capture_end(_engine);
                Native.amqe_capture_drop(_engine);
                throw;
            }
            finally
            {
                _steerCapturing = false;
                _tapping = false;
            }
            Check(Native.amqe_capture_end(_engine), "capture");
            _graphReady = true;
            _graphFor = batch;
        }
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        if (SelectionProbe is null && RoutingTap is null && !NgramOnHost)
        {
            Check(Native.amqe_graph_launch_async(_engine), "step");
        }
        long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
        Check(Native.amqe_sync(_engine), "step");
        long t2 = System.Diagnostics.Stopwatch.GetTimestamp();
        foreach (var seq in batch)
        {
            seq.Position++;
            if (_block is null)
            {
                seq.MtpValid = false;   // the drafter did not see this step: it drafts again after a reset or rewind
            }
            seq.VerifyRows = 0;
        }
        if (_block is not null)
        {
            KeepStepTaps(batch);
        }
        _lastRows = b;
        Kept(b);
        if (Timing)
        {
            long t3 = System.Diagnostics.Stopwatch.GetTimestamp();
            _launchTicks += t1 - t0;
            _syncTicks += t2 - t1;
            _copyTicks += t3 - t2;
            if (++_timedSteps % 500 == 0)
            {
                double us(long t) => t * 1e6 / System.Diagnostics.Stopwatch.Frequency / _timedSteps;
                Console.Error.WriteLine($"gpu engine: {_timedSteps} steps of {b}, per step launch {us(_launchTicks):F1} us, " +
                                        $"wait {us(_syncTicks):F1} us, logits copy {us(_copyTicks):F1} us");
                _launchTicks = _syncTicks = _copyTicks = _timedSteps = 0;
            }
        }
    }

    private int _lastRows;

    /// <summary>Row <paramref name="row"/> of the last step's logits, in the pinned host
    /// buffer the device copied them to; valid until the next step on this engine.</summary>
    public unsafe ReadOnlySpan<float> HostLogits(int row)
    {
        if ((uint)row >= (uint)_lastRows)
        {
            throw new ArgumentOutOfRangeException(nameof(row), $"the last step had {_lastRows} rows");
        }
        return new ReadOnlySpan<float>((float*)(_hostLogits + (nint)((long)(_rowMap?[row] ?? row) * _vocab * 4)), _vocab);
    }

    private float[] ReadLogits(int row, bool fromDevice)
    {
        IntPtr host = fromDevice ? _hostPrefillLogits : _hostLogits;
        if (fromDevice)
        {
            Check(Native.amqe_download(_engine, _hostPrefillLogits, _logits, (nuint)((long)Scored * 4)), "logits");
        }
        var logits = GC.AllocateUninitializedArray<float>(Scored);
        Marshal.Copy(host + row * Scored * 4, logits, 0, Scored);
        return logits;
    }

    /// <summary>For tests: the decode splits and prompt keys a long cache's
    /// attention takes at a time, and the scratch bytes past which a prompt is
    /// taken so; 0 is the default. Set before an engine grows its caches.</summary>
    public static void SetAttentionSegments(int splits, int keys, long budget) =>
        Check(Native.amqe_set_attention_segments(splits, keys, budget), "attention segments");

    /// <summary>Says how long an empty sequence is to get, which settles
    /// whether it runs at a context extension's frequencies (no memory is taken;
    /// see <see cref="RopeExtendsBeyond"/>).</summary>
    public void Plan(GpuSequence seq, long positions)
    {
        if (_visits is not null)
        {
            return;   // no rotary to choose
        }
        Live(seq);
        ChooseRope(seq, positions);
        if (_shard is not null)
        {
            Mirror(TpCallKind.Plan, seq, (int)Math.Min(positions, int.MaxValue));
        }
    }

    /// <summary>Positions in each window <see cref="ReadAttention"/> reports.</summary>
    public static int AttentionWindow => Native.amqe_attention_split_keys();

    /// <summary>
    /// Reads the tokens on, one at a time, and returns where the softmax layers'
    /// attention went as they were read: for each window of
    /// <see cref="AttentionWindow"/> positions from the start, the share of
    /// attention it took, summed over the tokens, layers and heads. The last
    /// token's logits come back too.
    /// </summary>
    public (float[] Mass, float[] Logits) ReadAttention(GpuSequence seq, ReadOnlySpan<int> tokens)
    {
        RefuseDistributed("reading attention");
        if (_visits is not null)
        {
            throw NotOnVisits("reading attention");
        }
        Live(seq);
        int end = seq.Position + tokens.Length;
        Reserve(seq, end);
        int splits = Splits(seq);
        var mass = Alloc(splits * 4L);
        IntPtr scratch = IntPtr.Zero;
        try
        {
            scratch = Alloc(_maxHeads * (2L * splits + 2) * 4);
            Check(Native.amqe_memset(_engine, mass, 0, (nuint)(splits * 4L)), "attention mass");
            _massOut = mass;
            _massScratch = scratch;
            _massSplits = splits;
            var logits = Array.Empty<float>();
            for (int i = 0; i < tokens.Length; i++)
            {
                logits = Prefill(seq, tokens.Slice(i, 1));
            }
            var host = new float[splits];
            var handle = GCHandle.Alloc(host, GCHandleType.Pinned);
            try
            {
                Check(Native.amqe_download(_engine, handle.AddrOfPinnedObject(), mass, (nuint)(splits * 4L)), "attention mass");
            }
            finally
            {
                handle.Free();
            }
            return (host, logits);
        }
        finally
        {
            _massOut = IntPtr.Zero;
            Check(Native.amqe_sync(_engine), "attention mass");
            Free(mass);
            if (scratch != IntPtr.Zero)
            {
                Free(scratch);
            }
        }
    }

    private IntPtr _massOut, _massScratch;
    private int _massSplits;

    /// <summary>Makes a sequence's KV caches long enough for
    /// <paramref name="positions"/> positions, so reading up to there does not
    /// grow them step by step. An empty sequence that is to go past the trained
    /// length of an extended model takes the extended rotary frequencies here.
    /// Throws when the device has no room.</summary>
    public void Reserve(GpuSequence seq, int positions)
    {
        if (_visits is not null)
        {
            Live(seq);
            DepthRoom(seq, positions);
            return;
        }
        Unpack(seq, positions);
        Live(seq);
        ChooseRope(seq, positions);
        if (EnsureKv(seq, positions))
        {
            _graphReady = false;
        }
        if (_shard is not null)
        {
            Mirror(TpCallKind.Reserve, seq, positions);
        }
    }

    /// <summary>Grows a sequence's KV caches to hold <paramref name="needed"/> rows;
    /// true when buffers moved (a captured graph is then stale).</summary>
    private bool EnsureKv(GpuSequence seq, int needed)
    {
        if (needed <= seq.KvCapacity)
        {
            return false;
        }
        int capacity = GrownCapacity(seq.KvCapacity, needed);
        for (int i = 0; i < seq.Slots; i++)
        {
            if (Slot(i).Plan.Attention is not { } attn)
            {
                continue;
            }
            long bytes = LayerBytes(i, capacity, seq);
            if (seq.K[i] != IntPtr.Zero && bytes == LayerBytes(i, seq.KvCapacity, seq))
            {
                continue;   // a windowed cache already as long as it gets
            }
            var (k, v) = AllocPair(bytes);
            if (seq.K[i] != IntPtr.Zero)
            {
                long used = Windowed(i) ? WinBytes(i, seq.Position - seq.WinBase) : KvBytes(i, seq.Position, seq);
                if (used > 0)
                {
                    Check(Native.amqe_copy_async(_engine, k, seq.K[i], (nuint)used, 3), "kv grow");
                    Check(Native.amqe_copy_async(_engine, v, seq.V[i], (nuint)used, 3), "kv grow");
                }
                Check(Native.amqe_sync(_engine), "kv grow");
                Free(seq.K[i]);
                Free(seq.V[i]);
            }
            seq.K[i] = k;
            seq.V[i] = v;
        }
        if (_mtp is not null)
        {
            long bytes = MtpKvBytes(capacity, seq);
            var (k, v) = AllocPair(bytes);
            if (seq.MtpK != IntPtr.Zero)
            {
                long used = MtpKvBytes(seq.Position, seq);
                if (used > 0)
                {
                    Check(Native.amqe_copy_async(_engine, k, seq.MtpK, (nuint)used, 3), "kv grow");
                    Check(Native.amqe_copy_async(_engine, v, seq.MtpV, (nuint)used, 3), "kv grow");
                }
                Check(Native.amqe_sync(_engine), "kv grow");
                Free(seq.MtpK);
                Free(seq.MtpV);
            }
            seq.MtpK = k;
            seq.MtpV = v;
        }
        GrowIndex(seq, capacity);   // a block-sparse indexer's rows (GpuEngine.Indexed.cs); nothing without one
        seq.KvCapacity = capacity;
        // The decode attention's partial softmaxes: one slice per
        // amqe_attention_split_keys keys of capacity, for up to 8 query rows,
        // sized for the longest sequence (they run one after another).
        if (_maxHeads > 0 && PartSlots(seq) > _attnPartSplits)
        {
            Check(Native.amqe_sync(_engine), "kv grow");
            // The new one first: with no room for it the old one still stands.
            int slots = PartSlots(seq);
            var part = Alloc(8L * _maxHeads * slots * (_maxHeadDim + 2) * 4);
            if (_attnPart != IntPtr.Zero)
            {
                Free(_attnPart);
            }
            _attnPart = part;
            _attnPartSplits = slots;
        }
        return true;
    }

    /// <summary>Writes the batch's pointers where the batched kernels read them:
    /// for layer i and kind k, MaxBatch pointers at (i·TableKinds + k)·MaxBatch.
    /// The captured graph reads this table, so it is written before each capture.</summary>
    private void UploadBatchTable(GpuSequence[] batch)
    {
        var table = new long[SlotCount * TableKinds * MaxBatch];
        for (int i = 0; i < SlotCount; i++)
        {
            for (int r = 0; r < batch.Length && i < batch[r].Slots; r++)   // (most passes first: LoopOrder)
            {
                int at = i * TableKinds * MaxBatch + r;
                table[at] = batch[r].K[i];
                table[at + MaxBatch] = batch[r].V[i];
                table[at + 2 * MaxBatch] = PosOf(batch[r], i);
                table[at + 3 * MaxBatch] = batch[r].State[i];
                table[at + 4 * MaxBatch] = batch[r].Conv[i];
                table[at + 5 * MaxBatch] = InvFreq(Slot(i), batch[r]);
            }
        }
        var handle = GCHandle.Alloc(table, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, _batchTable, handle.AddrOfPinnedObject(), (nuint)(table.Length * 8)), "batch table");
        }
        finally
        {
            handle.Free();
        }
        UploadIndexTable(batch);   // nothing without a block-sparse indexer
        UploadNgramTable(batch);   // nothing without an n-gram embedding
    }

    private IntPtr Table(int layer, int kind) => _batchTable + (layer * TableKinds + kind) * MaxBatch * 8;

    private const int GrowStep = 1 << 17;
    private const int LongGrowStep = 1 << 14;

    /// <summary>The capacity a KV cache of <paramref name="current"/> rows grows to for
    /// <paramref name="needed"/> rows: doubling to 128K rows, then to the next 16K rows.
    /// Past 128K a row is no longer cheap against the device, and every row a long
    /// conversation holds but does not fill is memory its next turn cannot be kept in;
    /// the price is a copy of the cache each 16K rows.</summary>
    internal static int GrownCapacity(int current, int needed)
    {
        int capacity = Math.Max(1024, current);
        while (capacity < needed && capacity < GrowStep)
        {
            capacity *= 2;
        }
        return capacity >= needed ? capacity : checked((needed + LongGrowStep - 1) / LongGrowStep * LongGrowStep);
    }

    // Scratch slots the decode attention needs for a cache this long.
    private static int PartSlots(GpuSequence seq) => Native.amqe_attention_part_slots(Splits(seq));

    private static int Splits(GpuSequence seq) => SplitsOf(seq.KvCapacity);

    private int Splits(GpuSequence seq, int layer) => SplitsOf(Windowed(layer) ? WinCapacity(seq) : seq.KvCapacity);

    private static int SplitsOf(int capacity)
    {
        int keys = Native.amqe_attention_split_keys();
        return (capacity + keys - 1) / keys;
    }

    // ── the forward pass ────────────────────────────────────────────────────

    /// <summary>
    /// The layers over <paramref name="rows"/> rows: one sequence's next
    /// <paramref name="rows"/> tokens, or (several sequences) one token each,
    /// row i belonging to <paramref name="seqs"/>[i]. Everything but attention
    /// and the recurrence treats the rows alike; those two run per sequence.
    /// The head reads the last row of one sequence, or every row of a batch.
    /// </summary>
    private void Forward(GpuSequence[] seqs, int rows, bool head, bool allRows = false, bool hidden = false, bool snap = false, bool images = false, bool unread = false)
    {
        int stateOnly = unread && !head && !hidden ? StateOnlyLayer() : -1;   // GpuEngine.Unread.cs
        (_hyDefer, _hyPending) = (false, IntPtr.Zero);   // a pass that threw may have left one
        // A batch: one row per sequence. Segmented: several rows of each (GpuEngine.Many.cs).
        bool segmented = Segmented;
        bool batch = seqs.Length > 1 && !segmented;
        // FP4 decode GEMVs measurably lose to dependent launch (amql_engine.h); a prompt
        // pass, whose kernels are larger, may gain it back (AMQL_FP4_PREFILL_PDL=0 settles it).
        Native.amqe_set_pdl(Fp4Matrices == 0 || (Fp4PrefillPdl && rows > 8) ? 1 : 0);
        PrepareSteer(seqs, rows);   // the response table, when steering has ops limited to response rows
        // A host-read n-gram table: hash at the pass's start and mark the place, so
        // the host's row read overlaps the layers before the gather (GpuEngine.Ngram.cs).
        // A LoRA trainer's pass from a kept residual starts at the layer it was kept at (GpuEngine.LoraLower.cs).
        int firstLayer = _lowerFrom != IntPtr.Zero ? _lowerLayer : _fromLayer;   // or a split read's half (GpuEngine.Split.cs)
        int endLayer = Math.Min(_layers.Length, _toLayer);
        if (NgramOnHost && NgramEarlyHash)
        {
            for (int i = firstLayer; i < endLayer; i++)
            {
                if (_layers[i].Ngram is not null)
                {
                    NgramHash(_layers[i], i, seqs, rows, snap);
                }
            }
            Check(Native.amqe_stream_mark(_engine), "ngram mark");
            _ngramHashed = true;
        }
        if (firstLayer > 0)
        {
            if (_lowerFrom != IntPtr.Zero)
            {
                LowerStart(rows);   // a split read's rows are in place already
            }
        }
        else if (_embed is not null)
        {
            if (_streams > 1)
            {
                // The gated residual starts every stream as a copy of the embedding.
                Check(Native.amqe_embed(_engine, _embed.Ptr, _embed.Type, _embed.Scales, _embed.RowScale, _tokens, rows, _hidden, _embedScale, _hasEmbedScale ? 1 : 0, _hn), "embed");
                EmbedNorm(_hn, rows);
                if (images)
                {
                    PlaceImages(seqs[0], seqs[0].Position, rows, _hn);   // every stream starts with the image
                }
                Check(Native.amqe_repeat_streams(_engine, _hn, _x, rows, _streams, _hidden), "embed streams");
            }
            else
            {
                Check(Native.amqe_embed(_engine, _embed.Ptr, _embed.Type, _embed.Scales, _embed.RowScale, _tokens, rows, _hidden, _embedScale, _hasEmbedScale ? 1 : 0, _x), "embed");
                EmbedNorm(_x, rows);
            }
        }
        else
        {
            NoEmbedNorm("an embedding table on another device");
            ShardEmbed(rows);   // a distributed coordinator without the table on its device (GpuEngine.Vocabulary.cs)
        }
        PlaceRow();   // a row step's input over the embedding (GpuEngine.RowStep.cs)
        if (images && (_streams == 1 || _embed is null))
        {
            if (_streams > 1)
            {
                throw new UnsupportedOperatorException("vision beside a multi-stream gated residual without the embedding on this device");
            }
            PlaceImages(seqs[0], seqs[0].Position, rows, _x);
        }
        if (segmented)
        {
            for (int s = 0; s < seqs.Length; s++)
            {
                RopeAxes(seqs[s], seqs[s].Position, SegRows(s, rows));
            }
        }
        else if (!batch)
        {
            RopeAxes(seqs[0], seqs[0].Position, rows);
        }
        if (firstLayer == 0)
        {
            TapResidual(-1, _x, rows);
            HandResidualRows(-1, seqs, rows);   // a prefill read at the embeddings (GpuEngine.Hidden.cs)
        }
        bool loops = Loops(seqs);   // GpuEngine.LoopAdapter.cs
        if (loops && (firstLayer > 0 || endLayer < _layers.Length || _lowerLayer >= 0 || _gramLayer >= 0 || _capture is not null))
        {
            throw new UnsupportedOperatorException("a loop's further passes in a pass over part of the layers, or one that reads their values");
        }
        for (int i = firstLayer; i < endLayer; i++)
        {
            if (i == _lowerLayer && _lowerInto != IntPtr.Zero)
            {
                LowerKeep(rows);
            }
            if (_shard is not null)
            {
                ShardLayer(_layers[i], i, seqs, rows, snap);   // a distributed model (GpuEngine.Shard.cs)
                continue;
            }
            _hyDefer = _streams > 1 && HyperMayDefer(i, rows);   // GpuEngine.Hyper.cs
            if (loops)
            {
                if (i == _loop!.Adapter.Start)
                {
                    LoopBegin(seqs, rows);
                }
                _hyDefer &= i + 1 != _loop.Adapter.Start && i + 1 != _loop.Adapter.End;
            }
            Layer(_layers[i], i, seqs, rows, null, snap, stateOnly: i == stateOnly);
            _hyDefer = false;
            if (loops && i == _loop!.Adapter.End - 1)
            {
                LoopAgain(seqs, rows, snap);
            }
            if (i == stateOnly)
            {
                break;   // the last layer, its caches and states written: the residual was not finished
            }
            SteerResidual(i, _x, rows);   // GpuEngine.Steering.cs: nothing unless steering is set
            TapResidual(i, _x, rows);
            HandResidualRows(i, seqs, rows);   // a prefill read at this layer (GpuEngine.Hidden.cs)
            CaptureLeaving(i, rows);   // PrefillCapturing only
            if (_gramLayer == i)
            {
                head = hidden = false;   // calibrating: nothing past this layer is read
                break;
            }
        }
        _loraLayer = -1;
        CaptureFinal(seqs, rows);   // PrefillCapturing only
        if (hidden)
        {
            // Every row's final-normed hidden state, for the drafter; the streams themselves for one
            // that reads them.
            if (_mtp is { Streams: true })
            {
                Check(Native.amqe_copy_async(_engine, _hfin, _x, (nuint)((long)rows * _resWidth * 4), 3), "mtp streams");
            }
            else if (_finalMixer is not null)
            {
                HyperRead(_finalMixer, _x, rows, _hfin, _hyInj);
            }
            else
            {
                ApplyNorm((_finalNormW, _finalNormB, _finalNormOff, _finalNormEps, _finalNormKind), _x, _hfin, rows);
            }
        }
        KeepAllRows(rows);   // PrefillHidden only

        if (head)
        {
            // One sequence: only its last row goes through the final norm and
            // the head. A batch: every row, each its own sequence's next token.
            var finalNorm = (_finalNormW, _finalNormB, _finalNormOff, _finalNormEps, _finalNormKind);
            // A batched verify (segmented, allRows) scores every row of every segment;
            // a shared prefill gathers each segment's last row only.
            int headRows = segmented ? (allRows ? rows : seqs.Length) : batch || allRows ? rows : 1;
            IntPtr first = batch || allRows ? _x : _x + (rows - 1) * _resWidth * 4;
            if (segmented && !allRows)
            {
                GatherLastRows(seqs.Length, _branch2);   // each sequence's last row
                first = _branch2;
            }
            KeepHeadRows(first, headRows);   // KeepHidden only
            if (_shard?.Plan.Head is not null)
            {
                ShardHead(first, headRows, finalNorm);   // divided by vocabulary (GpuEngine.Vocabulary.cs)
            }
            else if (_finalMixer is not null)
            {
                HyperRead(_finalMixer, first, headRows, _hn, _hyInj);
                Linear(ScoredHead, _hn, _hidden, headRows, _logits, Scored, IntPtr.Zero, n: Scored, what: "head");
            }
            else if (FusesNorm(headRows, finalNorm))
            {
                // n: the scored rows of a padded table (every row of any other)
                Linear(ScoredHead, first, _hidden, headRows, _logits, Scored, IntPtr.Zero, n: Scored, norm: finalNorm, what: "head");
            }
            else
            {
                ApplyNorm(finalNorm, first, _hn, headRows);
                Linear(ScoredHead, _hn, _hidden, headRows, _logits, Scored, IntPtr.Zero, n: Scored);
            }
            var output = _shard?.Full.Output ?? _plan.Output!;
            if (output.Multiplier is not null || output.LogitSoftcapping is not null)
            {
                Check(Native.amqe_logit_post(_engine, _logits, (long)headRows * Scored, (float)(output.Multiplier ?? 1.0),
                    output.Multiplier is null ? 0 : 1, output.LogitSoftcapping ?? 0f), "logit post");
            }
        }
        for (int s = 0; s < seqs.Length; s++)
        {
            var seq = seqs[s];
            int advance = batch ? 1 : SegRows(s, rows);
            Check(Native.amqe_advance(_engine, seq.Pos, advance), "advance");
            if (seq.WinPos != IntPtr.Zero)
            {
                Check(Native.amqe_advance(_engine, seq.WinPos, advance), "advance");
            }
        }
        _ngramHashed = false;
    }

    // ── calibration and 4-bit rounding ──────────────────────────────────────

    /// <summary>The inputs a layer's projections read, by what reads them: the
    /// mixer's in-projections (the normed residual), its out-projection (the
    /// attention context or Gated DeltaNet output), the FFN's gate and up (the
    /// normed residual again), and its down-projection (the gated activation).</summary>
    public const int GramMixerIn = 0, GramMixerOut = 1, GramFfnIn = 2, GramDownIn = 3;

    /// <summary>What a layer's experts read: each expert has a Gram of its own, over
    /// the rows routed to it (see <see cref="ExpertGram"/>).</summary>
    public const int GramExpertIn = 4, GramExpertDown = 5;

    private IntPtr _expertIn, _expertDown, _expertTmp;
    private long[] _expertInRows = [], _expertDownRows = [];
    private MoeDevice? _gramMoe;

    /// <summary>One expert's Gram of the layer calibrated last, and how many rows it
    /// sums; null when the layer has no experts. Held until the next
    /// <see cref="BeginGrams"/> or <see cref="ReleaseGrams"/>.</summary>
    public float[]? ExpertGram(int kind, int expert, out long rows)
    {
        rows = 0;
        if (_gramMoe is not { } moe || _expertIn == IntPtr.Zero)
        {
            return null;
        }
        int k = kind == GramExpertIn ? _hidden : moe.Op.ExpertIntermediateSize;
        rows = (kind == GramExpertIn ? _expertInRows : _expertDownRows)[expert];
        var h = new float[(long)k * k];
        Download(h, (kind == GramExpertIn ? _expertIn : _expertDown) + (nint)((long)expert * k * k * 4));
        return h;
    }

    /// <summary>Frees the experts' Grams.</summary>
    public void ReleaseGrams()
    {
        foreach (var p in new[] { _expertIn, _expertDown, _expertTmp })
        {
            if (p != IntPtr.Zero)
            {
                Native.amqe_free(p);
            }
        }
        _expertIn = _expertDown = _expertTmp = IntPtr.Zero;
        _gramMoe = null;
    }

    private void ExpertGrams(MoeDevice moe, IntPtr expertsIn, int rows)
    {
        var op = moe.Op;
        int hidden = _hidden, inter = op.ExpertIntermediateSize;
        if (_expertIn == IntPtr.Zero)
        {
            nuint inBytes = (nuint)((long)op.NumExperts * hidden * hidden * 4), downBytes = (nuint)((long)op.NumExperts * inter * inter * 4);
            Check(Native.amqe_alloc(out _expertIn, inBytes), "expert grams");
            Check(Native.amqe_alloc(out _expertDown, downBytes), "expert grams");
            Check(Native.amqe_alloc(out _expertTmp, (nuint)((long)_chunkRows * op.TopK * Math.Max(hidden, inter) * 4)), "expert grams");
            Check(Native.amqe_memset(_engine, _expertIn, 0, inBytes), "expert grams");
            Check(Native.amqe_memset(_engine, _expertDown, 0, downBytes), "expert grams");
            _expertInRows = new long[op.NumExperts];
            _expertDownRows = new long[op.NumExperts];
            _gramMoe = moe;
        }
        Check(Native.amqe_moe_gram(_engine, _routeIdx, _routeW, rows, op.TopK, op.NumExperts, expertsIn, hidden, op.TopK, hidden,
            _moeOrder, _moeGroups, _expertTmp, _expertIn, _expertInRows), "expert grams");
        Check(Native.amqe_moe_gram(_engine, _routeIdx, _routeW, rows, op.TopK, op.NumExperts, _moeGlu, inter, 1, inter,
            _moeOrder, _moeGroups, _expertTmp, _expertDown, _expertDownRows), "expert grams");
    }

    /// <summary>An engine with no model, for <see cref="QuantiseFp4"/> alone; null
    /// without a GPU.</summary>
    public static GpuEngine? ForRounding()
    {
        try
        {
            return CudaShim.Enabled ? new GpuEngine() : null;
        }
        catch (Exception ex) when (ex is InvalidOperationException or DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    private GpuEngine()
    {
        _plan = null!;
        _layers = [];
        _embed = _head = null!;
        _main = null!;
        Check(Native.amqe_create(out _engine), "create");
    }

    private int _gramLayer = -1;
    private readonly IntPtr[] _grams = new IntPtr[4];
    private readonly int[] _gramDims = new int[4];
    private long _gramRows;

    /// <summary>
    /// Starts collecting XᵀX of the inputs each projection of layer
    /// <paramref name="layer"/> reads, over every row prompts then run through
    /// it (<see cref="Prefill(GpuSequence, ReadOnlySpan{int})"/> with chunks of
    /// more than 8 rows, where norms run apart from the projections).
    /// <see cref="EndGrams"/> returns them.
    /// </summary>
    public void BeginGrams(int layer)
    {
        RefuseDistributed("calibration (Grams)");
        EndGrams(out _);
        ReleaseGrams();
        _gramLayer = layer;
        _gramRows = 0;
    }

    /// <summary>The Grams collected since <see cref="BeginGrams"/> (k × k each,
    /// indexed by <see cref="GramMixerIn"/> and the rest; null where no row
    /// reached that input), and how many rows they sum.</summary>
    public float[]?[] EndGrams(out long rows)
    {
        var result = new float[]?[4];
        Check(Native.amqe_sync(_engine), "grams");
        for (int kind = 0; kind < 4; kind++)
        {
            if (_grams[kind] == IntPtr.Zero)
            {
                continue;
            }
            int k = _gramDims[kind];
            var h = new float[(long)k * k];
            Download(h, _grams[kind]);
            Native.amqe_free(_grams[kind]);
            _grams[kind] = IntPtr.Zero;
            result[kind] = h;
        }
        rows = _gramRows;
        _gramLayer = -1;
        return result;
    }

    private void Gram(int kind, IntPtr x, int ldx, int rows, int k)
    {
        if (_grams[kind] == IntPtr.Zero)
        {
            nuint bytes = (nuint)((long)k * k * 4);
            Check(Native.amqe_alloc(out _grams[kind], bytes), "gram");
            Check(Native.amqe_memset(_engine, _grams[kind], 0, bytes), "gram");
            _gramDims[kind] = k;
        }
        else if (_gramDims[kind] != k)
        {
            throw new InvalidOperationException($"gram {kind} is {_gramDims[kind]} wide, a projection read {k}");
        }
        Check(Native.amqe_gram(_engine, x, ldx, rows, k, _grams[kind]), "gram");
    }

    /// <summary>
    /// A weight ([rows × cols] f32, row-major) in 4 bits: FP4 codes two to a
    /// byte (low nibble first) and a scale byte per block (NVFP4: E4M3 per 16,
    /// times <paramref name="global"/>; MXFP4: E8M0 per 32).
    /// <para>With a Gram <paramref name="hessian"/> (cols × cols, from
    /// <see cref="EndGrams"/>) this is GPTQ: each column's rounding error is
    /// carried onto the columns after it, so the layer's output over those
    /// inputs moves least; <paramref name="damp"/> × the mean diagonal is added
    /// to keep H invertible. Without one, each element rounds to nearest.
    /// Either way each block takes the scale, among those near its peak's,
    /// that leaves the least (weighted) error.</para>
    /// </summary>
    /// <param name="hessianKey">Names the Gram: a call with the key of the call before
    /// uses its factorisation again (an expert's gate and up rows share one).</param>
    public (byte[] Codes, byte[] Scales) QuantiseFp4(float[] weights, int rows, int cols, float[]? hessian,
        bool mx, float global, double damp = 0.01, string? hessianKey = null)
    {
        if (cols % 32 != 0 || weights.LongLength != (long)rows * cols)
        {
            throw new ArgumentException($"[{rows}, {cols}] needs a multiple of 32 columns and as many weights");
        }
        long kk = (long)cols * cols;
        var w = weights;
        var unused = new List<int>();
        bool factored = hessianKey is not null && hessianKey == _factorKey && _factorCols == cols && _factor != IntPtr.Zero;
        var h = factored ? [] : new float[kk];
        if (factored)
        {
            foreach (int i in _factorUnused)
            {
                if (w == weights)
                {
                    w = (float[])weights.Clone();
                }
                for (int r = 0; r < rows; r++)
                {
                    w[(long)r * cols + i] = 0f;
                }
            }
        }
        else if (hessian is null)
        {
            for (int i = 0; i < cols; i++)
            {
                h[(long)i * cols + i] = 1f;
            }
        }
        else
        {
            if (hessian.LongLength != kk)
            {
                throw new ArgumentException($"a Gram for {cols} columns has {kk} entries");
            }
            Array.Copy(hessian, h, kk);
            double mean = 0;
            for (int i = 0; i < cols; i++)
            {
                mean += h[(long)i * cols + i];
            }
            mean /= cols;
            for (int i = 0; i < cols; i++)
            {
                long d = (long)i * cols + i;
                if (h[d] == 0f)
                {
                    // No input ever reached this column: its weight is never used.
                    h[d] = 1f;
                    unused.Add(i);
                    if (w == weights)
                    {
                        w = (float[])weights.Clone();
                    }
                    for (int r = 0; r < rows; r++)
                    {
                        w[(long)r * cols + i] = 0f;
                    }
                }
                h[d] += (float)(damp * mean);
            }
        }
        if (!factored)
        {
            _factorKey = null;
        }
        int group = mx ? 32 : 16;
        var codes = new byte[(long)rows * cols / 2];
        var scales = new byte[(long)rows * cols / group];
        IntPtr dw = IntPtr.Zero, dh = IntPtr.Zero, du = IntPtr.Zero, dc = IntPtr.Zero, ds = IntPtr.Zero, de = IntPtr.Zero;
        try
        {
            int rc = factored ? 0 : 1;
            if (!factored)
            {
                if (_factorCols != cols || _factor == IntPtr.Zero)
                {
                    if (_factor != IntPtr.Zero)
                    {
                        Native.amqe_free(_factor);
                        _factor = IntPtr.Zero;
                    }
                    Check(Native.amqe_alloc(out _factor, (nuint)(kk * 4)), "gptq");
                    _factorCols = cols;
                }
                Check(Native.amqe_alloc(out dh, (nuint)(kk * 4)), "gptq");
            }
            du = _factor;
            for (int attempt = 0; attempt < 4 && rc != 0; attempt++)
            {
                if (attempt > 0)
                {
                    // Not positive definite in f32: more damping.
                    for (int i = 0; i < cols; i++)
                    {
                        h[(long)i * cols + i] *= 2f;
                    }
                }
                Upload(dh, h);
                rc = Native.amqe_gptq_prepare(_engine, dh, cols, du);
                if (rc < 0)
                {
                    Check(rc, "gptq prepare");
                }
            }
            if (rc != 0)
            {
                throw new InvalidOperationException($"the Gram for a [{rows}, {cols}] weight stayed singular after damping");
            }
            if (dh != IntPtr.Zero)
            {
                Native.amqe_free(dh);
                dh = IntPtr.Zero;
            }
            if (!factored && hessianKey is not null)
            {
                _factorKey = hessianKey;
                _factorUnused = unused;
            }
            Check(Native.amqe_alloc(out dw, (nuint)(w.LongLength * 4)), "gptq");
            Check(Native.amqe_alloc(out dc, (nuint)codes.LongLength), "gptq");
            Check(Native.amqe_alloc(out ds, (nuint)scales.LongLength), "gptq");
            Check(Native.amqe_alloc(out de, (nuint)((long)rows * 32 * 4)), "gptq");
            Upload(dw, w);
            Check(Native.amqe_gptq(_engine, dw, rows, cols, du, mx ? 1 : 0, global, dc, ds, de), "gptq");
            Download(codes, dc);
            Download(scales, ds);
        }
        finally
        {
            foreach (var p in new[] { dw, dh, dc, ds, de })
            {
                if (p != IntPtr.Zero)
                {
                    Native.amqe_free(p);
                }
            }
        }
        return (codes, scales);
    }

    // The last factored Gram, kept for the next weight that shares it.
    private IntPtr _factor;
    private int _factorCols;
    private string? _factorKey;
    private List<int> _factorUnused = [];

    private void Upload<T>(IntPtr device, T[] host) where T : unmanaged
    {
        var handle = GCHandle.Alloc(host, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, device, handle.AddrOfPinnedObject(),
                (nuint)(host.LongLength * System.Runtime.CompilerServices.Unsafe.SizeOf<T>())), "upload");
        }
        finally
        {
            handle.Free();
        }
    }

    /// <summary>When set, called during prefill with each layer's (or, on the
    /// visit path, each visit's) output residual at the chunk's last row, and
    /// first with index -1 for the embeddings. Each call waits for the device;
    /// diagnostics and direction finding (the last call of a prompt's last chunk
    /// is the row that predicts the first answer token).</summary>
    public Action<int, float[]>? ResidualTap { get; set; }

    /// <summary>When set, called during prefill with each softmax or linear-attention
    /// layer's output-projection input at the chunk's last rows (layer, or the
    /// visit on a looped model, and the rows, oldest first: up to
    /// <see cref="MixerInputRows"/> of them, fewer when the chunk is shorter). Each
    /// call waits for the device; for fitting a weight update.</summary>
    public Action<int, float[]>? MixerInputTap { get; set; }

    /// <summary>How many of a chunk's last rows <see cref="MixerInputTap"/> gets (1 by default).</summary>
    public int MixerInputRows { get; set; } = 1;

    private void TapMixerInput(int layer, IntPtr x, int width, int rows)
    {
        if (MixerInputTap is not { } tap)
        {
            return;
        }
        Check(Native.amqe_sync(_engine), "mixer tap");
        int take = Math.Clamp(MixerInputRows, 1, rows);
        var row = new float[(long)take * width];
        var handle = GCHandle.Alloc(row, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_download(_engine, handle.AddrOfPinnedObject(), x + (nint)((long)(rows - take) * width * 4), (nuint)(row.LongLength * 4)), "mixer tap");
        }
        finally
        {
            handle.Free();
        }
        tap(layer, row);
    }

    private void TapResidual(int index, IntPtr x, int rows)
    {
        if (ResidualTap is not { } tap)
        {
            return;
        }
        Check(Native.amqe_sync(_engine), "residual tap");
        var row = new float[_resWidth];
        var handle = GCHandle.Alloc(row, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_download(_engine, handle.AddrOfPinnedObject(), x + (nint)((long)(rows - 1) * _resWidth * 4), (nuint)(_resWidth * 4)), "residual tap");
        }
        finally
        {
            handle.Free();
        }
        tap(index, row);
    }

    private void Download<T>(T[] host, IntPtr device) where T : unmanaged
    {
        var handle = GCHandle.Alloc(host, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_download(_engine, handle.AddrOfPinnedObject(), device,
                (nuint)(host.LongLength * System.Runtime.CompilerServices.Unsafe.SizeOf<T>())), "download");
        }
        finally
        {
            handle.Free();
        }
    }


    /// <summary>The drafter's attention target: its own KV cache and position
    /// in place of the sequence's layer <c>i</c>.</summary>
    /// <summary>A cache other than the sequence's own for one layer (a drafter's): keys and values,
    /// the position block, the first row's position on the host, and a block-sparse indexer's keys
    /// and blocks (zero without one).</summary>
    private readonly record struct KvTarget(IntPtr K, IntPtr V, IntPtr Pos, int HostPos, IntPtr IxKeys = default, IntPtr IxBlocks = default);

    /// <summary>One layer over the rows in <c>_x</c> (in place). With
    /// <paramref name="kv"/> its attention reads and writes that cache instead
    /// of the sequence's; with <paramref name="snap"/> each Gated DeltaNet keeps
    /// its state after every row but the last (a single sequence's verify). With
    /// <paramref name="stateOnly"/> it stops once its caches and states hold the rows, leaving
    /// the residual unfinished (GpuEngine.Unread.cs).</summary>
    private void Layer(LayerDevice l, int i, GpuSequence[] seqs, int rows, KvTarget? kv, bool snap, bool stateOnly = false)
    {
        if (_streams > 1 && l.MixerHc is null)
        {
            throw new InvalidOperationException($"layer {i}: a layer without its gated residual in a multi-stream stack");
        }
        int hidden = _hidden;
        _loraLayer = i;   // the FFN's per-sequence LoRA hooks (GpuEngine.RowLora.cs)
        _loraSeqs = seqs;
        bool batch = seqs.Length > 1 && !Segmented;   // one row a sequence; segmented passes loop below
        float residualScale = (float)_plan.ResidualScale;
        var lp = l.Plan;
        bool parallel = lp.ParallelResidual;

        IntPtr hIn = _x;
        (IntPtr, IntPtr, float, float, int)? inNorm = null;
        // The n-gram embedding joins the residual (every stream of a gated one) before the layer reads it.
        if (l.Ngram is not null)
        {
            NgramEmbed(l, i, seqs, rows, snap);
        }
        if (l.MixerHc is not null)
        {
            // The gated residual's read: the mixer reads its hidden-wide output.
            IntPtr waiting = _hyPending;   // the layer before's last write, left to this read
            _hyPending = IntPtr.Zero;
            HyperRead(l.MixerHc, _x, rows, _hn, _hyInj, branch: waiting);
            hIn = _hn;
        }
        else if (l.PreAttn is { } pre)
        {
            if (!parallel && FusesNorm(rows, pre))
            {
                inNorm = pre;
            }
            else
            {
                ApplyNorm(pre, _x, _hn, rows);
                hIn = _hn;
            }
        }

        // The block drafter's taps: the mixer's input, the gated read or the residual as it enters.
        if (_onlineCapture is { } capture && i >= 0 && i < capture.Slots.Length)
            CaptureLayer(capture, i, l.MixerHc is null ? _x : _hn, l.MixerHc is null ? _resWidth : _hidden, rows);
        if (_tapping && i >= 0 && _block!.TapSlot[i] >= 0)
        {
            if (l.MixerHc is not null)
            {
                TapBlockRows(i, _hn, _hidden, rows);
            }
            else
            {
                TapBlockRows(i, _x, _resWidth, rows);
            }
        }

        // The mixer's output joins the residual straight out of its last
        // projection unless a post-norm, a parallel block or a gated write needs it apart.
        bool mixerDirect = l.PostAttn is null && !parallel && l.MixerHc is null;
        IntPtr mixerOut = mixerDirect ? _x : _branch;
        bool gram = _gramLayer >= 0 && i == _gramLayer;
        if (gram)
        {
            if (inNorm is not null)
            {
                throw new InvalidOperationException("calibration needs prompt chunks (the norm runs apart)");
            }
            Gram(GramMixerIn, hIn, hidden, rows, hidden);
            _gramRows += rows;
        }
        if (lp.Attention is { } attn)
        {
            int qkvWidth = l.Qkv!.Rows;
            Linear(l.Qkv!, hIn, hidden, rows, _proj, qkvWidth, l.QkvBias, norm: inNorm, what: "qkv");
            if (l.QNormRow)
            {
                Check(Native.amqe_norm(_engine, _proj, qkvWidth, _proj, qkvWidth, rows, attn.QDim,
                    l.QNormW, l.QNormOff, IntPtr.Zero, l.QNormEps, 0), "q norm");
            }
            if (l.KNormRow)
            {
                IntPtr k = _proj + attn.QProjWidth * 4;
                Check(Native.amqe_norm(_engine, k, qkvWidth, k, qkvWidth, rows, attn.KvDim,
                    l.KNormW, l.KNormOff, IntPtr.Zero, l.KNormEps, 0), "k norm");
            }
            float softcap = attn.LogitSoftcapping ?? 0f;
            int window = attn.Window is { } w ? (int)w : 0;
            long qRow = (long)attn.NumQHeads * attn.HeadDim * 4;
            bool indexed = l.Index is not null;
            if (indexed)
            {
                // Block-sparse: the indexer picks each row's blocks (GpuEngine.Indexed.cs).
                if (kv is { IxKeys: 0 } || (kv is not null && batch))
                {
                    throw new InvalidOperationException("block-sparse attention over another cache needs its indexer's, and one sequence");
                }
                if (stateOnly)
                {
                    IndexedPrep(l, i, seqs, rows, qkvWidth);
                    IndexSelect(l, i, seqs, rows, hIn, inNorm, prepOnly: true);
                    return;
                }
                IndexedAttention(l, i, seqs, rows, hIn, inNorm, qkvWidth, kv);
            }
            else if (batch)
            {
                // Every sequence in one launch each: row r reads its own cache and position.
                Check(Native.amqe_attn_prep_batch(_engine, _proj, qkvWidth, rows, attn.NumQHeads, attn.NumKvHeads, attn.HeadDim,
                    attn.OutputGate ? 1 : 0, _q, _gate, Table(i, 0), Table(i, 1), Table(i, 2),
                    l.QNormRow ? IntPtr.Zero : l.QNormW, l.QNormOff, l.QNormEps,
                    l.KNormRow ? IntPtr.Zero : l.KNormW, l.KNormOff, l.KNormEps,
                    Table(i, 5), l.RopePairs, l.RopeScale, attn.RopeInterleaved ? 1 : 0, l.InvFreq != IntPtr.Zero ? 1 : 0, l.VNormEps), "attn prep");
                Check(Native.amqe_attention_batch(_engine, _q, Table(i, 0), Table(i, 1), attn.OutputGate ? _gate : IntPtr.Zero, _ctx,
                    Table(i, 2), rows, attn.NumQHeads, attn.NumKvHeads, attn.HeadDim, (float)attn.ScoreScale, softcap, window,
                    _attnPart, seqs.Max(s => Splits(s, i))), "attention");
            }
            for (int s = 0; s < (batch || indexed ? 0 : seqs.Length); s++)
            {
                var seq = seqs[s];
                int n = batch ? 1 : SegRows(s, rows);
                long at = batch ? s : SegAt(s);
                IntPtr q = _q + (nint)(at * qRow), gateRow = _gate + (nint)(at * qRow), ctx = _ctx + (nint)(at * qRow);
                Check(Native.amqe_attn_prep(_engine, _proj + (nint)(at * qkvWidth * 4), qkvWidth, n, attn.NumQHeads, attn.NumKvHeads,
                    attn.HeadDim, attn.OutputGate ? 1 : 0, q, gateRow, kv?.K ?? seq.K[i], kv?.V ?? seq.V[i], kv?.Pos ?? PosOf(seq, i),
                    l.QNormRow ? IntPtr.Zero : l.QNormW, l.QNormOff, l.QNormEps,
                    l.KNormRow ? IntPtr.Zero : l.KNormW, l.KNormOff, l.KNormEps,
                    InvFreq(l, seq), l.RopePairs, l.RopeScale, attn.RopeInterleaved ? 1 : 0, l.InvFreq != IntPtr.Zero ? 1 : 0, l.VNormEps), "attn prep");
                if (stateOnly)
                {
                    continue;
                }
                if (_probeFrom >= 0 && kv is null && QueryProbe is { } probe)
                {
                    // Prompt chunks only: never inside a captured graph.
                    var host = new float[(long)n * attn.NumQHeads * attn.HeadDim];
                    var h = GCHandle.Alloc(host, GCHandleType.Pinned);
                    try
                    {
                        Check(Native.amqe_download(_engine, h.AddrOfPinnedObject(), q, (nuint)(host.LongLength * 4)), "query probe");
                    }
                    finally
                    {
                        h.Free();
                    }
                    probe(i, _probeFrom, n, host);
                }
                IntPtr gate = attn.OutputGate ? gateRow : IntPtr.Zero;
                // A prompt chunk goes through cuBLAS (its position is known on
                // the host: prompts are never captured); decode steps, and
                // chunks whose scores would pass the scratch budget, use the
                // attention kernels.
                bool reaching = kv is null && (attn.Causal ? _reaching && window > 0 : true);
                if (reaching)
                {
                    Check(Native.amqe_set_reach(_engine, _reach + (nint)(at * 4)), "attention");
                }
                int rc = (n > 8 && RowsAttention) || reaching
                    ? Native.amqe_attention_rows(_engine, q, kv?.K ?? seq.K[i], kv?.V ?? seq.V[i], gate, ctx, kv?.HostPos ?? RowOf(seq, i),
                        n, attn.NumQHeads, attn.NumKvHeads, attn.HeadDim, (float)attn.ScoreScale, softcap, window, LayerExact(seq, i))
                    : -200;
                if (reaching)
                {
                    Check(Native.amqe_set_reach(_engine, IntPtr.Zero), "attention");
                }
                if (rc == -200 && !reaching)
                {
                    rc = Native.amqe_attention(_engine, q, kv?.K ?? seq.K[i], kv?.V ?? seq.V[i], gate, ctx, kv?.Pos ?? PosOf(seq, i),
                        n, attn.NumQHeads, attn.NumKvHeads, attn.HeadDim, (float)attn.ScoreScale,
                        softcap, window, _attnPart, Splits(seq, i));
                }
                Check(rc, "attention");
            }
            if (stateOnly)
            {
                return;
            }
            if (gram)
            {
                Gram(GramMixerOut, _ctx, attn.QDim, rows, attn.QDim);
            }
            TapMixerInput(i, _ctx, attn.QDim, rows);
            Linear(l.O!, _ctx, attn.QDim, rows, mixerOut, hidden, l.OBias,
                residual: mixerDirect ? _x : IntPtr.Zero, resScale: residualScale, what: "o");
        }
        else
        {
            var lin = lp.LinearAttention!;
            int inWidth = l.In!.Rows;
            Linear(l.In!, hIn, hidden, rows, _proj, inWidth, IntPtr.Zero, norm: inNorm);
            if (batch)
            {
                Check(Native.amqe_gdn_batch(_engine, _proj, inWidth, rows, lin.KeyDim, lin.ValueDim,
                    lin.NumKHeads, lin.NumVHeads, lin.HeadKDim, lin.HeadVDim, l.ConvW, lin.ConvKernel, Table(i, 4),
                    l.ALog, l.DtBias, l.GdnNormW, (float)lin.NormEps, Table(i, 3), _conv, _qk, _gb, _gdn,
                    lin.SigmoidGate ? 1 : 0), "gated deltanet");
            }
            for (int s = 0; s < (batch ? 0 : seqs.Length); s++)
            {
                long at = batch ? s : SegAt(s);
                Gdn(l, lin, _proj + (nint)(at * inWidth * 4), inWidth, batch ? 1 : SegRows(s, rows), seqs[s].State[i], seqs[s].Conv[i],
                    _gdn + (nint)(at * lin.ValueDim * 4),
                    snap ? seqs[s].SnapState![i] : IntPtr.Zero, snap ? seqs[s].SnapConv![i] : IntPtr.Zero);
            }
            if (stateOnly)
            {
                return;
            }
            if (gram)
            {
                Gram(GramMixerOut, _gdn, lin.ValueDim, rows, lin.ValueDim);
            }
            TapMixerInput(i, _gdn, lin.ValueDim, rows);
            Linear(l.Out!, _gdn, lin.ValueDim, rows, mixerOut, hidden, IntPtr.Zero,
                residual: mixerDirect ? _x : IntPtr.Zero, resScale: residualScale);
        }

        if (l.MixerHc is not null)
        {
            if (l.FfnHc is null)
            {
                HyperWrite(_x, _branch, _hyInj, rows);
                return;
            }
            HyperRead(l.FfnHc, _x, rows, _hn, _hyInj, branch: _branch);   // the mixer's write, then the FFN's read
        }
        else if (!mixerDirect)
        {
            if (l.PostAttn is { } joined && !parallel && Plain(joined))
            {
                Check(Native.amqe_norm_join(_engine, _x, _branch, rows, hidden, joined.W, joined.Off, joined.Eps, residualScale, 1f), "norm and residual");
            }
            else if (l.PostAttn is { } post)
            {
                ApplyNorm(post, _branch, _branch, rows);
            }
            if (!parallel && !(l.PostAttn is { } done && Plain(done)))
            {
                Check(Native.amqe_add_scaled(_engine, _x, _branch, residualScale, (long)rows * hidden), "residual");
            }
        }

        if (l.Moe is { } moe)
        {
            if (l.MixerHc is not null)
            {
                RoutedFfn(l, moe, rows, residualScale, gram, partial: true, hyperIn: _hn);
                CaptureWriteGates(_hyInj, rows);
                HyperWriteLast(_branch, rows);
            }
            else
            {
                RoutedFfn(l, moe, rows, residualScale, gram);
            }
            return;
        }
        if (l.Up is null)
        {
            if (parallel)
            {
                JoinResidual(l, _branch, residualScale, rows);
            }
            else if (l.OutScale != 1f)
            {
                Check(Native.amqe_add_scaled_mul(_engine, _x, _x, 0f, l.OutScale, (long)rows * hidden), "layer scale");
            }
            return;
        }

        IntPtr fIn = parallel ? hIn : l.MixerHc is not null ? _hn : _x;
        (IntPtr, IntPtr, float, float, int)? ffnNorm = null;
        if (!parallel && l.PreFfn is { } preFfn)
        {
            if (FusesNorm(rows, preFfn))
            {
                ffnNorm = preFfn;
            }
            else
            {
                ApplyNorm(preFfn, _x, _hn, rows);
                fIn = _hn;
            }
        }
        var dense = lp.Ffn!.Dense!;
        int inter = dense.IntermediateSize;
        if (gram)
        {
            if (ffnNorm is not null)
            {
                throw new InvalidOperationException("calibration needs prompt chunks (the norm runs apart)");
            }
            Gram(GramFfnIn, fIn, hidden, rows, hidden);
        }
        bool ffnDirect = l.PostFfn is null && !parallel && l.OutScale == 1f && l.MixerHc is null;
        if (gram || ffnNorm is not null || !GluFfn(l, dense, fIn, rows, ffnDirect ? _x : _branch2, ffnDirect, residualScale))
        {
            Linear(l.Up, fIn, hidden, rows, _ffn, inter, l.UpBias, act: l.Act, glu: dense.IsGated, n: inter, norm: ffnNorm);
            if (gram)
            {
                Gram(GramDownIn, _ffn, inter, rows, inter);
            }
            Linear(l.Down!, _ffn, inter, rows, ffnDirect ? _x : _branch2, hidden, l.DownBias,
                residual: ffnDirect ? _x : IntPtr.Zero, resScale: residualScale);
        }
        // A sequence's own LoRA beside the down-projection: on the residual where the epilogue has joined
        // it already, else on the branch before its write or join (GpuEngine.RowLora.cs).
        CaptureSite(IntPtr.Zero, rows);
        RowLora(ffnDirect ? _x : _branch2, inter, rows, ffnDirect ? residualScale : 1f);
        if (!ffnDirect)
        {
            if (l.MixerHc is not null)
            {
                CaptureWriteGates(_hyInj, rows);
                HyperWriteLast(_branch2, rows);
                return;
            }
            if (!parallel && l.PostFfn is { } joined && Plain(joined))
            {
                Check(Native.amqe_norm_join(_engine, _x, _branch2, rows, hidden, joined.W, joined.Off, joined.Eps, residualScale, l.OutScale), "norm and residual");
                return;
            }
            if (l.PostFfn is { } postFfn)
            {
                ApplyNorm(postFfn, _branch2, _branch2, rows);
            }
            if (parallel)
            {
                Check(Native.amqe_add_scaled(_engine, _branch, _branch2, 1f, (long)rows * hidden), "residual");
                JoinResidual(l, _branch, residualScale, rows);
            }
            else
            {
                JoinResidual(l, _branch2, residualScale, rows);
            }
        }
    }

    // An RMS norm without a bias: what the fused kernels apply.
    private static bool Plain((IntPtr W, IntPtr B, float Off, float Eps, int Kind) norm) => norm.Kind == 0 && norm.B == IntPtr.Zero;

    // x += scale · branch, and the layer's output scale when it has one.
    private void JoinResidual(LayerDevice l, IntPtr branch, float scale, int rows)
    {
        long count = (long)rows * _hidden;
        Check(l.OutScale == 1f
            ? Native.amqe_add_scaled(_engine, _x, branch, scale, count)
            : Native.amqe_add_scaled_mul(_engine, _x, branch, scale, l.OutScale, count), "residual");
    }

    private static readonly bool SideBySide = Environment.GetEnvironmentVariable("AMQE_SIDE") is not "0";

    /// <summary>A layer's routed experts over the residual in <c>_x</c>, alone or
    /// beside its dense FFN (<see cref="HybridFfn"/>), joined back to it.</summary>
    /// <param name="partial">A distributed model's worker: the joined branch (normed) is left
    /// in <c>_branch</c> for the coordinator, not added to the residual.</param>
    private void RoutedFfn(LayerDevice l, MoeDevice moe, int rows, float residualScale, bool gram, bool partial = false, IntPtr hyperIn = default)
    {
        int hidden = _hidden;
        var op = moe.Op;
        IntPtr routerIn = _x, expertsIn = _moeIn;
        (IntPtr W, IntPtr B, float Off, float Eps, int Kind)? inNorm = null;
        if (hyperIn != IntPtr.Zero)
        {
            // The gated residual's read: the router and the experts read it without
            // a norm, and the joined branch goes back for the gated write.
            routerIn = expertsIn = hyperIn;
            partial = true;
        }
        else if (op.Hybrid is not null)
        {
            // The router reads the residual; what the experts read, its normalised copy,
            // is written as it routes (the same sum of squares serves both norms).
            if (moe.RoutedIn is { } routedIn && Plain(routedIn))
            {
                inNorm = routedIn;
            }
            else if (moe.RoutedIn is { } general)
            {
                ApplyNorm(general, _x, _moeIn, rows);
            }
            else
            {
                expertsIn = _x;
            }
        }
        else if (l.PreFfn is { } preFfn)
        {
            ApplyNorm(preFfn, _x, _moeIn, rows);
            routerIn = _moeIn;
        }
        else
        {
            expertsIn = _x;
        }
        IntPtr dense = IntPtr.Zero;
        bool beside = false;
        if (op.Hybrid is { } hybrid)
        {
            var d = hybrid.Dense;
            int inter = d.IntermediateSize;
            IntPtr fIn = _x;
            (IntPtr, IntPtr, float, float, int)? ffnNorm = null;
            if (l.PreFfn is { } preFfn)
            {
                if (!gram && FusesNorm(rows, preFfn))
                {
                    ffnNorm = preFfn;
                }
                else
                {
                    ApplyNorm(preFfn, _x, _hn, rows);
                    fIn = _hn;
                }
            }
            if (gram)
            {
                Gram(GramFfnIn, fIn, hidden, rows, hidden);
            }
            // In a decode step the two FFNs run beside each other: every kernel of the
            // dense one reads the residual or its own scratch.
            beside = SideBySide && rows <= 8 && ffnNorm is not null && _markOn == IntPtr.Zero;
            if (beside)
            {
                Check(Native.amqe_side_begin(_engine), "side stream");
            }
            Linear(l.Up!, fIn, hidden, rows, _ffn, inter, l.UpBias, act: l.Act, glu: d.IsGated, n: inter, norm: ffnNorm, what: "ffn up");
            if (gram)
            {
                Gram(GramDownIn, _ffn, inter, rows, inter);
            }
            Linear(l.Down!, _ffn, inter, rows, _branch2, hidden, l.DownBias, what: "ffn down");
            if (beside)
            {
                Check(Native.amqe_side_end(_engine), "side stream");
            }
            dense = _branch2;
        }
        // A decode step's shared expert runs beside the router and the routed experts: it
        // reads only their input, which nothing on the main stream writes until the join,
        // and writes only its own scratch (_ffn, _branch2), which they do not touch.
        bool sharedBeside = moe.SharedGateUp is not null && SharedBeside && rows <= 8 && op.Hybrid is null &&
                            !gram && _markOn == IntPtr.Zero;
        if (sharedBeside)
        {
            Check(Native.amqe_side_begin(_engine), "side stream");
            dense = SharedExpert(moe, op, expertsIn, rows);
            Check(Native.amqe_side_end(_engine), "side stream");
        }

        // The mixture, the norms around it and the residual, in one pass where every
        // norm is a plain RMS norm.
        static bool Fits((IntPtr W, IntPtr B, float Off, float Eps, int Kind)? norm) => norm is not { } n || Plain(n);
        bool fused = !partial && Fits(moe.DenseOut) && Fits(moe.RoutedOut) && Fits(l.PostFfn);
        var denseOut = fused ? moe.DenseOut ?? default : default;
        var routedOut = fused ? moe.RoutedOut ?? default : default;
        var outNorm = fused ? l.PostFfn ?? default : default;
        // Any other norm: the mixture alone, and the norms as they are. With neither the
        // mixture nor the dense branch normed, the join adds the dense branch itself (the
        // same single rounding as the add after it).
        bool joinDense = false, first = true;
        // One run of every row, or one for each number of experts the rows ask for, in pieces (GpuEngine.ExpertLimits.cs).
        // A run reads and writes its own rows alone, so an earlier one's join leaves a later one's input as it was.
        foreach (var run in ExpertRuns(op, rows, gram))
        {
            nint at = (nint)((long)run.Start * hidden * 4);
            Route(moe, routerIn, rows, run, inNorm);   // GpuEngine.ExpertHints.cs: each sequence's hint, when it has one
            if (SelectionProbe is not null && run.Rows == rows && run.Picks == op.TopK && run.Cover == 0)
            {
                ProbeSelection(Array.IndexOf(_layers, l), op, moe.Router, moe.RouterScale, moe.ExpertScale, routerIn, rows);
            }
            if (gram)
            {
                // The f32 kernels leave each pair's gated activation to be read.
                Check(Native.amqe_set_prefill_f32(_engine, 1), "prefill precision");
            }
            // A host stack (GpuEngine.HostExperts.cs) is copied to the device first: whole when the pass touches
            // most experts, its picked experts alone otherwise.
            var (gu, dn, expertIdx, stackExperts) = ExpertOperands(moe, op, run.Picks, run.Rows, gram);
            int mixed;
            Check(run.Cover > 0
                ? ExpertHintNative.amqe_moe_experts_some(_engine, gu.Ptr, gu.Type, gu.Scales, gu.RowScale,
                    dn.Ptr, dn.Type, dn.Scales, dn.RowScale,
                    stackExperts, hidden, op.ExpertIntermediateSize, run.Picks, moe.Act,
                    expertsIn + at, hidden, run.Rows, expertIdx, _routeW, _moeOrder, _moeGroups, _moeGlu, _moeSlots, out mixed)
                : Native.amqe_moe_experts(_engine, gu.Ptr, gu.Type, gu.Scales, gu.RowScale,
                    dn.Ptr, dn.Type, dn.Scales, dn.RowScale,
                    stackExperts, hidden, op.ExpertIntermediateSize, run.Picks, moe.Act,
                    expertsIn + at, hidden, run.Rows, expertIdx, _routeW, _moeOrder, _moeGroups, _moeGlu, _moeSlots, out mixed), "experts");
            int slots = mixed != 0 ? 0 : run.Picks;
            if (first)
            {
                first = false;
                if (beside || sharedBeside)
                {
                    Check(Native.amqe_side_join(_engine), "side stream");
                }
                if (gram)
                {
                    Check(Native.amqe_set_prefill_f32(_engine, _exactPrefill ? 1 : 0), "prefill precision");
                    ExpertGrams(moe, expertsIn, rows);
                }
                if (moe.SharedGateUp is not null && !sharedBeside)
                {
                    dense = SharedExpert(moe, op, expertsIn, rows);   // every row's, before a join writes over what it reads
                }
                joinDense = dense != IntPtr.Zero && moe.RoutedOut is null && moe.DenseOut is null && JoinDense;
            }
            var beforeJoin = dense != IntPtr.Zero && (fused || joinDense) ? dense + at : IntPtr.Zero;
            if (fused)
            {
                Check(Native.amqe_moe_finish(_engine, _moeSlots, _routeW, slots, hidden, run.Rows, beforeJoin,
                    denseOut.W, denseOut.Off, denseOut.Eps, routedOut.W, routedOut.Off, routedOut.Eps, outNorm.W, outNorm.Off, outNorm.Eps,
                    _x + at, residualScale, l.OutScale, 0), "experts join");
            }
            else
            {
                Check(Native.amqe_moe_finish(_engine, _moeSlots, _routeW, slots, hidden, run.Rows, beforeJoin,
                    IntPtr.Zero, 0, 0, IntPtr.Zero, 0, 0, IntPtr.Zero, 0, 0, _branch + at, 1f, 1f, 1), "experts join");
            }
        }
        if (fused)
        {
            return;
        }
        if (moe.RoutedOut is { } routedNorm)
        {
            ApplyNorm(routedNorm, _branch, _branch, rows);
        }
        if (dense != IntPtr.Zero && !joinDense)
        {
            if (moe.DenseOut is { } denseNorm)
            {
                ApplyNorm(denseNorm, dense, dense, rows);
            }
            Check(Native.amqe_add_scaled(_engine, _branch, dense, 1f, (long)rows * hidden), "experts and dense");
        }
        if (l.PostFfn is { } post)
        {
            ApplyNorm(post, _branch, _branch, rows);
        }
        if (partial)
        {
            return;
        }
        JoinResidual(l, _branch, residualScale, rows);
    }

    /// <summary>AMQE_SIDE_SHARED=0: a decode step's shared expert runs after the routed experts,
    /// not beside them on the side stream. Settable for the parity tests.</summary>
    internal static bool SharedBeside { get; set; } = Environment.GetEnvironmentVariable("AMQE_SIDE_SHARED") is not "0";
    /// <summary>AMQE_JOIN_DENSE=0: the dense branch is added to the mixture by its own launch,
    /// not by the experts' join. Settable for the parity tests.</summary>
    internal static bool JoinDense { get; set; } = Environment.GetEnvironmentVariable("AMQE_JOIN_DENSE") is not "0";

    /// <summary>The x-in-shared-memory 4-bit kernels on (1) or off (0), or as AMQE_GEMV_SHARED_X
    /// and AMQE_MOE_SHARED_X say (-1): gemv the dense GEMV's, moe the experts'. For the parity tests.</summary>
    internal static void SetSharedX(int gemv, int moe) => Native.amqe_set_shared_x(gemv, moe);

    /// <summary>The shared expert over <paramref name="input"/> into <c>_branch2</c> (through
    /// <c>_ffn</c>), scaled by sigmoid(gate·x) where the layer carries that gate; it joins the
    /// mixture as the dense FFN beside the experts does.</summary>
    private IntPtr SharedExpert(MoeDevice moe, RoutedFfnOp op, IntPtr input, int rows)
    {
        int hidden = _hidden, sInter = op.SharedExpert!.IntermediateSize;
        Linear(moe.SharedGateUp!, input, hidden, rows, _ffn, sInter, moe.SharedUpBias,
            act: moe.SharedAct, glu: moe.SharedGated, n: sInter, what: "shared up");
        Linear(moe.SharedDown!, _ffn, sInter, rows, _branch2, hidden, moe.SharedDownBias, what: "shared down");
        // A sequence's own LoRA beside the down-projection, before the gate scales the sum of the two
        // (GpuEngine.RowLora.cs): what the merged weight's output would be.
        CaptureSite(input, rows);
        RowLora(_branch2, sInter, rows, 1f);
        if (moe.SharedGateW != IntPtr.Zero)
        {
            Check(Native.amqe_gate_rows(_engine, _branch2, moe.SharedGateW, input, rows, hidden), "shared gate");
        }
        return _branch2;
    }

    /// <summary>y = epilogue(x · Wᵀ); with <paramref name="norm"/> the rows of
    /// x are normalised inside the projection (decode only: see
    /// <see cref="FusesNorm"/>).</summary>
    private void Linear(DeviceMatrix w, IntPtr x, int ldx, int rows, IntPtr y, int ldy, IntPtr bias,
        IntPtr residual = default, float resScale = 1f, int act = 0, bool glu = false, int n = -1,
        (IntPtr W, IntPtr B, float Off, float Eps, int Kind)? norm = null, string what = "linear")
    {
        int outputs = n < 0 ? w.Rows : n;
        var nm = norm ?? default;
        Check(Native.amqe_linear(_engine, w.Ptr, w.Type, outputs, w.Cols, x, ldx, rows, y, ldy,
            bias, residual, ldy, resScale, act, glu ? 1 : 0, _raw,
            norm is null ? IntPtr.Zero : nm.W, nm.Off, nm.B, nm.Eps, nm.Kind, w.Scales, w.RowScale), what);
    }

    /// <summary>A prompt chunk's gated feed-forward layer in one call (amql_ffn.cu): the same arithmetic as its two
    /// projections with a fraction of the memory traffic. False where that does not apply, among them any pass that
    /// reads the layer's middle values afterwards; nothing has run then.</summary>
    private bool GluFfn(LayerDevice l, DenseFfnOp dense, IntPtr x, int rows, IntPtr y, bool join, float scale)
    {
        if (rows < GemmFrom || !dense.IsGated || l.Up!.Type != 0 || l.Down!.Type != 0 || l.UpBias != IntPtr.Zero || l.DownBias != IntPtr.Zero ||
            (join && scale != 1f) || _loras.Count > 0 || _capture is not null || !FfnNative.Present)
        {
            return false;
        }
        int done = FfnNative.amqe_glu_ffn(_engine, l.Up.Ptr, l.Down.Ptr, dense.IntermediateSize, l.Up.Cols, l.Down.Rows, x, _hidden, rows,
            l.Act, join ? 1 : 0, y, _hidden, _ffn, _raw);
        Check(Math.Min(done, 0), "feed-forward");
        return done == 1;
    }

    private static class FfnNative
    {
        private const string Lib = "amql_cuda";

        /// <summary>Whether the native library has the call: one built before it runs the two projections.</summary>
        public static readonly bool Present = Has();

        private static bool Has()
        {
            try
            {
                amqe_ffn_strip(-1);
                return true;
            }
            catch (EntryPointNotFoundException)
            {
                return false;
            }
        }

        [DllImport(Lib)] private static extern long amqe_ffn_strip(long kb);

        [DllImport(Lib)] public static extern int amqe_glu_ffn(IntPtr e, IntPtr up, IntPtr down, int inter, int k, int n,
            IntPtr x, int ldx, int rows, int act, int join, IntPtr y, int ldy, IntPtr mid, IntPtr raw);
    }

    /// <summary>Whether a norm can run inside the projection that reads it: a
    /// few rows (the GEMV path), where an RMS norm without a bias is applied in
    /// the dot loop and any other norm's normalised copy must fit in shared memory.</summary>
    private bool FusesNorm(int rows, (IntPtr W, IntPtr B, float Off, float Eps, int Kind) norm) =>
        rows < GemmFrom && ((norm.Kind == 0 && norm.B == IntPtr.Zero) || (long)rows * _hidden * 4 <= 48 * 1024);

    // Rows from which a projection runs on cuBLAS rather than the GEMV (AMQE_GEMM_FROM, as the native side reads it).
    private static readonly int GemmFrom =
        int.TryParse(Environment.GetEnvironmentVariable("AMQE_GEMM_FROM"), out int g) && g >= 2 ? g : 9;

    // Dependent launch on an FP4 model's prompt passes (decode keeps it off; see Forward).
    private static readonly bool Fp4PrefillPdl = Environment.GetEnvironmentVariable("AMQL_FP4_PREFILL_PDL") != "0";

    // Hash a host-read n-gram table at the pass's start so the row read overlaps the
    // layers before the gather (AMQL_NGRAM_EARLY=0 hashes in place at the layer instead).
    private static readonly bool NgramEarlyHash = Environment.GetEnvironmentVariable("AMQL_NGRAM_EARLY") != "0";

    private void ApplyNorm((IntPtr W, IntPtr B, float Off, float Eps, int Kind) norm, IntPtr x, IntPtr output, int rows)
    {
        Check(Native.amqe_norm(_engine, x, _hidden, output, _hidden, rows, _hidden, norm.W, norm.Off, norm.B, norm.Eps, norm.Kind), "norm");
    }

    // ── uploads ─────────────────────────────────────────────────────────────

    private sealed class DeviceMatrix
    {
        public required IntPtr Ptr { get; init; }
        public required int Type { get; init; }
        public required int Rows { get; init; }
        public required int Cols { get; init; }

        /// <summary>4-bit weights (types 2, 3): the block scales, and each
        /// row's tensor scale (zero when every row's is 1).</summary>
        public IntPtr Scales { get; init; }
        public IntPtr RowScale { get; init; }
    }

    private const int NVFP4 = 2, MXFP4 = 3, MXFP8 = 4, INT8ROWS = 5;

    /// <summary>Matrices the engine holds as stored MXFP8.</summary>
    public int Mxfp8Matrices { get; private set; }

    /// <summary>Matrices the engine holds as stored int8 rows.</summary>
    public int Int8Matrices { get; private set; }

    /// <summary>A 4-bit weight on its way to the device: packed elements,
    /// block-scale bytes, and each row's tensor scale.</summary>
    private sealed record Fp4Source(byte[] Packed, byte[] Scales, float[] RowScale, int Type);

    /// <summary>The form the engine holds projections in. A container whose
    /// projections are stored as NVFP4 or MXFP4 (see <c>amql-cli quantise</c>)
    /// runs them as stored whatever this says; otherwise NVFP4 or MXFP4 here
    /// quantises them at load (<c>AMQL_GPU_FORMAT=nvfp4|mxfp4</c>). The
    /// embedding stays as stored, and so does the head unless
    /// <c>AMQL_GPU_FORMAT_HEAD=1</c>.</summary>
    public static GpuWeightFormat WeightFormat { get; set; } = ComputeBudget.GpuWeightFormat;

    // AMQL_GPU_FORMAT_HEAD: unset, int8 rows for a head of its own; int8, for a tied head too;
    // 1 or nvfp4, NVFP4; bf16 (or 0), as stored. Read before the switches below, which use it.
    private static readonly string? HeadFormatSetting = Environment.GetEnvironmentVariable("AMQL_GPU_FORMAT_HEAD")?.Trim().ToLowerInvariant();

    public static bool QuantiseHead { get; set; } = HeadFormatSetting is "1" or "nvfp4";

    /// <summary>Every output head as int8 rows at load (<c>AMQL_GPU_FORMAT_HEAD=int8</c>), a tied
    /// one included: a byte an element and a scale a row, half the BF16 head's read. A head
    /// stored in fewer bits keeps its form.</summary>
    public static bool Int8Head { get; set; } = HeadFormatSetting is "int8";

    /// <summary>The default: a head of its own (not the embedding table) as int8 rows. It replaces
    /// the BF16 copy, so it needs half the memory; a tied head stays BF16, since the table stays
    /// on the device for lookups and an int8 copy would be extra. Off with
    /// <c>AMQL_GPU_FORMAT_HEAD=bf16</c>. On Qwen4-35B-A3B NVFP4 GPTQ: KL 0.0003 to the BF16 head,
    /// top-1 98.8%, decode +5% on an RTX 5090 (docs/gpu-performance.md).</summary>
    public static bool Int8UntiedHead { get; set; } = string.IsNullOrEmpty(HeadFormatSetting);

    /// <summary>The gated residual's mixes (down, up and write gates) as MXFP8 at load
    /// (<c>AMQL_GPU_FORMAT_HYPER=mxfp8</c>): half the BF16 read of the two reads a layer makes.</summary>
    public static bool Fp8Hyper { get; set; } = Environment.GetEnvironmentVariable("AMQL_GPU_FORMAT_HYPER") is "mxfp8";

    /// <summary>The output head: as stored, or with <see cref="QuantiseHead"/> NVFP4 (in
    /// <see cref="WeightFormat"/> when that quantises, else NVFP4 alone, every other weight
    /// as stored). The head is a decode step's largest stored-BF16 read (vocabulary x hidden),
    /// and it alone is a smaller change to the logits than quantising every projection. The
    /// format is set inside the build, so a patch or refresh that rebuilds it keeps it.</summary>
    private DeviceMatrix HeadMatrix(WeightLoader weights, OperandRef operand, int rows, int cols, bool linear, bool tied)
    {
        if (Int8Head || (Int8UntiedHead && !tied && !QuantiseHead))
        {
            return Matrix8(weights, operand, rows, cols, int8: true, project: false, linear: linear);
        }
        if (!QuantiseHead || WeightFormat != GpuWeightFormat.Fp16)
        {
            return Matrix(weights, operand, rows, cols, project: QuantiseHead, linear: linear);
        }
        return Head4(weights, operand, rows, cols, linear);
    }

    /// <summary>A head at NVFP4 whatever the other weights are held as.</summary>
    private DeviceMatrix Head4(WeightLoader weights, OperandRef operand, int rows, int cols, bool linear = false) =>
        Leaf(weights, [operand], (e, w) =>
        {
            var saved = e._stackFormat;
            e._stackFormat = GpuWeightFormat.Nvfp4;
            try
            {
                return e.BuildMatrix(w, operand, rows, cols, project: true, linear: linear);
            }
            finally
            {
                e._stackFormat = saved;
            }
        });

    /// <summary>Matrices the engine holds at 4 bits, and their device bytes.</summary>
    public int Fp4Matrices { get; private set; }
    public long Fp4Bytes { get; private set; }

    private Fp4Source? Fp4Of(WeightLoader weights, OperandRef operand, int rows, int cols, bool project)
    {
        if (weights.StoredRawFp4(operand) is { } raw)
        {
            if (raw.Rows != rows || raw.Cols != cols)
            {
                throw new ContainerException($"'{operand.ObjectId}/{operand.TensorName}' is [{raw.Rows}, {raw.Cols}], expected [{rows}, {cols}]");
            }
            var rowScale = new float[rows];
            Array.Fill(rowScale, raw.Global);
            return new Fp4Source(raw.Elements, raw.Scales, rowScale, raw.Mxfp4 ? MXFP4 : NVFP4);
        }
        if (weights.StoredFp4(operand) is { } stored)
        {
            if (stored.Rows != rows || stored.Cols != cols)
            {
                throw new ContainerException($"'{operand.ObjectId}/{operand.TensorName}' is [{stored.Rows}, {stored.Cols}], expected [{rows}, {cols}]");
            }
            return FromScaled(stored, rows);
        }
        var format = _stackFormat ?? WeightFormat;   // a drafter's experts may be quantised alone (GpuEngine.HostExperts.cs)
        if (!project || format == GpuWeightFormat.Fp16 || cols % 32 != 0)
        {
            return null;
        }
        // From the stored values, not a BF16-resident copy: the same 4 bits a
        // compiled container holds.
        var values = weights.StoredValues(operand, rows, cols);
        if (format == GpuWeightFormat.Mxfp4)
        {
            var mx = Mxfp4.Quantize(values, rows, cols);
            return new Fp4Source(mx.Packed, mx.BlockScales, Enumerable.Repeat(1f, rows).ToArray(), MXFP4);
        }
        return FromScaled(Nvfp4.QuantizeParallel(values, rows, cols, new ParallelOptions { MaxDegreeOfParallelism = ComputeBudget.Cores }), rows);
    }

    /// <summary>A stored or freshly quantised FP4 matrix in the engine's
    /// layout, or null when its blocks are neither NVFP4's nor MXFP4's.</summary>
    private static Fp4Source? FromScaled(ScaledMatrix m, int rows)
    {
        if (m.Element != Dtype.FP4 || m.BlockRows != 1)
        {
            return null;
        }
        if (m.IsNvfp4)
        {
            var bytes = new byte[m.Scales.Length];
            for (int i = 0; i < bytes.Length; i++)
            {
                bytes[i] = BitPattern.EncodeF8E4M3(m.Scales[i]);
            }
            return new Fp4Source(m.Elements, bytes, Enumerable.Repeat(m.Global, rows).ToArray(), NVFP4);
        }
        if (m.BlockCols == Mxfp4.BlockElements && m.ScaleCols * Mxfp4.BlockElements == m.Cols)
        {
            var bytes = new byte[m.Scales.Length];
            for (int i = 0; i < bytes.Length; i++)
            {
                float s = m.Scales[i];
                int bits = BitConverter.SingleToInt32Bits(s);
                if (s <= 0 || (bits & 0x007FFFFF) != 0)
                {
                    return null;   // not a power of two: not E8M0
                }
                bytes[i] = (byte)((bits >> 23) & 0xFF);
            }
            return new Fp4Source(m.Elements, bytes, Enumerable.Repeat(m.Global, rows).ToArray(), MXFP4);
        }
        return null;
    }

    private static float[] Widen(ushort[] bits)
    {
        var f = new float[bits.Length];
        for (int i = 0; i < f.Length; i++)
        {
            f[i] = BitConverter.Int32BitsToSingle(bits[i] << 16);
        }
        return f;
    }

    private DeviceMatrix UploadFp4(Fp4Source source, int rows, int cols)
    {
        var matrix = new DeviceMatrix
        {
            Ptr = UploadBytes(source.Packed),
            Type = source.Type,
            Rows = rows,
            Cols = cols,
            Scales = UploadBytes(source.Scales),
            RowScale = source.RowScale.All(v => v == 1f) ? IntPtr.Zero : UploadFloats(source.RowScale),
        };
        Fp4Matrices++;
        Fp4Bytes += source.Packed.LongLength + source.Scales.LongLength + (matrix.RowScale == IntPtr.Zero ? 0 : rows * 4L);
        return matrix;
    }

    private IntPtr UploadBytes(byte[] data)
    {
        var ptr = Alloc(Math.Max(16, data.LongLength));
        var handle = GCHandle.Alloc(data, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, ptr, handle.AddrOfPinnedObject(), (nuint)data.LongLength), "upload");
        }
        finally
        {
            handle.Free();
        }
        return ptr;
    }

    private sealed class LayerDevice
    {
        public required LayerPlan Plan { get; init; }
        public (IntPtr W, IntPtr B, float Off, float Eps, int Kind)? PreAttn, PostAttn, PreFfn, PostFfn;
        public DeviceMatrix? Qkv, O, In, Out, Up, Down;

        /// <summary>The same layer, for other forms of its projections to be put in.</summary>
        public LayerDevice WithMatrices() => (LayerDevice)MemberwiseClone();

        public IntPtr QkvBias, OBias, UpBias, DownBias;
        public IntPtr QNormW, KNormW;
        public float QNormOff, QNormEps, KNormOff, KNormEps;

        /// <summary>QK norms over the whole projected row (OLMo 2) rather
        /// than per head: run as row norms on the projection, not in the
        /// per-head prep.</summary>
        public bool QNormRow, KNormRow;
        public IntPtr InvFreq;
        public IntPtr InvFreqLong;   // for sequences past the trained length; InvFreq without a context extension
        public int RopePairs;
        public double RopeScale = 1.0;
        public IntPtr ConvW, ALog, DtBias, GdnNormW;
        public long StateBytes, ConvHistoryBytes;
        public int Act;

        /// <summary>&gt; 0: each head's value is RMS-normalised, without a weight.</summary>
        public float VNormEps;
        public float OutScale = 1f;
        public MoeDevice? Moe;

        /// <summary>A tensor-parallel coordinator's routing of a layer whose experts are divided.</summary>
        public TpRouteDevice? TpRoute;

        /// <summary>The attention's block-sparse indexer (GpuEngine.Indexed.cs), or null.</summary>
        public IndexDevice? Index;

        /// <summary>The layer's gated residual reads (GpuEngine.Hyper.cs), or null.</summary>
        public HyperDevice? MixerHc, FfnHc;

        /// <summary>The layer's hashed n-gram embedding (GpuEngine.Ngram.cs), or null.</summary>
        public NgramDevice? Ngram;
    }

    /// <summary>A layer's routed experts: gate and up rows of every expert end to
    /// end in one matrix, down rows in another.</summary>
    private sealed class MoeDevice
    {
        public required RoutedFfnOp Op { get; init; }
        public required DeviceMatrix Router, GateUp, Down;
        public IntPtr RouterScale, ExpertScale;
        public (IntPtr W, IntPtr B, float Off, float Eps, int Kind)? DenseOut, RoutedIn, RoutedOut;
        public int Act;

        /// <summary>The shared expert every token also passes through, and its
        /// sigmoid gate (GpuEngine.cs's RoutedFfn); null without one.</summary>
        public DeviceMatrix? SharedGateUp, SharedDown;
        public IntPtr SharedUpBias, SharedDownBias, SharedGateW;
        public int SharedAct;
        public bool SharedGated;
    }

    /// <summary>
    /// The model's own multi-token-prediction drafter (Qwen 3.5, Qwen3-Next):
    /// one decoder layer shaped like the stack's full-attention layers, which
    /// reads the final-normed hidden state at position t beside the embedding
    /// of token t+1, <c>fc([norm_e(embed(t+1)) ; norm_h(h_t)])</c>, and through
    /// its own final norm and the shared head predicts token t+2. It keeps a KV
    /// cache of its own, one row per position. A drafter fitted for a model that ships none
    /// may have no layer: its projector's output goes straight to the norm and the head, and it
    /// keeps no cache.
    /// </summary>
    private sealed class MtpDevice
    {
        public required LayerDevice? Layer;
        public DeviceMatrix? Fc;
        public required (IntPtr W, IntPtr B, float Off, float Eps, int Kind) PreEmbed, PreHidden, Norm;
        public required int KvDim;

        /// <summary>The multi-stream form (a stack under a gated residual, Qwen4's): the drafter reads
        /// the residual's streams before the final mixer, each through the same <see cref="FcHidden"/>
        /// after one norm over all of them (<see cref="PreHidden"/>), plus the next token's embedding
        /// through <see cref="PreEmbed"/> and <see cref="FcEmbed"/> added to every stream; its layer
        /// is the stack's full-attention layer over those streams, and its own <see cref="Mixer"/>
        /// narrows them for the shared head. The streams before that mixer are what the next draft
        /// reads. Null in the one-stream form.</summary>
        public DeviceMatrix? FcEmbed, FcHidden;
        public HyperDevice? Mixer;
        public bool Streams => Mixer is not null;

        private const string Stack = "mtp.stack";

        public static MtpDevice? TryUpload(GpuEngine engine, WeightLoader weights, ComponentOpPlan plan)
        {
            if (plan.FinalMixer is { } finalMixer)
            {
                return TryUploadStreams(engine, weights, plan, finalMixer);
            }
            var fc = new OperandRef(Stack, "fc.weight");
            if (!weights.Contains(fc) || plan.FinalNorm is not { } finalNorm)
            {
                return null;
            }
            NormOp Top(string name) => new()
            {
                Weight = new OperandRef(Stack, name), Kind = finalNorm.Kind, Eps = finalNorm.Eps,
                WeightOffset = finalNorm.WeightOffset, Width = finalNorm.Width,
            };
            int hidden = plan.HiddenSize;
            if (!weights.Contains(new OperandRef(Stack, "layers.0.self_attn.q_proj.weight")))
            {
                // A projector and its norms alone.
                foreach (var name in new[] { "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "norm.weight" })
                {
                    if (!weights.Contains(new OperandRef(Stack, name)))
                    {
                        return null;
                    }
                }
                return new MtpDevice
                {
                    Layer = null,
                    Fc = engine.Matrix(weights, fc, hidden, 2 * hidden, project: true),
                    PreEmbed = engine.Norm(weights, Top("pre_fc_norm_embedding.weight")),
                    PreHidden = engine.Norm(weights, Top("pre_fc_norm_hidden.weight")),
                    Norm = engine.Norm(weights, Top("norm.weight")),
                    KvDim = 1,
                };
            }
            // The drafter's layer has the shape of the stack's full-attention layers.
            int trunk = plan.Layers.FindLastIndex(l => l.Attention is not null && l.Ffn?.Dense is not null);
            if (trunk < 0)
            {
                return null;
            }
            var src = plan.Layers[trunk];
            string prefix = $"{trunk}.";
            OperandRef Rebind(OperandRef r) => r.TensorName.StartsWith(prefix, StringComparison.Ordinal)
                ? new OperandRef(Stack, "layers.0." + r.TensorName[prefix.Length..])
                : throw new UnsupportedOperatorException($"MTP: cannot rebind {r.ObjectId}/{r.TensorName}");
            OperandRef? RebindOpt(OperandRef? r) => r is null ? null : Rebind(r);
            NormOp? N(NormOp? n) => n is null ? null : new NormOp
            {
                Weight = Rebind(n.Weight), Bias = RebindOpt(n.Bias), Kind = n.Kind, Eps = n.Eps,
                WeightOffset = n.WeightOffset, Width = n.Width,
            };
            var a = src.Attention!;
            var d = src.Ffn!.Dense!;
            var layer = new LayerPlan
            {
                PreAttentionNorm = N(src.PreAttentionNorm),
                PostAttentionNorm = N(src.PostAttentionNorm),
                PreFfnNorm = N(src.PreFfnNorm),
                PostFfnNorm = N(src.PostFfnNorm),
                ParallelResidual = src.ParallelResidual,
                Attention = new AttentionOp
                {
                    NumQHeads = a.NumQHeads, NumKvHeads = a.NumKvHeads, HeadDim = a.HeadDim,
                    ScoreScale = a.ScoreScale, LogitSoftcapping = a.LogitSoftcapping, Window = a.Window,
                    Causal = a.Causal, Position = a.Position, VFromK = a.VFromK, OutputGate = a.OutputGate,
                    QkNormScope = a.QkNormScope, QkNormWeightOffset = a.QkNormWeightOffset,
                    ParameterFreeQkNorm = a.ParameterFreeQkNorm, ParameterFreeQkNormEps = a.ParameterFreeQkNormEps,
                    QNorm = N(a.QNorm), KNorm = N(a.KNorm),
                    QProj = Rebind(a.QProj), KProj = Rebind(a.KProj), VProj = Rebind(a.VProj), OProj = Rebind(a.OProj),
                    QBias = RebindOpt(a.QBias), KBias = RebindOpt(a.KBias), VBias = RebindOpt(a.VBias), OBias = RebindOpt(a.OBias),
                    RopeInterleaved = a.RopeInterleaved,
                },
                Ffn = new LayerFfn
                {
                    Dense = new DenseFfnOp
                    {
                        Up = Rebind(d.Up), Down = Rebind(d.Down), Gate = RebindOpt(d.Gate),
                        GateBias = RebindOpt(d.GateBias), UpBias = RebindOpt(d.UpBias), DownBias = RebindOpt(d.DownBias),
                        Activation = d.Activation, IntermediateSize = d.IntermediateSize, HiddenSize = d.HiddenSize,
                    },
                },
            };
            if (a.HeadGate is not null || a.Indexer is not null || a.VFromK)
            {
                return null;
            }
            foreach (var name in new[] { "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "norm.weight", "layers.0.self_attn.q_proj.weight" })
            {
                if (!weights.Contains(new OperandRef(Stack, name)))
                {
                    return null;
                }
            }
            return new MtpDevice
            {
                Layer = engine.UploadDrafterLayer(weights, layer),
                Fc = engine.Matrix(weights, fc, hidden, 2 * hidden, project: true),
                PreEmbed = engine.Norm(weights, Top("pre_fc_norm_embedding.weight")),
                PreHidden = engine.Norm(weights, Top("pre_fc_norm_hidden.weight")),
                Norm = engine.Norm(weights, Top("norm.weight")),
                KvDim = a.KvDim,
            };
        }
        /// <summary>The multi-stream form (see <see cref="Streams"/>): null when the container's
        /// drafter is not of it.</summary>
        private static MtpDevice? TryUploadStreams(GpuEngine engine, WeightLoader weights, ComponentOpPlan plan, HyperConnectionOp finalMixer)
        {
            var names = new[] { "fc_embedding.weight", "fc_hidden.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight",
                "layers.0.self_attn.q_proj.weight" };
            if (names.Any(n => !weights.Contains(new OperandRef(Stack, n))))
            {
                return null;
            }
            // The drafter's layer is the stack's last full-attention layer over its own tensors
            // (layers.0.* of the drafter), without the n-gram embedding the drafter has none of.
            int trunk = plan.Layers.FindLastIndex(l => l.Attention is not null && l.MixerHyperConnection is not null);
            if (trunk < 0)
            {
                return null;
            }
            string from = $"{trunk}.", to = "layers.0.";
            OperandRef Rebind(OperandRef r) => r.TensorName.StartsWith(from, StringComparison.Ordinal)
                ? new OperandRef(Stack, to + r.TensorName[from.Length..])
                : throw new UnsupportedOperatorException($"MTP: cannot rebind {r.ObjectId}/{r.TensorName}");
            string RebindPrefix(string prefix) => prefix.StartsWith(from, StringComparison.Ordinal) ? to + prefix[from.Length..] : prefix;
            var source = plan.Layers[trunk];
            var layer = PlanRebind.Copy(new LayerPlan
            {
                Attention = source.Attention, Ffn = source.Ffn,
                MixerHyperConnection = source.MixerHyperConnection, FfnHyperConnection = source.FfnHyperConnection,
            }, Rebind, RebindPrefix);
            if (layer.Ffn?.Routed is { } routed)
            {
                ViewPackedExperts(weights.Store, routed);
            }
            var mixer = PlanRebind.Copy(finalMixer, r => new OperandRef(Stack, "hyper_connection_mixer." + r.TensorName), p => p);
            int hidden = plan.HiddenSize, width = finalMixer.Width;
            // Both norms are RMS over their whole width, with the stack's own weight offset.
            NormOp Pre(string name, int w) => new()
            {
                Weight = new OperandRef(Stack, name), Kind = NormType.RmsNorm, Eps = finalMixer.Eps,
                WeightOffset = finalMixer.NormWeightOffset, Width = w,
            };
            return new MtpDevice
            {
                Layer = engine.UploadDrafterLayer(weights, layer),
                FcEmbed = engine.Matrix(weights, new OperandRef(Stack, "fc_embedding.weight"), hidden, hidden, project: true),
                FcHidden = engine.Matrix(weights, new OperandRef(Stack, "fc_hidden.weight"), hidden, hidden, project: true),
                PreEmbed = engine.Norm(weights, Pre("pre_fc_norm_embedding.weight", hidden)),
                PreHidden = engine.Norm(weights, Pre("pre_fc_norm_hidden.weight", width)),
                Norm = default,
                Mixer = engine.UploadHyper(weights, mixer),
                KvDim = layer.Attention!.KvDim,
            };
        }

        /// <summary>A routed FFN's experts stored packed ([experts, 2 x intermediate, hidden] gate rows
        /// then up rows, and [experts, hidden, intermediate]), as checkpoints ship them, read as the
        /// one tensor per expert and role the FFN names: views of the packed bytes, nothing copied.</summary>
        private static void ViewPackedExperts(OperandStore store, RoutedFfnOp routed)
        {
            string obj = Stack;
            string gateFirst = routed.ExpertGatePrefix + "0." + routed.ExpertGateStem;
            if (store.ContainsTensor(obj, gateFirst))
            {
                return;   // stored one per expert
            }
            string module = routed.ExpertGatePrefix;   // "layers.0.mlp.experts."
            string gateUp = module + "gate_up_proj", down = module + "down_proj";
            if (!store.ContainsTensor(obj, gateUp) || !store.ContainsTensor(obj, down))
            {
                return;   // the upload names what is missing
            }
            var (gDtype, gShape, gBytes) = store.TensorInfo(obj, gateUp);
            var (dDtype, dShape, dBytes) = store.TensorInfo(obj, down);
            int e = routed.NumExperts, inter = routed.ExpertIntermediateSize, h = routed.HiddenSize;
            if (!gShape.SequenceEqual(new long[] { e, 2L * inter, h }) || !dShape.SequenceEqual(new long[] { e, h, inter }))
            {
                throw new ContainerException($"MTP: packed experts are [{string.Join(", ", gShape)}] and [{string.Join(", ", dShape)}], " +
                    $"expected [{e}, {2 * inter}, {h}] and [{e}, {h}, {inter}]");
            }
            long gPer = gBytes / e, dPer = dBytes / e, half = gPer / 2;
            for (int x = 0; x < e; x++)
            {
                store.AddView(obj, $"{routed.ExpertGatePrefix}{x}.{routed.ExpertGateStem}", gateUp, x * gPer, half, gDtype, [inter, h]);
                store.AddView(obj, $"{routed.ExpertUpPrefix}{x}.{routed.ExpertUpStem}", gateUp, x * gPer + half, half, gDtype, [inter, h]);
                store.AddView(obj, $"{routed.ExpertDownPrefix}{x}.{routed.ExpertDownStem}", down, x * dPer, dPer, dDtype, [h, inter]);
            }
        }
    }

    private DeviceMatrix Matrix(WeightLoader weights, OperandRef operand, int rows, int cols, bool project = false, bool linear = false) =>
        RememberRows(Leaf(weights, [operand], (e, w) => e.BuildMatrix(w, operand, rows, cols, project, linear)), [(operand, rows)]);

    /// <summary>A weight quantised at load to 8 bits: int8 rows, or MXFP8. One stored in
    /// fewer bits than BF16 (4-bit, MXFP8, int8 rows) keeps its form, as does an MXFP8 one
    /// whose columns do not fill its blocks.</summary>
    private DeviceMatrix Matrix8(WeightLoader weights, OperandRef operand, int rows, int cols, bool int8, bool project, bool linear) =>
        Leaf(weights, [operand], (e, w) => e.BuildMatrix8(w, operand, rows, cols, int8, project, linear));

    private DeviceMatrix BuildMatrix8(WeightLoader weights, OperandRef operand, int rows, int cols, bool int8, bool project, bool linear)
    {
        if ((!int8 && cols % Mxfp8.BlockElements != 0)
            || weights.StoredInt8Rows(operand, rows, cols) is not null
            || weights.StoredMxfp8(operand, rows, cols) is not null
            || weights.StoredRawFp4(operand) is not null
            || weights.StoredFp4(operand) is not null)
        {
            return BuildMatrix(weights, operand, rows, cols, project, linear);
        }
        var key = (operand.ObjectId, operand.TensorName + (int8 ? "#i8" : "#fp8"));
        if (_matrixCache.TryGetValue(key, out var hit))
        {
            return hit;
        }
        // An int8 row's scale is its own peak, so a node's rows of a divided head take the whole head's codes.
        var values = weights.StoredValues(operand, rows, cols, rowsAlone: int8);
        if (int8)
        {
            var (codes, rowScale) = Int8Rows.Quantize(values, rows, cols);
            return _matrixCache[key] = UploadInt8Rows([(codes, rowScale)], rows, cols);
        }
        var fp8 = Mxfp8.Quantize(values, rows, cols);
        return _matrixCache[key] = UploadMxfp8([(fp8.Elements, fp8.Mxfp8ScaleBytes())], rows, cols);
    }

    private DeviceMatrix BuildMatrix(WeightLoader weights, OperandRef operand, int rows, int cols, bool project, bool linear)
    {
        if ((project || linear) && weights.StoredInt8Rows(operand, rows, cols) is { } i8)
        {
            // A projection stored as int8 rows stays so: a byte an element and a scale a row.
            var i8Key = (operand.ObjectId, operand.TensorName + "#i8");
            if (_matrixCache.TryGetValue(i8Key, out var hitI8))
            {
                return hitI8;
            }
            return _matrixCache[i8Key] = UploadInt8Rows([i8], rows, cols);
        }
        if ((project || linear) && weights.StoredMxfp8(operand, rows, cols) is { } fp8)
        {
            // A projection stored MXFP8 stays so: a byte an element and an exponent per 32.
            var fp8Key = (operand.ObjectId, operand.TensorName + "#fp8");
            if (_matrixCache.TryGetValue(fp8Key, out var hit8))
            {
                return hit8;
            }
            return _matrixCache[fp8Key] = UploadMxfp8([(fp8.Elements, fp8.Scales)], rows, cols);
        }
        if (DirectRawFp4(weights, operand, rows, cols) is { } raw)
        {
            var rawKey = (operand.ObjectId, operand.TensorName + "#fp4");
            if (_matrixCache.TryGetValue(rawKey, out var hit))
            {
                return hit;
            }
            return _matrixCache[rawKey] = ReadRawFp4(weights, cols, [(operand, rows)], [raw], alwaysRowScale: false);
        }
        var fp4 = Fp4Of(weights, operand, rows, cols, project);
        var key = (operand.ObjectId, operand.TensorName + (fp4 is null ? "" : "#fp4"));
        if (_matrixCache.TryGetValue(key, out var cached))
        {
            return cached;
        }
        if (fp4 is not null)
        {
            return _matrixCache[key] = UploadFp4(fp4, rows, cols);
        }
        if (DirectBf16Bytes(weights, operand, rows, cols) is var stored and >= 0)
        {
            return _matrixCache[key] = ReadBf16(weights, operand, stored, rows, cols);
        }
        var (bf16, f32) = weights.DeviceSource(operand, rows, cols);
        var matrix = bf16 is not null
            ? new DeviceMatrix { Ptr = Upload(bf16), Type = BF16, Rows = rows, Cols = cols }
            : new DeviceMatrix { Ptr = UploadFloats(f32!), Type = F32, Rows = rows, Cols = cols };
        _matrixCache[key] = matrix;
        return matrix;
    }

    /// <summary>Weights that share an input, stacked by rows into one device
    /// matrix so a single pass over them produces every output. BF16 when
    /// every part is BF16, otherwise all f32 (BF16 widens exactly).</summary>
    private DeviceMatrix Concat(WeightLoader weights, int cols, params (OperandRef Operand, int Rows)[] parts) =>
        Concat(weights, cols, stored8: true, parts);

    /// <summary><see cref="Concat(WeightLoader, int, ValueTuple{OperandRef, int}[])"/>; with
    /// <paramref name="stored8"/>, parts all stored MXFP8 stay so (for the linear kernels).</summary>
    private DeviceMatrix Concat(WeightLoader weights, int cols, bool stored8, params (OperandRef Operand, int Rows)[] parts) =>
        RememberRows(Leaf(weights, parts.Select(p => p.Operand), (e, w) => e.BuildConcat(w, cols, stored8, parts)), parts);

    private DeviceMatrix BuildConcat(WeightLoader weights, int cols, bool stored8, (OperandRef Operand, int Rows)[] parts)
    {
        int rows = parts.Sum(p => p.Rows);
        // 4-bit when every part is, in one format: elements and block scales
        // stack by rows, and each row keeps its own part's tensor scale.
        if (DirectRawFp4(weights, cols, parts) is { } layouts)
        {
            return ReadRawFp4(weights, cols, parts, layouts, alwaysRowScale: false);
        }
        var i8 = stored8 ? parts.Select(p => weights.StoredInt8Rows(p.Operand, p.Rows, cols)).ToArray() : [null];
        if (i8.All(f => f is not null))
        {
            return UploadInt8Rows(i8.Select(f => f!.Value).ToArray(), rows, cols);
        }
        var fp8 = stored8 ? parts.Select(p => weights.StoredMxfp8(p.Operand, p.Rows, cols)).ToArray() : [null];
        if (fp8.All(f => f is not null))
        {
            return UploadMxfp8(fp8.Select(f => f!.Value).ToArray(), rows, cols);
        }
        var fp4 = parts.Select(p => Fp4Of(weights, p.Operand, p.Rows, cols, project: true)).ToArray();
        if (fp4.All(f => f is not null) && fp4.Select(f => f!.Type).Distinct().Count() == 1)
        {
            var packed = Joined(fp4.Select(f => f!.Packed));
            var scales = Joined(fp4.Select(f => f!.Scales));
            var rowScale = Joined(fp4.Select(f => f!.RowScale));
            return UploadFp4(new Fp4Source(packed, scales, rowScale, fp4[0]!.Type), rows, cols);
        }
        if (ReadBf16Concat(weights, cols, parts) is { } direct)
        {
            return direct;
        }
        var sources = parts.Select(p => weights.DeviceSource(p.Operand, p.Rows, cols)).ToArray();
        if (sources.All(s => s.Bf16 is not null))
        {
            var all = new ushort[(long)rows * cols];
            long offset = 0;
            foreach (var s in sources)
            {
                s.Bf16!.CopyTo(all, offset);
                offset += s.Bf16!.Length;
            }
            return new DeviceMatrix { Ptr = Upload(all), Type = BF16, Rows = rows, Cols = cols };
        }
        var f32 = new float[(long)rows * cols];
        long at = 0;
        foreach (var s in sources)
        {
            if (s.F32 is { } values)
            {
                values.CopyTo(f32, at);
                at += values.Length;
            }
            else
            {
                foreach (var bits in s.Bf16!)
                {
                    f32[at++] = BitConverter.Int32BitsToSingle(bits << 16);
                }
            }
        }
        return new DeviceMatrix { Ptr = UploadFloats(f32), Type = F32, Rows = rows, Cols = cols };
    }

    /// <summary>MXFP8 parts stacked by rows: elements end to end, exponents end to end.</summary>
    private DeviceMatrix UploadMxfp8((byte[] Elements, byte[] Scales)[] parts, int rows, int cols)
    {
        var matrix = new DeviceMatrix
        {
            Ptr = UploadBytes(Joined(parts.Select(p => p.Elements))),
            Scales = UploadBytes(Joined(parts.Select(p => p.Scales))),
            Type = MXFP8,
            Rows = rows,
            Cols = cols,
        };
        Mxfp8Matrices++;
        return matrix;
    }

    /// <summary>int8-row parts stacked by rows: elements end to end, row scales end to end.</summary>
    private DeviceMatrix UploadInt8Rows((byte[] Elements, float[] RowScale)[] parts, int rows, int cols)
    {
        var matrix = new DeviceMatrix
        {
            Ptr = UploadBytes(Joined(parts.Select(p => p.Elements))),
            RowScale = UploadFloats(Joined(parts.Select(p => p.RowScale))),
            Type = INT8ROWS,
            Rows = rows,
            Cols = cols,
        };
        Int8Matrices++;
        return matrix;
    }

    private static T[] Joined<T>(IEnumerable<T[]> parts) where T : unmanaged
    {
        var list = parts.ToList();
        var all = new T[list.Sum(p => p.LongLength)];
        long at = 0;
        foreach (var part in list)
        {
            part.CopyTo(all, at);
            at += part.LongLength;
        }
        return all;
    }

    /// <summary>The biases of stacked weights, zeros where a part has none;
    /// null when no part has one.</summary>
    private IntPtr ConcatBias(WeightLoader weights, params (OperandRef? Operand, int Width)[] parts)
    {
        if (parts.All(p => p.Operand is null))
        {
            return IntPtr.Zero;
        }
        var all = new float[parts.Sum(p => p.Width)];
        int offset = 0;
        foreach (var (operand, width) in parts)
        {
            if (operand is not null)
            {
                weights.Vector(operand, width).CopyTo(all, offset);
            }
            offset += width;
        }
        return UploadFloats(all);
    }

    private (IntPtr W, IntPtr B, float Off, float Eps, int Kind) Norm(WeightLoader weights, NormOp norm) =>
        (Vector(weights, norm.Weight, norm.Width), OptionalVector(weights, norm.Bias, norm.Width),
         norm.WeightOffset, (float)norm.Eps, norm.Kind == NormType.LayerNorm ? 1 : 0);

    private IntPtr Vector(WeightLoader weights, OperandRef operand, int width)
    {
        var key = (operand.ObjectId, operand.TensorName);
        if (!_vectorCache.TryGetValue(key, out var ptr))
        {
            ptr = UploadFloats(weights.Vector(operand, width));
            _vectorCache[key] = ptr;
        }
        return ptr;
    }

    private IntPtr OptionalVector(WeightLoader weights, OperandRef? operand, int width) =>
        operand is null ? IntPtr.Zero : Vector(weights, operand, width);

    private IntPtr Upload(ushort[] data)
    {
        var ptr = Alloc((long)data.Length * 2);
        var handle = GCHandle.Alloc(data, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, ptr, handle.AddrOfPinnedObject(), (nuint)((long)data.Length * 2)), "upload");
        }
        finally
        {
            handle.Free();
        }
        return ptr;
    }

    private IntPtr UploadFloats(float[] data)
    {
        var ptr = Alloc((long)data.Length * 4);
        var handle = GCHandle.Alloc(data, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, ptr, handle.AddrOfPinnedObject(), (nuint)((long)data.Length * 4)), "upload");
        }
        finally
        {
            handle.Free();
        }
        return ptr;
    }

    private IntPtr Alloc(long bytes)
    {
        if (_recordingWeights && _adopt is { } adopt)
        {
            // Writing new weights over a serving engine's: its memory, in the order it was allocated.
            if (!adopt.TryDequeue(out var given) || given.Bytes != bytes)
            {
                throw new WeightLayoutException(given.Ptr == IntPtr.Zero
                    ? "the new weights need more device buffers than the engine holds"
                    : $"a weight buffer of {bytes} bytes where the engine holds {given.Bytes}");
            }
            _weightAllocations.Add(given);
            _openScope?.Allocs.Add(given);
            return given.Ptr;
        }
        if (_allocHost)
        {
            // An expert stack placed in host memory (GpuEngine.HostExperts.cs): kept out of the device's
            // weight buffers and of the leaf's, so a weight swap or patch never copies device bytes onto it.
            return AllocHostWeight(bytes);
        }
        if (_recordingWeights && DeviceBudget.Cap is { } cap)
        {
            // The weights the plan keeps on the device do not shrink with the context or the batch: stopped here,
            // before the device overfills, rather than spilling into system memory. Counted against what the process
            // holds where the OS measures it (other models' weights and scratch included), else this engine's weights.
            var (held, measured, _) = DeviceBudget.ProcessHeld();
            if (DeviceBudget.WeightsRefusal(cap, measured ? Math.Max(held, _capWeightBytes) : _capWeightBytes, _capWeightBytes, bytes) is { } refusal)
            {
                throw new GpuMemoryCapException(refusal);
            }
        }
        IntPtr ptr = _mapExperts && _inExpertStack && _recordingWeights && bytes >= 2 * ExpertPages.Block
            ? ExpertPages.Map(bytes, IntPtr.Zero, null) : IntPtr.Zero;
        if (ptr == IntPtr.Zero)
        {
            int status = Native.amqe_alloc(out ptr, (nuint)Math.Max(16, bytes));
            if (status == OutOfDeviceMemory)
            {
                throw new CudaException(NoRoom(bytes));
            }
            Check(status, $"allocate {bytes} bytes");
        }
        else
            CountMapped(bytes);
        _allocations.Add(ptr);
        if (_recordingWeights)
        {
            _builtBytes += bytes;
        }
        if (_recordingWeights)
        {
            _weightAllocations.Add((ptr, bytes));
            _openScope?.Allocs.Add((ptr, bytes));
            _capWeightBytes += bytes;
        }
        return ptr;
    }

    private const int OutOfDeviceMemory = -2;

    /// <summary>What an allocation the device (or <c>--gpu-memory</c>) has no room for says: the size asked, what the
    /// process holds, and the limit it ran into.</summary>
    internal static string NoRoom(long bytes)
    {
        var (held, measured, _) = DeviceBudget.ProcessHeld();
        string holds = measured ? $"; this process holds {DeviceBudget.Gib(held)}" : "";
        string asked = bytes < 1L << 28 ? $"{Math.Max(1, bytes >> 20)} MiB" : DeviceBudget.Gib(bytes);
        return DeviceBudget.Cap is { } cap
            ? $"GPU memory: no room for {asked} more under --gpu-memory {DeviceBudget.Gib(cap)}{holds}. Raise --gpu-memory, or lower the context or the number of requests served together"
            : $"GPU memory: the device has no room for {asked} more{holds}";
    }

    // The device bytes this engine's own weight buffers took while it built them, against --gpu-memory (DeviceBudget).
    private long _capWeightBytes;

    private (IntPtr K, IntPtr V) AllocPair(long bytes)
    {
        var k = Alloc(bytes);
        try
        {
            return (k, Alloc(bytes));
        }
        catch
        {
            Free(k);
            throw;
        }
    }

    private void Free(IntPtr ptr)
    {
        if (_recordingWeights)
        {
            int at = _weightAllocations.FindIndex(a => a.Ptr == ptr);
            if (at >= 0)
            {
                if (_allocations.Contains(ptr))
                {
                    _capWeightBytes -= _weightAllocations[at].Bytes;
                }
                _weightAllocations.RemoveAt(at);
            }
            _openScope?.Allocs.RemoveAll(a => a.Ptr == ptr);
        }
        if (!_allocations.Remove(ptr))
        {
            return;   // adopted memory: the serving engine's, never freed here
        }
        ReleaseAllocation(ptr);
    }

    private static void Check(int status, string what)
    {
        if (status != 0)
        {
            throw new CudaException($"GPU engine: {what} failed (status {status})");
        }
        if (_marks is not null && _markOn != IntPtr.Zero)
        {
            Native.amqe_mark(_markOn);
            _marks.Add(what);
            return;
        }
        if (OpTimes is { } times && _profiled != IntPtr.Zero)
        {
            Native.amqe_sync(_profiled);
            long now = System.Diagnostics.Stopwatch.GetTimestamp();
            times[what] = times.GetValueOrDefault(what) + (now - _profiledAt);
            _profiledAt = System.Diagnostics.Stopwatch.GetTimestamp();
        }
    }

    /// <summary>Profiling: while set, every device call is waited for and its
    /// time added here by name (Stopwatch ticks), over the prompt rows run
    /// through <see cref="Profile"/>. Waiting costs each call some microseconds
    /// and loses the overlap between kernels: it says where time goes, not how much.</summary>
    internal static Dictionary<string, long>? OpTimes { get; private set; }

    // While a decode step is profiled: the device calls it made, in order.
    [ThreadStatic] private static List<string>? _marks;
    [ThreadStatic] private static IntPtr _markOn;

    /// <summary>Time by device call in decode steps, as the GPU ran them (an event
    /// after each call), microseconds a step. The kernels are launched one by one
    /// rather than from a captured graph, whose events cannot be read.</summary>
    /// <param name="rows">Tokens a step: more than one is what a verify runs, but for its head.</param>
    public IReadOnlyList<(string Op, double Microseconds)> ProfileDecode(int[] prompt, int steps, int rows = 1)
    {
        if (_visits is not null)
        {
            throw NotOnVisits("a decode profile");
        }
        var seq = NewSequence();
        try
        {
            Reserve(seq, prompt.Length + steps * rows + 8);
            int token = Sampler.ArgMax(Prefill(seq, prompt));
            var totals = new Dictionary<string, double>();
            float[] times = new float[4096];
            for (int i = 0; i < steps; i++)
            {
                Check(Native.amqe_marks_begin(_engine), "marks");
                _marks = [];
                _markOn = _engine;
                // The step's kernels, launched one by one.
                var logits = Prefill(seq, Enumerable.Range(0, rows).Select(r => r == 0 ? token : prompt[(i * rows + r) % prompt.Length]).ToArray());
                _markOn = IntPtr.Zero;
                token = Sampler.ArgMax(logits);
                int n = Native.amqe_marks_end(_engine, times, times.Length);
                for (int k = 0; i > 0 && k < Math.Min(n, _marks.Count); k++)
                {
                    totals[_marks[k]] = totals.GetValueOrDefault(_marks[k]) + times[k];
                }
            }
            return totals.OrderByDescending(kv => kv.Value).Select(kv => (kv.Key, kv.Value * 1000 / (steps - 1))).ToList();
        }
        finally
        {
            _marks = null;
            _markOn = IntPtr.Zero;
            _graphReady = false;
            Release(seq);
        }
    }

    [ThreadStatic] private static IntPtr _profiled;
    [ThreadStatic] private static long _profiledAt;

    /// <summary>Time by device call over <paramref name="repeat"/> runs of the
    /// tokens as one prompt on a fresh sequence, microseconds a run.</summary>
    public IReadOnlyList<(string Op, double Microseconds)> Profile(ReadOnlySpan<int> tokens, int repeat)
    {
        if (_visits is not null)
        {
            throw NotOnVisits("a profile");
        }
        var seq = NewSequence();
        try
        {
            Prefill(seq, tokens);
            var ids = tokens.ToArray();
            OpTimes = new Dictionary<string, long>();
            for (int i = 0; i < repeat; i++)
            {
                _profiled = IntPtr.Zero;
                Reset(seq);
                _profiled = _engine;
                _profiledAt = System.Diagnostics.Stopwatch.GetTimestamp();
                Prefill(seq, ids);
            }
            return OpTimes.OrderByDescending(kv => kv.Value)
                .Select(kv => (kv.Key, kv.Value * 1e6 / System.Diagnostics.Stopwatch.Frequency / repeat)).ToList();
        }
        finally
        {
            OpTimes = null;
            _profiled = IntPtr.Zero;
            Release(seq);
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        DropPendingPatch();   // a worker's prepared weight change not yet applied (GpuEngine.ShardPatch.cs)
        FinishDeferredReads(quiet: true);   // nothing is freed under a read still landing
        if (Timing && _timedSteps > 0)
        {
            double us(long t) => t * 1e6 / System.Diagnostics.Stopwatch.Frequency / _timedSteps;
            Console.Error.WriteLine($"gpu engine: {_timedSteps} steps, per step launch {us(_launchTicks):F1} us, " +
                                    $"wait {us(_syncTicks):F1} us, logits copy {us(_copyTicks):F1} us");
        }
        if (_engine != IntPtr.Zero)
        {
            Native.amqe_sync(_engine);
            DropPasses();
            FreeTpSchedule();   // a distributed engine's captured segments (GpuEngine.Shard.cs); none otherwise
        }
        FreeAudio();
        FreeVocabulary();       // a distributed coordinator's host lookups (GpuEngine.Vocabulary.cs); none otherwise
        if (_visits is { } visits)
        {
            DropRowsGraphs(null);   // GpuEngine.VisitRows.cs
            foreach (var seq in _sequences)
            {
                if (seq.Depth is { } depth && depth.Graph != IntPtr.Zero)
                {
                    Native.amqe_pass_free(depth.Graph);
                    depth.Graph = IntPtr.Zero;
                }
            }
            Native.amqe_host_free(visits.Base.HostTokens);
            Native.amqe_host_free(visits.HostLogits);
            visits.Walk?.Ops.FreeStaging();
            _visits = null;
        }
        foreach (var ptr in _allocations)
        {
            ReleaseAllocation(ptr);
        }
        _allocations.Clear();
        if (_pageReaders is { } readers) Interlocked.Decrement(ref readers.Count);
        ReleaseGrams();
        if (_factor != IntPtr.Zero)
        {
            Native.amqe_free(_factor);
            _factor = IntPtr.Zero;
        }
        if (_hostToken != IntPtr.Zero)
        {
            Native.amqe_host_free(_hostToken);
        }
        if (_block is { HostManyDrafts: not 0 })
        {
            HostFree(_block.HostManyDrafts);
        }
        FreeKeptHidden();
        FreeRowStep();
        FreeNgramPinned();
        FreeHostWeights();
        if (_hostPrefillLogits != IntPtr.Zero)
        {
            Native.amqe_host_free(_hostPrefillLogits);
        }
        if (_hostLogits != IntPtr.Zero)
        {
            Native.amqe_host_free(_hostLogits);
        }
        if (_engine != IntPtr.Zero)
        {
            Native.amqe_destroy(_engine);
        }
    }

    /// <summary>--gpu-memory caps all the device memory the process holds, and the BF16
    /// copies the engine keeps of dense 4-bit matrices for prompt GEMMs are a cache: the
    /// copies get what the cap leaves beside what the process holds now and a working
    /// reserve for what grows while the model runs (KV caches, scratch, workspaces).
    /// Called once the weights are placed and again once the scratch is.</summary>
    private void CapDenseCache()
    {
        if (DeviceBudget.Cap is not { } cap)
        {
            if (ComputeBudget.GpuMemoryBytes is 0)
            {
                Check(Native.amqe_dense_cache_cap(_engine, 0), "dense cache cap");   // weights on the host: no copies either
            }
            return;
        }
        long held = DeviceBudget.ProcessHeld().Bytes;
        Check(Native.amqe_dense_cache_cap(_engine, DeviceBudget.DenseCacheCap(cap, held, DeviceBudget.WorkingReserve(cap))), "dense cache cap");
    }

    /// <summary>After a serving engine is built: logs the device memory the process holds beside the cap, and warns
    /// when it is past the cap or the cap is past what the OS lets the process keep in video memory. Quiet on a load
    /// without a cap, unless the process already holds more than the OS's budget for it.</summary>
    private void ReportDeviceMemory()
    {
        var (held, measured, osBudget) = DeviceBudget.ProcessHeld();
        long? cap = DeviceBudget.Cap;
        if (cap is not null || (osBudget is { } b && held > b))
        {
            Console.Error.WriteLine(DeviceBudget.Report(held, measured, cap, WeightBytes, osBudget));
        }
        if (cap is { } c && DeviceBudget.OverCapWarning(c, held, measured, WeightBytes) is { } over)
        {
            Console.Error.WriteLine(over);
        }
        else if (cap is { } limit && _needs is { } needs && !_plan.ReadsOnly && needs.HeadroomWarning(limit, held) is { } tight)
        {
            Console.Error.WriteLine(tight);
        }
        if (DeviceBudget.OsBudgetWarning(cap, osBudget) is { } warning)
        {
            Console.Error.WriteLine(warning);
        }
    }

    /// <summary>The priority a new engine's stream gets (one below the device's highest, which is the micromodels'); null without a device.</summary>
    internal static int? ServingStreamPriority()
    {
        if (!CudaShim.Enabled || Native.amqe_create(out IntPtr engine) != 0)
        {
            return null;
        }
        try
        {
            return Native.amqe_stream_priority(engine, out int priority) == 0 ? priority : null;
        }
        finally
        {
            Native.amqe_destroy(engine);
        }
    }

    private static class Native
    {
        private const string Lib = "amql_cuda";

        [DllImport(Lib)] public static extern int amqe_create(out IntPtr engine);
        [DllImport(Lib)] public static extern int amqe_create_background(out IntPtr engine);
        [DllImport(Lib)] public static extern int amqe_dense_cache_cap(IntPtr engine, long bytes);
        [DllImport(Lib)] public static extern void amqe_destroy(IntPtr engine);
        [DllImport(Lib)] public static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
        [DllImport(Lib)] public static extern int amqe_free(IntPtr ptr);
        [DllImport(Lib)] public static extern int amqe_host_alloc(out IntPtr ptr, nuint bytes);
        [DllImport(Lib)] public static extern int amqe_host_free(IntPtr ptr);
        [DllImport(Lib)] public static extern int amqe_upload(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
        [DllImport(Lib)] public static extern int amqe_download(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
        [DllImport(Lib)] public static extern int amqe_copy_async(IntPtr e, IntPtr dst, IntPtr src, nuint bytes, int kind);
        [DllImport(Lib)] public static extern int amqe_copy_many(IntPtr e, IntPtr[] dst, IntPtr[] src, nuint[] bytes, int n);
        [DllImport(Lib)] public static extern int amqe_memset(IntPtr e, IntPtr dst, int value, nuint bytes);
        [DllImport(Lib)] public static extern int amqe_sync(IntPtr e);
        [DllImport(Lib)] public static extern int amqe_stream_priority(IntPtr e, out int priority);
        [DllImport(Lib)] public static extern int amqe_stream_mark(IntPtr e);
        [DllImport(Lib)] public static extern int amqe_stream_wait(IntPtr e);
        [DllImport(Lib)] public static extern int amqe_download_now(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);

        [DllImport(Lib)] public static extern int amqe_tp_nvfp4(IntPtr e, int enabled);
        [DllImport(Lib)] public static extern int amqe_tp_convert(IntPtr e, IntPtr packed, IntPtr values, int rows, int cols, int pack);
        [DllImport(Lib)] public static extern int amqe_set_prefill_f32(IntPtr e, int f32);
        [DllImport(Lib)] public static extern int amqe_moe_w4a4(int on);
        [DllImport(Lib)] public static extern int amqe_dense_w4a4(int on);
        [DllImport(Lib)] public static extern int amqe_set_kv_format(IntPtr e, int fmt);
        [DllImport(Lib)] public static extern long amqe_kv_row_bytes(int hkv, int d, int fmt);
        [DllImport(Lib)] public static extern int amqe_capture_begin(IntPtr e);
        [DllImport(Lib)] public static extern int amqe_capture_end(IntPtr e);
        [DllImport(Lib)] public static extern int amqe_capture_drop(IntPtr e);
        [DllImport(Lib)] public static extern int amqe_graph_launch(IntPtr e);
        [DllImport(Lib)] public static extern int amqe_graph_launch_async(IntPtr e);

        [DllImport(Lib)]
        public static extern int amqe_linear(IntPtr e, IntPtr w, int wType, int n, int k,
            IntPtr x, int ldx, int rows, IntPtr y, int ldy,
            IntPtr bias, IntPtr residual, int ldr, float resScale, int act, int glu, IntPtr raw,
            IntPtr normW, float normOff, IntPtr normBias, float normEps, int normKind, IntPtr wScales, IntPtr rowScale);

        [DllImport(Lib)]
        public static extern int amqe_embed(IntPtr e, IntPtr table, int wType, IntPtr scales, IntPtr rowScale, IntPtr tokens, int rows, int hidden,
            float scale, int hasScale, IntPtr output);

        [DllImport(Lib)]
        public static extern int amqe_norm(IntPtr e, IntPtr x, long ldx, IntPtr output, long ldo, int rows, int cols,
            IntPtr w, float wOff, IntPtr bias, float eps, int kind);

        [DllImport(Lib)] public static extern int amqe_add_scaled(IntPtr e, IntPtr y, IntPtr b, float scale, long count);
        [DllImport(Lib)] public static extern int amqe_steer_rows(IntPtr e, IntPtr x, long ld, int rows, int cols, IntPtr v, int mode,
            float lo, float hi, IntPtr table, int n);

        [DllImport(Lib)]
        public static extern int amqe_attn_prep(IntPtr e, IntPtr qkv, int ldqkv, int rows, int hq, int hkv, int d, int gated,
            IntPtr q, IntPtr gate, IntPtr kCache, IntPtr vCache, IntPtr pos,
            IntPtr qNormW, float qNormOff, float qNormEps,
            IntPtr kNormW, float kNormOff, float kNormEps,
            IntPtr invFreq, int pairs, double ropeScale, int interleaved, int rope, float vNormEps);

        [DllImport(Lib)]
        public static extern int amqe_attn_query(IntPtr e, IntPtr proj, int hq, int d, IntPtr q, IntPtr pos,
            IntPtr qNormW, float qNormOff, float qNormEps, IntPtr invFreq, int pairs, double ropeScale, int interleaved, int rope);

        [DllImport(Lib)] public static extern int amqe_set_reach(IntPtr e, IntPtr reach);
        [DllImport(Lib)] public static extern int amqe_pass_begin(IntPtr e);
        [DllImport(Lib)] public static extern long amqe_captures_begun();
        [DllImport(Lib)] public static extern int amqe_device_wait();
        [DllImport(Lib)] public static extern int amqe_pass_end(IntPtr e, out IntPtr pass);
        [DllImport(Lib)] public static extern int amqe_pass_run(IntPtr e, IntPtr pass);
        [DllImport(Lib)] public static extern int amqe_pass_free(IntPtr pass);
        [DllImport(Lib)] public static extern int amqe_draft_pick(IntPtr e, IntPtr x, int n, IntPtr o, IntPtr o2, IntPtr share);

        [DllImport(Lib)]
        public static extern int amqe_vision_positions(IntPtr e, IntPtr x, IntPtr xs, IntPtr ys, IntPtr pos, int rows, int hidden);

        [DllImport(Lib)]
        public static extern int amqe_vision_prep(IntPtr e, IntPtr qkv, int ldqkv, int rows, int heads, int d, IntPtr q, IntPtr k, IntPtr v,
            IntPtr pos, IntPtr qNormW, IntPtr kNormW, float eps, IntPtr invFreq, int flags);

        [DllImport(Lib)]
        public static extern int amqe_vision_pool(IntPtr e, IntPtr x, IntPtr output, int tokens, int hidden, int width, int side, float scale,
            IntPtr bias, IntPtr stdScale, float eps);

        [DllImport(Lib)]
        public static extern int amqe_moe_route(IntPtr e, IntPtr w, int wType, int experts, int hidden, int topK,
            IntPtr x, int ldx, int rows, float normEps, IntPtr inScale, IntPtr expertScale, int normaliseSelected,
            IntPtr idx, IntPtr wt, IntPtr inNormW, float inNormOff, float inNormEps, IntPtr normed);

        [DllImport(Lib)] public static extern int amqe_side_begin(IntPtr e);
        [DllImport(Lib)] public static extern int amqe_side_end(IntPtr e);
        [DllImport(Lib)] public static extern int amqe_side_join(IntPtr e);

        [DllImport(Lib)]
        public static extern int amqe_moe_finish(IntPtr e, IntPtr slots, IntPtr wt, int topK, int hidden, int rows,
            IntPtr dense, IntPtr denseNormW, float denseNormOff, float denseNormEps,
            IntPtr routedNormW, float routedNormOff, float routedNormEps,
            IntPtr outNormW, float outNormOff, float outNormEps, IntPtr x, float resScale, float mul, int replace);

        [DllImport(Lib)]
        public static extern int amqe_norm_join(IntPtr e, IntPtr x, IntPtr b, int rows, int hidden, IntPtr w, float off, float eps,
            float resScale, float mul);

        [DllImport(Lib)]
        public static extern int amqe_moe_slots(IntPtr e, IntPtr idx, int pairs, IntPtr local, IntPtr slotExpert);

        [DllImport(Lib)]
        public static extern int amqe_moe_gather(IntPtr e, IntPtr slotExpert, int slots, IntPtr src0, IntPtr dst0, long bytes0,
            IntPtr src1, IntPtr dst1, long bytes1, IntPtr src2, IntPtr dst2, long bytes2);

        [DllImport(Lib)]
        public static extern int amqe_moe_experts(IntPtr e,
            IntPtr gateUp, int guType, IntPtr guScales, IntPtr guRowScale,
            IntPtr down, int dType, IntPtr dScales, IntPtr dRowScale,
            int experts, int hidden, int inter, int topK, int act,
            IntPtr x, int ldx, int rows, IntPtr idx, IntPtr wt,
            IntPtr order, IntPtr groups, IntPtr glu, IntPtr slots, out int mixed);

        [DllImport(Lib)]
        public static extern int amqe_moe_experts_range(IntPtr e,
            IntPtr gateUp, int guType, IntPtr guScales, IntPtr guRowScale,
            IntPtr down, int dType, IntPtr dScales, IntPtr dRowScale,
            int experts, int first, int hidden, int inter, int topK, int act,
            IntPtr x, int ldx, int rows, IntPtr idx, IntPtr wt, IntPtr local,
            IntPtr order, IntPtr groups, IntPtr glu, IntPtr slots, out int mixed);

        [DllImport(Lib)] public static extern void amqe_set_pdl(int on);
        [DllImport(Lib)] public static extern void amqe_set_shared_x(int gemv, int moe);
        [DllImport(Lib)] public static extern int amqe_marks_begin(IntPtr e);
        [DllImport(Lib)] public static extern int amqe_mark(IntPtr e);
        [DllImport(Lib)] public static extern int amqe_marks_end(IntPtr e, float[] milliseconds, int most);

        [DllImport(Lib)]
        public static extern int amqe_moe_gram(IntPtr e, IntPtr idx, IntPtr wt, int rows, int topK, int experts,
            IntPtr x, int ldx, int xDiv, int k, IntPtr order, IntPtr groups, IntPtr tmp, IntPtr h, long[] rowsOf);

        [DllImport(Lib)]
        public static extern int amqe_add_scaled_mul(IntPtr e, IntPtr y, IntPtr b, float scale, float mul, long count);

        [DllImport(Lib)]
        public static extern int amqe_attention(IntPtr e, IntPtr q, IntPtr kCache, IntPtr vCache,
            IntPtr gate, IntPtr output, IntPtr pos, int rows, int hq, int hkv, int d,
            float scale, float softcap, int window, IntPtr part, int nsplit);

        [DllImport(Lib)]
        public static extern int amqe_gdn(IntPtr e, IntPtr proj, int ldp, int rows, int keyDim, int valueDim,
            int nk, int nv, int kd, int vd, IntPtr convW, int kernel, IntPtr history,
            IntPtr aLog, IntPtr dtBias, IntPtr normW, float normEps,
            IntPtr state, IntPtr conv, IntPtr qk, IntPtr gb, IntPtr output, IntPtr stateSnap, IntPtr histSnap, int gateAct);

        [DllImport(Lib)]
        public static extern int amqe_gdn_restore(IntPtr e, IntPtr[] states, IntPtr[] snaps, int[] shapes, int n, int rows);

        [DllImport(Lib)]
        public static extern long amqe_gdn_snap_bytes(int nk, int nv, int kd, int vd);

        [DllImport(Lib)]
        public static extern int amqe_gdn_prompt(IntPtr e, IntPtr proj, int ldp, int rows, int keyDim, int valueDim,
            int nk, int nv, int kd, int vd, IntPtr convW, int kernel, IntPtr history,
            IntPtr aLog, IntPtr dtBias, IntPtr normW, float normEps,
            IntPtr state, IntPtr conv, IntPtr output, int gateAct);

        [DllImport(Lib)] public static extern int amqe_set_int(IntPtr e, IntPtr p, int v);
        [DllImport(Lib)] public static extern int amqe_rope_axes(IntPtr e, IntPtr axes, IntPtr pairAxis, int first, int count);
        [DllImport(Lib)] public static extern int amqe_argmax(IntPtr e, IntPtr x, int n, IntPtr output, IntPtr output2);
        [DllImport(Lib)] public static extern int amqe_set_row_invariant(IntPtr e, int on);
        [DllImport(Lib)] public static extern int amqe_gram(IntPtr e, IntPtr x, int ldx, int rows, int k, IntPtr h);
        [DllImport(Lib)] public static extern int amqe_gptq_prepare(IntPtr e, IntPtr h, int k, IntPtr u);
        [DllImport(Lib)]
        public static extern int amqe_gptq(IntPtr e, IntPtr w, int n, int k, IntPtr u, int mx, float global,
            IntPtr packed, IntPtr scales, IntPtr err);

        [DllImport(Lib)]
        public static extern int amqe_logit_post(IntPtr e, IntPtr logits, long count, float mult, int hasMult, float cap);

        [DllImport(Lib)] public static extern int amqe_advance(IntPtr e, IntPtr pos, int by);

        [DllImport(Lib)]
        public static extern int amqe_attn_prep_batch(IntPtr e, IntPtr qkv, int ldqkv, int batch, int hq, int hkv, int d, int gated,
            IntPtr q, IntPtr gate, IntPtr kCaches, IntPtr vCaches, IntPtr poss,
            IntPtr qNormW, float qNormOff, float qNormEps,
            IntPtr kNormW, float kNormOff, float kNormEps,
            IntPtr invFreq, int pairs, double ropeScale, int interleaved, int rope, float vNormEps);

        [DllImport(Lib)]
        public static extern int amqe_attention_batch(IntPtr e, IntPtr q, IntPtr kCaches, IntPtr vCaches,
            IntPtr gate, IntPtr output, IntPtr poss, int batch, int hq, int hkv, int d,
            float scale, float softcap, int window, IntPtr part, int nsplit);

        [DllImport(Lib)]
        public static extern int amqe_gdn_batch(IntPtr e, IntPtr proj, int ldp, int batch, int keyDim, int valueDim,
            int nk, int nv, int kd, int vd, IntPtr convW, int kernel, IntPtr histories,
            IntPtr aLog, IntPtr dtBias, IntPtr normW, float normEps,
            IntPtr states, IntPtr conv, IntPtr qk, IntPtr gb, IntPtr output, int gateAct);

        // The multi-stream gated residual and the shared expert's gate (amql_hyper.cu).
        [DllImport(Lib)]
        public static extern int amqe_norm_grouped(IntPtr e, IntPtr x, long ldx, IntPtr output, long ldo,
            int rows, int width, int group, IntPtr w, float off, float eps);
        [DllImport(Lib)] public static extern int amqe_act_scaled(IntPtr e, IntPtr x, long count, float pre, int act, float post);
        [DllImport(Lib)]
        public static extern int amqe_hyper_mix(IntPtr e, IntPtr normed, IntPtr gates, IntPtr output, int rows, int streams, int hidden);
        [DllImport(Lib)]
        public static extern int amqe_hyper_read(IntPtr e, IntPtr x, long ldx, int rows, int streams, int hidden, int lowrank,
            IntPtr normW, float normOff, float normEps,
            IntPtr down, int downType, IntPtr downScales, IntPtr downRowScale,
            IntPtr up, int upType, IntPtr upScales, IntPtr upRowScale,
            IntPtr inject, int injectType, IntPtr injectScales, IntPtr injectRowScale,
            IntPtr read, IntPtr injectOut, IntPtr branch, IntPtr scratch, long scratchFloats);
        [DllImport(Lib)]
        public static extern int amqe_hyper_inject(IntPtr e, IntPtr normed, long ldn, int rows, int streams, int hidden,
            IntPtr w, int wType, IntPtr scales, IntPtr rowScale, IntPtr output);
        [DllImport(Lib)]
        public static extern int amqe_hyper_read_rows(IntPtr e, IntPtr x, long ldx, int rows, int streams, int hidden, int lowrank,
            IntPtr normW, float normOff, float normEps, IntPtr stacked, int stackedType, IntPtr up, int upType,
            IntPtr read, IntPtr injectOut, IntPtr branch, IntPtr mix, IntPtr scratch);

        [DllImport(Lib)]
        public static extern int amqe_hyper_write(IntPtr e, IntPtr x, long ldx, IntPtr output, IntPtr inject, int rows, int streams, int hidden);
        [DllImport(Lib)]
        public static extern int amqe_repeat_streams(IntPtr e, IntPtr x, IntPtr output, int rows, int streams, int hidden);
        [DllImport(Lib)]
        public static extern int amqe_gate_rows(IntPtr e, IntPtr output, IntPtr gateW, IntPtr input, int rows, int hidden);

        // The hashed n-gram embedding (amql_hyper.cu, GpuEngine.Ngram.cs).
        [DllImport(Lib)] public static extern int amqe_ngram_init(IntPtr e, IntPtr tok, int eos, int nMinus1, IntPtr conv, nuint convBytes);
        [DllImport(Lib)]
        public static extern int amqe_ngram_hash(IntPtr e, IntPtr tokens, IntPtr histories, int batched, IntPtr mult, IntPtr sizes, IntPtr offsets,
            int n, int perNgram, int heads, int eos, int seqs, int rowsPerSeq, IntPtr ids, IntPtr tokSnap);
        [DllImport(Lib)]
        public static extern int amqe_ngram_gather(IntPtr e, IntPtr ids, IntPtr tables, int wType, IntPtr shardStarts, int shards,
            int rows, int heads, int rowWidth, IntPtr output);
        [DllImport(Lib)]
        public static extern int amqe_ngram_gate(IntPtr e, IntPtr key, IntPtr query, IntPtr value, IntPtr output, int rows, int streams, int hidden);
        [DllImport(Lib)]
        public static extern int amqe_ngram_conv(IntPtr e, IntPtr convIn, IntPtr gated, IntPtr w, IntPtr histories, int batched,
            int seqs, int rowsPerSeq, int width, int kernel, int dilation, IntPtr output, IntPtr convSnap);
        [DllImport(Lib)] public static extern int amqe_attention_split_keys();
        [DllImport(Lib)] public static extern int amqe_attention_part_slots(int nsplit);

        [DllImport(Lib)]
        public static extern int amqe_dyn_conv2(IntPtr e, IntPtr x, int ldx, IntPtr output, int ldo, int rows, int channels,
            IntPtr baseTaps, IntPtr dyn, int ldDyn, int group, int block, int accumulate);

        [DllImport(Lib)] public static extern long amqe_row_topk_scratch(int rows, int k);

        [DllImport(Lib)]
        public static extern int amqe_row_topk(IntPtr e, IntPtr x, long ldx, int rows, int n, int k, IntPtr outV, IntPtr outI, int ldo, IntPtr scratch);

        [DllImport(Lib)]
        public static extern int amqe_candidate_walk(IntPtr e, IntPtr vals, IntPtr ids, int ld, int k, IntPtr h, int rank,
            IntPtr pred, IntPtr succ, IntPtr anchor, int rows, IntPtr outIds, IntPtr outShares);

        [DllImport(Lib)]
        public static extern int amqe_copy_rows(IntPtr e, IntPtr dst, nuint dpitch, IntPtr src, nuint spitch, nuint width, int rows);
        [DllImport(Lib)] public static extern int amqe_set_attention_mass(IntPtr e, IntPtr output, IntPtr scratch, int splits);
        [DllImport(Lib)] public static extern int amqe_set_attention_segments(int splits, int keys, long budget);

        [DllImport(Lib)]
        public static extern int amqe_attention_rows(IntPtr e, IntPtr q, IntPtr kCache, IntPtr vCache,
            IntPtr gate, IntPtr output, int pos0, int rows, int hq, int hkv, int d,
            float scale, float softcap, int window, int exact);
    }
}

/// <summary>One sequence on a <see cref="GpuEngine"/>: its KV caches, recurrent
/// state and position, beside the engine's other sequences and over its one
/// copy of the weights.</summary>
public sealed class GpuSequence
{
    internal GpuSequence(int layers)
    {
        K = new IntPtr[layers];
        V = new IntPtr[layers];
        State = new IntPtr[layers];
        Conv = new IntPtr[layers];
        NgramTok = new IntPtr[layers];
        NgramConv = new IntPtr[layers];
    }

    /// <summary>The sequence's first response position: residual ops limited to response rows
    /// (<see cref="ResidualOp.ResponseOnly"/>, <see cref="GpuEngine.Steering"/>) change its rows from here on.
    /// 0, the default, is every row.</summary>
    public int ResponseStart { get; set; }

    internal IntPtr Pos;
    internal readonly IntPtr[] K, V, State, Conv;

    /// <summary>How many times its rows go through the loop of the engine's <see cref="LoopAdapter"/>
    /// (<see cref="GpuEngine.NewSequence(int)"/>); 1 is the model alone.</summary>
    public int Passes { get; internal init; } = 1;

    // The layers it keeps something for: the plan's, and the loop's again for each further pass.
    internal int Slots => K.Length;

    /// <summary>Its cache rows in blocks it may share with others (GpuEngine.Blocks.cs); null while it has caches.</summary>
    internal GpuEngine.PackedRows? Packed;

    /// <summary>Whether its rows are in blocks rather than caches (<see cref="GpuEngine.Pack"/>).</summary>
    public bool IsPacked => Packed is not null;

    // An n-gram embedding's per-sequence state: the last (n-1) tokens and the
    // dilated conv's history (GpuEngine.Ngram.cs), by layer; zero without one.
    internal readonly IntPtr[] NgramTok, NgramConv;
    internal IntPtr[]? MarkNgramTok, MarkNgramConv;
    internal IntPtr[]? SnapNgramTok, SnapNgramConv;

    // A block-sparse indexer's rows, by layer (null without one): its raw keys by position and
    // its block keys by block, for IxCapacity positions (GpuEngine.Indexed.cs).
    internal IntPtr[]? IxKeys, IxBlocks;
    internal int IxCapacity;

    // A prefix adapter's rows at positions 0 .. SparsePrefix-1 (GpuEngine.VirtualTokens.cs): a block-sparse layer's
    // queries keep its blocks on top of their budget and never score them. 0 without one; cleared at reset, carried by
    // fork, set again by the engine's caller for a sequence restored from a saved mark (GpuEngine.HoldVirtualPrefix).
    internal int SparsePrefix;

    // On a distributed model: the id its workers know it by (-1 until it has one).
    internal int TpId = -1;

    // The visit path's slots, when the engine runs a plan by visit.
    internal GpuEngine.DepthSequence? Depth;
    internal IntPtr[]? MarkState, MarkConv;
    internal int KvCapacity;
    internal bool Released;

    // The MTP drafter's side: its KV cache and position, the final-normed hidden
    // state of the last position (which pairs with the token chosen after it),
    // and whether its cache has kept up with every position (a batch step does
    // not update it).
    internal IntPtr MtpK, MtpV, MtpPos, MtpPending, MarkMtpPending;
    internal IntPtr MtpIxKeys, MtpIxBlocks;   // the drafter layer's block-sparse indexer rows
    internal bool MarkMtpValid;

    internal bool MtpValid
    {
        get;
        set
        {
            field = value;
            BlockTapRows = 0;   // the sequence was moved, or its drafter's caches are level: taps kept before are done with
        }
    }

    // A block drafter's taps from plain steps, not yet read into its caches: the rows kept, from position BlockTapFrom.
    internal IntPtr BlockTaps;
    internal int BlockTapFrom, BlockTapRows;

    // A block drafter's caches (null until it first keeps a row), by drafter layer: a ring of
    // rows whose first stands for position BlockBase; its position block; the bytes of a row.
    internal IntPtr[]? BlockK, BlockV;
    internal IntPtr BlockPos;
    internal int BlockBase;
    internal long BlockRow;

    /// <summary>The images of the prompt being read, by position in the sequence: set before
    /// <see cref="GpuEngine.Prefill(GpuSequence, ReadOnlySpan{int})"/> reads them.</summary>
    public IReadOnlyList<ImageSpan>? Images { get; set; }

    /// <summary>With multi-axis rotary positions: how far past its row a text row's rotary position
    /// lies, the images before it having taken fewer positions than rows (in the position block's
    /// fourth slot); and the device table of the prompt's rows' axis positions, for <see cref="RopeImages"/>.</summary>
    internal int RopeDelta;
    internal IntPtr RopeAxes;
    internal int RopeAxesRows;
    internal IReadOnlyList<ImageSpan>? RopeImages;


    // A verify's recurrent state after each of its rows but the last, by layer,
    // so keeping only its first rows restores the state there.
    internal IntPtr[]? SnapState, SnapConv;
    internal int SnapRows;
    internal int VerifyFrom, VerifyRows;
    // The sequence's row offset in the last verify pass (0 for a lone verify): CatchUp
    // reads its segment of the pass's tokens and hidden states (GpuEngine.VerifyMany).
    internal int VerifySegStart;

    // Windowed layers: their position counter, the position their first cache row
    // stands for, and the rows before the mark once the caches have slid past it.
    internal IntPtr WinPos;
    internal int WinBase;
    internal IntPtr[]? MarkWinK, MarkWinV;
    internal int MarkWinRows;

    /// <summary>Positions kept at f32 in an NVFP4 cache (see <see cref="GpuEngine.SetExactRows"/>).</summary>
    public int ExactRows { get; internal set; }

    /// <summary>Whether the sequence runs at the model's extended rotary
    /// frequencies (see <see cref="GpuEngine.RopeExtendsBeyond"/>).</summary>
    public bool Extended { get; internal set; }
    internal bool RopeChosen;

    /// <summary>Whether the exact rows are FP16 rather than f32.</summary>
    public bool ExactF16 { get; internal set; }

    /// <summary>The position <see cref="GpuEngine.Mark"/> last saved, or -1:
    /// <see cref="GpuEngine.Rewind"/> takes the sequence back there.</summary>
    public int MarkedAt { get; internal set; } = -1;

    /// <summary>The position of the mark kept beside the last one (<see cref="GpuEngine.Mark"/> with
    /// <c>keepEarlier</c>), or -1.</summary>
    public int EarlierMarkedAt => Earlier?.At ?? -1;

    internal EarlierMark? Earlier;

    // States saved at other places of the prompt (GpuEngine.Restarts.cs); a slot no longer valid stands at -1.
    internal List<EarlierMark>? Restarts;

    /// <summary>The positions of the sequence's restart points (<see cref="GpuEngine.KeepRestart"/>).</summary>
    public IEnumerable<int> RestartPoints => (Restarts ?? []).Where(p => p.At > 0).Select(p => p.At);

    /// <summary>The last mark and the one beside it, exchanged: the engine's code works on the last one.</summary>
    internal void SwapMarks() => SwapMarks(Earlier ??= new EarlierMark());

    /// <summary>The last mark and the one in a slot, exchanged.</summary>
    internal void SwapMarks(EarlierMark e)
    {
        (MarkedAt, e.At) = (e.At, MarkedAt);
        (MarkState, e.State) = (e.State, MarkState);
        (MarkConv, e.Conv) = (e.Conv, MarkConv);
        (MarkNgramTok, e.NgramTok) = (e.NgramTok, MarkNgramTok);
        (MarkNgramConv, e.NgramConv) = (e.NgramConv, MarkNgramConv);
        (MarkMtpPending, e.MtpPending) = (e.MtpPending, MarkMtpPending);
        (MarkMtpValid, e.MtpValid) = (e.MtpValid, MarkMtpValid);
        (MarkWinK, e.WinK) = (e.WinK, MarkWinK);
        (MarkWinV, e.WinV) = (e.WinV, MarkWinV);
        (MarkWinRows, e.WinRows) = (e.WinRows, MarkWinRows);
    }

    /// <summary>What a mark saves, for the mark that is not the last.</summary>
    internal sealed class EarlierMark
    {
        public int At = -1, WinRows;
        public IntPtr[]? State, Conv, NgramTok, NgramConv, WinK, WinV;
        public IntPtr MtpPending;
        public bool MtpValid;

        /// <summary>No mark here now; its buffers stay for the next.</summary>
        public void Forget() => (At, WinRows) = (-1, 0);

        public IEnumerable<IntPtr> Buffers() =>
            new[] { State, Conv, NgramTok, NgramConv, WinK, WinV }.SelectMany(b => b ?? []).Append(MtpPending);
    }

    /// <summary>Tokens the sequence has consumed.</summary>
    public int Position { get; internal set; }

    // The LoRA the sequence's rows run beside the weights, or null (GpuEngine.SetLora).
    internal DeviceLora? Lora;

    /// <summary>The expert hint its rows route with (<see cref="GpuEngine.SetExpertHint"/>), or null.</summary>
    internal DeviceExpertHint? ExpertHint;

    /// <summary>How many experts its rows run (<see cref="GpuEngine.SetExpertLimit"/>), or null for the model's own count.</summary>
    internal ExpertLimit? ExpertLimit;
}
