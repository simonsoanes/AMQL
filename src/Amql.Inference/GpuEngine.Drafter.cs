using System.Runtime.InteropServices;
using Amql.Vindex3;

namespace Amql.Inference;

public sealed partial class GpuEngine
{
    // A drafter that reads the model's own caches (null without one).
    private readonly DrafterDevice? _drafter;

    /// <summary>
    /// <see cref="DrafterPlan"/> on the device, and the scratch of its one-row passes. It has
    /// no state: what it needs of a sequence is the final-normed hidden state of the last row
    /// run (<c>MtpPending</c>), so it drafts again after any prompt or verify.
    /// </summary>
    private sealed class DrafterDevice
    {
        public required DrafterPlan Plan;
        public required DeviceMatrix Pre, Post, Head;
        public required (IntPtr W, IntPtr B, float Off, float Eps, int Kind) Norm;
        public required LayerOf[] Layers;
        public required int Act;
        public IntPtr Cat, X, Proj, Q, Ctx, Ffn, Branch, H, Raw, Pos, WinPos;

        public sealed class LayerOf
        {
            public required DrafterLayer Plan;
            public required (IntPtr W, IntPtr B, float Off, float Eps, int Kind) PreAttn, PostAttn, PreFfn, PostFfn, QNorm;
            public required DeviceMatrix Q, O, Up, Down;
            public required float OutScale;
        }

        public static DrafterDevice? TryUpload(GpuEngine e, WeightLoader weights, DrafterPlan? plan)
        {
            if (plan is null || plan.FinalNorm.Kind != NormType.RmsNorm || plan.VocabSize != e._vocab)
            {
                return null;
            }
            int h = plan.HiddenSize, hidden = e._hidden, inter = plan.IntermediateSize;
            var layers = new LayerOf[plan.Layers.Count];
            int qWidth = 1;
            for (int i = 0; i < layers.Length; i++)
            {
                var l = plan.Layers[i];
                var attn = e._plan.Layers[l.Source].Attention!;
                int qDim = l.Heads * attn.HeadDim;
                qWidth = Math.Max(qWidth, qDim);
                e._maxHeads = Math.Max(e._maxHeads, l.Heads);
                layers[i] = new LayerOf
                {
                    Plan = l,
                    PreAttn = e.Norm(weights, l.PreAttention), PostAttn = e.Norm(weights, l.PostAttention),
                    PreFfn = e.Norm(weights, l.PreFfn), PostFfn = e.Norm(weights, l.PostFfn), QNorm = e.Norm(weights, l.QNorm),
                    Q = e.Matrix(weights, l.QProj, qDim, h, project: true),
                    O = e.Matrix(weights, l.OProj, h, qDim, project: true),
                    Up = e.Concat(weights, h, (l.Gate, inter), (l.Up, inter)),
                    Down = e.Matrix(weights, l.Down, h, inter, project: true),
                    OutScale = l.OutputScale is { } s ? weights.Vector(s, 1)[0] : 1f,
                };
            }
            return new DrafterDevice
            {
                Plan = plan,
                Pre = e.Matrix(weights, plan.PreProjection, h, 2 * hidden, project: true),
                Post = e.Matrix(weights, plan.PostProjection, hidden, h, project: true),
                Head = e.Matrix(weights, plan.Head, plan.VocabSize, h, project: true),
                Norm = e.Norm(weights, plan.FinalNorm),
                Layers = layers,
                Act = ActivationCode(plan.Activation),
                Cat = e.Alloc(2L * hidden * 4), X = e.Alloc(h * 4L), Proj = e.Alloc(qWidth * 4L), Q = e.Alloc(qWidth * 4L), Ctx = e.Alloc(qWidth * 4L),
                Ffn = e.Alloc(inter * 4L), Branch = e.Alloc(h * 4L), H = e.Alloc(h * 4L), Raw = e.Alloc(Math.Max(qWidth, 2 * inter) * 4L),
                Pos = e.Alloc(16), WinPos = e.Alloc(16),
            };
        }
    }

    private const int DraftTokenAt = 2 * MaxDrafts * 4;

    /// <summary>The drafter's probability of each of the last drafts, given those before it.</summary>
    public IReadOnlyList<float> LastDraftShares => DraftShares;

    private float[] DraftShares = [];

    /// <summary>How many of the last <see cref="Draft"/>'s drafts are worth a verify's row: those
    /// the drafter gives at least <paramref name="floor"/> of holding along with all before them.</summary>
    public int WorthVerifying(float floor)
    {
        float held = 1f;
        int n = 0;
        while (n < DraftShares.Length && (held *= DraftShares[n]) >= floor)
        {
            n++;
        }
        return n;
    }

    /// <summary>The most drafts a step that pay with the drafter there is.</summary>
    public int DraftsThatPay => _block is not null ? Math.Min(MaxDrafts, _block.Block - 1) : _drafter is not null ? 4 : 3;

    /// <summary>How a reply's drafts are paced, at most <paramref name="most"/> a step: the whole block for a block
    /// drafter, whose block costs the same however many are taken; from two a step, by how they hold, for the others.</summary>
    public DraftPace NewPace(int most) => _block is not null ? DraftPace.Whole(Math.Clamp(most, 1, Math.Max(1, DraftsThatPay))) : new DraftPace(most);

    // Passes captured for one sequence, by what they do (the key): verifies of n rows (n, and
    // n + 16 with the drafter's hidden states), runs of n drafts from the drafter that reads the
    // caches (n + 32), runs of n drafts from the MTP drafter (n + MtpDraftKeys) and its catch-up
    // over n accepted rows (n + MtpCatchUpKeys).
    private readonly Dictionary<int, IntPtr> _passes = new();
    // Keys run once, uncaptured, since the passes were last dropped (see Pass's onRepeat).
    private readonly HashSet<int> _passesSeen = new();
    private GpuSequence? _passesFor;

    private const int MtpDraftKeys = 40, MtpCatchUpKeys = 48;

    /// <summary>For tests: how many of the MTP drafter's passes are recorded for the present sequence.</summary>
    internal int RecordedMtpPasses => _passes.Keys.Count(k => k >= MtpDraftKeys);

    /// <summary>Runs a pass whose launches depend on nothing but the sequence and the key:
    /// captured the first time, replayed after. With <paramref name="onRepeat"/> the first run
    /// since the passes were last dropped goes uncaptured and the second is captured: a pass that
    /// is dropped before it comes round again (a batch of sequences drafting in turn, whose
    /// segmented verify drops the passes every step) never pays for a capture.</summary>
    private void Pass(GpuSequence seq, int key, Action launch, bool onRepeat = false)
    {
        // Outside any capture: a changed image list rebuilds its axis table here (it syncs and allocates,
        // which a capture refuses: "rope axes failed", status -900, on a verify after the images changed),
        // and the passes captured with the old table's address are not replayed.
        if (PrepareRopeAxes(seq) && PassesHold(seq))
        {
            DropPasses();
        }
        if (NgramOnHost || SelectionProbe is not null || RoutingTap is not null)
        {
            launch();   // the host reads n-gram rows, or what a probe or tap asks for, mid-pass: nothing to capture
            return;
        }
        if (!ReferenceEquals(_passesFor, seq))
        {
            DropLonePasses();   // those of several sequences stay: they hold nothing of the lone ones
            _passesFor = seq;
        }
        if (!_passes.TryGetValue(key, out var pass))
        {
            if (onRepeat && _passesSeen.Add(key))
            {
                launch();
                return;
            }
            _passes[key] = pass = Record(launch);
        }
        Check(Native.amqe_pass_run(_engine, pass), "pass");
    }

    /// <summary>How many stream captures (recorded passes and step graphs) have begun in this process, on any engine.</summary>
    public static long CapturesBegun => Native.amqe_captures_begun();

    /// <summary>Waits for everything queued on the device, on every stream. A device-wide wait is refused while a
    /// stream is being captured and makes that capture invalid (CUDA status 900 here, 901 for the capture), so this
    /// first lets the captures under way end and holds new ones off until it returns (amql_engine.h).</summary>
    public static void WaitForDevice() => Check(Native.amqe_device_wait(), "device wait");

    private IntPtr Record(Action launch)
    {
        Check(Native.amqe_pass_begin(_engine), "capture");
        try
        {
            launch();
        }
        catch
        {
            Native.amqe_pass_end(_engine, out var broken);
            Native.amqe_pass_free(broken);
            throw;
        }
        Check(Native.amqe_pass_end(_engine, out var pass), "capture");
        return pass;
    }

    // Verifies of several sequences together (VerifyMany), recorded for one set of sequences in order, by how many
    // rows each has: the rows are the only thing that changes from step to step, and few shapes come round often.
    private readonly Dictionary<ulong, IntPtr> _manyPasses = new();
    private readonly Queue<ulong> _manyOrder = new();
    private GpuSequence[]? _manyFor;

    // Recorded shapes kept at once: two replies have 28, more have many that hardly recur.
    private const int ManyPassesMost = 32;

    /// <summary>Whether the last batch step or batched verify took what such a pass takes from now on: a replay of a
    /// recorded pass, or one that is never recorded (an n-gram table read on the host), not the recording of one.</summary>
    public bool LastPassReplayed { get; private set; }

    /// <summary>How many batched verifies were recorded since the start (each takes about twice a replay).</summary>
    public long ManyPassesRecorded { get; private set; }

    /// <summary>For tests: how many batched verifies are recorded now.</summary>
    internal int RecordedManyPasses => _manyPasses.Count;

    /// <summary>Whether a recorded pass holds addresses of the sequence's buffers.</summary>
    private bool PassesHold(GpuSequence seq) => ReferenceEquals(_passesFor, seq) || (_manyFor is not null && _manyFor.Contains(seq));

    /// <summary><see cref="Pass"/> for a verify of several sequences: recorded the first time a shape comes (which takes
    /// no longer than running it unrecorded), replayed after.</summary>
    private void PassMany(GpuSequence[] seqs, int[] segRows, Action launch)
    {
        foreach (var seq in seqs)
        {
            if (PrepareRopeAxes(seq) && PassesHold(seq))
            {
                DropPasses();   // outside any capture, as in Pass
            }
        }
        if (_manyFor is null || !_manyFor.SequenceEqual(seqs))
        {
            DropManyPasses();
            _manyFor = seqs;
        }
        ulong key = 0;
        foreach (int r in segRows)
        {
            key = key << 4 | (uint)r;   // at most MaxBatch sequences of at most MaxBatch rows
        }
        if (!_manyPasses.TryGetValue(key, out var pass))
        {
            if (_manyPasses.Count == ManyPassesMost)
            {
                Check(Native.amqe_sync(_engine), "passes");
                ulong oldest = _manyOrder.Dequeue();
                Native.amqe_pass_free(_manyPasses[oldest]);
                _manyPasses.Remove(oldest);
            }
            LastPassReplayed = false;
            ManyPassesRecorded++;
            _manyPasses[key] = pass = Record(launch);
            _manyOrder.Enqueue(key);
        }
        Check(Native.amqe_pass_run(_engine, pass), "pass");
    }

    private void DropManyPasses()
    {
        _manyFor = null;
        _manyOrder?.Clear();
        if (_manyPasses is not { Count: > 0 })
        {
            return;
        }
        Native.amqe_sync(_engine);
        foreach (var pass in _manyPasses.Values)
        {
            Native.amqe_pass_free(pass);
        }
        _manyPasses.Clear();
    }

    private void DropPasses()
    {
        DropLonePasses();
        DropManyPasses();
    }

    private void DropLonePasses()
    {
        _passesFor = null;
        _passesSeen?.Clear();
        if (_passes is not { Count: > 0 })
        {
            return;
        }
        Native.amqe_sync(_engine);
        foreach (var pass in _passes.Values)
        {
            Native.amqe_pass_free(pass);
        }
        _passes.Clear();
    }

    /// <summary><paramref name="count"/> drafts from the drafter that reads the model's caches, after
    /// the token on the host, into <c>_drafts</c>.</summary>
    private void DraftShared(GpuSequence seq, int count)
    {
        var d = _drafter!;
        // The last row the caches hold: the query stands one position after it.
        Check(Native.amqe_copy_async(_engine, d.Pos, seq.Pos, 16, 3), "draft position");
        Check(Native.amqe_advance(_engine, d.Pos, -1), "draft position");
        if (seq.WinPos != IntPtr.Zero)
        {
            Check(Native.amqe_copy_async(_engine, d.WinPos, seq.WinPos, 16, 3), "draft position");
            Check(Native.amqe_advance(_engine, d.WinPos, -1), "draft position");
        }
        Check(Native.amqe_copy_async(_engine, _mtpTok, _hostDrafts + DraftTokenAt, 4, 1), "draft");
        for (int i = 0; i < count; i++)
        {
            DrafterPass(seq, _mtpTok + i * 4, i == 0 ? seq.MtpPending : _mtpH, _drafts + i * 4, _mtpTok + (i + 1) * 4, more: i + 1 < count,
                hostToken: i == 0 ? _hostDrafts + DraftTokenAt : IntPtr.Zero);
        }
    }

    /// <param name="hostToken">The token on the host, for a distributed coordinator that looks the
    /// embedding up there (zero: read back from <paramref name="token"/> when needed).</param>
    private void DrafterPass(GpuSequence seq, IntPtr token, IntPtr hidden, IntPtr draftTo, IntPtr nextToken, bool more, IntPtr hostToken = default)
    {
        var d = _drafter!;
        int h = d.Plan.HiddenSize, inter = d.Plan.IntermediateSize;
        EmbedRows(token, hostToken, 1, d.Cat, "draft embed");   // amqe_embed over the device table, or a row read on the host
        Check(Native.amqe_copy_async(_engine, d.Cat + _hidden * 4, hidden, (nuint)(_hidden * 4), 3), "draft hidden");
        DraftLinear(d, d.Pre, d.Cat, 2 * _hidden, d.X);
        foreach (var l in d.Layers)
        {
            var src = _layers[l.Plan.Source];
            var attn = src.Plan.Attention!;
            int qDim = l.Plan.Heads * attn.HeadDim;
            bool windowed = Windowed(l.Plan.Source);
            DraftLinear(d, l.Q, d.X, h, d.Proj, norm: l.PreAttn);
            Check(Native.amqe_attn_query(_engine, d.Proj, l.Plan.Heads, attn.HeadDim, d.Q, PosOf(seq, l.Plan.Source), l.QNorm.W, l.QNorm.Off, l.QNorm.Eps,
                InvFreq(src, seq), src.RopePairs, src.RopeScale, attn.RopeInterleaved ? 1 : 0, src.InvFreq != IntPtr.Zero ? 1 : 0), "draft query");
            Check(Native.amqe_attention(_engine, d.Q, seq.K[l.Plan.Source], seq.V[l.Plan.Source], IntPtr.Zero, d.Ctx, windowed ? d.WinPos : d.Pos,
                1, l.Plan.Heads, attn.NumKvHeads, attn.HeadDim, (float)attn.ScoreScale, 0f, l.Plan.Window is { } w ? (int)w + 1 : 0,
                _attnPart, Splits(seq, l.Plan.Source)), "draft attention");
            DraftLinear(d, l.O, d.Ctx, qDim, d.Branch);
            Check(Native.amqe_norm_join(_engine, d.X, d.Branch, 1, h, l.PostAttn.W, l.PostAttn.Off, l.PostAttn.Eps, 1f, 1f), "draft residual");
            DraftLinear(d, l.Up, d.X, h, d.Ffn, act: d.Act, glu: true, n: inter, norm: l.PreFfn);
            DraftLinear(d, l.Down, d.Ffn, inter, d.Branch);
            Check(Native.amqe_norm_join(_engine, d.X, d.Branch, 1, h, l.PostFfn.W, l.PostFfn.Off, l.PostFfn.Eps, 1f, l.OutScale), "draft residual");
        }
        Check(Native.amqe_norm(_engine, d.X, h, d.H, h, 1, h, d.Norm.W, d.Norm.Off, d.Norm.B, d.Norm.Eps, d.Norm.Kind), "draft norm");
        if (more)
        {
            DraftLinear(d, d.Post, d.H, h, _mtpH);
        }
        DraftLinear(d, d.Head, d.H, h, _mtpLogits, n: DraftVocab);
        Check(Native.amqe_draft_pick(_engine, _mtpLogits, DraftVocab, draftTo, nextToken, draftTo + MaxDrafts * 4), "draft pick");
    }

    private void DraftLinear(DrafterDevice d, DeviceMatrix w, IntPtr x, int ldx, IntPtr y, int act = 0, bool glu = false, int n = -1,
        (IntPtr W, IntPtr B, float Off, float Eps, int Kind)? norm = null)
    {
        int outputs = n < 0 ? w.Rows : n;
        var nm = norm ?? default;
        Check(Native.amqe_linear(_engine, w.Ptr, w.Type, outputs, w.Cols, x, ldx, 1, y, outputs, IntPtr.Zero, IntPtr.Zero, outputs, 1f,
            act, glu ? 1 : 0, d.Raw, nm.W, nm.Off, nm.B, nm.Eps, nm.Kind, w.Scales, w.RowScale), "draft linear");
    }

    /// <summary>For tests: the drafter's logits for each of <paramref name="count"/> drafts after
    /// <paramref name="token"/>, and the drafts.</summary>
    public (int[] Drafts, float[][] Logits) DraftLogits(GpuSequence seq, int token, int count)
    {
        var logits = new float[count][];
        var drafts = new int[count];
        int vocab = DraftVocab;
        DraftVocab = _vocab;
        try
        {
            for (int i = 0; i < count; i++)
            {
                Marshal.WriteInt32(_hostDrafts, DraftTokenAt, token);
                DraftShared(seq, i + 1);
                logits[i] = new float[_vocab];
                Download(logits[i], _mtpLogits);
                var host = new int[i + 1];
                Download(host, _drafts);
                drafts[i] = host[i];
            }
        }
        finally
        {
            DraftVocab = vocab;
        }
        return (drafts, logits);
    }
}
