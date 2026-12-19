namespace Amql.Inference.Distributed;

/// <summary>The sequence operations a coordinator mirrors to its workers. Each worker
/// runs the same operation on its own engine, so per-sequence state (positions, KV
/// capacity, window slides, marks, snapshots) stays in step without being sent.</summary>
internal enum TpCallKind
{
    Ping = 1,
    New,
    Release,
    Reset,
    Mark,
    Rewind,
    Reserve,
    Plan,
    ExactRows,
    Accept,
    Fork,
    ExactPrefill,
    RowInvariant,

    // These run the layers: the worker then waits for its operators' inputs.
    Prefill,
    Step,
    Verify,

    // A saved mark's pages on each node's own disk (GpuEngine.Paging.cs): asked with
    // ITpCoordinatorLinks.Ask, so a node can answer (its bytes) or decline without failing.
    SavePage,
    PreparePage,
    RestorePage,
    DropPage,

    // A draft's row through the holders of a divided head's first A rows (no layers, no
    // sequence): the drafter's normed hidden state in, each holder's logits below A out
    // (GpuEngine.Speculation.cs). Its value is fixed so other kinds added later do not move it.
    DraftHead = 40,

    // A weight patch changed while the model serves (GpuEngine.ShardPatch.cs): asked with its
    // bytes after it (ITpCoordinatorLinks.Ask with a payload), each node builds the buffers it
    // changes beside its serving weights and holds them; then, in the coordinator's device turn,
    // every node copies them in (apply) before any later operation, or lets them go (drop).
    PatchPrepare = 41,
    PatchApply = 42,
    PatchDrop = 43,
}

/// <summary>A worker's answer to an operation the coordinator asked (<see cref="ITpCoordinatorLinks.Ask"/>):
/// its text, or why it declined (a decline leaves the cluster running).</summary>
internal readonly record struct TpAnswer(string? Text, string? Declined);

/// <summary>Thrown by a worker's operation that it declines without changing its state (a page
/// it does not hold, a page it could not write): answered as such, and the member stays in step.</summary>
internal sealed class TpDeclinedException(string message) : Exception(message);

/// <summary>One mirrored operation: the sequences it is on (by id) and up to two arguments.</summary>
internal readonly record struct TpCall(TpCallKind Kind, int[] Seqs, int A = 0, int B = 0)
{
    public const int SkipHead = 1, Packed = 2;
    public bool PackedRows => Kind == TpCallKind.Prefill && (B & Packed) != 0;
    public bool RunsLayers => Kind is TpCallKind.Prefill or TpCallKind.Step or TpCallKind.Verify;

    /// <summary>A pass: the workers that take part answer it with data, not an acknowledgement,
    /// and the coordinator holds the links until <see cref="ITpCoordinatorLinks.EndPass"/>.</summary>
    public bool IsPass => RunsLayers || Kind == TpCallKind.DraftHead;

    /// <summary>Whether a node takes part in this pass (it then answers with data, not an
    /// acknowledgement): one holding any operator in a pass over the layers; one holding rows of
    /// a divided head below <see cref="A"/> in a draft's head.</summary>
    public bool TakesPart(bool holdsAny, (int Start, int Count) headRows) => Kind == TpCallKind.DraftHead
        ? headRows.Count > 0 && headRows.Start < A
        : RunsLayers && holdsAny;
}

/// <summary>The coordinator's side of the links, as the engine uses it.</summary>
internal interface ITpCoordinatorLinks
{
    /// <summary>A fresh id for a new sequence.</summary>
    int NextSequenceId();

    /// <summary>Sends the operation to every worker. One that runs no layers waits for
    /// every worker to have done it; one that runs layers does not (the layers' replies
    /// say whether it went well), except for a worker that holds nothing.</summary>
    void Call(in TpCall call);

    /// <summary>Host memory (rows × hidden f32) the engine puts an operator's input in before <see cref="Send"/>.</summary>
    IntPtr SendData { get; }

    /// <summary>Sends the input in <see cref="SendData"/> to the given workers.</summary>
    void Send(int layer, bool ffn, int rows, int[] holders);

    /// <summary>Waits for one worker's partial output for the operator; host memory, valid until the next send.</summary>
    IntPtr Receive(int node, int layer, bool ffn, int rows);

    /// <summary>Sends the input in <see cref="SendData"/> and the <paramref name="sideBytes"/> of side
    /// data right after its rows to the holders of the operator in slot <paramref name="op"/>.</summary>
    void Send(int layer, ShardSlot op, int rows, long sideBytes, int[] holders);

    /// <summary>Waits for one worker's partial output for the operator in slot <paramref name="op"/>
    /// (with <paramref name="replyExtra"/> bytes after it: a second partial).</summary>
    IntPtr Receive(int node, int layer, ShardSlot op, int rows, long replyExtra = 0);

    /// <summary>Waits for whichever of <paramref name="nodes"/> not yet <paramref name="received"/>
    /// sends its partial first; marks it received and returns its index in <paramref name="nodes"/>
    /// (its data at <see cref="PartialData"/>, valid until the next send). <paramref name="received"/>
    /// is indexed as <paramref name="nodes"/> and may be longer.</summary>
    int ReceiveAny(int[] nodes, bool[] received, int layer, bool ffn, int rows);

    /// <summary><see cref="ReceiveAny(int[], bool[], int, bool, int)"/> for the operator in slot <paramref name="op"/>.</summary>
    int ReceiveAny(int[] nodes, bool[] received, int layer, ShardSlot op, int rows, long replyExtra = 0);

    /// <summary>Where <see cref="Receive"/> puts the worker's partial: fixed for the cluster's life
    /// (a captured step holds it; <see cref="GpuEngine"/> checks it before a replay).</summary>
    IntPtr PartialData(int node);

    /// <summary>A pass failed part way: the workers are left mid-pass, so nothing more can run.</summary>
    void Fault(Exception cause);

    /// <summary>The pass a <see cref="Call"/> that runs layers began is over (on the thread that began it).</summary>
    void EndPass();

    /// <summary>Sends an operation that runs no layers to every worker and gathers each one's
    /// answer (index: node − 1). A worker's failure fails the links as in <see cref="Call"/>; a
    /// worker that declines (<see cref="TpDeclinedException"/>) does not.</summary>
    IReadOnlyList<TpAnswer> Ask(in TpCall call) => throw new NotSupportedException("these links take no questions");

    /// <summary><see cref="Ask(in TpCall)"/> with <paramref name="payload"/> sent to every worker after the operation,
    /// in setting-up messages (a weight patch: <see cref="TpCallKind.PatchPrepare"/>); the worker reads it with
    /// <see cref="ITpWorkerLinks.ReceivePayload"/> before it answers.</summary>
    IReadOnlyList<TpAnswer> Ask(in TpCall call, ReadOnlyMemory<byte> payload) => throw new NotSupportedException("these links carry no payloads");

    /// <summary>Runs <paramref name="work"/> between passes: no pass is under way while it runs and none begins
    /// (the links are held; the device lock is let go while waiting for a pass to end). What it sends to the workers
    /// reaches each before any later operation.</summary>
    T Between<T>(Func<T> work) => work();

    /// <summary>A worker as messages name it ("node 1 (host:port)").</summary>
    string Describe(int node) => $"node {node}";
}

/// <summary>A worker's side of its link to the coordinator, as the engine uses it.</summary>
internal interface ITpWorkerLinks
{
    /// <summary>Waits for the operator's input; host memory (rows × hidden f32).</summary>
    IntPtr ReceiveData(int layer, bool ffn, int rows);

    /// <summary>Waits for the input of the operator in slot <paramref name="op"/>, with
    /// <paramref name="sideBytes"/> of side data right after its rows.</summary>
    IntPtr ReceiveData(int layer, ShardSlot op, int rows, long sideBytes);

    /// <summary>Where <see cref="ReceiveData"/> puts the input: fixed for the membership's life
    /// (a captured step holds it; <see cref="GpuEngine"/> checks it before a replay).</summary>
    IntPtr InputData { get; }

    /// <summary>Host memory the engine puts its partial output in before <see cref="Reply"/>.</summary>
    IntPtr ReplyData { get; }

    void Reply(int layer, bool ffn, int rows);

    /// <summary>Sends the partial in <see cref="ReplyData"/>, and <paramref name="extra"/> bytes after it (a second partial).</summary>
    void Reply(int layer, ShardSlot op, int rows, long extra = 0);

    /// <summary>Sends <paramref name="dataBytes"/> of <see cref="ReplyData"/> (a divided head's logits).</summary>
    void ReplyBytes(int layer, bool ffn, int rows, long dataBytes);

    /// <summary>The <paramref name="bytes"/> the coordinator sends after the operation being run
    /// (<see cref="ITpCoordinatorLinks.Ask(in TpCall, ReadOnlyMemory{byte})"/>), whole.</summary>
    byte[] ReceivePayload(long bytes) => throw new NotSupportedException("these links carry no payloads");
}

/// <summary>What a distributed engine is: which node of which shard plan, over which full plan.</summary>
internal sealed class ShardRole
{
    public bool Nvfp4 { get; init; }
    public required int Node { get; init; }
    public required ShardPlan Plan { get; init; }
    public required ComponentOpPlan Full { get; init; }
    public ITpCoordinatorLinks? Coordinator { get; init; }
    public ITpWorkerLinks? Worker { get; init; }
    public bool IsCoordinator => Node == 0;
}
