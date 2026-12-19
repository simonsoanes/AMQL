using System.Diagnostics;
using Amql.Cluster.Memory;
using Amql.Cluster.Transport;

namespace Amql.Inference.Distributed;

/// <summary>One worker as the coordinator holds it: the link, the buffers registered on it.</summary>
internal sealed class TpPeerLink
{
    public required int Node { get; init; }
    public required Link Link { get; init; }
    public required TpControl Control { get; init; }
    public required string Address { get; init; }
    public bool HoldsAny { get; set; }
    public bool NativeTp { get; set; }

    /// <summary>The scored vocabulary rows the node holds of a divided head (none: count 0).</summary>
    public (int Start, int Count) HeadRows { get; set; }
    public long Capacity { get; set; }
    public NativeBuffer? Inbox { get; set; }
    public LocalRegion? InboxRegion { get; set; }
    public LocalRegion? SendRegion { get; set; }
    public RemoteRegion Remote { get; set; }
    public Task? Pending { get; set; }
}

/// <summary>
/// The coordinator's runtime side (<see cref="ITpCoordinatorLinks"/>): operations to every
/// worker, operator inputs to their holders, partials back. One thread drives it (the
/// engine's); a timer sends a ping when it has been idle, so a worker can tell a silent
/// coordinator from a gone one. Any failure marks the links failed for good: a worker
/// left mid-pass cannot be brought back in step.
/// </summary>
internal sealed class TpCoordinatorLinks : ITpCoordinatorLinks, IDisposable
{
    private readonly TpPeerLink[] _peers;   // the workers, nodes 1..
    private readonly NativeBuffer _send;
    private readonly int _hidden;
    private bool _packed;
    private readonly TimeSpan _replyTimeout;
    private readonly object _gate = new();
    private readonly Timer? _heartbeat;
    private readonly TimeSpan _heartbeatEvery;
    private bool _inPass;
    private volatile Exception? _fault;
    private long _lastUse = Stopwatch.GetTimestamp();
    private int _nextId;
    private bool _disposed;

    // Exchange timing: from the input leaving to the last partial back.
    private long _exchanges, _exchangeTicks, _sendStarted;
    private int _awaiting;

    // The host's device lock, given up around every wait on a link (null: none, as on the command line).
    private readonly TpDeviceGate? _device;

    // Told once when the links fail (a pass failed, a link dropped), not when they are disposed.
    private readonly Action<Exception>? _onFault;
    private int _faultTold;

    // Notices a link that dropped while the cluster is idle, within a second.
    private readonly Timer? _watch;

    public TpCoordinatorLinks(IReadOnlyList<TpPeerLink> peers, NativeBuffer send, int hidden, TimeSpan replyTimeout, TimeSpan heartbeat,
        TpDeviceGate? device = null, Action<Exception>? onFault = null)
    {
        _peers = peers.ToArray();
        _send = send;
        _hidden = hidden;
        _replyTimeout = replyTimeout;
        _heartbeatEvery = heartbeat;
        _device = device;
        _onFault = onFault;
        if (heartbeat > TimeSpan.Zero && _peers.Length > 0)
        {
            _heartbeat = new Timer(_ => Heartbeat(), null, heartbeat, heartbeat);
        }
        if (onFault is not null && _peers.Length > 0)
        {
            _watch = new Timer(_ => Watch(), null, TimeSpan.FromSeconds(1), TimeSpan.FromSeconds(1));
        }
    }

    private void Watch()
    {
        if (_disposed || _fault is not null)
        {
            return;
        }
        try
        {
            foreach (var p in _peers)
            {
                if (p.Link.Fault is { } lost)
                {
                    Fault(new TpException($"node {p.Node} ({p.Address}): the link dropped ({lost.Message})", lost));
                    return;
                }
            }
        }
        catch
        {
            // A timer's callback: nothing escapes it.
        }
    }

    public IReadOnlyList<TpPeerLink> Peers => _peers;

    public Exception? Faulted => _fault;

    public IntPtr SendData => _send.Pointer + TpWire.DataAt;

    public int NextSequenceId() => Interlocked.Increment(ref _nextId);

    /// <summary>Operator exchanges so far, and their mean time from the input leaving to
    /// the last partial back, in microseconds.</summary>
    public (long Count, double MeanMicroseconds) ExchangeStats =>
        (_exchanges, _exchanges == 0 ? 0 : _exchangeTicks * 1e6 / Stopwatch.Frequency / _exchanges);

    public void ResetStats() => _exchanges = _exchangeTicks = 0;

    private void ThrowIfFaulted()
    {
        if (_fault is { } f)
        {
            throw new TpException($"the cluster has failed: {f.Message}", f);
        }
        ObjectDisposedException.ThrowIf(_disposed, this);
    }

    public void Fault(Exception cause)
    {
        _fault ??= cause;
        if (!_disposed && _onFault is not null && Interlocked.Exchange(ref _faultTold, 1) == 0)
        {
            var first = _fault;
            ThreadPool.QueueUserWorkItem(_ =>
            {
                try
                {
                    _onFault(first);
                }
                catch
                {
                    // Contained: the links are failed whatever the handler did.
                }
            });
        }
    }

    private TpPeerLink Peer(int node) => _peers[node - 1];

    public void Call(in TpCall call) => CallCore(call, null, default);

    public IReadOnlyList<TpAnswer> Ask(in TpCall call) => Ask(call, ReadOnlyMemory<byte>.Empty);

    public IReadOnlyList<TpAnswer> Ask(in TpCall call, ReadOnlyMemory<byte> payload)
    {
        if (call.RunsLayers)
        {
            throw new ArgumentException("a pass is not asked", nameof(call));
        }
        var answers = new TpAnswer[_peers.Length];
        CallCore(call, answers, payload);
        return answers;
    }

    // A payload after an operation: to every worker at once, in setting-up messages (each waits for the worker's
    // receive, TpWorkerLinks.ReceivePayload), within the reply timeout.
    private void SendPayload(ReadOnlyMemory<byte> payload)
    {
        using var timeout = new CancellationTokenSource(_replyTimeout);
        var sends = _peers.Select(p => Task.Run(async () =>
        {
            for (int at = 0; at < payload.Length; at += TpWire.PatchChunkBytes)
            {
                await p.Control.SendAsync(TpMessage.PatchChunk, payload.Slice(at, Math.Min(TpWire.PatchChunkBytes, payload.Length - at)), timeout.Token)
                    .ConfigureAwait(false);
            }
        })).ToArray();
        try
        {
            Task.WaitAll(sends);
        }
        catch (AggregateException e)
        {
            int failed = Array.FindIndex(sends, t => t.IsFaulted || t.IsCanceled);
            var p = _peers[Math.Max(0, failed)];
            throw new TpException($"node {p.Node} ({p.Address}): sending {payload.Length:N0} bytes failed: {e.InnerException?.Message ?? e.Message}", e);
        }
    }

    public string Describe(int node) => node == 0 ? "node 0 (the coordinator)" : $"node {node} ({Peer(node).Address})";

    private void CallCore(in TpCall call, TpAnswer[]? answers, ReadOnlyMemory<byte> payload)
    {
        ThrowIfFaulted();
        if (!Monitor.TryEnter(_gate))
        {
            // The heartbeat has the links: wait for it without the device lock.
            using var yielded = _device?.Yield() ?? default;
            Monitor.Enter(_gate);
        }
        bool keep = false;
        try
        {
            _packed = call.PackedRows;
            int length = TpWire.EncodeCall(_send.AsSpan(0, TpWire.CallArea), call, ack: false);
            var writes = new Task[_peers.Length];
            for (int i = 0; i < _peers.Length; i++)
            {
                var p = _peers[i];
                writes[i] = p.Link.WriteAsync(p.SendRegion!, 0, p.Remote, 0, length, TpWire.NoteCall);
            }
            using var waiting = _device?.Yield() ?? default;
            Task.WaitAll(writes);
            if (!payload.IsEmpty)
            {
                SendPayload(payload);
            }
            foreach (var p in _peers)
            {
                // Every operation is acknowledged but a pass, whose replies say how it went;
                // a worker that takes no part in a pass acknowledges it too.
                if (answers is not null)
                {
                    answers[p.Node - 1] = WaitAnswer(p);
                }
                else if (!call.TakesPart(p.HoldsAny, p.HeadRows))
                {
                    WaitAck(p);
                }
            }
            _lastUse = Stopwatch.GetTimestamp();
            if (call.IsPass)
            {
                _inPass = true;
                keep = true;
            }
        }
        catch (Exception e)
        {
            var failed = e as TpException ?? new TpException($"a {call.Kind} on the workers failed: {e.Message}", e);
            Fault(failed);
            throw failed;
        }
        finally
        {
            if (!keep)
            {
                Monitor.Exit(_gate);
            }
        }
    }

    public T Between<T>(Func<T> work)
    {
        ThrowIfFaulted();
        if (!Monitor.TryEnter(_gate))
        {
            // A pass holds the links (or the heartbeat): wait for its end without the device lock, which it needs.
            using var yielded = _device?.Yield() ?? default;
            Monitor.Enter(_gate);
        }
        try
        {
            ThrowIfFaulted();
            return work();
        }
        finally
        {
            Monitor.Exit(_gate);
        }
    }

    public void EndPass()
    {
        if (_inPass)
        {
            _inPass = false;
            _lastUse = Stopwatch.GetTimestamp();
            Monitor.Exit(_gate);
        }
    }

    public void Send(int layer, bool ffn, int rows, int[] holders) => Send(layer, ffn ? ShardSlot.Ffn : ShardSlot.Mixer, rows, 0, holders);

    public void Send(int layer, ShardSlot op, int rows, long sideBytes, int[] holders)
    {
        ThrowIfFaulted();
        if (TpWire.DataAt + TpWire.RowBytes(rows, _hidden, _packed && layer >= 0) + sideBytes > _send.Length)
        {
            throw new InvalidOperationException($"layer {layer}'s input and {sideBytes} bytes of side data do not fit the send buffer");
        }
        TpWire.EncodeHeader(_send.AsSpan(TpWire.CallArea, TpWire.HeaderBytes), layer, (int)op, rows, sideBytes);
        long length = TpWire.HeaderBytes + TpWire.RowBytes(rows, _hidden, _packed && layer >= 0) + sideBytes;
        _sendStarted = Stopwatch.GetTimestamp();
        _awaiting = holders.Length;
        try
        {
            foreach (int node in holders)
            {
                var p = Peer(node);
                p.Pending = p.Link.WriteAsync(p.SendRegion!, TpWire.CallArea, p.Remote, TpWire.CallArea, length, TpWire.NoteData);
            }
        }
        catch (Exception e)
        {
            var failed = new TpException($"sending layer {layer}'s input failed: {e.Message}", e);
            Fault(failed);
            throw failed;
        }
    }

    public IntPtr Receive(int node, int layer, bool ffn, int rows) => Receive(node, layer, ffn ? ShardSlot.Ffn : ShardSlot.Mixer, rows);

    public IntPtr Receive(int node, int layer, ShardSlot op, int rows, long replyExtra = 0)
    {
        var p = Peer(node);
        try
        {
            using var waiting = _device?.Yield() ?? default;
            p.Pending?.GetAwaiter().GetResult();
            p.Pending = null;
            uint note = Wait(p);
            if (note == TpWire.NoteAck)
            {
                throw new TpException($"node {node} ({p.Address}): {TpWire.DecodeAck(p.Inbox!.AsSpan(0, TpWire.CallArea)) ?? "an acknowledgement where a partial was due"}");
            }
            if (note != TpWire.NoteReply)
            {
                throw new TpException($"node {node} sent notification {note} where a partial was due");
            }
            TpWire.CheckHeader(p.Inbox!.AsSpan(TpWire.CallArea, TpWire.HeaderBytes), layer, (int)op, rows, replyExtra, $"the coordinator (from node {node})");
        }
        catch (Exception e)
        {
            // The fault names the node: it is what the cluster's end reports.
            var failed = e as TpException ?? new TpException($"node {node} ({p.Address}): {e.Message}", e);
            Fault(failed);
            throw failed;
        }
        if (--_awaiting == 0)
        {
            _exchanges++;
            _exchangeTicks += Stopwatch.GetTimestamp() - _sendStarted;
        }
        return PartialData(node);
    }

    public IntPtr PartialData(int node) => Peer(node).Inbox!.Pointer + TpWire.DataAt;

    public int ReceiveAny(int[] nodes, bool[] received, int layer, bool ffn, int rows) =>
        ReceiveAny(nodes, received, layer, ffn ? ShardSlot.Ffn : ShardSlot.Mixer, rows);

    public int ReceiveAny(int[] nodes, bool[] received, int layer, ShardSlot op, int rows, long replyExtra = 0)
    {
        int at = -1;
        try
        {
            using (_device?.Yield() ?? default)
            {
                for (int k = 0; k < nodes.Length; k++)
                {
                    if (!received[k])
                    {
                        var p = Peer(nodes[k]);
                        p.Pending?.GetAwaiter().GetResult();
                        p.Pending = null;
                        Note(p);
                    }
                }
                at = WaitAny(nodes, received);
            }
            var peer = Peer(nodes[at]);
            uint note = Consume(peer);
            CheckPartial(peer, note, layer, op, rows, replyExtra);
        }
        catch (Exception e)
        {
            var failed = e as TpException ?? new TpException(at < 0
                ? $"waiting for layer {layer}'s partials: {e.Message}"
                : $"node {nodes[at]} ({Peer(nodes[at]).Address}): {e.Message}", e);
            Fault(failed);
            throw failed;
        }
        received[at] = true;
        if (--_awaiting == 0)
        {
            _exchanges++;
            _exchangeTicks += Stopwatch.GetTimestamp() - _sendStarted;
        }
        return at;
    }

    private void CheckPartial(TpPeerLink p, uint note, int layer, ShardSlot op, int rows, long replyExtra)
    {
        if (note == TpWire.NoteAck)
        {
            throw new TpException($"node {p.Node} ({p.Address}): {TpWire.DecodeAck(p.Inbox!.AsSpan(0, TpWire.CallArea)) ?? "an acknowledgement where a partial was due"}");
        }
        if (note != TpWire.NoteReply)
        {
            throw new TpException($"node {p.Node} sent notification {note} where a partial was due");
        }
        TpWire.CheckHeader(p.Inbox!.AsSpan(TpWire.CallArea, TpWire.HeaderBytes), layer, (int)op, rows, replyExtra, $"the coordinator (from node {p.Node})");
    }

    // Each worker's next notification, asked for once and kept until it is taken: a wait on
    // several workers at once asks each, and takes only the one that came.
    private ValueTask<uint>[]? _notes;
    private bool[]? _noteOpen;

    private ValueTask<uint> Note(TpPeerLink p)
    {
        _notes ??= new ValueTask<uint>[_peers.Length];
        _noteOpen ??= new bool[_peers.Length];
        int i = p.Node - 1;
        if (!_noteOpen[i])
        {
            _notes[i] = p.Link.WaitNotificationAsync();
            _noteOpen[i] = true;
        }
        return _notes[i];
    }

    private uint Consume(TpPeerLink p)
    {
        int i = p.Node - 1;
        _noteOpen![i] = false;
        return _notes![i].GetAwaiter().GetResult();
    }

    /// <summary>The index of the first of the nodes not yet received whose notification has
    /// come: polled for <see cref="TpWire.SpinTicks"/>, then waited for.</summary>
    private int WaitAny(int[] nodes, bool[] received)
    {
        long until = Stopwatch.GetTimestamp() + TpWire.SpinTicks;
        var spin = new SpinWait();
        while (true)
        {
            for (int k = 0; k < nodes.Length; k++)
            {
                if (!received[k] && _notes![nodes[k] - 1].IsCompleted)
                {
                    return k;
                }
            }
            if (Stopwatch.GetTimestamp() >= until)
            {
                break;
            }
            spin.SpinOnce(-1);
        }
        var tasks = new List<Task>();
        var index = new List<int>();
        for (int k = 0; k < nodes.Length; k++)
        {
            if (!received[k])
            {
                int i = nodes[k] - 1;
                var task = _notes![i].AsTask();
                _notes[i] = new ValueTask<uint>(task);   // the source is read once: the task stands for it now
                tasks.Add(task);
                index.Add(k);
            }
        }
        int done = Task.WaitAny(tasks.ToArray(), _replyTimeout);
        if (done < 0)
        {
            throw new TimeoutException($"nodes {string.Join(", ", index.Select(k => nodes[k]))} did not answer in {_replyTimeout.TotalSeconds:F0} s");
        }
        return index[done];
    }

    private uint Wait(TpPeerLink p)
    {
        var note = Note(p);
        if (TpWire.SpinFor(ref note))
        {
            return Consume(p);
        }
        var task = note.AsTask();
        _notes![p.Node - 1] = new ValueTask<uint>(task);
        if (!task.Wait(_replyTimeout))
        {
            throw new TimeoutException($"node {p.Node} ({p.Address}) did not answer in {_replyTimeout.TotalSeconds:F0} s");
        }
        return Consume(p);
    }

    private void WaitAck(TpPeerLink p)
    {
        uint note = Wait(p);
        if (note != TpWire.NoteAck)
        {
            throw new TpException($"node {p.Node} sent notification {note} where an acknowledgement was due");
        }
        if (TpWire.DecodeAck(p.Inbox!.AsSpan(0, TpWire.CallArea)) is { } error)
        {
            throw new TpException($"node {p.Node} ({p.Address}): {error}");
        }
    }

    /// <summary>A worker's answer to an asked operation: done, its text or its decline; a failure throws.</summary>
    private TpAnswer WaitAnswer(TpPeerLink p)
    {
        uint note = Wait(p);
        if (note != TpWire.NoteAck)
        {
            throw new TpException($"node {p.Node} sent notification {note} where an answer was due");
        }
        var (status, text) = TpWire.DecodeAnswer(p.Inbox!.AsSpan(0, TpWire.CallArea));
        return status switch
        {
            TpWire.AckDone => new TpAnswer(text, null),
            TpWire.AckAnswer => new TpAnswer(text, null),
            TpWire.AckDeclined => new TpAnswer(null, text ?? "declined"),
            _ => throw new TpException($"node {p.Node} ({p.Address}): {text}"),
        };
    }

    private void Heartbeat()
    {
        if (_fault is not null || _disposed || Stopwatch.GetElapsedTime(Interlocked.Read(ref _lastUse)) < _heartbeatEvery)
        {
            return;
        }
        if (!Monitor.TryEnter(_gate))
        {
            return;
        }
        try
        {
            if (!_inPass && _fault is null && !_disposed)
            {
                Call(new TpCall(TpCallKind.Ping, []));
            }
        }
        catch
        {
            // Call has marked the links failed; the next operation reports it.
        }
        finally
        {
            Monitor.Exit(_gate);
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        _heartbeat?.Dispose();
        _watch?.Dispose();
        lock (_gate)
        {
            foreach (var p in _peers)
            {
                try
                {
                    p.Control.Dispose();
                    p.Link.DisposeAsync().AsTask().Wait(TimeSpan.FromSeconds(5));
                }
                catch
                {
                    // The link is going anyway.
                }
                p.Inbox?.Dispose();
            }
            _send.Dispose();
        }
    }
}

/// <summary>A worker's runtime side (<see cref="ITpWorkerLinks"/>) and its loop: take each
/// mirrored operation, run it on the node's engine, acknowledge it.</summary>
internal sealed class TpWorkerLinks : ITpWorkerLinks, IDisposable
{
    private readonly Link _link;
    private readonly NativeBuffer _inbox, _outbox;
    private readonly LocalRegion _inboxRegion, _outboxRegion;
    private readonly TimeSpan _timeout;
    private readonly CancellationToken _stop;
    private readonly TpDeviceGate? _device;
    private RemoteRegion _remote;

    /// <param name="sideBytes">The most side data an exchange brings (<see cref="TpWire.SideBytes"/>):
    /// the inbox takes it after the rows.</param>
    /// <param name="replyExtra">What the outbox holds beyond one partial (<see cref="TpWire.ReplyBeyondBytes"/>:
    /// a folded second partial, or a divided head's logits).</param>
    public TpWorkerLinks(Link link, int rows, int hidden, TimeSpan timeout, CancellationToken stop, TpDeviceGate? device = null, long sideBytes = 0, long replyExtra = 0)
    {
        _link = link;
        _timeout = timeout;
        _stop = stop;
        _device = device;
        long bytes = TpWire.BufferBytes(rows, hidden);
        // Allocated once for the membership and never moved: a captured step's segments hold the
        // inbox's and outbox's addresses (GpuEngine.StepSegments checks them before a replay).
        _inbox = TpWire.Allocate(bytes + sideBytes);   // and the side data after the rows
        _outbox = TpWire.Allocate(bytes + replyExtra);   // TpWire.ReplyBufferBytes: a second partial, or the head's logits
        _inboxRegion = link.Register(_inbox);
        _outboxRegion = link.Register(_outbox);
        Rows = rows;
        Hidden = hidden;
    }

    public int Rows { get; }
    private bool _packed;
    public int Hidden { get; }

    /// <summary>The membership's setting-up channel (the join's): what a payload after an operation comes on
    /// (<see cref="ReceivePayload"/>). Null: the operations that carry one fail.</summary>
    public TpControl? Control { get; set; }

    public byte[] ReceivePayload(long bytes)
    {
        var control = Control ?? throw new InvalidOperationException("this member has no setting-up channel to take a payload on");
        using var yielded = _device?.Yield() ?? default;   // waiting on the coordinator: not with the device
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(_stop);
        timeout.CancelAfter(_timeout);
        return control.ReceiveChunks(bytes, timeout.Token);
    }

    /// <summary>Learns the coordinator's inbox for this node (both sides exchange once, in step).</summary>
    public async Task ExchangeAsync(CancellationToken ct) => _remote = await _link.ExchangeAsync(_inboxRegion, ct).ConfigureAwait(false);

    public IntPtr ReplyData => _outbox.Pointer + TpWire.DataAt;

    public IntPtr InputData => _inbox.Pointer + TpWire.DataAt;

    private uint Wait()
    {
        var note = _link.WaitNotificationAsync(_stop);
        if (TpWire.SpinFor(ref note))
        {
            return note.Result;
        }
        var task = note.AsTask();
        try
        {
            if (!task.Wait(_timeout))
            {
                throw new TimeoutException($"the coordinator was silent for {_timeout.TotalSeconds:F0} s");
            }
        }
        catch (AggregateException e) when (e.InnerException is { } inner)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(inner);
        }
        return task.Result;
    }

    public IntPtr ReceiveData(int layer, bool ffn, int rows) => ReceiveData(layer, ffn ? ShardSlot.Ffn : ShardSlot.Mixer, rows, 0);

    public IntPtr ReceiveData(int layer, ShardSlot op, int rows, long sideBytes)
    {
        uint note;
        using (_device?.Yield() ?? default)
        {
            note = Wait();
        }
        if (note != TpWire.NoteData)
        {
            throw new InvalidDataException($"notification {note} where layer {layer}'s input was due");
        }
        TpWire.CheckHeader(_inbox.AsSpan(TpWire.CallArea, TpWire.HeaderBytes), layer, (int)op, rows, sideBytes, "a worker");
        return InputData;
    }

    public void Reply(int layer, bool ffn, int rows) => Reply(layer, ffn ? ShardSlot.Ffn : ShardSlot.Mixer, rows);

    public void Reply(int layer, ShardSlot op, int rows, long extra = 0)
    {
        TpWire.EncodeHeader(_outbox.AsSpan(TpWire.CallArea, TpWire.HeaderBytes), layer, (int)op, rows, extra);
        _link.WriteAsync(_outboxRegion, TpWire.CallArea, _remote, TpWire.CallArea, TpWire.HeaderBytes + TpWire.RowBytes(rows, Hidden, _packed && layer >= 0) + extra, TpWire.NoteReply)
            .GetAwaiter().GetResult();
    }

    public void ReplyBytes(int layer, bool ffn, int rows, long dataBytes)
    {
        TpWire.EncodeHeader(_outbox.AsSpan(TpWire.CallArea, TpWire.HeaderBytes), layer, ffn, rows);
        _link.WriteAsync(_outboxRegion, TpWire.CallArea, _remote, TpWire.CallArea, TpWire.HeaderBytes + dataBytes, TpWire.NoteReply)
            .GetAwaiter().GetResult();
    }

    public void Ack(string? error)
    {
        int length = TpWire.EncodeAck(_outbox.AsSpan(0, TpWire.CallArea), error);
        _link.WriteAsync(_outboxRegion, 0, _remote, 0, length, TpWire.NoteAck).GetAwaiter().GetResult();
    }

    /// <summary>An asked operation's answer (<see cref="TpWire.AckAnswer"/>) or decline (<see cref="TpWire.AckDeclined"/>).</summary>
    private void Answer(int status, string text)
    {
        int length = TpWire.EncodeAnswer(_outbox.AsSpan(0, TpWire.CallArea), status, text);
        _link.WriteAsync(_outboxRegion, 0, _remote, 0, length, TpWire.NoteAck).GetAwaiter().GetResult();
    }

    /// <summary>
    /// Runs operations until the link drops, the coordinator is silent past the timeout or
    /// <paramref name="stop"/> is set. After a failure every later operation is answered
    /// with it: the coordinator then knows the cluster is broken.
    /// </summary>
    public void Run(GpuEngine engine, bool holdsAny, Action<TpCall>? seen = null)
    {
        string? broken = null;
        while (!_stop.IsCancellationRequested)
        {
            uint note;
            try
            {
                note = Wait();
            }
            catch (Exception)
            {
                return;   // gone, silent or stopped: the membership ends
            }
            if (note == TpWire.NoteData && broken is not null)
            {
                Ack(broken);
                continue;
            }
            if (note != TpWire.NoteCall)
            {
                broken ??= $"notification {note} where an operation was due";
                Ack(broken);
                continue;
            }
            var call = TpWire.DecodeCall(_inbox.AsSpan(0, TpWire.CallArea), out _);
            _packed = call.PackedRows;
            if (broken is not null)
            {
                Ack(broken);
                continue;
            }
            try
            {
                // The node's device work under the host's lock, as a local model's steps are;
                // ReceiveData lets it go while the pass waits for an operator's input.
                _device?.Enter();
                try
                {
                    engine.ShardExecute(call);
                }
                finally
                {
                    _device?.Exit();
                }
                seen?.Invoke(call);
                if (engine.TakeAnswer() is { } answer)
                {
                    Answer(TpWire.AckAnswer, answer);
                }
                else if (!call.TakesPart(holdsAny, engine.ShardHeadRows))
                {
                    Ack(null);
                }
            }
            catch (TpDeclinedException declined)
            {
                // Nothing changed here: the member stays in step and the coordinator decides.
                try
                {
                    Answer(TpWire.AckDeclined, declined.Message);
                }
                catch
                {
                    return;
                }
            }
            catch (Exception e)
            {
                broken = $"{call.Kind} failed: {e.Message}";
                try
                {
                    Ack(broken);
                }
                catch
                {
                    return;
                }
            }
        }
    }

    public void Dispose()
    {
        _link.Unregister(_inboxRegion);
        _link.Unregister(_outboxRegion);
        _inbox.Dispose();
        _outbox.Dispose();
    }
}
