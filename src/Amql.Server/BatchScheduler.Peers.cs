using System.Security.Cryptography;
using System.Text;
using Amql.Inference;

namespace Amql.Server;

// ── Conversations between peers (docs/server.md, "Conversations on every peer"; KvPeers.cs) ──────
//
// A prompt that goes on from a conversation another server keeps asks for its state on its own request's thread,
// so the batch keeps stepping meanwhile, and Prepare restores it as it does one read from disk. The server that
// keeps it copies it off the device between two of the batch's iterations, or two slices of a prompt being read (a
// long prompt is one iteration), and goes on keeping it. A server about to be replaced hands its own to a peer.

internal sealed partial class BatchScheduler
{
    private sealed partial class Job
    {
        public (int Mark, ChunkedBuffer State, string Key)? Fetched;   // a peer's state for its prompt
    }

    /// <summary>Work on the kept sequences asked for by another thread, run under the iteration lock.</summary>
    private sealed record KeptWork(Action Run, CancellationToken Cancel, TaskCompletionSource Done);

    private readonly System.Collections.Concurrent.ConcurrentQueue<KeptWork> _keptWork = new();
    private KvPeers? _peers;
    private Func<string>? _fingerprint;
    private (string Fingerprint, object? Steering, string Key)? _peerKey;

    /// <summary>Tokens restored from peers.</summary>
    public long PeerRestoredTokens;

    /// <summary>Lets the model's conversations go to and come from the server's peers. A distributed model's stay on its
    /// own nodes. <paramref name="fingerprint"/> names the weights and adapters the model runs now.</summary>
    internal void UsePeers(KvPeers peers, Func<string> fingerprint)
    {
        if (!_engine.IsDistributed && KvPeers.Enabled && _engine.SavesMarks)
        {
            _fingerprint = fingerprint;
            _peers = peers;
        }
    }

    /// <summary>What a state must have been made under to be good here: the weights and adapters, the engine's
    /// geometry and how the first rows are kept. Null when the model shares none.</summary>
    internal string? PeerKey
    {
        get
        {
            if (_peers is null || _fingerprint?.Invoke() is not { Length: > 0 } fingerprint)
            {
                return null;
            }
            var steering = _engine.Steering;
            if (_peerKey is { } known && known.Fingerprint == fingerprint && ReferenceEquals(known.Steering, steering))
            {
                return known.Key;
            }
            string text = $"amql-kv-peer-1|{fingerprint}|{_engine.MarkGeometry}|{_paging.ExactPrefix}|{_paging.ExactF16}";
            string key = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
            _peerKey = (fingerprint, steering, key);
            return key;
        }
    }

    /// <summary>The longest start of <paramref name="tokens"/> kept in GPU memory, and the bytes of its state, from what
    /// the batch thread last published. <paramref name="whole"/>: the start may be all of them.</summary>
    internal KvOffer Offer(int[] tokens, bool extended, bool whole = false)
    {
        KvOffer best = default;
        foreach (var k in _keptView)
        {
            if (k.MarkedAt > best.Mark && k.MarkedAt < tokens.Length + (whole ? 1 : 0) && k.Extended == extended && k.Held.Length >= k.MarkedAt &&
                k.Held.AsSpan(0, k.MarkedAt).SequenceEqual(tokens.AsSpan(0, k.MarkedAt)))
            {
                best = new KvOffer(k.MarkedAt, k.Bytes, k.Fixed, k.Layout);
            }
        }
        return best;
    }

    /// <summary>On the request's thread: a peer's state for the prompt, when one goes further than what is here.</summary>
    private void PeerArrived(Job job)
    {
        var run = job.Run;
        if (_peers is not { Any: true } peers || !PrefixReuse || run.Lora is not null || run.Residual is not null ||
            run.Prompt.Length <= KvPeers.LeastGain || PeerKey is not { } key)
        {
            return;
        }
        bool extended = _engine.Extends((long)run.Prompt.Length + Math.Min(run.Budget, 16384));
        var here = Offer(run.Prompt, extended);
        int have = Math.Max(here.Mark, Math.Max(job.Paged?.Mark ?? 0, job.Prefix is { State: not null } p ? p.Boundary : 0));
        foreach (var (place, a) in _arrived)
        {
            if (a.Key == key && a.Mark > have && a.Mark < run.Prompt.Length && a.Tokens.AsSpan(0, a.Mark).SequenceEqual(run.Prompt.AsSpan(0, a.Mark)) &&
                _arrived.TryRemove(place, out _))
            {
                job.Fetched = (a.Mark, a.State, key);
                return;
            }
        }
        try
        {
            if (peers.FetchAsync(key, run.Prompt, have, extended, _readRowsPerSecond, _log, run.Cancel, Part(here)).GetAwaiter().GetResult() is { } f)
            {
                job.Fetched = (f.Mark, f.State, key);
            }
        }
        catch (Exception e)
        {
            _log?.Invoke($"kv: could not ask the peers for a conversation: {e.Message}");   // it is read, as without them
        }
    }

    // States fetched for replies that peers are about to hand over, until the reply takes them up or its place is given up.
    private readonly System.Collections.Concurrent.ConcurrentDictionary<object, (int[] Tokens, int Mark, ChunkedBuffer State, string Key)> _arrived = new();

    /// <summary>What a peer needs to know to write the reply to this prompt: whether it runs past the trained length, and
    /// what is kept of it here.</summary>
    internal (bool Extended, KvOffer Here) ForPeer(int[] prompt, int budget)
    {
        bool extended = _engine.Extends((long)prompt.Length + Math.Min(budget, 16384));
        return (extended, Offer(prompt, extended));
    }

    /// <summary>Makes ready for a reply a peer would hand over: true when this server has, or has now fetched, about as much
    /// of the prompt as the <paramref name="mark"/> tokens the peer keeps, so that it reads no more than the peer would. How
    /// to let go of what was fetched, or null when it is not to come here.</summary>
    internal async Task<Action?> ReadyForAsync(string key, int[] prompt, int mark, bool extended, CancellationToken cancel)
    {
        if (_peers is not { } peers || _engine.IsDistributed || _weightsChanged || !(_g.Settings.Flag("share_replies") ?? true))
        {
            return null;
        }
        var here = Offer(prompt, extended);
        if (mark - here.Mark < KvPeers.LeastGain)
        {
            return () => { };
        }
        if (await peers.FetchAsync(key, prompt, here.Mark, extended, _readRowsPerSecond, _log, cancel, Part(here)).ConfigureAwait(false) is not { } f ||
            mark - f.Mark >= KvPeers.LeastGain)
        {
            return null;
        }
        var place = new object();
        _arrived[place] = (prompt, f.Mark, f.State, key);
        return () => _arrived.TryRemove(place, out _);
    }

    /// <summary>In Prepare, inside the device turn: a sequence from the state a peer sent, when that goes past the
    /// <paramref name="have"/> tokens found here and the weights are still those it was made with.</summary>
    private GpuSequence? RestoreFetched(Job job, int[] prompt, long plannedLength, int have)
    {
        if (job.Fetched is not { } f)
        {
            return null;
        }
        job.Fetched = null;
        int from = GpuEngine.MarkFrom(f.State);
        if (f.Mark <= have)
        {
            return null;
        }
        if (_weightsChanged || PeerKey != f.Key)
        {
            _log?.Invoke("kv: a peer's state is not used: the model's weights or adapters changed while it came");
            return null;
        }
        try
        {
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            if (from > 0)
            {
                if (KeptAt(prompt[..from], _engine.Extends(plannedLength)) is not { } old)
                {
                    _log?.Invoke($"kv: a peer's rows from {from} are not used: the copy they go on from has gone");
                    return null;
                }
                var (grown, whole) = Extend(old, from, prompt, f.State, out job.PreviousContext);
                if (whole)
                {
                    PeerRestoredTokens += f.Mark - from;
                    _log?.Invoke($"kv: goes on from {from} tokens kept here and a peer's {f.Mark - from} after them, put on the device in {System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds:F0} ms");
                }
                return grown;
            }
            var seq = _engine.RestoreMark(f.State, ExactFor(prompt), orSaved: true);
            if (seq.MarkedAt != f.Mark || seq.Extended != _engine.Extends(plannedLength))
            {
                _engine.Release(seq);
                throw new InvalidDataException($"it was saved at {seq.MarkedAt}, not {f.Mark}, or for another length");
            }
            PeerRestoredTokens += f.Mark;
            _log?.Invoke($"kv: goes on from a peer's {f.Mark} tokens, put on the device in {System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds:F0} ms");
            return seq;
        }
        catch (Exception e) when (e is InvalidDataException or EndOfStreamException or InvalidOperationException)
        {
            _log?.Invoke($"kv: could not restore a peer's state ({e.Message}); prefilling");
            return null;
        }
    }

    /// <summary>What a peer need not send again of a state it keeps here: null when it has to be whole.</summary>
    private KvOffer? Part(KvOffer here) => here.Mark >= MarkSpan && here.Layout >= 0 && _engine.ExtendsMarks ? here : null;

    /// <summary>Takes a kept copy on with the rows a peer sent: the copy itself, or a fork of it when it is another
    /// conversation's that shares the system block. When the rows do not fit it, it is given back at the mark they were
    /// to go on from (and not Whole), which is as good as it was. Inside a device turn; it is no longer kept.</summary>
    private (GpuSequence Seq, bool Whole) Extend(GpuSequence old, int from, int[] tokens, ChunkedBuffer part, out CopyDraftIndex? context)
    {
        context = null;
        if (Beside(old, from, tokens) is not { } seq)
        {
            seq = old;
            TakeKept(seq, from, out context);
        }
        try
        {
            _engine.ExtendMark(seq, part);
            return (seq, true);
        }
        catch (Exception e) when (e is InvalidDataException or EndOfStreamException or InvalidOperationException)
        {
            _log?.Invoke($"kv: could not add a peer's rows from {from} ({e.Message})");
            return (seq, false);
        }
    }

    /// <summary>The state kept after exactly these tokens, copied off the device for a peer; null when it is not kept
    /// (any more). The sequence stays, with both its marks. With <paramref name="part"/>, what the peer has of it, the
    /// rows after that alone, when they are laid out as the peer's.</summary>
    internal async Task<ChunkedBuffer?> ExportAsync(string key, int[] tokens, bool extended, CancellationToken cancel, KvOffer? part = null)
    {
        ChunkedBuffer? state = null;
        await WithKeptAsync(() => state = Copy(key, tokens, extended, part), cancel).ConfigureAwait(false);
        return state;
    }

    private ChunkedBuffer? Copy(string key, int[] tokens, bool extended, KvOffer? part) => Device(() =>
    {
        if (_weightsChanged || PeerKey != key || KeptAt(tokens, extended) is not { } seq)
        {
            return null;
        }
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        var copy = new ChunkedBuffer();
        int from = part is { } p && p.Mark < tokens.Length && _engine.ExtendsMarks && _engine.SameLayout(p.Layout, GpuEngine.LayoutOf(seq), tokens.Length) ? p.Mark : 0;
        _engine.SaveMark(seq, copy, earlier: seq.MarkedAt != tokens.Length, from);
        // The running replies wait for this long.
        _log?.Invoke($"kv: copied {(from > 0 ? $"{from} to {tokens.Length}" : tokens.Length)} tokens ({KvPeers.Mb(copy.Length)}) for a peer in {System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds:F0} ms");
        return copy;
    });

    private GpuSequence? KeptAt(int[] tokens, bool extended) => _free.FirstOrDefault(s =>
        s.Extended == extended && GpuEngine.LoraOf(s) is null && (s.MarkedAt == tokens.Length || s.EarlierMarkedAt == tokens.Length) &&
        _held.TryGetValue(s, out var held) && held.Length >= tokens.Length && held.AsSpan(0, tokens.Length).SequenceEqual(tokens));

    /// <summary>Whether a peer's conversation of this size fits beside what is kept here: it takes no room from this
    /// server's own, nor from active work.</summary>
    internal bool RoomToHold(long bytes)
    {
        if (_peers is null || (CudaShim.Enabled && GpuEngine.DeviceMemoryAvailable() - bytes < Bounds.Floor))
        {
            return false;
        }
        return _paging.GpuBudgetBytes <= 0 || _keptView.GroupBy(k => k.Held).Sum(g => g.Max(k => k.Bytes)) + bytes <= _paging.GpuBudgetBytes;
    }

    /// <summary>Keeps a peer's conversation as this server's own finished ones are kept, last used when it was there.
    /// False when it cannot be.</summary>
    internal async Task<bool> HoldAsync(string key, int[] tokens, ChunkedBuffer state, bool extended, DateTime usedAt, CancellationToken cancel, string? session = null)
    {
        bool held = false;
        await WithKeptAsync(() =>
        {
            held = Device(() =>
            {
                if (_weightsChanged || PeerKey != key)
                {
                    return false;
                }
                if (KeptAt(tokens, extended) is not null)
                {
                    return true;
                }
                if (!RoomToHold(state.Length))
                {
                    return false;
                }
                int from = GpuEngine.MarkFrom(state);
                GpuSequence seq;
                if (from > 0)
                {
                    if (from >= tokens.Length || KeptAt(tokens[..from], extended) is not { } old || Loses(old, from, tokens))
                    {
                        return false;
                    }
                    var before = (UsedAt: _usedAt[old], TagOf(old).Session);
                    session ??= before.Session;
                    (seq, bool whole) = Extend(old, from, tokens, state, out _);
                    if (!whole || seq.MarkedAt != tokens.Length)
                    {
                        if (seq == old)
                        {
                            Keep(seq, before.UsedAt);   // still, at the mark it was taken back to
                            PublishKept();
                        }
                        else
                        {
                            _engine.Release(seq);
                        }
                        return false;
                    }
                }
                else
                {
                    seq = _engine.RestoreMark(state);
                    if (seq.MarkedAt != tokens.Length || seq.Extended != extended)
                    {
                        _engine.Release(seq);
                        return false;
                    }
                }
                Keep(seq, usedAt);
                _held[seq] = tokens;
                Tag(seq, session);
                PublishKept();
                return true;
            });
        }, cancel).ConfigureAwait(false);
        if (held)
        {
            _log?.Invoke($"kv: keeps {tokens.Length} tokens ({KvPeers.Mb(state.Length)}) for a peer that is being replaced; {_free.Count} kept");
        }
        return held;
    }

    /// <summary>Whether taking a kept copy back to <paramref name="from"/> for these tokens would cost a later mark that is
    /// of use: one the same conversation reached past them, or another conversation's that shares the system block.</summary>
    private bool Loses(GpuSequence kept, int from, int[] tokens) => from != kept.MarkedAt &&
        (from <= PrefixBoundary.At(tokens, _turnStart, _userRole) || _held[kept].AsSpan(0, Math.Min(kept.MarkedAt, _held[kept].Length)).StartsWith(tokens));

    /// <summary>Puts a sequence among the kept ones, the least recently used first.</summary>
    private void Keep(GpuSequence seq, DateTime usedAt)
    {
        int at = _free.FindIndex(s => _usedAt[s] > usedAt);
        _free.Insert(at < 0 ? _free.Count : at, seq);
        _usedAt[seq] = usedAt;
    }

    /// <summary>Leaves every kept conversation with a peer, the most recent first, for as long as <paramref name="within"/>
    /// allows; each a peer has (or had already) leaves this server's memory. Returns how many. For a server that has
    /// drained and is about to be replaced: its successor, or the peer itself, goes on from them.</summary>
    internal async Task<int> HandOverAsync(TimeSpan within)
    {
        if (_peers is not { Any: true } peers || PeerKey is not { } key)
        {
            return 0;
        }
        using var limit = new CancellationTokenSource(within);
        var handed = new List<(KeptView Kept, string Peer)>();
        // Every conversation to its last mark, the most recent first, and to the mark before its newest message, for an
        // agent that moves that message (and the system prompt others share, sent once). Where a part can be sent the
        // earlier one goes first: the last is then the few rows after it, and the peer has one copy with both marks.
        bool parts = _engine.ExtendsMarks;
        var worth = _keptView.Where(k => k.MarkedAt >= _paging.MinPageTokens).GroupBy(k => k.Held)
            .Select(g => g.OrderByDescending(k => k.MarkedAt).ToList()).OrderBy(g => g[0].Passed).ThenByDescending(g => g[0].UsedAt).ToList();
        try
        {
            foreach (var group in worth)
            {
                var kept = group[0];
                foreach (var before in parts ? group.Skip(1).Reverse() : [])
                {
                    await LeaveAsync(peers, key, before, limit.Token).ConfigureAwait(false);
                }
                if (await LeaveAsync(peers, key, kept, limit.Token).ConfigureAwait(false) is { } peer)
                {
                    handed.Add((kept, peer));
                }
            }
            foreach (var kept in parts ? [] : worth.SelectMany(g => g.Skip(1)))
            {
                await LeaveAsync(peers, key, kept, limit.Token).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException)
        {
            _log?.Invoke($"kv: {handed.Count} of {worth.Count} conversation(s) left with peers in the {within.TotalSeconds:F0} s allowed");
        }
        foreach (var (kept, peer) in handed)
        {
            await WithKeptAsync(() =>
            {
                if (KeptAt(kept.Held[..kept.MarkedAt], kept.Extended) is { } seq)
                {
                    Evict(seq, $"kept by {peer} now", page: false);
                }
            }, CancellationToken.None).ConfigureAwait(false);
        }
        return handed.Count;
    }

    /// <summary>The peer that has the state at one mark, sent to it unless one had it already; null when none takes it.</summary>
    private async Task<string?> LeaveAsync(KvPeers peers, string key, KeptView kept, CancellationToken cancel)
    {
        if (!peers.Any)
        {
            return null;
        }
        var tokens = kept.Held[..kept.MarkedAt];
        // One token more, for a mark right there: a state further on does not go back to this one.
        var there = await peers.KeptThereAsync(key, [.. tokens, 0], kept.Extended, _log, cancel).ConfigureAwait(false);
        if (there.FirstOrDefault(o => o.Offer.Mark >= kept.MarkedAt).Peer is { } holder)
        {
            return holder;
        }
        if (!KvPeers.HasRoom(kept.Bytes))
        {
            return null;
        }
        var age = DateTime.UtcNow - kept.UsedAt;
        // A peer that has the start of it needs the rest alone.
        if (there.Count > 0 && there.MaxBy(o => o.Offer.Mark) is var most && Part(most.Offer) is { } part &&
            _engine.SameLayout(part.Layout, kept.Layout, kept.MarkedAt) &&
            await ExportAsync(key, tokens, kept.Extended, cancel, part).ConfigureAwait(false) is { } rest &&
            await peers.HandAsync(key, tokens, rest, age, kept.Extended, _log, cancel, kept.Session, most.Peer).ConfigureAwait(false) is { } took)
        {
            return took;
        }
        return await ExportAsync(key, tokens, kept.Extended, cancel).ConfigureAwait(false) is { } state
            ? await peers.HandAsync(key, tokens, state, age, kept.Extended, _log, cancel, kept.Session).ConfigureAwait(false)
            : null;
    }

    /// <summary>Runs work on the kept sequences when the batch is between two iterations or two slices of a prompt:
    /// on the batch thread when it comes to one, on this one when the batch is idle.</summary>
    private async Task WithKeptAsync(Action work, CancellationToken cancel)
    {
        var ask = new KeptWork(work, cancel, new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously));
        _keptWork.Enqueue(ask);
        while (!ask.Done.Task.IsCompleted)
        {
            if (await _iteration.WaitAsync(TimeSpan.FromMilliseconds(5), cancel).ConfigureAwait(false))
            {
                try
                {
                    ServeKeptWork();
                }
                finally
                {
                    _iteration.Release();
                }
            }
        }
        await ask.Done.Task.ConfigureAwait(false);
    }

    /// <summary>Under the iteration lock, where no reply is half way through a step.</summary>
    private void ServeKeptWork()
    {
        while (_keptWork.TryDequeue(out var ask))
        {
            if (ask.Cancel.IsCancellationRequested || _waiting.IsAddingCompleted)
            {
                ask.Done.TrySetCanceled();   // nobody waits for it any more, or the model is closing
                continue;
            }
            try
            {
                ask.Run();
                ask.Done.TrySetResult();
            }
            catch (Exception e)
            {
                ask.Done.TrySetException(e);
            }
        }
    }
}
