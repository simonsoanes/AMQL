using System.Buffers.Binary;
using System.Diagnostics;
using System.Threading.Channels;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Server;

// ── a long prompt read by two servers (docs/server.md, "Long prompts on two servers"; GpuEngine.Split.cs) ──
//
// The server that writes the reply asks a peer with nothing to do to read the prompt's chunks through the lower half
// of the layers. The peer answers with a stream of frames: each chunk's rows as they leave its half, and at the end
// its layers' state. This server reads each chunk's rows through the upper half while the peer is at the next one. The
// peer may end after any chunk, when it gets work of its own: its state then stands there. Should it fail, or be slower
// than reading alone, this server reads the peer's layers for the chunks it has had, so nothing it did itself is lost.
// Either way the rest is read with another peer that is free, or here alone.

/// <summary>What a server asks of a peer: the tokens from <paramref name="From"/> to <paramref name="End"/>, through the
/// layers below <paramref name="Layer"/>, in chunks of <paramref name="Chunk"/> rows.</summary>
internal sealed record SplitAsk(int Layer, int From, int End, int Chunk, int Exact, bool ExactF16, long Planned, FourBitPrompts? FourBit)
{
    public int Tokens => End - From;
}

/// <summary>A frame of the peer's answer: a header of 16 bytes (kind, rows, payload bytes), then the payload.</summary>
internal static class SplitFrame
{
    public const int Header = 16, Rows = 1, State = 2;

    public static byte[] Head(int kind, int rows, long bytes)
    {
        var head = new byte[Header];
        BinaryPrimitives.WriteInt32LittleEndian(head, kind);
        BinaryPrimitives.WriteInt32LittleEndian(head.AsSpan(4), rows);
        BinaryPrimitives.WriteInt64LittleEndian(head.AsSpan(8), bytes);
        return head;
    }

    public static (int Kind, int Rows, long Bytes) Read(ReadOnlySpan<byte> head) =>
        (BinaryPrimitives.ReadInt32LittleEndian(head), BinaryPrimitives.ReadInt32LittleEndian(head[4..]), BinaryPrimitives.ReadInt64LittleEndian(head[8..]));
}

internal sealed partial class BatchScheduler
{
    private sealed partial class Job
    {
        public int SplitAsks;
    }

    /// <summary>A prompt with fewer tokens than this left to read is read here alone (settable for tests).</summary>
    internal static int SplitFrom = 16384;

    /// <summary>How long a peer may keep this server waiting beyond what it saves (<see cref="SplitPace"/>).</summary>
    internal static TimeSpan SplitGrace = TimeSpan.FromSeconds(2);

    /// <summary>Peers asked for one prompt, one after another.</summary>
    private const int MostSplitAsks = 3;

    /// <summary>Prompts read with a peer, and for one, since the start; and the tokens of each.</summary>
    internal long SplitReads, SplitTokens, SplitHelped, SplitHelpedTokens, SplitLost;

    private int _helping;

    /// <summary>Whether this server reads part of a peer's prompt now (for tests).</summary>
    internal bool Helping => Volatile.Read(ref _helping) != 0;

    /// <summary>A pause before each chunk after the first, for tests of a slow peer.</summary>
    internal static TimeSpan HelpDelay;

    /// <summary>Whether this process is one server (false in tests that run several in it).</summary>
    internal static bool OneServer = true;

    private bool Splits => _g.Settings.Flag("split_prompts") ?? false;

    /// <summary>The setting <c>prompt_precision</c> for the engine; null leaves it as the process was started.</summary>
    private static FourBitPrompts? FourBitOf(ModelSettings settings) => settings.Choice("prompt_precision") switch
    {
        "standard" => FourBitPrompts.None,
        "experts" => FourBitPrompts.Experts,
        "all" => FourBitPrompts.Experts | FourBitPrompts.Dense,
        _ => null,
    };

    // ── the server that writes the reply ────────────────────────────────────

    /// <summary>Reads as much of the prompt before <paramref name="to"/> as it can with a peer, in whole chunks. The peer is
    /// never relied on: when it fails, ends early or is slower than this server alone would be, its layers' part of what
    /// was read is made up here and the prompt goes on, with another peer or alone. False when nothing was read.</summary>
    private bool ReadSplit(Job job, GpuSequence seq, int[] prompt, int to, List<Job> active)
    {
        int from = seq.Position, chunk = _engine.PromptChunkRows;
        int stop = SplitStop(seq, from, to, prompt.Length);   // BatchScheduler.Restarts.cs
        int end = stop > 0 ? stop : from + SplitRows(from, to, chunk);
        if (job.SplitAsks >= MostSplitAsks || !Splits || end - from < Math.Max(SplitFrom, 2 * chunk) || _peers is not { Any: true } peers || !job.Run.PlainState ||
            job.Run.Residual is not null || job.Run.Virtual is not null || seq.Images is not null || (from > 0 && job.SplitAsks == 0 && seq.MarkedAt != from) ||
            GpuEngine.ExpertHintOf(seq) is not null || _engine.IsDistributed || _engine.SplitRefusal is not null || PeerKey is not { } key)
        {
            return false;
        }
        job.SplitAsks++;
        int layer = _engine.SplitLayer, layout = GpuEngine.LayoutOf(seq);
        long planned = (long)prompt.Length + Math.Min(job.Run.Budget, 16384), start = Stopwatch.GetTimestamp();
        using var gone = CancellationTokenSource.CreateLinkedTokenSource(job.Run.Cancel);
        var ask = new SplitAsk(layer, from, end, chunk, layout & ~(1 << 30), (layout & 1 << 30) != 0, planned, _engine.PromptFourBit);
        // A peer without the tokens before these is given the lower layers' state after them.
        ChunkedBuffer? State()
        {
            if (from == 0)
            {
                return null;
            }
            var state = new ChunkedBuffer();
            Device(() =>
            {
                _engine.SaveLower(seq, state, layer);
                return 0;
            });
            return state;
        }
        if (peers.SplitAsync(key, ask, prompt.AsSpan(from, end - from).ToArray(), State, _log, gone.Token).GetAwaiter().GetResult() is not { } answer)
        {
            job.SplitAsks = MostSplitAsks;   // nobody is free: not asked again for this prompt
            return false;
        }
        using var response = answer.Response;
        // Two chunks' rows wait at most: past that the peer waits for this server.
        var frames = Channel.CreateBounded<(int Kind, int Rows, byte[]? Data, ChunkedBuffer? State)>(1);
        var spare = Channel.CreateUnbounded<byte[]>();
        var reading = Task.Run(() => ReceiveSplitAsync(answer.Body, ask, frames.Writer, spare.Reader, gone.Token));
        var pace = new SplitPace(SplitGrace);
        string? lost = null;
        try
        {
            while (true)
            {
                (int Kind, int Rows, byte[]? Data, ChunkedBuffer? State) frame;
                try
                {
                    frame = Next(frames.Reader, job, active, pace, all: seq.Position == end);
                }
                catch (Exception e) when (!job.Run.Cancelled && !_waiting.IsAddingCompleted)
                {
                    lost = e is TimeoutException ? e.Message : $"{e.GetType().Name}: {e.Message}";
                    break;
                }
                if (frame.Kind == SplitFrame.State)
                {
                    Device(() =>
                    {
                        _engine.TakeLower(seq, frame.State!, layer);
                        return 0;
                    });
                    break;
                }
                long began = Stopwatch.GetTimestamp();
                for (int done = 0; done < frame.Rows;)
                {
                    int at = seq.Position, skip = done;
                    int n = Math.Min(frame.Rows - done, ModelHost.DeviceTurns.UrgentWithin(UrgentQuietSeconds) ? UrgentSlice() : frame.Rows);
                    Device(() =>
                    {
                        _engine.ReadUpper(seq, prompt.AsSpan(at, n), layer, frame.Data!, skip);
                        return 0;
                    });
                    done += n;
                    job.Run.Trace?.Read(n);
                    job.Read += n;
                }
                var upper = Stopwatch.GetElapsedTime(began);
                pace.Read(upper);
                _replyShare.Read(upper, active.Count);   // ReplyShare.cs: what the running replies are owed for it
                spare.Writer.TryWrite(frame.Data!);
                Between(job, prompt.Length - seq.Position, active);
            }
            int read = seq.Position - from;
            if (lost is not null)
            {
                gone.Cancel();   // the peer stops, if it is there
                peers.Failed(answer.Peer, $"left a prompt being read together ({lost})", _log);
                SplitLost++;
                // Its layers' part of what was read, here: the upper layers' stands.
                for (int at = from, last = from + read; at < last;)
                {
                    int n = Math.Min(chunk, last - at), here = at;
                    long again = Stopwatch.GetTimestamp();
                    Device(() =>
                    {
                        _engine.ReadLowerAgain(seq, prompt.AsSpan(here, n), layer, here);
                        return 0;
                    });
                    _replyShare.Read(Stopwatch.GetElapsedTime(again), active.Count);
                    at += n;
                    Between(job, prompt.Length - at, active);
                }
            }
            if (read == 0)
            {
                return false;
            }
            if (lost is null)
            {
                SplitReads++;
                SplitTokens += read;
            }
            double took = Stopwatch.GetElapsedTime(start).TotalSeconds;
            _log?.Invoke(FormattableString.Invariant($"split: read {read} of {(stop > 0 ? stop : to) - from} tokens with {answer.Peer} in {took:F1} s ({read / took:F0} tokens/s; waited {pace.Waited.TotalSeconds:F1} s for it)") +
                (lost is not null ? "; it was given up and its layers were read here" : seq.Position < end ? "; it had work of its own" : ""));
            if (seq.Position == stop)
            {
                KeepRestart(seq, Math.Max(from, RestartAt[0]), prompt.Length);
            }
            return true;
        }
        catch (Exception e)
        {
            // Something here failed, with the layers' two halves at different places: back to where both were.
            Device(() =>
            {
                if (from > 0 && seq.MarkedAt == from)
                {
                    _engine.Rewind(seq);
                }
                else if (from == 0)
                {
                    _engine.Reset(seq);
                    _engine.Plan(seq, planned);
                }
                else if (job.Run.Cancelled && seq.MarkedAt > 0)
                {
                    _engine.Rewind(seq);   // what was read up to there is kept (BatchScheduler.Waiting.cs)
                }
                else if (job.Run.Cancelled)
                {
                    _engine.Reset(seq);
                }
                return 0;
            });
            if (job.Run.Cancelled)
            {
                throw new OperationCanceledException("the request was cancelled while its prompt was read");
            }
            if (seq.Position != from)
            {
                throw;
            }
            job.SplitAsks = MostSplitAsks;
            _log?.Invoke($"split: given up, the prompt is read here ({e.GetType().Name}: {e.Message})");
            return false;
        }
        finally
        {
            gone.Cancel();
            try
            {
                reading.Wait(TimeSpan.FromSeconds(5));
            }
            catch (AggregateException)
            {
                // Why is known already, or it was told to stop.
            }
        }
    }

    /// <summary>How long a peer is waited for. Reading a chunk's other half here takes about as long as this half does,
    /// so a peer that keeps this server waiting longer than that is no help: what it may use up is the grace and that
    /// time for each chunk it has sent.</summary>
    internal sealed class SplitPace(TimeSpan grace)
    {
        private TimeSpan _read;
        private int _chunks;

        public TimeSpan Waited { get; private set; }

        public void Read(TimeSpan took)
        {
            _read += took;
            _chunks++;
        }

        public void Wait(TimeSpan more) => Waited += more;

        /// <summary>What the next wait may last; for the state after the last rows (<paramref name="all"/>), as long as
        /// reading them all again would.</summary>
        public TimeSpan Next(bool all)
        {
            if (all)
            {
                return grace + _read;
            }
            var chunk = _chunks == 0 ? TimeSpan.Zero : _read / _chunks;
            var left = grace + _read - Waited;
            var most = grace + 2 * chunk;
            return left < most ? left : most;
        }
    }

    // The next frame; the running replies go on while the peer is at it.
    private (int Kind, int Rows, byte[]? Data, ChunkedBuffer? State) Next(
        ChannelReader<(int, int, byte[]?, ChunkedBuffer?)> frames, Job job, List<Job> active, SplitPace pace, bool all)
    {
        long start = Stopwatch.GetTimestamp();
        var most = pace.Next(all);
        while (true)
        {
            if (frames.TryRead(out var frame))
            {
                pace.Wait(Stopwatch.GetElapsedTime(start));
                return frame;
            }
            if (job.Run.Cancelled)
            {
                throw new OperationCanceledException();
            }
            if (Stopwatch.GetElapsedTime(start) > most)
            {
                pace.Wait(Stopwatch.GetElapsedTime(start));
                throw new TimeoutException(FormattableString.Invariant($"too slow: {pace.Waited.TotalSeconds:F1} s waited"));
            }
            if (active.Count > 0)
            {
                long step = Stopwatch.GetTimestamp();
                StepOnce(active);
                _replyShare.Replied(Stopwatch.GetElapsedTime(step));   // a turn they had while the peer was at its chunk
                TakeRows(active);
                continue;
            }
            ServeKeptWork();
            // Throws what the receiver failed with.
            var ready = frames.WaitToReadAsync().AsTask();
            if (ready.Wait(20) && !ready.Result)
            {
                throw new EndOfStreamException("the answer ended before its state");
            }
        }
    }

    private void StepOnce(List<Job> active)
    {
        try
        {
            StepAll(active);
        }
        catch (Exception e)
        {
            FailAll(active, e);
        }
    }

    // What Read does between two slices.
    private void Between(Job job, int left, List<Job> active)
    {
        if (job.Run.Cancelled)
        {
            throw new OperationCanceledException();
        }
        BetweenSlices(job, left, active);
    }

    private async Task ReceiveSplitAsync(Stream body, SplitAsk ask, ChannelWriter<(int, int, byte[]?, ChunkedBuffer?)> to, ChannelReader<byte[]> spare, CancellationToken cancel)
    {
        try
        {
            var head = new byte[SplitFrame.Header];
            for (int read = 0; ;)
            {
                await body.ReadExactlyAsync(head, cancel).ConfigureAwait(false);
                var (kind, rows, bytes) = SplitFrame.Read(head);
                if (kind == SplitFrame.State)
                {
                    if (bytes <= 0 || bytes > 1L << 38)
                    {
                        throw new InvalidDataException($"a state of {bytes} bytes");
                    }
                    var state = new ChunkedBuffer();
                    await state.ReceiveAsync(body, bytes, cancel).ConfigureAwait(false);
                    await to.WriteAsync((kind, 0, null, state), cancel).ConfigureAwait(false);
                    to.Complete();
                    return;
                }
                if (kind != SplitFrame.Rows || rows < 1 || rows > ask.Chunk || (read += rows) > ask.Tokens || bytes != _engine.SplitRowBytes(rows))
                {
                    throw new InvalidDataException($"a frame of kind {kind} with {rows} rows in {bytes} bytes");
                }
                byte[] data = spare.TryRead(out var used) ? used : GC.AllocateUninitializedArray<byte>((int)_engine.SplitRowBytes(ask.Chunk));
                await body.ReadExactlyAsync(data.AsMemory(0, (int)bytes), cancel).ConfigureAwait(false);
                await to.WriteAsync((kind, rows, data, null), cancel).ConfigureAwait(false);
            }
        }
        catch (Exception e)
        {
            to.TryComplete(e);
        }
    }

    // ── the peer that helps ─────────────────────────────────────────────────

    /// <summary>Whether this server has something of its own to do (any model's reply, an update, speech).</summary>
    private bool HasOwnWork => (OneServer ? Volatile.Read(ref s_working) : _running?.Count ?? 0) > 0 || _waiting.Count > 0 || _waiting.IsAddingCompleted || SelfUpdate.IsDraining ||
        ModelHost.DeviceTurns.UrgentWithin(UrgentQuietSeconds);

    /// <summary>Why this server does not help with this now, or null.</summary>
    internal string? HelpRefusal(string key, SplitAsk ask) =>
        !Splits ? "the model's split_prompts setting is off here"
        : PeerKey != key || _engine.IsDistributed ? "another model"
        : HasOwnWork || Volatile.Read(ref _helping) != 0 ? "busy"
        : _engine.SplitRefusal is { } why ? why
        : ask.Layer != _engine.SplitLayer || ask.Chunk < 1 || ask.Chunk > _engine.PromptChunkRows || ask.From < 0 || ask.Tokens < 1 ? "it reads prompts otherwise"
        : null;

    /// <summary>Reads the prompt's chunks through the lower layers and sends what leaves them, then the layers' state.
    /// <paramref name="state"/> is theirs after the tokens before. False, with nothing sent, when it cannot begin.</summary>
    internal async Task<bool> HelpAsync(string key, SplitAsk ask, int[] tokens, ChunkedBuffer? state, Func<Task<Stream>> begin, CancellationToken cancel)
    {
        if (Interlocked.CompareExchange(ref _helping, 1, 0) != 0)
        {
            return false;
        }
        GpuSequence? seq = null;
        Task sending = Task.CompletedTask;
        int at = ask.From;
        long start = Stopwatch.GetTimestamp();
        try
        {
            try
            {
                await WithKeptAsync(() =>
                {
                    if (_weightsChanged || PeerKey != key)
                    {
                        throw new InvalidOperationException("the model's weights or adapters changed");
                    }
                    seq = Device(() =>
                    {
                        var s = _engine.NewSequence();
                        _engine.SetExactRows(s, ask.Exact, ask.ExactF16);
                        return s;
                    });
                    Reserve(seq, ask.End + 1, ask.Planned);
                    if (state is not null)
                    {
                        Device(() =>
                        {
                            _engine.TakeLower(seq, state, ask.Layer, begin: true);
                            return 0;
                        });
                    }
                    if (seq.Position != ask.From)
                    {
                        throw new InvalidDataException($"the state given stands at {seq.Position}, not {ask.From}");
                    }
                }, cancel).ConfigureAwait(false);
            }
            catch (Exception e) when (e is InvalidOperationException or InvalidDataException or EndOfStreamException)
            {
                _log?.Invoke($"split: cannot help a peer: {e.Message}");
                return false;
            }
            var to = await begin().ConfigureAwait(false);
            var rows = new[] { new byte[_engine.SplitRowBytes(ask.Chunk)], new byte[_engine.SplitRowBytes(ask.Chunk)] };
            for (int turn = 0; at < ask.End && !(at > ask.From && HasOwnWork); turn ^= 1)
            {
                int n = Math.Min(ask.Chunk, ask.End - at), here = at - ask.From;
                byte[] into = rows[turn];
                await WithKeptAsync(() => Device(() =>
                {
                    if (_weightsChanged || PeerKey != key)
                    {
                        throw new InvalidOperationException("the model's weights or adapters changed");
                    }
                    var was = _engine.PromptFourBit;
                    _engine.PromptFourBit = ask.FourBit;
                    try
                    {
                        _engine.ReadLower(seq!, tokens.AsSpan(here, n), ask.Layer, into);
                    }
                    finally
                    {
                        _engine.PromptFourBit = was;
                    }
                    return 0;
                }), cancel).ConfigureAwait(false);
                at += n;
                if (HelpDelay > TimeSpan.Zero && at - ask.From > ask.Chunk)
                {
                    await Task.Delay(HelpDelay, cancel).ConfigureAwait(false);
                }
                await sending.ConfigureAwait(false);   // the chunk before has gone, so its buffer is free for the next
                sending = SendAsync(SplitFrame.Head(SplitFrame.Rows, n, _engine.SplitRowBytes(n)), into);
            }
            await sending.ConfigureAwait(false);
            var after = new ChunkedBuffer();
            await WithKeptAsync(() => Device(() =>
            {
                _engine.SaveLower(seq!, after, ask.Layer, ask.From);
                return 0;
            }), cancel).ConfigureAwait(false);
            await to.WriteAsync(SplitFrame.Head(SplitFrame.State, 0, after.Length), cancel).ConfigureAwait(false);
            await after.SendAsync(to, cancel).ConfigureAwait(false);
            SplitHelped++;
            SplitHelpedTokens += at - ask.From;
            _log?.Invoke(FormattableString.Invariant($"split: read {at - ask.From} of {ask.Tokens} tokens for a peer in {Stopwatch.GetElapsedTime(start).TotalSeconds:F1} s"));
            return true;

            async Task SendAsync(byte[] head, byte[] data)
            {
                await to.WriteAsync(head, cancel).ConfigureAwait(false);
                await to.WriteAsync(data.AsMemory(0, (int)SplitFrame.Read(head).Bytes), cancel).ConfigureAwait(false);
            }
        }
        finally
        {
            try
            {
                await sending.ConfigureAwait(false);
            }
            catch (Exception)
            {
                // The peer went; what is thrown already says so.
            }
            if (seq is not null)
            {
                try
                {
                    await WithKeptAsync(() => Device(() =>
                    {
                        _engine.Release(seq);
                        return 0;
                    }), CancellationToken.None).ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    // The model is closing: its engine frees everything.
                }
            }
            Volatile.Write(ref _helping, 0);
        }
    }
}
