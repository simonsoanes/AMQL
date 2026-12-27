using Amql.Inference;

namespace Amql.Server;

// ── Frequent prefixes on disk (docs/server.md, "Frequent prefixes on disk") ─────────────────────
//
// A prompt's system block (everything before its first user turn: the system prompt and the tools) is
// counted each time it arrives. Once the same block has been seen PrefixDisk.Threshold times, the next
// prompt that reads through it (or rewinds to a mark right there) saves the engine state at its end
// (GpuEngine.SaveMark) and the store writes it in the background. A later prompt with that block, when no
// kept sequence covers it (after a restart, a reload, or eviction), has the state read on its own thread
// and restored (GpuEngine.RestoreMark) instead of prefilling the block.

public sealed partial class ModelHost
{
    // Keep the base model's existing disk format and location. Trained
    // generations have separate indexes, files and background writers.
    private string? CacheNamespace => _trained is null ? null : Fingerprint;
    private static string GenerationFolder(string dir, string? generation) => generation is null
        ? dir : System.IO.Path.Combine(dir, "generations", generation);

    private static KvPageStore? OpenGenerationPages(string path, BatchScheduler batch, KvPaging paging,
        string loraKey, string? generation, Action<string> log) =>
        paging.DiskDir is { } dir
            ? new KvPageStore(GenerationFolder(dir, generation),
                KvPageStore.Fingerprint(path, batch.MarkGeometry + loraKey + generation),
                paging.DiskBudget, paging.ExpireSeconds, log)
            : null;

    private void ReopenGenerationCaches(BatchScheduler batch)
    {
        void Log(string message) => ServerApp.Log($"{Id}: {message}");
        batch.SwitchPromptStores(() =>
        {
            try
            {
                var paging = KvPaging.For(Id, _weightPath, KvDir);
                string loras = LoraKey(LoraSpecs);
                string? generation = CacheNamespace;
                batch.Configure(paging, OpenGenerationPages(_weightPath, batch, paging, loras, generation, Log), Log);
                OpenPrefixStore(Id, _weightPath, batch, AdapterDirs, paging, loras, Distributed, Log, generation);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException)
            {
                Log($"could not reopen prompt caches: {ex.Message}");
            }
        });
    }

    /// <summary>Opens a batching model's frequent-prefix store, when the server has a folder for it; the
    /// load note to show, or null. Never inside the container, never for a distributed model.</summary>
    private static string? OpenPrefixStore(string id, string path, BatchScheduler batch, IReadOnlyList<string>? adapters, KvPaging paging,
        string loraKey, bool distributed, Action<string> log, string? generation)
    {
        var settings = PrefixDisk.Defaults;
        if (settings.FolderFor(id) is not { } dir)
        {
            return null;
        }
        if (distributed)
        {
            return "frequent prefixes are not stored on disk for a distributed model";
        }
        string container = System.IO.Path.GetFullPath(path).TrimEnd('/', '\\') + System.IO.Path.DirectorySeparatorChar;
        if ((dir + System.IO.Path.DirectorySeparatorChar).StartsWith(container, StringComparison.OrdinalIgnoreCase))
        {
            return $"frequent prefixes are not stored: {dir} is inside the container";
        }
        try
        {
            dir = GenerationFolder(dir, generation);
            string key = PrefixStore.KeyOf(KvPageStore.Fingerprint(path, batch.MarkGeometry + loraKey + generation),
                (adapters ?? []).Select(a => System.IO.Path.GetFileName(System.IO.Path.GetFullPath(a).TrimEnd('/', '\\'))),
                paging.ExactF16, paging.ExactPrefix);
            var store = new PrefixStore(dir, key, settings, log);
            if (!batch.UsePrefixes(store))
            {
                store.Dispose();
                return "frequent prefixes are not stored on disk for a distributed model";
            }
            return $"frequent system prompts kept on disk in {dir} (after {settings.Threshold} sightings, from {settings.MinTokens} tokens; " +
                $"up to {settings.MaxCount} of them, {settings.BudgetBytes / (1024.0 * 1024 * 1024):F1} GiB)";
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return $"frequent prefixes are not stored: {e.Message}";
        }
    }
}

internal sealed partial class BatchScheduler
{
    /// <summary>What a reply's prompt means to the prefix store: its system block's end and name, whether
    /// the state there is wanted, and the stored state read for it.</summary>
    internal sealed class PrefixPlan
    {
        public required string Hash;
        public required int Boundary;
        public bool Capture;
        public ChunkedBuffer? State;
    }

    private sealed partial class Job
    {
        public PrefixPlan? Prefix;
    }

    private readonly record struct KeptView(int[] Held, int MarkedAt, bool Extended, long Bytes, DateTime UsedAt,
        long Fixed, int Layout, string? Session, bool Passed);

    private PrefixStore? _prefixes;
    private volatile KeptView[] _keptView = [];

    /// <summary>Tokens restored from the prefix store, prefixes saved to it, and the time spent saving them.</summary>
    public long PrefixRestoredTokens, PrefixSaved;
    public double PrefixSaveMs;

    /// <summary>The frequent-prefix store, when the model has one.</summary>
    public PrefixStore? Prefixes => _prefixes;

    /// <summary>Gives the scheduler its frequent-prefix store (false: not on a distributed engine). Before the first request.</summary>
    public bool UsePrefixes(PrefixStore store)
    {
        if (_engine.IsDistributed || !_engine.SavesMarks)
        {
            return false;
        }
        _prefixes = store;
        return true;
    }

    /// <summary>On the request's thread: counts the prompt's system block and, when it is stored and
    /// nothing kept in memory or paged out covers it, reads its state (so the batch keeps stepping meanwhile).</summary>
    private void PrefixArrived(Job job)
    {
        // A stored system block is the weights' state alone: a reply that runs a LoRA beside them neither
        // counts, reads nor saves one.
        if (_prefixes is not { } store || !PrefixReuse || job.Run.Lora is not null)
        {
            return;
        }
        var prompt = job.Run.Prompt;
        int boundary = PrefixBoundary.At(prompt, _turnStart, _userRole);
        if (boundary < Math.Max(1, store.Settings.MinTokens) || boundary >= prompt.Length)
        {
            return;
        }
        if (job.Run.Images.Any(i => i.Start < boundary) || job.Run.Audio.Any(a => a.Start < boundary))
        {
            return;   // an image or a clip in the system block: its state is not kept
        }
        string hash = store.HashOf(prompt.AsSpan(0, boundary));
        store.Sight(hash);
        var plan = new PrefixPlan { Hash = hash, Boundary = boundary };
        if (store.Has(hash))
        {
            bool extended = _engine.Extends((long)prompt.Length + Math.Min(job.Run.Budget, 16384));
            if ((job.Paged?.Mark ?? 0) < boundary && !KeptCovers(prompt, boundary, extended))
            {
                plan.State = store.Read(hash, prompt.AsSpan(0, boundary));
            }
        }
        else
        {
            plan.Capture = store.Wants(hash);
        }
        job.Prefix = plan;
    }

    /// <summary>Whether a sequence kept in GPU memory would be rewound past <paramref name="boundary"/> for the
    /// prompt (as <see cref="Reusable"/> picks one), from the view the batch thread last published.</summary>
    private bool KeptCovers(int[] prompt, int boundary, bool extended)
    {
        foreach (var k in _keptView)
        {
            if (k.MarkedAt >= boundary && k.MarkedAt < prompt.Length && k.Extended == extended && k.Held.Length >= k.MarkedAt &&
                k.Held.AsSpan(0, k.MarkedAt).SequenceEqual(prompt.AsSpan(0, k.MarkedAt)))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>On the batch thread, whenever the kept sequences change: what they hold, for <see cref="KeptCovers"/>
    /// and the peers (<see cref="Offer"/>).</summary>
    private void PublishKept()
    {
        CountKept();
        if (_prefixes is null && _peers is null)
        {
            return;
        }
        _keptView = _free.Where(s => _held.ContainsKey(s) && GpuEngine.LoraOf(s) is null)
            .SelectMany(s => new[] { s.EarlierMarkedAt, s.MarkedAt }.Where(at => at > 0).Select(at => new KeptView(_held[s], at, s.Extended,
                _peers is null ? 0 : _engine.MarkBytes(s, earlier: at != s.MarkedAt), _usedAt.GetValueOrDefault(s),
                _peers is null ? 0 : _engine.MarkFixedBytes(s, earlier: at != s.MarkedAt), GpuEngine.LayoutOf(s), TagOf(s).Session, TagOf(s).Passed))).ToArray();
    }

    /// <summary>On the batch thread, in Prepare: a new sequence from the stored state read for the reply, when
    /// no kept sequence goes as far; null otherwise (the state is dropped, and deleted if the engine refused it).</summary>
    private GpuSequence? RestorePrefix(Job job, int[] prompt, long plannedLength, int keptAt)
    {
        if (job.Prefix is not { State: { } state } p)
        {
            return null;
        }
        p.State = null;
        if (keptAt >= p.Boundary)
        {
            return null;
        }
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        GpuSequence restored;
        try
        {
            restored = _engine.RestoreMark(state, ExactFor(prompt));
        }
        catch (Exception e) when (e is InvalidDataException or EndOfStreamException)
        {
            _log?.Invoke($"prefix: the stored state for {p.Hash} was refused ({e.Message}); deleted, prefilling");
            _prefixes?.Forget(p.Hash);
            return null;
        }
        catch (InvalidOperationException e)
        {
            _log?.Invoke($"prefix: the stored state for {p.Hash} could not be restored now ({e.Message}); prefilling");
            return null;
        }
        if (restored.MarkedAt != p.Boundary)
        {
            _engine.Release(restored);
            _log?.Invoke($"prefix: the stored state for {p.Hash} was saved at {restored.MarkedAt}, not {p.Boundary}; deleted");
            _prefixes?.Forget(p.Hash);
            return null;
        }
        if (restored.Extended != _engine.Extends(plannedLength))
        {
            _engine.Release(restored);   // stored under the other rotary tables: fine for other prompts
            return null;
        }
        PrefixRestoredTokens += p.Boundary;
        _log?.Invoke($"prefix: restored {p.Boundary} tokens of a stored system block in " +
            $"{System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds:F0} ms");
        return restored;
    }

    /// <summary>In Admit, before the prompt is read to its mark: when the system block's state is wanted
    /// and lies before the mark, reads to it, marks it and saves it (or saves the mark the kept sequence was
    /// rewound to, when that is it).</summary>
    private void CaptureBefore(Admission a, List<Job> active)
    {
        if (a.Job.Prefix is not { Capture: true } p)
        {
            return;
        }
        var seq = a.Job.Seq!;
        int b = p.Boundary;
        if (a.Reused == b && seq.MarkedAt == b)
        {
            Capture(p, seq, a.Prompt);
        }
        else if (a.Reused < b && b < a.Mark)
        {
            Read(a.Job, seq, a.Prompt, b, active);
            Device(() =>
            {
                _engine.Mark(seq);
                return 0;
            });
            Capture(p, seq, a.Prompt);
        }
    }

    /// <summary>In Admit, after the prompt's own mark: when that mark is the system block's end.</summary>
    private void CaptureAt(Admission a)
    {
        if (a.Job.Prefix is { Capture: true } p && a.Job.Seq is { } seq && seq.MarkedAt == p.Boundary && seq.Position == p.Boundary)
        {
            Capture(p, seq, a.Prompt);
        }
    }

    private void Capture(PrefixPlan p, GpuSequence seq, int[] prompt)
    {
        p.Capture = false;
        if (_prefixes is not { } store || GpuEngine.LoraOf(seq) is not null)
        {
            return;
        }
        try
        {
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            var state = new ChunkedBuffer();
            Device(() =>
            {
                _engine.SaveMark(seq, state);
                return 0;
            });
            state.Position = 0;
            double ms = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            if (store.Put(p.Hash, prompt[..p.Boundary], state))
            {
                PrefixSaved++;
                PrefixSaveMs += ms;
                _log?.Invoke($"prefix: saved a system block of {p.Boundary} tokens ({state.Length / (1024.0 * 1024):F0} MiB) in {ms:F0} ms; writing it");
            }
        }
        catch (Exception e) when (e is InvalidOperationException or IOException)
        {
            _log?.Invoke($"prefix: could not save a system block: {e.Message}");
        }
    }
}
