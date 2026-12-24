using System.Diagnostics;
using System.Text.Json;
using System.Threading.Channels;

namespace Amql.Train;

public sealed partial class Trainer
{
    /// <summary>The size of a snapshot chunk, and of the blocks compared with an expired checkpoint's.</summary>
    internal int ChunkBytes { get; set; } = 1 << 20;
    private sealed record Chunk(string File, byte[] Data, int Count);
    private sealed record Saved(int Step, string Path, double Seconds, long Reused);
    private Task<Saved>? _pendingSave;
    private string? _recycle;
    private readonly HashSet<string> _writtenHere = new(StringComparer.Ordinal);
    /// <summary>MiB of snapshot chunks a checkpoint may queue for its writer (64 unless <c>AMQL_CHECKPOINT_ASYNC_MB</c>
    /// says otherwise); 0 writes on the training thread.</summary>
    internal int CheckpointQueueMiB { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("AMQL_CHECKPOINT_ASYNC_MB"), out int cap) ? Math.Clamp(cap, 0, 1024) : 64;
    private int _queueMiB => CheckpointQueueMiB;

    private void FinishCheckpoint()
    {
        if (_pendingSave is not { } pending) return;
        _pendingSave = null;
        var saved = pending.GetAwaiter().GetResult();
        _log("checkpoint", new { step = saved.Step, path = saved.Path, seconds = saved.Seconds, reusedBytes = saved.Reused });
    }

    // Only the training thread touches live tensors and state. One bounded pipe
    // overlaps serialization with disk I/O, including the flush after the step.
    private bool QueueCheckpoint()
    {
        if (_queueMiB == 0 || _model.Stream is not null || _model.Cluster is not null || DataParallel is not null)
            return false;
        FinishCheckpoint();
        var clock = Stopwatch.StartNew();
        int step = State.Step;
        string root = Path.Combine(_outDir, CheckpointDir), name = $"step-{step:D7}";
        string final = Path.Combine(root, name), partial = final + ".partial";
        if (Directory.Exists(final)) return false;
        if (_recycle is null)
        {
            // A run that was killed never removed its scratch files: one run trains a folder at a time, so they go.
            if (Directory.Exists(root))
            {
                foreach (string stale in Directory.GetDirectories(root, ".reuse-*.partial")) Durable.DeleteDirectory(stale);
            }
            _recycle = Path.Combine(root, $".reuse-{Guid.NewGuid():N}.partial");
        }
        if (Directory.Exists(partial)) Durable.DeleteDirectory(partial);
        Directory.CreateDirectory(partial);
        string state = JsonSerializer.Serialize(State, Json);
        var queue = Channel.CreateBounded<Chunk>(new BoundedChannelOptions(_queueMiB)
        {
            SingleReader = true, SingleWriter = false, FullMode = BoundedChannelFullMode.Wait,
        });
        // Keep buffers local to this save, avoiding a large-object allocation per MiB.
        var buffers = new System.Collections.Concurrent.ConcurrentQueue<byte[]>();
        int chunk = ChunkBytes;
        byte[] TakeBuffer() => buffers.TryDequeue(out var bytes) ? bytes : new byte[chunk];
        _pendingSave = Task.Run(async () =>
        {
            try
            {
                long reused = await WriteSnapshot(queue.Reader, partial, buffers, chunk).ConfigureAwait(false);
                File.WriteAllText(Path.Combine(partial, StateFile), state);
                Durable.MoveDirectory(partial, final);
                string temp = Path.Combine(_outDir, LatestFile + ".tmp");
                File.WriteAllText(temp, JsonSerializer.Serialize(new { checkpoint = Path.Combine(CheckpointDir, name), step }, Json));
                Durable.MoveFile(temp, Path.Combine(_outDir, LatestFile));
                _writtenHere.Add(final);
                Prune(root, name);
                return new Saved(step, final, clock.Elapsed.TotalSeconds, reused);
            }
            catch (Exception error)
            {
                // Release a producer blocked behind a full queue on disk failure.
                queue.Writer.TryComplete(error);
                throw;
            }
        });

        void Snapshot(string file, IReadOnlyList<TensorFileWriter.Entry> entries, IReadOnlyDictionary<string, string>? metadata)
        {
            byte[] buffer = TakeBuffer();
            int used = 0;
            void Send()
            {
                queue.Writer.WriteAsync(new Chunk(file, buffer, used)).AsTask().GetAwaiter().GetResult();
                buffer = TakeBuffer();
                used = 0;
            }
            TensorFileWriter.Emit(entries, metadata, bytes =>
            {
                while (!bytes.IsEmpty)
                {
                    int take = Math.Min(chunk - used, bytes.Length);
                    bytes[..take].CopyTo(buffer.AsSpan(used));
                    used += take;
                    bytes = bytes[take..];
                    if (used == chunk) Send();
                }
            });
            if (used > 0) Send();
        }

        try
        {
            var trainable = _model.Parameters.Trainable.ToList();
            Snapshot(WeightsFile, WeightEntries(trainable), WeightsMetadata());
            if (O.Optimizer == Optimizer.AdamW)
                Snapshot(OptimizerFile, AdamWEntries(trainable), AdamWMetadata());
            else if (OptimizerEntries(O.Optimizer, trainable) is { } optimizer)
                Snapshot(OptimizerFile, optimizer.Entries, optimizer.Metadata);
            queue.Writer.TryComplete();
            _lastSave = DateTime.UtcNow;
            return true;
        }
        catch (Exception error)
        {
            // A failed producer must never publish the prefix it already sent.
            bool aborted = queue.Writer.TryComplete(error);
            try { FinishCheckpoint(); }
            catch when (aborted) { }
            throw;
        }
    }

    // Recycle only files this run has already removed from retention. Never
    // modify a live checkpoint, and never introduce a dependency on an ancestor.
    private void RecycleCheckpoint(string dir)
    {
        Directory.CreateDirectory(_recycle!);
        foreach (string file in new[] { WeightsFile, OptimizerFile })
        {
            string path = Path.Combine(dir, file);
            if (File.Exists(path)) Durable.MoveFile(path, Path.Combine(_recycle!, file));
        }
    }

    private async Task<long> WriteSnapshot(ChannelReader<Chunk> reader, string partial,
        System.Collections.Concurrent.ConcurrentQueue<byte[]> buffers, int chunk)
    {
        string? current = null;
        FileStream? output = null;
        byte[] prior = new byte[chunk];
        long reused = 0, offset = 0;
        void FinishFile()
        {
            if (output is null) return;
            output.SetLength(offset);
            output.Flush(flushToDisk: true);
            output.Dispose();
            output = null;
        }
        try
        {
            await foreach (var block in reader.ReadAllAsync().ConfigureAwait(false))
            {
                if (current != block.File)
                {
                    FinishFile();
                    current = block.File;
                    offset = 0;
                    string old = Path.Combine(_recycle!, current), path = Path.Combine(partial, current);
                    if (File.Exists(old)) Durable.MoveFile(old, path);
                    output = new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None, 1);
                }
                var file = output!;
                if (offset + block.Count <= file.Length)
                {
                    file.ReadExactly(prior, 0, block.Count);
                    if (prior.AsSpan(0, block.Count).SequenceEqual(block.Data.AsSpan(0, block.Count)))
                    {
                        offset += block.Count;
                        reused += block.Count;
                        buffers.Enqueue(block.Data);
                        continue;
                    }
                    file.Position = offset;
                }
                file.Write(block.Data, 0, block.Count);
                offset += block.Count;
                buffers.Enqueue(block.Data);
            }
            FinishFile();
            return reused;
        }
        finally { output?.Dispose(); }
    }
}
