using System.IO;
using System.Security.Cryptography;

namespace Amql.Gui.Services;

/// <summary>A server a container is sent to.</summary>
public sealed record TransferTarget(string Label, ServerClient Client);

/// <summary>How a send stands: <paramref name="Phase"/> is "hashing" (reading what a server already held, to finish
/// a file's hash), "sending", "checking" (the server reads every byte back), "done" or "failed".</summary>
public sealed record TransferProgress(string? Target, string Phase, long Done, long Total, string? File);

/// <summary>What became of a send to one server: the container as the server's store now holds it, or the reason.</summary>
public sealed record TransferOutcome(string Target, bool Ok, string Message, StoredContainer? Stored);

/// <summary>One file of a container: its path in the container ('/'-separated), size and place on this disk.</summary>
public sealed record ContainerFile(string Path, long Bytes, string FullPath);

/// <summary>
/// Sends a container folder from this machine to remote servers' model stores (docs/server.md, "The model store"):
/// each server gets the manifest, the files in pieces of
/// <see cref="PieceBytes"/> (a piece that fails is sent again from where the server says the file stopped, so a
/// dropped connection or a send stopped and started again resumes rather than restarting), and a commit that the
/// server checks against each file's SHA-256 before the container appears in its store. The hashes are taken from the
/// bytes as they are read to be sent, so a file is read once, not once to hash and again to send; a
/// <see cref="TransferHashes"/> shared between servers keeps them, so a later server's send reads nothing extra. Servers are sent to one after the
/// other: they share this machine's uplink. A container's <c>kv-cache</c> folder (a server's saved prompt state, not
/// the model) is left out. No UI: both front ends and the tests use it.
/// </summary>
public static class ContainerTransfer
{
    /// <summary>How much one request carries (tests make it small to cover pieces and resumes).</summary>
    public static long PieceBytes { get; set; } = 64L << 20;

    /// <summary>The largest piece a fast link grows to: a piece that took under two seconds doubles the next, up to
    /// this, so a 10 Gb/s link is not held to one 64 MiB request at a time. Smaller pieces (tests) stay as set.</summary>
    public static long MaxPieceBytes { get; set; } = 1L << 30;

    private const int ReadBlock = 8 << 20;

    /// <summary>Folders at a container's top level that are a server's working state, not the model.</summary>
    public static readonly IReadOnlySet<string> SkippedFolders = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { "kv-cache" };

    private static readonly TimeSpan[] RetryDelays = [TimeSpan.FromSeconds(1), TimeSpan.FromSeconds(3), TimeSpan.FromSeconds(10), TimeSpan.FromSeconds(30)];

    /// <summary>The <c>PUT /v1/models/{id}</c> body for a container that has arrived at <paramref name="remotePath"/>: the
    /// local model's settings (format, context, sampling defaults) when it has any, with the remote path; its adapters
    /// are folders on this machine and are left out.</summary>
    public static System.Text.Json.Nodes.JsonObject RemoteEntry(System.Text.Json.Nodes.JsonObject? local, string remotePath, bool load)
    {
        var entry = local is null ? new System.Text.Json.Nodes.JsonObject() : (System.Text.Json.Nodes.JsonObject)local.DeepClone();
        entry.Remove("id");
        entry.Remove("adapters");
        entry["path"] = remotePath;
        entry["load"] = load;
        return entry;
    }

    /// <summary>The files to send, in a stable order.</summary>
    public static IReadOnlyList<ContainerFile> Files(string dir)
    {
        string root = Path.GetFullPath(dir);
        if (!File.Exists(Path.Combine(root, "index.json")))
        {
            throw new InvalidOperationException($"{dir} is not a container (it has no index.json)");
        }
        var files = new List<ContainerFile>();
        foreach (var f in new DirectoryInfo(root).EnumerateFiles("*", SearchOption.AllDirectories))
        {
            string relative = Path.GetRelativePath(root, f.FullName).Replace('\\', '/');
            string top = relative.Split('/')[0];
            if (relative.Contains('/') && SkippedFolders.Contains(top))
            {
                continue;
            }
            files.Add(new ContainerFile(relative, f.Length, f.FullName));
        }
        return files.OrderBy(f => f.Path, StringComparer.Ordinal).ToList();
    }

    /// <summary>A name for the container in a store: its folder's name, cut to the characters a store accepts.</summary>
    public static string StoreName(string dir)
    {
        string name = new(Path.GetFileName(Path.GetFullPath(dir).TrimEnd('\\', '/'))
            .Select(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-' or '+' ? c : '-').ToArray());
        name = name.TrimStart('.');
        return name.Length == 0 ? "model" : name.Length > 128 ? name[..128] : name;
    }

    /// <summary>The store's rule for a name, or null when <paramref name="name"/> keeps it.</summary>
    public static string? ValidateName(string name) =>
        name.Length is 0 or > 128 || name[0] == '.' || !name.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-' or '+')
            ? "Use one folder name of letters, digits, '.', '_', '-' and '+', not starting with '.'"
            : null;

    /// <summary>Sends the container to one server's store as <paramref name="name"/>. Never throws for what the server or
    /// the network says (the outcome carries it); cancelling throws, and leaves what arrived for a later send to resume.</summary>
    public static async Task<TransferOutcome> SendAsync(IReadOnlyList<ContainerFile> files, TransferHashes hashes, string name,
        TransferTarget target, bool replace, IProgress<TransferProgress>? progress, CancellationToken cancel)
    {
        long total = files.Sum(f => f.Bytes);
        // A file the server finds damaged is discarded there; the upload then runs again for it.
        for (int attempt = 0; attempt < 2; attempt++)
        {
            var begun = await WithRetries(() => target.Client.BeginUploadAsync(name, files.Select(f => (f.Path, f.Bytes)), replace, cancel), cancel);
            if (!begun.Ok)
            {
                return Failed(target, total, progress, begun.Code == "container_exists"
                    ? $"{target.Label} already holds a container named '{name}': tick Replace to overwrite it"
                    : begun.RouteMissing ? $"{target.Label} has no model store routes: update its amql-server"
                    : begun.Code == "no_model_store" ? $"{target.Label} has no model store: start its server with --model-store <folder>"
                    : $"{target.Label}: {begun.Error}");
            }
            long pieceBytes = PieceBytes;
            var received = begun.Value!.Files.ToDictionary(f => f.Path, f => f.Received, StringComparer.Ordinal);
            long done = received.Values.Sum();
            progress?.Report(new TransferProgress(target.Label, "sending", done, total, null));
            foreach (var f in files)
            {
                long offset = received.GetValueOrDefault(f.Path);
                var hash = hashes.For(f);
                if (offset == f.Bytes && f.Bytes > 0)
                {
                    await hash.FinishAsync(f, target.Label, progress, total, done, cancel);   // held already: read it once, to hash
                    continue;
                }
                await hash.CatchUpAsync(f, offset, target.Label, progress, total, done, cancel);
                do
                {
                    long length = Math.Min(pieceBytes, f.Bytes - offset);
                    long pieceStarted = System.Diagnostics.Stopwatch.GetTimestamp();
                    long start = offset;
                    long sentBefore = done;
                    var put = await WithRetries(async () =>
                    {
                        await using var file = new FileStream(f.FullPath, FileMode.Open, FileAccess.Read, FileShare.Read, ReadBlock, useAsync: true);
                        file.Position = start;
                        var piece = new PieceStream(file, start, length, hash, sent =>
                            progress?.Report(new TransferProgress(target.Label, "sending", sentBefore + sent, total, f.Path)));
                        return await target.Client.PutPieceAsync(name, f.Path, start, piece, length, cancel);
                    }, cancel, async () =>
                    {
                        // Before trying a piece again, ask where the file stopped: the piece may have partly arrived.
                        var state = await target.Client.BeginUploadAsync(name, files.Select(x => (x.Path, x.Bytes)), replace, cancel);
                        if (state.Ok && state.Value!.Files.FirstOrDefault(x => x.Path == f.Path) is { } now)
                        {
                            done += now.Received - start;
                            start = now.Received;
                            length = Math.Min(pieceBytes, f.Bytes - start);
                            sentBefore = done;
                        }
                    });
                    if (!put.Ok)
                    {
                        return Failed(target, total, progress, $"{target.Label}: {f.Path} could not be sent: {put.Error}");
                    }
                    done += put.Value - start;
                    offset = put.Value;
                    if (pieceBytes >= 64L << 20 && length == pieceBytes &&
                        System.Diagnostics.Stopwatch.GetElapsedTime(pieceStarted) < TimeSpan.FromSeconds(2))
                    {
                        pieceBytes = Math.Min(pieceBytes * 2, Math.Max(MaxPieceBytes, PieceBytes));
                    }
                }
                while (offset < f.Bytes);
                await hash.FinishAsync(f, target.Label, progress, total, done, cancel);
            }

            progress?.Report(new TransferProgress(target.Label, "checking", total, total, null));
            var commit = await target.Client.CommitUploadAsync(name, files.Select(f => (f.Path, hashes.For(f).Hex!)), replace, cancel);
            if (commit.Ok)
            {
                progress?.Report(new TransferProgress(target.Label, "done", total, total, null));
                return new TransferOutcome(target.Label, true, $"{target.Label}: received as {commit.Value!.Path}", commit.Value);
            }
            if (commit.Code != "upload_corrupt" || attempt == 1)
            {
                return Failed(target, total, progress, $"{target.Label}: {commit.Error}");
            }
            hashes.Forget();   // read again with the files sent again: a file that changed here shows as changed
        }
        return Failed(target, total, progress, $"{target.Label}: the container kept arriving damaged");
    }

    private static TransferOutcome Failed(TransferTarget target, long total, IProgress<TransferProgress>? progress, string message)
    {
        progress?.Report(new TransferProgress(target.Label, "failed", 0, total, null));
        return new TransferOutcome(target.Label, false, message, null);
    }

    /// <summary>Tries again when the server did not answer (status 0) or answered 5xx; a refusal is final.</summary>
    private static async Task<ApiResult<T>> WithRetries<T>(Func<Task<ApiResult<T>>> call, CancellationToken cancel, Func<Task>? beforeRetry = null)
    {
        for (int i = 0; ; i++)
        {
            ApiResult<T> r;
            try
            {
                r = await call();
            }
            catch (IOException e)
            {
                // This machine's file could not be read: not something a retry mends.
                return new ApiResult<T>(default, 0, $"reading the file here: {e.Message}", "local_read", false);
            }
            if (r.Ok || i >= RetryDelays.Length || r.Code == "local_read" || (r.Status is > 0 and < 500))
            {
                return r;
            }
            await Task.Delay(RetryDelays[i], cancel);
            if (beforeRetry is not null)
            {
                await beforeRetry();
            }
        }
    }

    /// <summary>A piece of a file: at most <c>length</c> bytes from <c>start</c> (where the file stands), reporting what
    /// has been read and passing each byte to the file's hash. It does not close the file, which the caller owns.</summary>
    private sealed class PieceStream(Stream inner, long start, long length, FileHash hash, Action<long> read) : Stream
    {
        private long _position;
        private long _reported;

        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => length;
        public override long Position { get => _position; set => throw new NotSupportedException(); }

        public override int Read(byte[] buffer, int offset, int count) => ReadAsync(buffer.AsMemory(offset, count)).AsTask().GetAwaiter().GetResult();

        public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            int want = (int)Math.Min(buffer.Length, length - _position);
            if (want <= 0)
            {
                return 0;
            }
            int n = await inner.ReadAsync(buffer[..want], cancellationToken);
            hash.Saw(start + _position, buffer.Span[..n]);
            _position += n;
            if (_position - _reported >= 4L << 20 || _position == length)
            {
                _reported = _position;
                read(_position);
            }
            return n;
        }

        public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken) =>
            ReadAsync(buffer.AsMemory(offset, count), cancellationToken).AsTask();

        public override void Flush() { }
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }
}

/// <summary>Each file's SHA-256 as a send reads it: shared between the servers of one send, so the file is read for
/// its hash only once in all (with the first server's pieces).</summary>
public sealed class TransferHashes
{
    private readonly Dictionary<string, FileHash> _files = new(StringComparer.Ordinal);

    internal FileHash For(ContainerFile f)
    {
        lock (_files)
        {
            if (!_files.TryGetValue(f.Path, out var h))
            {
                _files[f.Path] = h = new FileHash();
            }
            return h;
        }
    }

    /// <summary>Drops every hash, to be read again from the bytes sent next.</summary>
    internal void Forget()
    {
        lock (_files)
        {
            foreach (var h in _files.Values)
            {
                h.Dispose();
            }
            _files.Clear();
        }
    }
}

/// <summary>One file's hash as it is read: bytes are added once, in order (a piece read again after a failure adds
/// only what lies past what the hash holds).</summary>
internal sealed class FileHash : IDisposable
{
    private IncrementalHash? _hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    private long _hashed;

    /// <summary>The finished hash in lower-case hex, once the whole file has been read.</summary>
    public string? Hex { get; private set; }

    /// <summary>Bytes read from <paramref name="at"/> on.</summary>
    public void Saw(long at, ReadOnlySpan<byte> bytes)
    {
        if (Hex is not null || _hash is null)
        {
            return;
        }
        long end = at + bytes.Length;
        if (at > _hashed || end <= _hashed)
        {
            return;   // a gap is caught up before sending (CatchUpAsync); bytes already in the hash add nothing
        }
        _hash.AppendData(bytes[(int)(_hashed - at)..]);
        _hashed = end;
    }

    /// <summary>Reads what lies between the hash and <paramref name="offset"/> (a server that already held the start
    /// of the file), so the bytes sent from there on continue it.</summary>
    public Task CatchUpAsync(ContainerFile f, long offset, string label, IProgress<TransferProgress>? progress, long total, long done,
        CancellationToken cancel) =>
        Hex is not null || offset <= _hashed ? Task.CompletedTask : ReadAsync(f, offset, label, progress, total, done, cancel);

    /// <summary>Reads whatever of the file the hash has not seen, then finishes it.</summary>
    public async Task FinishAsync(ContainerFile f, string label, IProgress<TransferProgress>? progress, long total, long done,
        CancellationToken cancel)
    {
        if (Hex is not null)
        {
            return;
        }
        if (_hashed < f.Bytes)
        {
            await ReadAsync(f, f.Bytes, label, progress, total, done, cancel);
        }
        Hex = Convert.ToHexStringLower(_hash!.GetHashAndReset());
        _hash.Dispose();
        _hash = null;
    }

    private async Task ReadAsync(ContainerFile f, long to, string label, IProgress<TransferProgress>? progress, long total, long done,
        CancellationToken cancel)
    {
        var buffer = new byte[4 << 20];
        await using var stream = new FileStream(f.FullPath, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, useAsync: true);
        stream.Position = _hashed;
        long reported = _hashed;
        while (_hashed < to)
        {
            int read = await stream.ReadAsync(buffer.AsMemory(0, (int)Math.Min(buffer.Length, to - _hashed)), cancel);
            if (read == 0)
            {
                throw new IOException($"{f.Path} is shorter here than when the send began");
            }
            Saw(_hashed, buffer.AsSpan(0, read));
            if (_hashed - reported >= 64L << 20 || _hashed == to)
            {
                reported = _hashed;
                progress?.Report(new TransferProgress(label, "hashing", done, total, f.Path));
            }
        }
    }

    public void Dispose()
    {
        _hash?.Dispose();
        _hash = null;
    }
}
