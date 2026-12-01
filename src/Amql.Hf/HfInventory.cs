using Amql.Safetensors;

namespace Amql.Hf;

/// <summary>
/// G0 inventory: a model directory's safetensors shards, answering "which
/// tensors exist, with what facts, and where are the bytes". Header-only
/// lookups stay cheap; payloads are read on demand (the encoder copies
/// them verbatim — no widening at this layer).
/// </summary>
public sealed class HfInventory : IDisposable
{
    private readonly ModelDirectory _model;

    // The name the importer reads → the name in the checkpoint, for a
    // checkpoint whose spellings an architecture definition maps.
    private readonly Dictionary<string, string> _renames;
    private readonly Dictionary<string, string> _shown;

    private HfInventory(string modelDir, ModelDirectory model, IReadOnlyDictionary<string, string>? renames = null)
    {
        Root = modelDir;
        _model = model;
        _renames = new Dictionary<string, string>(StringComparer.Ordinal);
        _shown = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var (read, actual) in renames ?? new Dictionary<string, string>())
        {
            if (!model.TryGet(actual, out _, out _))
            {
                throw new ModelConfigException($"the architecture definition names tensor '{actual}', which the checkpoint does not have");
            }
            _renames[read] = actual;
            _shown[actual] = read;
        }
        foreach (var read in _renames.Keys)
        {
            if (!_shown.ContainsKey(read) && model.TryGet(read, out _, out _))
            {
                throw new ModelConfigException($"the architecture definition would read '{_renames[read]}' as '{read}', a name another tensor already has");
            }
        }
    }

    /// <summary>The checkpoint's own tensor names, whatever a definition reads them as.</summary>
    public IEnumerable<string> CheckpointNames => _model.TensorNames;

    /// <summary>The same checkpoint read under other names: <paramref name="renames"/> maps the name read → the name stored.</summary>
    public static HfInventory Open(string modelDir, IReadOnlyDictionary<string, string> renames)
    {
        if (ModelDirectory.DiscoverShards(modelDir).Count == 0)
        {
            throw new ModelConfigException($"model directory '{modelDir}' contains no *.safetensors shards");
        }
        return new HfInventory(modelDir, ModelDirectory.Open(modelDir), renames);
    }

    private string Actual(string name) => _renames.TryGetValue(name, out var actual) ? actual : _shown.ContainsKey(name) ? string.Empty : name;

    public string Root { get; }

    public static HfInventory Open(string modelDir)
    {
        var shards = ModelDirectory.DiscoverShards(modelDir);
        if (shards.Count == 0)
        {
            throw new ModelConfigException(
                $"model directory '{modelDir}' contains no *.safetensors shards");
        }
        return new HfInventory(modelDir, ModelDirectory.Open(modelDir));
    }

    public IEnumerable<string> TensorNames => _shown.Count == 0
        ? _model.TensorNames
        : _model.TensorNames.Select(n => _shown.TryGetValue(n, out var read) ? read : n);

    public bool TryGet(string fullName, out TensorInfo info)
    {
        if (_model.TryGet(Actual(fullName), out _, out info))
        {
            return true;
        }
        info = null!;
        return false;
    }

    public TensorInfo Get(string fullName) => _model.Get(Actual(fullName)).Info;

    /// <summary>Raw payload bytes — read verbatim from the mapping.</summary>
    public byte[] ReadBytes(string fullName) => _model.ReadRawBytes(Actual(fullName));

    /// <summary>A sub-range of a tensor's payload.</summary>
    public byte[] ReadBytes(string fullName, long offset, int count) => _model.ReadBytes(Actual(fullName), offset, count);

    /// <summary>Maximum payload actually buffered as one array. Tensors
    /// larger than this are handed to the encoder as chunks, because a
    /// single byte[] cannot exceed the 2 GiB ceiling (Qwen3.8-27B's
    /// 2.5 GiB embedding).</summary>
    public const long MaxBufferedPayloadBytes = 1L << 30; // 1 GiB

    /// <summary>Reads a tensor's raw payload as chunked buffers (each up to
    /// <paramref name="chunkBytes"/> long), concatenated in order.</summary>
    public IReadOnlyList<byte[]> ReadChunks(string fullName, int chunkBytes = 512 * 1024 * 1024)
    {
        var info = Get(fullName);
        var chunks = new List<byte[]>();
        long remaining = info.DataLength;
        for (long done = 0; done < info.DataLength; done += chunkBytes)
        {
            int count = (int)Math.Min(chunkBytes, remaining);
            chunks.Add(_model.ReadBytes(Actual(fullName), done, count));
            remaining -= count;
        }
        return chunks;
    }

    /// <summary>Number of tensors whose name starts with the prefix.</summary>
    public int CountUnder(string prefix) => TensorNames.Count(n => n.StartsWith(prefix, StringComparison.Ordinal));

    /// <summary>Total payload bytes of tensors under the prefix.</summary>
    public long BytesUnder(string prefix)
    {
        long total = 0;
        foreach (var name in TensorNames)
        {
            if (name.StartsWith(prefix, StringComparison.Ordinal) && TryGet(name, out var info))
            {
                total += info.DataLength;
            }
        }
        return total;
    }

    public void Dispose() => _model.Dispose();
}