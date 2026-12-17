using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Merge;

/// <summary>
/// What a quantise run has finished, kept in <c>&lt;out&gt;/.quantise</c> so a stopped
/// run carries on where it stopped when it is run again into the same folder.
/// <para><c>run.json</c> holds the settings the run was started with: a rerun with
/// other settings is refused rather than mixed in. Each rounded weight is saved
/// on its own as it is made (<c>weights/</c>, one small segment each, written under
/// a temporary name and renamed), so a stop, a Ctrl+C or a killed process loses at
/// most the weight in hand. <c>segments.json</c> lists the output segments written
/// whole, with what the index records of them; a segment's saved weights are let go
/// once it is. The folder goes when the run finishes, after <c>index.json</c> is
/// written: an output with an <c>index.json</c> and no <c>.quantise</c> is finished.</para>
/// </summary>
internal sealed class QuantiseProgress
{
    public const string DirName = ".quantise";
    private const string RunFile = "run.json";
    private const string SegmentsFile = "segments.json";
    private const string WeightsDir = "weights";
    private const string ThinTag = "thin";

    private readonly string _dir;
    private readonly JsonObject _state;

    private QuantiseProgress(string dir, JsonObject state)
    {
        _dir = dir;
        _state = state;
        _state["segments"] ??= new JsonObject();
    }

    private JsonObject Segments => _state["segments"]!.AsObject();

    /// <summary>True when this run carries on from a stopped one.</summary>
    public bool Resumed { get; private init; }

    /// <summary>Calibration tokens, as the first run to load the calibrator counted them.</summary>
    public int? CalibrationTokens
    {
        get => _state["calibration_tokens"]?.GetValue<int>();
        set
        {
            _state["calibration_tokens"] = value;
            Save();
        }
    }

    /// <summary>The progress of a run into <paramref name="outDir"/>: a new one in an
    /// empty or missing folder, the stopped one there if it was started with
    /// <paramref name="run"/>'s settings. Anything else there is refused.</summary>
    public static QuantiseProgress Begin(string outDir, JsonObject run)
    {
        string dir = Path.Combine(outDir, DirName);
        string runPath = Path.Combine(dir, RunFile);
        if (File.Exists(runPath))
        {
            var was = JsonNode.Parse(File.ReadAllText(runPath)) as JsonObject
                ?? throw new MergeException($"'{runPath}' is not a quantise run");
            var differ = run.Select(p => p.Key).Union(was.Select(p => p.Key))
                .Where(k => !JsonNode.DeepEquals(run[k], was[k])).ToList();
            if (differ.Count > 0)
            {
                throw new MergeException($"'{outDir}' holds a stopped quantise started with other settings " +
                                         $"({string.Join(", ", differ)} differ): run it with those to carry on, or delete the folder to start again");
            }
            string segmentsPath = Path.Combine(dir, SegmentsFile);
            var state = File.Exists(segmentsPath) ? JsonNode.Parse(File.ReadAllText(segmentsPath))!.AsObject() : [];
            return new QuantiseProgress(dir, state) { Resumed = true };
        }
        if (Directory.Exists(outDir) && Directory.EnumerateFileSystemEntries(outDir).Any())
        {
            throw new MergeException(File.Exists(Path.Combine(outDir, "index.json"))
                ? $"quantise output '{outDir}' already holds a finished container"
                : $"quantise output '{outDir}' already exists and is not empty");
        }
        Directory.CreateDirectory(dir);
        WriteAtomically(runPath, run.ToJsonString());
        return new QuantiseProgress(dir, []);
    }

    /// <summary>Whether the run stopped in <paramref name="outDir"/> was started with <paramref name="run"/>'s settings.</summary>
    public static bool Same(string outDir, JsonObject run) =>
        JsonNode.DeepEquals(JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, DirName, RunFile))), run);

    /// <summary>Whether <paramref name="outDir"/> holds a run stopped part way.</summary>
    public static bool Stopped(string outDir) => File.Exists(Path.Combine(outDir, DirName, RunFile));

    /// <summary>The settings a run is identified by: the source's index, the format
    /// and how the weights are found. A run resumes only with the same ones.</summary>
    public static JsonObject Settings(string containerDir, QuantiseOptions options)
    {
        string Hash(byte[] bytes) => Convert.ToHexStringLower(SHA256.HashData(bytes));
        string? calibration = options.Rounding != Fp4Rounding.Gptq ? null
            : options.CalibrationIds is { } ids ? Hash(ids.SelectMany(BitConverter.GetBytes).ToArray())
            : options.CalibrationText is { } text ? Hash(Encoding.UTF8.GetBytes(text)) : null;
        string? Full(string? path) => path is null ? null : Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
        var settings = new JsonObject
        {
            ["schema"] = 1,
            ["source_index"] = Hash(File.ReadAllBytes(Path.Combine(containerDir, "index.json"))),
            ["format"] = options.Format.ToString().ToLowerInvariant(),
            ["rounding"] = options.Rounding.ToString().ToLowerInvariant(),
            ["embedding"] = options.Embedding,
            ["keep"] = options.Keep?.ToString(),
            ["reuse"] = Full(options.Reuse),
            ["scale"] = new JsonArray(options.Scale.Select(s => (JsonNode)$"{s.Pattern}={s.Factor.ToString(System.Globalization.CultureInfo.InvariantCulture)}").ToArray()),
            ["calibration"] = calibration,
            ["calibration_tokens"] = options.Rounding == Fp4Rounding.Gptq ? options.CalibrationTokens : null,
            ["sequence_tokens"] = options.Rounding == Fp4Rounding.Gptq ? options.SequenceTokens : null,
            ["damp"] = options.Rounding == Fp4Rounding.Gptq ? options.Damp : null,
            ["calibrate_with"] = Full(options.CalibrateWith),
        };
        if (options.Int8Dense)
        {
            settings["dense"] = "int8";   // only when set, so a stopped run from before the option still matches
        }
        return settings;
    }

    /// <summary>What a finished segment's index entry and the report took from it, or null.</summary>
    public JsonObject? Segment(string repId) => Segments[repId] as JsonObject;

    /// <summary>Records a segment written whole and lets go of its saved weights.</summary>
    public void Finished(string repId, JsonObject record)
    {
        Segments[repId] = record;
        Save();
        string weights = Path.Combine(_dir, WeightsDir, Key(repId));
        if (Directory.Exists(weights))
        {
            Directory.Delete(weights, recursive: true);
        }
    }

    /// <summary>A weight saved by an earlier run, read lazily as the segment is
    /// written; null if there is none (or it cannot be read).</summary>
    public List<NamedTensorData>? Saved(string repId, string name, out bool thin)
    {
        thin = false;
        string path = WeightPath(repId, name);
        if (!File.Exists(path))
        {
            return null;
        }
        try
        {
            using var file = SegmentFile.Open(path);
            thin = file.Header.Representation == ThinTag;
            return file.Header.Tensors.Select(t => Lazily(path, t)).ToList();
        }
        catch (Exception e) when (e is not OperationCanceledException and not OutOfMemoryException)
        {
            // Saved whole or not at all, so only a damaged disk gets here: round it again.
            File.Delete(path);
            return null;
        }
    }

    /// <summary>Saves a weight just rounded, whole or not at all.</summary>
    public void Save(string repId, string name, List<NamedTensorData> tensors, bool thin)
    {
        string path = WeightPath(repId, name);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        string partial = path + ".partial";
        SegmentWriter.Write(partial, thin ? ThinTag : "rounded", tensors);
        File.Move(partial, path, overwrite: true);
    }

    /// <summary>The run is finished: its progress goes.</summary>
    public void Done() => Directory.Delete(_dir, recursive: true);

    /// <summary>Writes a file under a temporary name, then renames it over the old.</summary>
    public static void WriteAtomically(string path, string text)
    {
        string partial = path + ".partial";
        File.WriteAllText(partial, text);
        File.Move(partial, path, overwrite: true);
    }

    private void Save() => WriteAtomically(Path.Combine(_dir, SegmentsFile), _state.ToJsonString());

    private string WeightPath(string repId, string name) => Path.Combine(_dir, WeightsDir, Key(repId), Key(name) + ".seg");

    // Names hold dots, slashes and colons: a hash is a safe file name on every system.
    private static string Key(string name) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(name)))[..32];

    /// <summary>A saved tensor read from its file only as the writer asks for it, the
    /// file held open from the first read to the last.</summary>
    private static NamedTensorData Lazily(string path, SegmentTensor t)
    {
        SegmentFile? open = null;
        byte[] Read(long offset, int count)
        {
            open ??= SegmentFile.Open(path);
            var bytes = open.ReadBytes(t.Name, offset, count);
            if (offset + count == t.Len)
            {
                open.Dispose();
                open = null;
            }
            return bytes;
        }
        return new NamedTensorData
        {
            Name = t.Name, Dtype = DtypeExtensions.FromLabel(t.Dtype), Shape = t.Shape, Source = Read, SourceLength = t.Len,
        };
    }
}
