using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Hf.TokenizerBuild;
using Amql.Hf.Tokenizers;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Merge;

/// <summary>How <see cref="TokenizerRemap"/> puts a tokenizer into a container.</summary>
public sealed class TokenizerRemapOptions
{
    /// <summary>A new container to write (every other file copied); null with <see cref="InPlace"/>.</summary>
    public string? OutDir { get; init; }

    /// <summary>Rewrite the container itself, keeping what is replaced in <c>tokenizer-undo/&lt;time&gt;/</c>.</summary>
    public bool InPlace { get; init; }

    /// <summary>Match nothing: the embedding and head re-initialised at the new size, as create-model does.</summary>
    public bool Fresh { get; init; }

    /// <summary>A new token's row: <c>mean</c> (of the old tokenizer's encoding of its bytes), <c>first</c>,
    /// <c>last</c> (that constituent's row) or <c>random</c> (as create-model).</summary>
    public string Init { get; init; } = "mean";

    /// <summary>Old tokens with no counterpart kept as unreachable rows after the new vocabulary.</summary>
    public bool KeepRemoved { get; init; }

    /// <summary>Detach the drafters that index the same vocabulary instead of refusing.</summary>
    public bool DropDependents { get; init; }

    /// <summary>Data for tokens per byte before and after and the affected share.</summary>
    public IReadOnlyList<string> Data { get; init; } = [];

    public long? SampleBytes { get; init; }

    public int Seed { get; init; } = 42;

    /// <summary>Whether the level or split changed, when the caller knows better than the files
    /// (<c>tokenizer adapt</c> with a new level); null reads it from the two tokenizers.</summary>
    public bool? LevelChanged { get; init; }
}

/// <summary>
/// Puts a tokenizer into a container and re-calculates what is indexed by token id
/// (docs/tokenizer-generator.md, "Changing the tokenizer of a trained model"). Tokens are matched by their
/// bytes, added tokens by their text (<see cref="TokenizerDiff"/>); a kept token's rows are copied byte for
/// byte, a new token's are initialised. The model is read from the system graph only: the primary text
/// component's embedding object and output head object.
///
/// <para><see cref="Plan"/> decides everything and refuses before anything is written (a dry run);
/// <see cref="TokenizerRemapPlan.Write"/> then writes.</para>
/// </summary>
public static class TokenizerRemap
{
    public const string ReportFile = "tokenizer-change.json";
    public const string UndoDir = "tokenizer-undo";
    private const string UndoManifest = "undo.json";

    /// <summary>The tokenizer files a container carries beside its weights.</summary>
    public static readonly string[] TokenizerFiles =
        ["tokenizer.json", "tokenizer_config.json", TokenizerSpec.FileName, "special_tokens_map.json"];

    private static readonly string[] Writable = ["F32", "BF16", "F16"];

    /// <summary>Everything the change will do, checked whole; throws <see cref="MergeException"/> naming
    /// every refusal when it cannot be done. Writes nothing.</summary>
    public static TokenizerRemapPlan Plan(string container, string tokenizerDir, TokenizerRemapOptions options) =>
        PlanCore(container, tokenizerDir, options)!;

    /// <summary>The checks on the container alone (formats, dependents, writable files), before a tokenizer is made
    /// for it: <c>tokenizer adapt</c> and <c>generate --apply</c> refuse here before spending the generation.</summary>
    public static void CheckContainer(string container, TokenizerRemapOptions options) => PlanCore(container, null, options);

    private static TokenizerRemapPlan? PlanCore(string container, string? tokenizerDirOrNull, TokenizerRemapOptions options)
    {
        container = Path.GetFullPath(container);
        string tokenizerDir = Path.GetFullPath(tokenizerDirOrNull ?? container);
        var refusals = new List<string>();
        if (options.InPlace == (options.OutDir is not null))
        {
            throw new MergeException("give one of --out <new-container> and --in-place");
        }
        if (options.Init is not ("mean" or "first" or "last" or "random"))
        {
            throw new MergeException($"--init {options.Init}: mean, first, last or random");
        }
        string indexPath = Path.Combine(container, "index.json");
        string graphPath = Path.Combine(container, "system_graph.json");
        if (!File.Exists(indexPath) || !File.Exists(graphPath))
        {
            throw new MergeException($"'{container}' is not a container (no index.json and system_graph.json)");
        }
        string newTokFile = Path.Combine(tokenizerDir, "tokenizer.json");
        if (tokenizerDirOrNull is not null && !File.Exists(newTokFile))
        {
            throw new MergeException($"'{tokenizerDir}' has no tokenizer.json");
        }
        string oldTokFile = Path.Combine(container, "tokenizer.json");
        bool hasOld = File.Exists(oldTokFile);
        if (!hasOld && !options.Fresh)
        {
            refusals.Add("the container has no tokenizer.json to match the new tokens against: --fresh initialises the embedding and head at the new size");
        }
        if (options.OutDir is { } outDir && Directory.Exists(outDir) && Directory.EnumerateFileSystemEntries(outDir).Any())
        {
            refusals.Add($"--out {outDir}: the directory is not empty");
        }

        var index = JsonNode.Parse(File.ReadAllText(indexPath))!.AsObject();
        var graph = JsonNode.Parse(File.ReadAllText(graphPath))!.AsObject();
        var components = graph["components"]!.AsArray();
        var objects = graph["objects"]!.AsArray();
        var primary = components.FirstOrDefault(c => (string?)c!["role"] == "primary_text")?.AsObject()
                      ?? throw new MergeException("the system graph has no primary text component");
        string componentId = (string)primary["id"]!;
        int hidden = (int)primary["hidden_size"]!;
        var head = primary["execution"]?["head"]?.AsObject() ?? throw new MergeException($"component '{componentId}' has no head surface (no vocabulary)");
        int oldRows = (int)head["vocab_size"]!;
        bool tied = (bool?)head["head_reuses_embedding"] ?? false;
        var embedObj = objects.FirstOrDefault(o => (string?)o!["component"] == componentId && (string?)o["kind"] == "embedding")
                       ?? throw new MergeException($"component '{componentId}' has no embedding object");
        var headObj = objects.FirstOrDefault(o => (string?)o!["component"] == componentId && (string?)o["kind"] == "output_head");
        // A hashed n-gram embedding added here (amql-cli ngram embed) is re-hashed over the data; one a
        // checkpoint ships with (in its stack, hashed by the trainer's own tokenizer) is not.
        var ngramObj = objects.FirstOrDefault(o => (string?)o!["component"] == componentId && (string?)o["kind"] == "ngram_embedding");
        NgramEmbeddingSurface? ngramSurface = null;
        RemapTarget? ngramTarget = null;
        if (primary["execution"]?["ngram_embedding"] is { } ngramNode)
        {
            if (ngramObj is null)
            {
                refusals.Add("the model ships with a hashed n-gram embedding over the same vocabulary: its hashes are of token ids, and re-mapping a checkpoint's own table is not built");
            }
            else if (options.Fresh)
            {
                refusals.Add("--fresh matches nothing, and the n-gram embedding is re-hashed through the old tokenizer: remove it ('amql-cli ngram embed remove') and build a new one after");
            }
            else if (options.Data.Count == 0)
            {
                refusals.Add("the model has an n-gram embedding added here: it is re-hashed for the new tokenizer over text, so give --data <file>");
            }
            else
            {
                try
                {
                    ngramSurface = ngramNode.Deserialize<NgramEmbeddingSurface>(ViJson.Options);
                }
                catch (JsonException e)
                {
                    throw new MergeException($"the n-gram embedding's surface does not read: {e.Message}");
                }
                string ngramId = (string)ngramObj["id"]!;
                var entry = index["representations"]!.AsObject().FirstOrDefault(r => (string?)r.Value!["object"] == ngramId);
                if (entry.Value is null)
                {
                    refusals.Add($"the n-gram embedding '{ngramId}' has no representation in index.json");
                }
                else
                {
                    ngramTarget = new RemapTarget("n-gram embedding", ngramId, entry.Key, (string)entry.Value["segment"]!);
                }
            }
        }

        // What else indexes the vocabulary: another component's head, embedding or output head.
        var dependents = new List<string>();
        foreach (var c in components)
        {
            string id = (string)c!["id"]!;
            if (id == componentId)
            {
                continue;
            }
            bool vocab = c["execution"]?["head"]?["vocab_size"] is not null ||
                         objects.Any(o => (string?)o!["component"] == id && (string?)o["kind"] is "embedding" or "output_head");
            if (!vocab)
            {
                continue;
            }
            if ((string?)c["role"] == "drafter")
            {
                dependents.Add(id);
            }
            else
            {
                refusals.Add($"component '{id}' ({c["role"]}) indexes the vocabulary too: re-mapping a second component is not built");
            }
        }
        if (dependents.Count > 0 && !options.DropDependents)
        {
            refusals.Add($"the drafter{(dependents.Count > 1 ? "s" : "")} {string.Join(", ", dependents.Select(d => $"'{d}'"))} index the same vocabulary: " +
                         "--drop-dependents detaches them (re-attach or re-fit one afterwards)");
        }

        // The tensors to rewrite: every representation of the embedding and the untied head.
        var reps = index["representations"]!.AsObject();
        var targets = new List<RemapTarget>();
        void Collect(JsonNode obj, string role)
        {
            string objectId = (string)obj["id"]!;
            var entries = reps.Where(r => (string?)r.Value!["object"] == objectId).ToList();
            if (entries.Count == 0)
            {
                refusals.Add($"the {role} '{objectId}' has no representation in index.json");
                return;
            }
            foreach (var (key, entry) in entries)
            {
                string segment = (string)entry!["segment"]!;
                string path = Path.Combine(container, segment);
                if (!File.Exists(path))
                {
                    refusals.Add($"{segment} is missing");
                    continue;
                }
                using var file = SegmentFile.Open(path);
                bool any = false;
                foreach (var t in file.Header.Tensors)
                {
                    bool rows = t.Shape.Length >= 1 && t.Shape[0] == oldRows && (t.Shape.Length == 1 || (t.Shape.Length == 2 && t.Shape[1] == hidden));
                    if (!rows)
                    {
                        continue;
                    }
                    any = true;
                    if (!Writable.Contains(t.Dtype))
                    {
                        refusals.Add($"{objectId}/{t.Name} is stored as {t.Dtype}: only F32, BF16 and F16 are re-mapped row by row; widen it first");
                    }
                }
                if (!any)
                {
                    refusals.Add($"{objectId} ({key}) holds no tensor of {oldRows} rows (the head's vocabulary size)");
                }
                targets.Add(new RemapTarget(role, objectId, key, segment));
            }
        }
        Collect(embedObj, "embedding");
        if (!tied)
        {
            if (headObj is null)
            {
                refusals.Add($"component '{componentId}' has no output head object and its head is not tied");
            }
            else
            {
                Collect(headObj, "output head");
            }
        }

        // In place: every file to be replaced must be writable now (a server serving it holds it open).
        if (options.InPlace)
        {
            foreach (string f in targets.Select(t => Path.Combine(container, t.Segment)).Append(indexPath).Append(graphPath).Distinct())
            {
                try
                {
                    using var _ = new FileStream(f, FileMode.Open, FileAccess.ReadWrite, FileShare.Read);
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                    refusals.Add($"{Path.GetFileName(f)} cannot be written ({e.Message}): stop what has the container open (a server serving it), or use --out");
                }
            }
        }

        if (tokenizerDirOrNull is null)
        {
            if (refusals.Count > 0)
            {
                throw new MergeException("the tokenizer cannot be applied to this container: " + string.Join("; ", refusals.Distinct()));
            }
            return null;
        }

        // The tokenizers.
        TokenizerDiff? diff = null;
        HfTokenizer? oldTok = hasOld ? HfTokenizer.FromTokenizerFile(oldTokFile) : null;
        var newTok = HfTokenizer.FromTokenizerFile(newTokFile);
        var newKeys = TokenizerDiff.Keys(newTokFile);
        int newSize = newKeys.Keys.Max() + 1;
        if (newKeys.Count != newSize)
        {
            refusals.Add($"the new tokenizer's ids are not 0 … {newSize - 1} without gaps");
        }
        Dictionary<int, string>? oldKeys = hasOld ? TokenizerDiff.Keys(oldTokFile) : null;
        if (hasOld && !options.Fresh)
        {
            diff = TokenizerDiff.CompareFiles(oldTokFile, newTokFile);
            int oldMax = oldKeys!.Keys.Max() + 1;
            if (oldMax > oldRows)
            {
                refusals.Add($"the container's tokenizer has {oldMax} ids but its embedding {oldRows} rows");
            }
        }

        if (refusals.Count > 0)
        {
            throw new MergeException("the tokenizer was not applied, nothing was written: " + string.Join("; ", refusals.Distinct()));
        }

        // The new table, row by row: where each row comes from.
        int keptRemovedStart = newSize;
        var source = new int[newSize + (options.KeepRemoved && diff is not null ? diff.Removed.Count : 0)];
        Array.Fill(source, -1);
        var keptRemoved = new List<TokenMatch>();
        if (diff is not null)
        {
            foreach (var k in diff.Kept)
            {
                source[k.NewId] = k.OldId;
            }
            if (options.KeepRemoved)
            {
                for (int i = 0; i < diff.Removed.Count; i++)
                {
                    source[keptRemovedStart + i] = diff.Removed[i];
                    keptRemoved.Add(new TokenMatch(diff.Removed[i], keptRemovedStart + i));
                }
            }
        }
        var newIds = Enumerable.Range(0, newSize).Where(i => source[i] < 0).ToList();

        // A new token's constituents in the old tokenizer.
        var constituents = new Dictionary<int, int[]>();
        if (!options.Fresh && options.Init != "random" && oldTok is not null)
        {
            var encoder = new OldEncoder(oldTokFile, oldTok);
            foreach (int id in newIds)
            {
                string key = newKeys[id];
                byte[] bytes = key.StartsWith("added:", StringComparison.Ordinal)
                    ? Encoding.UTF8.GetBytes(key["added:".Length..])
                    : Convert.FromHexString(key["bytes:".Length..]);
                var ids = encoder.Encode(bytes).Where(i => i < oldRows).ToArray();
                if (ids.Length > 0)
                {
                    constituents[id] = ids;
                }
            }
        }

        // What it changes besides the weights.
        var stale = new List<string>();
        if (Directory.Exists(Path.Combine(container, "kv-cache")))
        {
            stale.Add("kv-cache/: cached prompts are token ids of the old tokenizer (delete it)");
        }
        if (Directory.Exists(Path.Combine(container, "adapters")))
        {
            stale.Add("adapters/: adapters (Entail, LoRA, dynamic) made for the old ids");
        }
        foreach (string copy in new[] { "-nvfp4-gptq", "-mxfp4-gptq" }.Select(s => container.TrimEnd('/', '\\') + s).Where(Directory.Exists))
        {
            stale.Add($"{copy}: a GPU-format copy of the old weights (rebuilt when it is older than the container)");
        }
        if (File.Exists(Path.Combine(container, "chat_template.jinja")) && !File.Exists(Path.Combine(tokenizerDir, "chat_template.jinja")))
        {
            stale.Add("chat_template.jinja: written for the old tokenizer's special tokens; the new tokenizer_config.json's template is not used while it is there");
        }
        int? unpadded = (int?)head["unpadded_vocab_size"];
        int ngramEos = -1;
        if (ngramTarget is not null && ngramSurface is not null)
        {
            // The document separator keeps its token: the new id whose row is copied from the old one.
            ngramEos = Array.IndexOf(source, ngramSurface.EosTokenId);
            if (ngramEos < 0)
            {
                refusals.Add($"the n-gram embedding's document separator (token {ngramSurface.EosTokenId}) has no counterpart in the new tokenizer");
            }
        }

        // Level and split.
        bool splitChanged = hasOld && !(JsonNode.DeepEquals(Root(oldTokFile)["pre_tokenizer"], Root(newTokFile)["pre_tokenizer"]) &&
                                        JsonNode.DeepEquals(Root(oldTokFile)["normalizer"], Root(newTokFile)["normalizer"]));
        bool? levelChanged = options.LevelChanged;
        if (levelChanged is null && LevelOf(container) is { } oldLevel && LevelOf(tokenizerDir) is { } newLevel)
        {
            levelChanged = oldLevel != newLevel;
        }

        return new TokenizerRemapPlan
        {
            Container = container,
            TokenizerDir = tokenizerDir,
            Options = options,
            Target = options.InPlace ? container : Path.GetFullPath(options.OutDir!),
            ComponentId = componentId,
            Hidden = hidden,
            Tied = tied,
            OldRows = oldRows,
            OldSize = oldKeys is null ? null : oldKeys.Keys.Max() + 1,
            NewSize = newSize,
            Source = source,
            NewIds = newIds,
            KeptRemoved = keptRemoved,
            Diff = diff,
            Constituents = constituents,
            Targets = targets,
            Dependents = dependents,
            Stale = stale,
            Unpadded = unpadded,
            SplitChanged = splitChanged,
            LevelChanged = levelChanged,
            OldTokenizer = oldTok,
            NewTokenizer = newTok,
            OldKeys = oldKeys,
            NewKeys = newKeys,
            NgramTarget = ngramTarget,
            NgramSurface = ngramSurface,
            NgramEos = ngramEos,
        };
    }

    private static JsonObject Root(string tokenizerFile) => JsonNode.Parse(File.ReadAllBytes(tokenizerFile))!.AsObject();

    private static TokenizerLevel? LevelOf(string dir)
    {
        string path = Path.Combine(dir, TokenizerSpec.FileName);
        if (!File.Exists(path))
        {
            return null;
        }
        try
        {
            return TokenizerSpec.Load(path).EffectiveStages()[^1].Level;
        }
        catch (Exception e) when (e is JsonException or TokenizerException)
        {
            return null;
        }
    }

    // ── undo ──────────────────────────────────────────────────────────────

    /// <summary>Puts back what an in-place apply replaced: the latest <c>tokenizer-undo/</c> folder, or the named
    /// one. Refused when a file the apply wrote has changed since (trained in place since), unless forced.</summary>
    public static string Restore(string container, string? which, bool force)
    {
        container = Path.GetFullPath(container);
        string root = Path.Combine(container, UndoDir);
        string dir = which is not null ? (Path.IsPathRooted(which) ? which : Path.Combine(root, which))
            : Directory.Exists(root) ? Directory.GetDirectories(root).Where(d => File.Exists(Path.Combine(d, UndoManifest))).OrderBy(d => d, StringComparer.Ordinal).LastOrDefault()
                                       ?? throw new MergeException($"{container} has nothing to restore ({UndoDir}/ is empty)")
            : throw new MergeException($"{container} has nothing to restore (no {UndoDir}/)");
        var manifest = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, UndoManifest)))!.AsObject();
        if (!force)
        {
            foreach (var (rel, hash) in manifest["written"]!.AsObject())
            {
                string path = Path.Combine(container, rel);
                if (File.Exists(path) && HashFile(path) != (string?)hash)
                {
                    throw new MergeException($"{rel} changed after the tokenizer was applied (trained in place since?): restoring would mix the two; --force restores anyway");
                }
            }
        }
        foreach (var rel in manifest["created"]!.AsArray().Select(n => (string)n!))
        {
            string path = Path.Combine(container, rel);
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
        foreach (var rel in manifest["saved"]!.AsArray().Select(n => (string)n!))
        {
            string target = Path.Combine(container, rel);
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.Move(Path.Combine(dir, rel), target, overwrite: true);
        }
        Directory.Delete(dir, recursive: true);
        return dir;
    }

    internal static string HashFile(string path)
    {
        using var s = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(s));
    }

    /// <summary>Byte-level BPE over a token's bytes with the old tokenizer's merges, so a new token's
    /// constituents are the old tokens its bytes encode to. A tokenizer of another kind encodes the bytes
    /// as text (when they are UTF-8).</summary>
    private sealed class OldEncoder
    {
        private readonly Dictionary<string, int>? _vocab;
        private readonly Dictionary<(string, string), int>? _ranks;
        private readonly HfTokenizer _tok;

        public OldEncoder(string file, HfTokenizer tok)
        {
            _tok = tok;
            var model = Root(file)["model"];
            if ((string?)model?["type"] != "BPE" || model["vocab"] is not JsonObject vocab || model["merges"] is not JsonArray merges)
            {
                return;
            }
            _vocab = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var (k, v) in vocab)
            {
                _vocab[k] = (int)v!;
            }
            // Byte-level only when every byte has its own token.
            for (int b = 0; b < 256; b++)
            {
                if (!_vocab.ContainsKey(ByteLevel.CharFor((byte)b).ToString()))
                {
                    _vocab = null;
                    return;
                }
            }
            _ranks = new Dictionary<(string, string), int>();
            int rank = 0;
            foreach (var m in merges)
            {
                string l, r;
                if (m is JsonArray pair)
                {
                    (l, r) = ((string)pair[0]!, (string)pair[1]!);
                }
                else
                {
                    string s = (string)m!;
                    int at = s.LastIndexOf(' ');
                    (l, r) = (s[..at], s[(at + 1)..]);
                }
                _ranks.TryAdd((l, r), rank++);
            }
        }

        public IEnumerable<int> Encode(byte[] bytes)
        {
            if (_vocab is null)
            {
                string text;
                try
                {
                    text = new UTF8Encoding(false, true).GetString(bytes);
                }
                catch (DecoderFallbackException)
                {
                    return [];
                }
                return _tok.EncodeToIds(text);
            }
            var parts = bytes.Select(b => ByteLevel.CharFor(b).ToString()).ToList();
            while (parts.Count > 1)
            {
                int best = -1, bestRank = int.MaxValue;
                for (int i = 0; i + 1 < parts.Count; i++)
                {
                    if (_ranks!.TryGetValue((parts[i], parts[i + 1]), out int r) && r < bestRank)
                    {
                        (best, bestRank) = (i, r);
                    }
                }
                if (best < 0)
                {
                    break;
                }
                parts[best] += parts[best + 1];
                parts.RemoveAt(best + 1);
            }
            return parts.Select(p => _vocab.TryGetValue(p, out int id) ? id : -1).Where(id => id >= 0).ToList();
        }
    }
}

/// <summary>One representation of the embedding or head to rewrite.</summary>
public sealed record RemapTarget(string Role, string ObjectId, string IndexKey, string Segment);

/// <summary>A re-map decided by <see cref="TokenizerRemap.Plan"/>: the counts and the report, and
/// <see cref="Write"/>.</summary>
public sealed class TokenizerRemapPlan
{
    public required string Container { get; init; }
    public required string TokenizerDir { get; init; }
    public required TokenizerRemapOptions Options { get; init; }

    /// <summary>The container written: the container itself in place, else the new one.</summary>
    public required string Target { get; init; }
    public required string ComponentId { get; init; }
    public required int Hidden { get; init; }
    public required bool Tied { get; init; }
    public required int OldRows { get; init; }
    public int? OldSize { get; init; }
    public required int NewSize { get; init; }

    /// <summary>Per row of the new table: the old row it is copied from, or -1 (initialised).</summary>
    public required int[] Source { get; init; }
    public required IReadOnlyList<int> NewIds { get; init; }
    public required IReadOnlyList<TokenMatch> KeptRemoved { get; init; }
    public TokenizerDiff? Diff { get; init; }
    public required IReadOnlyDictionary<int, int[]> Constituents { get; init; }
    public required IReadOnlyList<RemapTarget> Targets { get; init; }
    public required IReadOnlyList<string> Dependents { get; init; }
    public required IReadOnlyList<string> Stale { get; init; }
    public int? Unpadded { get; init; }
    public required bool SplitChanged { get; init; }
    public bool? LevelChanged { get; init; }
    public HfTokenizer? OldTokenizer { get; init; }
    public required HfTokenizer NewTokenizer { get; init; }
    public Dictionary<int, string>? OldKeys { get; init; }
    public required Dictionary<int, string> NewKeys { get; init; }

    /// <summary>An n-gram embedding added to the model, re-hashed for the new tokenizer over the data.</summary>
    public RemapTarget? NgramTarget { get; init; }
    public NgramEmbeddingSurface? NgramSurface { get; init; }
    public int NgramEos { get; init; } = -1;

    /// <summary>After <see cref="Write"/>: the share of the re-hashed table's rows the data reached, and the positions read.</summary>
    public double? NgramFilled { get; private set; }
    public long NgramPositions { get; private set; }

    public int Rows => Source.Length;
    public int Kept => Diff?.Kept.Count ?? 0;
    public int Dropped => Diff is null ? 0 : Diff.Removed.Count - KeptRemoved.Count;
    public int Moved => Diff?.Moved ?? 0;

    /// <summary>System tokens of the new tokenizer that are new to the model, by text.</summary>
    public IEnumerable<(int Id, string Text)> NewAddedTokens => Options.Fresh ? [] :
        NewIds.Where(i => NewKeys[i].StartsWith("added:", StringComparison.Ordinal)).Select(i => (i, NewKeys[i]["added:".Length..]));

    private JsonObject? _data;

    /// <summary>Tokens per byte with each tokenizer on the data, and the share of the new encoding that is
    /// new tokens. Computed once (it reads the data).</summary>
    public JsonObject? DataReport()
    {
        if (Options.Data.Count == 0)
        {
            return null;
        }
        if (_data is not null)
        {
            return _data;
        }
        var hard = File.Exists(Path.Combine(TokenizerDir, TokenizerSpec.FileName)) ? TokenizerSpec.Load(Path.Combine(TokenizerDir, TokenizerSpec.FileName)).HardSplitters : ["\n"];
        var isNew = new HashSet<int>(NewIds);
        long bytes = 0, before = 0, after = 0, affected = 0;
        foreach (string doc in TokenizerCorpus.Documents(Options.Data, Options.SampleBytes, hard))
        {
            bytes += Encoding.UTF8.GetByteCount(doc);
            if (OldTokenizer is not null)
            {
                before += OldTokenizer.EncodeToIds(doc).Count;
            }
            foreach (int id in NewTokenizer.EncodeToIds(doc))
            {
                after++;
                if (isNew.Contains(id)) affected++;
            }
        }
        _data = new JsonObject
        {
            ["files"] = new JsonArray(Options.Data.Select(d => (JsonNode)Path.GetFullPath(d)).ToArray()),
            ["bytes"] = bytes,
            ["tokens_before"] = OldTokenizer is null ? null : before,
            ["tokens_after"] = after,
            ["tokens_per_byte_before"] = OldTokenizer is null || bytes == 0 ? null : Math.Round((double)before / bytes, 6),
            ["tokens_per_byte_after"] = bytes == 0 ? null : Math.Round((double)after / bytes, 6),
            ["affected"] = after == 0 ? null : Math.Round((double)affected / after, 6),
        };
        return _data;
    }

    /// <summary>The re-training the change calls for, as the design's table: stage 1 (new rows) for any new
    /// token, stage 2 (embedding and head) above 5% affected, stage 3 (every weight, low learning rate) above
    /// 25% or with a change of level or split; a fresh table is stage 3 alone.</summary>
    public JsonArray Recommendations()
    {
        double? affected = Options.Fresh ? 1.0 : (double?)DataReport()?["affected"];
        var data = Options.Data.Count > 0 ? Options.Data.SelectMany(d => new[] { "--data", Path.GetFullPath(d) }).ToList() : ["--data", "<file>"];
        var list = new JsonArray();
        void Add(int stage, string why, params string[] extra)
        {
            var args = new List<string> { "train", Target };
            args.AddRange(data);
            args.AddRange(["--out", Target.TrimEnd('/', '\\') + $"-retrain-{stage}", "--epochs", "1"]);
            args.AddRange(extra);
            list.Add(new JsonObject
            {
                ["stage"] = stage,
                ["why"] = why,
                ["command"] = "amql-cli " + string.Join(" ", args.Select(Quote)),
                ["args"] = new JsonArray(args.Select(a => (JsonNode)a).ToArray()),
            });
        }
        bool changed = SplitChanged || LevelChanged == true;
        if (Options.Fresh)
        {
            Add(3, "a fresh embedding and head: the model is trained with them from the start (pre-training)", "--lr", "3e-4");
            return list;
        }
        if (NewIds.Count > 0)
        {
            Add(1, $"{NewIds.Count} new token{(NewIds.Count == 1 ? "" : "s")}: their rows learn, every other weight is fixed", "--train-rows", "new", "--lr", "1e-3", "--warmup", "0");
        }
        if (affected > 0.05)
        {
            var only = HeadObjects().SelectMany(o => new[] { "--train-only", "^" + System.Text.RegularExpressions.Regex.Escape(o) + "/" });
            Add(2, $"{affected:P1} of the data's tokens are new: the whole embedding and head", [.. only, "--lr", "1e-4"]);
        }
        if (affected > 0.25 || changed)
        {
            Add(3, changed ? "the level or split changed: every weight sees text cut differently" : $"{affected:P1} of the data's tokens are new: every weight",
                "--lr", "1e-5");
        }
        return list;
    }

    private IEnumerable<string> HeadObjects() => Targets.Select(t => t.ObjectId).Distinct(StringComparer.Ordinal);

    private static string Quote(string s) => s.Length == 0 || s.Any(ch => char.IsWhiteSpace(ch) || ch == '"') ? "\"" + s.Replace("\"", "\\\"") + "\"" : s;

    /// <summary>The report, as <c>tokenizer-change.json</c> holds it.</summary>
    public JsonObject Report(IReadOnlyList<string>? written = null, string? undo = null)
    {
        var data = DataReport();
        return new JsonObject
        {
            ["time"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            ["container"] = Target,
            ["from_container"] = Options.InPlace ? null : Container,
            ["tokenizer"] = TokenizerDir,
            ["fresh"] = Options.Fresh,
            ["init"] = Options.Fresh ? "random" : Options.Init,
            ["tied"] = Tied,
            ["old_size"] = OldSize,
            ["new_size"] = NewSize,
            ["rows"] = Rows,
            ["kept"] = Kept,
            ["new"] = NewIds.Count,
            ["dropped"] = Dropped,
            ["moved"] = Moved,
            ["new_ids"] = new JsonArray(NewIds.Select(i => (JsonNode)i).ToArray()),
            ["kept_removed"] = new JsonArray(KeptRemoved.Select(k => (JsonNode)new JsonObject { ["old_id"] = k.OldId, ["new_id"] = k.NewId }).ToArray()),
            ["new_system_tokens"] = new JsonArray(NewAddedTokens.Select(t => (JsonNode)new JsonObject { ["id"] = t.Id, ["text"] = t.Text }).ToArray()),
            ["data"] = data?.DeepClone(),
            ["affected"] = Options.Fresh ? 1.0 : data?["affected"]?.DeepClone(),
            ["level_changed"] = LevelChanged,
            ["split_changed"] = SplitChanged,
            ["recommended"] = Recommendations(),
            ["stale"] = new JsonArray(Stale.Select(s => (JsonNode)s).ToArray()),
            ["dropped_dependents"] = new JsonArray(Dependents.Select(s => (JsonNode)s).ToArray()),
            ["ngram_embedding"] = NgramTarget is null ? null : new JsonObject
            {
                ["rehashed"] = NgramFilled is not null,
                ["rows_reached"] = NgramFilled,
                ["positions"] = NgramFilled is null ? null : NgramPositions,
                ["document_separator"] = NgramEos,
            },
            ["padding_dropped"] = Unpadded is { } u ? OldRows - u : null,
            ["written"] = written is null ? null : new JsonArray(written.Select(w => (JsonNode)w).ToArray()),
            ["undo"] = undo,
        };
    }

    // ── writing ───────────────────────────────────────────────────────────

    /// <summary>Writes the change: the new container (--out) or the container itself with its old files kept
    /// in <c>tokenizer-undo/&lt;time&gt;/</c>. Returns the report, also written as <c>tokenizer-change.json</c>.</summary>
    public JsonObject Write(Action<string>? log = null)
    {
        DataReport();
        string target = Target;
        if (!Options.InPlace)
        {
            CopyContainer(Container, target);
        }
        // Each file to replace: written beside it as .new, then swapped (in place: the old one into undo/).
        var replaced = new List<(string Rel, string NewPath)>();
        var created = new List<string>();
        string Stage(string rel)
        {
            string path = Path.Combine(target, rel) + ".new";
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            replaced.Add((rel, path));
            return path;
        }

        var index = JsonNode.Parse(File.ReadAllText(Path.Combine(target, "index.json")))!.AsObject();
        var graph = JsonNode.Parse(File.ReadAllText(Path.Combine(target, "system_graph.json")))!.AsObject();
        var rng = new Random(Options.Seed);
        var reps = index["representations"]!.AsObject();
        foreach (var t in Targets)
        {
            log?.Invoke($"rewriting {t.Segment}");
            var result = RewriteSegment(Path.Combine(target, t.Segment), Stage(t.Segment), t.IndexKey, rng);
            var entry = reps[t.IndexKey]!.AsObject();
            entry["payload_bytes"] = result.PayloadBytes;
            entry["payload_sha256"] = result.PayloadSha256Hex;
            entry["segment_sha256"] = result.SegmentSha256Hex;
        }

        // The graph: the head's vocabulary size; detached drafters.
        var primary = graph["components"]!.AsArray().First(c => (string?)c!["id"] == ComponentId)!;
        if (NgramTarget is { } ng && NgramSurface is { } ngSurface)
        {
            log?.Invoke($"re-hashing the n-gram embedding ({ng.Segment})");
            var hard = File.Exists(Path.Combine(TokenizerDir, TokenizerSpec.FileName)) ? TokenizerSpec.Load(Path.Combine(TokenizerDir, TokenizerSpec.FileName)).HardSplitters : ["\n"];
            var (tensors, surface, filled, positions) = NgramEmbed.Rehash(Container, ng.ObjectId, ngSurface, OldTokenizer!, NewTokenizer,
                TokenizerRemap.HashFile(Path.Combine(TokenizerDir, "tokenizer.json")), Rows, NgramEos, Options.Data, Options.SampleBytes, hard, log);
            var result = SegmentWriter.Write(Stage(ng.Segment), ng.IndexKey, tensors);
            var entry = reps[ng.IndexKey]!.AsObject();
            entry["payload_bytes"] = result.PayloadBytes;
            entry["payload_sha256"] = result.PayloadSha256Hex;
            entry["segment_sha256"] = result.SegmentSha256Hex;
            primary["execution"]!.AsObject()["ngram_embedding"] = JsonSerializer.SerializeToNode(surface, ViJson.Options);
            NgramFilled = filled;
            NgramPositions = positions;
        }
        var head = primary["execution"]!["head"]!.AsObject();
        head["vocab_size"] = Rows;
        head.Remove("unpadded_vocab_size");
        if (Dependents.Count > 0)
        {
            var gone = new HashSet<string>(Dependents);
            var comps = graph["components"]!.AsArray();
            foreach (var c in comps.Where(c => gone.Contains((string)c!["id"]!)).ToList()) comps.Remove(c);
            var objs = graph["objects"]!.AsArray();
            var goneObjects = objs.Where(o => gone.Contains((string)o!["component"]!)).Select(o => (string)o!["id"]!).ToHashSet();
            foreach (var o in objs.Where(o => gone.Contains((string)o!["component"]!)).ToList()) objs.Remove(o);
            if (graph["edges"] is JsonArray edges)
            {
                foreach (var e in edges.Where(e => e!.ToJsonString() is var s && gone.Any(g => s.Contains($"\"{g}\"", StringComparison.Ordinal))).ToList()) edges.Remove(e);
            }
            foreach (var (k, _) in reps.Where(r => goneObjects.Contains((string)r.Value!["object"]!)).ToList()) reps.Remove(k);
        }
        File.WriteAllText(Stage("system_graph.json"), graph.ToJsonString(ViJson.Options));
        File.WriteAllText(Stage("index.json"), index.ToJsonString());

        // Tokenizer files from the new folder; ids in the configs by token text.
        foreach (string name in TokenizerRemap.TokenizerFiles.Append("chat_template.jinja"))
        {
            string from = Path.Combine(TokenizerDir, name);
            if (File.Exists(from))
            {
                if (!File.Exists(Path.Combine(target, name))) created.Add(name);
                File.Copy(from, Stage(name), overwrite: true);
            }
        }
        var notes = new List<string>();
        foreach (string name in new[] { "generation_config.json", "config.json", "source_config.json" })
        {
            string inContainer = Path.Combine(target, name);
            string inTokenizer = Path.Combine(TokenizerDir, name);
            if (!File.Exists(inContainer) && !(name == "generation_config.json" && File.Exists(inTokenizer)))
            {
                continue;
            }
            var fromTokenizer = File.Exists(inTokenizer) ? JsonNode.Parse(File.ReadAllText(inTokenizer))!.AsObject() : null;
            JsonObject node;
            if (!File.Exists(inContainer))
            {
                created.Add(name);
                node = fromTokenizer!;
            }
            else
            {
                node = JsonNode.Parse(File.ReadAllText(inContainer))!.AsObject();
                RemapIds(node, fromTokenizer, name, notes);
                if (name != "generation_config.json")
                {
                    SetVocab(node);
                }
            }
            File.WriteAllText(Stage(name), node.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        }

        // Swap the staged files in.
        string? undo = null;
        if (Options.InPlace)
        {
            string stamp = Path.Combine(target, TokenizerRemap.UndoDir, DateTime.UtcNow.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture));
            undo = stamp;
            for (int n = 2; Directory.Exists(undo); n++) undo = $"{stamp}-{n}";
            Directory.CreateDirectory(undo);
        }
        var saved = new JsonArray();
        var written = new JsonObject();
        foreach (var (rel, newPath) in replaced)
        {
            string path = Path.Combine(target, rel);
            if (undo is not null && File.Exists(path) && !created.Contains(rel))
            {
                string keep = Path.Combine(undo, rel);
                Directory.CreateDirectory(Path.GetDirectoryName(keep)!);
                File.Move(path, keep);
                saved.Add(rel);
            }
            File.Move(newPath, path, overwrite: true);
            written[rel.Replace('\\', '/')] = TokenizerRemap.HashFile(path);
        }
        string reportPath = Path.Combine(target, TokenizerRemap.ReportFile);
        if (undo is not null && File.Exists(reportPath))
        {
            File.Move(reportPath, Path.Combine(undo, TokenizerRemap.ReportFile));
            saved.Add(TokenizerRemap.ReportFile);
        }
        else if (undo is not null)
        {
            created.Add(TokenizerRemap.ReportFile);
        }
        var report = Report(replaced.Select(r => r.Rel.Replace('\\', '/')).ToList(), undo);
        if (notes.Count > 0)
        {
            report["notes"] = new JsonArray(notes.Select(n => (JsonNode)n).ToArray());
        }
        File.WriteAllText(reportPath, report.ToJsonString(new JsonSerializerOptions { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));
        if (undo is not null)
        {
            File.WriteAllText(Path.Combine(undo, "undo.json"), new JsonObject
            {
                ["saved"] = saved,
                ["created"] = new JsonArray(created.Distinct().Select(c => (JsonNode)c).ToArray()),
                ["written"] = written,
            }.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        }
        return report;
    }

    private static void CopyContainer(string from, string to)
    {
        Directory.CreateDirectory(to);
        foreach (var file in Directory.EnumerateFiles(from, "*", SearchOption.AllDirectories))
        {
            string rel = Path.GetRelativePath(from, file);
            string top = rel.Split(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)[0];
            if (top is "kv-cache" or TokenizerRemap.UndoDir or TokenizerRemap.ReportFile)
            {
                continue;
            }
            string target = Path.Combine(to, rel);
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.Copy(file, target);
        }
    }

    /// <summary>A segment of the embedding or head at the new size: rows of the old vocabulary copied as stored,
    /// new rows initialised; every other tensor copied.</summary>
    private SegmentWriteResult RewriteSegment(string path, string newPath, string representation, Random rng)
    {
        var tensors = new List<NamedTensorData>();
        using (var file = SegmentFile.Open(path))
        {
            foreach (var t in file.Header.Tensors)
            {
                byte[] bytes = file.ReadBytes(t.Name, SegmentRead.Once);
                var dtype = DtypeExtensions.FromLabel(t.Dtype);
                bool rows = t.Shape.Length >= 1 && t.Shape[0] == OldRows && (t.Shape.Length == 1 || t.Shape[1] == Hidden);
                if (!rows)
                {
                    tensors.Add(new NamedTensorData { Name = t.Name, Dtype = dtype, Shape = t.Shape, Data = bytes });
                    continue;
                }
                int width = t.Shape.Length == 1 ? 1 : Hidden;
                int size = dtype == Dtype.F32 ? 4 : 2;
                int rowBytes = width * size;
                float[]? widened = null;
                var outBytes = new byte[(long)Rows * rowBytes];
                // Random rows as create-model initialises them (Xavier uniform over the new table); a vector of
                // one value per token (a bias) starts at zero.
                float scale = MathF.Sqrt(6.0f / (Rows + width));
                for (int r = 0; r < Rows; r++)
                {
                    int src = Options.Fresh ? -1 : Source[r];
                    if (src >= 0)
                    {
                        Buffer.BlockCopy(bytes, src * rowBytes, outBytes, r * rowBytes, rowBytes);
                        continue;
                    }
                    var row = new float[width];
                    if (!Options.Fresh && Options.Init != "random" && Constituents.TryGetValue(r, out var parts))
                    {
                        widened ??= BitPattern.WidenToF32(dtype, bytes);
                        var use = Options.Init switch { "first" => parts[..1], "last" => parts[^1..], _ => parts };
                        foreach (int p in use)
                        {
                            for (int j = 0; j < width; j++) row[j] += widened[(long)p * width + j];
                        }
                        for (int j = 0; j < width; j++) row[j] /= use.Length;
                    }
                    else if (width > 1)
                    {
                        for (int j = 0; j < width; j++) row[j] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
                    }
                    Encode(row, dtype, outBytes.AsSpan(r * rowBytes, rowBytes));
                }
                long[] shape = t.Shape.Length == 1 ? [Rows] : [Rows, Hidden];
                tensors.Add(new NamedTensorData { Name = t.Name, Dtype = dtype, Shape = shape, Data = outBytes });
            }
        }
        return SegmentWriter.Write(newPath, representation, tensors);
    }

    private static void Encode(float[] row, Dtype dtype, Span<byte> into)
    {
        for (int j = 0; j < row.Length; j++)
        {
            switch (dtype)
            {
                case Dtype.F32:
                    BitConverter.TryWriteBytes(into.Slice(j * 4, 4), row[j]);
                    break;
                case Dtype.BF16:
                    uint u = (uint)BitConverter.SingleToInt32Bits(row[j]);
                    BitConverter.TryWriteBytes(into.Slice(j * 2, 2), (ushort)((u + 0x7FFF + ((u >> 16) & 1)) >> 16));
                    break;
                default:
                    BitConverter.TryWriteBytes(into.Slice(j * 2, 2), (Half)row[j]);
                    break;
            }
        }
    }

    /// <summary>Sets <c>vocab_size</c> where a model config holds it (at the top and in a text config).</summary>
    private void SetVocab(JsonObject node)
    {
        foreach (var o in new[] { node, node["text_config"] as JsonObject })
        {
            if (o?["vocab_size"] is not null)
            {
                o["vocab_size"] = Rows;
            }
        }
    }

    /// <summary>Every <c>…token_id</c> field (a number or a list) re-mapped by token text; an id whose token
    /// is gone takes the new tokenizer's value for that field when it has one, and is otherwise left and noted.</summary>
    private void RemapIds(JsonObject node, JsonObject? fromTokenizer, string file, List<string> notes)
    {
        var newByKey = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var (id, key) in NewKeys) newByKey.TryAdd(key, id);
        int? Map(int old) => !Options.Fresh && OldKeys is not null && OldKeys.TryGetValue(old, out var key) && newByKey.TryGetValue(key, out int id) ? id : null;
        foreach (var o in new[] { node, node["text_config"] as JsonObject })
        {
            if (o is null) continue;
            foreach (var (name, value) in o.ToList())
            {
                if (!name.EndsWith("token_id", StringComparison.Ordinal) || value is null)
                {
                    continue;
                }
                JsonNode? replacement = null;
                bool lost = false;
                if (value is JsonArray list)
                {
                    var mapped = new JsonArray();
                    foreach (var item in list)
                    {
                        if (item is JsonValue v && v.TryGetValue(out int old) && Map(old) is { } id) mapped.Add(id);
                        else lost = true;
                    }
                    replacement = mapped;
                }
                else if (value is JsonValue v && v.TryGetValue(out int old))
                {
                    if (Map(old) is { } id) replacement = id;
                    else lost = true;
                }
                if (lost && fromTokenizer?[name] is { } given)
                {
                    replacement = given.DeepClone();
                    lost = false;
                }
                if (lost)
                {
                    notes.Add($"{file}: {name} names a token the new tokenizer does not have; left as it was");
                    continue;
                }
                if (replacement is not null)
                {
                    o[name] = replacement;
                }
            }
        }
    }
}
