using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Hf.TokenizerBuild;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Merge;

/// <summary>How <see cref="NgramEmbed.Build"/> makes a hashed n-gram embedding for a model.</summary>
public sealed class NgramEmbedOptions
{
    /// <summary>The text the table is sized and started from: files (plain text or JSONL).</summary>
    public required IReadOnlyList<string> Data { get; init; }

    /// <summary>The decoder layer (0-based) it joins the residual before; the second layer by default, as in Qwen4.</summary>
    public int Layer { get; init; } = 1;

    /// <summary>The largest n-gram: 2…N-grams are hashed.</summary>
    public int NgramSize { get; init; } = 3;

    public int HeadsPerNgram { get; init; } = 4;

    /// <summary>Width of one token's concatenated n-gram embedding (all heads).</summary>
    public int EmbedDim { get; init; } = 512;

    public int ConvKernel { get; init; } = 4;

    /// <summary>Rows per hash head; null sizes them from the corpus's distinct n-grams.</summary>
    public long? RowsPerHead { get; init; }

    /// <summary>The sizing's ceiling on rows per head, when the corpus says more.</summary>
    public long MaxRowsPerHead { get; init; } = 1_000_000;

    /// <summary>The document separator: an n-gram never reaches back across it. Null reads the
    /// tokenizer config's <c>eos_token</c>.</summary>
    public string? Eos { get; init; }

    public long? SampleBytes { get; init; }

    public int Seed { get; init; } = 1234;

    /// <summary>F32 (the default, for training) or BF16 for the table.</summary>
    public Dtype TableDtype { get; init; } = Dtype.F32;

    /// <summary>Standard deviation of the value projection's start (times 1/√width); zero, the default,
    /// leaves the model's outputs unchanged until the embedding is trained.</summary>
    public float ValueInit { get; init; }

    /// <summary>Replace an n-gram embedding added here before.</summary>
    public bool Replace { get; init; }

    public Action<string>? Progress { get; init; }
}

/// <summary>What a build did.</summary>
public sealed record NgramEmbedReport(
    string Container, int Layer, int NgramSize, int Heads, int EmbedDim, long RowsPerHead, long TableRows, long TableBytes,
    long Documents, long Tokens, IReadOnlyList<long> Distinct, IReadOnlyList<double> RowsFilled, string TokenizerSha256, int Eos);

/// <summary>
/// A hashed n-gram embedding for any model (docs/ngram-embedding.md): the operator Qwen4 ships with on its
/// second layer, sized and started from a corpus and attached as an object of its own. 2…N-gram ids are hashed
/// to rows of a table; the rows are projected to a value and a key, the normalised residual gates the value, a
/// dilated causal conv adds local context, and the result joins the residual before the layer reads it.
///
/// <para>The table is started from the corpus: a row holds the mean of what follows the n-grams that hash to
/// it (the next token's embedding through a fixed random projection, a row's slice per head), normalised. The
/// value projection starts at zero, so the model's outputs are unchanged until the embedding is trained
/// (<c>amql-cli train --train-only '\.ple\.'</c>). The table records the tokenizer it was hashed with; a
/// container whose tokenizer changed refuses it until it is rebuilt or re-mapped.</para>
/// </summary>
public static class NgramEmbed
{
    public const string ObjectSuffix = ".ngram_embedding";

    /// <summary>Elements per table shard (each shard is a training parameter of its own).</summary>
    private const long ShardElements = 1L << 27;

    public static NgramEmbedReport Build(string containerDir, NgramEmbedOptions o)
    {
        containerDir = Path.GetFullPath(containerDir);
        if (o.NgramSize is < 2 or > 16)
        {
            throw new MergeException($"n-gram size {o.NgramSize}: 2 to 16");
        }
        int heads = (o.NgramSize - 1) * o.HeadsPerNgram;
        if (o.HeadsPerNgram < 1 || o.EmbedDim % heads != 0)
        {
            throw new MergeException($"the embedding width {o.EmbedDim} does not split over {heads} hash heads");
        }
        if (o.ConvKernel < 1)
        {
            throw new MergeException("the conv kernel needs at least one tap");
        }
        if (o.TableDtype is not (Dtype.F32 or Dtype.BF16))
        {
            throw new MergeException("the table is stored F32 or BF16");
        }
        string tokenizerFile = Path.Combine(containerDir, "tokenizer.json");
        if (!File.Exists(tokenizerFile))
        {
            throw new MergeException("the container has no tokenizer.json: the table's rows are hashed from its token ids");
        }
        var tokenizer = HfTokenizer.FromTokenizerFile(tokenizerFile);
        string tokenizerHash = Planner.NgramTokenizerHash(tokenizerFile);
        int eos = ResolveEos(containerDir, tokenizer, o.Eos);

        var container = Vindex3Container.Open(containerDir);
        var store = container.CreateOperandStore();
        try
        {
            var graph = container.Graph ?? throw new MergeException("the container records no system graph");
            var component = graph.Components.FirstOrDefault(c => c.Role == ComponentRole.PrimaryText)
                ?? throw new MergeException("the system graph has no primary text component");
            string objectId = component.Id + ObjectSuffix;
            bool attached = graph.Objects.Any(x => x.Id == objectId);
            if (component.Execution?.NgramEmbedding is not null && !attached)
            {
                throw new MergeException("the model ships with an n-gram embedding of its own; this build adds one to a model without");
            }
            if (attached && !o.Replace)
            {
                throw new MergeException("the container has an n-gram embedding added already: --replace builds a new one in its place");
            }
            if (component.Execution?.HyperConnections is not null)
            {
                throw new MergeException("a multi-stream gated residual takes the embedding its checkpoint ships with; adding one is built for a plain residual");
            }
            var plan = Planner.Plan(container, component.Id, store);
            if (o.Layer < 0 || o.Layer >= plan.Layers.Count)
            {
                throw new MergeException($"layer {o.Layer}: the model has layers 0 to {plan.Layers.Count - 1}");
            }
            if (plan.RunsByVisit)
            {
                throw new MergeException("the model runs by visit schedule (a depth loop or block residual): the n-gram embedding is not judged there");
            }
            var embedOp = plan.Embedding ?? throw new MergeException("the model has no token embedding");
            int hidden = plan.HiddenSize, vocab = embedOp.VocabSize;
            var spec = plan.Layers[o.Layer].PreAttentionNorm;
            float offset = spec?.WeightOffset ?? 0f;

            // ── the corpus, tokenized: documents, each from the separator's history ──
            var docs = Tokenize(tokenizer, o, out long tokens);
            o.Progress?.Invoke($"{docs.Count} documents, {tokens} tokens");

            // ── sizing: the distinct n-grams of each order ──
            var distinct = new long[o.NgramSize - 1];
            for (int order = 2; order <= o.NgramSize; order++)
            {
                var seen = new HashSet<ulong>();
                foreach (var doc in docs)
                {
                    for (int t = 0; t < doc.Length; t++)
                    {
                        ulong gram = (ulong)order;
                        for (int s = 0; s < order; s++)
                        {
                            int at = t - s;
                            gram = NgramHashing.Splitmix64(gram ^ (ulong)(uint)(at >= 0 ? doc[at] : eos));
                        }
                        seen.Add(gram);
                    }
                }
                distinct[order - 2] = seen.Count;
            }
            long rowsPerHead = o.RowsPerHead ?? Math.Clamp(distinct.Max(), 4096, o.MaxRowsPerHead);
            var surface = new NgramEmbeddingSurface
            {
                Layers = [o.Layer],
                NgramSize = o.NgramSize,
                HeadsPerNgram = o.HeadsPerNgram,
                VocabSizeBase = rowsPerHead,
                VocabSizeDivisor = 512,
                Seed = o.Seed,
                EmbedDim = o.EmbedDim,
                ConvKernel = o.ConvKernel,
                EosTokenId = eos,
                VocabSize = vocab,
                Shards = 1,   // set below, once the layout says how many rows
                TokenizerSha256 = tokenizerHash,
            };
            var layout = NgramHashing.For(surface, 0);
            int rowWidth = o.EmbedDim / heads;
            long tableRows = layout.PaddedRows;
            if (tableRows * rowWidth > int.MaxValue - 64)
            {
                throw new MergeException($"{tableRows} rows of {rowWidth} is more than this build starts in memory: fewer rows per head or a narrower embedding");
            }
            long shardRows = Math.Max(1, ShardElements / rowWidth);
            int shards = checked((int)((tableRows + shardRows - 1) / shardRows));
            surface = new NgramEmbeddingSurface
            {
                Layers = surface.Layers, NgramSize = surface.NgramSize, HeadsPerNgram = surface.HeadsPerNgram,
                VocabSizeBase = surface.VocabSizeBase, VocabSizeDivisor = surface.VocabSizeDivisor, Seed = surface.Seed,
                EmbedDim = surface.EmbedDim, ConvKernel = surface.ConvKernel, EosTokenId = surface.EosTokenId,
                VocabSize = surface.VocabSize, Shards = shards, TokenizerSha256 = surface.TokenizerSha256,
            };
            o.Progress?.Invoke($"distinct n-grams {string.Join(", ", distinct.Select((d, i) => $"{i + 2}-grams {d}"))}; " +
                               $"{heads} heads of {rowsPerHead}+ rows, {tableRows} rows of {rowWidth} in {shards} shard(s)");

            // ── the rows: the mean of what follows, through a fixed random projection ──
            var embedTable = store.ResolveWidened(embedOp.Table.ObjectId, embedOp.Table.TensorName).Values;
            var rng = new Random(o.Seed);
            var projection = new float[(long)o.EmbedDim * hidden];   // [embedDim, hidden], N(0, 1/hidden)
            float sd = 1f / MathF.Sqrt(hidden);
            for (long i = 0; i < projection.LongLength; i++)
            {
                projection[i] = Gaussian(rng) * sd;
            }
            var projected = new Dictionary<int, float[]>();
            float[] Projected(int token)
            {
                if (projected.TryGetValue(token, out var p))
                {
                    return p;
                }
                p = new float[o.EmbedDim];
                if (token >= 0 && (long)token * hidden < embedTable.LongLength)
                {
                    var e = embedTable.AsSpan((int)((long)token * hidden), hidden);
                    for (int d = 0; d < o.EmbedDim; d++)
                    {
                        var w = projection.AsSpan((int)((long)d * hidden), hidden);
                        float sum = 0;
                        for (int k = 0; k < hidden; k++)
                        {
                            sum += w[k] * e[k];
                        }
                        p[d] = sum;
                    }
                }
                projected[token] = p;
                return p;
            }
            var sums = new float[tableRows * rowWidth];
            var counts = new int[tableRows];
            Span<long> ids = stackalloc long[heads];
            foreach (var doc in docs)
            {
                var hist = new int[o.NgramSize - 1 + doc.Length];
                Array.Fill(hist, eos, 0, o.NgramSize - 1);
                doc.CopyTo(hist, o.NgramSize - 1);
                for (int t = 0; t + 1 < doc.Length; t++)
                {
                    int at = o.NgramSize - 1 + t;
                    NgramHashing.Rows(layout, surface, hist.AsSpan(0, at), hist[at], ids);
                    var next = Projected(doc[t + 1]);
                    for (int h = 0; h < heads; h++)
                    {
                        long row = ids[h];
                        counts[row]++;
                        var dst = sums.AsSpan((int)(row * rowWidth), rowWidth);
                        var src = next.AsSpan(h * rowWidth, rowWidth);
                        for (int k = 0; k < rowWidth; k++)
                        {
                            dst[k] += src[k];
                        }
                    }
                }
            }
            var filled = new double[heads];
            for (int h = 0; h < heads; h++)
            {
                long used = 0;
                for (long r = layout.HeadOffsets[h]; r < layout.HeadOffsets[h] + layout.HeadVocabSizes[h]; r++)
                {
                    if (counts[r] > 0)
                    {
                        used++;
                    }
                }
                filled[h] = (double)used / layout.HeadVocabSizes[h];
            }
            for (long r = 0; r < tableRows; r++)
            {
                if (counts[r] == 0)
                {
                    continue;
                }
                var row = sums.AsSpan((int)(r * rowWidth), rowWidth);
                double ss = 0;
                for (int k = 0; k < rowWidth; k++)
                {
                    ss += (double)row[k] * row[k];
                }
                float scale = ss > 0 ? (float)(1.0 / Math.Sqrt(ss / rowWidth)) : 0f;
                for (int k = 0; k < rowWidth; k++)
                {
                    row[k] *= scale;
                }
            }

            // ── the tensors: the table's shards, the projections, the norms, the conv ──
            string prefix = $"{o.Layer}.ple.";
            var tensors = new List<NamedTensorData>();
            for (int s = 0; s < shards; s++)
            {
                long from = s * shardRows, rows = Math.Min(shardRows, tableRows - from);
                tensors.Add(Tensor($"{prefix}ple_embedding.ngram_embedding.shard_{s}.weight", sums.AsSpan((int)(from * rowWidth), (int)(rows * rowWidth)),
                    [rows, rowWidth], o.TableDtype));
            }
            var key = new float[(long)hidden * o.EmbedDim];
            float keySd = 1f / MathF.Sqrt(o.EmbedDim);
            for (long i = 0; i < key.LongLength; i++)
            {
                key[i] = Gaussian(rng) * keySd;
            }
            tensors.Add(Tensor(prefix + "key_proj.weight", key, [hidden, o.EmbedDim], Dtype.F32));
            var value = new float[(long)hidden * o.EmbedDim];
            for (long i = 0; o.ValueInit != 0 && i < value.LongLength; i++)
            {
                value[i] = Gaussian(rng) * o.ValueInit * keySd;
            }
            tensors.Add(Tensor(prefix + "value_proj.weight", value, [hidden, o.EmbedDim], Dtype.F32));
            var gain = Enumerable.Repeat(1f - offset, hidden).ToArray();   // a gain of one under the model's norm offset
            foreach (string norm in new[] { "norm_key.weight", "norm_query.weight", "norm_conv.weight" })
            {
                tensors.Add(Tensor(prefix + norm, gain, [hidden], Dtype.F32));
            }
            tensors.Add(Tensor(prefix + "conv1d.weight", new float[(long)hidden * o.ConvKernel], [hidden, 1, o.ConvKernel], Dtype.F32));

            var obj = new LogicalObject
            {
                Id = objectId, Component = component.Id, Kind = ObjectKind.NgramEmbedding,
                SourceBindings = [new SourceBinding { Artifact = "ngram-embed", TensorPrefix = prefix.TrimEnd('.'), Tensors = tensors.Count, Bytes = tensors.Sum(t => t.PayloadLength) }],
                Representations = [new Representation { Encoding = container.Index.Representations[container.CanonicalRepresentationId(DecoderStackOf(graph, component.Id))].Encoding, Fidelity = Fidelity.Canonical }],
            };
            store.Dispose();
            var report = Attach.Write(containerDir, container, [], [(obj, tensors)],
                [$"an n-gram embedding on layer {o.Layer}: {heads} heads, {tableRows} rows"]);
            SetSurface(containerDir, component.Id, surface);
            return new NgramEmbedReport(containerDir, o.Layer, o.NgramSize, heads, o.EmbedDim, rowsPerHead, tableRows, report.PayloadBytes,
                docs.Count, tokens, distinct, filled, tokenizerHash, eos);
        }
        finally
        {
            store.Dispose();
            container.Dispose();
        }
    }

    /// <summary>Takes out an n-gram embedding added here: its object, segment and surface.</summary>
    public static string Remove(string containerDir)
    {
        containerDir = Path.GetFullPath(containerDir);
        string graphFile = Path.Combine(containerDir, "system_graph.json"), indexFile = Path.Combine(containerDir, "index.json");
        var graph = JsonNode.Parse(File.ReadAllText(graphFile))!.AsObject();
        var index = JsonNode.Parse(File.ReadAllText(indexFile))!.AsObject();
        var objects = graph["objects"]!.AsArray();
        var obj = objects.FirstOrDefault(x => (string?)x!["kind"] == "ngram_embedding")
            ?? throw new MergeException("the container has no n-gram embedding added here (one a checkpoint ships with stays)");
        string objectId = (string)obj["id"]!, componentId = (string)obj["component"]!;
        objects.Remove(obj);
        var component = graph["components"]!.AsArray().First(c => (string?)c!["id"] == componentId)!;
        component["execution"]!.AsObject().Remove("ngram_embedding");
        var representations = index["representations"]!.AsObject();
        var segments = new List<string>();
        foreach (var (k, v) in representations.ToList())
        {
            if ((string?)v!["object"] == objectId)
            {
                segments.Add((string)v["segment"]!);
                representations.Remove(k);
            }
        }
        foreach (string segment in segments)
        {
            index["segments"]!.AsObject().Remove(segment.EndsWith(".bin", StringComparison.Ordinal) ? segment[..^4] : segment);
        }
        Replace(graphFile, graph.ToJsonString());
        Replace(indexFile, index.ToJsonString());
        foreach (string segment in segments)
        {
            File.Delete(Path.Combine(containerDir, segment));
        }
        return objectId;
    }

    /// <summary>
    /// The table re-hashed for a new tokenizer (<see cref="TokenizerRemap"/>): over the data, each new-token
    /// n-gram's row (per head) becomes the mean of the old table's row (same head) at the old token that ends
    /// at or before the same byte, so what the rows learned follows the text, not the ids. Rows no n-gram of
    /// the data reaches are zero. The projections, norms and conv are kept; the surface takes the new
    /// vocabulary, document separator and tokenizer hash. Returns the object's tensors and the surface.
    /// </summary>
    internal static (List<NamedTensorData> Tensors, NgramEmbeddingSurface Surface, double Filled, long Positions) Rehash(
        string containerDir, string objectId, NgramEmbeddingSurface old, HfTokenizer oldTok, HfTokenizer newTok, string newHash,
        int newVocab, int newEos, IReadOnlyList<string> data, long? sampleBytes, IReadOnlyList<string> hardSplitters, Action<string>? log)
    {
        var surface = new NgramEmbeddingSurface
        {
            Layers = old.Layers, NgramSize = old.NgramSize, HeadsPerNgram = old.HeadsPerNgram, VocabSizeBase = old.VocabSizeBase,
            VocabSizeDivisor = old.VocabSizeDivisor, Seed = old.Seed, EmbedDim = old.EmbedDim, ConvKernel = old.ConvKernel,
            EosTokenId = newEos, VocabSize = newVocab, Shards = old.Shards, TokenizerSha256 = newHash,
        };
        if (old.Layers.Count != 1)
        {
            throw new MergeException("re-hashing an n-gram embedding on more than one layer is not built");
        }
        int n = old.NgramSize, heads = old.NgramHeads, rowWidth = old.EmbedDim / heads;
        var oldLayout = NgramHashing.For(old, 0);
        var newLayout = NgramHashing.For(surface, 0);
        string prefix = $"{old.Layers[0]}.ple.";
        string Shard(int i) => $"{prefix}ple_embedding.ngram_embedding.shard_{i}.weight";

        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var names = store.TensorNames(objectId);
        long tableRows = oldLayout.PaddedRows;
        if (tableRows * rowWidth > int.MaxValue - 64)
        {
            throw new MergeException("the table is larger than this build re-hashes in memory");
        }
        var oldTable = new float[tableRows * rowWidth];
        var shardRows = new long[old.Shards];
        var shardDtype = new Dtype[old.Shards];
        long at = 0;
        for (int s = 0; s < old.Shards; s++)
        {
            var w = store.ResolveWidened(objectId, Shard(s), SegmentRead.Once);
            w.Values.CopyTo(oldTable.AsSpan((int)(at * rowWidth)));
            shardRows[s] = w.Shape[0];
            shardDtype[s] = w.Dtype;
            at += w.Shape[0];
        }

        var oldBytes = new Dictionary<int, int>();
        var newBytes = new Dictionary<int, int>();
        int Bytes(HfTokenizer tok, Dictionary<int, int> cache, int id)
        {
            if (!cache.TryGetValue(id, out int b))
            {
                cache[id] = b = tok.DecodeBytes([id], skipSpecialTokens: false).Length;
            }
            return b;
        }
        var sums = new float[tableRows * rowWidth];
        var counts = new int[tableRows];
        Span<long> oldRows = stackalloc long[heads];
        Span<long> newRows = stackalloc long[heads];
        long positions = 0, mapped = 0;
        int oldEos = old.EosTokenId;
        foreach (string doc in TokenizerCorpus.Documents(data, sampleBytes, hardSplitters))
        {
            var o = oldTok.EncodeToIds(doc).ToArray();
            var m = newTok.EncodeToIds(doc).ToArray();
            if (o.Length == 0 || m.Length == 0)
            {
                continue;
            }
            var oh = new int[n - 1 + o.Length];
            Array.Fill(oh, oldEos, 0, n - 1);
            o.CopyTo(oh, n - 1);
            var nh = new int[n - 1 + m.Length];
            Array.Fill(nh, newEos, 0, n - 1);
            m.CopyTo(nh, n - 1);
            long oldEnd = 0, newEnd = 0;
            int i = -1;   // the last old token ending at or before the new token's end
            long nextOldEnd = Bytes(oldTok, oldBytes, o[0]);
            for (int j = 0; j < m.Length; j++)
            {
                newEnd += Bytes(newTok, newBytes, m[j]);
                while (i + 1 < o.Length && nextOldEnd <= newEnd)
                {
                    i++;
                    oldEnd = nextOldEnd;
                    nextOldEnd = i + 1 < o.Length ? oldEnd + Bytes(oldTok, oldBytes, o[i + 1]) : long.MaxValue;
                }
                positions++;
                if (i < 0)
                {
                    continue;
                }
                mapped++;
                NgramHashing.Rows(oldLayout, old, oh.AsSpan(0, n - 1 + i), oh[n - 1 + i], oldRows);
                NgramHashing.Rows(newLayout, surface, nh.AsSpan(0, n - 1 + j), nh[n - 1 + j], newRows);
                for (int h = 0; h < heads; h++)
                {
                    var src = oldTable.AsSpan((int)(oldRows[h] * rowWidth), rowWidth);
                    var dst = sums.AsSpan((int)(newRows[h] * rowWidth), rowWidth);
                    for (int k = 0; k < rowWidth; k++)
                    {
                        dst[k] += src[k];
                    }
                    counts[newRows[h]]++;
                }
            }
        }
        long used = 0;
        for (long r = 0; r < tableRows; r++)
        {
            if (counts[r] == 0)
            {
                continue;
            }
            used++;
            float inv = 1f / counts[r];
            var row = sums.AsSpan((int)(r * rowWidth), rowWidth);
            for (int k = 0; k < rowWidth; k++)
            {
                row[k] *= inv;
            }
        }
        log?.Invoke($"n-gram embedding re-hashed: {mapped} of {positions} positions aligned, {used} of {tableRows} rows reached");

        var tensors = new List<NamedTensorData>();
        var shardNames = Enumerable.Range(0, old.Shards).Select(Shard).ToHashSet();
        at = 0;
        foreach (string name in names)
        {
            if (shardNames.Contains(name))
            {
                continue;
            }
            var t = store.Resolve(objectId, name, SegmentRead.Once);
            tensors.Add(new NamedTensorData { Name = name, Dtype = t.Dtype, Shape = t.Shape, Data = t.Payload });
        }
        for (int s = 0; s < old.Shards; s++)
        {
            tensors.Insert(s, Tensor(Shard(s), sums.AsSpan((int)(at * rowWidth), (int)(shardRows[s] * rowWidth)), [shardRows[s], rowWidth],
                shardDtype[s] == Dtype.BF16 ? Dtype.BF16 : Dtype.F32));
            at += shardRows[s];
        }
        return (tensors, surface, (double)used / tableRows, positions);
    }

    /// <summary>Writes the surface into the component's execution, replacing one there.</summary>
    internal static void SetSurface(string containerDir, string componentId, NgramEmbeddingSurface surface)
    {
        string graphFile = Path.Combine(containerDir, "system_graph.json");
        var graph = JsonNode.Parse(File.ReadAllText(graphFile))!.AsObject();
        var component = graph["components"]!.AsArray().First(c => (string?)c!["id"] == componentId)!;
        component["execution"]!.AsObject()["ngram_embedding"] = JsonSerializer.SerializeToNode(surface, ViJson.Options);
        Replace(graphFile, graph.ToJsonString());
    }

    private static string DecoderStackOf(SystemGraph graph, string componentId) =>
        graph.Objects.First(x => x.Component == componentId && x.Kind == ObjectKind.DecoderStack).Id;

    /// <summary>The corpus's documents as token ids.</summary>
    internal static List<int[]> Tokenize(HfTokenizer tokenizer, NgramEmbedOptions o, out long tokens)
    {
        var texts = TokenizerCorpus.Documents(o.Data, o.SampleBytes, ["\n"]).ToList();
        var docs = new int[texts.Count][];
        Parallel.For(0, texts.Count, new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, Environment.ProcessorCount / 4) },
            i => docs[i] = tokenizer.EncodeToIds(texts[i]).ToArray());
        tokens = docs.Sum(d => (long)d.Length);
        return docs.Where(d => d.Length > 0).ToList();
    }

    /// <summary>The document separator: a token id, a token's text, or the tokenizer config's <c>eos_token</c>.</summary>
    internal static int ResolveEos(string tokenizerDir, HfTokenizer tokenizer, string? given)
    {
        string? text = given;
        if (text is null)
        {
            string config = Path.Combine(tokenizerDir, "tokenizer_config.json");
            if (File.Exists(config) && JsonNode.Parse(File.ReadAllText(config))?["eos_token"] is { } e)
            {
                text = e is JsonObject eo ? (string?)eo["content"] : (string?)e;
            }
        }
        if (text is null)
        {
            throw new MergeException("the tokenizer config names no eos_token: give the document separator with --eos <token or id>");
        }
        if (int.TryParse(text, out int id))
        {
            return id;
        }
        return tokenizer.AddedTokenId(text) ?? throw new MergeException($"'{text}' is not one of the tokenizer's added tokens: give --eos <token or id>");
    }

    private static NamedTensorData Tensor(string name, ReadOnlySpan<float> values, long[] shape, Dtype dtype)
    {
        byte[] bytes;
        if (dtype == Dtype.BF16)
        {
            bytes = new byte[values.Length * 2];
            for (int i = 0; i < values.Length; i++)
            {
                uint u = BitConverter.SingleToUInt32Bits(values[i]);
                ushort b = (ushort)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);   // round to nearest even
                bytes[2 * i] = (byte)b;
                bytes[2 * i + 1] = (byte)(b >> 8);
            }
        }
        else
        {
            bytes = new byte[values.Length * 4];
            System.Runtime.InteropServices.MemoryMarshal.AsBytes(values).CopyTo(bytes);
        }
        return new NamedTensorData { Name = name, Dtype = dtype, Shape = shape, Data = bytes };
    }

    private static float Gaussian(Random rng)
    {
        double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble();
        return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
    }

    private static void Replace(string path, string text)
    {
        File.WriteAllText(path + ".new", text);
        File.Move(path + ".new", path, overwrite: true);
    }
}
