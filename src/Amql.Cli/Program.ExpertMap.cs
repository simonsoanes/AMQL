using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// ── what each expert of a routed model is for, and what a hint about it changes (docs/expert-hints.md) ──

internal static partial class Program
{
    private sealed record ExpertAsk(string Kind, string Concept, int Number, string Prompt);

    private static List<ExpertAsk> ExpertAsks(string? file)
    {
        using var stream = file is null ? typeof(Program).Assembly.GetManifestResourceStream("Amql.Cli.expert-concepts.json")! : File.OpenRead(file);
        using var doc = JsonDocument.Parse(stream);
        var root = doc.RootElement;
        List<string> List(string key) => root.TryGetProperty(key, out var a) ? a.EnumerateArray().Select(v => v.GetString()!).ToList() : [];
        IEnumerable<JsonProperty> Each(string key) => root.TryGetProperty(key, out var a) ? a.EnumerateObject() : [];
        var asks = new List<ExpertAsk>();
        foreach (var s in Each("subjects"))
        {
            int n = 0;
            foreach (var topic in s.Value.EnumerateArray())
            {
                string about = topic.GetString()!;
                asks.Add(new("subject", s.Name, n, (n % 2 == 0 ? "Explain in depth, in plain paragraphs: " : "Write an encyclopaedia passage about ") + about + "."));
                n++;
            }
        }
        foreach (var s in Each("code"))
        {
            asks.AddRange(List("codeTasks").Select((t, i) => new ExpertAsk("code", s.Name, i, $"Write {s.Value.GetString()} code that {t}. Give the code alone.")));
        }
        foreach (var s in Each("languages"))
        {
            asks.AddRange(List("languageTasks").Select((t, i) => new ExpertAsk("language", s.Name, i, $"Write three paragraphs in {s.Value.GetString()} about {t}. Use {s.Value.GetString()} only.")));
        }
        foreach (var s in Each("forms"))
        {
            string shape = s.Value[0].GetString()!;
            asks.AddRange(List("formTopics").Select((t, i) => new ExpertAsk("form", s.Name, i, "Write " + string.Format(CultureInfo.InvariantCulture, shape, t) + ".")));
        }
        return asks;
    }

    /// <summary>
    /// <c>expert-map &lt;container&gt; [--out &lt;dir&gt;] [--from &lt;dir&gt;] [--tokens 160] [--concepts file.json] [--strength 0.5] [--weigh] [--no-attach]</c>:
    /// asks the model about each concept, reads each reply back alone, counts which experts of each routed layer took its tokens, and puts
    /// the map in the container (<see cref="ExpertMap"/>), for requests with <c>"amql": {"experts": ...}</c>. <c>--from</c> makes the map of what
    /// an earlier run counted, without the model. <c>--out</c> keeps the counts: <c>replies.jsonl</c> (concept, ask,
    /// reply) and <c>use.bin</c> (int32: replies, layers, experts; then for each reply layers × experts uint16 counts of the
    /// reply's tokens that picked the expert).
    /// </summary>
    private static int MapExperts(string[] args)
    {
        string containerDir = Arg(args, 0) ?? throw new CliException("expert-map requires a container directory");
        if (OptionValue(args, "--from") is { } counted)
        {
            return AttachExpertMap(containerDir, counted, args);
        }
        string? keep = OptionValue(args, "--out");
        string outDir = keep ?? Path.Combine(Path.GetTempPath(), "amql-expert-map-" + Guid.NewGuid().ToString("n"));
        int tokens = IntOption(args, "--tokens", 160);
        var asks = ExpertAsks(OptionValue(args, "--concepts"));
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var session = new DecodeSession(plan, store);
        var engine = session.DeviceEngine() ?? throw new CliException($"expert-map needs the GPU engine ({session.GpuRefusal})");
        if (engine.ExpertHintRefusal is { } refusal)
        {
            throw new CliException($"expert-map: {refusal}");
        }
        var tokenizer = HfTokenizer.FromTokenizerFile(Path.Combine(containerDir, "tokenizer.json"));
        var template = ChatTemplate.Load(containerDir) ?? throw new CliException("the container has no chat template");
        Directory.CreateDirectory(outDir);

        var clock = Stopwatch.StartNew();
        var heads = asks.Select(a => tokenizer.EncodeToIds(template.Apply(a.Prompt)).ToArray()).ToList();
        var replies = asks.Select(_ => new List<int>()).ToList();
        var ends = new HashSet<int>(new[] { "<|im_end|>", "<|endoftext|>" }.Select(t => tokenizer.EncodeToIds(t)).Where(i => i.Count == 1).Select(i => i[0]));
        int width = GpuEngine.MaxBatch;
        for (int at = 0; at < asks.Count; at += width)
        {
            var group = Enumerable.Range(at, Math.Min(width, asks.Count - at)).ToArray();
            var seqs = group.Select(_ => engine.NewSequence()).ToArray();
            var first = engine.PrefillMany(seqs, group.Select(i => heads[i]).ToArray());
            var next = first.Select(l => Sampler.ArgMax(l)).ToArray();
            var open = group.Select(_ => true).ToArray();
            for (int t = 0; t < tokens && open.Any(o => o); t++)
            {
                for (int s = 0; s < group.Length; s++)
                {
                    open[s] &= !ends.Contains(next[s]);
                    if (open[s])
                    {
                        replies[group[s]].Add(next[s]);
                    }
                }
                engine.StepInPlace(seqs, next);
                for (int s = 0; s < group.Length; s++)
                {
                    next[s] = Sampler.ArgMax(engine.HostLogits(s));
                }
            }
            foreach (var seq in seqs)
            {
                engine.Release(seq);
            }
        }
        Console.WriteLine(FormattableString.Invariant($"asked:     {asks.Count} requests, {replies.Sum(r => r.Count):N0} tokens of reply in {clock.Elapsed.TotalSeconds:F0} s"));

        clock.Restart();
        var routed = engine.RoutedExperts;
        int layers = routed.Count, experts = routed.Max();
        using (var use = new BinaryWriter(File.Create(Path.Combine(outDir, "use.bin"))))
        using (var text = new StreamWriter(Path.Combine(outDir, "replies.jsonl")))
        {
        use.Write(asks.Count);
        use.Write(layers);
        use.Write(experts);
        for (int i = 0; i < asks.Count; i++)
        {
            var counts = ReadRouting(engine, [.. heads[i], .. replies[i]], heads[i].Length, layers, experts);
            foreach (ushort c in counts)
            {
                use.Write(c);
            }
            text.WriteLine(JsonSerializer.Serialize(new { kind = asks[i].Kind, concept = asks[i].Concept, number = asks[i].Number, prompt = asks[i].Prompt, reply = tokenizer.Decode(replies[i]), tokens = replies[i].Count }));
        }
        }
        Console.WriteLine(FormattableString.Invariant($"read:      which experts wrote them, {layers} layers of {experts}, in {clock.Elapsed.TotalSeconds:F0} s"));
        try
        {
            return AttachExpertMap(containerDir, outDir, args);
        }
        finally
        {
            if (keep is null)
            {
                Directory.Delete(outDir, true);   // made above, for this run alone
            }
            else
            {
                Console.WriteLine($"counts:    {outDir}");
            }
        }
    }

    // The map of a run's counts: into the container unless --no-attach, with how well it tells unseen replies apart.
    private static int AttachExpertMap(string containerDir, string counted, string[] args)
    {
        using var bin = new BinaryReader(File.OpenRead(Path.Combine(counted, "use.bin")));
        int replies = bin.ReadInt32(), layers = bin.ReadInt32(), experts = bin.ReadInt32(), size = layers * experts;
        var rows = new List<(string Kind, string Concept, int Number, double[] Use)>();
        foreach (string line in File.ReadLines(Path.Combine(counted, "replies.jsonl")))
        {
            using var doc = JsonDocument.Parse(line);
            var r = doc.RootElement;
            int tokens = r.GetProperty("tokens").GetInt32();
            var use = new double[size];
            for (int i = 0; i < size; i++)
            {
                use[i] = bin.ReadUInt16() / (double)Math.Max(1, tokens);
            }
            if (tokens >= 24)   // a reply cut short says little
            {
                rows.Add((r.GetProperty("kind").GetString()!, r.GetProperty("concept").GetString()!, r.GetProperty("number").GetInt32(), use));
            }
        }
        var concepts = rows.GroupBy(r => r.Concept).Select(g => new Inference.ExpertMap.Concept(g.Key, g.First().Kind)).ToList();
        double[] Mean(IEnumerable<double[]> of)
        {
            var all = of.ToList();
            var mean = new double[size];
            foreach (var u in all)
            {
                for (int i = 0; i < size; i++)
                {
                    mean[i] += u[i] / all.Count;
                }
            }
            return mean;
        }
        float[] Values(Func<(string Kind, string Concept, int Number, double[] Use), bool> from) =>
            Inference.ExpertMap.ValuesOf(concepts.Select(c => Mean(rows.Where(r => r.Concept == c.Name && from(r)).Select(r => r.Use))).ToList(), layers, experts);

        // Three asks in ten kept out: does the map of the rest name what they are about?
        var partial = Values(r => r.Number % 10 < 7);
        var usual = Mean(concepts.Select(c => Mean(rows.Where(r => r.Concept == c.Name && r.Number % 10 < 7).Select(r => r.Use))));
        int right = 0, near = 0, asked = 0;
        foreach (var r in rows.Where(r => r.Number % 10 >= 7))
        {
            var own = Inference.ExpertMap.ValuesOf([r.Use, usual.Select((u, i) => Math.Clamp(2 * u - r.Use[i], 0, 1)).ToArray()], layers, experts).AsSpan(0, size).ToArray();
            var ranked = Enumerable.Range(0, concepts.Count).OrderByDescending(c =>
            {
                double dot = 0, norm = 0;
                for (int i = 0; i < size; i++)
                {
                    dot += (double)own[i] * partial[c * size + i];
                    norm += (double)partial[c * size + i] * partial[c * size + i];
                }
                return dot / Math.Sqrt(Math.Max(norm, 1e-9));
            }).Take(3).Select(c => concepts[c].Name).ToList();
            asked++;
            right += ranked[0] == r.Concept ? 1 : 0;
            near += ranked.Contains(r.Concept) ? 1 : 0;
        }
        string found = FormattableString.Invariant($"on replies kept out of it, the map names the concept {100.0 * right / Math.Max(1, asked):F0}% of the time, and has it in its first three {100.0 * near / Math.Max(1, asked):F0}%");
        Console.WriteLine($"map:       {concepts.Count} concepts over {layers} layers of {experts} experts; {found}");

        using var stream = OptionValue(args, "--concepts") is { } file ? File.OpenRead(file) : typeof(Program).Assembly.GetManifestResourceStream("Amql.Cli.expert-concepts.json")!;
        using var names = JsonDocument.Parse(stream);
        var map = new ExpertMap(layers, experts, float.Parse(OptionValue(args, "--strength") ?? "0.5", CultureInfo.InvariantCulture), HasOption(args, "--weigh"), concepts, Values(_ => true),
            names.RootElement.TryGetProperty("aliases", out var a) ? a.Deserialize<Dictionary<string, string>>() : null,
            names.RootElement.TryGetProperty("groups", out var gr) ? gr.Deserialize<Dictionary<string, List<string>>>() : null, found);
        if (HasOption(args, "--no-attach"))
        {
            return ExitOk;
        }
        string folder = Inference.ExpertMap.FolderOf(containerDir);
        map.Save(folder);
        Console.WriteLine($"wrote:     {folder}; off until a request names a concept");
        return ExitOk;
    }

    // How many of the tokens from `from` on picked each expert, layers × experts.
    private static ushort[] ReadRouting(GpuEngine engine, int[] ids, int from, int layers, int experts)
    {
        var counts = new ushort[layers * experts];
        var seen = new int[layers];
        engine.RoutingTap = r =>
        {
            for (int row = 0; row < r.Rows; row++)
            {
                if (seen[r.Layer]++ < from)
                {
                    continue;
                }
                for (int k = 0; k < r.TopK; k++)
                {
                    counts[r.Layer * experts + r.Experts[row * r.TopK + k]]++;
                }
            }
        };
        var seq = engine.NewSequence();
        try
        {
            engine.Prefill(seq, ids);
        }
        finally
        {
            engine.RoutingTap = null;
            engine.Release(seq);
        }
        return counts;
    }

    /// <summary>
    /// <c>expert-hint-eval &lt;container&gt; --hints &lt;hints.bin&gt; --passages &lt;jsonl&gt; --out &lt;jsonl&gt; [--max-tokens 192]</c>: the
    /// log-loss of each token of each passage with no hint and with each hint it names. A passage is {"text", "runs": [[hint, strength,
    /// weighs 0/1, from which token, until which], ...]}, at most seven runs: they and the run with no hint go side by side in one pass. <c>hints.bin</c>: int32 hints, layers,
    /// experts; then float32 hints × layers × experts.
    /// </summary>
    private static int ExpertHintEval(string[] args)
    {
        string containerDir = Arg(args, 0) ?? throw new CliException("expert-hint-eval requires a container directory");
        string Need(string name) => OptionValue(args, name) ?? throw new CliException($"expert-hint-eval: missing '{name}'");
        int most = IntOption(args, "--max-tokens", 192);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var session = new DecodeSession(plan, store);
        var engine = session.DeviceEngine() ?? throw new CliException($"expert-hint-eval needs the GPU engine ({session.GpuRefusal})");
        var tokenizer = HfTokenizer.FromTokenizerFile(Path.Combine(containerDir, "tokenizer.json"));
        using var bin = new BinaryReader(File.OpenRead(Need("--hints")));
        int hints = bin.ReadInt32(), layers = bin.ReadInt32(), experts = bin.ReadInt32();
        var routed = engine.RoutedExperts;
        var values = new float[hints][];
        for (int h = 0; h < hints; h++)
        {
            values[h] = new float[layers * experts];
            for (int i = 0; i < values[h].Length; i++)
            {
                values[h][i] = bin.ReadSingle();
            }
        }
        using var written = new StreamWriter(Need("--out"));
        var clock = Stopwatch.StartNew();
        int passages = 0;
        foreach (string line in File.ReadLines(Need("--passages")))
        {
            using var doc = JsonDocument.Parse(line);
            var ids = tokenizer.EncodeToIds(doc.RootElement.GetProperty("text").GetString()!).Take(most).ToArray();
            var runs = doc.RootElement.GetProperty("runs").EnumerateArray().Select(r => (Hint: r[0].GetInt32(), Strength: r[1].GetSingle(), Weighs: r[2].GetInt32() != 0, From: r.GetArrayLength() > 3 ? r[3].GetInt32() : 0,
                Until: r.GetArrayLength() > 4 ? r[4].GetInt32() : int.MaxValue)).ToArray();
            var loaded = runs.Select(r => engine.LoadExpertHint(Enumerable.Range(0, layers).Select(l => routed[l] == 0 ? null
                : values[r.Hint].AsSpan(l * experts, routed[l]).ToArray().Select(v => v * r.Strength).ToArray()).ToArray(), r.Weighs)).ToArray();
            var seqs = Enumerable.Range(0, runs.Length + 1).Select(_ => engine.NewSequence()).ToArray();
            var loss = seqs.Select(_ => new float[ids.Length - 1]).ToArray();
            for (int at = 0; at + 1 < ids.Length; at += 8)
            {
                int rows = Math.Min(8, ids.Length - 1 - at), from = at;
                for (int s = 0; s < runs.Length; s++)
                {
                    engine.SetExpertHint(seqs[s + 1], at >= runs[s].From && at < runs[s].Until ? loaded[s] : null);
                }
                engine.VerifyMany(seqs, seqs.Select(_ => ids[from..(from + rows)]).ToArray());
                Parallel.For(0, seqs.Length * rows, r =>
                {
                    var row = engine.HostLogits(r);
                    float max = float.NegativeInfinity;
                    foreach (float v in row)
                    {
                        max = Math.Max(max, v);
                    }
                    double z = 0;
                    foreach (float v in row)
                    {
                        z += v > max - 25 ? Math.Exp(v - max) : 0;
                    }
                    loss[r / rows][from + r % rows] = (float)(max + Math.Log(z) - row[ids[from + r % rows + 1]]);
                });
                foreach (var seq in seqs)
                {
                    engine.Accept(seq, rows);
                }
            }
            foreach (var seq in seqs)
            {
                engine.Release(seq);
            }
            foreach (var hint in loaded)
            {
                engine.FreeExpertHint(hint);
            }
            written.WriteLine(JsonSerializer.Serialize(new { id = passages++, loss }));
        }
        Console.WriteLine(FormattableString.Invariant($"scored:    {passages} passages in {clock.Elapsed.TotalSeconds:F0} s"));
        return ExitOk;
    }
}
