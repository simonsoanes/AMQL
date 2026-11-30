using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Amql.Inference;
using Amql.Inference.Memory;
using Amql.Vindex3;

namespace Amql.Cli;

// ── memory: a hidden-state memory (kNN-LM) built from a corpus, no training ──
//
// `memory build` runs a corpus through the model once and keeps, for every position, the model's
// final-normed state there and the token that came next (Memory/MemoryPack.cs). `memory eval`
// reads held-out text teacher-forced and scores the model alone and with the memory mixed in at a
// few λ caps: the number that says whether a pack helps. `memory bench` times a lookup on a
// synthetic pack (no model). `memory info` shows a pack.

internal static partial class Program
{
    private static int MemoryCommand(string[] args)
    {
        string sub = Arg(args, 0) ?? throw new CliException("memory needs a subcommand: build, info, eval or bench");
        return sub switch
        {
            "build" => MemoryBuild(args[1..]),
            "info" => MemoryInfo(args[1..]),
            "eval" => MemoryEval(args[1..]),
            "bench" => MemoryBench(args[1..]),
            _ => throw new CliException($"unknown memory subcommand '{sub}' (build, info, eval, bench)"),
        };
    }

    /// <summary>Every value given to an option that may be repeated (and comma-separated).</summary>
    private static List<string> OptionValues(string[] args, string name)
    {
        var values = new List<string>();
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (args[i] == name)
            {
                values.AddRange(args[i + 1].Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
            }
        }
        return values;
    }

    /// <summary>The engine as a pack's model: each read is a fresh sequence, every row kept.</summary>
    private sealed class EngineStates(GpuEngine engine) : IHiddenStates
    {
        public int Width => engine.HiddenWidth;

        public float[] Read(ReadOnlySpan<int> tokens)
        {
            var seq = engine.NewSequence();
            try
            {
                return engine.PrefillHidden(seq, tokens);
            }
            finally
            {
                engine.Release(seq);
            }
        }
    }

    /// <summary>
    /// On the device: the last row PrefillHidden gives and the row KeepHidden keeps after a
    /// prefill of the same tokens are the same state (two paths through the final norm).
    /// </summary>
    private static void CheckHiddenPaths(GpuEngine engine, int[] tokens)
    {
        tokens = tokens[..Math.Min(tokens.Length, 256)];
        var every = new EngineStates(engine).Read(tokens);
        bool was = engine.KeepHidden;
        engine.KeepHidden = true;
        var seq = engine.NewSequence();
        try
        {
            engine.Prefill(seq, tokens);
            var kept = engine.HostPrefillHidden();
            int w = engine.HiddenWidth;
            double diff = 0, norm = 0;
            for (int i = 0; i < w; i++)
            {
                diff = Math.Max(diff, Math.Abs(kept[i] - every[(tokens.Length - 1) * w + i]));
                norm = Math.Max(norm, Math.Abs(kept[i]));
            }
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"check:     the kept row and the prefilled row differ by at most {diff:G3} (largest value {norm:G3})"));
            if (diff > 1e-2 * Math.Max(1, norm))
            {
                throw new CliException("the hidden state kept after a step is not the one a prefill gives: the engine's KeepHidden path is wrong");
            }
        }
        finally
        {
            engine.Release(seq);
            engine.KeepHidden = was;
        }
    }

    /// <summary>The corpus as documents of tokens, and where each one's stored part begins: a text
    /// file is one document from its start; with --chat, a JSON line {question|prompt, answer} is
    /// the chat-rendered question followed by the answer and the turn's end, stored from the last
    /// prompt token (the answer is what is remembered, with its question in view).</summary>
    private static List<(int[] Tokens, int From)> MemoryDocuments(string dir, string[] args, List<string> files)
    {
        var tokenizer = Tokenizer(ResolveTokenizerDir(dir, args));
        var docs = new List<(int[], int)>();
        if (!HasOption(args, "--chat"))
        {
            foreach (string file in files)
            {
                docs.Add((tokenizer.EncodeToIds(File.ReadAllText(file)).ToArray(), 0));
            }
            return docs;
        }
        var template = ChatTemplate.Load(dir) ?? throw new CliException("--chat needs the container's chat template");
        var stop = ResolveStopTokens(dir, tokenizer);
        int? end = stop.Count > 0 ? stop.Min() : null;
        bool thinking = HasOption(args, "--think");
        var variables = EffortVariables(args);
        foreach (string file in files)
        {
            foreach (string line in File.ReadLines(file))
            {
                if (line.Trim().Length == 0)
                {
                    continue;
                }
                using var json = JsonDocument.Parse(line);
                var o = json.RootElement;
                string? Field(params string[] names) => names.Select(n => o.TryGetProperty(n, out var v) ? v.GetString() : null).FirstOrDefault(v => v is not null);
                string question = Field("question", "prompt", "q") ?? throw new CliException($"{file}: a --chat line needs \"question\" (or \"prompt\")");
                string answer = Field("answer", "reply", "a") ?? throw new CliException($"{file}: a --chat line needs \"answer\" (or \"reply\")");
                var prompt = PromptIds(template, tokenizer, [], question, thinking, variables);
                var whole = prompt.Concat(tokenizer.EncodeToIds(answer)).ToList();
                if (end is { } e)
                {
                    whole.Add(e);
                }
                docs.Add((whole.ToArray(), prompt.Length - 1));
            }
        }
        return docs;
    }

    /// <summary>
    /// <c>memory build CONTAINER --text FILES|DIRS [--text …] --out PACK [--name N] [--dim 64]
    /// [--window 1024] [--overlap 128] [--fit 16384] [--cells 0] [--max-tokens 0] [--ext .cs,.md,.txt]
    /// [--chat [--think]] [--keywords a,b] [--seed 1]</c>
    /// </summary>
    private static int MemoryBuild(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("memory build needs a container");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("memory build needs --out <pack file>");
        var inputs = OptionValues(args, "--text");
        if (inputs.Count == 0)
        {
            throw new CliException("memory build needs --text <file or folder>");
        }
        var files = CorpusFiles(inputs, HasOption(args, "--chat") ? [".jsonl", ".json"] : Extensions(args));
        if (files.Count == 0)
        {
            throw new CliException("memory build found no input files");
        }
        int dim = IntOption(args, "--dim", 64), seed = IntOption(args, "--seed", 1);
        long maxTokens = IntOption(args, "--max-tokens", 0);
        var docs = MemoryDocuments(dir, args, files);
        // A shuffled order, so the projection is fitted on states from across the corpus.
        new Random(seed).Shuffle(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(docs));

        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, plan) = DistilEngine(store, container, args);
        using var _s = session;
        string model = MemoryPack.ModelKey(plan, session.Runtime.Weights);
        if (docs.FirstOrDefault(d => d.Tokens.Length > 1).Tokens is { } first)
        {
            CheckHiddenPaths(engine, first);
        }
        var builder = new MemoryBuilder(new EngineStates(engine), dim, IntOption(args, "--window", 1024), IntOption(args, "--overlap", 128),
            IntOption(args, "--fit", 16384), seed);
        var clock = Stopwatch.StartNew();
        foreach (var (tokens, from) in docs)
        {
            if (maxTokens > 0 && builder.Tokens >= maxTokens)
            {
                break;
            }
            builder.Add(tokens, from);
            Console.Error.Write($"\rread {builder.Documents}/{docs.Count} documents, {builder.Tokens:N0} tokens, {builder.Count:N0} states");
        }
        Console.Error.WriteLine();
        double read = clock.Elapsed.TotalSeconds;
        string name = OptionValue(args, "--name") ?? Path.GetFileNameWithoutExtension(outPath);
        var keywords = (OptionValue(args, "--keywords") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        string source = $"{builder.Documents} {(HasOption(args, "--chat") ? "question/answer pairs" : "documents")} from {string.Join(", ", inputs.Select(Path.GetFileName))}, {builder.Tokens:N0} tokens";
        using var pack = builder.Finish(new MemoryPackInfo(name, source, model, keywords), IntOption(args, "--cells", 0));
        pack.Save(outPath);
        Console.WriteLine($"pack:      {pack.Name}, {pack.Count:N0} states of {pack.Width} as {pack.Dim} int8, {pack.Cells:N0} cells " +
                          $"(read {read:F0}s, indexed {clock.Elapsed.TotalSeconds - read:F0}s)");
        Console.WriteLine($"model:     {pack.Model}");
        Console.WriteLine($"wrote:     {outPath} ({pack.Bytes / 1048576.0:F1} MB, {(double)pack.Bytes / pack.Count:F0} bytes a state)");
        return ExitOk;
    }

    /// <summary>
    /// <c>memory bench [--entries 1000000] [--width 2560] [--dim 64] [--clusters 4096] [--k 32]
    /// [--probes 8] [--queries 2000] [--seed 1]</c>: a synthetic pack (states clustered in a
    /// <c>--width</c> space, keys made directly in the projected space) and the time a lookup takes
    /// from a full-width state, single-threaded as the server does it, with the recall of the
    /// index against a brute-force scan on some of the queries. No model.
    /// </summary>
    private static int MemoryBench(string[] args)
    {
        int count = IntOption(args, "--entries", 1_000_000), width = IntOption(args, "--width", 2560), dim = IntOption(args, "--dim", 64);
        int clusters = IntOption(args, "--clusters", 4096), k = IntOption(args, "--k", 32), probes = IntOption(args, "--probes", 8);
        int queries = IntOption(args, "--queries", 2000), seed = IntOption(args, "--seed", 1);
        var rng = new Random(seed);
        var clock = Stopwatch.StartNew();
        // A projection fitted on random states (its cost is what matters), then keys made in its space.
        int fitRows = Math.Max(dim * 4, 2048);
        var sample = new float[(long)fitRows * width];
        for (long i = 0; i < sample.Length; i++)
        {
            sample[i] = (float)(rng.NextDouble() * 2 - 1);
        }
        var (mean, projection) = MemoryProjection.Fit(sample, fitRows, width, dim, seed, iterations: 2);
        var centres = new float[clusters * dim];
        for (int i = 0; i < centres.Length; i++)
        {
            centres[i] = (float)(rng.NextDouble() * 2 - 1) * 8;
        }
        var keys = new float[(long)count * dim];
        var positions = new int[count];
        Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = ComputeBudget.Cores }, i =>
        {
            var r = new Random(seed * 7919 + i);
            int c = r.Next(clusters);
            for (int j = 0; j < dim; j++)
            {
                keys[(long)i * dim + j] = centres[c * dim + j] + (float)(r.NextDouble() * 2 - 1);
            }
            positions[i] = i;
        });
        var corpus = Enumerable.Range(0, count).Select(i => i % 32000).Append(-1).ToArray();
        double made = clock.Elapsed.TotalSeconds;
        using var pack = MemoryPack.Create(new MemoryPackInfo("bench", "synthetic", "bench"), width, dim, mean, projection, keys, positions, corpus, 0, seed);
        double built = clock.Elapsed.TotalSeconds - made;
        Console.WriteLine($"pack:      {pack.Count:N0} states of {width} as {dim} int8, {pack.Cells:N0} cells, {pack.Bytes / 1048576.0:F0} MB " +
                          $"(indexed in {built:F1}s on {ComputeBudget.Cores} cores)");

        // Queries: a stored key back in the full space (mean + Pᵀ z), with a little noise.
        var states = new float[(long)queries * width];
        for (int q = 0; q < queries; q++)
        {
            int e = rng.Next(count);
            var row = states.AsSpan(q * width, width);
            mean.CopyTo(row);
            for (int j = 0; j < dim; j++)
            {
                float z = keys[(long)e * dim + j] + (float)(rng.NextDouble() - 0.5) * 0.5f;
                for (int c = 0; c < width; c++)
                {
                    row[c] += z * projection[j * width + c];
                }
            }
        }
        var found = new MemoryNeighbour[k];
        for (int q = 0; q < Math.Min(queries, 50); q++)
        {
            pack.Search(states.AsSpan(q * width, width), k, probes, found);   // warm up
        }
        var times = new double[queries];
        for (int q = 0; q < queries; q++)
        {
            long t0 = Stopwatch.GetTimestamp();
            pack.Search(states.AsSpan(q * width, width), k, probes, found);
            times[q] = Stopwatch.GetElapsedTime(t0).TotalMicroseconds;
        }
        Array.Sort(times);
        // The projection alone, and the recall against an exact scan.
        long p0 = Stopwatch.GetTimestamp();
        var projected = new float[dim];
        var key = new sbyte[dim];
        for (int q = 0; q < queries; q++)
        {
            pack.Project(states.AsSpan(q * width, width), projected, key);
        }
        double projectUs = Stopwatch.GetElapsedTime(p0).TotalMicroseconds / queries;
        int checks = Math.Min(queries, 100), hits = 0;
        var exact = new MemoryNeighbour[k];
        for (int q = 0; q < checks; q++)
        {
            pack.Project(states.AsSpan(q * width, width), projected, key);
            int n = pack.SearchKey(key, k, probes, found);
            pack.SearchExact(key, k, exact);
            var truth = exact.Select(x => x.Entry).ToHashSet();
            hits += found.Take(n).Count(x => truth.Contains(x.Entry));
        }
        int scanned = pack.Count / pack.Cells * probes;
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"lookup:    k {k}, {probes} of {pack.Cells} cells (about {scanned:N0} states scanned): median {times[queries / 2]:F1} us, " +
            $"p90 {times[queries * 9 / 10]:F1} us, of which projecting {projectUs:F1} us; recall at {k} {100.0 * hits / (checks * k):F1}% " +
            $"(SIMD: {(System.Runtime.Intrinsics.X86.Avx2.IsSupported ? "AVX2" : System.Runtime.Intrinsics.Vector128.IsHardwareAccelerated ? "Vector128" : "none")})"));
        return ExitOk;
    }

    private static int MemoryInfo(string[] args)
    {
        using var pack = MemoryPack.Load(Arg(args, 0) ?? throw new CliException("memory info needs a pack file"));
        Console.WriteLine($"pack:      {pack.Name}: {pack.Source}");
        Console.WriteLine($"states:    {pack.Count:N0} of width {pack.Width} as {pack.Dim} int8 (scale {pack.Scale:G4}), {pack.Cells:N0} cells, " +
                          $"typical nearest distance {pack.Typical:F0}");
        Console.WriteLine($"corpus:    {pack.CorpusLength:N0} tokens; {pack.Bytes / 1048576.0:F1} MB, {(double)pack.Bytes / pack.Count:F0} bytes a state");
        Console.WriteLine($"model:     {pack.Model}");
        if (pack.Keywords.Count > 0)
        {
            Console.WriteLine($"keywords:  {string.Join(", ", pack.Keywords)}");
        }
        return ExitOk;
    }

    /// <summary>
    /// <c>memory eval CONTAINER --pack P[,P] --text FILES|DIRS [--lambda 0.1,0.25,0.5] [--k 32]
    /// [--probes 8] [--near 1] [--far 3] [--temperature 1] [--model-confident 1] [--max-tokens 20000]
    /// [--window 2048] [--ext …] [--chat]</c>: teacher-forced, a token a step on the GPU engine with
    /// KeepHidden on; each next token scored by the model alone and mixed with the memory at each
    /// cap: mean loss (nats) and top-1, overall and where the memory was near enough to speak.
    /// </summary>
    private static int MemoryEval(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("memory eval needs a container");
        var packs = OptionValues(args, "--pack").Select(MemoryPack.Load).ToList();
        if (packs.Count == 0)
        {
            throw new CliException("memory eval needs --pack <pack file>");
        }
        try
        {
            var inputs = OptionValues(args, "--text");
            var files = CorpusFiles(inputs, HasOption(args, "--chat") ? [".jsonl", ".json"] : Extensions(args));
            if (files.Count == 0)
            {
                throw new CliException("memory eval needs --text <held-out file or folder>");
            }
            var caps = (OptionValue(args, "--lambda") ?? "0.1,0.25,0.5").Split(',')
                .Select(x => double.Parse(x, CultureInfo.InvariantCulture)).ToArray();
            int maxTokens = IntOption(args, "--max-tokens", 20000), window = IntOption(args, "--window", 2048);
            var prior = new MemoryPrior(packs)
            {
                Lambda = 1, K = IntOption(args, "--k", 32), Probes = IntOption(args, "--probes", 8),
                Near = DoubleOption(args, "--near", 1), Far = DoubleOption(args, "--far", 3),
                Temperature = DoubleOption(args, "--temperature", 1),
            };
            double modelConfident = DoubleOption(args, "--model-confident", 1);
            var docs = MemoryDocuments(dir, args, files);

            using var container = Vindex3Container.Open(dir);
            using var store = container.CreateOperandStore();
            var (session, engine, plan) = DistilEngine(store, container, args);
            using var _s = session;
            string model = MemoryPack.ModelKey(plan, session.Runtime.Weights);
            foreach (var p in packs.Where(p => p.Model != model))
            {
                throw new CliException($"pack {p.Name} was built on model {p.Model}; this one is {model}");
            }
            engine.KeepHidden = true;

            int k = caps.Length;
            long scored = 0, near = 0, looked = 0, baseRight = 0, nearBaseRight = 0;
            double baseLoss = 0, nearBaseLoss = 0, lookupSeconds = 0;
            var loss = new double[k];
            var right = new long[k];
            var nearLoss = new double[k];
            var nearRight = new long[k];
            var clock = Stopwatch.StartNew();
            var logits = Array.Empty<float>();
            var hidden = new float[engine.HiddenWidth];
            foreach (var (tokens, from) in docs)
            {
                if (scored >= maxTokens)
                {
                    break;
                }
                GpuSequence? seq = null;
                try
                {
                    for (int i = 0; i + 1 < tokens.Length && scored < maxTokens; i++)
                    {
                        // A fresh sequence every --window tokens bounds the context, the same for both arms.
                        if (i % window == 0)
                        {
                            if (seq is not null)
                            {
                                engine.Release(seq);
                            }
                            seq = engine.NewSequence();
                            logits = engine.Prefill(seq, new[] { tokens[i] });
                            engine.HostPrefillHidden().CopyTo(hidden);
                        }
                        else
                        {
                            engine.StepInPlace(new[] { seq! }, new[] { tokens[i] });
                            logits = engine.HostLogits(0).ToArray();
                            engine.HostHidden(0).CopyTo(hidden);
                        }
                        if (i < from)
                        {
                            continue;
                        }
                        int next = tokens[i + 1];
                        var (top, logZ) = MemoryPrior.Softmax(logits);
                        int argmax = 0;
                        for (int t = 1; t < logits.Length; t++)
                        {
                            if (logits[t] > logits[argmax]) argmax = t;
                        }
                        double PModel(int t) => Math.Exp(logits[t] - logZ);
                        double pn = PModel(next);
                        scored++;
                        baseLoss -= Math.Log(Math.Max(pn, 1e-30));
                        baseRight += argmax == next ? 1 : 0;
                        MemoryHit? hit = null;
                        if (top < modelConfident)
                        {
                            long t0 = Stopwatch.GetTimestamp();
                            hit = prior.Lookup(hidden);
                            lookupSeconds += Stopwatch.GetElapsedTime(t0).TotalSeconds;
                            looked++;
                        }
                        double closeness = hit is null ? 0 : prior.Closeness(hit.Nearest);
                        if (closeness > 0)
                        {
                            near++;
                            nearBaseLoss -= Math.Log(Math.Max(pn, 1e-30));
                            nearBaseRight += argmax == next ? 1 : 0;
                        }
                        double PMemory(int t)
                        {
                            int at = Array.IndexOf(hit!.Tokens, t);
                            return at < 0 ? 0 : hit.Probabilities[at];
                        }
                        for (int j = 0; j < k; j++)
                        {
                            double lam = Math.Min(caps[j], 0.95) * closeness, p = pn;
                            int choice = argmax;
                            if (lam > 0)
                            {
                                p = (1 - lam) * pn + lam * PMemory(next);
                                double best = (1 - lam) * PModel(argmax) + lam * PMemory(argmax);
                                foreach (int t in hit!.Tokens)
                                {
                                    double q = (1 - lam) * PModel(t) + lam * PMemory(t);
                                    if (q > best)
                                    {
                                        best = q;
                                        choice = t;
                                    }
                                }
                            }
                            loss[j] -= Math.Log(Math.Max(p, 1e-30));
                            right[j] += choice == next ? 1 : 0;
                            if (closeness > 0)
                            {
                                nearLoss[j] -= Math.Log(Math.Max(p, 1e-30));
                                nearRight[j] += choice == next ? 1 : 0;
                            }
                        }
                    }
                }
                finally
                {
                    if (seq is not null)
                    {
                        engine.Release(seq);
                    }
                }
                Console.Error.Write($"\rscored {scored:N0} tokens");
            }
            Console.Error.WriteLine();
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"eval:      {scored:N0} tokens from {docs.Count} documents; looked up at {100.0 * looked / Math.Max(1, scored):F1}%, " +
                $"near enough to speak at {100.0 * near / Math.Max(1, scored):F1}%; {1e6 * lookupSeconds / Math.Max(1, looked):F0} us a lookup " +
                $"({clock.Elapsed.TotalSeconds:F0}s)"));
            Console.WriteLine($"{"",-12} {"loss",8} {"top-1",8}   {"near loss",10} {"near top-1",11}");
            void Line(string label, double l, long r, double nl, long nr) => Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{label,-12} {l / Math.Max(1, scored),8:F4} {100.0 * r / Math.Max(1, scored),7:F2}%   {nl / Math.Max(1, near),10:F4} {100.0 * nr / Math.Max(1, near),10:F2}%"));
            Line("model", baseLoss, baseRight, nearBaseLoss, nearBaseRight);
            for (int j = 0; j < k; j++)
            {
                Line(string.Create(CultureInfo.InvariantCulture, $"cap {caps[j]:0.##}"), loss[j], right[j], nearLoss[j], nearRight[j]);
            }
            return ExitOk;
        }
        finally
        {
            foreach (var p in packs)
            {
                p.Dispose();
            }
        }
    }
}
