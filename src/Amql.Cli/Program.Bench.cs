using System.Diagnostics;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// ── bench: single-request prefill / decode throughput ─────────────────────

internal static partial class Program
{
    /// <summary>
    /// <c>bench &lt;container&gt; [--prompt-tokens N] [--steps M] [--repeat R] [--weights mode] [--profile] [--profile-at N,...] [--compare] [--compare-dense] [--exact] [--batch N] [--draft N [--chat text]] [--text file]</c>.
    /// Loads the model, runs one untimed warm-up request (so weights are
    /// resident and the kernels compiled — "once loaded"), then R timed
    /// requests of an N-token prefill followed by M greedy decode steps.
    /// Reports prefill and decode tokens per second, comparable to llama.cpp's
    /// pp/tg figures, and a checksum over the bit patterns of the logits, so
    /// a change that claims not to alter the numerics can be checked against
    /// the checksum from before it. <c>--profile</c> adds a per-operator split
    /// of one prefill and one decode run into time inside the parallel
    /// kernels and serial time.
    /// </summary>
    private static int Bench(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException("bench requires a container directory");
        int promptTokens = IntOption(args, "--prompt-tokens", 32);
        int steps = IntOption(args, "--steps", 64);
        int repeat = IntOption(args, "--repeat", 3);
        if (promptTokens < 1 || steps < 1 || repeat < 1)
        {
            throw new CliException("bench needs --prompt-tokens, --steps and --repeat of at least 1");
        }
        string weightMode = OptionValue(args, "--weights") ?? string.Empty;
        WeightWorkingSet? workingSet = weightMode switch
        {
            "f32" or "fp32" => WeightWorkingSet.ResidentF32,
            "bf16" => WeightWorkingSet.OnDemandBf16,
            "mxfp4" or "fp4" => WeightWorkingSet.Mxfp4,
            "disk" => WeightWorkingSet.Disk,
            "lean" => WeightWorkingSet.Lean,
            "" => null,
            _ => throw new CliException($"unknown weight mode '{weightMode}' — use f32, bf16, mxfp4, disk or lean"),
        };

        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var load = Stopwatch.StartNew();
        // --exact: prompts in f32 throughout (no BF16 activations, no TF32), as the parity tests read them.
        using var session = new DecodeSession(plan, store, null, workingSet) { ExactGpuPrefill = HasOption(args, "--exact") };
        if (LoopOption(args, containerDir) is { } loop)
        {
            session.UseLoop(loop.Adapter, loop.Passes);   // --loop N: Program.Loop.cs
        }
        if (DistributedEngine is { } distributed)
        {
            session.UseDeviceEngine(distributed, owns: false);   // --tp: the cluster owns it
        }

        // A deterministic pseudo-prompt inside the vocabulary.
        int vocab = plan.Embedding?.VocabSize ?? 1000;
        var prompt = new int[promptTokens];
        for (int i = 0; i < promptTokens; i++)
        {
            prompt[i] = Math.Min(1000, vocab / 2) + (i * 7919) % Math.Max(1, vocab - Math.Min(1000, vocab / 2));
        }
        if (OptionValue(args, "--text") is { } textFile)
        {
            // Real text routes a mixture of experts as a reply's prompt does; the pseudo-prompt
            // above sends most rows to the same few, which a routed model reads far faster.
            var tokenizer = Amql.Hf.HfTokenizer.FromTokenizerFile(Path.Combine(containerDir, "tokenizer.json"));
            var ids = tokenizer.EncodeToIds(File.ReadAllText(textFile)).ToArray();
            if (ids.Length == 0)
            {
                throw new CliException($"bench: '{textFile}' has no tokens");
            }
            for (int i = 0; i < promptTokens; i++)
            {
                prompt[i] = ids[i % ids.Length];
            }
        }

        // Warm-up: loads the weights and compiles the kernels.
        // --profile-at reads its own sequences: a short warm-up keeps the main sequence's cache small.
        RunOnce(session, HasOption(args, "--profile-at") || HasOption(args, "--compare-dense") || HasOption(args, "--logits-out") ? prompt[..Math.Min(prompt.Length, 2048)] : prompt,
            Math.Min(steps, 4), out _, out _);
        Console.WriteLine($"bench:     {plan.Layers.Count} layers, hidden {plan.HiddenSize}, " +
                          $"{ComputeBudget.Describe()}, load + warm-up {load.Elapsed.TotalSeconds:F1}s");
        Console.WriteLine(session.GpuRefusal is { } refusal
            ? $"backend:   {session.Backend} (device engine not used: {refusal})"
            : $"backend:   {session.Backend}");

        if (HasOption(args, "--compare"))
        {
            Compare(session, plan, store, workingSet, prompt, steps);
        }

        if (HasOption(args, "--profile"))
        {
            Profile(session, prompt, steps, IntOption(args, "--profile-rows", 1));
        }
        if (OptionValue(args, "--profile-at") is { } atList)
        {
            ProfileAt(session, prompt, atList);
            return 0;
        }
        if (HasOption(args, "--compare-dense"))
        {
            CompareDense(session, prompt, steps);
            return 0;
        }
        if (OptionValue(args, "--logits-out") is { } logitsOut)
        {
            DumpLogits(session, prompt, steps, logitsOut, OptionValue(args, "--forced"));
            return 0;
        }

        if (OptionValue(args, "--draft") is { } draftText)
        {
            if (OptionValue(args, "--chat") is { } chat)
            {
                var tokenizer = Amql.Hf.HfTokenizer.FromTokenizerFile(Path.Combine(containerDir, "tokenizer.json"));
                string text = File.Exists(chat) ? File.ReadAllText(chat) : chat;
                prompt = tokenizer.EncodeToIds(ChatTemplate.Load(containerDir) is { } template ? template.Apply(text) : text).ToArray();
            }
            return DraftBench(session, prompt, steps, Math.Clamp(int.Parse(draftText), 1, GpuEngine.MaxDrafts), args);
        }
        if (OptionValue(args, "--batch") is { } batchText)
        {
            BatchBench(session, prompt, steps, int.Parse(batchText));
            return 0;
        }
        if (HasOption(args, "--page"))
        {
            return PageBench(session, prompt, steps, repeat);
        }

        var prefillRates = new List<double>();
        var decodeRates = new List<double>();
        ulong checksum = 0;
        for (int r = 0; r < repeat; r++)
        {
            checksum = RunOnce(session, prompt, steps, out double prefillSeconds, out double decodeSeconds);
            prefillRates.Add(promptTokens / prefillSeconds);
            decodeRates.Add(steps / decodeSeconds);
            Console.WriteLine($"run {r + 1}:     pp{promptTokens} {promptTokens / prefillSeconds,8:F1} tok/s   " +
                              $"tg{steps} {steps / decodeSeconds,8:F1} tok/s   ({decodeSeconds * 1000.0 / steps:F2} ms/token)");
        }
        Console.WriteLine($"checksum:  {checksum:x16} (bit patterns of the prefill and final-step logits)");
        Console.WriteLine($"best:      pp{promptTokens} {prefillRates.Max():F1} tok/s   tg{steps} {decodeRates.Max():F1} tok/s");
        if (session.Runtime.Weights.WorkingSet == WeightWorkingSet.Lean)
        {
            Console.WriteLine($"lean:      {LeanLine(session.Runtime.Weights.Lean)}");
        }
        Console.WriteLine($"memory:    {ProcessMemoryLine()}");
        return 0;
    }

    /// <summary>
    /// <c>--page</c>: a sequence's mark after the prompt saved (SaveMark: on one engine to a file in
    /// the temp folder, on a cluster each node's part to its own disk) and restored, R times: the time
    /// and bytes of each, and whether the restored sequence's prompt end and greedy steps equal the
    /// sequence's own after a rewind, bit for bit (the state comes back exactly).
    /// </summary>
    private static int PageBench(DecodeSession session, int[] prompt, int steps, int repeat)
    {
        var engine = session.DeviceEngine() ?? throw new CliException($"--page needs the GPU engine ({session.GpuRefusal})");
        if (prompt.Length < 2)
        {
            throw new CliException("--page needs a prompt of at least 2 tokens");
        }
        var seq = engine.NewSequence(engine.MainPasses);
        engine.Prefill(seq, prompt.AsSpan(0, prompt.Length - 1));
        engine.Mark(seq);
        int[] last = [prompt[^1]];
        var logits = engine.Prefill(seq, last);
        var tokens = new List<int>();
        for (int s = 0; s < steps; s++)
        {
            tokens.Add(Sampler.ArgMax(logits));
            logits = engine.Step(new[] { seq }, [tokens[^1]])[0];
        }
        ulong Run(GpuSequence s)
        {
            ulong sum = 0;
            void Add(float[] row)
            {
                foreach (float v in row)
                {
                    sum = (sum ^ (uint)BitConverter.SingleToInt32Bits(v)) * 0x100000001B3UL;
                }
            }
            Add(engine.Prefill(s, last));
            foreach (int t in tokens)
            {
                Add(engine.Step(new[] { s }, [t])[0]);
            }
            return sum;
        }
        engine.Rewind(seq);
        ulong expected = Run(seq);
        string file = Path.Combine(Path.GetTempPath(), $"amql-page-bench-{Environment.ProcessId}.bin");
        bool same = true;
        try
        {
            for (int r = 0; r < repeat; r++)
            {
                var clock = Stopwatch.StartNew();
                long bytes;
                Stream saved = engine.IsDistributed ? new MemoryStream() : new FileStream(file, FileMode.Create, FileAccess.ReadWrite, FileShare.None, 1 << 20);
                using (saved)
                {
                    engine.SaveMark(seq, saved);
                    saved.Flush();
                    double saveMs = clock.Elapsed.TotalMilliseconds;
                    saved.Position = 0;
                    bytes = engine.IsDistributed ? engine.PagedBytes(saved) : saved.Length;
                    saved.Position = 0;
                    clock.Restart();
                    var restored = engine.RestoreMark(saved);
                    double restoreMs = clock.Elapsed.TotalMilliseconds;
                    ulong got = Run(restored);
                    same &= got == expected;
                    engine.Release(restored);
                    saved.Position = 0;
                    engine.DropSavedMark(saved);
                    Console.WriteLine($"page {r + 1}:    mark at {seq.MarkedAt:N0} tokens: saved in {saveMs:F1} ms, restored in {restoreMs:F1} ms, " +
                                      $"{bytes / 1e6:F1} MB ({bytes / 1e6 / Math.Max(1e-6, saveMs / 1000):F0} MB/s out, {bytes / 1e6 / Math.Max(1e-6, restoreMs / 1000):F0} MB/s in); " +
                                      $"after the restore {(got == expected ? "the same logits, bit for bit" : "DIFFERENT logits")}");
                }
            }
        }
        finally
        {
            File.Delete(file);
            engine.Release(seq);
        }
        Console.WriteLine($"page:      {(same ? "every restore continued bit for bit as the rewound sequence" : "a restore did NOT continue as the rewound sequence")}");
        return same ? 0 : 1;
    }

    /// <summary>
    /// <c>--batch N</c>: decode throughput with 1, 2, 4 … N sequences stepping
    /// together on the GPU engine (as the server batches requests), each with its
    /// own prompt and greedy tokens. Reports total and per-sequence tokens per
    /// second, and the time of one step.
    /// </summary>
    private static void BatchBench(DecodeSession session, int[] prompt, int steps, int max)
    {
        var engine = session.DeviceEngine() ?? throw new CliException($"--batch needs the GPU engine ({session.GpuRefusal})");
        max = Math.Clamp(max, 1, GpuEngine.MaxBatch);
        for (int b = 1; b <= max; b = b < max && b * 2 > max ? max : b * 2)
        {
            var seqs = Enumerable.Range(0, b).Select(_ => engine.NewSequence(engine.MainPasses)).ToList();
            var tokens = new int[b];
            for (int i = 0; i < b; i++)
            {
                var own = prompt.Select((t, k) => k == 0 ? t + i : t).ToArray();
                tokens[i] = Sampler.ArgMax(engine.Prefill(seqs[i], own));
            }
            engine.StepInPlace(seqs, tokens);   // capture the graph outside the timing
            var sw = Stopwatch.StartNew();
            for (int s = 0; s < steps; s++)
            {
                for (int i = 0; i < b; i++)
                {
                    tokens[i] = Sampler.ArgMax(engine.HostLogits(i));
                }
                engine.StepInPlace(seqs, tokens);
            }
            double seconds = sw.Elapsed.TotalSeconds;
            Console.WriteLine($"batch {b}:   {b * steps / seconds,8:F1} tok/s total   {steps / seconds,7:F1} tok/s each   " +
                              $"{seconds * 1000.0 / steps:F2} ms/step");
            seqs.ForEach(engine.Release);
        }
    }

    /// <summary>One prefill and one decode run with each layer operator's
    /// time split into time inside <see cref="KernelPool"/> loops (parallel)
    /// and the rest (serial) — where a single request still runs on one core.</summary>
    private static void Profile(DecodeSession session, int[] prompt, int steps, int decodeRows)
    {
        if (session.DeviceEngine() is { } engine)
        {
            var decode = engine.ProfileDecode(prompt, 40, Math.Clamp(decodeRows, 1, 8));
            Console.WriteLine($"a decode step{(decodeRows > 1 ? $" of {decodeRows} rows" : "")}, call by call ({decode.Sum(t => t.Microseconds) / 1000:F2} ms):");
            foreach (var (op, us) in decode)
            {
                Console.WriteLine($"  {op,-20} {us / 1000,9:F3} ms");
            }
            foreach (int rows in new[] { Math.Min(prompt.Length, GpuEngine.ChunkRows) })
            {
                var times = engine.Profile(prompt.AsSpan(0, rows), 10);
                Console.WriteLine($"device calls over {rows} row{(rows == 1 ? "" : "s")}, each waited for ({times.Sum(t => t.Microseconds) / 1000:F2} ms in all):");
                foreach (var (op, us) in times)
                {
                    Console.WriteLine($"  {op,-20} {us / 1000,9:F3} ms");
                }
            }
            return;
        }
        var perOp = new Dictionary<string, double>();
        var perOpPool = new Dictionary<string, double>();
        long lastPool = 0;
        KernelPool.Profiling = true;
        session.Runtime.OpTrace = o =>
        {
            if (o.Ms > 0)
            {
                perOp[o.Op] = perOp.GetValueOrDefault(o.Op) + o.Ms;
                long nowPool = KernelPool.InsideTicks;
                perOpPool[o.Op] = perOpPool.GetValueOrDefault(o.Op) + (nowPool - lastPool) * 1000.0 / Stopwatch.Frequency;
                lastPool = nowPool;
            }
        };
        void Report(string title, double scale, string unit)
        {
            Console.WriteLine(title);
            foreach (var (op, ms) in perOp.OrderByDescending(kv => kv.Value))
            {
                double serial = ms - perOpPool.GetValueOrDefault(op);
                Console.WriteLine($"  {op,-16} {ms * scale,9:F2} {unit}  (serial {Math.Max(0, serial) * scale:F2})");
            }
            perOp.Clear();
            perOpPool.Clear();
        }
        try
        {
            // Prefill alone (no decode steps), then decode alone (a one-token
            // prompt), so neither phase's operators blur into the other's.
            session.Reset();
            lastPool = KernelPool.InsideTicks;
            var sw = Stopwatch.StartNew();
            session.Prefill(prompt);
            Report($"profile:   prefill of {prompt.Length} tokens, {sw.Elapsed.TotalMilliseconds:F1} ms", 1.0, "ms");

            session.Reset();
            session.Prefill(new[] { prompt[0] });
            perOp.Clear();
            perOpPool.Clear();
            long poolStart = KernelPool.InsideTicks;
            long loopsStart = KernelPool.Loops;
            lastPool = poolStart;
            sw.Restart();
            int next = ArgMax(session.LastLogits.FirstRow());
            for (int i = 0; i < steps; i++)
            {
                next = ArgMax(session.Step(next).FirstRow());
            }
            double ms = sw.Elapsed.TotalMilliseconds / steps;
            double inside = (KernelPool.InsideTicks - poolStart) * 1000.0 / Stopwatch.Frequency / steps;
            Report($"profile:   decode {ms:F2} ms/token, {inside:F2} inside parallel loops " +
                   $"({(KernelPool.Loops - loopsStart) / (double)steps:F0} loops/token)", 1.0 / steps, "ms/token");
        }
        finally
        {
            session.Runtime.OpTrace = null;
            KernelPool.Profiling = false;
        }
    }

    /// <summary>
    /// <c>--profile-at N[,N...]</c>: one prompt chunk read after N tokens of the prompt, call by
    /// call (each waited for), and its time without the waits: how a chunk's cost grows with
    /// the context before it. The prompt must be at least N plus a chunk long.
    /// </summary>
    private static void ProfileAt(DecodeSession session, int[] prompt, string atList)
    {
        var engine = session.DeviceEngine() ?? throw new CliException($"--profile-at needs the GPU engine ({session.GpuRefusal})");
        int chunk = engine.PromptChunkRows;
        foreach (var part in atList.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int at = int.Parse(part);
            if (at < 0 || at + chunk > prompt.Length)
            {
                throw new CliException($"--profile-at {at} needs --prompt-tokens of at least {at + chunk}");
            }
            var (calls, ms) = engine.ProfileAt(prompt.AsSpan(0, at), prompt.AsSpan(at, chunk), 3);
            string free = CudaShim.TryMemoryInfo(out long freeBytes, out long totalBytes)
                ? $"; device {freeBytes / (double)(1L << 30):F2} of {totalBytes / (double)(1L << 30):F2} GiB free after" : "";
            Console.WriteLine($"chunk of {chunk} rows at {at}: {ms:F2} ms ({chunk / ms * 1000:F0} tok/s), " +
                              $"calls waited for {calls.Sum(t => t.Microseconds) / 1000:F2} ms{free}:");
            foreach (var (op, us) in calls)
            {
                Console.WriteLine($"  {op,-20} {us / 1000,9:F3} ms");
            }
        }
        Console.WriteLine($"memory:    {ProcessMemoryLine()}");
    }

    /// <summary>The same greedy request on this session and on a managed-path
    /// session: where the two first choose different tokens, and how far apart
    /// their logits are while they agree. Checks the device engine, whose
    /// reduction order differs from the managed kernels'.</summary>
    private static void Compare(DecodeSession session, ComponentOpPlan plan, OperandStore store,
        WeightWorkingSet? workingSet, int[] prompt, int steps)
    {
        using var reference = new DecodeSession(plan, store, null, workingSet) { AllowGpuEngine = false };
        session.Reset();
        var a = session.Prefill(prompt).FirstRow().ToArray();
        var b = reference.Prefill(prompt).FirstRow().ToArray();
        double worst = 0, worstRel = 0;
        int agreed = 0;
        for (int i = 0; ; i++)
        {
            double maxAbs = 0, scale = 0;
            for (int j = 0; j < a.Length; j++)
            {
                maxAbs = Math.Max(maxAbs, Math.Abs(a[j] - b[j]));
                scale = Math.Max(scale, Math.Abs(b[j]));
            }
            worst = Math.Max(worst, maxAbs);
            worstRel = Math.Max(worstRel, maxAbs / Math.Max(scale, 1e-9));
            int ta = ArgMax(a), tb = ArgMax(b);
            if (ta != tb)
            {
                Console.WriteLine($"compare:   tokens differ at step {i} ({ta} vs {tb}; logit gap there {b[tb] - b[ta]:G3})");
                break;
            }
            agreed++;
            if (i == steps)
            {
                break;
            }
            a = session.Step(ta).FirstRow().ToArray();
            b = reference.Step(tb).FirstRow().ToArray();
        }
        Console.WriteLine($"compare:   {session.Backend} vs {reference.Backend}: {agreed} greedy tokens agree, " +
                          $"max logit diff {worst:G3} ({worstRel:P3} of the largest logit)");
    }

    /// <summary>
    /// <c>--compare-dense</c>: the prompt and greedy steps with block-sparse prompt chunks as
    /// configured (each row over its listed keys past <see cref="GpuEngine.BlockListedFrom"/>),
    /// then again through the dense masked attention fed the same tokens: the greedy tokens
    /// that agree and the largest logit difference. Both on the device, for prompts too long
    /// for the managed path's <c>--compare</c>.
    /// </summary>
    private static void CompareDense(DecodeSession session, int[] prompt, int steps)
    {
        List<float[]> Run(IReadOnlyList<int>? forced)
        {
            session.Reset();
            var rows = new List<float[]> { session.Prefill(prompt).FirstRow().ToArray() };
            for (int i = 0; i < steps; i++)
            {
                rows.Add(session.Step(forced?[i] ?? ArgMax(rows[^1])).FirstRow().ToArray());
            }
            session.Reset();
            return rows;
        }
        int saved = GpuEngine.BlockListedFrom;
        var listed = Run(null);
        var tokens = listed.Take(steps).Select(row => ArgMax(row)).ToArray();
        List<float[]> dense;
        try
        {
            GpuEngine.BlockListedFrom = -1;
            dense = Run(tokens);
        }
        finally
        {
            GpuEngine.BlockListedFrom = saved;
        }
        double worst = 0, worstRel = 0;
        int agreed = 0;
        bool together = true;
        for (int i = 0; i < listed.Count; i++)
        {
            double maxAbs = 0, scale = 0;
            for (int j = 0; j < listed[i].Length; j++)
            {
                maxAbs = Math.Max(maxAbs, Math.Abs(listed[i][j] - dense[i][j]));
                scale = Math.Max(scale, Math.Abs(dense[i][j]));
            }
            worst = Math.Max(worst, maxAbs);
            worstRel = Math.Max(worstRel, maxAbs / Math.Max(scale, 1e-9));
            together &= ArgMax(listed[i]) == ArgMax(dense[i]);
            agreed += together ? 1 : 0;
        }
        Console.WriteLine($"compare:   listed from {saved} vs dense mask, {prompt.Length}-token prompt: {agreed} of {listed.Count} greedy tokens agree, " +
                          $"max logit diff {worst:G3} ({worstRel:P3} of the largest logit)");
    }

    /// <summary>
    /// <c>--logits-out file [--forced tokens-file]</c>: the prompt's last row of logits and each
    /// step's, as raw f32 rows, and the tokens fed (<c>file.tokens</c>, one a line). With
    /// <c>--forced</c> the steps feed that file's tokens, so two runs under different settings
    /// (a prompt chunk size, an attention path) can be compared row by row.
    /// </summary>
    private static void DumpLogits(DecodeSession session, int[] prompt, int steps, string path, string? forcedPath)
    {
        int[]? forced = forcedPath is null ? null : File.ReadAllLines(forcedPath).Where(l => l.Length > 0).Select(int.Parse).ToArray();
        session.Reset();
        using var output = File.Create(path);
        var fed = new List<int>();
        var row = session.Prefill(prompt).FirstRow().ToArray();
        output.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(row.AsSpan()));
        for (int i = 0; i < steps; i++)
        {
            int next = forced is not null && i < forced.Length ? forced[i] : ArgMax(row);
            fed.Add(next);
            row = session.Step(next).FirstRow().ToArray();
            output.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(row.AsSpan()));
        }
        File.WriteAllLines(path + ".tokens", fed.Select(t => t.ToString(System.Globalization.CultureInfo.InvariantCulture)));
        Console.WriteLine($"logits:    {steps + 1} rows of {row.Length} to {path}");
    }

    /// <summary>One request: prefill, then greedy steps. Returns FNV-1a over
    /// the bit patterns of the prefill logits and the final step's logits —
    /// any numeric change to either path, however small, changes it.</summary>
    private static ulong RunOnce(DecodeSession session, int[] prompt, int steps, out double prefillSeconds, out double decodeSeconds)
    {
        ulong checksum = 14695981039346656037UL;
        void Mix(ReadOnlySpan<float> row)
        {
            foreach (var v in row)
            {
                checksum = (checksum ^ (uint)BitConverter.SingleToInt32Bits(v)) * 1099511628211UL;
            }
        }

        session.Reset();
        var sw = Stopwatch.StartNew();
        var logits = session.Prefill(prompt);
        prefillSeconds = sw.Elapsed.TotalSeconds;
        int next = ArgMax(logits.FirstRow());
        Mix(logits.FirstRow());
        sw.Restart();
        for (int i = 0; i < steps; i++)
        {
            logits = session.Step(next);
            next = ArgMax(logits.FirstRow());
        }
        decodeSeconds = sw.Elapsed.TotalSeconds;
        Mix(logits.FirstRow());
        return checksum ^ (ulong)next;
    }

    private static int ArgMax(ReadOnlySpan<float> row) => Sampler.ArgMax(row);
}
