using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// ── loop adapters: attach one, run with it, measure it (docs/loop-adapters.md) ──

internal static partial class Program
{
    /// <summary><c>attach --loop &lt;checkpoint&gt; [--name N]</c>: reads the checkpoint and keeps it in the container.
    /// Nothing uses it until a request (or a command's --loop) asks.</summary>
    private static int AttachLoop(string containerDir, string source, string? name)
    {
        name ??= "loop";
        if (name.Length == 0 || name.Any(c => !char.IsAsciiLetterOrDigit(c) && c is not ('-' or '_')))
        {
            throw new CliException("--name takes letters, digits, - and _");
        }
        var adapter = LoopedCheckpointImport.Read(source, name);
        using (var container = Vindex3Container.Open(containerDir))
        using (var store = container.CreateOperandStore())
        {
            if (adapter.Refusal(Planner.Plan(container, "target", store)) is { } why)
            {
                throw new CliException($"this container cannot run the loop adapter: {why}");
            }
        }
        string folder = Path.Combine(LoopAdapter.FolderOf(containerDir), name);
        adapter.Save(folder);
        Console.WriteLine($"attached:   loop adapter '{name}': layers {adapter.Start} to {adapter.End - 1}, joined before {string.Join(", ", adapter.Mixers.Keys.Order())}; " +
                          $"{adapter.DefaultPasses} passes unless a request says (trained to {adapter.TrainedPasses}, at most {LoopAdapter.MostPasses})");
        Console.WriteLine($"wrote:      {folder}; off until a request asks for it");
        return ExitOk;
    }

    /// <summary>A container's loop adapter: the one named, or the only one.</summary>
    internal static LoopAdapter LoadLoop(string containerDir, string? name)
    {
        var folders = LoopAdapter.AttachedTo(containerDir);
        string? folder = name is null ? folders.Count == 1 ? folders[0] : null
            : folders.FirstOrDefault(f => Path.GetFileName(f).Equals(name, StringComparison.OrdinalIgnoreCase));
        return folder is not null ? LoopAdapter.Load(folder) : throw new CliException(folders.Count == 0
            ? $"'{containerDir}' has no loop adapter (amql-cli attach <container> --loop <checkpoint>)"
            : $"name one of the container's loop adapters with --loop-adapter: {string.Join(", ", folders.Select(Path.GetFileName))}");
    }

    /// <summary><c>--loop N [--loop-adapter name]</c> of a command that runs one sequence, or null for the model alone.</summary>
    internal static (LoopAdapter Adapter, int Passes)? LoopOption(string[] args, string containerDir)
    {
        if (!HasOption(args, "--loop"))
        {
            return null;
        }
        var adapter = LoadLoop(containerDir, OptionValue(args, "--loop-adapter"));
        int passes = IntOptionOrNull(args, "--loop") ?? adapter.DefaultPasses;
        return LoopAdapter.PassesRefusal(passes) is { } why ? throw new CliException($"--loop: {why}") : (adapter, passes);
    }

    /// <summary>
    /// <c>loop-check &lt;container&gt; [--loop-adapter name] [--passes 1,2,3] [--rows file.jsonl] [--max-tokens N] [--prompt-tokens N] [--steps N]</c>:
    /// one engine, one load. Whether the model alone is the same with the adapter loaded as before (bits of the prompt's
    /// and the steps' logits, and again after sequences that looped), the mean log-loss of the rows' replies at each pass count,
    /// and each one's speed and memory. Rows have prompt, reasoning and answer.
    /// </summary>
    private static int LoopCheck(string[] args)
    {
        string containerDir = Arg(args, 0) ?? throw new CliException("loop-check requires a container directory");
        var adapter = LoadLoop(containerDir, OptionValue(args, "--loop-adapter"));
        int[] counts = ParseIntList(OptionValue(args, "--passes"), [1, 2, 3]);
        int promptTokens = IntOption(args, "--prompt-tokens", 2048), steps = IntOption(args, "--steps", 128), most = IntOption(args, "--max-tokens", 4000);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var session = new DecodeSession(plan, store);
        var engine = session.DeviceEngine() ?? throw new CliException($"loop-check needs the GPU engine ({session.GpuRefusal})");
        var tokenizer = HfTokenizer.FromTokenizerFile(Path.Combine(containerDir, "tokenizer.json"));
        var rows = OptionValue(args, "--rows") is { } file ? LoopRows(file, containerDir, tokenizer, most, IntOption(args, "--max-row", 2000)) : [];
        int vocab = plan.Embedding!.VocabSize;
        var prompt = Enumerable.Range(0, promptTokens).Select(i => rows.Count > 0 ? 0 : 1000 + i * 7919 % (vocab - 1000)).ToArray();
        if (rows.Count > 0)
        {
            var text = rows.SelectMany(r => r.Ids).ToArray();
            for (int i = 0; i < prompt.Length; i++)
            {
                prompt[i] = text[i % text.Length];
            }
        }
        string C(FormattableString s) => s.ToString(CultureInfo.InvariantCulture);

        (ulong Sum, List<int> Tokens, double Read, double Decode, long Bytes) Run(int passes)
        {
            var seq = engine.NewSequence(passes);
            ulong sum = 14695981039346656037UL;
            void Add(ReadOnlySpan<float> row)
            {
                foreach (float v in row)
                {
                    sum = (sum ^ (uint)BitConverter.SingleToInt32Bits(v)) * 0x100000001B3UL;
                }
            }
            var clock = Stopwatch.StartNew();
            var logits = engine.Prefill(seq, prompt);
            double read = clock.Elapsed.TotalSeconds;
            Add(logits);
            var tokens = new List<int> { Sampler.ArgMax(logits) };
            engine.StepInPlace([seq], [tokens[^1]]);   // recorded outside the timing
            double decode = 0;
            for (int s = 0; s < steps; s++)
            {
                Add(engine.HostLogits(0));
                tokens.Add(Sampler.ArgMax(engine.HostLogits(0)));
                clock.Restart();
                engine.StepInPlace([seq], [tokens[^1]]);
                decode += clock.Elapsed.TotalSeconds;
            }
            long bytes = engine.DeviceBytes(seq);
            engine.Release(seq);
            return (sum, tokens, read, decode, bytes);
        }

        Run(1);   // warm
        var before = Run(1);
        engine.UseLoop(adapter);
        Console.WriteLine(C($"loop:      '{adapter.Name}' over layers {adapter.Start} to {adapter.End - 1}; its tensors take {engine.LoopBytes / 1e6:F1} MB on the device"));
        bool same = true;
        void Alone(string when)
        {
            var now = Run(1);
            bool equal = now.Sum == before.Sum && now.Tokens.SequenceEqual(before.Tokens);
            same &= equal;
            Console.WriteLine($"alone:     {when}: {(equal ? "the same logits, bit for bit" : "DIFFERENT logits")} ({now.Sum:x16}, {before.Sum:x16} without the adapter)");
        }
        Alone("adapter loaded");
        foreach (int passes in counts)
        {
            Run(passes);   // warm: its kernels' shapes, the scratch and the gates
            var best = Enumerable.Range(0, 3).Select(_ => Run(passes)).ToList();
            Console.WriteLine(C($"passes {passes}:  pp{promptTokens} {promptTokens / best.Min(b => b.Read):F0} tok/s   tg{steps} {steps / best.Min(b => b.Decode):F1} tok/s   a sequence's own memory {best[0].Bytes / 1e6:F1} MB   device in use {DeviceBudget.ProcessHeld().Bytes / 1e9:F2} GB"));
        }
        Alone("after sequences that looped");

        if (rows.Count > 0)
        {
            Console.WriteLine($"log-loss:  {rows.Count} rows, {rows.Sum(r => r.Ids.Length - r.From):N0} reply tokens scored of {rows.Sum(r => r.Ids.Length):N0}");
            double alone = 0;
            foreach (int passes in counts)
            {
                double sum = 0;
                long n = 0;
                foreach (var (ids, from) in rows)
                {
                    var seq = engine.NewSequence(passes);
                    // Up to the last token before the first scored one, then the rest eight rows at a time.
                    engine.Prefill(seq, ids.AsSpan(0, from - 1));
                    sum += ScorePassage(engine, seq, ids[(from - 1)..], 0) * (ids.Length - from);
                    n += ids.Length - from;
                    engine.Release(seq);
                }
                double nll = sum / n;
                alone = passes == counts[0] ? nll : alone;
                Console.WriteLine(C($"passes {passes}:  {nll:F4} nats a token ({(nll / alone - 1) * 100:+0.0;-0.0;0.0}% against {counts[0]})"));
            }
            if (HasOption(args, "--beside") && rows.Count > 1)
            {
                LoopBeside(engine, rows, counts, steps);
            }
        }
        return same ? ExitOk : 1;
    }

    // Four replies given token by token, first all of the model alone, then of the counts in turn: each one's log-loss
    // and furthest logit against the same reply on its own.
    private static void LoopBeside(GpuEngine engine, List<(int[] Ids, int From)> rows, int[] counts, int steps)
    {
        double[] Losses(int[] passes, List<float[]>[] kept)
        {
            var seqs = passes.Select(engine.NewSequence).ToArray();
            var loss = new double[passes.Length];
            int count = Enumerable.Range(0, passes.Length).Min(i => Math.Min(steps, rows[i % rows.Count].Ids.Length - rows[i % rows.Count].From));
            engine.PrefillMany(seqs, passes.Select((_, i) => rows[i % rows.Count].Ids[..rows[i % rows.Count].From]).ToArray());
            for (int t = 0; t + 1 < count; t++)
            {
                engine.StepInPlace(seqs, passes.Select((_, i) => rows[i % rows.Count].Ids[rows[i % rows.Count].From + t]).ToArray());
                for (int i = 0; i < passes.Length; i++)
                {
                    var row = engine.HostLogits(i).ToArray();
                    int next = rows[i % rows.Count].Ids[rows[i % rows.Count].From + t + 1];
                    double max = row.Max(), z = row.Sum(v => Math.Exp(v - max));
                    loss[i] += (Math.Log(z) + max - row[next]) / (count - 1);
                    kept[i].Add(row);
                }
            }
            foreach (var seq in seqs)
            {
                engine.Release(seq);
            }
            return loss;
        }
        foreach (var passes in new[] { new[] { 1, 1, 1, 1 }, Enumerable.Range(0, 4).Select(i => counts[i % counts.Length]).ToArray() })
        {
            var beside = passes.Select(_ => new List<float[]>()).ToArray();
            var together = Losses(passes, beside);
            for (int i = 0; i < passes.Length; i++)
            {
                // Its row alone: the others' places are not there.
                var own = new List<float[]>();
                var seq = engine.NewSequence(passes[i]);
                var (ids, from) = rows[i % rows.Count];
                engine.Prefill(seq, ids.AsSpan(0, from));
                double loss = 0;
                for (int t = 0; t < beside[i].Count; t++)
                {
                    var row = engine.Step(new[] { seq }, new[] { ids[from + t] })[0];
                    double max = row.Max(), z = row.Sum(v => Math.Exp(v - max));
                    loss += (Math.Log(z) + max - row[ids[from + t + 1]]) / beside[i].Count;
                    own.Add(row);
                }
                engine.Release(seq);
                double off = own.Zip(beside[i], (a, b) => a.Zip(b, (x, y) => Math.Abs(x - y)).Average()).Average();
                int same = own.Zip(beside[i], (a, b) => Sampler.ArgMax(a) == Sampler.ArgMax(b) ? 1 : 0).Sum();
                Console.WriteLine(FormattableString.Invariant($"beside:    {string.Join(",", passes)}: reply {i + 1} at {passes[i]} passes: {together[i]:F4} nats beside the others, {loss:F4} alone; logits {off:F3} apart on average, the same first choice {same}/{own.Count}"));
            }
        }
    }

    // Rows of prompt, reasoning and answer as the model's own template writes them, and where the reply begins.
    private static List<(int[] Ids, int From)> LoopRows(string file, string containerDir, HfTokenizer tokenizer, int most, int longest)
    {
        var template = ChatTemplate.Load(containerDir) ?? throw new CliException("the container has no chat template");
        var rows = new List<(int[], int)>();
        int total = 0;
        foreach (string line in File.ReadLines(file).Reverse())   // from the end
        {
            using var doc = JsonDocument.Parse(line);
            string Text(string key) => doc.RootElement.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString()! : "";
            string prompt = template.Apply(Text("prompt"), null, true), reasoning = Text("reasoning"), answer = Text("answer");
            if (reasoning.Length == 0)
            {
                continue;
            }
            string reply = (prompt.TrimEnd().EndsWith("<think>", StringComparison.Ordinal) ? "" : "<think>\n") + reasoning.Trim() + "\n</think>\n\n" + answer.Trim();
            var head = tokenizer.EncodeToIds(prompt).ToArray();
            var ids = head.Concat(tokenizer.EncodeToIds(reply)).Take(longest).ToArray();
            if (ids.Length < head.Length + 32)
            {
                continue;
            }
            rows.Add((ids, head.Length));
            total += ids.Length - head.Length;
            if (total >= most)
            {
                break;
            }
        }
        return rows;
    }
}
