using Amql.Hf;
using System.Diagnostics;
using System.Text.Json;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

internal static partial class Program
{
    /// <summary>
    /// <c>expert-context-eval &lt;container&gt; --hints &lt;bin&gt; --cases &lt;jsonl&gt; --out &lt;jsonl&gt; [--tokens 96] [--say 48]</c>: what a hint gives back
    /// of a conversation that was cut away. A case is {"prompts": [[{"role","content"},...],...], "runs": [[prompt, hint or -1, strength,
    /// weighs 0/1, 1 to hint the prompt too, reply tokens hinted], ...]}. The model answers prompt 0, the whole conversation; each run
    /// then scores that answer after its own prompt, and says its own beginning.
    /// </summary>
    private static int ExpertContextEval(string[] args)
    {
        string containerDir = Arg(args, 0) ?? throw new CliException("expert-context-eval requires a container directory");
        string Need(string name) => OptionValue(args, name) ?? throw new CliException($"expert-context-eval: missing '{name}'");
        int tokens = IntOption(args, "--tokens", 96), say = IntOption(args, "--say", 48);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        using var session = new DecodeSession(Planner.Plan(container, "target", store), store);
        var engine = session.DeviceEngine() ?? throw new CliException($"expert-context-eval needs the GPU engine ({session.GpuRefusal})");
        var tokenizer = HfTokenizer.FromTokenizerFile(Path.Combine(containerDir, "tokenizer.json"));
        var template = ChatTemplate.Load(containerDir) ?? throw new CliException("the container has no chat template");
        using var bin = new BinaryReader(File.OpenRead(Need("--hints")));
        int hints = bin.ReadInt32(), layers = bin.ReadInt32(), experts = bin.ReadInt32();
        var values = new float[hints * layers * experts];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = bin.ReadSingle();
        }
        var routed = engine.RoutedExperts;
        var ends = new HashSet<int>(new[] { "<|im_end|>", "<|endoftext|>" }.Select(t => tokenizer.EncodeToIds(t)).Where(i => i.Count == 1).Select(i => i[0]));
        var cases = File.ReadLines(Need("--cases")).Select(line =>
        {
            using var doc = JsonDocument.Parse(line);
            return (Prompts: doc.RootElement.GetProperty("prompts").EnumerateArray().Select(p => tokenizer.EncodeToIds(template.Apply(
                    p.EnumerateArray().Select(m => new ChatMessage(m.GetProperty("role").GetString()!, m.GetProperty("content").GetString()!)).ToList())).ToArray()).ToArray(),
                Runs: doc.RootElement.GetProperty("runs").EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray());
        }).ToList();

        // Greedy replies of the sequences, given what each says first.
        List<int>[] Say(GpuSequence[] seqs, int[] next, int most, Action<int> before)
        {
            var said = seqs.Select(_ => new List<int>()).ToArray();
            var open = seqs.Select(_ => true).ToArray();
            for (int t = 0; t < most; t++)
            {
                for (int s = 0; s < seqs.Length; s++)
                {
                    open[s] &= !ends.Contains(next[s]);
                    if (open[s])
                    {
                        said[s].Add(next[s]);
                    }
                }
                if (!open.Any(o => o) || t + 1 == most)
                {
                    break;
                }
                before(t);
                engine.StepInPlace(seqs, next);
                next = seqs.Select((_, s) => Sampler.ArgMax(engine.HostLogits(s))).ToArray();
            }
            return said;
        }

        static float Loss(ReadOnlySpan<float> row, int token)
        {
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
            return (float)(max + Math.Log(z) - row[token]);
        }

        var clock = Stopwatch.StartNew();
        var answers = new List<int[]>();
        foreach (var group in cases.Chunk(GpuEngine.MaxBatch))
        {
            var seqs = group.Select(_ => engine.NewSequence()).ToArray();
            var first = engine.PrefillMany(seqs, group.Select(c => c.Prompts[0]).ToArray());
            answers.AddRange(Say(seqs, first.Select(l => Sampler.ArgMax(l)).ToArray(), tokens, _ => { }).Select(a => a.ToArray()));
            foreach (var seq in seqs)
            {
                engine.Release(seq);
            }
        }
        Console.WriteLine(FormattableString.Invariant($"answered:  {cases.Count} cases in {clock.Elapsed.TotalSeconds:F0} s"));

        using var written = new StreamWriter(Need("--out"));
        for (int c = 0; c < cases.Count; c++)
        {
            var (prompts, all) = cases[c];
            int[] answer = answers[c];
            var loss = new List<float[]>();
            var spoken = new List<string>();
            foreach (var runs in all.Chunk(GpuEngine.MaxBatch))
            {
                var loaded = runs.Select(r => r[1] < 0 ? null : engine.LoadExpertHint(Enumerable.Range(0, layers).Select(l => routed[l] == 0 ? null
                    : values.AsSpan(((int)r[1] * layers + l) * experts, routed[l]).ToArray().Select(v => v * r[2]).ToArray()).ToArray(), r[3] != 0)).ToArray();
                (GpuSequence[] Seqs, float[][] First) Begin()
                {
                    var seqs = runs.Select(_ => engine.NewSequence()).ToArray();
                    for (int s = 0; s < runs.Length; s++)
                    {
                        engine.SetExpertHint(seqs[s], runs[s][4] != 0 ? loaded[s] : null);
                    }
                    return (seqs, engine.PrefillMany(seqs, runs.Select(r => prompts[(int)r[0]]).ToArray()).Select(l => l.ToArray()).ToArray());
                }
                void At(GpuSequence[] seqs, int t)
                {
                    for (int s = 0; s < runs.Length; s++)
                    {
                        engine.SetExpertHint(seqs[s], t < runs[s][5] ? loaded[s] : null);
                    }
                }
                void End(GpuSequence[] seqs)
                {
                    foreach (var seq in seqs)
                    {
                        engine.Release(seq);
                    }
                }

                var (read, start) = Begin();
                var of = runs.Select(_ => new float[answer.Length]).ToArray();
                for (int s = 0; s < runs.Length && answer.Length > 0; s++)
                {
                    of[s][0] = Loss(start[s], answer[0]);
                }
                for (int at = 0; at + 1 < answer.Length; at += 8)
                {
                    int rows = Math.Min(8, answer.Length - 1 - at), from = at;
                    At(read, at);
                    engine.VerifyMany(read, read.Select(_ => answer[from..(from + rows)]).ToArray());
                    Parallel.For(0, read.Length * rows, r => of[r / rows][from + r % rows + 1] = Loss(engine.HostLogits(r), answer[from + r % rows + 1]));
                    foreach (var seq in read)
                    {
                        engine.Accept(seq, rows);
                    }
                }
                End(read);
                loss.AddRange(of);
                if (say > 0)
                {
                    var (talk, opening) = Begin();
                    spoken.AddRange(Say(talk, opening.Select(l => Sampler.ArgMax(l)).ToArray(), say, t => At(talk, t)).Select(t => tokenizer.Decode(t)));
                    End(talk);
                }
                foreach (var hint in loaded.OfType<DeviceExpertHint>())
                {
                    engine.FreeExpertHint(hint);
                }
            }
            written.WriteLine(JsonSerializer.Serialize(new { id = c, answer = tokenizer.Decode(answer), loss, says = spoken }));
        }
        Console.WriteLine(FormattableString.Invariant($"scored:    {cases.Count} cases in {clock.Elapsed.TotalSeconds:F0} s"));
        return ExitOk;
    }
}
