using System.Diagnostics;
using System.Globalization;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// ── distil loop-depth: how many of the loop's passes does a token need? ─────────
//
// A looped model runs a range of its layers several times for every token. If many tokens are settled
// before the last pass, those passes could be skipped for them; if a few would gain from one more, they
// could have it. This measures both, before any mechanism is trusted.
//
// "Stopping the loop after pass k" means running whatever follows the loop from pass k's output: the
// layers after it (a tail) and the final norm, which under a block residual reads a mix over the bank
// of block inputs. The host cannot run a tail, so each count is run through the engine as a static
// count of passes (LoopDepth.WithPasses, what --loop-iterations sets): the same text, every position's
// distribution, one model load a count. A pass reads only its own visits' cache slots, so a token's
// first k passes are the same in every run of k or more: the loop's output after each pass, read from
// the run with the most passes, gives the convergence test's numbers for every k exactly.
//
// Reported per count: how often its choice is the trained count's, the mean KL to the trained
// distribution (over the trained count's --top tokens, the rest one outcome: a lower bound), and both
// by the trained count's confidence. Then, per threshold on the relative change of the loop's output
// over a pass (‖h_k − h_{k−1}‖/‖h_k‖, or --cosine on its cosine), the share of tokens that would stop
// at each k, the visits that saves, and how often their choice is the trained count's; and the share
// still moving at the last trained pass, with how often one pass more changes their choice.

internal static partial class Program
{
    // distil loop-depth <container> (--text <corpus.txt> [--window 512] | --prompts <file> [--max-tokens 256])
    //   [--sample 4096] [--counts 1,2,3,4] [--thresholds 0.005,0.01,0.02,0.05,0.1,0.2] [--min-passes 2] [--top 256] [--piece 128]
    private static int DistilLoopDepth(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil loop-depth requires a container directory");
        string? textPath = OptionValue(args, "--text"), promptsPath = OptionValue(args, "--prompts");
        if ((textPath is null) == (promptsPath is null))
        {
            throw new CliException("give --text <corpus.txt> (the text as it stands) or --prompts <file> (the model's own replies to them)");
        }
        if (LoopDepth.RequestedIterations is not null || LoopDepth.RequestedExit is not null)
        {
            throw new CliException("distil loop-depth runs each count itself: leave out --loop-iterations and --loop-exit");
        }
        int sample = IntOption(args, "--sample", 4096), window = IntOption(args, "--window", 512);
        int maxTokens = IntOption(args, "--max-tokens", 256), top = Math.Max(1, IntOption(args, "--top", 256));
        int minPasses = IntOption(args, "--min-passes", 2);
        int piece = Math.Clamp(IntOption(args, "--piece", 128), 1, GpuEngine.DepthChunk);
        bool thinking = HasOption(args, "--think");
        double[] thresholds = (OptionValue(args, "--thresholds") ?? "0.005,0.01,0.02,0.05,0.1,0.2")
            .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(x => double.Parse(x, CultureInfo.InvariantCulture)).ToArray();
        double[] cosines = (OptionValue(args, "--cosines") ?? "0.999,0.998,0.995,0.99,0.98")
            .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(x => double.Parse(x, CultureInfo.InvariantCulture)).ToArray();
        var tokenizer = Tokenizer(dir);
        string component = OptionValue(args, "--component") ?? "target";

        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, component, store);
        var loop = plan.DepthLoop ?? throw new CliException("this model runs each of its layers once: there is no loop to measure");
        int trained = loop.Passes, layers = plan.Layers.Count, core = loop.End - loop.Start;
        int[] counts = (OptionValue(args, "--counts") is { } list
                ? list.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(x => int.Parse(x, CultureInfo.InvariantCulture))
                : Enumerable.Range(1, trained + 1))
            .Append(trained).Distinct().Order().ToArray();
        if (counts[0] < 1)
        {
            throw new CliException("--counts are numbers of passes, from 1");
        }
        foreach (int count in counts)
        {
            if (LoopDepth.Refusal(plan, count) is { } refusal)
            {
                throw new CliException(refusal);
            }
        }
        int tail = layers - loop.End;
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"loop [{loop.Start}, {loop.End}) x{trained} of {layers} layers, {tail} after it{(plan.BlockResidual is not null ? ", a block residual" : "")}: " +
            $"stopping after pass k runs {(tail > 0 ? "the tail and " : "")}the head from pass k's output, measured through the engine, one run a count ({string.Join(", ", counts)})"));

        // The runs: the trained count first (its choices are the reference, and with --prompts its replies are the text).
        var clock = Stopwatch.StartNew();
        bool cpu = !CudaShim.Enabled;
        if (cpu)
        {
            Console.Error.WriteLine("no GPU: reading on the planned CPU path, a token at a time");
        }
        var report = LoopDepthMeasure.Run(plan, counts, top,
            p => cpu ? new LoopDepthMeasure.CpuReader(p, store) : new LoopDepthMeasure.GpuReader(p, store, piece),
            reader => LoopDepthText(dir, tokenizer, reader, textPath, promptsPath, sample, window, maxTokens, thinking, args),
            line => Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{line} ({clock.Elapsed.TotalSeconds:F0} s)")));
        PrintLoopDepth(report, thresholds, cosines, minPasses);
        return ExitOk;
    }

    /// <summary>The token sequences to read, each with the first position kept: the text in windows,
    /// or each prompt with the trained model's greedy reply, kept from the prompt's last token.</summary>
    private static List<(int[] Ids, int From)> LoopDepthText(string dir, HfTokenizer tokenizer, ILoopDepthReader reader, string? textPath,
        string? promptsPath, int sample, int window, int maxTokens, bool thinking, string[] args)
    {
        var sequences = new List<(int[], int)>();
        int positions = 0;
        if (textPath is not null)
        {
            var ids = tokenizer.EncodeToIds(File.ReadAllText(textPath));
            for (int start = 0; start < ids.Count && positions < sample; start += window)
            {
                var part = ids.Skip(start).Take(Math.Min(window, sample - positions)).ToArray();
                sequences.Add((part, 0));
                positions += part.Length;
            }
            return sequences;
        }
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var stop = ResolveStopTokens(dir, tokenizer);
        var variables = EffortVariables(args);
        foreach (string prompt in Lines(promptsPath!))
        {
            if (positions >= sample)
            {
                break;
            }
            var ids = PromptIds(template, tokenizer, [], prompt, thinking, variables);
            var reply = reader is LoopDepthMeasure.GpuReader gpu
                ? Greedy(gpu.Engine, ids, stop, maxTokens)
                : GreedyRows(((LoopDepthMeasure.CpuReader)reader).Runtime, ids, stop, maxTokens);
            int[] all = [.. ids, .. reply];
            sequences.Add((all, ids.Length - 1));
            positions += all.Length - (ids.Length - 1);
            Console.Error.Write($"\r{sequences.Count} replies, {positions} positions");
        }
        Console.Error.WriteLine();
        return sequences;
    }

    /// <summary>A greedy reply on the planned CPU path.</summary>
    private static int[] GreedyRows(GenericRuntime runtime, int[] prompt, IReadOnlySet<int> stop, int maxTokens)
    {
        runtime.ResetSession();
        float[] logits = [];
        foreach (int token in prompt)
        {
            logits = runtime.FinalNormAndHead(runtime.StepForward(token)).Row(0).ToArray();
        }
        var output = new List<int>();
        for (int i = 0; i < maxTokens; i++)
        {
            int best = LensMax(logits);
            output.Add(best);
            if (stop.Contains(best))
            {
                break;
            }
            logits = runtime.FinalNormAndHead(runtime.StepForward(best)).Row(0).ToArray();
        }
        return output.ToArray();
    }

    private static void PrintLoopDepth(LoopDepthReport report, double[] thresholds, double[] cosines, int minPasses)
    {
        static string Pct(double x) => double.IsNaN(x) ? "    -" : string.Create(CultureInfo.InvariantCulture, $"{100 * x,5:F1}");
        int n = report.Positions;
        var all = report.ByCount();
        var trainedRow = all.Single(r => r.Passes == report.Trained);
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{n} positions; the trained count ({report.Trained}) gives its choice a share of ≥ 0.9 at {Pct((double)trainedRow.ByBucket[0].Positions / n).Trim()}%, " +
            $"0.5-0.9 at {Pct((double)trainedRow.ByBucket[1].Positions / n).Trim()}%, below 0.5 at {Pct((double)trainedRow.ByBucket[2].Positions / n).Trim()}%"));
        Console.WriteLine();
        Console.WriteLine("passes  visits  agree%   mean KL   agree% settled  leaning  uncertain");
        foreach (var row in all)
        {
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{row.Passes,6}  {Pct(row.Visits)}%  {Pct(row.Agree)}  {row.MeanKl,8:F4}   {Pct(row.ByBucket[0].Agree),13}  {Pct(row.ByBucket[1].Agree),7}  {Pct(row.ByBucket[2].Agree),9}"));
        }
        bool extra = report.Counts.Contains(report.Trained + 1);
        foreach (var (name, values, cos) in new[] { ("relative change ‖h_k − h_{k−1}‖/‖h_k‖ <", thresholds, false), ("cosine(h_k, h_{k−1}) ≥", cosines, true) })
        {
            if (values.Length == 0)
            {
                continue;
            }
            Console.WriteLine();
            Console.WriteLine($"a token stops after pass k ≥ {Math.Max(2, minPasses)} when the {name} the threshold (estimated from the static counts):");
            var stops = Enumerable.Range(1, report.Trained).Select(k => $"stop@{k}").ToArray();
            Console.WriteLine($"threshold  {string.Join("  ", stops)}  passes  visits  agree%  mean KL  agree% of stopped  moving at {report.Trained}{(extra ? $"  of them {report.Trained + 1} changes" : "")}");
            foreach (double t in values)
            {
                var row = report.ByThreshold(t, cos, minPasses);
                string shares = string.Join("  ", row.StopShare.Select((s, i) => Pct(s).PadLeft(stops[i].Length)));
                string more = extra ? $"  {Pct(row.ExtraChanges),15}" : "";
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"{t,9:G4}  {shares}  {row.MeanPasses,6:F2}  {Pct(row.Visits)}%  {Pct(row.Agree)}  {row.MeanKl,7:F4}  {Pct(row.AgreeStopped),17}  {Pct(row.Unsettled),11}{more}"));
            }
        }
        Console.WriteLine();
        Console.WriteLine("The thresholds' rows give each token its stopping count's choice from a run where every token ran that count; an adaptive run also");
        Console.WriteLine("changes what later tokens attend to (carried-forward rows), which only a run with --loop-exit shows (entail bench).");
    }
}
