using System.Text.Json;
using System.Text.Json.Serialization;
using Amql.Merge;
using Amql.Vindex3;

namespace Amql.Cli;

public sealed record GenerationCase(string Prompt, string? Expected = null, string? Contains = null,
    string? Excludes = null, bool Json = false, int MinChars = 1, bool RejectLoops = true);

public sealed record OptimisationSuite(GenerationCase[] Cases, double Margin = 0, int Steps = 64,
    int MinLayers = 1, int MaxTrials = 64, int[]? Windows = null, string? Mixer = null,
    bool Chat = false, int WidthPercent = 0, string Goal = "size", string? AcceptLabel = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] ConvertSettings? Convert = null);

/// <summary>A trial's measured cost. <see cref="KvBytes"/> (goal <c>memory</c> only) is the KV cache and recurrent
/// state of one sequence at the convert context.</summary>
public sealed record TrialMetrics(long StackBytes, double TokensPerSecond,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] long KvBytes = 0);

public sealed record Trial(string Stage, StackReduction Plan, int WidthPercent, bool Accepted,
    int Suitable, string? Failure, string[] Outputs, long Milliseconds, TrialMetrics? Metrics = null);

public static class Optimiser
{
    public static StackReduction Empty => new([], new(), new());

    public static int Run(string[] args) => Program.Optimise(args);

    /// <summary><c>amql-cli convert-mixer</c>.</summary>
    public static int ConvertMixer(string[] args) => Program.ConvertMixerCommand(args);

    public static Trial Search(OptimisationSuite suite, IReadOnlyList<AttentionLayerPolicy> rows,
        Func<StackReduction, int, string[]> generate, Func<GenerationCase, string, string, bool>? judge,
        Action<Trial> report, Func<TrialMetrics>? measurements = null, Func<IReadOnlyList<int>, int[]>? rankConversions = null)
    {
        if (suite.Cases is not { Length: > 0 } cases || cases.Any(c => c == null ||
            string.IsNullOrWhiteSpace(c.Prompt) || c.MinChars < 1) ||
            suite.Margin is < 0 or >= 1 || !double.IsFinite(suite.Margin) ||
            suite.Steps < 1 || suite.MinLayers < 1 || suite.MinLayers > rows.Count ||
            suite.MaxTrials < 1 || suite.Windows?.Any(w => w < 1) == true ||
            suite.Mixer is not (null or LayerOperators.Softmax or LayerOperators.LinearAttention) ||
            suite.WidthPercent is < 0 or > 99 || suite.Goal is not ("size" or "speed" or "structure" or "memory"))
            throw new ArgumentException("Invalid generation suite, bounds or mixer");
        if (suite.Convert != null && (rankConversions == null || suite.WidthPercent > 0))
            throw new ArgumentException("Conversion needs a layer ranking and cannot be combined with a width cut");
        int budget = suite.MaxTrials;
        string[]? baseline = null;
        Trial? selected = null;
        Trial Evaluate(string stage, StackReduction plan, int width)
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            string[] outputs;
            try { outputs = generate(plan, width); }
            catch (MergeException ex) when (width > 0 && ex.Message.StartsWith("cannot reach target-bytes", StringComparison.Ordinal))
            {
                var floor = new Trial(stage, plan, width, false, 0, ex.Message, [], clock.ElapsedMilliseconds);
                report(floor);
                return floor;
            }
            string? failure = null;
            int good = 0;
            for (int i = 0; i < cases.Length; i++)
            {
                var c = cases[i];
                string value = outputs[i].Trim();
                if (value.Length < c.MinChars || value.Contains('\uFFFD') || (c.RejectLoops && Loops(value)) ||
                    (c.Contains != null && !value.Contains(c.Contains, StringComparison.Ordinal)) ||
                    (c.Excludes != null && value.Contains(c.Excludes, StringComparison.Ordinal)) ||
                    (c.Json && !IsJson(value)))
                {
                    failure = $"functional check failed on case {i + 1}";
                    break;
                }
            }
            if (failure == null)
            {
                for (int i = 0; i < cases.Length; i++)
                {
                    var c = cases[i];
                    string reference = c.Expected ?? baseline?[i] ?? outputs[i];
                    if (outputs[i].Trim() == reference.Trim() ||
                        judge?.Invoke(c, reference, outputs[i]) == true)
                        good++;
                }
                if (cases.Length - good > suite.Margin * cases.Length + 1e-10)
                    failure = "quality loss exceeds margin";
            }
            var trial = new Trial(stage, plan, width, failure == null, good, failure, outputs,
                clock.ElapsedMilliseconds, measurements?.Invoke());
            // Explore through a quality-safe but expensive intermediate, e.g. a
            // linear mixer, without losing a cheaper earlier solution.
            if (trial.Accepted && trial.Metrics is { } current &&
                (selected?.Metrics is not { } prior || (suite.Goal == "speed"
                    ? current.TokensPerSecond > prior.TokensPerSecond
                    : suite.Goal == "memory"
                    ? current.StackBytes + current.KvBytes <= prior.StackBytes + prior.KvBytes
                    : current.StackBytes <= prior.StackBytes)))
                selected = trial;
            report(trial);
            return trial;
        }

        var best = Evaluate("baseline", Empty, 0);
        if (!best.Accepted) throw new InvalidOperationException($"Baseline rejected: {best.Failure}");
        baseline = best.Outputs;

        // Each binary search starts at the largest cut and uses a fixed anchor.
        // A rejection never becomes the parent of another candidate.
        void Chop(string stage, int max, Func<int, StackReduction> at, bool width = false)
        {
            int lo = 0, hi = max;
            for (int n = max; lo < hi && budget > 0; n = (lo + hi + 1) / 2)
            {
                budget--;
                var trial = Evaluate(stage, at(n), width ? n : 0);
                if (trial.Accepted) { best = trial; lo = n; }
                else hi = n - 1;
            }
        }

        var order = Enumerable.Range(0, rows.Count).Reverse().ToArray();
        Chop("depth", rows.Count - suite.MinLayers, n => Empty with { Drop = order.Take(n).ToArray() });
        if (suite.Mixer is { } mixer)
        {
            var anchor = best.Plan;
            int[] donors = order.Where(i => rows[i].Operator == mixer).ToArray();
            if (donors.Length == 0) throw new InvalidOperationException($"No {mixer} donor in this stack");
            var targets = order.Except(anchor.Drop).Where(i => rows[i].Operator != mixer &&
                rows[i].Operator is LayerOperators.Softmax or LayerOperators.LinearAttention).ToArray();
            Chop("mixer", targets.Length, n => anchor with
            {
                Mixers = targets.Take(n).ToDictionary(i => i, i => donors.MinBy(d => Math.Abs(i - d)))
            });
        }
        if (suite.Convert != null)
        {
            // Convert softmax layers to trained gated-delta layers, easiest first (the ranking trains each candidate's
            // transfer once); the binary search chooses how many.
            // A layer given another's mixer, or whose mixer another layer takes, keeps its attention.
            var anchor = best.Plan;
            var candidates = order.Except(anchor.Drop).Where(i => !anchor.Mixers.ContainsKey(i) &&
                !anchor.Mixers.ContainsValue(i) && rows[i].Operator == LayerOperators.Softmax).Order().ToArray();
            // Ranking trains every candidate: not when no trial is left to use it.
            var ranked = candidates.Length == 0 || budget <= 0 ? [] : rankConversions!(candidates);
            if (ranked.Except(candidates).Any()) throw new InvalidOperationException("The conversion ranking named a layer it was not offered");
            Chop("convert", ranked.Length, n => anchor with { Convert = ranked.Take(n).Order().ToArray() });
        }
        foreach (int w in (suite.Windows ?? []).Distinct().OrderDescending())
        {
            var anchor = best.Plan;
            var policies = rows.ToList();
            anchor.Apply(policies);
            var targets = order.Except(anchor.Drop).Where(i => anchor.Convert?.Contains(i) != true &&
                policies[i].Operator == LayerOperators.Softmax &&
                (policies[i].Window ?? long.MaxValue) > w).ToArray();
            Chop($"window {w}", targets.Length, n =>
            {
                var windows = new Dictionary<int, int>(anchor.Windows);
                foreach (int i in targets.Take(n)) windows[i] = w;
                return anchor with { Windows = windows };
            });
        }

        Chop("width", suite.WidthPercent, _ => best.Plan, true);
        // Fine search can skip a sensitive layer and retain an earlier cut.
        foreach (int i in order.Except(best.Plan.Drop).Skip(1))
        {
            var p = best.Plan;
            if (budget <= 0 || rows.Count - p.Drop.Length <= suite.MinLayers) break;
            var mixers = new Dictionary<int, int>(p.Mixers);
            var windows = new Dictionary<int, int>(p.Windows);
            mixers.Remove(i);
            windows.Remove(i);
            budget--;
            var trial = Evaluate("fine", new([.. p.Drop, i], mixers, windows) { Convert = p.Convert }, best.WidthPercent);
            if (trial.Accepted) best = trial;
        }
        return suite.Goal == "structure" ? best : selected ?? best;
    }

    // Detect three consecutive copies of a short word sequence. Keep the
    // bound small so long generated documents stay linear in length.
    private static bool Loops(string value)
    {
        var words = value.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        for (int width = 1; width <= 8 && width * 3 <= words.Length; width++)
            for (int i = 0; i + 3 * width <= words.Length; i++)
                if (words.AsSpan(i, 2 * width).SequenceEqual(words.AsSpan(i + width, 2 * width)))
                    return true;
        return false;
    }

    private static bool IsJson(string value)
    {
        try { using var doc = JsonDocument.Parse(value); return true; }
        catch (JsonException) { return false; }
    }
}
