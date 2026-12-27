namespace Amql.Inference;

/// <summary>
/// How many times a plan's depth loop runs (<see cref="DepthLoopOp"/>), and when
/// a token may leave it early.
/// <para>
/// A static count is a different schedule, nothing more: pass p of the loop runs
/// its layers in the slots <c>p == 0 ? l : layers + (p − 1)·core + (l − start)</c>,
/// the planner's formula, which goes on past the trained count. A pass reads only
/// its own visits' slots, so with every token at the same count nothing reads a
/// slot no token wrote: fewer passes leave the skipped visits' slots unused (and
/// unallocated), more passes add slots the plan did not declare, which both
/// runtimes size from the schedule. The count must stay the same for a
/// sequence's whole life: a sequence's caches hold that count's slots only.
/// </para>
/// <para>
/// A per-token exit (<see cref="LoopExitOptions"/>) is not a schedule: a token
/// that leaves after pass k writes nothing in the slots of passes k+1.. of the
/// loop, which a later token's visits there would read at its position. So the
/// token's state is carried forward: each skipped visit of a layer is taken to
/// be the token's last visit of that layer, its key and value rows and its
/// convolutions' inputs copied into the skipped visit's slot. That is what a token
/// at a fixed point of the loop would write, so it is exact at convergence and
/// well defined (deterministic, the same on both runtimes) otherwise.
/// </para>
/// </summary>
public static class LoopDepth
{
    /// <summary><c>--loop-iterations</c>: the loop's passes for every token, in
    /// place of the plan's; null keeps the plan's. Applied by
    /// <see cref="Planner.Plan"/>, so every runtime and engine opened after it is set
    /// runs it.</summary>
    public static int? RequestedIterations { get; set; }

    /// <summary><c>--loop-exit</c>: the per-token early exit runtimes take by
    /// default; null (the default) runs every pass.</summary>
    public static LoopExitOptions? RequestedExit { get; set; }

    /// <summary>Sets <c>--loop-iterations N</c> or <c>--loop-exit T[:min]</c> from
    /// the command line; the error to print, or null.</summary>
    public static string? SetOption(string name, string? value)
    {
        if (name == "--loop-iterations")
        {
            if (!int.TryParse(value, out int passes) || passes < 1)
            {
                return "--loop-iterations needs the number of times the model's loop runs (1 or more; the plan's count when left out)";
            }
            RequestedIterations = passes;
            return null;
        }
        if (name == "--loop-exit")
        {
            try
            {
                RequestedExit = LoopExitOptions.Parse(value ?? "");
                return null;
            }
            catch (FormatException e)
            {
                return e.Message;
            }
        }
        return $"{name} is not a loop option";
    }

    /// <summary>The plan with <see cref="RequestedIterations"/> applied (unchanged
    /// when none is requested); a plan without a loop is refused.</summary>
    public static ComponentOpPlan ApplyRequested(ComponentOpPlan plan) =>
        RequestedIterations is { } passes ? WithPasses(plan, passes) : plan;

    /// <summary>Why the loop of <paramref name="plan"/> cannot run
    /// <paramref name="passes"/> times, or null when it can.</summary>
    public static string? Refusal(ComponentOpPlan plan, int passes)
    {
        if (plan.StateLoop is { } state)
        {
            return passes < 1 ? $"the loop runs at least once, not {passes} times"
                : passes > state.MaxPasses ? $"the loop's pass conditioning was trained for at most {state.MaxPasses} passes, not {passes}"
                : null;
        }
        if (plan.DepthLoop is not { } loop)
        {
            return "this model runs each of its layers once: it has no loop to run more or fewer times";
        }
        if (passes < 1)
        {
            return $"the loop runs at least once, not {passes} times";
        }
        if (plan.Visits is { } visits && !visits.SequenceEqual(Visits(plan.Layers.Count, loop.Start, loop.End, loop.Passes)))
        {
            return "the plan's visit schedule is not the planner's own, so where a pass's cache slots would go is not known";
        }
        return null;
    }

    /// <summary>The plan with its loop run <paramref name="passes"/> times. The
    /// same plan back when that is its count already.</summary>
    public static ComponentOpPlan WithPasses(ComponentOpPlan plan, int passes)
    {
        if (Refusal(plan, passes) is { } refusal)
        {
            throw new UnsupportedOperatorException($"--loop-iterations {passes}: {refusal}");
        }
        if (plan.StateLoop is { } state)
        {
            return state.Passes == passes ? plan
                : plan.WithStateLoop(state.WithPasses(passes), Visits(plan.Layers.Count, state.Start, state.End, passes));
        }
        var loop = plan.DepthLoop!;
        if (loop.Passes == passes)
        {
            return plan;
        }
        var capped = new DepthLoopOp { Start = loop.Start, End = loop.End, Passes = passes, SkipBlocks = loop.SkipBlocks };
        return plan.WithLoop(capped, Visits(plan.Layers.Count, loop.Start, loop.End, passes));
    }

    /// <summary>The planner's visit schedule of a loop over <c>[start, end)</c>:
    /// the layers before it once, its layers once per pass (pass 0 in the layer's
    /// own slot, later passes in slots past the last layer), then the rest.</summary>
    public static IReadOnlyList<LayerVisit> Visits(int layers, int start, int end, int passes)
    {
        int core = end - start;
        var visits = new List<LayerVisit>(layers + (passes - 1) * core);
        for (int l = 0; l < start; l++)
        {
            visits.Add(new LayerVisit(l, 0, l));
        }
        for (int pass = 0; pass < passes; pass++)
        {
            for (int l = start; l < end; l++)
            {
                visits.Add(new LayerVisit(l, pass, pass == 0 ? l : layers + (pass - 1) * core + (l - start)));
            }
        }
        for (int l = end; l < layers; l++)
        {
            visits.Add(new LayerVisit(l, 0, l));
        }
        return visits;
    }

    /// <summary>For each pass of the plan's loop, the schedule index of its last
    /// visit: the loop's output after that pass.</summary>
    public static int[] PassEnds(ComponentOpPlan plan)
    {
        var loop = plan.DepthLoop ?? throw new InvalidOperationException("the plan has no loop");
        var schedule = plan.Schedule;
        var ends = new int[loop.Passes];
        for (int v = 0; v < schedule.Count; v++)
        {
            if (schedule[v].Layer == loop.End - 1 && schedule[v].Pass < loop.Passes)
            {
                ends[schedule[v].Pass] = v;
            }
        }
        return ends;
    }

    /// <summary>‖now − before‖ / ‖now‖, accumulated in double: the convergence
    /// test's measure of how much a pass moved the loop's output. 0 when both are 0.</summary>
    public static double RelativeChange(ReadOnlySpan<float> now, ReadOnlySpan<float> before)
    {
        if (now.Length != before.Length)
        {
            throw new ArgumentException("states of different widths");
        }
        double diff = 0, norm = 0;
        for (int i = 0; i < now.Length; i++)
        {
            double d = (double)now[i] - before[i];
            diff += d * d;
            norm += (double)now[i] * now[i];
        }
        return norm > 0 ? Math.Sqrt(diff / norm) : diff > 0 ? double.PositiveInfinity : 0;
    }

    /// <summary>The cosine between two states, accumulated in double (1 when either is 0).</summary>
    public static double Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length != b.Length)
        {
            throw new ArgumentException("states of different widths");
        }
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        return na > 0 && nb > 0 ? dot / Math.Sqrt(na * nb) : 1;
    }
}

/// <summary>
/// A token leaves the loop after pass k (counted from 1) when k ≥ <see cref="MinPasses"/>
/// and the pass moved the loop's output by less than <see cref="Threshold"/>:
/// <c>‖h_k − h_{k−1}‖ / ‖h_k‖ &lt; Threshold</c> (<see cref="LoopDepth.RelativeChange"/>),
/// h_k the output of the loop's last layer in pass k. The test is strict, so a
/// threshold of 0 never exits; pass 1 has nothing to compare with, so it never
/// exits after the first. The most passes are the plan's (or
/// <c>--loop-iterations</c>).
/// </summary>
public sealed record LoopExitOptions(double Threshold, int MinPasses = 2)
{
    /// <summary>Whether a token that has run <paramref name="passes"/> passes, the
    /// last of which moved its output by <paramref name="change"/>, leaves now.</summary>
    public bool Exits(int passes, double change) => passes >= Math.Max(2, MinPasses) && change < Threshold;

    /// <summary>Parses <c>--loop-exit T[:min]</c>.</summary>
    public static LoopExitOptions Parse(string text)
    {
        var parts = text.Split(':');
        if (parts.Length > 2 ||
            !double.TryParse(parts[0], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double threshold) ||
            threshold < 0 || double.IsNaN(threshold))
        {
            throw new FormatException("--loop-exit needs a threshold ≥ 0 on the relative change of the loop's output, optionally :min passes (e.g. 0.05 or 0.05:2)");
        }
        int min = 2;
        if (parts.Length == 2 && (!int.TryParse(parts[1], out min) || min < 1))
        {
            throw new FormatException("--loop-exit T:min needs a whole number of passes ≥ 1 after the colon");
        }
        return new LoopExitOptions(threshold, min);
    }
}
