using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Merge;

public static partial class LoraTrainer
{
    /// <summary>
    /// How the trainer holds the frozen weights, decided before any is read, and refused when nothing fits
    /// <paramref name="budget"/> (<see cref="ComputeBudget.MemoryBudgetBytes"/>):
    /// <list type="bullet">
    /// <item>Resident f32 (every weight widened once, the exact reference path) when the container's f32 size
    /// (<see cref="Vindex3Container.WidenedF32Bytes"/>) plus the cached prefixes fits.</item>
    /// <item>Otherwise the lean working set: weights read as stored (BF16 bits, block-scaled FP4/FP8 packs), routed
    /// experts and large tables read from the container's memory map when used, what is kept bounded by
    /// <see cref="ComputeBudget.LeanRamBytes"/>. The trainer only needs gradients for A and B, so nothing has to be
    /// widened whole.</item>
    /// </list>
    /// The cached prefixes are one residual row (streams × hidden f32) per position of every example, anchors at
    /// their prompt plus <see cref="LoraTrainOptions.AnchorTokens"/>; they are held on top of either.
    /// </summary>
    public static WeightWorkingSet ChooseWorkingSet(Vindex3Container container, ComponentOpPlan plan, IEnumerable<LoraExample> examples,
        IReadOnlyList<LoraExample>? anchors, LoraTrainOptions options, long budget, Action<object>? log = null, long? leanRam = null)
    {
        long positions = examples.Sum(e => (long)Tokens(e).Length) +
                         (anchors ?? []).Sum(a => (long)a.Prompt.Length + options.AnchorTokens);
        long prefix = checked(positions * plan.ResidualWidth * 4);
        long f32 = checked(container.WidenedF32Bytes() + prefix);
        long lean = checked((leanRam ?? ComputeBudget.LeanRamBytes) + prefix);
        var chosen = options.WorkingSet ?? (f32 <= budget ? WeightWorkingSet.ResidentF32 : WeightWorkingSet.Lean);
        long need = chosen switch
        {
            WeightWorkingSet.ResidentF32 => f32,
            WeightWorkingSet.Lean => lean,
            _ => throw new MergeException($"the LoRA trainer holds its weights resident in f32 or lean (as stored), not {chosen}"),
        };
        if (need > budget)
        {
            string asked = options.WorkingSet is null ? "" : $" ({chosen} was asked for)";
            throw new MergeException($"LoRA training needs {GiB(need)}{asked}, over this host's {GiB(budget)} memory budget: " +
                $"the weights {GiB(need - prefix)} ({(chosen == WeightWorkingSet.Lean ? "lean, as stored" : "in f32")}) and the cached " +
                $"prefixes {GiB(prefix)} ({positions} positions × {plan.ResidualWidth} f32). Use fewer or shorter examples, " +
                "or a larger AMQL_MEMORY_GB on a host that has it");
        }
        log?.Invoke(new
        {
            kind = "memory", workingSet = chosen.ToString(), weightsBytes = need - prefix, prefixBytes = prefix, budgetBytes = budget,
            note = chosen == WeightWorkingSet.Lean
                ? "weights as stored, read from the container as used: the f32 copy would not fit"
                : "weights resident in f32",
        });
        return chosen;
    }

    /// <summary>Why the weights alone could not be held for LoRA training on this host (in f32 or lean), or null
    /// when they can: what a server checks before it starts a run, without the examples.</summary>
    public static string? WeightsRefusal(Vindex3Container container, long budget)
    {
        long f32 = container.WidenedF32Bytes();
        return f32 <= budget || ComputeBudget.LeanRamBytes <= budget ? null
            : $"LoRA training would hold the weights in f32 ({GiB(f32)}) or lean ({GiB(ComputeBudget.LeanRamBytes)}), " +
              $"over this host's {GiB(budget)} memory budget";
    }

    private static string GiB(long bytes) => $"{bytes / (double)(1L << 30):0.0} GiB";
}
