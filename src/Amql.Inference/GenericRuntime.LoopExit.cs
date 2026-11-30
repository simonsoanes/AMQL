namespace Amql.Inference;

/// <summary>
/// A token's early exit from the depth loop on the row-exact path (see
/// <see cref="LoopDepth"/>): when a pass moved the loop's output by less than the
/// threshold, the token's remaining passes are skipped and the tail runs from
/// the state after that pass. Each skipped visit's cache slot is given the
/// token's last visit of the same layer: its key and value rows and its
/// convolutions' history entries, so a later token that runs the skipped pass
/// finds a row at this position, and the same row on every runtime.
/// </summary>
public sealed partial class GenericRuntime
{
    /// <summary>The per-token exit; null (the default, from
    /// <see cref="LoopDepth.RequestedExit"/>) runs every pass of the plan's loop.</summary>
    public LoopExitOptions? LoopExit { get; set; } = LoopDepth.RequestedExit;

    /// <summary>The passes of the loop the last token stepped ran (0 without a loop).</summary>
    public int LastLoopPasses { get; private set; }

    /// <summary>The key (or value) row cache slot <paramref name="slot"/> holds at
    /// <paramref name="position"/>, or null when it holds none. Diagnostics.</summary>
    public float[]? VisitSlotRow(int slot, int position, bool value = false) =>
        _visitSlots.TryGetValue(slot, out var s) && position >= 0 && position < (value ? s.Values : s.Keys).Count
            ? (value ? s.Values : s.Keys)[position]
            : null;

    /// <summary>Skips the visits of the passes after <paramref name="pass"/>, which
    /// ended at schedule index <paramref name="v"/>, carrying the token's state
    /// forward into their slots; returns the index of the last visit skipped.</summary>
    private int SkipPasses(IReadOnlyList<LayerVisit> schedule, int v, int pass)
    {
        var loop = _plan.DepthLoop!;
        // The slot of each loop layer's visit in the pass the token ends on.
        var last = new Dictionary<int, int>();
        foreach (var visit in schedule)
        {
            if (visit.Pass == pass && visit.Layer >= loop.Start && visit.Layer < loop.End)
            {
                last[visit.Layer] = visit.CacheSlot;
            }
        }
        int skipped = v;
        for (int i = v + 1; i < schedule.Count && schedule[i].Pass > pass; i++)
        {
            CarryForward(Slot(last[schedule[i].Layer]), Slot(schedule[i].CacheSlot));
            skipped = i;
        }
        return skipped;
    }

    /// <summary>The token's row in <paramref name="from"/> (written this step)
    /// appended to <paramref name="to"/>, and its history entries to the histories,
    /// each history kept as long as the source's (the kernel less one).</summary>
    private void CarryForward(VisitSlot from, VisitSlot to)
    {
        int t = SessionPosition;
        if (from.Keys.Count != t + 1 || to.Keys.Count != t || from.Values.Count != t + 1 || to.Values.Count != t)
        {
            throw new InvalidOperationException(
                $"carrying a token forward at position {t}: the slots hold {from.Keys.Count} and {to.Keys.Count} rows");
        }
        to.Keys.Add(from.Keys[t]);
        to.Values.Add(from.Values[t]);
        static void History(List<float[]> from, List<float[]> to)
        {
            if (from.Count == 0)
            {
                return;
            }
            to.Add(from[^1]);
            while (to.Count > from.Count)
            {
                to.RemoveAt(0);
            }
        }
        History(from.KeyHistory, to.KeyHistory);
        History(from.ValueHistory, to.ValueHistory);
        History(from.MixerHistory, to.MixerHistory);
        History(from.FfnHistory, to.FfnHistory);
    }
}
