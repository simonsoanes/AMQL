using System.Text.Json.Serialization;

namespace Amql.Train.Block;

/// <summary>One figure of a gate: what was measured, the bar it is held to, and whether it passed. A figure with no
/// bar (<see cref="Pass"/> null) is reported only.</summary>
public sealed record GateFigure(string Name, double? Value, string Bar, bool? Pass, string Detail);

/// <summary>
/// The gate a trained block drafter passes before it may serve (docs/block-drafter-generation.md section 6). A drafter
/// never changes output, only speed, so the gate is speed, behind two checks that the speed is real:
/// <list type="number">
/// <item>Trainer against engine: the candidate's drafts from the trainer and from the engine at the held-out anchors
/// agree at least <see cref="Agreement"/> of the time, or the trainer is not training what the engine runs.</item>
/// <item>Lossless: every bench reply with the candidate equals plain decode token for token.</item>
/// <item>Speed: tokens a second over the bench set beat the drafter in service by <see cref="OverService"/>, or plain
/// decode by <see cref="OverPlain"/> when nothing drafts in service.</item>
/// </list>
/// The row-1 margins at differences are reported, without a bar: whether a disagreement is a near-tie.
/// </summary>
public sealed class BlockDrafterGate
{
    public double Agreement { get; init; } = 0.97;
    public double OverService { get; init; } = 0.03;
    public double OverPlain { get; init; } = 0.10;

    /// <summary>What a measure gives the gate. Speeds are tokens a second; <see cref="InService"/> is null when the
    /// model serves no drafter. <see cref="Mismatches"/> counts bench replies that differ from plain decode.</summary>
    public sealed record Measured(long DraftsSame, long DraftsCompared, int Replies, int Mismatches, double Plain, double? InService,
        double Candidate, double? MarginMedian = null, double? MarginMax = null, int? Differences = null);

    public sealed record Result(bool Passed, IReadOnlyList<GateFigure> Figures)
    {
        [JsonIgnore]
        public string Summary => (Passed ? "passed: " : "failed: ") + string.Join("; ", Figures.Where(f => f.Pass is not null)
            .Select(f => $"{f.Name} {(f.Pass == true ? "pass" : "fail")} ({f.Detail})"));
    }

    public Result Judge(Measured m)
    {
        var figures = new List<GateFigure>();
        double? share = m.DraftsCompared > 0 ? (double)m.DraftsSame / m.DraftsCompared : null;
        figures.Add(new GateFigure("agreement", share, $">= {100 * Agreement:F0}% of drafts the same, engine against trainer",
            share >= Agreement, share is { } s ? $"{m.DraftsSame} of {m.DraftsCompared}, {100 * s:F1}%" : "nothing compared"));
        figures.Add(new GateFigure("lossless", m.Replies - m.Mismatches, "every reply equals plain decode",
            m.Replies > 0 && m.Mismatches == 0, m.Replies > 0 ? $"{m.Replies - m.Mismatches} of {m.Replies} replies the same" : "no replies"));
        double baseline = m.InService ?? m.Plain;
        double margin = m.InService is null ? OverPlain : OverService;
        string against = m.InService is null ? "plain decode" : "the drafter in service";
        double? gain = baseline > 0 ? m.Candidate / baseline - 1 : null;
        figures.Add(new GateFigure("speed", m.Candidate, $">= {100 * margin:F0}% over {against}", gain >= margin,
            $"{m.Candidate:F1} tok/s against {baseline:F1} ({against}){(gain is { } g ? $", {100 * g:+0.0;-0.0}%" : "")}; plain {m.Plain:F1}"));
        if (m.Differences is { } d)
        {
            figures.Add(new GateFigure("row-1 margins at differences", m.MarginMedian, "reported only", null,
                d == 0 ? "no row-1 differences" : $"{d} differences, trainer margin median {m.MarginMedian:F3}, max {m.MarginMax:F3}"));
        }
        return new Result(figures.All(f => f.Pass != false), figures);
    }
}
