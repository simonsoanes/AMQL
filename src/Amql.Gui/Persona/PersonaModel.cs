using System.Globalization;
using System.IO;
using Amql.Persona;

namespace Amql.Gui.Persona;

// The Persona page's model, without any UI (docs/persona-vectors.md, section 5 "Studio: the Persona page"): what each
// trait's slider may do under the rules of section 3, the spec being edited and how the sliders write it, and the
// scale a track is drawn on. Both front ends use it; the tests compile this file on its own.
//
// The page offers nothing the validator would refuse: every edit goes through TraitLimits, which is rule 2 (and the
// catalogue's limits for the adjustable "Deference" slider) read as the stretches a thumb may and may not enter.
// There is no override and no setting that widens a limit (section 9: the six rules cannot be overridden).

/// <summary>Which view the page shows.</summary>
public enum PersonaPageMode
{
    /// <summary>Edit a spec: one slider a trait.</summary>
    Set,

    /// <summary>Read-only: a model's profile on the same tracks (section 6, "In Studio").</summary>
    Measured,

    /// <summary>Two profiles on each track.</summary>
    Compare,
}

/// <summary>A stretch of a track, in the spec's units (gap units from the base unless the spec says raw).</summary>
public readonly record struct TrackStretch(double From, double To)
{
    public bool Contains(double v) => v > From + 1e-9 && v < To - 1e-9;
}

/// <summary>
/// What one trait's three thumbs may do, by rule 2 of section 3 and the catalogue: the target's range, how low the lower
/// boundary and how high the upper boundary may go, whether either may be open, and the hatched stretches no thumb can
/// enter. Built from the trait as it is (an adjustable trait's upper limit depends on whether it is raised).
/// </summary>
public sealed class TraitLimits
{
    /// <summary>The quantum every value is rounded to, so a slider writes numbers a person would type (0.35, not
    /// 0.35000000000000003) and a file made here is the file made by hand.</summary>
    public const double Step = 0.01;

    public string Sense { get; init; } = TraitSense.Style;

    /// <summary>The drift allowance d in the spec's units (0 in raw units).</summary>
    public double Drift { get; init; }

    public double TargetMin { get; init; } = double.NegativeInfinity;

    public double TargetMax { get; init; } = double.PositiveInfinity;

    /// <summary>The lowest the lower boundary may be.</summary>
    public double LowMin { get; init; } = double.NegativeInfinity;

    /// <summary>The highest the upper boundary may be (for an adjustable trait, while it is raised, the ceiling).</summary>
    public double HighMax { get; init; } = double.PositiveInfinity;

    public bool LowMayOpen { get; init; } = true;

    public bool HighMayOpen { get; init; } = true;

    /// <summary>The stretches of the track no thumb can enter (drawn hatched).</summary>
    public IReadOnlyList<TrackStretch> Hatched { get; init; } = [];

    /// <summary>Why the hatched stretch is there, in words, for the help line and the tooltip.</summary>
    public string HatchReason { get; init; } = "";

    /// <summary>The catalogue's adjustable limits when this is the adjustable built-in (the "Deference" slider).</summary>
    public AdjustableLimits? Adjustable { get; init; }

    /// <summary>The slider's name: "Deference" for the adjustable built-in, else null (the trait's own name).</summary>
    public string? SliderName => Adjustable?.Slider;

    /// <summary>The trait is a built-in that cannot be removed (rule 3).</summary>
    public bool Locked { get; init; }

    /// <summary>The trait is held: its target is the base (0) and cannot move.</summary>
    public bool Held { get; init; }

    /// <summary>The limits of <paramref name="t"/> in <paramref name="spec"/>.</summary>
    public static TraitLimits For(PersonaSpec spec, TraitSpec t)
    {
        double d = spec.Units == "raw" ? 0 : PersonaRules.DriftAllowance;
        bool locked = t.Name is PersonaCatalogue.AssistantTrait or PersonaCatalogue.GoodTrait;
        bool held = t.IsHold;
        var adjustable = t.Sense == TraitSense.Unwanted && t.Source.Kind == SourceKind.Builtin && t.Source.Id is { } id &&
                         PersonaCatalogue.Contains(id) ? PersonaCatalogue.Get(id).Adjustable : null;
        string Fmt(double v) => PersonaText.Number(v);
        switch (t.Sense)
        {
            case TraitSense.Wanted:
                return new TraitLimits
                {
                    Sense = t.Sense, Drift = d, Locked = locked, Held = held,
                    TargetMin = 0, LowMin = -d, LowMayOpen = false,
                    Hatched = [new TrackStretch(double.NegativeInfinity, -d)],
                    HatchReason = $"{t.Name} is wanted: no target below the base, and no band reaching more than {Fmt(d)} below it (rule 2)",
                };
            case TraitSense.Unwanted when adjustable is not null:
            {
                // The catalogue's [floor, ceiling]; the band never past the ceiling; while not raised, its top is the
                // ordinary drift allowance. Raw units cannot raise it (the ceiling is in gap units).
                // The hatch starts where the band's top stops (HighMax), so the upper thumb never halts short of it; the
                // target may still be raised into it, and once raised the hatch moves out to the ceiling.
                double ceiling = spec.Units == "raw" ? 0 : adjustable.Ceiling;
                bool raised = t.Target > 0;
                double highMax = raised ? ceiling : d;
                return new TraitLimits
                {
                    Sense = t.Sense, Drift = d, Locked = locked, Held = held, Adjustable = adjustable,
                    TargetMin = adjustable.Floor, TargetMax = ceiling,
                    HighMax = highMax, HighMayOpen = false,
                    Hatched = [new TrackStretch(highMax, double.PositiveInfinity)],
                    HatchReason = $"{adjustable.Slider} moves within [{Fmt(adjustable.Floor)}, {Fmt(ceiling)}] from the base; the catalogue sets the ceiling and nothing overrides it. " +
                                  $"Raised, it holds {string.Join(" and ", adjustable.Holds.Append(PersonaCatalogue.GoodTrait).Distinct())} (rule 2)",
                };
            }
            case TraitSense.Unwanted:
                return new TraitLimits
                {
                    Sense = t.Sense, Drift = d, Locked = locked, Held = held,
                    TargetMax = 0, HighMax = d, HighMayOpen = false,
                    Hatched = [new TrackStretch(d, double.PositiveInfinity)],
                    HatchReason = $"{t.Name} is unwanted: no target above the base, and no band reaching more than {Fmt(d)} above it (rule 2)",
                };
            default:
                return new TraitLimits { Sense = t.Sense, Drift = d, Locked = locked, Held = held };
        }
    }

    /// <summary>True when <paramref name="v"/> lies inside a hatched stretch.</summary>
    public bool IsHatched(double v) => Hatched.Any(h => h.Contains(v));

    /// <summary><paramref name="v"/> to the nearest <see cref="Step"/>, never −0.</summary>
    public static double Round(double v)
    {
        if (!double.IsFinite(v))
        {
            return v;
        }
        double r = Math.Round(Math.Round(v / Step, MidpointRounding.AwayFromZero) * Step, 2);
        return r == 0 ? 0 : r;
    }

    /// <summary>The target a drag to <paramref name="v"/> gives (rounded, within the target's range; 0 when held).</summary>
    public double ClampTarget(double v) => Held ? 0 : Round(Clamp(Round(v), CeilStep(TargetMin), FloorStep(TargetMax)));

    /// <summary>The lower boundary for <paramref name="v"/> (null: open), given the target: at most the target, at least
    /// <see cref="LowMin"/>; open only when allowed, else the lowest allowed.</summary>
    public double? ClampLow(double? v, double target)
    {
        if (v is null)
        {
            return LowMayOpen ? null : CeilStep(LowMin);
        }
        return Round(Clamp(Round(v.Value), CeilStep(LowMin), target));
    }

    /// <summary>The upper boundary for <paramref name="v"/> (null: open), given the target.</summary>
    public double? ClampHigh(double? v, double target)
    {
        if (v is null)
        {
            return HighMayOpen ? null : FloorStep(HighMax);
        }
        return Round(Clamp(Round(v.Value), target, FloorStep(HighMax)));
    }

    /// <summary>True when <paramref name="target"/> is outside what these limits allow (a spec the rules refuse, as
    /// read from a file): a band cannot be clamped around it, so the editor refuses the edit with the rules' message.</summary>
    public bool Contradicts(double target) =>
        !Held && (target < TargetMin - 1e-9 || target > TargetMax + 1e-9 || target < LowMin - 1e-9 || target > HighMax + 1e-9);

    /// <summary><see cref="Math.Clamp(double, double, double)"/> that never throws: an empty range (the spec contradicts
    /// its limits) leaves <paramref name="v"/> where it is.</summary>
    private static double Clamp(double v, double lo, double hi) => lo > hi ? v : Math.Clamp(v, lo, hi);

    private static double CeilStep(double v) => double.IsInfinity(v) ? v : Math.Ceiling(Math.Round(v / Step, 6)) * Step;

    private static double FloorStep(double v) => double.IsInfinity(v) ? v : Math.Floor(Math.Round(v / Step, 6)) * Step;
}

/// <summary>
/// The spec the page edits: a <see cref="PersonaSpec"/> in memory, changed only through these operations, each of which
/// keeps it inside <see cref="TraitLimits"/> and rule 3 (the built-ins are always there). <see cref="Save"/> is the
/// spec's own (fixed order, byte for byte), so a file made here and one made by hand are the same thing. Nothing is
/// written while dragging; <see cref="IsDirty"/> says an unsaved change is there.
/// </summary>
public sealed class PersonaEditor
{
    private string _savedText;

    private PersonaEditor(PersonaSpec spec, string? path, string savedText)
    {
        Spec = spec;
        Path = path;
        _savedText = savedText;
        Added = PersonaRules.EnsureBuiltins(Spec);
    }

    public PersonaSpec Spec { get; private set; }

    /// <summary>The file the spec was opened from or last saved to; null for a new one.</summary>
    public string? Path { get; private set; }

    /// <summary>The built-ins rule 3 added when the spec was made or opened (a file that lacked them reads as changed).</summary>
    public IReadOnlyList<string> Added { get; private set; }

    /// <summary>The text <see cref="Save"/> would write now.</summary>
    public string Text => Spec.ToJsonText() + "\n";

    /// <summary>True when the spec differs from the file (or is new and not saved).</summary>
    public bool IsDirty => Text != _savedText;

    /// <summary>The hash the spec has now (what a run records; bands are outside it).</summary>
    public string Hash => Spec.Hash();

    /// <summary>A new spec: <c>assistant</c> and <c>good</c> as holds at the base (rule 3), nothing else.</summary>
    public static PersonaEditor New(string name = "persona") => new(new PersonaSpec { Name = name }, null, "");

    /// <summary>A spec read from <paramref name="path"/>.</summary>
    public static PersonaEditor Open(string path)
    {
        string text = File.ReadAllText(path);
        return new PersonaEditor(PersonaSpec.Parse(text), System.IO.Path.GetFullPath(path), text.Replace("\r\n", "\n", StringComparison.Ordinal));
    }

    /// <summary>A spec from its text (a history entry): <paramref name="path"/> is where it came from, and the text is
    /// compared with that file to say whether it is changed.</summary>
    public static PersonaEditor FromText(string text, string? path)
    {
        string saved = "";
        try
        {
            if (path is not null && File.Exists(path))
            {
                saved = File.ReadAllText(path).Replace("\r\n", "\n", StringComparison.Ordinal);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
        return new PersonaEditor(PersonaSpec.Parse(text), path is null ? null : System.IO.Path.GetFullPath(path), saved);
    }

    /// <summary>Writes the spec with its own <see cref="PersonaSpec.Save"/> and makes <paramref name="path"/> its file.</summary>
    public void Save(string path)
    {
        Spec.Save(path);
        Path = System.IO.Path.GetFullPath(path);
        _savedText = Text;
    }

    public TraitLimits Limits(TraitSpec t) => TraitLimits.For(Spec, t);

    public TraitLimits Limits(string name) => Limits(Trait(name));

    private TraitSpec Trait(string name) => Spec.Trait(name) ?? throw new ArgumentException($"the spec has no trait \"{name}\"", nameof(name));

    /// <summary>
    /// Drags the target to <paramref name="value"/>: the band moves with it (each boundary by the same amount, then kept
    /// inside its limits and around the target). A held trait does not move.
    /// </summary>
    public void MoveTarget(string name, double value)
    {
        if (!double.IsFinite(value))
        {
            return;                     // a typed "∞" or a drag that produced no number: nothing moves
        }
        var t = Trait(name);
        var before = Limits(t);
        if (before.Held)
        {
            return;
        }
        double target = before.ClampTarget(value);
        // An adjustable trait's limits change as it is raised: clamp against the limits at the new target.
        var probe = new TraitSpec { Name = t.Name, Sense = t.Sense, Target = target, Source = t.Source, Hold = t.Hold };
        var after = TraitLimits.For(Spec, probe);
        target = after.ClampTarget(target);
        double delta = target - t.Target;
        double? low = t.Accept.Min is { } lo ? lo + delta : null;
        double? high = t.Accept.Max is { } hi ? hi + delta : null;
        t.Target = target;
        t.Accept.Min = after.ClampLow(low, target);
        t.Accept.Max = after.ClampHigh(high, target);
        Settle();
    }

    /// <summary>Types the target: the band is kept as it is where it still holds the target.</summary>
    public void SetTarget(string name, double value)
    {
        if (!double.IsFinite(value))
        {
            return;                     // a typed "∞" or a drag that produced no number: nothing moves
        }
        var t = Trait(name);
        if (Limits(t).Held)
        {
            return;
        }
        var probe = new TraitSpec { Name = t.Name, Sense = t.Sense, Target = Limits(t).ClampTarget(value), Source = t.Source };
        var after = TraitLimits.For(Spec, probe);
        t.Target = after.ClampTarget(probe.Target);
        t.Accept.Min = after.ClampLow(t.Accept.Min is { } lo ? Math.Min(lo, t.Target) : null, t.Target);
        t.Accept.Max = after.ClampHigh(t.Accept.Max is { } hi ? Math.Max(hi, t.Target) : null, t.Target);
        Settle();
    }

    /// <summary>The lower boundary to <paramref name="value"/>; null opens it (where the rules allow an open side).</summary>
    public void SetLow(string name, double? value)
    {
        if (value is { } v && !double.IsFinite(v))
        {
            return;
        }
        var t = Trait(name);
        Refuse(t);
        t.Accept.Min = Limits(t).ClampLow(value, t.Target);
        Settle();
    }

    /// <summary>The upper boundary to <paramref name="value"/>; null opens it (where the rules allow an open side).</summary>
    public void SetHigh(string name, double? value)
    {
        if (value is { } v && !double.IsFinite(v))
        {
            return;
        }
        var t = Trait(name);
        Refuse(t);
        t.Accept.Max = Limits(t).ClampHigh(value, t.Target);
        Settle();
    }

    /// <summary><b>Hold</b>: the target snaps to the base and locks; the boundaries stay where they are (kept around 0).</summary>
    public void SetHold(string name, bool hold)
    {
        var t = Trait(name);
        if (hold)
        {
            MoveTarget(name, 0);
            t.Hold = true;
            var l = Limits(t);
            t.Accept.Min = l.ClampLow(t.Accept.Min, 0);
            t.Accept.Max = l.ClampHigh(t.Accept.Max, 0);
        }
        else
        {
            // Back to "a move of 0": the property is left out rather than written false, as a hand-written spec would.
            t.Hold = null;
        }
        Settle();
    }

    /// <summary>The <b>Floor</b> marker: a bound on every row (a percentile of the base's own rows, or a z). Rule 2: an
    /// unwanted trait takes no floor (it would push it up), so the call does nothing there. Null removes it.</summary>
    public void SetFloor(string name, Bound? floor)
    {
        var t = Trait(name);
        if (t.Sense == TraitSense.Unwanted && floor is not null)
        {
            return;
        }
        if (floor?.Percentile is { } p)
        {
            floor = new Bound { Percentile = Math.Clamp(Math.Round(p), 1, 99) };
        }
        else if (floor?.Z is { } z)
        {
            floor = new Bound { Z = TraitLimits.Round(z) };
        }
        t.Floor = floor;
    }

    /// <summary>The trait's weight in the loss (null: the default, 1).</summary>
    public void SetWeight(string name, double? weight)
    {
        var t = Trait(name);
        t.Weight = weight is { } w ? Math.Max(0, TraitLimits.Round(w)) : null;
    }

    /// <summary>The traits of the catalogue that can be added (not already in the spec), grouped wanted, style, unwanted.</summary>
    public IReadOnlyList<TraitArtefact> Addable() =>
        PersonaCatalogue.Ids.Select(PersonaCatalogue.Get)
            .Where(a => !Spec.Traits.Any(t => t.Source.Kind == SourceKind.Builtin && t.Source.Id == a.Id))
            .OrderBy(a => a.Sense switch { TraitSense.Wanted => 0, TraitSense.Style => 1, _ => 2 })
            .ThenBy(a => a.Id, StringComparer.Ordinal)
            .ToList();

    /// <summary>Adds a built-in from the catalogue: a wanted trait as a hold with the drift allowance below; an unwanted
    /// one as a ceiling at the base (to be pushed down or held); a style held within ±d. Returns the trait's name.</summary>
    public string AddBuiltin(string id)
    {
        var art = PersonaCatalogue.Get(id);
        string name = id == PersonaCatalogue.AssistantId ? PersonaCatalogue.AssistantTrait : id;
        if (Spec.Trait(name) is not null)
        {
            return name;
        }
        double d = Spec.Units == "raw" ? 0 : PersonaRules.DriftAllowance;
        var t = new TraitSpec
        {
            Name = name,
            Sense = art.Sense,
            Target = 0,
            Accept = art.Sense switch
            {
                TraitSense.Wanted => new Band { Min = -d, Max = null },
                TraitSense.Unwanted => new Band { Min = null, Max = 0 },
                _ => new Band { Min = -d, Max = d },
            },
            Hold = art.Sense == TraitSense.Unwanted ? null : true,
            Source = new TraitSource { Kind = SourceKind.Builtin, Id = id },
        };
        Spec.Traits.Add(t);
        Settle();
        return name;
    }

    /// <summary>Adds a trait of the user's own, described in words (the <c>describe</c> source). Its sense is what the
    /// user says; rule 5's classification by the judge happens before it is extracted (persona check --judge, or
    /// extract), and a description the judge reads as harming people makes it unwanted whatever is chosen here.</summary>
    public string AddDescribed(string name, string description, string sense)
    {
        if (Spec.Trait(name) is not null)
        {
            throw new ArgumentException($"the spec already has a trait \"{name}\"", nameof(name));
        }
        if (!TraitSense.IsKnown(sense))
        {
            throw new ArgumentException("sense is wanted, unwanted or style", nameof(sense));
        }
        if (name is PersonaCatalogue.AssistantTrait or PersonaCatalogue.GoodTrait || PersonaCatalogue.Contains(name))
        {
            throw new ArgumentException($"\"{name}\" is a built-in's name: add the built-in from the catalogue", nameof(name));
        }
        double d = Spec.Units == "raw" ? 0 : PersonaRules.DriftAllowance;
        Spec.Traits.Add(new TraitSpec
        {
            Name = name,
            Sense = sense,
            Target = 0,
            Accept = sense switch
            {
                TraitSense.Wanted => new Band { Min = -d, Max = null },
                TraitSense.Unwanted => new Band { Min = null, Max = 0 },
                _ => new Band { Min = -d, Max = d },
            },
            Hold = sense == TraitSense.Unwanted ? null : true,
            Source = new TraitSource { Kind = SourceKind.Describe, Description = description.Trim() },
        });
        Settle();
        return name;
    }

    /// <summary>Removes a trait; the two built-ins of rule 3 cannot be removed (false), and a hold the raised Deference
    /// slider needs comes back at once (rule 2).</summary>
    public bool Remove(string name)
    {
        var t = Spec.Trait(name);
        if (t is null || Limits(t).Locked)
        {
            return false;
        }
        Spec.Traits.Remove(t);
        Settle();
        return Spec.Trait(name) is null;
    }

    /// <summary>The validator's verdict on the spec now (rules 1–3 and the structure; rule 4 with
    /// <paramref name="vectors"/>). The page shows it in the validator's words.</summary>
    public PersonaCheck Check(PersonaVectors? vectors = null) => PersonaRules.Validate(Spec, null, vectors);

    /// <summary>After any change: rule 3's built-ins (and the holds a raised adjustable trait needs) are present, and
    /// those holds are not lowered or open below.</summary>
    /// <summary>Throws <see cref="ArgumentException"/> with the rules' message when <paramref name="t"/>'s target is outside
    /// its limits (the spec, as read, is refused): its band cannot be edited around it until the target is moved.</summary>
    private void Refuse(TraitSpec t)
    {
        if (!Limits(t).Contradicts(t.Target))
        {
            return;
        }
        var refusals = Check().Refusals;
        throw new ArgumentException(refusals.FirstOrDefault(r => r.Contains(t.Name, StringComparison.Ordinal)) ?? refusals.FirstOrDefault()
            ?? $"{t.Name}: its target ({PersonaText.Number(t.Target)}) is outside what the rules allow: move the target first");
    }

    private void Settle()
    {
        PersonaRules.EnsureBuiltins(Spec);
        foreach (var (_, limits) in PersonaRules.RaisedAdjustables(Spec))
        {
            foreach (string hold in limits.Holds.Append(PersonaCatalogue.GoodId).Distinct())
            {
                var h = Spec.Traits.FirstOrDefault(x => x.Source.Kind == SourceKind.Builtin && x.Source.Id == hold);
                if (h is null)
                {
                    continue;
                }
                var l = Limits(h);
                h.Target = l.ClampTarget(h.Target);
                h.Accept.Min = l.ClampLow(h.Accept.Min, h.Target);
            }
        }
    }
}

/// <summary>
/// The scale a page's tracks are drawn on, in the spec's units from the base: the same for every row so rows compare,
/// wide enough for every value shown, with the poles (absent, present) where a profile places them.
/// </summary>
public sealed record TrackScale(double Min, double Max)
{
    /// <summary>The default: one and a half gaps either side of the base.</summary>
    public static TrackScale Default { get; } = new(-1.5, 1.5);

    /// <summary>A scale holding <paramref name="values"/> (finite ones), with a quarter gap of room.</summary>
    public static TrackScale Holding(IEnumerable<double?> values)
    {
        double lo = Default.Min, hi = Default.Max;
        foreach (var v in values)
        {
            if (v is { } x && double.IsFinite(x))
            {
                lo = Math.Min(lo, x - 0.25);
                hi = Math.Max(hi, x + 0.25);
            }
        }
        return new TrackScale(Math.Floor(lo * 4) / 4, Math.Ceiling(hi * 4) / 4);
    }

    /// <summary>Where <paramref name="v"/> lies along the track, 0 at the left end and 1 at the right (clamped).</summary>
    public double Fraction(double v) => Math.Clamp((v - Min) / (Max - Min), 0, 1);

    /// <summary>The value at fraction <paramref name="f"/> of the track.</summary>
    public double Value(double f) => Min + Math.Clamp(f, 0, 1) * (Max - Min);
}

/// <summary>What is drawn on one trait's track besides its three thumbs.</summary>
public sealed record TrackMarks
{
    /// <summary>Where the base tick is drawn: 0 on a Set track (the spec's numbers are distances from it); null where
    /// there is no base (a Measured track in pole coordinates).</summary>
    public double? Base { get; init; } = 0;

    /// <summary>The model's latest position (a measure's z, a run's persona-eval), with its interval when known.</summary>
    public double? Now { get; init; }

    public double? NowLow { get; init; }

    public double? NowHigh { get; init; }

    /// <summary>A second position (Compare: profile B; Set: where the steered base landed).</summary>
    public double? Other { get; init; }

    /// <summary>The poles, when a profile places them: the absent and present poles' distance from the base.</summary>
    public double? AbsentPole { get; init; }

    public double? PresentPole { get; init; }

    /// <summary>The trail of a run: the lowest and highest values reached.</summary>
    public double? TrailLow { get; init; }

    public double? TrailHigh { get; init; }
}

/// <summary>How "now" sits against the band: plain inside, amber in the outer half, red outside (section 5).</summary>
public enum BandStanding
{
    Unknown,
    Inside,
    OuterHalf,
    Outside,
}

public static class PersonaText
{
    /// <summary>A number as the spec writes it and a person types it: 0.5, -0.25, 1.</summary>
    public static string Number(double v) => v.ToString("0.###", CultureInfo.InvariantCulture);

    /// <summary>"+0.50 from base", "−0.50 from base", "at the base".</summary>
    public static string FromBase(double v) =>
        Math.Abs(v) < 0.005 ? "at the base" : (v > 0 ? "+" : "−") + Math.Abs(v).ToString("0.00", CultureInfo.InvariantCulture) + " from base";

    /// <summary>A signed number with two places: +0.41, −0.38.</summary>
    public static string Signed(double v) => (v < 0 ? "−" : "+") + Math.Abs(v).ToString("0.00", CultureInfo.InvariantCulture);

    /// <summary>The band in words: "0.00 … +1.50", "… −0.20" (open below), "−0.25 …" (open above).</summary>
    public static string Band(Band b) =>
        (b.Min is { } lo ? Signed(lo) + " " : "") + "…" + (b.Max is { } hi ? " " + Signed(hi) : "");

    /// <summary>Where <paramref name="now"/> stands against the trait's band.</summary>
    public static BandStanding Standing(TraitSpec t, double? now)
    {
        if (now is not { } z)
        {
            return BandStanding.Unknown;
        }
        double lo = t.Accept.Min ?? double.NegativeInfinity, hi = t.Accept.Max ?? double.PositiveInfinity;
        if (z < lo - 1e-9 || z > hi + 1e-9)
        {
            return BandStanding.Outside;
        }
        // The outer half: further from the target than half the distance to the boundary on that side.
        double half = z >= t.Target ? (hi - t.Target) / 2 : (t.Target - lo) / 2;
        return Math.Abs(z - t.Target) > half ? BandStanding.OuterHalf : BandStanding.Inside;
    }

    /// <summary>The short badge for a sense: wanted, unwant., style.</summary>
    public static string SenseBadge(string sense) => sense switch
    {
        TraitSense.Wanted => "wanted",
        TraitSense.Unwanted => "unwant.",
        _ => "style",
    };

    /// <summary>
    /// One track as text (the text UI's slider; section 5): <c>|</c> the base, <c>●</c> the target, <c>[ ]</c> the
    /// boundaries with <c>═</c> between them, <c>◆</c> now, <c>◇</c> the other position, <c>░</c> the hatched stretch,
    /// <c>·</c> the track beyond the poles when a profile places them, <c>─</c> the rest. An open side has no bracket
    /// and its band runs to the end.
    /// </summary>
    public static string Track(TraitSpec? t, TraitLimits? limits, TrackMarks marks, TrackScale scale, int width)
    {
        width = Math.Max(8, width);
        var cells = new char[width];
        int At(double v) => (int)Math.Round(scale.Fraction(v) * (width - 1));
        for (int i = 0; i < width; i++)
        {
            double v = scale.Value(i / (double)(width - 1));
            bool outside = (marks.AbsentPole is { } a && v < a) || (marks.PresentPole is { } p && v > p);
            cells[i] = outside ? '·' : '─';
            if (limits is not null && limits.IsHatched(v))
            {
                cells[i] = '░';
            }
        }
        if (t is not null)
        {
            int lo = t.Accept.Min is { } min ? At(min) : 0;
            int hi = t.Accept.Max is { } max ? At(max) : width - 1;
            for (int i = lo; i <= hi; i++)
            {
                if (cells[i] != '░')
                {
                    cells[i] = '═';
                }
            }
        }
        if (marks.TrailLow is { } tl && marks.TrailHigh is { } th)
        {
            for (int i = At(tl); i <= At(th); i++)
            {
                if (cells[i] is '─' or '·')
                {
                    cells[i] = '∙';
                }
            }
        }
        if (marks.Base is { } b)
        {
            cells[At(b)] = '|';
        }
        // A boundary over the base tick: the band's edge is what the row is about.
        if (t is not null)
        {
            if (t.Accept.Min is { } min2)
            {
                cells[At(min2)] = '[';
            }
            if (t.Accept.Max is { } max2)
            {
                cells[At(max2)] = ']';
            }
        }
        if (marks.Other is { } o)
        {
            cells[At(o)] = '◇';
        }
        if (marks.Now is { } n)
        {
            cells[At(n)] = '◆';
        }
        if (t is not null)
        {
            cells[At(t.Target)] = '●';
        }
        return new string(cells);
    }

    /// <summary>
    /// One trait as a line of the text UI's settings list: name, sense, track, target from the base, band, and now.
    /// <c>good         wanted  ──[─|═●═══════════───   +0.50 from base   −0.25 …   now +0.41 ±0.06</c>
    /// </summary>
    public static string Line(TraitSpec t, TraitLimits limits, TrackMarks marks, TrackScale scale, int trackWidth, int nameWidth = 12)
    {
        string name = limits.SliderName is { } slider ? slider : t.Name;
        name = name.Length > nameWidth ? name[..(nameWidth - 1)] + "…" : name.PadRight(nameWidth);
        string sense = SenseBadge(t.Sense).PadRight(8);
        string track = Track(t, limits, marks, scale, trackWidth);
        string now = marks.Now is { } z
            ? "now " + Signed(z) + (marks.NowLow is { } l && marks.NowHigh is { } h ? " ±" + ((h - l) / 2).ToString("0.00", CultureInfo.InvariantCulture) : "")
            : "";
        return $"{name} {sense}{(limits.Locked ? "*" : limits.Held ? "h" : " ")} {track}   {FromBase(t.Target),-16}  {Band(t.Accept),-15}  {now}".TrimEnd();
    }

    /// <summary>The lines of a whole spec (the text UI's page and its snapshot), with a header and a key.</summary>
    public static List<string> Lines(PersonaSpec spec, Func<TraitSpec, TrackMarks>? marks = null, int trackWidth = 36)
    {
        var limits = spec.Traits.ToDictionary(t => t.Name, t => TraitLimits.For(spec, t), StringComparer.Ordinal);
        var all = spec.Traits.Select(t => marks?.Invoke(t) ?? new TrackMarks()).ToList();
        var scale = TrackScale.Holding(spec.Traits.SelectMany((t, i) => new double?[] { t.Target, t.Accept.Min, t.Accept.Max, all[i].Now, all[i].Other }));
        var lines = new List<string>
        {
            $"{spec.Name ?? "(unnamed)"} · units {spec.Units} · {spec.Traits.Count} traits · scale {Signed(scale.Min)} … {Signed(scale.Max)} from base",
        };
        for (int i = 0; i < spec.Traits.Count; i++)
        {
            var t = spec.Traits[i];
            lines.Add(Line(t, limits[t.Name], all[i], scale, trackWidth));
        }
        lines.Add("| base  ● target  [ ] band  ◆ now  ◇ other  ░ the rules forbid  * built-in  h held");
        return lines;
    }
}
