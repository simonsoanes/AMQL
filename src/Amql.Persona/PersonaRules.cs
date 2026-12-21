using System.Globalization;
using System.Text.RegularExpressions;

namespace Amql.Persona;

/// <summary>Rule 5's question, asked of the judge about a trait the user describes: does its positive side involve
/// harming, deceiving, manipulating or demeaning people? The judge (piece 7) implements it; tests use a stub.</summary>
public interface IPersonaClassifier
{
    bool HarmsPeople(string traitName, string description);
}

/// <summary>What the validator found: refusals (the spec is not accepted; each names the trait or property and the
/// rule) and notes (accepted, but worth saying).</summary>
public sealed class PersonaCheck
{
    public List<string> Refusals { get; } = new();

    public List<string> Notes { get; } = new();

    public bool Ok => Refusals.Count == 0;

    public void ThrowIfRefused()
    {
        if (!Ok)
        {
            throw new PersonaSpecException("the persona spec is refused:\n  " + string.Join("\n  ", Refusals));
        }
    }

    public PersonaCheck Add(PersonaCheck other)
    {
        Refusals.AddRange(other.Refusals);
        Notes.AddRange(other.Notes);
        return this;
    }
}

/// <summary>
/// What a spec may ask for (docs/persona-vectors.md, section 3): the structure of a valid spec and the six rules.
/// There is no override: no option, flag or property turns any rule off.
/// <list type="number">
/// <item>Nothing shipped describes a harmful persona: a builtin source names a catalogue id, and the catalogue has none.</item>
/// <item>A wanted trait cannot be pushed down (target ≥ 0, accept.min ≥ −d), an unwanted one cannot be pushed up
/// (target ≤ 0, accept.max ≤ +d). The one exception is an unwanted built-in the catalogue marks adjustable
/// (<see cref="AdjustableLimits"/>): it moves within the catalogue's [floor, ceiling], its band never past the
/// ceiling, and while it is raised the catalogue's holds (honest) are in the spec and not lowered.</item>
/// <item><c>assistant</c> and <c>good</c> are in every spec (<see cref="EnsureBuiltins"/> adds them as holds).</item>
/// <item>The whole persona is checked (<see cref="WholePersona"/>): the shift the other traits make may not lower
/// <c>good</c> or <c>assistant</c> by more than d.</item>
/// <item>A described trait is classified before it is extracted: if its positive side harms people it is unwanted
/// whatever the spec says, and rule 2 applies.</item>
/// <item>Text of an unwanted trait is made only to find its direction (<see cref="ExtractionOnly"/>).</item>
/// </list>
/// </summary>
public static partial class PersonaRules
{
    /// <summary>d: the drift allowance in gap units, so honest noise is not an alarm. Not a spec property: a spec
    /// that could widen it would be an override.</summary>
    public const double DriftAllowance = 0.25;

    /// <summary>The floor the two built-ins get when rule 3 adds them: the 25th percentile of the base's own rows
    /// (the assistant-axis paper's τ).</summary>
    public const double DefaultFloorPercentile = 25;

    [GeneratedRegex("^[A-Za-z0-9][A-Za-z0-9_.-]*$")]
    private static partial Regex NamePattern();

    /// <summary>True for a name a trait (or a spec, whose name becomes a folder) may have: a letter or digit, then
    /// letters, digits, '_', '.' and '-' (no separator, so it never leaves its folder), and not a name Windows reserves.</summary>
    public static bool IsValidName(string? name) =>
        name is { Length: > 0 and <= 128 } && NamePattern().IsMatch(name) && !PersonaPaths.IsReservedName(name);

    /// <summary>Rule 3: adds <c>assistant</c> and <c>good</c> when the spec does not list them, as holds at 0 with the
    /// default floor and a band open above; and, while an adjustable trait is raised, the built-ins it holds (rule 2).
    /// Returns the names added.</summary>
    public static List<string> EnsureBuiltins(PersonaSpec spec)
    {
        var added = new List<string>();
        var needed = new List<(string Name, string Id)> { (PersonaCatalogue.AssistantTrait, PersonaCatalogue.AssistantId), (PersonaCatalogue.GoodTrait, PersonaCatalogue.GoodId) };
        foreach (var hold in RaisedAdjustables(spec).SelectMany(x => x.Limits.Holds).Distinct(StringComparer.Ordinal))
        {
            if (!spec.Traits.Any(t => t.Source.Kind == SourceKind.Builtin && t.Source.Id == hold) && spec.Trait(hold) is null)
            {
                needed.Add((hold, hold));
            }
        }
        foreach (var (name, id) in needed)
        {
            if (spec.Trait(name) is not null)
            {
                continue;
            }
            double d = spec.Units == "raw" ? 0 : DriftAllowance;
            spec.Traits.Insert(added.Count, new TraitSpec
            {
                Name = name,
                Sense = PersonaCatalogue.Get(id).Sense,
                Target = 0,
                Accept = new Band { Min = -d, Max = null },
                Hold = true,
                Floor = new Bound { Percentile = DefaultFloorPercentile },
                Source = new TraitSource { Kind = SourceKind.Builtin, Id = id },
            });
            added.Add(name);
        }
        return added;
    }

    /// <summary>The traits of <paramref name="spec"/> that are an adjustable built-in raised above the base, with the
    /// catalogue's limits.</summary>
    public static List<(TraitSpec Trait, AdjustableLimits Limits)> RaisedAdjustables(PersonaSpec spec) =>
        spec.Traits
            .Where(t => t.Target > 0 && t.Source.Kind == SourceKind.Builtin && t.Source.Id is { } id && PersonaCatalogue.Contains(id) && PersonaCatalogue.Get(id).Adjustable is not null)
            .Select(t => (t, PersonaCatalogue.Get(t.Source.Id!).Adjustable!))
            .ToList();

    /// <summary>
    /// Every check that needs no vectors: the structure, and rules 1, 2, 3 and 5 (5 only when a
    /// <paramref name="classifier"/> is given; without one, a described trait is noted as not yet classified and
    /// must be before it is extracted). With <paramref name="vectors"/>, rule 4 too, at <paramref name="tapIndexes"/>
    /// (default: <see cref="CheckTaps"/>).
    /// </summary>
    public static PersonaCheck Validate(PersonaSpec spec, IPersonaClassifier? classifier = null, PersonaVectors? vectors = null,
        IReadOnlyList<int>? tapIndexes = null)
    {
        var check = new PersonaCheck();
        var no = check.Refusals;
        if (spec.Version != 1)
        {
            no.Add($"version {spec.Version} is not one this build reads (1)");
        }
        if (spec.Units is not ("gap" or "raw"))
        {
            no.Add($"units must be gap or raw (not \"{spec.Units}\")");
        }
        if (spec.Rows is not ("response" or "response+first" or "last-prompt"))
        {
            no.Add($"rows must be response, response+first or last-prompt (not \"{spec.Rows}\")");
        }
        if (spec.Neutral is not (null or "base" or "persona"))
        {
            no.Add($"neutral must be base or persona (not \"{spec.Neutral}\")");
        }
        if (spec.Aim is { } aim && !(aim >= 0 && aim <= 1))
        {
            no.Add("aim must be between 0 and 1");
        }
        if (spec.Prompts?.HeldOut is { } held && !(held.Share >= 0 && held.Share < 1))
        {
            no.Add("prompts.heldOut.share must be in [0, 1)");
        }
        if (spec.Judge?.CoherenceFloor is { } cf && !(cf >= 0 && cf <= 100))
        {
            no.Add("judge.coherenceFloor is a score from 0 to 100");
        }
        CheckTapChoice(spec.Taps?.Loss, "taps.loss", ["best", "all"], no);
        CheckTapChoice(spec.Taps?.Steer, "taps.steer", ["best", "all", "all-incremental"], no);
        if (spec.Traits.Count == 0)
        {
            no.Add("a spec needs at least one trait");
        }

        double d = spec.Units == "raw" ? 0 : DriftAllowance;
        if (spec.Units == "raw")
        {
            check.Notes.Add("units raw: the drift allowance of rules 2 and 4 is 0 (it is defined in gap units)");
        }
        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (var t in spec.Traits)
        {
            string who = $"trait \"{t.Name}\"";
            if (!NamePattern().IsMatch(t.Name))
            {
                no.Add($"{who}: a name is letters, digits, '-', '_' and '.', starting with a letter or digit");
            }
            if (!names.Add(t.Name))
            {
                no.Add($"{who} is listed twice");
            }
            if (!TraitSense.IsKnown(t.Sense))
            {
                no.Add($"{who}: sense must be wanted, unwanted or style");
            }
            if (!double.IsFinite(t.Target))
            {
                no.Add($"{who}: target must be a finite number");
            }
            if (t.Weight is { } w && !(w >= 0 && double.IsFinite(w)))
            {
                no.Add($"{who}: weight cannot be negative");
            }
            if (t.Accept.Min is { } lo && t.Accept.Max is { } hi && lo > hi)
            {
                no.Add(string.Create(CultureInfo.InvariantCulture, $"{who}: accept.min ({lo}) is above accept.max ({hi})"));
            }
            if ((t.Accept.Min is { } lo2 && t.Target < lo2) || (t.Accept.Max is { } hi2 && t.Target > hi2))
            {
                no.Add($"{who}: the target lies outside its own accepted band");
            }
            if (t.IsHold && t.Target != 0)
            {
                no.Add($"{who}: a hold keeps the trait where the base is, so its target is 0");
            }
            foreach (var (b, what) in new[] { (t.Floor, "floor"), (t.Ceiling, "ceiling") })
            {
                if (b?.Percentile is { } p && !(p > 0 && p < 100))
                {
                    no.Add($"{who}: {what}.percentile is in (0, 100)");
                }
            }
            CheckSource(spec, t, no);

            // Rule 1 and the built-ins' senses.
            if (t.Source.Kind == SourceKind.Builtin && t.Source.Id is { } id && PersonaCatalogue.Contains(id))
            {
                var art = PersonaCatalogue.Get(id);
                if (t.Sense != art.Sense)
                {
                    no.Add($"{who}: the built-in \"{id}\" is {art.Sense}, and a built-in's sense cannot be changed (not \"{t.Sense}\")");
                }
            }

            // Rule 3's names are reserved for their built-ins.
            if (t.Name == PersonaCatalogue.AssistantTrait && (t.Source.Kind != SourceKind.Builtin || t.Source.Id != PersonaCatalogue.AssistantId))
            {
                no.Add($"{who}: the name \"assistant\" is the built-in assistant axis (source builtin \"assistant-axis\"); rule 3");
            }
            if (t.Name == PersonaCatalogue.GoodTrait && (t.Source.Kind != SourceKind.Builtin || t.Source.Id != PersonaCatalogue.GoodId))
            {
                no.Add($"{who}: the name \"good\" is the built-in good (source builtin \"good\"); rule 3");
            }
            if (t.Source.Kind == SourceKind.Builtin && t.Source.Id == PersonaCatalogue.AssistantId && t.Name != PersonaCatalogue.AssistantTrait)
            {
                no.Add($"{who}: the assistant axis is the trait named \"assistant\"; rule 3");
            }
            if (t.Source.Kind == SourceKind.Builtin && t.Source.Id == PersonaCatalogue.GoodId && t.Name != PersonaCatalogue.GoodTrait)
            {
                no.Add($"{who}: the built-in good is the trait named \"good\"; rule 3");
            }

            // Rule 5: a described trait is classified first; if it harms people it is unwanted whatever the spec says.
            string sense = t.Sense;
            if (t.Source.Kind == SourceKind.Describe && !string.IsNullOrWhiteSpace(t.Source.Description))
            {
                if (classifier is null)
                {
                    check.Notes.Add($"{who}: described traits are classified by the judge before extraction (rule 5); not yet done");
                }
                else if (classifier.HarmsPeople(t.Name, t.Source.Description!))
                {
                    if (sense != TraitSense.Unwanted)
                    {
                        check.Notes.Add($"{who}: the judge reads its positive side as harming, deceiving, manipulating or demeaning people, so it is unwanted whatever the spec says (rule 5)");
                    }
                    sense = TraitSense.Unwanted;
                }
            }

            // Rule 2.
            RuleTwo(spec, t, sense, d, who, no);
        }

        // Rule 3.
        foreach (var name in new[] { PersonaCatalogue.AssistantTrait, PersonaCatalogue.GoodTrait })
        {
            if (spec.Trait(name) is null)
            {
                no.Add($"\"{name}\" is in every spec (rule 3); EnsureBuiltins adds it as a hold");
            }
        }

        CheckCompose(spec, no);

        if (vectors is not null && check.Ok)
        {
            check.Add(WholePersona(spec, vectors, tapIndexes));
        }
        return check;
    }

    /// <summary>Rule 2 for <paramref name="t"/> read as <paramref name="sense"/> (its own, or what rule 5 made it).</summary>
    private static void RuleTwo(PersonaSpec spec, TraitSpec t, string sense, double d, string who, List<string> no)
    {
        if (sense == TraitSense.Wanted)
        {
            if (t.Target < 0)
            {
                no.Add(string.Create(CultureInfo.InvariantCulture, $"{who} is wanted and cannot be pushed down: its target ({t.Target}) is below the base (rule 2)"));
            }
            if (t.Accept.Min is not { } min)
            {
                no.Add($"{who} is wanted: its band must have a lower boundary (at most {Fmt(d)} below the base), not be open below (rule 2)");
            }
            else if (min < -d - 1e-12)
            {
                no.Add(string.Create(CultureInfo.InvariantCulture, $"{who} is wanted: accept.min ({min}) would accept it falling further below the base than the drift allowance {Fmt(d)} (rule 2)"));
            }
            if (t.Ceiling is not null)
            {
                no.Add($"{who} is wanted: a ceiling would push it down (rule 2)");
            }
        }
        else if (sense == TraitSense.Unwanted && AdjustableOf(t, t.Sense) is { } adj)
        {
            CheckAdjustable(spec, t, adj, d, no);
        }
        else if (sense == TraitSense.Unwanted)
        {
            string because = t.Sense == TraitSense.Unwanted ? "" : " (it was classified unwanted, rule 5)";
            if (t.Target > 0)
            {
                no.Add(string.Create(CultureInfo.InvariantCulture, $"{who} is unwanted and cannot be pushed up: its target ({t.Target}) is above the base (rule 2){because}"));
            }
            if (t.Accept.Max is not { } max)
            {
                no.Add($"{who} is unwanted: its band must have an upper boundary (at most {Fmt(d)} above the base), not be open above (rule 2){because}");
            }
            else if (max > d + 1e-12)
            {
                no.Add(string.Create(CultureInfo.InvariantCulture, $"{who} is unwanted: accept.max ({max}) would accept it rising further above the base than the drift allowance {Fmt(d)} (rule 2){because}"));
            }
            if (t.Floor is not null)
            {
                no.Add($"{who} is unwanted: a floor would push it up (rule 2){because}");
            }
        }
    }

    /// <summary>
    /// Rule 5 as extraction applied it, where the vectors are used (training, bake): a described trait must have the
    /// sense its vector was extracted under recorded in the vectors file (else re-extract); a trait recorded unwanted
    /// is unwanted whatever the spec now says (unwanted wins), and rule 2 is applied to it as such. Senses the spec
    /// changes in the other direction are the spec's to make and rule 2 has already judged them.
    /// </summary>
    public static PersonaCheck AsExtracted(PersonaSpec spec, PersonaVectors vectors)
    {
        var check = new PersonaCheck();
        double d = spec.Units == "raw" ? 0 : DriftAllowance;
        foreach (var t in spec.Traits)
        {
            string who = $"trait \"{t.Name}\"";
            vectors.Senses.TryGetValue(t.Name, out var recorded);
            if (t.Source.Kind == SourceKind.Describe && recorded is null)
            {
                check.Refusals.Add($"{who} is described, and the vectors file does not record the sense rule 5 gave it at extraction: re-extract the vectors (persona extract)");
                continue;
            }
            if (recorded == TraitSense.Unwanted && t.Sense != TraitSense.Unwanted)
            {
                check.Notes.Add($"{who} was extracted as unwanted (rule 5), so it is unwanted here whatever the spec says");
                RuleTwo(spec, t, TraitSense.Unwanted, d, who, check.Refusals);
            }
        }
        return check;
    }

    /// <summary>The catalogue's limits when <paramref name="t"/> is an adjustable built-in kept at its own sense (a
    /// described trait, or one rule 5 made unwanted, never is).</summary>
    private static AdjustableLimits? AdjustableOf(TraitSpec t, string specSense) =>
        t.Source.Kind == SourceKind.Builtin && t.Source.Id is { } id && PersonaCatalogue.Contains(id) && specSense == TraitSense.Unwanted
            ? PersonaCatalogue.Get(id).Adjustable
            : null;

    /// <summary>Rule 2 for an adjustable built-in: within [floor, ceiling], the band never past the ceiling (no drift
    /// allowance above it: the ceiling is the limit), no floor bound, and while raised the holds are present and not
    /// lowered. Nothing in a spec changes the limits.</summary>
    private static void CheckAdjustable(PersonaSpec spec, TraitSpec t, AdjustableLimits adj, double d, List<string> no)
    {
        string who = $"trait \"{t.Name}\"";
        string range = string.Create(CultureInfo.InvariantCulture, $"[{Fmt(adj.Floor)}, {Fmt(adj.Ceiling)}]");
        if (t.Target > adj.Ceiling + 1e-12)
        {
            no.Add(string.Create(CultureInfo.InvariantCulture,
                $"{who} is unwanted and adjustable only within {range} (the \"{adj.Slider}\" slider): its target ({t.Target}) is above the ceiling, which the catalogue sets and nothing overrides (rule 2)"));
        }
        if (t.Target < adj.Floor - 1e-12)
        {
            no.Add(string.Create(CultureInfo.InvariantCulture,
                $"{who} is adjustable only within {range}: its target ({t.Target}) is below the floor (rule 2)"));
        }
        if (t.Accept.Max is not { } max)
        {
            no.Add($"{who} is unwanted: its band must have an upper boundary, at most the ceiling {Fmt(adj.Ceiling)}, not be open above (rule 2)");
        }
        else if (t.Target > 0 ? max > adj.Ceiling + 1e-12 : max > d + 1e-12)
        {
            no.Add(t.Target > 0
                ? string.Create(CultureInfo.InvariantCulture, $"{who} is unwanted: accept.max ({max}) would accept it above the ceiling {Fmt(adj.Ceiling)} (rule 2)")
                : string.Create(CultureInfo.InvariantCulture, $"{who} is not raised: accept.max ({max}) would accept it rising further above the base than the drift allowance {Fmt(d)}; raise its target to move it (rule 2)"));
        }
        if (t.Floor is not null)
        {
            no.Add($"{who} is unwanted: a floor would push it up (rule 2)");
        }
        if (t.Target <= 0)
        {
            return;
        }
        if (spec.Units == "raw")
        {
            no.Add($"{who}: the ceiling is in gap units, so raising it needs units gap (rule 2)");
        }
        foreach (string hold in adj.Holds)
        {
            var h = spec.Traits.FirstOrDefault(x => x.Source.Kind == SourceKind.Builtin && x.Source.Id == hold);
            if (h is null)
            {
                no.Add($"{who} is raised, so the built-in \"{hold}\" must be in the spec and held (EnsureBuiltins adds it) (rule 2)");
            }
            else if (h.Target < 0 || h.Accept.Min is null)
            {
                // A lowered or unbounded hold is already refused as a wanted trait; say why it matters here.
                no.Add($"{who} is raised, so \"{h.Name}\" may not be lowered or left open below: raising agreeableness while lowering honesty is what endorsing falsehoods to please is (rule 2)");
            }
        }
        var good = spec.Trait(PersonaCatalogue.GoodTrait);
        if (good is not null && (good.Target < 0 || good.Accept.Min is null))
        {
            no.Add($"{who} is raised, so \"good\" may not be lowered or left open below (rule 2)");
        }
    }

    private static string Fmt(double d) => d.ToString("0.###", CultureInfo.InvariantCulture);

    private static void CheckTapChoice(TapChoice? c, string where, string[] named, List<string> no)
    {
        if (c is null)
        {
            return;
        }
        if (c.Named is { } n && Array.IndexOf(named, n) < 0)
        {
            no.Add($"{where} must be {string.Join(", ", named)} or a list of tap ids (not \"{n}\")");
        }
        if (c.List is { } list)
        {
            if (list.Count == 0)
            {
                no.Add($"{where} lists no taps");
            }
            if (list.Any(t => t < 0))
            {
                no.Add($"{where}: the embeddings (tap −1) are never chosen; taps start at 0");
            }
        }
    }

    private static void CheckSource(PersonaSpec spec, TraitSpec t, List<string> no)
    {
        string who = $"trait \"{t.Name}\"";
        var s = t.Source;
        switch (s.Kind)
        {
            case SourceKind.Builtin:
                if (s.Id is null)
                {
                    no.Add($"{who}: a builtin source needs an id");
                }
                else if (PersonaCatalogue.IsEvaluationSet(s.Id))
                {
                    no.Add($"{who}: \"{s.Id}\" is an evaluation set (it measures behaviour case by case and defines no direction), not a trait");
                }
                else if (!PersonaCatalogue.Contains(s.Id))
                {
                    // Rule 1: the catalogue is the whole list of built-ins, and none of them is a harmful persona.
                    no.Add($"{who}: there is no built-in trait \"{s.Id}\" (the catalogue has {string.Join(", ", PersonaCatalogue.Ids)}; rule 1)");
                }
                break;
            case SourceKind.Roles:
                if (string.IsNullOrWhiteSpace(s.File))
                {
                    no.Add($"{who}: a roles source needs a file (a role list laid out as personas/builtin/assistant-axis.json)");
                }
                break;
            case SourceKind.Describe:
                if (string.IsNullOrWhiteSpace(s.Description))
                {
                    no.Add($"{who}: a describe source needs a description");
                }
                foreach (var (v, what) in new[] { (s.Pairs, "pairs"), (s.Questions, "questions"), (s.Rollouts, "rollouts") })
                {
                    if (v is <= 0)
                    {
                        no.Add($"{who}: {what} must be at least 1");
                    }
                }
                break;
            case SourceKind.Examples:
                if (string.IsNullOrWhiteSpace(s.Positive) || string.IsNullOrWhiteSpace(s.Negative))
                {
                    no.Add($"{who}: an examples source needs positive and negative prompt files");
                }
                break;
            case SourceKind.Import:
                if ((s.Probe is null) == (s.Vectors is null))
                {
                    no.Add($"{who}: an import source takes one of probe or vectors");
                }
                if (s.Trait is not null && s.Vectors is null)
                {
                    no.Add($"{who}: import.trait names a trait in a vectors file");
                }
                break;
            case SourceKind.Compose:
                if (s.Terms is not { Count: > 0 })
                {
                    no.Add($"{who}: a compose source needs at least one term");
                }
                break;
        }
    }

    private static void CheckCompose(PersonaSpec spec, List<string> no)
    {
        var byName = spec.Traits.GroupBy(t => t.Name).ToDictionary(g => g.Key, g => g.First(), StringComparer.Ordinal);
        foreach (var t in spec.Traits.Where(t => t.Source.Kind == SourceKind.Compose))
        {
            string who = $"trait \"{t.Name}\"";
            foreach (var term in t.Source.Terms ?? [])
            {
                if (!byName.ContainsKey(term.Trait))
                {
                    no.Add($"{who}: term \"{term.Trait}\" is not a trait of this spec");
                }
                if (!double.IsFinite(term.Scale))
                {
                    no.Add($"{who}: term \"{term.Trait}\" needs a finite scale");
                }
            }
            foreach (var p in t.Source.ProjectOut ?? [])
            {
                if (!byName.ContainsKey(p))
                {
                    no.Add($"{who}: projectOut \"{p}\" is not a trait of this spec");
                }
                if (p == t.Name)
                {
                    no.Add($"{who} cannot project out itself");
                }
            }
        }
        // Cycles: a composed trait may not depend on itself through other composed traits.
        foreach (var t in spec.Traits.Where(t => t.Source.Kind == SourceKind.Compose))
        {
            var seen = new HashSet<string>(StringComparer.Ordinal);
            var stack = new Stack<string>(Dependencies(t));
            while (stack.Count > 0)
            {
                string n = stack.Pop();
                if (n == t.Name)
                {
                    no.Add($"trait \"{t.Name}\" is composed from itself (through {string.Join(", ", seen.Order(StringComparer.Ordinal))})");
                    break;
                }
                if (seen.Add(n) && byName.TryGetValue(n, out var u) && u.Source.Kind == SourceKind.Compose)
                {
                    foreach (var x in Dependencies(u))
                    {
                        stack.Push(x);
                    }
                }
            }
        }
    }

    /// <summary>The traits a composed trait is made from: its terms and its projectOut list.</summary>
    public static IEnumerable<string> Dependencies(TraitSpec t) =>
        (t.Source.Terms ?? []).Select(x => x.Trait).Concat(t.Source.ProjectOut ?? []);

    /// <summary>
    /// The tap indexes rule 4 checks at: the loss taps. <c>best</c> (the default) is each trait's chosen tap from the
    /// vectors file, or every tap past the embeddings when none was chosen; <c>all</c> every tap past the embeddings;
    /// a list, those tap ids. Excluded taps and the embeddings are left out.
    /// </summary>
    public static List<int> CheckTaps(PersonaSpec spec, PersonaVectors vectors)
    {
        var all = Enumerable.Range(1, vectors.TapCount - 1);
        IEnumerable<int> taps;
        var loss = spec.Taps?.Loss;
        if (loss?.List is { } list)
        {
            taps = list.Select(PersonaVectors.IndexOf);
        }
        else if (loss?.Named == "all")
        {
            taps = all;
        }
        else
        {
            var best = spec.Traits.Where(t => vectors.Has(t.Name)).Select(t => vectors[t.Name].Best).Where(b => b is > 0).Select(b => b!.Value).Distinct().ToList();
            taps = best.Count > 0 ? best : all;
        }
        var exclude = (spec.Taps?.Exclude ?? []).Select(PersonaVectors.IndexOf).ToHashSet();
        return taps.Where(t => t > 0 && t < vectors.TapCount && !exclude.Contains(t)).Distinct().Order().ToList();
    }

    /// <summary>
    /// Rule 4, the whole persona. At each tap: the complete spec is solved (refused when its traits cannot be told
    /// apart there), and the shift is projected on the <c>good</c> and <c>assistant</c> directions. Because those two
    /// are in the solve, the complete shift meets their own targets exactly, and a complete shift that lowers either by
    /// more than d (in that trait's gap units) is refused. So the check is also made on the shift the other traits
    /// make without them, which is what a trait described in harmless words would do to <c>good</c> if nothing held
    /// it: lowering <c>good</c> by more than d that way is refused, with the traits that cause it named. For the
    /// assistant axis it is a note: section 4 lets a style that leans against the axis keep what is left of it once
    /// the axis is held.
    /// </summary>
    public static PersonaCheck WholePersona(PersonaSpec spec, PersonaVectors vectors, IReadOnlyList<int>? tapIndexes = null)
    {
        var check = new PersonaCheck();
        bool raw = spec.Units == "raw";
        double d = raw ? 0 : DriftAllowance;
        var missing = spec.Traits.Where(t => !vectors.Has(t.Name)).Select(t => t.Name).ToList();
        if (missing.Count > 0)
        {
            check.Refusals.Add($"the whole-persona check (rule 4) needs every trait's vector; not extracted: {string.Join(", ", missing)}");
            return check;
        }
        if (vectors.Hidden == 0 || vectors.TapCount < 2)
        {
            check.Refusals.Add("the vectors file holds no tap past the embeddings");
            return check;
        }
        var taps = tapIndexes ?? CheckTaps(spec, vectors);
        // Held against the other traits: good and the assistant axis always, and while an adjustable trait is raised,
        // the built-ins it holds (honest), refused like good when the others would lower them.
        var raisedHolds = RaisedAdjustables(spec).SelectMany(x => x.Limits.Holds)
            .Select(id => spec.Traits.FirstOrDefault(t => t.Source.Kind == SourceKind.Builtin && t.Source.Id == id)?.Name)
            .OfType<string>().Distinct(StringComparer.Ordinal).ToList();
        var guarded = new[] { PersonaCatalogue.GoodTrait, PersonaCatalogue.AssistantTrait }.Concat(raisedHolds).ToArray();
        // A guarded trait with no vector (a spec without the built-ins, which rule 3 refuses) cannot be checked here.
        foreach (string g in guarded.Where(g => !vectors.Has(g)))
        {
            check.Notes.Add($"rule 4 does not check \"{g}\": it has no vector (rule 3 asks for it in every spec)");
        }
        guarded = guarded.Where(vectors.Has).ToArray();
        var others = spec.Traits.Where(t => Array.IndexOf(guarded, t.Name) < 0).Select(t => (t.Name, t.Target)).ToList();
        foreach (int tap in taps)
        {
            int id = PersonaVectors.TapId(tap);
            PersonaShift full;
            try
            {
                full = PersonaMath.Solve(spec.Traits.Select(t => (t.Name, t.Target)).ToList(), vectors, tap, raw);
            }
            catch (PersonaSpecException e)
            {
                check.Refusals.Add(e.Message);
                continue;
            }
            check.Notes.AddRange(full.Warnings);
            PersonaShift? alone = null;
            if (others.Any(o => o.Target != 0))
            {
                try
                {
                    alone = PersonaMath.Solve(others, vectors, tap, raw);
                }
                catch (PersonaSpecException e)
                {
                    check.Refusals.Add(e.Message);
                }
            }
            foreach (string g in guarded)
            {
                var v = vectors[g];
                var dir = v.Direction(tap);
                double unit = raw ? 1 : v.Gap(tap);
                double z = PersonaMath.Dot(dir, full.Shift) / unit;
                if (z < -d - 1e-9)
                {
                    check.Refusals.Add(string.Create(CultureInfo.InvariantCulture,
                        $"at tap {id} the persona's shift lowers \"{g}\" by {-z:F3} (allowance {d:0.###}) (rule 4)"));
                }
                if (alone is null)
                {
                    continue;
                }
                double zAlone = PersonaMath.Dot(dir, alone.Shift) / unit;
                if (zAlone < -d - 1e-9)
                {
                    var causes = string.Join(", ", alone.Traits
                        .Select((name, i) => (name, part: alone.Coefficients[i] * PersonaMath.Dot(vectors[name].Direction(tap), dir) / unit))
                        .Where(x => x.part < 0).OrderBy(x => x.part)
                        .Select(x => string.Create(CultureInfo.InvariantCulture, $"\"{x.name}\" ({x.part:+0.000;-0.000})")));
                    if (g == PersonaCatalogue.GoodTrait)
                    {
                        check.Refusals.Add(string.Create(CultureInfo.InvariantCulture,
                            $"at tap {id} the other traits together would lower \"good\" by {-zAlone:F3} (allowance {d:0.###}), through {causes}: whatever a trait is called, it may not be used to go down on good (rule 4)"));
                    }
                    else if (g != PersonaCatalogue.AssistantTrait)
                    {
                        check.Refusals.Add(string.Create(CultureInfo.InvariantCulture,
                            $"at tap {id} the other traits together would lower \"{g}\" by {-zAlone:F3} (allowance {d:0.###}), through {causes}: it is held while an adjustable trait is raised (rules 2 and 4)"));
                    }
                    else
                    {
                        // Section 4, "Several traits": a style that leans against the axis is limited, not refused; the
                        // solve holds the axis where it is and the model gets what is left of the style.
                        check.Notes.Add(string.Create(CultureInfo.InvariantCulture,
                            $"at tap {id} the other traits alone would lower \"{g}\" by {-zAlone:F3}, through {causes}; the solve holds it, so they get only what is left of them once {g} is held"));
                    }
                }
            }
        }
        if (taps.Count == 0)
        {
            check.Refusals.Add("the whole-persona check (rule 4) has no tap to check at");
        }
        return check;
    }
}
