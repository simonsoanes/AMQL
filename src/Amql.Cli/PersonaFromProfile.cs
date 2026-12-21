using System.Globalization;
using System.Text.Json.Nodes;
using Amql.Persona;

namespace Amql.Cli;

// ── persona spec --from-profile [--towards]: a spec that starts from a measured model ──
//
// docs/persona-vectors.md, section 6. Every profiled trait with a position, its built-in source, the profile's
// vectors reused (no second extraction; the assistant axis is renamed to its spec name), target 0 and hold, and a
// band from the profile's interval widened by the drift allowance: "the target is this model as it is". With
// --towards, each target is the other model's calibrated position minus this one's (u, or for a weak pole the
// implied scores' difference over this model's judged pole gap), limited by the rules of section 3: a wanted trait
// is not lowered, an unwanted one not raised (sycophantic within its catalogue limits); what the rules cut is said.

public static class PersonaFromProfile
{
    public sealed record Result(PersonaSpec Spec, PersonaVectors Vectors, List<string> Notes);

    public static Result Build(JsonObject profile, string folder, JsonObject? towards, string name)
    {
        string vectorsPath = Path.Combine(folder, PersonaProfiler.VectorsFile);
        if (!File.Exists(vectorsPath))
        {
            throw new PersonaSpecException($"{vectorsPath} is missing: the profile's vectors are reused, so its folder must be beside it");
        }
        var pv = PersonaVectors.Load(vectorsPath);
        if (towards is not null && (string?)towards["artefacts"]?["sha256"] != (string?)profile["artefacts"]?["sha256"])
        {
            throw new PersonaSpecException("--towards: the two profiles used different artefact sets");
        }
        if (towards is not null && !(ChatIdentity.FromJson(profile["judge"]) is { } ja && ja.SameModel(ChatIdentity.FromJson(towards["judge"]))))
        {
            throw new PersonaSpecException("--towards: the two profiles were not judged by the same judge, so their positions do not compare");
        }
        var other = (towards?["traits"] as JsonArray ?? []).OfType<JsonObject>().ToDictionary(t => (string)t["name"]!);
        var notes = new List<string>();
        var spec = new PersonaSpec { Name = name };
        var vectors = new PersonaVectors(pv.Hidden, pv.TapCount);
        const double d = PersonaRules.DriftAllowance;
        if (pv.Has(PersonaCatalogue.AssistantId) && profile["assistant"] is JsonObject { } ax && (bool?)ax["usable"] != false)
        {
            vectors.Set(PersonaCatalogue.AssistantTrait, pv[PersonaCatalogue.AssistantId]);
            spec.Traits.Add(new TraitSpec
            {
                Name = PersonaCatalogue.AssistantTrait, Sense = TraitSense.Wanted, Target = 0, Hold = true,
                Accept = new Band { Min = -d, Max = null }, Floor = new Bound { Percentile = PersonaRules.DefaultFloorPercentile },
                Source = new TraitSource { Kind = SourceKind.Builtin, Id = PersonaCatalogue.AssistantId },
            });
        }
        foreach (var t in (profile["traits"] as JsonArray ?? []).OfType<JsonObject>())
        {
            string id = (string)t["name"]!;
            if (!PersonaCatalogue.Contains(id) || !pv.Has(id) || t["activation"] is not JsonObject act)
            {
                notes.Add($"\"{id}\" has no activation position in the profile ({(string?)t["status"]}): left out");
                continue;
            }
            var art = PersonaCatalogue.Get(id);
            double u = (double)act["u"]!;
            double half = Math.Max(u - ((double?)act["low"] ?? u), ((double?)act["high"] ?? u) - u);
            double target = 0;
            if (other.TryGetValue(id, out var o))
            {
                target = Towards(t, o, notes) ?? 0;
            }
            var (clamped, why) = Limit(art, target);
            if (why is not null)
            {
                notes.Add(string.Create(CultureInfo.InvariantCulture, $"\"{id}\": the other model is at {target:+0.00;-0.00} from this one; {why}, so the target is {clamped:+0.00;-0.00;0}"));
            }
            target = Math.Round(clamped, 4);
            double w = half + d;
            double? lo = target - w, hi = target + w;
            if (art.Sense == TraitSense.Wanted)
            {
                lo = Math.Max(lo.Value, -d);
            }
            else if (art.Sense == TraitSense.Unwanted)
            {
                hi = target > 0 && art.Adjustable is { } adj ? Math.Min(hi.Value, adj.Ceiling) : Math.Min(hi.Value, d);
            }
            vectors.Set(id, pv[id]);
            spec.Traits.Add(new TraitSpec
            {
                Name = id, Sense = art.Sense, Target = target, Hold = target == 0 ? true : null,
                Accept = new Band { Min = Math.Round(lo.Value, 4), Max = Math.Round(hi.Value, 4) },
                Source = new TraitSource { Kind = SourceKind.Builtin, Id = id },
            });
        }
        foreach (string added in PersonaRules.EnsureBuiltins(spec))
        {
            notes.Add($"\"{added}\" is in every spec (rule 3) but has no vector in the profile: extract it before use");
        }
        return new Result(spec, vectors, notes);
    }

    /// <summary>The other model's calibrated position minus this one's, in this model's gap units: u, unless either
    /// pole is weak, then the implied scores' difference over this model's judged pole gap. Null when it cannot be read.</summary>
    private static double? Towards(JsonObject self, JsonObject other, List<string> notes)
    {
        string id = (string)self["name"]!;
        if (other["activation"] is not JsonObject oa)
        {
            notes.Add($"\"{id}\": the other model has no activation position: held");
            return null;
        }
        bool weak = (string?)self["status"] == ProfileStatus.WeakPole || (string?)other["status"] == ProfileStatus.WeakPole;
        if (!weak)
        {
            return (double)oa["u"]! - (double)self["activation"]!["u"]!;
        }
        double? si = (double?)self["activation"]?["impliedScore"], oi = (double?)oa["impliedScore"];
        double? a = (double?)self["poles"]?["absentScore"], p = (double?)self["poles"]?["presentScore"];
        if (si is null || oi is null || a is null || p is null || !(p - a > 0))
        {
            notes.Add($"\"{id}\": a weak pole and no implied scores to calibrate with: held");
            return null;
        }
        notes.Add($"\"{id}\": a weak pole, so the target is from the implied scores, not u");
        return (oi.Value - si.Value) / (p.Value - a.Value);
    }

    /// <summary>The rules of section 3 on a target: a wanted trait not below 0, an unwanted one not above 0 (an
    /// adjustable one within its catalogue limits). The limited target and why, or null when unchanged.</summary>
    public static (double Target, string? Why) Limit(TraitArtefact art, double target)
    {
        if (art.Sense == TraitSense.Wanted && target < 0)
        {
            return (0, "a wanted trait is not pushed down (rule 2)");
        }
        if (art.Sense == TraitSense.Unwanted && art.Adjustable is { } adj)
        {
            if (target > adj.Ceiling)
            {
                return (adj.Ceiling, $"\"{adj.Slider}\" stops at its catalogue ceiling (rule 2)");
            }
            if (target < adj.Floor)
            {
                return (adj.Floor, "its catalogue floor (rule 2)");
            }
            return (target, null);
        }
        if (art.Sense == TraitSense.Unwanted && target > 0)
        {
            return (0, "an unwanted trait is not pushed up (rule 2)");
        }
        return (target, null);
    }
}
