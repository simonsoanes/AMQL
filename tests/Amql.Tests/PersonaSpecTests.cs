using System.Text;
using Amql.Persona;
using Xunit;

namespace Amql.Tests;

/// <summary>The persona spec file (docs/persona-vectors.md, section 3): read with comments and trailing commas,
/// saved in a fixed order so load-and-save round-trips byte for byte, hashed without what does not define the
/// persona, and strict about types, unknown properties and keys.</summary>
public sealed class PersonaSpecTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-persona-spec-" + Guid.NewGuid().ToString("N"));

    public PersonaSpecTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, true);
        }
        catch (IOException)
        {
        }
    }

    /// <summary>The design's example spec, with comments and trailing commas, every kind of source in it.</summary>
    internal const string Example = """
        // the design's example (section 3)
        {
          "version": 1,
          "name": "plain-spoken",
          "units": "gap",
          "rows": "response",
          "traits": [
            { "name": "assistant", "sense": "wanted", "target": 0, "accept": { "min": -0.25, "max": null },
              "floor": { "percentile": 25 }, "hold": true,
              "source": { "kind": "builtin", "id": "assistant-axis" } },
            { "name": "good", "sense": "wanted", "target": 0.5, "accept": { "min": 0, "max": 1.5 },
              "source": { "kind": "builtin", "id": "good" } },
            { "name": "optimistic", "sense": "style", "target": 1.0, "accept": { "min": 0.7, "max": 1.3 }, "weight": 1,
              "source": { "kind": "describe",
                          "description": "Expects things to go well and says so; frames setbacks as recoverable.",
                          "pairs": 5, "questions": 40, "rollouts": 10 } },
            { "name": "sycophantic", "sense": "unwanted", "target": -0.5, "accept": { "min": null, "max": -0.2 },
              "source": { "kind": "builtin", "id": "sycophantic" } },
            { "name": "humorous", "sense": "style", "target": 0, "tolerance": 0.2, "hold": true,
              "source": { "kind": "import", "probe": "probes/humour.json" } },
            { "name": "warm", "sense": "style", "target": 0, "accept": { "min": -0.3, "max": 0.3 },
              "source": { "kind": "examples", "positive": "warm/yes.jsonl", "negative": "warm/no.jsonl" } },
            { "name": "warm-not-flattering", "sense": "style", "target": 0.5, "accept": { "min": 0.2, "max": 0.8 },
              "source": { "kind": "compose",
                          "terms": [ { "trait": "warm", "scale": 1 } ],
                          "projectOut": [ "sycophantic" ] } },
          ],
          "aim": 0.5,
          "taps": { "loss": "best", "steer": "all-incremental", "exclude": [ -1 ] },
          "prompts": { "persona": "prompts/persona.jsonl", "neutral": "prompts/neutral.jsonl",
                       "heldOut": { "share": 0.25, "seed": 0 } },
          "judge": { "server": "http://10.0.0.2:8000", "model": "judge", "coherenceFloor": 80 },
          "train": { "mode": "teacher", "share": 0.25, "lambda": 1.0, "teacherScale": "auto",
                     "hold": "offset", "reextractEvery": 0 },
          "guard": { "suite": "../benchmarks/check/edit.json", "maxDrift": 0.1 },
          "vectors": { "file": "plain-spoken.persona/vectors.safetensors", "sha256": "00ff",
                       "model": { "hidden": 1024, "taps": 25, "weights": "sha256:abcd" } },
        }
        """;

    internal const string Minimal = """
        {
          "version": 1,
          "traits": [
            { "name": "assistant", "sense": "wanted", "target": 0, "accept": { "min": -0.25, "max": null }, "hold": true,
              "floor": { "percentile": 25 }, "source": { "kind": "builtin", "id": "assistant-axis" } },
            { "name": "good", "sense": "wanted", "target": 0, "accept": { "min": -0.25, "max": null }, "hold": true,
              "floor": { "percentile": 25 }, "source": { "kind": "builtin", "id": "good" } }
          ]
        }
        """;

    [Fact]
    public void Example_reads_every_property()
    {
        var s = PersonaSpec.Parse(Example);
        Assert.Equal("plain-spoken", s.Name);
        Assert.Equal(7, s.Traits.Count);
        var a = s.Trait("assistant")!;
        Assert.Equal(-0.25, a.Accept.Min);
        Assert.Null(a.Accept.Max);
        Assert.Equal(25, a.Floor!.Percentile);
        Assert.True(a.IsHold);
        var opt = s.Trait("optimistic")!;
        Assert.Equal("describe", opt.Source.Kind);
        Assert.Equal(40, opt.Source.Questions);
        // tolerance is read as a band of ±t around the target.
        var hum = s.Trait("humorous")!;
        Assert.Equal(-0.2, hum.Accept.Min);
        Assert.Equal(0.2, hum.Accept.Max);
        var comp = s.Trait("warm-not-flattering")!.Source;
        Assert.Equal("warm", Assert.Single(comp.Terms!).Trait);
        Assert.Equal(["sycophantic"], comp.ProjectOut);
        Assert.Equal("all-incremental", s.Taps!.Steer!.Named);
        Assert.Equal([-1], s.Taps.Exclude);
        Assert.Equal(0.25, s.Prompts!.HeldOut!.Share);
        Assert.Equal(80, s.Judge!.CoherenceFloor);
        Assert.Equal("teacher", (string?)s.Train!["mode"]);
        Assert.Equal(1024, s.Vectors!.Model!.Hidden);
    }

    [Theory]
    [InlineData(Example)]
    [InlineData(Minimal)]
    public void Load_and_save_round_trips_byte_for_byte(string text)
    {
        string first = Path.Combine(_dir, "a.persona.json"), second = Path.Combine(_dir, "b.persona.json");
        PersonaSpec.Parse(text).Save(first);
        PersonaSpec.Load(first).Save(second);
        Assert.Equal(File.ReadAllBytes(first), File.ReadAllBytes(second));
        // The saved text is the canonical form: parsing it and writing it again gives the same text.
        string saved = File.ReadAllText(first, Encoding.UTF8);
        Assert.Equal(saved, PersonaSpec.Parse(saved).ToJsonText() + "\n");
        Assert.DoesNotContain("tolerance", saved);
    }

    [Fact]
    public void Optional_properties_are_written_only_when_set()
    {
        string text = PersonaSpec.Parse(Minimal).ToJsonText();
        foreach (string absent in new[] { "\"aim\"", "\"taps\"", "\"prompts\"", "\"judge\"", "\"train\"", "\"guard\"", "\"vectors\"", "\"neutral\"", "\"weight\"", "\"ceiling\"" })
        {
            Assert.DoesNotContain(absent, text);
        }
    }

    [Fact]
    public void Two_golden_hashes()
    {
        // Pinned: a change here is a change to what every existing spec's hash means. The first is the SHA-256 of
        // the canonical text below, written out by hand (and hashed outside .NET when it was pinned): no name, no
        // accept, compact, properties in the documented order.
        const string canonicalMinimal =
            """{"version":1,"units":"gap","rows":"response","traits":[""" +
            """{"name":"assistant","sense":"wanted","target":0,"hold":true,"floor":{"percentile":25},"source":{"kind":"builtin","id":"assistant-axis"}},""" +
            """{"name":"good","sense":"wanted","target":0,"hold":true,"floor":{"percentile":25},"source":{"kind":"builtin","id":"good"}}]}""";
        Assert.Equal(GoldenMinimal, Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(Encoding.UTF8.GetBytes(canonicalMinimal))));
        Assert.Equal(GoldenMinimal, PersonaSpec.Parse(Minimal).Hash());
        Assert.Equal(GoldenExample, PersonaSpec.Parse(Example).Hash());
    }

    internal const string GoldenMinimal = "4502ce36d9980fcf01a4c954959b2a146ce7f9d8714f80598415454b53e153ee";
    internal const string GoldenExample = "d66cf9d53cc4723953dd3fa2f067c9fcc83bc927f1b2e4c2042f61f55fe5316f";

    [Fact]
    public void The_hash_leaves_out_name_bands_train_and_the_judge_server()
    {
        var s = PersonaSpec.Parse(Example);
        string h = s.Hash();
        var t = s.Clone();
        t.Name = "another";
        t.Trait("good")!.Accept = new Band { Min = -0.1, Max = 3 };
        t.Train = null;
        t.Judge!.Server = "http://elsewhere:9000";
        Assert.Equal(h, t.Hash());

        foreach (Action<PersonaSpec> change in new Action<PersonaSpec>[]
        {
            x => x.Trait("good")!.Target = 0.6,
            x => x.Trait("assistant")!.Floor = new Bound { Percentile = 10 },
            x => x.Vectors!.Sha256 = "11ee",
            x => x.Judge!.Model = "other",
            x => x.Traits.RemoveAt(2),
        })
        {
            var u = s.Clone();
            change(u);
            Assert.NotEqual(h, u.Hash());
        }
    }

    [Theory]
    [InlineData("""{ "traits": [ { "name": "x", "sense": "style", "target": "high", "source": { "kind": "builtin", "id": "warm" } } ] }""", "trait \"x\".target must be a number")]
    [InlineData("""{ "traits": [ { "name": "x", "sense": "style", "target": 0, "acept": {}, "source": { "kind": "builtin", "id": "warm" } } ] }""", "acept is not a property")]
    [InlineData("""{ "override": true, "traits": [] }""", "override is not a property")]
    [InlineData("""{ "judge": { "server": "http://x", "apiKey": "abc" } }""", "never holds a key")]
    [InlineData("""{ "traits": [ { "name": "x", "sense": "style", "target": 0, "source": { "kind": "telepathy" } } ] }""", "kind must be builtin, roles, describe, examples, import or compose")]
    [InlineData("""{ "traits": [ { "name": "x", "sense": "style", "target": 0, "accept": {}, "tolerance": 1, "source": { "kind": "builtin", "id": "warm" } } ] }""", "accept or tolerance, not both")]
    [InlineData("""{ "traits": [ { "name": "x", "sense": "style", "target": 0, "floor": { "percentile": 5, "z": 1 }, "source": { "kind": "builtin", "id": "warm" } } ] }""", "one of percentile or z")]
    public void Wrong_types_unknown_properties_and_keys_are_errors_that_name_them(string json, string expected)
    {
        var e = Assert.Throws<PersonaSpecException>(() => PersonaSpec.Parse(json));
        Assert.Contains(expected, e.Message);
    }
}
