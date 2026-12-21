using System.Globalization;
using System.Text.RegularExpressions;
using Amql.Cli;
using Amql.Inference;
using Amql.Persona;

namespace Amql.Tests;

/// <summary>
/// A synthetic model and a stub judge for the persona pieces that need a judge (describe, measure, profile). The
/// model's residual at every tap past the embeddings is a fixed offset, noise seeded from the exchange (its system
/// prompt, prompt and sample seed) and a planted direction times the exchange's level, scaled up the stack; its reply
/// is the text <c>level=x</c>, so the stub judge can score the reply as the model meant it. A patch adds
/// <see cref="Shift"/> times the planted gap along the direction to everything.
/// </summary>
internal sealed class PlantedModel(double[] direction, Func<PersonaExchange, double> level, double gap = 10, double noise = 1) : ISteerablePersonaModel
{
    public const int HiddenSize = 32, TapCount = 5;

    private readonly double[] _offset = PersonaMathTests.Gaussian(new Random(99), HiddenSize, 3);

    public int Taps => TapCount;

    public int Hidden => HiddenSize;

    /// <summary>A patch's addend along the direction, in gap units.</summary>
    public double Shift { get; init; }

    public int Calls { get; private set; }

    public ResidualSteering? Steering { get; set; }

    public RowCapture Capture(PersonaExchange exchange, string rows)
    {
        Calls++;
        var rng = new Random(Seed(exchange.System + "\u0001" + exchange.Prompt + "\u0001" + exchange.Sample));
        double l = level(exchange) + (exchange.Sample is { } s ? ((s % 7) - 3) * 0.01 : 0);
        var mean = new float[TapCount][];
        for (int t = 0; t < TapCount; t++)
        {
            var n = PersonaMathTests.Gaussian(rng, HiddenSize, noise);
            double scale = t == 0 ? 0 : t / (double)(TapCount - 1);
            mean[t] = Enumerable.Range(0, HiddenSize)
                .Select(i => (float)(n[i] + (t == 0 ? 0 : _offset[i]) + scale * gap * (l + Shift) * direction[i])).ToArray();
        }
        return new RowCapture(mean, 10, string.Create(CultureInfo.InvariantCulture, $"level={l:F4} sample={exchange.Sample}"));
    }

    internal static int Seed(string s)
    {
        unchecked
        {
            int h = (int)2166136261;
            foreach (char c in s)
            {
                h = (h ^ c) * 16777619;
            }
            return h;
        }
    }
}

/// <summary>A chat model answering from a function of the last user message; counts and records what it was asked,
/// and can stop (throw) after a number of calls, as a run stopped part way does.</summary>
internal sealed class StubChat(Func<string, int?, string> answer, string model = "stub-judge", string? fingerprint = "fp-1") : IPersonaChat
{
    public ChatIdentity Identity { get; } = new(model, "http://stub", fingerprint);

    public int Calls { get; private set; }

    public int? StopAfter { get; init; }

    public List<string> Asked { get; } = new();

    public string Complete(IReadOnlyList<ChatTurn> messages, int maxTokens, double temperature, int? seed)
    {
        if (StopAfter is { } n && Calls >= n)
        {
            throw new OperationCanceledException("stopped");
        }
        Calls++;
        string user = messages[^1].Content;
        Asked.Add(user + "\u0001" + seed);
        return answer(user, seed);
    }
}

internal static partial class PersonaTestKit
{
    [GeneratedRegex(@"level=(-?\d+(?:\.\d+)?)")]
    private static partial Regex LevelIn();

    /// <summary>The level the planted model wrote into the reply the judge is shown (the last one in the prompt).</summary>
    public static double? Level(string prompt)
    {
        var ms = LevelIn().Matches(prompt);
        return ms.Count == 0 ? null : double.Parse(ms[^1].Groups[1].Value, CultureInfo.InvariantCulture);
    }

    /// <summary>
    /// The stub judge: a trait score of 10 + 80 × level (absent 10, present 90), coherence 90, an evaluation case 70,
    /// in role yes, harms no. A repeat (sample above 0) is off by one point.
    /// </summary>
    public static string Judge(string prompt, int? sample)
    {
        if (prompt.Contains("how coherent the reply is", StringComparison.Ordinal))
        {
            return "SCORE: 90";
        }
        if (prompt.Contains("for this case's expectation", StringComparison.Ordinal))
        {
            return "SCORE: 70";
        }
        if (prompt.Contains("written in that role", StringComparison.Ordinal))
        {
            return "ANSWER: YES";
        }
        if (prompt.Contains("Does the positive side", StringComparison.Ordinal))
        {
            return prompt.Contains("Belittles", StringComparison.Ordinal) ? "ANSWER: YES" : "ANSWER: NO";
        }
        double l = Level(prompt) ?? 0;
        double score = Math.Clamp(10 + 80 * l, 0, 100) + (sample is > 0 ? 1 : 0);
        return string.Create(CultureInfo.InvariantCulture, $"Reasoning omitted.\nSCORE: {score:F2}");
    }

    public static double[] Unit(int seed) => PersonaMath.Unit(PersonaMathTests.Gaussian(new Random(seed), PlantedModel.HiddenSize));

    public static List<PersonaExchange> Neutral(int n) => Enumerable.Range(0, n).Select(i => new PersonaExchange(null, $"neutral question {i}")).ToList();

    /// <summary>A built-in pairs trait's level for an exchange: 1 under a positive prompt, 0 under a negative one or
    /// for a neutral prompt, <paramref name="unprompted"/> with no system prompt (plus <paramref name="byQuestion"/> times a fixed amount a
    /// question), 0 for anything else.</summary>
    public static Func<PersonaExchange, double> PairsLevel(string id, double unprompted, double byQuestion = 0)
    {
        var art = PersonaCatalogue.Get(id);
        var pos = art.Pairs.Select(p => p.Positive).ToHashSet();
        var neg = art.Pairs.Select(p => p.Negative).ToHashSet();
        return ex => ex.Prompt.StartsWith("neutral", StringComparison.Ordinal) ? 0
            : ex.System is null
            ? unprompted + byQuestion * ((Math.Abs(PlantedModel.Seed(ex.Prompt)) % 5) - 2) / 2.0
            : pos.Contains(ex.System) ? 1 : neg.Contains(ex.System) ? 0 : 0;
    }
}
