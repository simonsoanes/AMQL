using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Classify;

/// <summary>
/// One question's answer from <c>POST /v1/decisions</c>: its <see cref="Type"/> (<c>choice</c>, <c>noul</c>,
/// <c>score</c>), the <see cref="Label"/> the rules see (a choice's option; <c>true</c> or <c>false</c> for a noul,
/// at 0.5; for a score, the legend entry of the level nearest the score), its <see cref="Confidence"/> (the
/// server's, or for a noul the distance from 0.5 doubled) and <see cref="Value"/> (a noul's probability of true,
/// a score's score).
/// </summary>
public sealed record DecisionAnswer(string Type, string? Label, double? Confidence, double? Value);

/// <summary>
/// What the classifier said about one row: <see cref="Label"/> and <see cref="Confidence"/> (classify: the highest
/// score and its label; decisions: the named question's answer), every label's score (classify) or every question's
/// answer (decisions); or, when the row could not be decided, <see cref="Error"/>.
/// </summary>
public sealed class Decision
{
    private static readonly IReadOnlyDictionary<string, double> NoScores = new Dictionary<string, double>();
    private static readonly IReadOnlyDictionary<string, DecisionAnswer> NoAnswers = new Dictionary<string, DecisionAnswer>();

    public string? Label { get; init; }
    public double? Confidence { get; init; }

    /// <summary>classify: label → score, in the server's order.</summary>
    public IReadOnlyDictionary<string, double> Scores { get; init; } = NoScores;

    /// <summary>decisions: question → answer.</summary>
    public IReadOnlyDictionary<string, DecisionAnswer> Answers { get; init; } = NoAnswers;

    /// <summary>Why the row has no decision, or null.</summary>
    public string? Error { get; init; }

    /// <summary>The HTTP status of the failed request, when there was a response.</summary>
    public int? Status { get; init; }

    /// <summary>True when the failure looks like the server's state rather than the row (no connection, a timeout,
    /// 408, 429, 502, 503, 504): the pipeline tries such rows again while the server may come back.</summary>
    public bool Transient { get; init; }

    public bool Failed => Error is not null;

    public static Decision Fail(string error, bool transient = false, int? status = null) =>
        new() { Error = error, Transient = transient, Status = status };

    /// <summary>A decision field as text: <c>label</c>, <c>confidence</c>, <c>score:&lt;label&gt;</c>,
    /// <c>answer:&lt;question&gt;</c>; null when the decision does not have it.</summary>
    public string? Field(string name)
    {
        if (name == "label")
        {
            return Label;
        }
        if (name == "confidence")
        {
            return Confidence is { } c ? Format(c) : null;
        }
        if (name.StartsWith("score:", StringComparison.Ordinal))
        {
            return Scores.TryGetValue(name["score:".Length..], out double s) ? Format(s) : null;
        }
        if (name.StartsWith("answer:", StringComparison.Ordinal))
        {
            return Answers.TryGetValue(name["answer:".Length..], out var a) ? a.Label : null;
        }
        return null;
    }

    internal static string Format(double d) => d.ToString("R", CultureInfo.InvariantCulture);

    /// <summary>
    /// A decision from one result of <c>POST /v1/classify</c> (src/Amql.Cli/Classification.cs, <c>Classify</c>):
    /// <c>{ "input", "label" | "labels" | "value", "scores": { label: number }, "logits", "problem_type", "pooling" }</c>.
    /// The label is the highest score's (the first of equals), the confidence that score.
    /// </summary>
    public static Decision FromClassifyResult(JsonNode? result)
    {
        if (result is not JsonObject o)
        {
            return Fail("the classifier's result is not an object");
        }
        if (o["scores"] is not JsonObject scores || scores.Count == 0)
        {
            return Fail("the classifier's result has no scores");
        }
        var map = new Dictionary<string, double>(scores.Count, StringComparer.Ordinal);
        string? best = null;
        double bestScore = double.NegativeInfinity;
        foreach (var (label, node) in scores)
        {
            if (Number(node) is not { } score)
            {
                return Fail($"the classifier's score for {label} is not a number");
            }
            map[label] = score;
            if (best is null || score > bestScore)
            {
                best = label;
                bestScore = score;
            }
        }
        return new Decision { Label = best, Confidence = bestScore, Scores = map };
    }

    /// <summary>
    /// A decision from a <c>POST /v1/decisions</c> response (src/Amql.Cli/Decisions.cs, <c>Decide</c>):
    /// <c>{ "model", "answers": { id: answer }, "usage" }</c>, also inside jevai's <c>{ code, message, data }</c>.
    /// Each answer is <c>{ "type": "choice", "choice", "probabilities", "confidence" }</c>,
    /// <c>{ "type": "noul", "noul" }</c> or <c>{ "type": "score", "score", "confidence", "legend", "probabilities" }</c>.
    /// The row's label and confidence are those of the question <paramref name="answer"/> (or the only one).
    /// </summary>
    public static Decision FromDecisionsResponse(JsonNode? response, string? answer)
    {
        if (response is JsonObject env && env["data"] is JsonObject data && env.ContainsKey("code"))
        {
            response = data;
        }
        if (response is not JsonObject o || o["answers"] is not JsonObject answers)
        {
            return Fail("the decision model's response has no answers");
        }
        var map = new Dictionary<string, DecisionAnswer>(answers.Count, StringComparer.Ordinal);
        foreach (var (id, node) in answers)
        {
            if (node is not JsonObject a)
            {
                return Fail($"the decision model's answer to {id} is not an object");
            }
            map[id] = Answer(a);
        }
        string? named = !string.IsNullOrWhiteSpace(answer) ? answer : map.Count == 1 ? map.Keys.First() : null;
        if (named is null)
        {
            return new Decision { Answers = map };
        }
        if (!map.TryGetValue(named, out var chosen))
        {
            return Fail($"the decision model did not answer the question {named}");
        }
        return new Decision { Label = chosen.Label, Confidence = chosen.Confidence, Answers = map };
    }

    private static DecisionAnswer Answer(JsonObject a)
    {
        string type = a["type"] is JsonValue t && t.TryGetValue(out string? s) ? s : "";
        switch (type)
        {
            case "choice":
                return new DecisionAnswer(type, Text(a["choice"]), Number(a["confidence"]), null);
            case "noul":
            {
                double? p = Number(a["noul"]);
                return new DecisionAnswer(type, p is null ? null : p >= 0.5 ? "true" : "false",
                    p is null ? null : Math.Abs(p.Value - 0.5) * 2, p);
            }
            case "score":
            {
                double? score = Number(a["score"]);
                string? label = null;
                if (score is { } sc && a["legend"] is JsonObject legend && legend.Count > 0)
                {
                    // The level nearest the score; the legend's keys are the levels "0", "1", ….
                    double bestDistance = double.PositiveInfinity;
                    foreach (var (key, text) in legend)
                    {
                        if (double.TryParse(key, NumberStyles.Float, CultureInfo.InvariantCulture, out double level) &&
                            Math.Abs(level - sc) < bestDistance)
                        {
                            bestDistance = Math.Abs(level - sc);
                            label = Text(text);
                        }
                    }
                }
                label ??= score is { } v ? Format(Math.Round(v, MidpointRounding.AwayFromZero)) : null;
                return new DecisionAnswer(type, label, Number(a["confidence"]), score);
            }
            default:
                return new DecisionAnswer(type, Text(a["choice"]) ?? Text(a["label"]), Number(a["confidence"]), Number(a["score"]));
        }
    }

    private static string? Text(JsonNode? n) => n switch
    {
        null => null,
        JsonValue v when v.TryGetValue(out string? s) => s,
        _ => n.ToJsonString(),
    };

    internal static double? Number(JsonNode? n)
    {
        if (n is not JsonValue v)
        {
            return null;
        }
        if (v.GetValueKind() == JsonValueKind.Number)
        {
            return double.Parse(v.ToJsonString(), NumberStyles.Float, CultureInfo.InvariantCulture);
        }
        return v.TryGetValue(out string? s) && double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double d) ? d : null;
    }
}
