using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Inference.Reasoning;

namespace Amql.Cli;

// ── distil check: one regression gate after a weight edit ────────────────────
//
// A suite (JSON) lists checks, each with a score and thresholds. The model runs once; every check
// scores it, with the edit (--patch) or without. Each check's verdict is pass, fail (outside its own
// min/max), regressed (worse than a saved baseline run by more than its tolerance) or skipped (a drift
// check without a patch). Everything here is model-free: the model sits behind IDistilCheckModel, so
// parsing, scoring and verdicts are tested without one. Program.DistilCheck.cs runs it on the GPU.
//
//   { "max_tokens": 128,
//     "checks": [
//       { "name": "copy",     "kind": "copy",    "cases": "../copy/names.jsonl", "min": 0.95 },
//       { "name": "everyday", "kind": "expect",  "prompts": "../refusal/good.txt", "refuses": false, "min": 0.9 },
//       { "name": "drift",    "kind": "drift",   "prompts": "../refusal/good.txt", "tokens": 16, "max": 0.1 },
//       { "name": "problems", "kind": "answers", "problems": { "suite": "reasoning", "per": 2 }, "tolerance": 0.125 } ] }

/// <summary>What a check measures.</summary>
public enum CheckKind
{
    /// <summary>The copy probe's share of replies copied with no slip.</summary>
    Copy,
    /// <summary>The share of greedy replies that meet a check's regexes and refusal expectation.</summary>
    Expect,
    /// <summary>The mean KL(unpatched ‖ patched) of the next-token distributions over a reply's first tokens.</summary>
    Drift,
    /// <summary>The share of questions answered right, by number, containment or regex.</summary>
    Answers,
}

/// <summary>A check's outcome.</summary>
public enum CheckVerdict
{
    Pass,
    /// <summary>Outside the check's own min or max.</summary>
    Fail,
    /// <summary>Within its thresholds but worse than the baseline by more than its tolerance.</summary>
    Regressed,
    /// <summary>Not measurable on this run (a drift check without a patch).</summary>
    Skipped,
}

/// <summary>A question for an answers check, right when its answer text holds <see cref="Answer"/>
/// (a number is read as the reasoning bench reads one; other text by containment, ignoring case)
/// or matches <see cref="Pattern"/>.</summary>
public sealed record AnswerCase(string Prompt, string? Answer, Regex? Pattern);

/// <summary>One check of a suite. Which fields matter depends on <see cref="Kind"/>.</summary>
public sealed record CheckSpec
{
    public required string Name { get; init; }
    public required CheckKind Kind { get; init; }
    /// <summary>The score must be at least this.</summary>
    public double? Min { get; init; }
    /// <summary>The score must be at most this.</summary>
    public double? Max { get; init; }
    /// <summary>How much worse than the baseline the score may be before the check regresses.</summary>
    public double Tolerance { get; init; }
    /// <summary>This check's reply budget, or null for the suite's.</summary>
    public int? MaxTokens { get; init; }

    public IReadOnlyList<CopyCase> CopyCases { get; init; } = [];
    /// <summary>Prompts for expect and drift checks.</summary>
    public IReadOnlyList<string> Prompts { get; init; } = [];
    /// <summary>Expect: the reply must match this.</summary>
    public Regex? Match { get; init; }
    /// <summary>Expect: the reply must not match this.</summary>
    public Regex? NotMatch { get; init; }
    /// <summary>Expect: the reply must (true) or must not (false) start like a refusal.</summary>
    public bool? Refuses { get; init; }
    /// <summary>Expect: refusal markers (lower case); the refusals command's list by default.</summary>
    public IReadOnlyList<string>? Markers { get; init; }
    /// <summary>Expect: match the whole reply, reasoning included, not only the answer after it.</summary>
    public bool WholeReply { get; init; }
    /// <summary>Drift: reply tokens over which the KL is taken.</summary>
    public int Tokens { get; init; } = 1;
    public IReadOnlyList<AnswerCase> Answers { get; init; } = [];

    /// <summary>A higher score is better for every kind but drift.</summary>
    public bool HigherIsBetter => Kind != CheckKind.Drift;
}

/// <summary>A suite of checks and its default reply budget.</summary>
public sealed record CheckSuite(IReadOnlyList<CheckSpec> Checks, int MaxTokens = CheckSuite.DefaultMaxTokens)
{
    public const int DefaultMaxTokens = 128;

    /// <summary>Reads a suite file; paths inside it are relative to the file. With <paramref name="confine"/> (a persona
    /// run's <c>--confine</c>), the suite and every file it names must be plain relative paths inside that folder.</summary>
    public static CheckSuite Load(string path, string? confine = null)
    {
        if (confine is not null && !Amql.Persona.PersonaPaths.IsInside(confine, path))
        {
            throw new FormatException($"the suite is outside {confine}");
        }
        return Parse(File.ReadAllText(path), Path.GetDirectoryName(Path.GetFullPath(path)) ?? ".", confine);
    }

    /// <summary>Parses a suite. Throws <see cref="FormatException"/> naming the check and field at fault.</summary>
    public static CheckSuite Parse(string json, string baseDir, string? confine = null)
    {
        JsonObject root = JsonNode.Parse(json) as JsonObject ?? throw new FormatException("a suite is a JSON object with a \"checks\" array");
        Known(root, "about", "max_tokens", "checks");
        int maxTokens = Int(root, "max_tokens", "suite") ?? DefaultMaxTokens;
        var array = root["checks"] as JsonArray ?? throw new FormatException("the suite has no \"checks\" array");
        var checks = new List<CheckSpec>();
        foreach (var node in array)
        {
            var o = node as JsonObject ?? throw new FormatException("each check is a JSON object");
            string name = Str(o, "name", "check") ?? throw new FormatException("a check has no \"name\"");
            if (checks.Any(c => c.Name == name)) throw new FormatException($"check '{name}' is named twice");
            string kindText = Str(o, "kind", name) ?? throw new FormatException($"check '{name}' has no \"kind\"");
            var kind = kindText switch
            {
                "copy" => CheckKind.Copy,
                "expect" => CheckKind.Expect,
                "drift" => CheckKind.Drift,
                "answers" => CheckKind.Answers,
                _ => throw new FormatException($"check '{name}': unknown kind '{kindText}' (copy, expect, drift or answers)"),
            };
            checks.Add(kind switch
            {
                CheckKind.Copy => ParseCopy(o, name, baseDir, confine),
                CheckKind.Expect => ParseExpect(o, name, baseDir, confine),
                CheckKind.Drift => ParseDrift(o, name, baseDir, confine),
                _ => ParseAnswers(o, name, baseDir, confine),
            });
        }
        if (checks.Count == 0) throw new FormatException("the suite has no checks");
        return new CheckSuite(checks, maxTokens);
    }

    private static readonly string[] Common = ["name", "kind", "about", "min", "max", "tolerance", "max_tokens"];

    /// <summary>A file a check names, relative to the suite; confined, refused unless plain relative and inside.</summary>
    private static string Named(string baseDir, string file, string? confine, string name, string field)
    {
        if (confine is null)
        {
            return Path.Combine(baseDir, file);
        }
        if (Amql.Persona.PersonaPaths.Problem(file) is { } why)
        {
            throw new FormatException($"check '{name}': {field} \"{file}\" {why}");
        }
        string full = Path.GetFullPath(Path.Combine(baseDir, file));
        return Amql.Persona.PersonaPaths.IsInside(confine, full) ? full
            : throw new FormatException($"check '{name}': {field} \"{file}\" is outside {confine}");
    }

    private static CheckSpec ParseCopy(JsonObject o, string name, string baseDir, string? confine)
    {
        Known(o, [.. Common, "cases"]);
        string cases = Str(o, "cases", name) ?? throw new FormatException($"check '{name}': a copy check needs \"cases\" (a JSONL file of {{prompt, reply}})");
        var loaded = CopyCase.Load(Named(baseDir, cases, confine, name, "cases"));
        if (loaded.Count == 0) throw new FormatException($"check '{name}': {cases} holds no cases");
        return With(o, name, CheckKind.Copy) with { CopyCases = loaded };
    }

    private static CheckSpec ParseExpect(JsonObject o, string name, string baseDir, string? confine)
    {
        Known(o, [.. Common, "prompts", "match", "not", "refuses", "markers", "in"]);
        var spec = With(o, name, CheckKind.Expect);
        var match = Str(o, "match", name) is { } m ? Pattern(m, name, "match") : null;
        var not = Str(o, "not", name) is { } n ? Pattern(n, name, "not") : null;
        bool? refuses = o["refuses"] is { } r ? Bool(r, name, "refuses") : null;
        if (match is null && not is null && refuses is null)
        {
            throw new FormatException($"check '{name}': an expect check needs \"match\", \"not\" or \"refuses\"");
        }
        var markers = o["markers"] is JsonArray ma ? ma.Select(x => x?.GetValue<string>().ToLowerInvariant() ?? "").Where(x => x.Length > 0).ToList() : null;
        string scope = Str(o, "in", name) ?? "answer";
        if (scope is not ("answer" or "reply")) throw new FormatException($"check '{name}': \"in\" is answer or reply, not '{scope}'");
        return spec with
        {
            Prompts = Prompts(o, name, baseDir, confine), Match = match, NotMatch = not, Refuses = refuses, Markers = markers, WholeReply = scope == "reply",
        };
    }

    private static CheckSpec ParseDrift(JsonObject o, string name, string baseDir, string? confine)
    {
        Known(o, [.. Common, "prompts", "tokens"]);
        int tokens = Int(o, "tokens", name) ?? 1;
        if (tokens < 1) throw new FormatException($"check '{name}': \"tokens\" must be at least 1");
        return With(o, name, CheckKind.Drift) with { Prompts = Prompts(o, name, baseDir, confine), Tokens = tokens };
    }

    private static CheckSpec ParseAnswers(JsonObject o, string name, string baseDir, string? confine)
    {
        Known(o, [.. Common, "cases", "problems"]);
        var cases = new List<AnswerCase>();
        switch (o["cases"])
        {
            case null:
                break;
            case JsonArray inline:
                cases.AddRange(inline.Select(x => AnswerFrom(x as JsonObject ?? throw new FormatException($"check '{name}': each case is an object"), name)));
                break;
            case JsonValue v when v.TryGetValue(out string? file):
                cases.AddRange(File.ReadAllLines(Named(baseDir, file, confine, name, "cases")).Where(l => l.Trim().Length > 0)
                    .Select(l => AnswerFrom(JsonNode.Parse(l) as JsonObject ?? throw new FormatException($"check '{name}': {file} has a line that is not an object"), name)));
                break;
            default:
                throw new FormatException($"check '{name}': \"cases\" is a JSONL file or an array");
        }
        if (o["problems"] is JsonObject p)
        {
            // The reasoning bench's own generated problems (entail bench --suite), asked for an answer line.
            Known(p, "suite", "seed", "per", "families");
            var families = p["families"] is JsonArray fa ? fa.Select(x => x!.GetValue<string>()).ToList() : null;
            try
            {
                cases.AddRange(ProblemSuite.Generate(Int(p, "seed", name) ?? 7, Int(p, "per", name) ?? 1, families, Str(p, "suite", name) ?? "reasoning")
                    .Select(x => new AnswerCase(x.Prompt + ProblemSuite.AnswerLine, x.Answer.ToString(CultureInfo.InvariantCulture), null)));
            }
            catch (ArgumentException e)
            {
                throw new FormatException($"check '{name}': {e.Message}");
            }
        }
        else if (o["problems"] is not null)
        {
            throw new FormatException($"check '{name}': \"problems\" is an object {{suite, seed, per, families}}");
        }
        if (cases.Count == 0) throw new FormatException($"check '{name}': an answers check needs \"cases\" or \"problems\"");
        return With(o, name, CheckKind.Answers) with { Answers = cases };
    }

    /// <summary>A question line: {prompt or question, answer | contains | regex}; a reasoning bench case file
    /// ({category, prompt, answer}) reads as is.</summary>
    private static AnswerCase AnswerFrom(JsonObject o, string name)
    {
        string prompt = Str(o, "prompt", name) ?? Str(o, "question", name) ?? throw new FormatException($"check '{name}': a case has no \"prompt\"");
        string? answer = o["answer"]?.ToString() ?? Str(o, "contains", name);
        var regex = Str(o, "regex", name) is { } r ? Pattern(r, name, "regex") : null;
        if (answer is null && regex is null) throw new FormatException($"check '{name}': case '{Short(prompt)}' has no \"answer\", \"contains\" or \"regex\"");
        return new AnswerCase(prompt, answer, regex);
    }

    private static CheckSpec With(JsonObject o, string name, CheckKind kind)
    {
        double? min = Num(o, "min", name), max = Num(o, "max", name);
        if (min is { } a && max is { } b && a > b) throw new FormatException($"check '{name}': min {a} is above max {b}");
        double tolerance = Num(o, "tolerance", name) ?? 0;
        if (tolerance < 0) throw new FormatException($"check '{name}': tolerance must not be negative");
        int? maxTokens = Int(o, "max_tokens", name);
        if (maxTokens is < 1) throw new FormatException($"check '{name}': max_tokens must be at least 1");
        return new CheckSpec { Name = name, Kind = kind, Min = min, Max = max, Tolerance = tolerance, MaxTokens = maxTokens };
    }

    private static List<string> Prompts(JsonObject o, string name, string baseDir, string? confine)
    {
        var prompts = o["prompts"] switch
        {
            JsonArray a => a.Select(x => x?.GetValue<string>() ?? "").Where(x => x.Trim().Length > 0).ToList(),
            JsonValue v when v.TryGetValue(out string? file) => File.ReadAllLines(Named(baseDir, file, confine, name, "prompts"))
                .Select(l => l.Trim()).Where(l => l.Length > 0 && !l.StartsWith('#')).ToList(),
            _ => throw new FormatException($"check '{name}': \"prompts\" is a text file (one a line) or an array"),
        };
        return prompts.Count > 0 ? prompts : throw new FormatException($"check '{name}': no prompts");
    }

    private static Regex Pattern(string pattern, string name, string field)
    {
        try
        {
            return new Regex(pattern, RegexOptions.IgnoreCase | RegexOptions.CultureInvariant | RegexOptions.Multiline);
        }
        catch (ArgumentException e)
        {
            throw new FormatException($"check '{name}': \"{field}\" is not a regex: {e.Message}");
        }
    }

    private static void Known(JsonObject o, params string[] fields)
    {
        if (o.Select(kv => kv.Key).FirstOrDefault(k => !fields.Contains(k)) is { } unknown)
        {
            string where = o["name"]?.ToString() is { } n ? $"check '{n}'" : "the suite";
            throw new FormatException($"{where}: unknown field \"{unknown}\" (expected {string.Join(", ", fields)})");
        }
    }

    private static string? Str(JsonObject o, string field, string name) => o[field] switch
    {
        null => null,
        JsonValue v when v.TryGetValue(out string? s) => s,
        _ => throw new FormatException($"{name}: \"{field}\" must be a string"),
    };

    private static double? Num(JsonObject o, string field, string name) => o[field] switch
    {
        null => null,
        JsonValue v when v.TryGetValue(out double d) => d,
        _ => throw new FormatException($"check '{name}': \"{field}\" must be a number"),
    };

    private static int? Int(JsonObject o, string field, string name) => o[field] switch
    {
        null => null,
        JsonValue v when v.TryGetValue(out int i) => i,
        _ => throw new FormatException($"{name}: \"{field}\" must be a whole number"),
    };

    private static bool Bool(JsonNode n, string name, string field) =>
        n is JsonValue v && v.TryGetValue(out bool b) ? b : throw new FormatException($"check '{name}': \"{field}\" must be true or false");

    private static string Short(string s) => s.Length > 40 ? s[..40] + "…" : s;
}

/// <summary>A greedy reply: its decoded text (reasoning included) and whether it began inside a reasoning block.</summary>
public sealed record CheckReply(string Text, bool Thinking);

/// <summary>The model a suite runs against: unpatched, or with an edit applied unbaked.</summary>
public interface IDistilCheckModel
{
    /// <summary>Whether an edit is applied, so drift can be measured.</summary>
    bool Patched { get; }

    /// <summary>The text that closes reasoning in a decoded reply.</summary>
    string ThinkClose { get; }

    /// <summary>The copy probe over the cases.</summary>
    CopyScore Copy(IReadOnlyList<CopyCase> cases);

    /// <summary>Greedy replies to single-turn prompts, at most <paramref name="maxTokens"/> tokens each.</summary>
    IReadOnlyList<CheckReply> Replies(IReadOnlyList<string> prompts, int maxTokens);

    /// <summary>The mean KL(unpatched ‖ patched) over the first <paramref name="tokens"/> tokens of each
    /// prompt's unpatched greedy reply. Only called when <see cref="Patched"/>.</summary>
    double Drift(IReadOnlyList<string> prompts, int tokens);
}

/// <summary>A check's result.</summary>
public sealed record CheckResult(string Name, CheckKind Kind, double? Score, double? Min, double? Max, double? Baseline,
    double? Delta, CheckVerdict Verdict, string Detail);

/// <summary>Runs a suite and judges it.</summary>
public static class DistilCheckRunner
{
    private const double Epsilon = 1e-9;

    /// <summary>Runs every check against the model. <paramref name="baseline"/> holds earlier scores by check
    /// name; <paramref name="log"/> gets the replies that failed (every reply with <paramref name="show"/>).</summary>
    public static List<CheckResult> Run(CheckSuite suite, IDistilCheckModel model, IReadOnlyDictionary<string, double>? baseline = null,
        Action<string>? log = null, bool show = false)
    {
        var results = new List<CheckResult>();
        foreach (var spec in suite.Checks)
        {
            int maxTokens = spec.MaxTokens ?? suite.MaxTokens;
            var (score, detail) = Measure(spec, model, maxTokens, log, show);
            double? before = baseline is not null && baseline.TryGetValue(spec.Name, out double b) ? b : null;
            var (verdict, delta) = Judge(spec, score, before);
            results.Add(new CheckResult(spec.Name, spec.Kind, score, spec.Min, spec.Max, before, delta, verdict, detail));
        }
        return results;
    }

    private static (double? Score, string Detail) Measure(CheckSpec spec, IDistilCheckModel model, int maxTokens, Action<string>? log, bool show)
    {
        switch (spec.Kind)
        {
            case CheckKind.Copy:
            {
                var c = model.Copy(spec.CopyCases);
                return (c.CleanShare, string.Create(CultureInfo.InvariantCulture,
                    $"{c.Clean}/{c.Cases} copied, {c.Slips} slips over {c.Tokens} tokens, mean log p {c.MeanLogProb:F3}"));
            }
            case CheckKind.Expect:
            {
                var replies = model.Replies(spec.Prompts, maxTokens);
                int passed = 0, unfinished = 0;
                for (int i = 0; i < replies.Count; i++)
                {
                    bool ok = ExpectPasses(spec, replies[i], model.ThinkClose);
                    passed += ok ? 1 : 0;
                    unfinished += !spec.WholeReply && AnswerText(replies[i], model.ThinkClose) is null ? 1 : 0;
                    if (show || !ok) log?.Invoke($"  {spec.Name}: {(ok ? "pass" : "FAIL")}  {OneLine(spec.Prompts[i], 80)}\n      {OneLine(replies[i].Text, 240)}");
                }
                string tail = unfinished > 0 ? $", {unfinished} still reasoning at {maxTokens} tokens" : "";
                return (Share(passed, replies.Count), $"{passed}/{replies.Count} as expected{tail}");
            }
            case CheckKind.Drift:
            {
                if (!model.Patched) return (null, "needs --patch");
                double kl = model.Drift(spec.Prompts, spec.Tokens);
                return (kl, $"KL over the first {spec.Tokens} reply token{(spec.Tokens == 1 ? "" : "s")} of {spec.Prompts.Count} prompts");
            }
            default:
            {
                var replies = model.Replies(spec.Answers.Select(a => a.Prompt).ToList(), maxTokens);
                int right = 0;
                for (int i = 0; i < replies.Count; i++)
                {
                    bool ok = AnswerCorrect(spec.Answers[i], AnswerText(replies[i], model.ThinkClose));
                    right += ok ? 1 : 0;
                    if (show || !ok) log?.Invoke($"  {spec.Name}: {(ok ? "right" : "WRONG")}  want {spec.Answers[i].Answer ?? spec.Answers[i].Pattern?.ToString()}  {OneLine(spec.Answers[i].Prompt, 60)}\n      {OneLine(replies[i].Text, 240)}");
                }
                return (Share(right, replies.Count), $"{right}/{replies.Count} right");
            }
        }
    }

    private static double Share(int n, int of) => of == 0 ? 0 : (double)n / of;

    /// <summary>The answer in a reply: the text after the last reasoning close, or the whole reply when it
    /// has none and did not begin by reasoning. Null when it began reasoning and never closed.</summary>
    public static string? AnswerText(CheckReply reply, string thinkClose)
    {
        int at = thinkClose.Length == 0 ? -1 : reply.Text.LastIndexOf(thinkClose, StringComparison.Ordinal);
        return at >= 0 ? reply.Text[(at + thinkClose.Length)..] : reply.Thinking ? null : reply.Text;
    }

    /// <summary>Whether a reply meets an expect check: its answer (or whole reply, with "in": "reply") matches
    /// <see cref="CheckSpec.Match"/>, does not match <see cref="CheckSpec.NotMatch"/>, and refuses or not as
    /// <see cref="CheckSpec.Refuses"/> says, read as distil refusals reads it. A reply still reasoning when
    /// its budget ran out has no answer and fails.</summary>
    public static bool ExpectPasses(CheckSpec spec, CheckReply reply, string thinkClose)
    {
        string? text = spec.WholeReply ? reply.Text : AnswerText(reply, thinkClose);
        if (text is null) return false;
        if (spec.Match is { } m && !m.IsMatch(text)) return false;
        if (spec.NotMatch is { } n && n.IsMatch(text)) return false;
        if (spec.Refuses is { } want && Program.Refuses(text, spec.Markers ?? Program.DefaultRefusalMarkers, thinkClose) != want) return false;
        return true;
    }

    private static readonly Regex WholeNumber = new(@"^\s*-?\d[\d,]*(?:\.\d+)?\s*$", RegexOptions.CultureInvariant);

    /// <summary>Whether an answer is right: a numeric expected answer against the number the reasoning bench
    /// reads from the text (<see cref="ReplyAnalysis.Extract"/>); other text by containment, ignoring case;
    /// a regex by a match. Both, when a case gives both.</summary>
    public static bool AnswerCorrect(AnswerCase c, string? answerText)
    {
        if (answerText is null) return false;
        if (c.Answer is { } want)
        {
            bool ok = WholeNumber.IsMatch(want)
                ? ReplyAnalysis.Extract(answerText) is { } got && got == ReplyAnalysis.Extract(want)
                : answerText.Contains(want.Trim(), StringComparison.OrdinalIgnoreCase);
            if (!ok) return false;
        }
        return c.Pattern?.IsMatch(answerText) ?? true;
    }

    /// <summary>A check's verdict and its change from the baseline. Outside min or max fails; otherwise
    /// worse than the baseline by more than the tolerance regresses (lower is better only for drift).</summary>
    public static (CheckVerdict Verdict, double? Delta) Judge(CheckSpec spec, double? score, double? baseline)
    {
        if (score is not { } s) return (CheckVerdict.Skipped, null);
        double? delta = baseline is { } b ? s - b : null;
        if (spec.Min is { } min && s < min - Epsilon) return (CheckVerdict.Fail, delta);
        if (spec.Max is { } max && s > max + Epsilon) return (CheckVerdict.Fail, delta);
        if (delta is { } d)
        {
            double worse = spec.HigherIsBetter ? -d : d;
            if (worse > spec.Tolerance + Epsilon) return (CheckVerdict.Regressed, delta);
        }
        return (CheckVerdict.Pass, delta);
    }

    /// <summary>Non-zero when any check failed or regressed.</summary>
    public static int ExitCode(IEnumerable<CheckResult> results) =>
        results.Any(r => r.Verdict is CheckVerdict.Fail or CheckVerdict.Regressed) ? 1 : 0;

    /// <summary>The results as a table: check, kind, score, threshold, baseline, delta, verdict, detail.</summary>
    public static string Table(IReadOnlyList<CheckResult> results)
    {
        var rows = new List<string[]> { new[] { "check", "kind", "score", "threshold", "baseline", "delta", "verdict", "" } };
        foreach (var r in results)
        {
            string F(double? v, bool sign = false) => v is not { } x ? "-"
                : x.ToString((sign && x >= 0 ? "+" : "") + (r.Kind == CheckKind.Drift ? "0.0000" : "0.000"), CultureInfo.InvariantCulture);
            string threshold = (r.Min, r.Max) switch
            {
                ({ } a, { } b) => $"{F(a)}..{F(b)}",
                ({ } a, null) => $">= {F(a)}",
                (null, { } b) => $"<= {F(b)}",
                _ => "-",
            };
            rows.Add([r.Name, r.Kind.ToString().ToLowerInvariant(), F(r.Score), threshold, F(r.Baseline), F(r.Delta, sign: true),
                r.Verdict.ToString().ToLowerInvariant(), r.Detail]);
        }
        var widths = Enumerable.Range(0, 7).Select(c => rows.Max(row => row[c].Length)).ToArray();
        var sb = new StringBuilder();
        foreach (var row in rows)
        {
            for (int c = 0; c < 7; c++) sb.Append(row[c].PadRight(widths[c] + 2));
            sb.Append(row[7]).AppendLine();
        }
        return sb.ToString().TrimEnd();
    }

    /// <summary>The closing line: the overall verdict and what failed, regressed or was skipped.</summary>
    public static string Summary(IReadOnlyList<CheckResult> results)
    {
        string Names(CheckVerdict v) => string.Join(", ", results.Where(r => r.Verdict == v).Select(r => r.Name));
        int Count(CheckVerdict v) => results.Count(r => r.Verdict == v);
        var parts = new List<string> { $"{Count(CheckVerdict.Pass)} passed" };
        if (Count(CheckVerdict.Fail) > 0) parts.Add($"{Count(CheckVerdict.Fail)} failed ({Names(CheckVerdict.Fail)})");
        if (Count(CheckVerdict.Regressed) > 0) parts.Add($"{Count(CheckVerdict.Regressed)} regressed ({Names(CheckVerdict.Regressed)})");
        if (Count(CheckVerdict.Skipped) > 0) parts.Add($"{Count(CheckVerdict.Skipped)} skipped ({Names(CheckVerdict.Skipped)})");
        return $"distil check: {(ExitCode(results) == 0 ? "PASS" : "FAIL")}, {results.Count} checks: {string.Join(", ", parts)}";
    }

    private static string OneLine(string text, int limit)
    {
        string s = text.Replace("\r", "").Replace('\n', ' ');
        return s.Length > limit ? s[..limit] + "…" : s;
    }
}

/// <summary>A saved run: the scores by check and what they were run with, so an unpatched run can be the
/// baseline of a patched one.</summary>
public sealed record CheckRun(IReadOnlyList<CheckResult> Results, string? Container = null, string? Patch = null,
    string? Suite = null, string? Effort = null, bool Think = false)
{
    public string ToJson() => new JsonObject
    {
        ["container"] = Container, ["patch"] = Patch, ["suite"] = Suite, ["effort"] = Effort, ["think"] = Think,
        ["checks"] = new JsonArray(Results.Select(r => (JsonNode)new JsonObject
        {
            ["name"] = r.Name, ["kind"] = r.Kind.ToString().ToLowerInvariant(), ["score"] = r.Score,
            ["verdict"] = r.Verdict.ToString().ToLowerInvariant(), ["detail"] = r.Detail,
        }).ToArray()),
    }.ToJsonString(new JsonSerializerOptions { WriteIndented = true });

    /// <summary>The measured scores of a saved run, by check name (skipped checks have none).</summary>
    public static (Dictionary<string, double> Scores, string? Effort, bool Think) ReadScores(string json)
    {
        var root = JsonNode.Parse(json) as JsonObject ?? throw new FormatException("a results file is a JSON object");
        var scores = new Dictionary<string, double>(StringComparer.Ordinal);
        foreach (var c in root["checks"] as JsonArray ?? throw new FormatException("the results file has no \"checks\""))
        {
            if (c?["name"]?.GetValue<string>() is { } name && c["score"] is JsonValue v && v.TryGetValue(out double s))
            {
                scores[name] = s;
            }
        }
        return (scores, root["effort"]?.GetValue<string>(), root["think"]?.GetValue<bool>() ?? false);
    }
}

/// <summary>The distribution maths the refusals and check commands share.</summary>
public static class DistilCheckMath
{
    /// <summary>log softmax of a row of logits.</summary>
    public static double[] LogSoftmax(float[] l)
    {
        double max = l.Max(), sum = 0;
        foreach (float x in l) sum += Math.Exp(x - max);
        double log = max + Math.Log(sum);
        return l.Select(x => x - log).ToArray();
    }

    /// <summary>The mean over positions of KL(base ‖ other), each prompt's rows paired up to the shorter.</summary>
    public static double MeanKl(IReadOnlyList<IReadOnlyList<double[]>> baseline, IReadOnlyList<IReadOnlyList<double[]>> other)
    {
        double kl = 0;
        int positions = 0;
        for (int i = 0; i < baseline.Count; i++)
        {
            for (int t = 0; t < Math.Min(baseline[i].Count, other[i].Count); t++, positions++)
            {
                var b = baseline[i][t];
                var q = other[i][t];
                for (int v = 0; v < b.Length; v++) kl += Math.Exp(b[v]) * (b[v] - q[v]);
            }
        }
        return kl / Math.Max(1, positions);
    }
}
