using System.Globalization;
using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// ── distil copy: does the model copy what is in front of it? ─────────────────
//
// A weight edit is checked on everyday answers, which say little about copying: an identity bake
// that taught "Kaja" → "-Ink" left everyday answers right and then wrote src/Recur-Ink.cs for
// RecurrenceRule.cs, a name in plain view. Each case is a prompt that shows some names (files,
// types, paths) and a reply that repeats them. The reply is fed to the model a token at a time
// (after an empty reasoning block, for a model that reasons first), and every position where the
// model's own first choice is not the reply's token is a slip. A model copies well when it has
// none; an edit that pulls names towards its own words shows up as slips at those names. The
// reply's first token is phrasing ("I" before a list it was asked to repeat) and is not counted.

/// <summary>One copy case: a prompt that shows some names and the reply that repeats them.</summary>
public sealed record CopyCase(string Prompt, string Reply)
{
    /// <summary>Cases from a JSONL file, {prompt, reply} a line.</summary>
    public static List<CopyCase> Load(string path) => File.ReadAllLines(path)
        .Where(l => l.Trim().Length > 0)
        .Select(l =>
        {
            using var doc = JsonDocument.Parse(l);
            return new CopyCase(doc.RootElement.GetProperty("prompt").GetString()!, doc.RootElement.GetProperty("reply").GetString()!);
        }).ToList();
}

/// <summary>What the copy probe found over a set of cases.</summary>
/// <param name="Cases">Cases run.</param>
/// <param name="Clean">Replies with no slip.</param>
/// <param name="Slips">Positions where the model's first choice was not the reply's token (the first token not counted).</param>
/// <param name="Tokens">Reply tokens scored.</param>
/// <param name="LogProbSum">Sum of log p of the reply's tokens.</param>
/// <param name="Openings">Replies whose first token the model would have chosen otherwise (not counted as slips).</param>
/// <param name="WrittenInstead">What the model would have written at the slips, with counts.</param>
public sealed record CopyScore(int Cases, int Clean, int Slips, int Tokens, double LogProbSum, int Openings,
    IReadOnlyDictionary<string, int> WrittenInstead)
{
    /// <summary>The share of replies copied with no slip.</summary>
    public double CleanShare => Cases == 0 ? 0 : (double)Clean / Cases;

    /// <summary>The mean log p of a reply token.</summary>
    public double MeanLogProb => LogProbSum / Math.Max(1, Tokens);
}

internal static partial class Program
{
    /// <summary>What goes between a prompt and a reply fed to the model: an empty reasoning block for a
    /// model that opens its reply with reasoning (by the template, or by its first choice after the
    /// prompt, given as <paramref name="logits"/>), so the reply is where its answer goes.</summary>
    private static List<int> ReplyLead(ChatTemplate template, HfTokenizer tokenizer, float[] logits, string prompt, bool thinking,
        Dictionary<string, JsonElement>? variables)
    {
        var dialect = template.Dialect;
        var lead = new List<int>();
        string first = tokenizer.DecodeText(new List<int> { Array.IndexOf(logits, logits.Max()) }, skipSpecialTokens: false);
        if (dialect.ThinkOpenMark.Length > 0 && first.Trim().Length > 0 && dialect.ThinkOpenMark.StartsWith(first.Trim(), StringComparison.Ordinal))
        {
            lead.AddRange(tokenizer.EncodeToIds(dialect.ThinkOpenMark + (dialect.ThinkClose ?? "")));
        }
        else if (dialect.OpensThinking(template.Apply([new ChatMessage("user", prompt)], thinking, null, variables)))
        {
            lead.AddRange(tokenizer.EncodeToIds(dialect.ThinkClose ?? ""));
        }
        return lead;
    }

    /// <summary>
    /// The copy probe: each case's reply fed a token at a time, counting the slips. <paramref name="onCase"/>
    /// gets each case's slip count and its reply marked up with [wanted→written] at the slips.
    /// </summary>
    private static CopyScore CopyProbe(GpuEngine engine, ChatTemplate template, HfTokenizer tokenizer, IReadOnlyList<CopyCase> cases,
        bool thinking, Dictionary<string, JsonElement>? variables, Action<int, string>? onCase = null)
    {
        var dialect = template.Dialect;
        int slips = 0, tokens = 0, clean = 0, openings = 0;
        double logSum = 0;
        var slipped = new Dictionary<string, int>(StringComparer.Ordinal);   // what the model wrote instead
        foreach (var c in cases)
        {
            var prompt = PromptIds(template, tokenizer, [], c.Prompt, thinking, variables);
            var seq = engine.NewSequence();
            try
            {
                var logits = engine.Prefill(seq, prompt);
                var lead = ReplyLead(template, tokenizer, logits, c.Prompt, thinking, variables);
                foreach (int t in lead)
                {
                    logits = engine.Step(new[] { seq }, new[] { t })[0];
                }
                var reply = tokenizer.EncodeToIds(c.Reply).ToArray();
                int caseSlips = 0;
                var marks = new System.Text.StringBuilder();
                for (int i = 0; i < reply.Length; i++)
                {
                    int best = Array.IndexOf(logits, logits.Max());
                    double max = logits.Max(), sum = 0;
                    foreach (float v in logits) sum += Math.Exp(v - max);
                    logSum += logits[reply[i]] - max - Math.Log(sum);
                    tokens++;
                    string want = tokenizer.DecodeText(new List<int> { reply[i] }, skipSpecialTokens: false);
                    if (best != reply[i] && i == 0)
                    {
                        // How the reply opens is phrasing ("I" for a list it was asked to repeat), not copying.
                        openings++;
                        marks.Append(want);
                    }
                    else if (best != reply[i])
                    {
                        caseSlips++;
                        string got = tokenizer.DecodeText(new List<int> { best }, skipSpecialTokens: false);
                        slipped[got.Trim()] = slipped.GetValueOrDefault(got.Trim()) + 1;
                        marks.Append('[').Append(want).Append('→').Append(got).Append(']');
                    }
                    else
                    {
                        marks.Append(want);
                    }
                    if (i + 1 < reply.Length)
                    {
                        logits = engine.Step(new[] { seq }, new[] { reply[i] })[0];
                    }
                }
                slips += caseSlips;
                clean += caseSlips == 0 ? 1 : 0;
                onCase?.Invoke(caseSlips, marks.ToString());
            }
            finally
            {
                engine.Release(seq);
            }
        }
        return new CopyScore(cases.Count, clean, slips, tokens, logSum, openings, slipped);
    }

    /// <summary>A case's line: "copied" or its slip count, then the reply marked up at the slips.</summary>
    private static string CopyCaseLine(int caseSlips, string marks) =>
        $"{(caseSlips == 0 ? "copied" : $"{caseSlips} slip{(caseSlips > 1 ? "s" : "")}"),-9} {OneLine(marks, 240)}";

    /// <summary>The most frequent things written instead of the reply, as the copy command prints them.</summary>
    private static string WrittenInsteadLine(CopyScore score) =>
        string.Join(", ", score.WrittenInstead.OrderByDescending(x => x.Value).Take(12).Select(x => $"{JsonSerializer.Serialize(x.Key)} ×{x.Value}"));

    // distil copy <container> --cases <copy.jsonl> [--patch <p>] [--show] [--effort none] [--think]
    private static int DistilCopy(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil copy requires a container directory");
        string casesPath = OptionValue(args, "--cases") ?? throw new CliException("--cases <copy.jsonl> is required ({prompt, reply} a line)");
        var patch = OptionValue(args, "--patch") is { } p ? WeightPatch.Load(p) : null;
        bool thinking = HasOption(args, "--think"), show = HasOption(args, "--show");
        var variables = EffortVariables(args);
        var cases = CopyCase.Load(casesPath);
        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, _) = DistilEngine(store, container, args, patch);
        using var _s = session;

        var score = CopyProbe(engine, template, tokenizer, cases, thinking, variables, (caseSlips, marks) =>
        {
            if (show || caseSlips > 0)
            {
                Console.WriteLine(CopyCaseLine(caseSlips, marks));
            }
        });
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"copy: {score.Clean}/{score.Cases} replies copied with no slip; {score.Slips} slips over {score.Tokens} tokens; mean log p {score.MeanLogProb:F3}; " +
            $"{score.Openings} replies opened otherwise (not counted)"));
        if (score.WrittenInstead.Count > 0)
        {
            Console.WriteLine("written instead: " + WrittenInsteadLine(score));
        }
        return ExitOk;
    }
}
