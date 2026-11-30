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
// reply's first token is phrasing ("I" before a list it was asked to repeat) and is not counted,
// unless the reply opens with something the prompt shows (its first line, trimmed, stands in the
// prompt as it is, or is a list of names that each do): then the first token is a copy like the
// rest (CopyCase.OpensWithCopy).
//
// --contrast A measures contrastive context decoding (amql-server's context_contrast) without the
// server: a second sequence runs the prompt with the reply's lines taken out (the names it must
// repeat), is fed the same reply, and each position is scored under (1 + A)·with − A·without over the
// tokens plausible with the names in view (--contrast-plausibility, default 0.1).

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

    /// <summary>
    /// Whether the reply opens with something the prompt shows: its first line, trimmed, stands in the
    /// prompt as it is, or that line is a comma-separated list of names (no blank space within one), each
    /// of which stands in the prompt as it is (names the prompt quotes and the reply lists bare). Then the
    /// reply's first token is a copy and a mismatch there is a slip; otherwise the first token is
    /// phrasing ("I" before a list) and is not counted.
    /// </summary>
    public bool OpensWithCopy => OpensWithCopyOf(Prompt, Reply);

    /// <inheritdoc cref="OpensWithCopy"/>
    public static bool OpensWithCopyOf(string prompt, string reply)
    {
        string first = reply.Split('\n')[0].Trim();
        if (first.Length == 0)
        {
            return false;
        }
        if (prompt.Contains(first, StringComparison.Ordinal))
        {
            return true;
        }
        var names = first.Split(',').Select(x => x.Trim()).ToList();
        return names.Count > 1 && names.All(n => n.Length > 0 && !n.Any(char.IsWhiteSpace) && prompt.Contains(n, StringComparison.Ordinal));
    }
}

/// <summary>What the copy probe found over a set of cases.</summary>
/// <param name="Cases">Cases run.</param>
/// <param name="Clean">Replies with no slip.</param>
/// <param name="Slips">Positions where the model's first choice was not the reply's token (a reply's first token
/// counted only when the reply opens with something the prompt shows).</param>
/// <param name="Tokens">Reply tokens scored.</param>
/// <param name="LogProbSum">Sum of log p of the reply's tokens.</param>
/// <param name="Openings">Replies that open with phrasing the prompt does not show, whose first token the model
/// would have chosen otherwise (not counted as slips).</param>
/// <param name="WrittenInstead">What the model would have written at the slips, with counts.</param>
/// <param name="Implausible">Reply tokens outside a contrast's plausible set (slips, with no log p to add).</param>
public sealed record CopyScore(int Cases, int Clean, int Slips, int Tokens, double LogProbSum, int Openings,
    IReadOnlyDictionary<string, int> WrittenInstead, int Implausible = 0)
{
    /// <summary>The share of replies copied with no slip.</summary>
    public double CleanShare => Cases == 0 ? 0 : (double)Clean / Cases;

    /// <summary>The mean log p of a reply token.</summary>
    public double MeanLogProb => LogProbSum / Math.Max(1, Tokens - Implausible);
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
        bool thinking, Dictionary<string, JsonElement>? variables, Action<int, string>? onCase = null, float contrast = 0, float plausibility = 0.1f)
    {
        int slips = 0, tokens = 0, clean = 0, openings = 0, implausible = 0;
        double logSum = 0;
        var slipped = new Dictionary<string, int>(StringComparer.Ordinal);   // what the model wrote instead
        foreach (var c in cases)
        {
            var prompt = PromptIds(template, tokenizer, [], c.Prompt, thinking, variables);
            var seq = engine.NewSequence();
            GpuSequence? without = null;
            try
            {
                var logits = engine.Prefill(seq, prompt);
                float[]? logitsWithout = null, contrasted = null;
                if (contrast > 0)
                {
                    // The prompt without the lines the reply repeats: what the model says from memory.
                    var repeated = c.Reply.Split('\n').Select(l => l.Trim()).Where(l => l.Length > 0).ToHashSet(StringComparer.Ordinal);
                    string bare = string.Join("\n", c.Prompt.Split('\n').Where(l => !repeated.Contains(l.Trim())));
                    without = engine.NewSequence();
                    logitsWithout = engine.Prefill(without, PromptIds(template, tokenizer, [], bare, thinking, variables));
                    contrasted = new float[logits.Length];
                }
                // The logits a position is scored on: the model's, or contrasted.
                float[] Scored()
                {
                    if (contrasted is null)
                    {
                        return logits;
                    }
                    ContextContrast.Combine(logits, logitsWithout!, contrast, plausibility, contrasted);
                    return contrasted;
                }
                void Feed(int t)
                {
                    if (without is null)
                    {
                        logits = engine.Step(new[] { seq }, new[] { t })[0];
                    }
                    else if (engine.BatchRefusal is null)
                    {
                        var both = engine.Step(new[] { seq, without }, new[] { t, t });
                        (logits, logitsWithout) = (both[0], both[1]);
                    }
                    else
                    {
                        logits = engine.Step(new[] { seq }, new[] { t })[0];
                        logitsWithout = engine.Step(new[] { without }, new[] { t })[0];
                    }
                }
                var lead = ReplyLead(template, tokenizer, logits, c.Prompt, thinking, variables);
                foreach (int t in lead)
                {
                    Feed(t);
                }
                var reply = tokenizer.EncodeToIds(c.Reply).ToArray();
                int caseSlips = 0;
                var marks = new System.Text.StringBuilder();
                for (int i = 0; i < reply.Length; i++)
                {
                    var scored = Scored();
                    int best = Array.IndexOf(scored, scored.Max());
                    double max = scored.Max(), sum = 0;
                    foreach (float v in scored) sum += Math.Exp(v - max);
                    if (float.IsNegativeInfinity(scored[reply[i]]))
                    {
                        implausible++;   // outside the contrast's plausible set: no log p to add
                    }
                    else
                    {
                        logSum += scored[reply[i]] - max - Math.Log(sum);
                    }
                    tokens++;
                    string want = tokenizer.DecodeText(new List<int> { reply[i] }, skipSpecialTokens: false);
                    if (best != reply[i] && i == 0 && !c.OpensWithCopy)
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
                        Feed(reply[i]);
                    }
                }
                slips += caseSlips;
                clean += caseSlips == 0 ? 1 : 0;
                onCase?.Invoke(caseSlips, marks.ToString());
            }
            finally
            {
                engine.Release(seq);
                if (without is not null)
                {
                    engine.Release(without);
                }
            }
        }
        return new CopyScore(cases.Count, clean, slips, tokens, logSum, openings, slipped, implausible);
    }

    /// <summary>A case's line: "copied" or its slip count, then the reply marked up at the slips.</summary>
    private static string CopyCaseLine(int caseSlips, string marks) =>
        $"{(caseSlips == 0 ? "copied" : $"{caseSlips} slip{(caseSlips > 1 ? "s" : "")}"),-9} {OneLine(marks, 240)}";

    /// <summary>The most frequent things written instead of the reply, as the copy command prints them.</summary>
    private static string WrittenInsteadLine(CopyScore score) =>
        string.Join(", ", score.WrittenInstead.OrderByDescending(x => x.Value).Take(12).Select(x => $"{JsonSerializer.Serialize(x.Key)} ×{x.Value}"));

    // distil copy <container> --cases <copy.jsonl> [--patch <p>] [--show] [--effort none] [--think] [--contrast A [--contrast-plausibility B]]
    private static int DistilCopy(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil copy requires a container directory");
        string casesPath = OptionValue(args, "--cases") ?? throw new CliException("--cases <copy.jsonl> is required ({prompt, reply} a line)");
        var patch = OptionValue(args, "--patch") is { } p ? WeightPatch.Load(p) : null;
        bool thinking = HasOption(args, "--think"), show = HasOption(args, "--show");
        var variables = EffortVariables(args);
        var cases = CopyCase.Load(casesPath);
        float contrast = OptionValue(args, "--contrast") is { } ca ? float.Parse(ca, CultureInfo.InvariantCulture) : 0f;
        float plausibility = OptionValue(args, "--contrast-plausibility") is { } cp ? float.Parse(cp, CultureInfo.InvariantCulture) : 0.1f;
        if (contrast < 0 || plausibility is < 0 or > 1)
        {
            throw new CliException("--contrast is 0 or more, --contrast-plausibility from 0 to 1");
        }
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
        }, contrast, plausibility);
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"copy: {score.Clean}/{score.Cases} replies copied with no slip; {score.Slips} slips over {score.Tokens} tokens; mean log p {score.MeanLogProb:F3}; " +
            $"{score.Openings} replies whose opening phrasing (not shown in the prompt) the model would write otherwise (not counted)"));
        if (contrast > 0)
        {
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"contrast a={contrast} (plausibility {plausibility}): {score.Implausible} reply tokens outside the plausible set (slips, not in the mean)"));
        }
        if (score.WrittenInstead.Count > 0)
        {
            Console.WriteLine("written instead: " + WrittenInsteadLine(score));
        }
        return ExitOk;
    }
}
