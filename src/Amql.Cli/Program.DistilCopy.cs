using System.Globalization;
using System.Text.Json;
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

internal static partial class Program
{
    private sealed record CopyCase(string Prompt, string Reply);

    private static List<CopyCase> LoadCopyCases(string path) => File.ReadAllLines(path)
        .Where(l => l.Trim().Length > 0)
        .Select(l =>
        {
            using var doc = JsonDocument.Parse(l);
            return new CopyCase(doc.RootElement.GetProperty("prompt").GetString()!, doc.RootElement.GetProperty("reply").GetString()!);
        }).ToList();

    // distil copy <container> --cases <copy.jsonl> [--patch <p>] [--show] [--effort none] [--think]
    private static int DistilCopy(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil copy requires a container directory");
        string casesPath = OptionValue(args, "--cases") ?? throw new CliException("--cases <copy.jsonl> is required ({prompt, reply} a line)");
        var patch = OptionValue(args, "--patch") is { } p ? WeightPatch.Load(p) : null;
        bool thinking = HasOption(args, "--think"), show = HasOption(args, "--show");
        var variables = EffortVariables(args);
        var cases = LoadCopyCases(casesPath);
        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var dialect = template.Dialect;
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, _) = DistilEngine(store, container, args, patch);
        using var _s = session;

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
                // A model that opens its reply with reasoning gets an empty block first, so the reply
                // is where its answer goes.
                var lead = new List<int>();
                string first = tokenizer.DecodeText(new List<int> { Array.IndexOf(logits, logits.Max()) }, skipSpecialTokens: false);
                if (dialect.ThinkOpenMark.Length > 0 && first.Trim().Length > 0 && dialect.ThinkOpenMark.StartsWith(first.Trim(), StringComparison.Ordinal))
                {
                    lead.AddRange(tokenizer.EncodeToIds(dialect.ThinkOpenMark + (dialect.ThinkClose ?? "")));
                }
                else if (dialect.OpensThinking(template.Apply([new ChatMessage("user", c.Prompt)], thinking, null, variables)))
                {
                    lead.AddRange(tokenizer.EncodeToIds(dialect.ThinkClose ?? ""));
                }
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
                if (show || caseSlips > 0)
                {
                    Console.WriteLine($"{(caseSlips == 0 ? "copied" : $"{caseSlips} slip{(caseSlips > 1 ? "s" : "")}"),-9} {OneLine(marks.ToString(), 240)}");
                }
            }
            finally
            {
                engine.Release(seq);
            }
        }
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"copy: {clean}/{cases.Count} replies copied with no slip; {slips} slips over {tokens} tokens; mean log p {logSum / Math.Max(1, tokens):F3}; " +
            $"{openings} replies opened otherwise (not counted)"));
        if (slipped.Count > 0)
        {
            Console.WriteLine("written instead: " + string.Join(", ", slipped.OrderByDescending(x => x.Value).Take(12).Select(x => $"{JsonSerializer.Serialize(x.Key)} ×{x.Value}")));
        }
        return ExitOk;
    }
}
