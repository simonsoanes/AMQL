using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// ── distil check: the GPU side ───────────────────────────────────────────────
//
// The suite, scoring and verdicts are in DistilCheck.cs. Here the container is opened once and the
// model behind IDistilCheckModel is the GPU engine of distil copy and distil refusals. Drift needs the
// unpatched model too: as in distil refusals, an unpatched engine runs first over every drift check's
// prompts and is released, then the patched engine serves every check.

internal static partial class Program
{
    // distil check <container> --suite <suite.json> [--patch <p>] [--baseline <results.json>] [--save <results.json>]
    //   [--max-tokens N] [--effort none] [--think] [--show]
    private static int DistilCheck(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil check requires a container directory");
        string suitePath = OptionValue(args, "--suite") ?? throw new CliException("--suite <suite.json> is required");
        string? patchPath = OptionValue(args, "--patch");
        bool show = HasOption(args, "--show"), thinking = HasOption(args, "--think");
        string? effort = OptionValue(args, "--effort");
        CheckSuite suite;
        try
        {
            suite = CheckSuite.Load(suitePath);
        }
        catch (Exception e) when (e is FormatException or JsonException or IOException)
        {
            throw new CliException($"{suitePath}: {e.Message}");
        }
        if (OptionValue(args, "--max-tokens") is not null)
        {
            // One budget for every check, over what the suite says.
            int budget = IntOption(args, "--max-tokens", suite.MaxTokens);
            suite = suite with { MaxTokens = budget, Checks = suite.Checks.Select(c => c with { MaxTokens = null }).ToList() };
        }

        Dictionary<string, double>? baseline = null;
        if (OptionValue(args, "--baseline") is { } baselinePath)
        {
            try
            {
                var (scores, baseEffort, baseThink) = CheckRun.ReadScores(File.ReadAllText(baselinePath));
                baseline = scores;
                if (scores.Count == 0)
                {
                    Console.WriteLine($"warning: {baselinePath} holds no scores");
                }
                if (baseEffort != effort || baseThink != thinking)
                {
                    Console.WriteLine($"warning: the baseline ran with effort {baseEffort ?? "(default)"}, think {baseThink}; this run has effort {effort ?? "(default)"}, think {thinking}");
                }
            }
            catch (Exception e) when (e is FormatException or JsonException or IOException or InvalidOperationException)
            {
                throw new CliException($"{baselinePath}: {e.Message}");
            }
        }

        var patch = patchPath is null ? null : WeightPatch.Load(patchPath);
        var drift = suite.Checks.Where(c => c.Kind == CheckKind.Drift).Select(c => (c.Prompts, c.Tokens)).ToList();
        List<CheckResult> results;
        using (var model = new GpuCheckModel(dir, args, patch, drift, show))
        {
            results = DistilCheckRunner.Run(suite, model, baseline, Console.WriteLine, show);
        }
        Console.WriteLine();
        Console.WriteLine(DistilCheckRunner.Table(results));
        Console.WriteLine(DistilCheckRunner.Summary(results));
        if (OptionValue(args, "--save") is { } savePath)
        {
            File.WriteAllText(savePath, new CheckRun(results, Path.GetFullPath(dir), patchPath is null ? null : Path.GetFullPath(patchPath),
                Path.GetFullPath(suitePath), effort, thinking).ToJson());
            Console.WriteLine($"saved {savePath}");
        }
        return DistilCheckRunner.ExitCode(results) == 0 ? ExitOk : ExitNegativeResult;
    }

    /// <summary>The container on the GPU, with the edit applied unbaked when there is one.</summary>
    private sealed class GpuCheckModel : IDistilCheckModel, IDisposable
    {
        private readonly HfTokenizer _tokenizer;
        private readonly ChatTemplate _template;
        private readonly IReadOnlySet<int> _stop;
        private readonly bool _thinking, _show;
        private readonly Dictionary<string, JsonElement>? _variables;
        private readonly Vindex3Container _container;
        private readonly OperandStore _store;
        private readonly DecodeSession _session;
        private readonly GpuEngine _engine;
        // Each drift check's unpatched distributions and the greedy tokens they followed.
        private readonly Dictionary<string, (List<List<double[]>> Rows, List<int[]> Tokens)> _base = new(StringComparer.Ordinal);

        public GpuCheckModel(string dir, string[] args, WeightPatch? patch, IEnumerable<(IReadOnlyList<string> Prompts, int Tokens)> drift, bool show)
        {
            _tokenizer = Tokenizer(dir);
            _template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
            _stop = ResolveStopTokens(dir, _tokenizer);
            _thinking = HasOption(args, "--think");
            _show = show;
            _variables = EffortVariables(args);
            ThinkClose = ThinkCloseToken(_template, _tokenizer);
            _container = Vindex3Container.Open(dir);
            try
            {
                _store = _container.CreateOperandStore();
                Patched = patch is not null;
                var requests = drift.ToList();
                if (Patched && requests.Count > 0)
                {
                    var (bs, be, _) = DistilEngine(_store, _container, args);
                    using (bs)
                    {
                        foreach (var (prompts, tokens) in requests)
                        {
                            string key = DriftKey(prompts, tokens);
                            if (_base.ContainsKey(key)) continue;
                            var picked = new List<int[]>();
                            var rows = ReplyDistributions(be, _template, _tokenizer, prompts, _thinking, _variables, _stop, tokens, null, picked);
                            _base[key] = (rows, picked);
                        }
                    }
                }
                (_session, _engine, _) = DistilEngine(_store, _container, args, patch);
            }
            catch
            {
                _store?.Dispose();
                _container.Dispose();
                throw;
            }
        }

        public bool Patched { get; }

        public string ThinkClose { get; }

        public CopyScore Copy(IReadOnlyList<CopyCase> cases)
        {
            var score = CopyProbe(_engine, _template, _tokenizer, cases, _thinking, _variables, (slips, marks) =>
            {
                if (_show || slips > 0) Console.WriteLine("  copy: " + CopyCaseLine(slips, marks));
            });
            if (score.WrittenInstead.Count > 0)
            {
                Console.WriteLine("  copy: written instead: " + WrittenInsteadLine(score));
            }
            return score;
        }

        public IReadOnlyList<CheckReply> Replies(IReadOnlyList<string> prompts, int maxTokens)
        {
            var dialect = _template.Dialect;
            var replies = new List<CheckReply>();
            foreach (string prompt in prompts)
            {
                string rendered = _template.Apply([new ChatMessage("user", prompt)], _thinking, null, _variables);
                var ids = Greedy(_engine, _tokenizer.EncodeToIds(rendered).ToArray(), _stop, maxTokens);
                if (ids.Length > 0 && _stop.Contains(ids[^1])) ids = ids[..^1];
                string text = _tokenizer.Decode(ids);
                bool opens = dialect.OpensThinking(rendered)
                    || (dialect.ThinkOpenMark.Length > 0 && text.TrimStart().StartsWith(dialect.ThinkOpenMark, StringComparison.Ordinal));
                replies.Add(new CheckReply(text, opens));
            }
            return replies;
        }

        public double Drift(IReadOnlyList<string> prompts, int tokens)
        {
            if (!_base.TryGetValue(DriftKey(prompts, tokens), out var b))
            {
                throw new InvalidOperationException("drift was not measured on the unpatched model for these prompts");
            }
            var patched = ReplyDistributions(_engine, _template, _tokenizer, prompts, _thinking, _variables, _stop, tokens, b.Tokens, null);
            return DistilCheckMath.MeanKl(b.Rows, patched);
        }

        private static string DriftKey(IReadOnlyList<string> prompts, int tokens) => tokens + "\u0001" + string.Join("\u0002", prompts);

        public void Dispose()
        {
            _session.Dispose();
            _store.Dispose();
            _container.Dispose();
        }
    }
}
