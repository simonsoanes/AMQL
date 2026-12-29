using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.DynamicAdapters;
using Amql.Merge;
using Amql.Vindex3;

namespace Amql.Cli;

/// <summary>What <c>dynamic-adapters bake</c> is asked to do (the command's options, as they default).</summary>
public sealed record DynamicBakeSettings
{
    /// <summary>The container the adapters are for.</summary>
    public required string ContainerDir { get; init; }

    /// <summary>The model's dynamic-adapters folder (the server prints it).</summary>
    public required string Root { get; init; }

    /// <summary>Where the tokenizer is read from; null is the container itself, as the server reads it.</summary>
    public string? TokenizerDir { get; init; }

    /// <summary>The tokens a greedy decode stops at.</summary>
    public IReadOnlySet<int>? StopTokens { get; init; }

    /// <summary>One prefix to bake; null bakes every prefix with something to promote.</summary>
    public string? Prefix { get; init; }

    public long MinSeen { get; init; } = 20;
    public double Holdout { get; init; } = 0.2;
    public int MaxPerScenario { get; init; } = 24;
    public int MaxTokens { get; init; } = 4096;
    public IReadOnlyList<int>? Layers { get; init; }
    public int Rank { get; init; } = 8;
    public double Alpha { get; init; } = 16;
    public double LearningRate { get; init; } = 2e-3;
    /// <summary>The most steps a bake trains for: it stops at the first evaluation where the held-out cases pass the
    /// gate by <see cref="StopMargin"/> (unless <see cref="EarlyStop"/> is off).</summary>
    public int Steps { get; init; } = 120;
    public int BatchSize { get; init; }
    public int EvalEvery { get; init; } = 10;

    /// <summary>How far above <see cref="MinPass"/> and <see cref="MinTail"/> the held-out cases must be at an
    /// evaluation for training to stop there.</summary>
    public double StopMargin { get; init; } = 0.03;

    /// <summary>Whether training stops at the first evaluation that passes the gate by <see cref="StopMargin"/>;
    /// false runs every step.</summary>
    public bool EarlyStop { get; init; } = true;
    public int GradChecks { get; init; }
    public int ExtraDecodeTokens { get; init; } = 8;

    /// <summary>The most device memory the trainer's cache of lower-layer rows may take (null: the trainer's default);
    /// past it the rows are kept in host memory. A bake on a server that is short of device memory passes less.</summary>
    public long? LowerCacheDeviceBytes { get; init; }

    /// <summary>EXPERIMENT (LoraTrainer.Solve.cs): solve the adapter in closed form against the full-prompt model
    /// before the steps, "layers" or "local"; null (the default) does not.</summary>
    public string? SolveMode { get; init; }
    public double SolveLambda { get; init; } = 1e-3;
    public double SolveReplyWeight { get; init; } = 1.0;
    public bool SolveSuffixRows { get; init; }
    public bool SolveUnitA { get; init; }
    public int Seed { get; init; } = 1234;
    public bool Device { get; init; }
    public double MinPass { get; init; } = 0.9;
    public double MinTail { get; init; } = 0.9;

    /// <summary>A bake of the whole prompt: the fewest single calls of each of the prefix's tools the samples must hold;
    /// a tool the model was not seen to call would leave the prompt with nothing in the adapter to call it by.</summary>
    public int MinPerTool { get; init; } = 2;

    /// <summary>A bake of the whole prompt: the fraction of held-out plain replies whose first <see cref="TextTokens"/>
    /// tokens the adapter must give as the model gave them with the full prompt (teacher-forced, greedy), and at least
    /// as many as without the adapter. The call checks cannot see what a plain reply says.</summary>
    public double MinText { get; init; } = 0.5;

    /// <summary>How many leading tokens of a plain reply <see cref="MinText"/> compares.</summary>
    public int TextTokens { get; init; } = 32;

    /// <summary>A bake of the whole prompt: the fewest training examples at a depth (assistant turns before the reply)
    /// for the version to serve requests that deep; see <see cref="DynamicBake.TrainedDepth"/>.</summary>
    public int MinPerDepth { get; init; } = 8;

    /// <summary>A bake of the whole prompt stands in for every token of the system prompt and tools, so it trains more
    /// than a bake of tools does: the top <see cref="WholeLayers"/> layers that can carry a LoRA, at
    /// <see cref="WholeRank"/> and <see cref="WholeAlpha"/>, for up to <see cref="WholeSteps"/> steps at
    /// <see cref="WholeLearningRate"/>. <see cref="Layers"/>, when given, still wins. More layers do not help: below the
    /// top one the trainer's gradient is the direct residual path only (GpuEngine.LoraGrad.cs), and a gradient check on
    /// Qwen3.5-4B (2026-12-29) put it off by 1.3x at the second layer from the top, 2.8x at the middle and the wrong sign
    /// near the bottom; a bake over every layer climbed instead of falling.</summary>
    public int WholeLayers { get; init; } = 4;
    // Note: Rank, Alpha, Steps and LearningRate are replaced by these for a whole bake, given or not.
    public int WholeRank { get; init; } = 16;
    public double WholeAlpha { get; init; } = 32;
    public int WholeSteps { get; init; } = 200;
    public double WholeLearningRate { get; init; } = 2e-3;
    public bool DryRun { get; init; }
    public bool Force { get; init; }

    /// <summary>A version that passes its gate (or is forced) becomes the prefix's active one; false keeps it as
    /// <c>ready</c> (verified, not served) until it is activated.</summary>
    public bool Activate { get; init; } = true;
    public bool KeepRun { get; init; }
    public string Component { get; init; } = "target";
    public WeightWorkingSet? WorkingSet { get; init; }
}

/// <summary>Which tools a prefix's traffic promotes into its adapter.</summary>
/// <param name="Baked">The head's tools, name-sorted: each one's single calls were seen at least the threshold.</param>
/// <param name="SeenByTool">Every offered tool's single calls seen, by tool.</param>
/// <param name="HeadScenarios">The scenarios that are one call of a baked tool.</param>
public sealed record DynamicPromotion(IReadOnlyList<string> Baked, IReadOnlyDictionary<string, long> SeenByTool, IReadOnlySet<string> HeadScenarios);

/// <summary>
/// What a bake from samples trains on in place of recorded candidates: the prefix as it came with the request that
/// started it (its exact system prompt and tools), the replies the server generated for it with the full prompt, and
/// what to bake: the whole prefix (<see cref="BakedTools.WholePrefix"/>), its head every single call of one of its tools.
/// </summary>
public sealed record DynamicSampled(DynamicPrefix Prefix, IReadOnlyList<DynamicCandidate> Candidates, DynamicPromotion Promotion);

/// <summary>The verdict on a bake: kept or rolled back, and why.</summary>
public sealed record DynamicGate(bool Passed, string Reason, bool HeadMeasured, bool TailMeasured);

/// <summary>
/// The offline bake of dynamic prefix learning adapters (docs/dynamic-prefix-learning-adapters.md, §4): from the
/// candidates a server recorded against a static prefix, promote the tools whose calls dominate its traffic, train
/// one LoRA that writes their calls with their schemas shrunk out of the prompt, verify it on held-out candidates
/// with an independent call reader and schema check, and keep it as the prefix's active version or roll it back.
/// Each step is a function of its own, so it can be tested without a model.
/// </summary>
public static class DynamicBake
{
    private static readonly JsonSerializerOptions Indented = new() { WriteIndented = true };

    /// <summary>
    /// The store opened with no candidate limits, so opening it never trims what a server with other limits
    /// keeps; versions are kept as the store keeps them.
    /// </summary>
    public static DynamicAdapterStore Open(string root) => new(root, new DynamicAdapterLimits
    {
        MaxCandidateBytes = long.MaxValue,
        MaxPerScenario = int.MaxValue,
        MaxScenariosPerPrefix = int.MaxValue,
        MaxPrefixes = int.MaxValue,
        TrimEveryBytes = long.MaxValue,
        SegmentBytes = long.MaxValue,
    });

    // ── 1. promote ───────────────────────────────────────────────────────

    /// <summary>The tool of a scenario that is exactly one call: from a candidate's calls when there are any, else
    /// from its label (<c>tool{arg:type,…}</c>); null for a plain reply or several calls.</summary>
    public static string? SingleCallTool(string label, JsonArray? calls)
    {
        if (calls is not null)
        {
            return calls.Count == 1 && calls[0]?["name"] is JsonValue v && v.TryGetValue(out string? name) ? name : null;
        }
        if (label == ScenarioHash.ReplyLabel || label.Contains(" + ", StringComparison.Ordinal))
        {
            return null;
        }
        int brace = label.IndexOf('{');
        return brace > 0 ? label[..brace] : null;
    }

    /// <summary>
    /// The frequency threshold (design step 4): a tool is in the head when the scenarios that are one call of it
    /// were seen at least <paramref name="minSeen"/> times between them. Scenarios of several calls count for no
    /// tool, and a tool the prefix does not offer is never baked.
    /// </summary>
    public static DynamicPromotion Promote(DynamicPrefix prefix, IReadOnlyList<DynamicScenarioInfo> scenarios,
        IReadOnlyDictionary<string, JsonArray?>? callsByScenario, long minSeen)
    {
        var offered = prefix.ToolNames.ToHashSet(StringComparer.Ordinal);
        var seen = new Dictionary<string, long>(StringComparer.Ordinal);
        var tools = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var s in scenarios)
        {
            JsonArray? calls = callsByScenario is not null && callsByScenario.TryGetValue(s.Hash, out var c) ? c : null;
            if ((calls is null && s.Tool is { } known ? known : SingleCallTool(s.Label, calls)) is { } tool && offered.Contains(tool))
            {
                seen[tool] = seen.GetValueOrDefault(tool) + s.Seen;
                tools[s.Hash] = tool;
            }
        }
        var baked = seen.Where(p => p.Value >= minSeen).Select(p => p.Key).OrderBy(t => t, StringComparer.Ordinal).ToList();
        var head = tools.Where(p => baked.Contains(p.Value)).Select(p => p.Key).ToHashSet(StringComparer.Ordinal);
        return new DynamicPromotion(baked, seen, head);
    }

    /// <summary>Whether the prefix's active version already bakes exactly these tools (compared by hash: a store that
    /// keeps no text registers hashes only), or carries the whole prefix, which covers any of its tools.</summary>
    public static bool UpToDate(DynamicAdapterEntry? active, IReadOnlyList<string> baked) =>
        active is not null && (BakedTools.Same(active.PrefixHash, active.BakedTools, baked) || BakedTools.IsWhole(active.PrefixHash, active.BakedTools));

    /// <summary>In a store that keeps no text, the candidates of the head a bake needs held: fewer, and it waits
    /// for more (after a restart, or when they have expired).</summary>
    public const int MinHeld = 3;

    // ── 3. select ────────────────────────────────────────────────────────

    /// <summary>
    /// The examples and the held-out cases: candidates not generated with a dynamic adapter, by scenario, the
    /// newest <paramref name="maxPerScenario"/> of each. A scenario with three or more holds out
    /// <c>ceil(holdout × n)</c> of them (at least one, never all), those first in the order of a hash of their
    /// line, so every run over the same candidates holds out the same ones; a smaller scenario goes wholly to
    /// training. Both lists are by scenario, then oldest first.
    /// </summary>
    /// <param name="groupOf">What a candidate is grouped by in place of its scenario (a bake from samples groups by the
    /// baked tool its one call makes, else the tail, so a tool whose calls spread over many argument shapes still holds
    /// cases out).</param>
    public static (List<DynamicCandidate> Train, List<DynamicCandidate> Holdout) Split(IEnumerable<DynamicCandidate> candidates,
        double holdout, int maxPerScenario, Func<DynamicCandidate, string>? groupOf = null)
    {
        var train = new List<DynamicCandidate>();
        var held = new List<DynamicCandidate>();
        foreach (var group in candidates.Where(c => !DynamicPrompts.Adapted(c)).GroupBy(groupOf ?? (c => c.Scenario)).OrderBy(g => g.Key, StringComparer.Ordinal))
        {
            var chosen = group.Select(c => (Candidate: c, Hash: LineHash(c)))
                .OrderByDescending(x => x.Candidate.At).ThenBy(x => x.Hash, StringComparer.Ordinal)
                .Take(Math.Max(0, maxPerScenario)).ToList();
            int k = chosen.Count < 3 ? 0 : Math.Clamp((int)Math.Ceiling(holdout * chosen.Count), 1, chosen.Count - 1);
            var out_ = chosen.OrderBy(x => x.Hash, StringComparer.Ordinal).Take(k).Select(x => x.Hash).ToHashSet(StringComparer.Ordinal);
            foreach (var x in chosen.OrderBy(x => x.Candidate.At).ThenBy(x => x.Hash, StringComparer.Ordinal))
            {
                (out_.Contains(x.Hash) ? held : train).Add(x.Candidate);
            }
        }
        return (train, held);
    }

    /// <summary>
    /// The deepest conversation (assistant turns before the reply) a whole version may serve: the largest depth d such
    /// that every depth from 1 to d has at least <paramref name="minPerDepth"/> training examples and held-out cases
    /// that pass the gate on their own (single calls valid and the same scenario at <paramref name="minPass"/>, the
    /// rest the same scenario at <paramref name="minTail"/>). 0 serves first turns only. With each depth's rates.
    /// </summary>
    public static (int MaxTurns, JsonObject PerDepth) TrainedDepth(IReadOnlyList<int> trainedTurns,
        IReadOnlyList<(int Turns, bool Head, DynamicCallScore Before, DynamicCallScore After)> held, int minPerDepth, double minPass, double minTail)
    {
        var per = new JsonObject();
        int deepest = trainedTurns.Count == 0 ? 0 : trainedTurns.Max();
        int max = 0;
        bool open = true;
        for (int d = 1; d <= deepest; d++)
        {
            int trained = trainedTurns.Count(t => t == d);
            var atD = held.Where(h => h.Turns == d).ToList();
            var headAfter = DynamicRates.Of(atD.Where(h => h.Head).Select(h => h.After).ToList());
            var tailAfter = DynamicRates.Of(atD.Where(h => !h.Head).Select(h => h.After).ToList());
            string? why = trained < minPerDepth ? $"{trained} trained < {minPerDepth}"
                : atD.Count == 0 ? "no held-out case"
                : headAfter.Measured && (headAfter.Valid < minPass || headAfter.SameScenario < minPass) ? "head below the gate"
                : tailAfter.Measured && tailAfter.SameScenario < minTail ? "tail below the gate"
                : null;
            per[d.ToString(System.Globalization.CultureInfo.InvariantCulture)] = new JsonObject
            {
                ["trained"] = trained, ["held"] = atD.Count,
                ["head"] = new JsonObject { ["before"] = DynamicRates.Of(atD.Where(h => h.Head).Select(h => h.Before).ToList()).ToJson(), ["after"] = headAfter.ToJson() },
                ["tail"] = new JsonObject { ["before"] = DynamicRates.Of(atD.Where(h => !h.Head).Select(h => h.Before).ToList()).ToJson(), ["after"] = tailAfter.ToJson() },
                ["passed"] = why is null, ["reason"] = why,
            };
            if (open && why is null)
            {
                max = d;
            }
            else
            {
                open = false;
            }
        }
        return (max, per);
    }

    /// <summary>The assistant turns in a candidate's messages before its reply: 0 for a first turn.</summary>
    public static int Turns(DynamicCandidate candidate) =>
        candidate.Messages.Count(m => m?["role"] is JsonValue r && r.TryGetValue(out string? role) && role == "assistant");

    /// <summary>A candidate's identity for the hold-out order: the SHA-256 of its stored line.</summary>
    public static string LineHash(DynamicCandidate candidate) =>
        Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(candidate.ToJsonLine())));

    // ── 6. verify ────────────────────────────────────────────────────────

    /// <summary>
    /// Keep or roll back: the head's held-out calls must fall in their scenario and be valid at least
    /// <paramref name="minPass"/> of the time after training, and the tail's (every other held-out case) fall in
    /// theirs at least <paramref name="minTail"/>. A tail with no held-out case is not measured and passes; a
    /// head with none fails, since nothing verified the baked calls.
    /// </summary>
    /// <param name="needHead">False for an adapter of the whole prefix when the prefix has no tool: there is no call to
    /// verify, and the tail alone decides.</param>
    public static DynamicGate Gate(DynamicRates head, DynamicRates tail, double minPass, double minTail, bool needHead = true)
    {
        if (!head.Measured && !needHead)
        {
            bool tailPassed = !tail.Measured || tail.SameScenario >= minTail;
            return new DynamicGate(tailPassed, tailPassed ? "passed (no tool to verify)" + (tail.Measured ? "" : ", tail not measured")
                : $"tail same_scenario {Pct(tail.SameScenario)} < {Pct(minTail)}", false, tail.Measured);
        }
        if (!head.Measured)
        {
            return new DynamicGate(false, "no held-out case of a baked tool: nothing verified the baked calls", false, tail.Measured);
        }
        var failed = new List<string>();
        if (head.SameScenario < minPass)
        {
            failed.Add($"head same_scenario {Pct(head.SameScenario)} < {Pct(minPass)}");
        }
        if (head.Valid < minPass)
        {
            failed.Add($"head valid {Pct(head.Valid)} < {Pct(minPass)}");
        }
        if (tail.Measured && tail.SameScenario < minTail)
        {
            failed.Add($"tail same_scenario {Pct(tail.SameScenario)} < {Pct(minTail)}");
        }
        string reason = failed.Count > 0 ? string.Join("; ", failed)
            : "passed" + (tail.Measured ? "" : " (tail not measured)");
        return new DynamicGate(failed.Count == 0, reason, true, tail.Measured);
    }

    /// <summary>How far below the stop bar an exact rate still makes decoding the misses worth it.</summary>
    public const double DecodeWithin = 0.10;

    /// <summary>
    /// The bake's stop check at an evaluation: true when the held-out cases pass the gate with each threshold raised
    /// by <paramref name="margin"/>. Cheap first: the exact cases are scored as they are (an exact case's output is its
    /// recorded completion, no decode), every miss counted as failing; when that alone passes, nothing is decoded.
    /// Otherwise, only when the head's exact rate (and the tail's, where there is one) is within
    /// <see cref="DecodeWithin"/> of the raised bar are the misses decoded (<see cref="LoraStopCheck.Output"/>) and the
    /// real gate computed. The final verification after training is the gate itself, unraised, on the final factors.
    /// </summary>
    /// <param name="head">Per held-out case, in the check's order: whether it is a case of a baked tool.</param>
    /// <param name="score">A case's score from its output tokens.</param>
    public static bool GoodEnough(LoraStopCheck check, IReadOnlyList<bool> head, Func<int, int[], DynamicCallScore> score,
        double minPass, double minTail, double margin, bool needHead = true)
    {
        var cases = check.Cases;
        var heads = Enumerable.Range(0, cases.Count).Where(i => head[i]).ToList();
        var tails = Enumerable.Range(0, cases.Count).Where(i => !head[i]).ToList();
        if (heads.Count == 0 && needHead)
        {
            return false;   // nothing verifies the baked calls: the gate fails whatever is decoded
        }
        double barPass = minPass + margin, barTail = minTail + margin;
        double Exact(List<int> set) => set.Count == 0 ? 1 : (double)set.Count(i => cases[i].Exact) / set.Count;
        double headExact = Exact(heads), tailExact = Exact(tails);
        string rates = $"held-out exact: head {Pct(headExact)} of {heads.Count}" + (tails.Count > 0 ? $", tail {Pct(tailExact)} of {tails.Count}" : "");

        // A miss counted as failing (valid, same_scenario and exact all false) gives the rates' lower bound.
        var failing = new DynamicCallScore(false, false, false, 0);
        DynamicRates Rates(List<int> set, Func<int, DynamicCallScore> of) => DynamicRates.Of(set.Select(of).ToList());
        DynamicCallScore Cheap(int i) => cases[i].Exact ? score(i, cases[i].Output) : failing;
        var cheap = Gate(Rates(heads, Cheap), Rates(tails, Cheap), barPass, barTail, needHead);
        if (cheap.Passed)
        {
            check.Reason = $"{rates}: the exact cases alone pass the gate by {Pct(margin)}";
            return true;
        }
        if (heads.Count > 0 && headExact < barPass - DecodeWithin || tails.Count > 0 && tailExact < barTail - DecodeWithin)
        {
            return false;
        }
        DynamicCallScore Full(int i) => score(i, check.Output(i));
        var full = Gate(Rates(heads, Full), Rates(tails, Full), barPass, barTail, needHead);
        if (full.Passed)
        {
            check.Reason = $"{rates}; the misses decoded: the gate passes by {Pct(margin)}";
        }
        return full.Passed;
    }

    /// <summary>The layers a bake trains by default: the last <paramref name="count"/> that can carry a LoRA.</summary>
    public static List<int> DefaultLayers(ComponentOpPlan plan, int count = 4) =>
        Enumerable.Range(0, plan.Layers.Count).Reverse()
            .Where(l => LoraTrainer.SiteOf(plan, l, out _) is not null)
            .Take(count).OrderBy(l => l).ToList();

    // ── the command ──────────────────────────────────────────────────────

    /// <summary>
    /// Bakes every prefix with something to promote (or the one asked for), offline: the container's weights are
    /// loaded here, so the server must not hold them. Returns 0 when each bake was kept or nothing needed one, 2
    /// when a bake was rolled back.
    /// </summary>
    public static int Bake(DynamicBakeSettings s, TextWriter o)
    {
        if (!Directory.Exists(s.Root))
        {
            throw new CliException($"no dynamic-adapters folder at {s.Root}: give the folder the server prints for the model");
        }
        if (KeepsNoCandidates(s.Root))
        {
            throw new CliException($"{Path.GetFullPath(s.Root)} keeps no candidates on disk: the server held them in memory (--dynamic-candidates memory, " +
                                   "its default). Bake on the server (amql-cli dynamic-adapters bake --server <url> --model <id>), or record with " +
                                   "--dynamic-candidates disk to bake offline");
        }
        if (!Directory.Exists(s.ContainerDir))
        {
            throw new CliException($"no container at {s.ContainerDir}");
        }
        var template = ChatTemplate.Load(s.ContainerDir)
            ?? throw new CliException($"{s.ContainerDir} has no chat template (chat_template.jinja / tokenizer_config.json): the bake renders prompts as the server does");
        string tokenizerDir = s.TokenizerDir ?? s.ContainerDir;
        var tokenizer = File.Exists(Path.Combine(tokenizerDir, "tokenizer.json"))
            ? HfTokenizer.FromTokenizerFile(Path.Combine(tokenizerDir, "tokenizer.json"))
            : throw new CliException($"no tokenizer.json in {tokenizerDir}: pass --tokenizer <dir>");

        using var store = Open(s.Root);
        var prefixes = store.Prefixes();
        if (s.Prefix is not null && !prefixes.Contains(s.Prefix))
        {
            throw new CliException($"no candidates for prefix {s.Prefix} under {s.Root} (prefixes: {(prefixes.Count == 0 ? "none" : string.Join(", ", prefixes))})");
        }
        IReadOnlyList<string> todo = s.Prefix is null ? prefixes : new[] { s.Prefix };
        o.WriteLine($"root:      {store.Root}");
        o.WriteLine($"container: {s.ContainerDir}");
        if (todo.Count == 0)
        {
            o.WriteLine("no prefixes have candidates: nothing to bake");
            return 0;
        }

        using var trainer = new ContainerBakeTrainer(s.ContainerDir, s.Component, s.Device, s.WorkingSet);
        var model = new DynamicBakeModel(template, tokenizer, s.StopTokens, trainer);
        var outcomes = new List<DynamicBakeOutcome>();
        foreach (string hash in todo)
        {
            o.WriteLine();
            outcomes.Add(BakePrefix(s, store, hash, model, o));
        }
        o.WriteLine();
        PrintSummary(outcomes, o);
        if (outcomes.Any(x => x.Kind == "ready"))
        {
            o.WriteLine($"activate a ready version: POST /v1/models/{ModelId(store.Root)}/dynamic-adapters/<prefix>/activate");
        }
        if (outcomes.Any(x => x.Kind == "activated"))
        {
            o.WriteLine($"refresh the server: POST /v1/models/{ModelId(store.Root)}/dynamic-adapters/refresh");
        }
        return outcomes.Any(x => x.Kind == "rejected") ? 2 : 0;
    }

    /// <summary>Whether a store root holds counts but no candidates: a server that kept its candidates in memory wrote it.</summary>
    public static bool KeepsNoCandidates(string root)
    {
        string counts = Path.Combine(root, DynamicAdapterStore.CountsFolder);
        string candidates = Path.Combine(root, DynamicAdapterStore.CandidatesFolder);
        return Directory.Exists(counts) && Directory.EnumerateFiles(counts, "*.json").Any() &&
               !(Directory.Exists(candidates) && Directory.EnumerateFiles(candidates, DynamicAdapterStore.PrefixFile, SearchOption.AllDirectories).Any());
    }

    /// <summary>The bake's closing summary: one line per prefix.</summary>
    public static void PrintSummary(IEnumerable<DynamicBakeOutcome> outcomes, TextWriter o)
    {
        o.WriteLine("summary:");
        foreach (var x in outcomes)
        {
            o.WriteLine($"  {x.Prefix}  {x.Summary}");
        }
    }

    /// <summary>The prefixes of <paramref name="store"/> whose traffic promotes a tool the active version does not
    /// already bake exactly (at <paramref name="minSeen"/>), with the tools they would bake.</summary>
    public static List<(string Prefix, IReadOnlyList<string> Baked)> Promotable(DynamicAdapterStore store, long minSeen)
    {
        var list = new List<(string, IReadOnlyList<string>)>();
        foreach (string hash in store.Prefixes())
        {
            if (store.ReadPrefix(hash) is not { } prefix)
            {
                continue;
            }
            var baked = Promote(prefix, store.Scenarios(hash), null, minSeen).Baked;
            if (baked.Count > 0 && !UpToDate(store.Active(hash), baked))
            {
                list.Add((hash, baked));
            }
        }
        return list;
    }

    /// <summary>The trainer's options for a bake: the settings' own, keeping the adapter as it was at its best
    /// evaluation, and evaluating every <see cref="DynamicBakeSettings.EvalEvery"/> steps, under the target loss as
    /// well as above it (each evaluation reads every held-out case again, and no training example: the gate reads
    /// only held-out cases). The stop check is the caller's (<see cref="GoodEnough"/>, over the cases it holds).</summary>
    public static LoraTrainOptions TrainOptions(DynamicBakeSettings s, IReadOnlyList<int> layers, IReadOnlySet<int>? stopTokens) => new()
    {
        TrainView = 0,
        Layers = layers,
        Rank = s.Rank,
        Alpha = s.Alpha,
        LearningRate = s.LearningRate,
        Steps = s.Steps,
        EvalEvery = s.EvalEvery,
        TargetEvalGap = s.EvalEvery,
        BatchSize = s.BatchSize,
        GradChecks = s.GradChecks,
        Seed = s.Seed,
        KeepBest = true,
        Decode = true,
        ExtraDecodeTokens = s.ExtraDecodeTokens,
        StopTokens = stopTokens,
        LowerCacheDeviceBytes = s.LowerCacheDeviceBytes ?? new LoraTrainOptions().LowerCacheDeviceBytes,
    };

    /// <summary>
    /// Bakes one prefix of <paramref name="store"/> with <paramref name="model"/>: promote, estimate the saving,
    /// select and split, build the examples, train, verify on the held-out cases, and activate the version or roll
    /// it back. Prints as it goes to <paramref name="o"/>. A cancelled bake rejects the version it was training
    /// (the active one stays) and throws <see cref="OperationCanceledException"/>.
    /// </summary>
    /// <param name="sampled">A bake from samples: the prefix, candidates and promotion to use in place of what the
    /// store holds. Null bakes from the store.</param>
    public static DynamicBakeOutcome BakePrefix(DynamicBakeSettings s, DynamicAdapterStore store, string hash, DynamicBakeModel model, TextWriter o,
        DynamicBakeProgress? progress = null, CancellationToken cancel = default, DynamicSampled? sampled = null)
    {
        var seconds = new Dictionary<string, double>(StringComparer.Ordinal);
        var phase = Stopwatch.StartNew();
        void Phase(string name)
        {
            phase.Restart();
            progress?.Phase?.Invoke(name);
        }
        void Took(string name) => seconds[name] = seconds.GetValueOrDefault(name) + phase.Elapsed.TotalSeconds;
        DynamicBakeOutcome Outcome(string kind, string summary) => new(hash, kind, summary) { Seconds = seconds };

        var template = model.Template;
        var tokenizer = model.Tokenizer;
        Phase("select");
        // A store that keeps no text has its log, its outcome and what a job keeps of them name tools by hash, and
        // print no scenario labels: they outlive the text they came from.
        bool redact = store.InMemory;
        string Show(string tool) => tool == BakedTools.WholePrefix ? "the whole prompt" : redact ? BakedTools.Token(hash, tool) : tool;
        string ShowAll(IEnumerable<string> tools) => string.Join(", ", tools.Select(Show));
        var prefix = sampled?.Prefix ?? store.ReadPrefix(hash);
        if (prefix is null)
        {
            if (redact)
            {
                var counts = store.Counts(hash);
                string why = counts is null ? "the prefix has not been seen"
                    : counts.Seen < store.Limits.CollectAfter ? $"the prefix is not collecting yet (seen {counts.Seen} of {store.Limits.CollectAfter} times)"
                    : $"the prefix's text is not held: it expired (not seen for {store.Limits.PrefixIdle.TotalMinutes:0.#} minutes) and comes back with its next request";
                o.WriteLine($"prefix {hash}: nothing to bake: {why}");
                return Outcome("nothing_to_bake", $"nothing to bake: {why}");
            }
            o.WriteLine($"prefix {hash}: no readable prefix.json, skipped");
            return Outcome("skipped", "skipped: no prefix.json");
        }
        var scenarios = store.Scenarios(hash);
        var candidates = sampled?.Candidates.ToList() ?? store.Read(hash).ToList();
        var calls = candidates.GroupBy(c => c.Scenario).ToDictionary(g => g.Key, g => g.Last().Calls, StringComparer.Ordinal);
        long seenTotal = scenarios.Sum(x => x.Seen);
        o.WriteLine(redact
            ? $"prefix {hash}   tools: {prefix.ToolNames.Count}   system: {prefix.System.Length} chars   seen: {seenTotal}   held: {candidates.Count}"
            : $"prefix {hash}   tools: {string.Join(", ", prefix.ToolNames)}   system: {prefix.System.Length} chars   seen: {seenTotal}");

        // 1. promote
        var promotion = sampled?.Promotion ?? Promote(prefix, scenarios, calls, s.MinSeen);
        var shown = redact ? BakedTools.Tokens(hash, promotion.Baked) : promotion.Baked;
        // An adapter of the whole prefix (a bake from samples) carries its system prompt and every tool; with no tool
        // there is no call to verify, and the tail alone decides.
        bool whole = BakedTools.IsWhole(hash, promotion.Baked);
        bool needHead = !(whole && prefix.ToolNames.Count == 0);
        o.WriteLine($"  single calls seen: {(promotion.SeenByTool.Count == 0 ? "none" : string.Join(", ", promotion.SeenByTool.OrderByDescending(p => p.Value).ThenBy(p => p.Key, StringComparer.Ordinal).Select(p => $"{Show(p.Key)} {p.Value}")))}");
        if (promotion.Baked.Count == 0)
        {
            o.WriteLine($"  nothing in the head: no tool's single calls were seen {s.MinSeen} times (--min-seen)");
            Took("select");
            return Outcome("nothing_to_bake", "nothing to bake: no tool in the head");
        }
        o.WriteLine(whole
            ? $"  bakes the whole prompt: the system prompt ({prefix.System.Length} chars) and {prefix.ToolNames.Count} tools"
            : $"  head (seen >= {s.MinSeen}): {ShowAll(promotion.Baked)}");
        var active = store.Active(hash);
        if (UpToDate(active, promotion.Baked) && !s.Force)
        {
            o.WriteLine(BakedTools.IsWhole(hash, active!.BakedTools)
                ? $"  up to date: {active.Version} carries the whole prompt"
                : $"  up to date: {active.Version} already bakes {ShowAll(promotion.Baked)}");
            Took("select");
            return Outcome("up_to_date", $"up to date ({active.Version})") with { Version = active.Version, Baked = shown };
        }
        if (redact && needHead)
        {
            int heldHead = candidates.Count(c => promotion.HeadScenarios.Contains(c.Scenario) && !DynamicPrompts.Adapted(c));
            if (heldHead < MinHeld)
            {
                string why = sampled is not null
                    ? $"not enough sampled replies for the head ({heldHead}, at least {MinHeld})"
                    : $"not enough candidates held ({heldHead} of the head's, at least {MinHeld}): they are held in memory for " +
                      $"{store.Limits.CandidateLifetime.TotalMinutes:0.#} minutes and none survive a restart";
                o.WriteLine($"  nothing to bake: {why}");
                Took("select");
                return Outcome("nothing_to_bake", $"nothing to bake: {why}");
            }
        }

        if (whole && needHead)
        {
            // Every tool leaves the prompt: each must be called in the samples, or nothing would call it.
            var called = candidates.Select(c => SingleCallTool(c.Label, c.Calls)).OfType<string>().GroupBy(t => t).ToDictionary(g => g.Key, g => g.Count(), StringComparer.Ordinal);
            var missing = prefix.ToolNames.Distinct(StringComparer.Ordinal).Where(t => called.GetValueOrDefault(t) < s.MinPerTool).ToList();
            if (missing.Count > 0)
            {
                string why = $"{missing.Count} of the {prefix.ToolNames.Count} tools were called fewer than {s.MinPerTool} times in the samples ({ShowAll(missing.Take(8))}{(missing.Count > 8 ? ", ..." : "")})";
                o.WriteLine($"  nothing to bake: {why}");
                Took("select");
                return Outcome("nothing_to_bake", $"nothing to bake: {why}");
            }
        }

        // 2. estimate the saving
        var prompts = new DynamicPrompts(template, tokenizer, prefix, promotion.Baked);
        int saved;
        try
        {
            saved = prompts.SavedTokensPerRequest();
        }
        catch (ChatTemplateException e)
        {
            o.WriteLine($"  the prefix does not render: {e.Message}");
            Took("select");
            return Outcome("skipped", "skipped: the prefix does not render");
        }
        long savedSeen = (long)saved * seenTotal;
        o.WriteLine($"  saving: {saved} tokens per request, {savedSeen} over the {seenTotal} seen");
        if (saved <= 0)
        {
            o.WriteLine(whole ? "  leaving out the prompt saves nothing: nothing to bake" : "  shrinking the baked tools saves nothing: nothing to bake");
            Took("select");
            return Outcome("nothing_to_bake", "nothing to bake: no saving");
        }

        // 3. select
        var (trainSet, holdSet) = sampled is null
            ? Split(candidates, s.Holdout, s.MaxPerScenario)
            // The sample is already the size it should be: grouped by baked tool (or the tail), none left out.
            : Split(candidates, s.Holdout, int.MaxValue,
                c => (promotion.HeadScenarios.Contains(c.Scenario) && SingleCallTool(c.Label, c.Calls) is { } tool ? "head " + tool : "tail") +
                     (Turns(c) > 0 ? $" turn {Turns(c)}" : ""));
        var byScenario = scenarios.ToDictionary(x => x.Hash, StringComparer.Ordinal);
        o.WriteLine($"  candidates: {candidates.Count} {(sampled is null ? "stored" : "sampled")}, {candidates.Count(DynamicPrompts.Adapted)} adapted (left out); {trainSet.Count} to train on, {holdSet.Count} held out");
        foreach (var g in trainSet.Concat(holdSet).GroupBy(c => c.Scenario).OrderByDescending(g => byScenario.GetValueOrDefault(g.Key)?.Seen ?? 0))
        {
            string group = promotion.HeadScenarios.Contains(g.Key) ? "head" : "tail";
            o.WriteLine($"    {group}  {g.Key}  seen {byScenario.GetValueOrDefault(g.Key)?.Seen ?? 0,5}  train {g.Count(c => !holdSet.Contains(c)),3}  held {g.Count(holdSet.Contains),3}" +
                        (redact ? "" : $"  {byScenario.GetValueOrDefault(g.Key)?.Label ?? g.First().Label}"));
        }
        var planned = new DynamicBakeOutcome(hash, "", "") { Baked = shown, SavedPerRequest = saved, SavedSeen = savedSeen, Seconds = seconds };
        if (s.DryRun)
        {
            o.WriteLine($"  dry run: would train {promotion.Baked.Count} baked tool(s) on {trainSet.Count} examples and verify on {holdSet.Count}");
            Took("select");
            return planned with { Kind = "dry_run", Summary = $"dry run: would bake {ShowAll(promotion.Baked)}" };
        }

        // 4. build
        var skipped = new Dictionary<string, int>(StringComparer.Ordinal);
        var train = new List<LoraExample>();
        var held = new List<(DynamicCandidate Candidate, LoraExample Example, bool Head, bool Opened)>();
        var teachers = new Dictionary<string, int[]>(StringComparer.Ordinal);   // the full prompt, for a solve
        var trainedTurns = new List<int>();   // the depth of each candidate that became an example
        int n = 0;
        foreach (var c in trainSet)
        {
            if (prompts.Example($"t{n++:D4}-{c.Scenario[..8]}", c, s.MaxTokens, out string? why) is { } e)
            {
                train.Add(e);
                trainedTurns.Add(Turns(c));
                if (s.SolveMode is not null)
                {
                    teachers[e.Id] = prompts.Prompt(c.Messages, DynamicPrompts.Thinking(c), DynamicPrompts.VariablesOf(c), shrunk: false);
                }
            }
            else
            {
                skipped[Reason(why)] = skipped.GetValueOrDefault(Reason(why)) + 1;
            }
        }
        n = 0;
        foreach (var c in holdSet)
        {
            if (prompts.Example($"h{n++:D4}-{c.Scenario[..8]}", c, s.MaxTokens, out string? why) is { } e)
            {
                bool opened = template.Dialect.OpensThinking(prompts.Render(c.Messages, DynamicPrompts.Thinking(c), DynamicPrompts.VariablesOf(c)));
                held.Add((c, e, promotion.HeadScenarios.Contains(c.Scenario), opened));
            }
            else
            {
                skipped[Reason(why)] = skipped.GetValueOrDefault(Reason(why)) + 1;
            }
        }
        if (skipped.Count > 0)
        {
            o.WriteLine($"  skipped: {string.Join(", ", skipped.Select(p => $"{p.Value} {p.Key}"))}");
        }
        if (train.Count == 0)
        {
            o.WriteLine("  no candidate makes a training example: nothing to bake");
            Took("select");
            return Outcome("nothing_to_bake", "nothing to bake: no examples");
        }
        planned = planned with { TrainedOn = train.Count, HeldOut = held.Count };
        Took("select");
        cancel.ThrowIfCancellationRequested();

        // 5. train
        Phase("train");
        if (whole)
        {
            s = s with { Rank = s.WholeRank, Alpha = s.WholeAlpha, Steps = s.WholeSteps, LearningRate = s.WholeLearningRate };
        }
        var layers = s.Layers?.ToList() ?? model.Trainer.DefaultLayers(whole ? s.WholeLayers : 4);
        if (layers.Count == 0)
        {
            throw new CliException("no layer of this model can carry a LoRA (a dense FFN's or a shared expert's down-projection)");
        }
        string versionDir = store.NewVersion(hash);
        string version = Path.GetFileName(versionDir);
        o.WriteLine($"  training {version}: layers {string.Join(",", layers)}, rank {s.Rank}, alpha {s.Alpha}, lr {s.LearningRate}, up to {s.Steps} steps, " +
                    model.Trainer.Describe);
        var options = TrainOptions(s, layers, model.StopTokens);
        if (s.SolveMode is { } mode)
        {
            options = options with
            {
                Solve = new LoraSolveOptions
                {
                    Teacher = e => teachers.GetValueOrDefault(e.Id), Mode = mode, Lambda = s.SolveLambda,
                    ReplyWeight = s.SolveReplyWeight, SuffixRows = s.SolveSuffixRows, UnitA = s.SolveUnitA,
                },
            };
            o.WriteLine($"  solve first (experiment): {mode}, lambda {s.SolveLambda}, reply weight {s.SolveReplyWeight}, {(s.SolveSuffixRows ? "request and reply rows" : "reply rows")}");
        }
        if (s.EarlyStop)
        {
            var heads = held.Select(h => h.Head).ToList();
            options = options with
            {
                StopWhen = check => GoodEnough(check, heads,
                    (i, output) => DynamicCalls.Score(Decode(tokenizer, output, model.StopTokens), prefix, held[i].Candidate, template.Dialect, held[i].Opened),
                    s.MinPass, s.MinTail, s.StopMargin, needHead),
            };
        }
        LoraTrainReport report;
        var sw = Stopwatch.StartNew();
        double stepSeconds = 0;
        string logPath = Path.Combine(versionDir, "train.log.jsonl");
        try
        {
            // The training log holds the examples' ids and outputs: a store that keeps no text writes none, and nor does
            // a bake from samples, whose samples are kept nowhere.
            using (var log = redact || sampled is not null ? new StreamWriter(Stream.Null) : new StreamWriter(logPath) { AutoFlush = true })
            {
                report = model.Trainer.Train(train, held.Select(h => h.Example).ToList(), options, Printer(log, o, entry =>
                {
                    if ((string?)entry["kind"] == "step" && entry["seconds"] is JsonValue v && v.TryGetValue(out double x))
                    {
                        stepSeconds += x;
                    }
                    progress?.Entry?.Invoke(entry);
                }), cancel);
            }
            cancel.ThrowIfCancellationRequested();
            TrainedLora.Save(versionDir, report.Layers, model.Trainer.ContainerModel);
        }
        catch (OperationCanceledException)
        {
            store.Reject(hash, version, "cancelled");
            o.WriteLine($"  cancelled {version}{(active is null ? "" : $"; {active.Version} stays active")}");
            throw;
        }
        catch (Exception e)
        {
            store.Reject(hash, version, "training failed: " + e.Message);
            throw;
        }
        double trainerSeconds = sw.Elapsed.TotalSeconds;
        seconds["train"] = seconds.GetValueOrDefault("train") + Math.Min(stepSeconds, trainerSeconds);
        seconds["evaluate"] = seconds.GetValueOrDefault("evaluate") + Math.Max(0, trainerSeconds - stepSeconds);
        o.WriteLine($"  trained in {trainerSeconds:F1}s: {report.StepsRun} steps, loss {report.InitialLoss:F4} -> {report.FinalLoss:F4}");
        o.WriteLine(report.StopReason is { } stopped
            ? $"  stopped at step {report.StepsRun} of up to {s.Steps}: {stopped}"
            : s.EarlyStop ? $"  ran every step: no evaluation passed the gate by {Pct(s.StopMargin)}" : "  ran every step (--no-early-stop)");

        // 6. verify
        Phase("verify");
        var stops = model.StopTokens;
        var scored = held.Select((h, i) =>
        (
            h.Head,
            Before: DynamicCalls.Score(Decode(tokenizer, report.EvalBefore[i].Output, stops), prefix, h.Candidate, template.Dialect, h.Opened),
            After: DynamicCalls.Score(Decode(tokenizer, report.EvalAfter[i].Output, stops), prefix, h.Candidate, template.Dialect, h.Opened)
        )).ToList();
        var head = (Before: DynamicRates.Of(scored.Where(x => x.Head).Select(x => x.Before).ToList()),
                    After: DynamicRates.Of(scored.Where(x => x.Head).Select(x => x.After).ToList()));
        var tail = (Before: DynamicRates.Of(scored.Where(x => !x.Head).Select(x => x.Before).ToList()),
                    After: DynamicRates.Of(scored.Where(x => !x.Head).Select(x => x.After).ToList()));
        o.WriteLine(whole
            ? "  verify (held out; before = no system prompt or tools and no adapter, after = with the adapter):"
            : "  verify (held out; before = shrunk prompt without the adapter, after = with it):");
        o.WriteLine("           n   valid          same_scenario  exact");
        o.WriteLine(RatesLine("head", head.Before, head.After));
        o.WriteLine(RatesLine("tail", tail.Before, tail.After));
        var gate = Gate(head.After, tail.After, s.MinPass, s.MinTail, needHead);
        // The plain replies' text (a bake of the whole prompt): what the call checks cannot see.
        (double Before, double After, int N) text = (1, 1, 0);
        if (whole)
        {
            bool Follows(LoraEvalCase c, LoraExample e) => c.FirstWrong < 0 || c.FirstWrong >= Math.Min(s.TextTokens, e.Completion.Length);
            var plain = held.Select((h, i) => (h, i)).Where(x => x.h.Candidate.Calls is not { Count: > 0 }).Select(x => x.i).ToList();
            if (plain.Count > 0)
            {
                text = ((double)plain.Count(i => Follows(report.EvalBefore[i], held[i].Example)) / plain.Count,
                        (double)plain.Count(i => Follows(report.EvalAfter[i], held[i].Example)) / plain.Count, plain.Count);
                o.WriteLine($"    text  {text.N,3}   first {s.TextTokens} tokens as with the full prompt: {Pct(text.Before)} -> {Pct(text.After)}");
                if (gate.Passed && (text.After < s.MinText || text.After < text.Before))
                {
                    gate = gate with { Passed = false, Reason = $"plain replies follow the full prompt's {Pct(text.After)} (before {Pct(text.Before)}), under {Pct(s.MinText)} or under before" };
                }
            }
            else if (gate.Passed)
            {
                gate = gate with { Passed = false, Reason = "no held-out plain reply: nothing verified what the system prompt does for them" };
            }
        }
        // A version that bakes tools never takes the place of one of the whole prompt that became active while it trained
        // (here or from a peer), unless forced.
        if (!whole && !s.Force && store.Active(hash) is { } now && BakedTools.IsWhole(hash, now.BakedTools))
        {
            gate = gate with { Passed = false, Reason = $"{now.Version}, a version of the whole prompt, became active while it trained" };
        }
        bool forced = !gate.Passed && s.Force;
        o.WriteLine($"  gate: {(gate.Passed ? "passed" : "failed")}: {gate.Reason}{(forced ? s.Activate ? " -- activated anyway (--force)" : " -- kept anyway (--force)" : "")}");
        Took("verify");

        // 7. keep or roll back
        Phase("activate");
        var info = new JsonObject
        {
            ["container_model"] = model.Trainer.ContainerModel,
            ["layers"] = new JsonArray(layers.Select(l => (JsonNode?)l).ToArray()),
            ["rank"] = s.Rank,
            ["steps_run"] = report.StepsRun,
            ["steps_max"] = s.Steps,
            ["stop_reason"] = report.StopReason,
            ["initial_loss"] = Finite(report.InitialLoss),
            ["final_loss"] = Finite(report.FinalLoss),
            ["trained_on"] = train.Count,
            ["held_out"] = held.Count,
            ["saved_tokens_per_request"] = saved,
            ["saved_tokens_seen"] = savedSeen,
            ["head"] = new JsonObject { ["before"] = head.Before.ToJson(), ["after"] = head.After.ToJson() },
            ["tail"] = new JsonObject { ["before"] = tail.Before.ToJson(), ["after"] = tail.After.ToJson() },
            ["gate"] = gate.Reason,
            ["forced"] = forced,
        };
        if (whole)
        {
            info["text"] = new JsonObject { ["n"] = text.N, ["tokens"] = s.TextTokens, ["before"] = text.Before, ["after"] = text.After };
            // The deepest conversation the server may serve with this version: every depth up to it trained on enough
            // examples and passing the gate on its own held-out cases (the pooled rates are mostly first turns).
            var depths = scored.Select((x, i) => (Turns: Turns(held[i].Candidate), x.Head, x.Before, x.After)).ToList();
            var (maxTurns, laterInfo) = TrainedDepth(trainedTurns, depths, s.MinPerDepth, s.MinPass, s.MinTail);
            info["max_turns"] = maxTurns;
            info["later"] = laterInfo;
            o.WriteLine($"  later turns: served up to {maxTurns} assistant turn(s) before the reply");
        }
        if (s.KeepRun)
        {
            File.WriteAllText(Path.Combine(versionDir, "bake.json"), info.ToJsonString(Indented));
        }
        else if (File.Exists(logPath))   // its folder is gone when another version was activated meanwhile
        {
            File.Delete(logPath);
        }
        var trained = planned with
        {
            Version = version,
            StepsRun = report.StepsRun,
            StopReason = report.StopReason,
            InitialLoss = report.InitialLoss,
            FinalLoss = report.FinalLoss,
            Head = head,
            Tail = tail,
            Gate = gate.Reason,
            Forced = forced,
        };
        if ((gate.Passed || s.Force) && !s.Activate)
        {
            store.SaveReady(hash, version, promotion.Baked, info);
            o.WriteLine($"  ready {version}: {(forced ? "kept (forced)" : "verified and kept")}, not served until it is activated: {versionDir}");
            Took("activate");
            return trained with
            {
                Kind = "ready",
                Summary = $"ready {version}{(forced ? " (forced)" : "")}: bakes {ShowAll(promotion.Baked)}, saves {saved} tokens per request once activated",
            };
        }
        if (gate.Passed || s.Force)
        {
            store.Activate(hash, version, promotion.Baked, info);
            o.WriteLine($"  activated {version}: {versionDir}");
            Took("activate");
            return trained with
            {
                Kind = "activated",
                Summary = $"activated {version}{(forced ? " (forced)" : "")}: bakes {ShowAll(promotion.Baked)}, saves {saved} tokens per request",
            };
        }
        if (s.KeepRun)
        {
            string keep = Path.Combine(store.Root, DynamicAdapterStore.RejectedRunsFolder, hash, version);
            Directory.CreateDirectory(keep);
            foreach (string f in Directory.EnumerateFiles(versionDir))
            {
                File.Copy(f, Path.Combine(keep, Path.GetFileName(f)), overwrite: true);
            }
            o.WriteLine($"  the run is kept in {keep}");
        }
        store.Reject(hash, version, gate.Reason);
        o.WriteLine($"  rejected {version}{(active is null ? "" : $"; {active.Version} stays active")}");
        Took("activate");
        return trained with { Kind = "rejected", Summary = $"rejected {version}: {gate.Reason}" };
    }

    /// <summary>A greedy decode as text: up to its first stop token, special tokens kept (the call marks may be some).</summary>
    public static string Decode(HfTokenizer tokenizer, int[] output, IReadOnlySet<int>? stops)
    {
        int end = stops is null ? output.Length : Array.FindIndex(output, stops.Contains);
        return tokenizer.DecodeText(end < 0 ? output : output[..end], skipSpecialTokens: false);
    }

    /// <summary>The model's id in a store root laid out as the server lays it out
    /// (<c>&lt;container&gt;/adapters/models/&lt;model&gt;/dynamic-adapters</c>), else a placeholder.</summary>
    public static string ModelId(string root)
    {
        string full = Path.GetFullPath(root).TrimEnd('/', '\\');
        string? model = Path.GetDirectoryName(full);
        return model is not null && Path.GetFileName(Path.GetDirectoryName(model)) is "models" or ".adapters" ? Path.GetFileName(model) : "<model>";
    }

    private static string Reason(string? why) => why is null ? "skipped" : why.StartsWith("does not render", StringComparison.Ordinal) ? "do not render"
        : why.Contains(" tokens, over ", StringComparison.Ordinal) ? "too long (--max-tokens)" : why;

    private static JsonNode? Finite(double x) => double.IsFinite(x) ? JsonValue.Create(Math.Round(x, 6)) : null;

    private static string Mib(long bytes) => (bytes / 1048576.0).ToString("0.0", CultureInfo.InvariantCulture);

    private static string Pct(double x) => (x * 100).ToString("0", CultureInfo.InvariantCulture) + "%";

    private static string RatesLine(string name, DynamicRates before, DynamicRates after) => after.Measured
        ? $"    {name}  {after.N,3}   {Pct(before.Valid),4} -> {Pct(after.Valid),-5} {Pct(before.SameScenario),4} -> {Pct(after.SameScenario),-5} {Pct(before.Exact),4} -> {Pct(after.Exact)}"
        : $"    {name}    0   not measured";

    /// <summary>The trainer's log: each entry a JSON line in <paramref name="file"/>, steps and evaluations printed,
    /// and each given to <paramref name="each"/>.</summary>
    private static Action<object> Printer(StreamWriter file, TextWriter o, Action<JsonObject>? each = null)
    {
        var json = new JsonSerializerOptions
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals,
        };
        return entry =>
        {
            string line = JsonSerializer.Serialize(entry, json);
            file.WriteLine(line);
            var node = JsonNode.Parse(line)!.AsObject();
            each?.Invoke(node);
            switch ((string?)node["kind"])
            {
                case "step":
                    o.WriteLine($"    step {node["step"],4}  loss {(double)node["loss"]!,9:F5}  |g| {(double)node["gradNorm"]!:F4}  {(double)node["seconds"]!:F2}s");
                    break;
                case "eval":
                    o.WriteLine($"    eval @{node["step"]} {node["set"],-5}: {node["exact"]}/{node["of"]} exact, loss {(double)node["loss"]!:F4}");
                    break;
                case "stop" or "best" or "spike":
                    o.WriteLine($"    {line}");
                    break;
                case "solve":
                    o.WriteLine($"    solve layer {node["layer"]}: removes {(double)node["fullRemoves"]!:P2} of the gap at full rank, {(double)node["rankRemoves"]!:P2} at rank {node["rank"]} " +
                                $"(energy {(double)node["energyAtRank"]!:P2}), lambda {(double)node["lambda"]!:G4}, collect {(double)node["collectSeconds"]!:F1}s, solve {(double)node["solveSeconds"]!:F1}s; " +
                                $"singular [{string.Join(", ", node["singular"]!.AsArray().Take(12).Select(x => ((double)x!).ToString("G3", CultureInfo.InvariantCulture)))}]");
                    break;
                case "solve-teacher" or "solve-done" or "solved":
                    o.WriteLine($"    {line}");
                    break;
                case "lower":
                    o.WriteLine((bool?)node["kept"] == true
                        ? $"    lower layers: kept, passes start at layer {node["layer"]}"
                        : $"    lower layers: not kept (lowest LoRA layer {node["layer"]}): {(string?)node["reason"] ?? "off"}");
                    break;
                case "evaluations" when node["lower"] is JsonObject lower:
                    long bytes = (long?)lower["bytes"] ?? 0, device = (long?)lower["deviceBytes"] ?? 0;
                    o.WriteLine($"    lower layers: {lower["starts"]} passes from layer {lower["layer"]}, {lower["upperPrefixReads"]} prefix re-reads from it; " +
                        $"{lower["rows"]} stretches kept, {Mib(bytes)} MiB ({Mib(device)} on the device, {Mib(bytes - device)} in host memory), {lower["over"]} over the cap");
                    break;
            }
        };
    }

    // ── status ───────────────────────────────────────────────────────────

    /// <summary>The store as it stands: each prefix's tools, system prompt length, active version and scenarios.</summary>
    public static JsonObject StatusJson(DynamicAdapterStore store)
    {
        var prefixes = new JsonArray();
        foreach (string hash in store.Prefixes())
        {
            var prefix = store.ReadPrefix(hash);
            var active = store.Active(hash);
            prefixes.Add(new JsonObject
            {
                ["hash"] = hash,
                ["tools"] = new JsonArray((prefix?.ToolNames ?? []).Select(t => (JsonNode?)t).ToArray()),
                ["system_chars"] = prefix?.System.Length,
                ["active"] = active is null ? null : new JsonObject
                {
                    ["version"] = active.Version,
                    ["dir"] = active.Dir,
                    ["baked_tools"] = new JsonArray(active.BakedTools.Select(t => (JsonNode?)t).ToArray()),
                    ["info"] = active.Info?.DeepClone(),
                },
                ["versions"] = new JsonArray(store.Versions(hash).Select(v => (JsonNode?)new JsonObject
                {
                    ["version"] = v.Version,
                    ["state"] = v.State,
                    ["tools"] = new JsonArray(v.Tools.Select(t => (JsonNode?)t).ToArray()),
                    ["reason"] = v.Reason,
                }).ToArray()),
                ["scenarios"] = new JsonArray(store.Scenarios(hash).Select(x => (JsonNode?)new JsonObject
                {
                    ["hash"] = x.Hash,
                    ["label"] = x.Label,
                    ["seen"] = x.Seen,
                    ["stored"] = x.Stored,
                    ["last_seen"] = x.LastSeen == DateTime.MinValue ? null : x.LastSeen.ToString("o", CultureInfo.InvariantCulture),
                }).ToArray()),
            });
        }
        return new JsonObject
        {
            ["root"] = store.Root,
            ["candidate_bytes"] = store.CandidateBytes,
            ["prefixes"] = prefixes,
        };
    }

    /// <summary>Prints <see cref="StatusJson"/>, as JSON or as text.</summary>
    public static int Status(string root, bool asJson, TextWriter o)
    {
        if (!Directory.Exists(root))
        {
            throw new CliException($"no dynamic-adapters folder at {root}: give the folder the server prints for the model");
        }
        using var store = Open(root);
        var status = StatusJson(store);
        if (asJson)
        {
            o.WriteLine(status.ToJsonString(Indented));
            return 0;
        }
        o.WriteLine($"root: {status["root"]}   candidates: {(long)status["candidate_bytes"]! / 1024.0:F1} KiB");
        var prefixes = status["prefixes"]!.AsArray();
        if (prefixes.Count == 0)
        {
            o.WriteLine("no prefixes have candidates");
        }
        foreach (var p in prefixes)
        {
            o.WriteLine();
            o.WriteLine($"prefix {p!["hash"]}   system: {p["system_chars"]} chars   tools: {string.Join(", ", p["tools"]!.AsArray().Select(t => (string?)t))}");
            if (p["active"] is JsonObject a)
            {
                o.WriteLine($"  active {a["version"]}: bakes {string.Join(", ", a["baked_tools"]!.AsArray().Select(t => (string?)t))}");
                if (a["info"] is JsonObject info)
                {
                    o.WriteLine($"    saves {info["saved_tokens_per_request"]} tokens per request ({info["saved_tokens_seen"]} over those seen); " +
                                $"trained on {info["trained_on"]}, held out {info["held_out"]}, {info["steps_run"]} steps, loss {info["initial_loss"]} -> {info["final_loss"]}");
                    o.WriteLine($"    head after: {Rates(info["head"]?["after"])}   tail after: {Rates(info["tail"]?["after"])}{((bool?)info["forced"] == true ? "   (forced)" : "")}");
                }
            }
            else
            {
                o.WriteLine("  no active version");
            }
            foreach (var v in p["versions"]!.AsArray().Where(v => (string?)v!["state"] == "ready"))
            {
                o.WriteLine($"  ready {v!["version"]}: bakes {string.Join(", ", v["tools"]!.AsArray().Select(t => (string?)t))} (not served until activated)");
            }
            o.WriteLine("    seen  stored  scenario");
            foreach (var x in p["scenarios"]!.AsArray())
            {
                o.WriteLine($"  {(long)x!["seen"]!,6}  {(int)x["stored"]!,6}  {x["hash"]}  {x["label"]}");
            }
        }
        return 0;

        static string Rates(JsonNode? r) => r is null || (int?)r["n"] is null or 0 ? "not measured"
            : $"n {r["n"]}, valid {(double)r["valid"]!:P0}, same_scenario {(double)r["same_scenario"]!:P0}, exact {(double)r["exact"]!:P0}";
    }
}
