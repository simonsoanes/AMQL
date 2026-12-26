using System.Diagnostics;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Entail.Authoring;

// ── entail author: runs ──
//
// A run turns a contract into a qualified program, asking a proposer for one rule or plan per request.
// Everything is written down as it happens, in the run directory:
//
//   manifest.json    immutable: contract digest, limits, mode, proposer, tokenizer and build identity
//   contract.json    the contract as read (canonical form)
//   attempts.jsonl   append-only: every proposal, where it came from, and what the checks said
//   catalogue/       the verified operations, one file each, with their evidence
//   state.json       where the run stands: status, per-target states, who supplied the plan
//   candidate/       program.entail.txt and qualification.json once qualified
//
// A run is resumed by running it again on the same directory: recorded proposals are replayed first, so no
// question is asked twice; a changed contract, limits or mode is refused rather than mixed in.

/// <summary>One question for a proposer: implement a local operation ("rule") or compose the goal ("plan").</summary>
public sealed record AuthorRequest(string Kind, string Target, int Attempt, string Prompt, string? Feedback);

public interface IAuthorProposer
{
    /// <summary>"replay", "chat:&lt;model&gt;", "host:&lt;model&gt;" …: recorded in the manifest and every attempt.</summary>
    string Identity { get; }

    /// <summary>One reply, or null when the proposer has nothing (a replay without a recorded answer).</summary>
    Task<string?> ProposeAsync(AuthorRequest request, CancellationToken cancel);
}

/// <summary>Recorded replies: <c>{"kind":"rule"|"plan","target":…,"expression":…}</c>, used in order per kind and target.</summary>
public sealed class AuthorReplayProposer : IAuthorProposer
{
    private readonly Dictionary<string, Queue<string>> _replies = new(StringComparer.Ordinal);

    public AuthorReplayProposer(IEnumerable<(string Kind, string Target, string Expression)> replies)
    {
        foreach (var (kind, target, expression) in replies)
        {
            if (!_replies.TryGetValue(kind + "/" + target, out var q))
                _replies[kind + "/" + target] = q = new Queue<string>();
            q.Enqueue(expression);
        }
    }

    public string Identity => "replay";

    public static AuthorReplayProposer FromJsonl(string text)
    {
        var list = new List<(string, string, string)>();
        int line = 0;
        foreach (var raw in text.Split('\n'))
        {
            line++;
            if (raw.Trim().Length == 0)
                continue;
            JsonObject o;
            try
            {
                o = JsonNode.Parse(raw) as JsonObject ?? throw new JsonException("not an object");
            }
            catch (JsonException e)
            {
                throw new AuthorException(AuthorFault.InvalidContract, $"responses line {line}: {e.Message}");
            }
            foreach (var (key, _) in o)
                if (key is not ("kind" or "target" or "expression"))
                    throw new AuthorException(AuthorFault.InvalidContract, $"responses line {line}: unknown field '{key}'");
            string kind = (string?)o["kind"] ?? "";
            if (kind is not ("rule" or "plan"))
                throw new AuthorException(AuthorFault.InvalidContract, $"responses line {line}: kind must be 'rule' or 'plan'");
            list.Add((kind, (string?)o["target"] ?? throw new AuthorException(AuthorFault.InvalidContract, $"responses line {line}: no target"),
                (string?)o["expression"] ?? throw new AuthorException(AuthorFault.InvalidContract, $"responses line {line}: no expression")));
        }
        return new AuthorReplayProposer(list);
    }

    public Task<string?> ProposeAsync(AuthorRequest request, CancellationToken cancel) =>
        Task.FromResult(_replies.TryGetValue(request.Kind + "/" + request.Target, out var q) && q.Count > 0 ? q.Dequeue() : null);
}

/// <summary>A model behind an OpenAI-style chat endpoint (an amql-server already running, for example): greedy, one reply each.</summary>
public sealed class AuthorChatProposer(string url, string model, string? key, int maxTokens = 512, int? seed = null) : IAuthorProposer, IDisposable
{
    private readonly HttpClient _http = new() { Timeout = TimeSpan.FromMinutes(10) };

    public string Identity => "chat:" + model;

    public async Task<string?> ProposeAsync(AuthorRequest request, CancellationToken cancel)
    {
        var body = new JsonObject
        {
            ["model"] = model, ["temperature"] = 0, ["max_tokens"] = maxTokens, ["entail_route"] = false,
            ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = request.Prompt }),
        };
        if (seed is { } s)
            body["seed"] = s;
        using var message = new HttpRequestMessage(HttpMethod.Post, url.TrimEnd('/') + "/v1/chat/completions")
        {
            Content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"),
        };
        if (key is { Length: > 0 })
            message.Headers.Authorization = new AuthenticationHeaderValue("Bearer", key);
        HttpResponseMessage response;
        try
        {
            response = await _http.SendAsync(message, cancel);
        }
        catch (HttpRequestException e)
        {
            throw new AuthorException(AuthorFault.Infrastructure, $"{url}: {e.Message}");
        }
        string text = await response.Content.ReadAsStringAsync(cancel);
        if (!response.IsSuccessStatusCode)
            throw new AuthorException(AuthorFault.Infrastructure, $"{url}: {(int)response.StatusCode} {text[..Math.Min(300, text.Length)]}");
        return (string?)JsonNode.Parse(text)?["choices"]?[0]?["message"]?["content"];
    }

    public void Dispose() => _http.Dispose();
}

/// <summary>Any function as a proposer: how a server hands over its own loaded model.</summary>
public sealed class AuthorDelegateProposer(string identity, Func<AuthorRequest, CancellationToken, Task<string?>> propose) : IAuthorProposer
{
    public string Identity => identity;

    public Task<string?> ProposeAsync(AuthorRequest request, CancellationToken cancel) => propose(request, cancel);
}

/// <summary>What a run is asked to do.</summary>
public sealed record AuthorRunOptions
{
    /// <summary>model: the proposer plans; search: only search; model-then-search: search when the model's plans fail.</summary>
    public string Search { get; init; } = "on-failure";
    /// <summary>all: the planner sees every verified operation; typed: only those whose types can reach the goal.</summary>
    public string Catalogue { get; init; } = "all";
    public string? Tokenizer { get; init; }
    public int Seed { get; init; } = 1234;
    public string Build { get; init; } = "";
    /// <summary>Keep prompts and replies in attempts.jsonl (default) or only their digests.</summary>
    public bool KeepText { get; init; } = true;
}

/// <summary>The run's outcome: its status, why, and where things are.</summary>
public sealed record AuthorOutcome(string Status, string? Fault, string Message, JsonObject State)
{
    /// <summary>Process exit codes, one per kind of outcome.</summary>
    public int ExitCode => Status switch
    {
        "qualified" or "exported" => 0,
        "invalid" => 2,
        "unresolved" => 3,
        "exhausted" => 4,
        "cancelled" => 5,
        "failed" => 6,
        _ => 1,
    };
}

public static class AuthorRunner
{
    public const string ManifestFile = "manifest.json";
    public const string ContractFile = "contract.json";
    public const string AttemptsFile = "attempts.jsonl";
    public const string StateFile = "state.json";
    public const string CandidateDir = "candidate";
    public const string ExportFile = "author.json";
    private const int ManifestVersion = 1;
    private static readonly JsonSerializerOptions Indented = new() { WriteIndented = true };

    /// <summary>Runs, or resumes, a run in <paramref name="dir"/>. Never throws for a task outcome: it is in the result.</summary>
    public static async Task<AuthorOutcome> RunAsync(AuthorContract contract, IAuthorProposer proposer, AuthorRunOptions options, string dir,
        Action<string>? log = null, CancellationToken cancel = default)
    {
        log ??= _ => { };
        Directory.CreateDirectory(dir);
        var manifest = new JsonObject
        {
            ["version"] = ManifestVersion, ["kind"] = "entail-author",
            ["run_id"] = Path.GetFileName(Path.GetFullPath(dir).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)),
            ["contract_id"] = contract.Id, ["contract_digest"] = contract.Digest,
            ["proposer"] = proposer.Identity, ["search"] = options.Search, ["catalogue"] = options.Catalogue, ["seed"] = options.Seed,
            ["limits"] = contract.Limits.ToJson(), ["lowering"] = "lowering-1", ["grammar"] = "grammar-1", ["prompts"] = AuthorPrompts.Version,
            ["checkers"] = new JsonArray(new[] { contract.Checker }.Concat(contract.Operations.Select(o => o.Checker)).Select(c => (JsonNode)c.Identity).ToArray()),
            ["tokenizer"] = options.Tokenizer is { } t ? TokenizerIdentity(t) : null,
            ["build"] = options.Build, ["created"] = DateTime.UtcNow.ToString("O"),
        };
        string manifestPath = Path.Combine(dir, ManifestFile);
        var prior = new List<JsonObject>();
        if (File.Exists(manifestPath))
        {
            var old = JsonNode.Parse(File.ReadAllText(manifestPath)) as JsonObject;
            foreach (var key in new[] { "contract_digest", "search", "catalogue", "seed", "limits", "lowering", "grammar", "tokenizer" })
                if (!JsonNode.DeepEquals(old?[key], manifest[key]))
                    return Invalid(dir, $"the run in {dir} was started with a different {key}: start a new run instead of resuming this one");
            prior = ReadAttempts(dir);
            log($"resuming: {prior.Count} recorded attempt(s) are replayed first");
        }
        else
        {
            Replace(manifestPath, manifest.ToJsonString(Indented));
            File.WriteAllText(Path.Combine(dir, ContractFile), JsonNode.Parse(contract.Canonical)!.ToJsonString(Indented));
        }

        var recorded = new Dictionary<string, Queue<JsonObject>>(StringComparer.Ordinal);
        foreach (var a in prior.Where(a => (string?)a["source"] is not "search"))
        {
            string k = (string?)a["kind"] + "/" + (string?)a["target"];
            if (!recorded.TryGetValue(k, out var q))
                recorded[k] = q = new Queue<JsonObject>();
            q.Enqueue(a);
        }
        int seq = prior.Count;
        int calls = 0;
        var watch = Stopwatch.StartNew();
        var state = new JsonObject { ["status"] = "running", ["contract"] = contract.Id, ["operations"] = new JsonObject() };
        SaveState(dir, state);

        // One proposal: a recorded one if the earlier run asked this, else the proposer. Budget and cancellation checked here.
        async Task<(string? Text, string Source)> Ask(AuthorRequest request)
        {
            cancel.ThrowIfCancellationRequested();
            if (watch.Elapsed.TotalSeconds > contract.Limits.WallSeconds)
                throw new AuthorException(AuthorFault.BudgetExhausted, $"the run took longer than {contract.Limits.WallSeconds} s");
            if (recorded.TryGetValue(request.Kind + "/" + request.Target, out var q) && q.Count > 0)
            {
                var a = q.Dequeue();
                return ((string?)a["reply"], "recorded:" + (string?)a["source"]);
            }
            if (++calls > contract.Limits.ModelCalls)
                throw new AuthorException(AuthorFault.BudgetExhausted, $"more than {contract.Limits.ModelCalls} model calls");
            string? reply;
            try
            {
                reply = await proposer.ProposeAsync(request, cancel);
            }
            catch (AuthorException)
            {
                throw;
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch (Exception e)
            {
                throw new AuthorException(AuthorFault.Infrastructure, $"{proposer.Identity}: {e.Message}");
            }
            return (reply, proposer.Identity);
        }

        void Record(AuthorRequest request, string source, string? reply, string? expression, AuthorCheck check, string outcome)
        {
            var a = new JsonObject
            {
                ["seq"] = ++seq, ["time"] = DateTime.UtcNow.ToString("O"), ["kind"] = request.Kind, ["target"] = request.Target,
                ["attempt"] = request.Attempt, ["source"] = source.StartsWith("recorded:", StringComparison.Ordinal) ? source["recorded:".Length..] : source,
                ["replayed"] = source.StartsWith("recorded:", StringComparison.Ordinal),
                ["reply"] = options.KeepText ? reply : null, ["reply_digest"] = reply is null ? null : AuthorDigest.Of(reply),
                ["prompt_digest"] = AuthorDigest.Of(request.Prompt), ["expression"] = expression, ["outcome"] = outcome, ["check"] = check.ToJson(),
            };
            if (options.KeepText)
                a["prompt"] = request.Prompt;
            File.AppendAllText(Path.Combine(dir, AttemptsFile), a.ToJsonString() + "\n");
        }

        try
        {
            // ── 1. operations ──
            var catalogue = new Dictionary<string, AuthorVerified>(StringComparer.Ordinal);
            var opStates = (JsonObject)state["operations"]!;
            foreach (var op in contract.Operations)
            {
                string? feedback = null;
                var asked = new HashSet<string>(StringComparer.Ordinal);
                AuthorVerified? verified = null;
                for (int attempt = 0; attempt <= contract.Limits.Repairs && verified is null; attempt++)
                {
                    var request = new AuthorRequest("rule", op.Id, attempt, AuthorPrompts.Rule(op, feedback), feedback);
                    var (reply, source) = await Ask(request);
                    if (reply is null)
                    {
                        Record(request, source, null, null, AuthorCheck.Fail(AuthorFault.ModelError, "no reply"), "rejected");
                        break;
                    }
                    string expression = AuthorPrompts.Clean(reply);
                    var (check, v) = AuthorEngine.VerifyOperation(contract, op, expression);
                    string canonical = v?.Root.Key ?? expression;
                    bool repeated = !asked.Add(canonical);
                    Record(request, source, reply, expression, check, v is null ? (repeated ? "repeated" : "rejected") : "verified");
                    if (v is not null)
                        verified = v;
                    else if (repeated)
                        break;
                    else
                        feedback = AuthorPrompts.Feedback(check);
                }
                if (verified is not null)
                {
                    catalogue[op.Id] = verified;
                    Directory.CreateDirectory(Path.Combine(dir, "catalogue"));
                    File.WriteAllText(Path.Combine(dir, "catalogue", op.Id + ".json"), verified.ToJson().ToJsonString(Indented));
                    opStates[op.Id] = "verified";
                    log($"operation {op.Id}: verified ({verified.Text})");
                }
                else
                {
                    opStates[op.Id] = "rejected";
                    log($"operation {op.Id}: not verified; it stays out of the catalogue");
                }
                SaveState(dir, state);
            }

            // ── 2. the plan ──
            AuthorComposed? best = null, first = null, last = null;
            string? planSource = null, planText = null;
            if (options.Search is "off" or "on-failure" or "model")
            {
                var offered = Offered(contract, catalogue, options.Catalogue);
                string? feedback = null;
                var asked = new HashSet<string>(StringComparer.Ordinal);
                for (int attempt = 0; attempt <= contract.Limits.Repairs; attempt++)
                {
                    var request = new AuthorRequest("plan", contract.Id, attempt, AuthorPrompts.Plan(contract, offered, feedback), feedback);
                    var (reply, source) = await Ask(request);
                    if (reply is null)
                    {
                        Record(request, source, null, null, AuthorCheck.Fail(AuthorFault.ModelError, "no reply"), "rejected");
                        break;
                    }
                    string expression = AuthorPrompts.Clean(reply);
                    var composed = AuthorEngine.Compose(contract, offered, expression);
                    string canonical = composed.Plan?.Key ?? expression;
                    bool repeated = !asked.Add(canonical);
                    Record(request, source, reply, expression, composed.Check, composed.Check.Passed ? "composed" : repeated ? "repeated" : "rejected");
                    first ??= composed;
                    last = composed;
                    if (best is null || Better(composed.Check, best.Check))
                        best = composed;
                    if (composed.Check.Passed)
                    {
                        planSource = source.StartsWith("recorded:", StringComparison.Ordinal) ? source["recorded:".Length..] : source;
                        planText = expression;
                        break;
                    }
                    if (repeated)
                        break;
                    feedback = AuthorPrompts.Feedback(composed.Check);
                }
            }
            state["plan_first"] = first?.Check.ToJson();
            state["plan_last"] = last?.Check.ToJson();
            if (planText is null && options.Search is "on-failure" or "only")
            {
                log("search: over the verified catalogue");
                var found = AuthorEngine.Search(contract, catalogue, cancel);
                state["search"] = found.ToJson();
                if (found.Plan is { } text)
                {
                    var composed = AuthorEngine.Compose(contract, catalogue, text);
                    var request = new AuthorRequest("plan", contract.Id, 0, "(search)", null);
                    Record(request, "search", text, text, composed.Check, composed.Check.Passed ? "composed" : "rejected");
                    if (!composed.Check.Passed)
                        throw new AuthorException(AuthorFault.CompilerDivergence, "search selected a plan that composition rejects: " + composed.Check.Diagnostic);
                    best = composed;
                    planSource = "search";
                    planText = text;
                }
                log($"search: {found.Status} after {found.Tried} candidate(s){(found.Plan is { } p ? ": " + p : "")}");
            }
            state["plan_source"] = planSource;
            state["plan"] = planText;
            if (planText is null || best?.Inlined is null || !best.Check.Passed)
            {
                bool exhausted = state["search"]?["status"]?.GetValue<string>() is "exhausted" or "timeout";
                string why = catalogue.Count < contract.Operations.Count
                    ? $"{contract.Operations.Count - catalogue.Count} operation(s) were not verified; no plan passed the goal"
                    : "no plan passed the goal" + (exhausted ? " within the search's bounds" : "");
                return Finish(dir, state, exhausted ? "exhausted" : "unresolved", best?.Check.Fault?.ToString(), why);
            }

            // ── 3. qualification ──
            log("qualifying: reference, typed evaluator, interpreter" + (options.Tokenizer is null ? "" : ", reopened adapter on the partner's tokens"));
            var q = AuthorEngine.Qualify(contract, best.Inlined, options.Tokenizer, cancel);
            Directory.CreateDirectory(Path.Combine(dir, CandidateDir));
            File.WriteAllText(Path.Combine(dir, CandidateDir, "program.entail.txt"), q.Source);
            File.WriteAllText(Path.Combine(dir, CandidateDir, "qualification.json"), q.ToJson().ToJsonString(Indented));
            state["qualification"] = q.ToJson();
            state["decisions"] = Decisions(contract, catalogue, prior, planSource);
            return q.Passed
                ? Finish(dir, state, "qualified", null, $"{q.Tuples} tuples, {q.Negatives} malformed frames" +
                    (options.Tokenizer is null ? " (interpreter only; give a tokenizer to qualify the adapter)" : $", {q.AdapterTuples} through the reopened adapter"))
                : Finish(dir, state, "failed", nameof(AuthorFault.QualificationFailed), $"qualification found {q.Mismatches.Count} mismatch(es): {q.Mismatches[0]}");
        }
        catch (OperationCanceledException)
        {
            return Finish(dir, state, "cancelled", nameof(AuthorFault.Cancelled), "cancelled; run again on the same directory to resume");
        }
        catch (AuthorException e)
        {
            string status = e.Fault switch
            {
                AuthorFault.BudgetExhausted => "exhausted",
                AuthorFault.Cancelled => "cancelled",
                AuthorFault.InvalidContract => "invalid",
                _ => "failed",
            };
            return Finish(dir, state, status, e.Fault.ToString(), e.Message);
        }
    }

    private static bool Better(AuthorCheck a, AuthorCheck b) =>
        a.Passed && !b.Passed || (a.Tuples > 0 && b.Tuples > 0 && a.Errors < b.Errors) || (b.Tuples == 0 && a.Tuples > 0);

    /// <summary>The operations a planner is shown: all verified ones, or only those whose types can reach the goal's.</summary>
    public static IReadOnlyDictionary<string, AuthorVerified> Offered(AuthorContract contract, IReadOnlyDictionary<string, AuthorVerified> catalogue, string mode)
    {
        if (mode != "typed")
            return catalogue;
        static bool Num(AuthorType t) => t != AuthorType.Bool;
        var have = new HashSet<bool>(contract.InputTypes.Select(Num));
        var ops = catalogue.Values.ToList();
        for (bool changed = true; changed;)
        {
            changed = false;
            foreach (var v in ops.Where(v => v.Operation.Inputs.All(t => have.Contains(Num(t)))))
                changed |= have.Add(Num(v.Operation.Output));
        }
        var usable = ops.Where(v => v.Operation.Inputs.All(t => have.Contains(Num(t)))).ToList();
        var need = new HashSet<bool> { Num(contract.Output) };
        for (bool changed = true; changed;)
        {
            changed = false;
            foreach (var v in usable.Where(v => need.Contains(Num(v.Operation.Output))))
                foreach (var t in v.Operation.Inputs)
                    changed |= need.Add(Num(t));
        }
        return usable.Where(v => need.Contains(Num(v.Operation.Output))).ToDictionary(v => v.Operation.Id, StringComparer.Ordinal);
    }

    /// <summary>Who decided what: the contract's author, the model, a recording, or search. What is not verified is listed too.</summary>
    private static JsonObject Decisions(AuthorContract contract, IReadOnlyDictionary<string, AuthorVerified> catalogue, List<JsonObject> prior, string? planSource) => new()
    {
        ["contract_and_checkers"] = "supplied by the contract's author (not by any model)",
        ["operation_signatures"] = "supplied by the contract's author",
        ["operation_implementations"] = new JsonArray(catalogue.Values.Select(v => (JsonNode)$"{v.Operation.Id}: {v.Text}").ToArray()),
        ["plan"] = planSource,
        ["not_verified"] = "routing and natural-language use: the program reads only its frame; nothing here shows a model will call it",
    };

    public static List<JsonObject> ReadAttempts(string dir)
    {
        string path = Path.Combine(dir, AttemptsFile);
        if (!File.Exists(path))
            return [];
        var list = new List<JsonObject>();
        foreach (var line in ReadShared(path).Split('\n'))
        {
            if (line.Trim().Length == 0)
                continue;
            try
            {
                if (JsonNode.Parse(line) is JsonObject o)
                    list.Add(o);
            }
            catch (JsonException)
            {
                // A line cut short by an interrupted write is dropped, and everything after it: replay stops at the tear.
                break;
            }
        }
        return list;
    }

    private static AuthorOutcome Invalid(string dir, string message) =>
        new("invalid", nameof(AuthorFault.InvalidContract), message, new JsonObject { ["status"] = "invalid", ["message"] = message });

    private static AuthorOutcome Finish(string dir, JsonObject state, string status, string? fault, string message)
    {
        state["status"] = status;
        state["fault"] = fault;
        state["message"] = message;
        state["finished"] = DateTime.UtcNow.ToString("O");
        SaveState(dir, state);
        return new AuthorOutcome(status, fault, message, state);
    }

    private static void SaveState(string dir, JsonObject state) => Replace(Path.Combine(dir, StateFile), state.ToJsonString(Indented));

    // A run's files are looked at while it goes on (GET /amql/author-runs). Windows can refuse to replace a file that is
    // open, or to open one that is being replaced, for a moment: that must end neither the run nor the look.
    private static void Replace(string path, string text)
    {
        string temp = path + ".tmp";
        File.WriteAllText(temp, text);
        Patiently(() =>
        {
            File.Move(temp, path, overwrite: true);
            return true;
        });
    }

    /// <summary>A file of a run that may be going on, without standing in the run's way.</summary>
    public static string ReadShared(string path) => Patiently(() =>
    {
        using var reader = new StreamReader(new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete));
        return reader.ReadToEnd();
    });

    private static T Patiently<T>(Func<T> act)
    {
        for (int attempt = 1; ; attempt++)
        {
            try
            {
                return act();
            }
            catch (Exception e) when ((e is IOException or UnauthorizedAccessException) && e is not FileNotFoundException && attempt < 20)
            {
                Thread.Sleep(Math.Min(5 * attempt, 50));
            }
        }
    }

    public static string TokenizerIdentity(string tokenizerDir) => "tokenizer.json:" + AuthorDigest.OfFile(Path.Combine(tokenizerDir, "tokenizer.json"));

    /// <summary>
    /// Re-checks a run from its files alone: the contract against its digest, each catalogue implementation against its
    /// checker, the plan against the goal, and a fresh qualification. Nothing saved is trusted without being re-derived.
    /// </summary>
    public static (AuthorContract Contract, AuthorComposed Composed, AuthorQualification Qualification, Dictionary<string, AuthorVerified> Catalogue)
        Reverify(string dir, string? tokenizer, CancellationToken cancel = default)
    {
        var manifest = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, ManifestFile)))!.AsObject();
        var contract = AuthorContract.Parse(File.ReadAllText(Path.Combine(dir, ContractFile)));
        if (contract.Digest != (string?)manifest["contract_digest"])
            throw new AuthorException(AuthorFault.Tampered, "contract.json does not match the digest in the manifest");
        var state = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, StateFile)))!.AsObject();
        if ((string?)state["status"] is not ("qualified" or "exported"))
            throw new AuthorException(AuthorFault.QualificationFailed, $"the run is {(string?)state["status"]}, not qualified");
        if (tokenizer is not null && manifest["tokenizer"] is { } recordedTokenizer && (string?)recordedTokenizer != TokenizerIdentity(tokenizer))
            throw new AuthorException(AuthorFault.Tampered, "this tokenizer is not the one the run was qualified with: run again with it");
        var catalogue = new Dictionary<string, AuthorVerified>(StringComparer.Ordinal);
        foreach (var op in contract.Operations)
        {
            string path = Path.Combine(dir, "catalogue", op.Id + ".json");
            if (!File.Exists(path))
                continue;
            var saved = JsonNode.Parse(File.ReadAllText(path))!.AsObject();
            var (check, v) = AuthorEngine.VerifyOperation(contract, op, (string?)saved["expression"] ?? "");
            if (v is null || v.Digest != (string?)saved["digest"])
                throw new AuthorException(AuthorFault.Tampered, $"catalogue/{op.Id}.json no longer verifies: {check.Diagnostic ?? "its digest changed"}");
            catalogue[op.Id] = v;
        }
        string plan = (string?)state["plan"] ?? throw new AuthorException(AuthorFault.Tampered, "state.json has no plan");
        var composed = AuthorEngine.Compose(contract, catalogue, plan);
        if (!composed.Check.Passed || composed.Inlined is null)
            throw new AuthorException(AuthorFault.Tampered, "the recorded plan no longer composes: " + composed.Check.Diagnostic);
        var q = AuthorEngine.Qualify(contract, composed.Inlined, tokenizer, cancel);
        return (contract, composed, q, catalogue);
    }

    /// <summary>
    /// Exports a qualified run to a new directory, atomically: everything is re-verified, written to a temporary sibling,
    /// and moved into place. Refuses a destination that exists. Touches no adapter registry and loads nothing.
    /// </summary>
    public static JsonObject Export(string dir, string outDir, string? tokenizer, CancellationToken cancel = default)
    {
        outDir = Path.GetFullPath(outDir);
        if (Directory.Exists(outDir) || File.Exists(outDir))
            throw new AuthorException(AuthorFault.InvalidContract, $"{outDir} exists: export writes only to a new destination");
        var (contract, composed, q, catalogue) = Reverify(dir, tokenizer, cancel);
        if (!q.Passed)
            throw new AuthorException(AuthorFault.QualificationFailed, $"fresh qualification failed: {q.Mismatches[0]}");
        var state = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, StateFile)))!.AsObject();
        string parent = Path.GetDirectoryName(outDir)!;
        Directory.CreateDirectory(parent);
        string temp = Path.Combine(parent, "." + Path.GetFileName(outDir) + ".tmp-" + Guid.NewGuid().ToString("N")[..8]);
        try
        {
            if (tokenizer is not null)
                EntailSparseAdapter.Write(q.Source, tokenizer, temp);
            else
            {
                Directory.CreateDirectory(temp);
                File.WriteAllText(Path.Combine(temp, "program.entail.txt"), q.Source);
            }
            File.WriteAllText(Path.Combine(temp, ContractFile), JsonNode.Parse(contract.Canonical)!.ToJsonString(Indented));
            var export = new JsonObject
            {
                ["version"] = 1, ["kind"] = "entail-author-export", ["program"] = q.Program, ["contract_id"] = contract.Id,
                ["contract_digest"] = contract.Digest, ["source_digest"] = AuthorDigest.Of(q.Source),
                ["frame"] = new JsonObject { ["open"] = contract.Frame.Open, ["separator"] = contract.Frame.Separator, ["close"] = contract.Frame.Close },
                ["plan"] = (string?)state["plan"], ["plan_source"] = (string?)state["plan_source"],
                ["operations"] = new JsonArray(catalogue.Values.Select(v => (JsonNode)v.ToJson()).ToArray()),
                ["qualification"] = q.ToJson(), ["tokenizer"] = tokenizer is null ? null : TokenizerIdentity(tokenizer),
                ["adapter"] = tokenizer is not null,
                ["run"] = Path.GetFullPath(dir), ["exported"] = DateTime.UtcNow.ToString("O"),
                // No natural-language interface is authored: the program reads a structured frame only.
                ["training_handoff"] = new JsonObject
                {
                    ["status"] = "structured-only",
                    ["missing"] = new JsonArray("description", "query.phrases", "events[].phrases", "domains"),
                    ["note"] = "self-train needs a program.interface.json written and checked by a person; none was fabricated",
                },
                ["active"] = false,
            };
            File.WriteAllText(Path.Combine(temp, ExportFile), export.ToJsonString(Indented));
            Directory.Move(temp, outDir);
            state["status"] = "exported";
            state["exported_to"] = outDir;
            SaveState(dir, state);
            return export;
        }
        catch
        {
            if (Directory.Exists(temp))
                Directory.Delete(temp, recursive: true);
            throw;
        }
    }
}

/// <summary>The prompts a proposer sees. Versioned: a change here is recorded in every new run's manifest.</summary>
public static class AuthorPrompts
{
    public const string Version = "prompts-2";

    private const string Syntax =
        "Use only: and, or, not (written between or before operands, as in \"x and not y\", never and(x, y)), true, false, whole numbers, + and -, <=, <, >=, >, ==, !=, min(x, y, ...), max(x, y, ...), abs(x), " +
        "if(condition, x, y) and parentheses.";

    public static string Rule(AuthorOperation op, string? feedback)
    {
        var names = op.Inputs.Select((t, i) => $"{(char)('a' + i)} is {(t == AuthorType.Bool ? "a Boolean (false or true)" : "a digit from 0 to 9")}");
        var sb = new StringBuilder();
        sb.Append("Write one expression for this operation.\n");
        sb.Append(op.Description).Append('\n');
        sb.Append("Inputs: ").Append(string.Join("; ", names)).Append(".\n");
        sb.Append("Result: ").Append(op.Output == AuthorType.Bool ? "a Boolean" : "a digit from 0 to 9").Append(".\n");
        sb.Append(Syntax).Append('\n');
        if (feedback is not null)
            sb.Append("Your previous expression was wrong: ").Append(feedback).Append('\n');
        sb.Append("Reply with the expression alone, on one line, with no explanation.");
        return sb.ToString();
    }

    public static string Plan(AuthorContract contract, IReadOnlyDictionary<string, AuthorVerified> catalogue, string? feedback)
    {
        var sb = new StringBuilder();
        sb.Append("Compose the goal from the verified operations below.\n");
        sb.Append("Goal: ").Append(contract.Goal).Append('\n');
        sb.Append("Inputs: ").Append(string.Join("; ", contract.Inputs.Select((x, i) =>
            $"{(char)('a' + i)} = {x.Name} ({(x.Type == AuthorType.Bool ? "Boolean" : "digit 0-9")})"))).Append(".\n");
        sb.Append("Result: ").Append(contract.Output == AuthorType.Bool ? "a Boolean" : "a digit from 0 to 9").Append(".\n");
        sb.Append("Operations (positional arguments):\n");
        foreach (var v in catalogue.Values.OrderBy(v => v.Operation.Id, StringComparer.Ordinal))
            sb.Append("  ").Append(v.Operation.Id).Append('(')
              .Append(string.Join(", ", v.Operation.Inputs.Select((t, i) => $"{(char)('a' + i)}: {(t == AuthorType.Bool ? "Boolean" : "digit")}")))
              .Append(") -> ").Append(v.Operation.Output == AuthorType.Bool ? "Boolean" : "digit").Append(": ").Append(v.Operation.Description).Append('\n');
        sb.Append("Write one expression calling these operations on the inputs, for example ")
          .Append(catalogue.Count > 0 ? catalogue.Keys.First() + "(a, b)" : "f(a, b)").Append(". ").Append(Syntax).Append('\n');
        if (feedback is not null)
            sb.Append("Your previous plan was wrong: ").Append(feedback).Append('\n');
        sb.Append("Reply with the expression alone, on one line, with no explanation.");
        return sb.ToString();
    }

    /// <summary>The smallest useful diagnostic: what failed, and one development example.</summary>
    public static string Feedback(AuthorCheck check)
    {
        string text = check.Diagnostic ?? "it did not pass";
        if (check.Witness is { } w)
            text += $" For inputs ({string.Join(", ", w.Input)}) the result should be {w.Expected}" + (w.Actual is { } a ? $", not {a}." : ".");
        return text;
    }

    private static readonly Regex Think = new(@"<think>.*?</think>", RegexOptions.Singleline | RegexOptions.Compiled);

    /// <summary>The expression in a reply: reasoning, code fences, quotes and a leading label removed; the first line left.</summary>
    public static string Clean(string reply)
    {
        string s = Think.Replace(reply, "");
        int open = s.IndexOf("</think>", StringComparison.Ordinal);
        if (open >= 0)
            s = s[(open + "</think>".Length)..];
        s = Regex.Replace(s, @"```[a-zA-Z]*", "");
        var line = s.Split('\n').Select(l => l.Trim()).FirstOrDefault(l => l.Length > 0) ?? "";
        line = Regex.Replace(line, @"^(expression|answer|plan|result)\s*:\s*", "", RegexOptions.IgnoreCase);
        return line.Trim('`', '"', '\'', ' ', '.');
    }
}
