using System.Diagnostics;
using System.Text.Json.Nodes;
using Amql.Hf;

namespace Amql.Entail.Authoring;

// ── entail author: verification, composition, search and qualification ──
//
// Trust boundary: the reference tables come from the contract (or a built-in checker) and nothing a model
// writes can reach them. A model's rule is checked on every tuple of its operation's own domain, its
// generated program is run in the interpreter on the same tuples, and only then is it in the catalogue.
// A plan is checked node by node (arguments inside each operation's domain) and then as a whole against
// the goal's table: locally valid operations wired wrongly are a composition failure with a witness.

/// <summary>A counterexample: the input tuple, what the reference says and what the candidate gave.</summary>
public sealed record AuthorWitness(IReadOnlyList<int> Input, int Expected, int? Actual)
{
    public JsonObject ToJson() => new()
    {
        ["input"] = new JsonArray(Input.Select(x => (JsonNode)x).ToArray()), ["expected"] = Expected,
        ["actual"] = Actual is { } a ? a : null,
    };
}

/// <summary>An operation whose implementation passed its checker on every local tuple, as interpreted and as compiled.</summary>
public sealed record AuthorVerified(AuthorOperation Operation, string Text, AuthorNode Root, string Digest, int Tuples)
{
    public JsonObject ToJson() => new()
    {
        ["id"] = Operation.Id, ["expression"] = Text, ["canonical"] = Root.Key, ["digest"] = Digest, ["tuples"] = Tuples,
        ["checker"] = Operation.Checker.Identity,
    };
}

public sealed record AuthorCheck(bool Passed, AuthorFault? Fault, string? Diagnostic, AuthorWitness? Witness, int Tuples, int Errors)
{
    public static AuthorCheck Fail(AuthorFault fault, string diagnostic, AuthorWitness? witness = null, int tuples = 0, int errors = 0) =>
        new(false, fault, diagnostic, witness, tuples, errors);

    public JsonObject ToJson() => new()
    {
        ["passed"] = Passed, ["fault"] = Fault?.ToString(), ["diagnostic"] = Diagnostic, ["witness"] = Witness?.ToJson(),
        ["tuples"] = Tuples, ["errors"] = Errors,
    };
}

public sealed record AuthorComposed(AuthorCheck Check, AuthorNode? Plan, AuthorNode? Inlined, IReadOnlyList<string> Calls);

public sealed record AuthorSearchResult(string Status, string? Plan, int Tried, int Pruned, int Distinct, double Seconds)
{
    public JsonObject ToJson() => new()
    {
        ["status"] = Status, ["plan"] = Plan, ["tried"] = Tried, ["pruned"] = Pruned, ["distinct"] = Distinct, ["seconds"] = Math.Round(Seconds, 3),
    };
}

public sealed record AuthorQualification(bool Passed, int Tuples, int Negatives, int AdapterTuples, IReadOnlyList<string> Mismatches, string Program, string Source)
{
    public JsonObject ToJson() => new()
    {
        ["passed"] = Passed, ["tuples"] = Tuples, ["negatives"] = Negatives, ["adapter_tuples"] = AdapterTuples,
        ["mismatches"] = new JsonArray(Mismatches.Take(20).Select(m => (JsonNode)m).ToArray()), ["mismatch_count"] = Mismatches.Count,
        ["program"] = Program, ["source_digest"] = AuthorDigest.Of(Source),
    };
}

public static class AuthorEngine
{
    /// <summary>Checks a proposed implementation of a local operation: types, every local tuple, then the compiled program.</summary>
    public static (AuthorCheck Check, AuthorVerified? Verified) VerifyOperation(AuthorContract contract, AuthorOperation op, string text)
    {
        AuthorParsed parsed;
        try
        {
            parsed = AuthorParser.Parse(text, AuthorScope.Local(op.Inputs), op.Output, contract.Limits);
        }
        catch (AuthorException e)
        {
            return (AuthorCheck.Fail(e.Fault, e.Message), null);
        }
        var table = AuthorCheckers.Table(op.Checker, op.Inputs, op.Output);
        var check = Compare(parsed.Root, op.Inputs, op.Output, table, contract.Limits.IntermediateBound, null);
        if (!check.Passed)
            return (check, null);
        // The emitted program and its runtime must agree with the reference too, before anything depends on it.
        try
        {
            string source = AuthorLowering.Source("author_op_" + op.Id.ToLowerInvariant(), op.Inputs, op.Output, parsed.Root, contract.Frame, contract.Limits.MaxProgramChars);
            var program = EntailCompiler.Compile(source);
            int i = 0;
            foreach (var xs in AuthorDomain.Tuples(op.Inputs))
            {
                string got = EntailInterpreter.Answer(program, contract.Frame.Write(xs).Select(c => c.ToString()), 2);
                if (got != table[i].ToString(System.Globalization.CultureInfo.InvariantCulture))
                    return (AuthorCheck.Fail(AuthorFault.CompilerDivergence, $"the compiled program says '{got}' on ({string.Join(",", xs)})",
                        new AuthorWitness(xs, table[i], int.TryParse(got, out var g) ? g : null), check.Tuples, 1), null);
                i++;
            }
        }
        catch (EntailException e)
        {
            return (AuthorCheck.Fail(AuthorFault.CompilerDivergence, "the generated program does not compile: " + e.Message), null);
        }
        string digest = AuthorDigest.Of($"{op.Id}|{string.Join(",", op.Inputs)}|{op.Output}|{op.Checker.Identity}|{parsed.Root.Key}|lowering-1");
        return (check, new AuthorVerified(op, text, parsed.Root, digest, check.Tuples));
    }

    /// <summary>A tree against a reference table over a domain: the number of errors and the first witness.</summary>
    public static AuthorCheck Compare(AuthorNode root, IReadOnlyList<AuthorType> inputs, AuthorType output, IReadOnlyList<int> table, int bound,
        IReadOnlyDictionary<string, (AuthorOperation Op, IReadOnlyList<int> Table)>? tables)
    {
        int i = 0, errors = 0;
        AuthorWitness? first = null;
        foreach (var xs in AuthorDomain.Tuples(inputs))
        {
            int actual;
            try
            {
                actual = AuthorEval.Run(root, xs, bound, tables);
            }
            catch (AuthorException e)
            {
                return AuthorCheck.Fail(e.Fault, e.Message, new AuthorWitness(xs, table[i], null), i + 1, errors + 1);
            }
            if (output == AuthorType.Digit && actual is < 0 or > 9)
                return AuthorCheck.Fail(AuthorFault.VerifierFailure, $"the result {actual} on ({string.Join(",", xs)}) is not a digit",
                    new AuthorWitness(xs, table[i], actual), i + 1, errors + 1);
            if (actual != table[i])
            {
                errors++;
                first ??= new AuthorWitness(xs, table[i], actual);
            }
            i++;
        }
        return errors == 0 ? new AuthorCheck(true, null, null, null, i, 0)
            : new AuthorCheck(false, AuthorFault.VerifierFailure, $"{errors} of {i} tuples differ from the reference; first at ({string.Join(",", first!.Input)})", first, i, errors);
    }

    /// <summary>
    /// Checks a plan over the verified catalogue: parse with the goal's slots and the verified operations, check every call's
    /// arguments stay in its operation's domain on every goal tuple, inline the implementations, and compare with the goal.
    /// </summary>
    public static AuthorComposed Compose(AuthorContract contract, IReadOnlyDictionary<string, AuthorVerified> catalogue, string text)
    {
        var limits = contract.Limits;
        AuthorParsed parsed;
        try
        {
            parsed = AuthorParser.Parse(text, AuthorScope.Goal(contract, catalogue.Values.Select(v => v.Operation)), contract.Output, limits);
        }
        catch (AuthorException e)
        {
            return new(AuthorCheck.Fail(e.Fault, e.Message), null, null, []);
        }
        var tables = catalogue.ToDictionary(kv => kv.Key, kv => (kv.Value.Operation, AuthorCheckers.Table(kv.Value.Operation.Checker, kv.Value.Operation.Inputs, kv.Value.Operation.Output)),
            StringComparer.Ordinal);
        var calls = AuthorTree.Order(parsed.Root).Where(n => n.Op == "call").Select(n => n.Call!).Distinct().ToList();
        var goal = contract.GoalTable;
        // On the tables: every call node's arguments are in its domain (else a binding error at that node), and the plan's
        // value against the goal.
        var local = Compare(parsed.Root, contract.InputTypes, contract.Output, goal, limits.IntermediateBound, tables);
        if (local.Fault is AuthorFault.VerifierFailure && local.Errors > 0 && local.Diagnostic!.Contains("outside the domain"))
            return new(local, parsed.Root, null, calls);
        AuthorNode inlined;
        try
        {
            inlined = AuthorEval.Inline(parsed.Root, new AuthorTree(), catalogue.ToDictionary(kv => kv.Key, kv => kv.Value.Root, StringComparer.Ordinal), limits.MaxNodes * 4);
            if (AuthorTree.Depth(inlined) > limits.MaxDepth * 4)
                throw new AuthorException(AuthorFault.BudgetExhausted, $"the expanded plan is deeper than {limits.MaxDepth * 4}");
        }
        catch (AuthorException e)
        {
            return new(AuthorCheck.Fail(e.Fault, e.Message), parsed.Root, null, calls);
        }
        // The inlined tree must agree with the table-level evaluation everywhere: a disagreement is a translator fault.
        var whole = Compare(inlined, contract.InputTypes, contract.Output, goal, limits.IntermediateBound, null);
        if (whole.Passed != local.Passed || whole.Errors != local.Errors)
            return new(AuthorCheck.Fail(AuthorFault.CompilerDivergence,
                $"inlining changed the result ({local.Errors} errors on the tables, {whole.Errors} inlined)"), parsed.Root, inlined, calls);
        if (!whole.Passed && whole.Fault == AuthorFault.VerifierFailure && whole.Errors > 0)
            whole = whole with
            {
                Diagnostic = "composition: every operation is verified and every call stays in its domain, but the plan gives the wrong result: " +
                             whole.Diagnostic,
            };
        return new(whole, parsed.Root, inlined, calls);
    }

    /// <summary>
    /// Type-directed bottom-up search over the verified catalogue, by increasing cost (one per call). Values are complete
    /// vectors over the goal's domain, so two candidates are merged only when they agree on every tuple. The goal's table
    /// selects the plan; the caller re-runs the full composition and qualification on it.
    /// </summary>
    public static AuthorSearchResult Search(AuthorContract contract, IReadOnlyDictionary<string, AuthorVerified> catalogue, CancellationToken cancel)
    {
        var limits = contract.Limits;
        var watch = Stopwatch.StartNew();
        var inputs = contract.InputTypes;
        var tuples = AuthorDomain.Tuples(inputs).ToArray();
        var goal = contract.GoalTable.ToArray();
        var ops = catalogue.Values.Select(v => (v.Operation, Table: AuthorCheckers.Table(v.Operation.Checker, v.Operation.Inputs, v.Operation.Output)))
            .OrderBy(o => o.Operation.Id, StringComparer.Ordinal).ToList();
        // An operation is treated as commutative only when its complete table shows it: then f(y, x) is not enumerated beside f(x, y).
        var commutative = ops.Where(o => Commutes(o.Operation, o.Table)).Select(o => o.Operation.Id).ToHashSet(StringComparer.Ordinal);
        // Candidates by cost: (type, values, text). Keyed by type and complete value vector.
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var byCost = new List<List<(AuthorType Type, int[] Values, string Text)>>();
        var level0 = new List<(AuthorType, int[], string)>();
        for (int i = 0; i < inputs.Count; i++)
        {
            var values = tuples.Select(t => t[i]).ToArray();
            if (seen.Add(Key(inputs[i], values)))
                level0.Add((inputs[i], values, ((char)('a' + i)).ToString()));
        }
        byCost.Add(level0);
        int tried = 0, pruned = 0;
        string? Hit(AuthorType type, int[] values, string text) =>
            (type == contract.Output || (contract.Output == AuthorType.Digit && type == AuthorType.Digit)) && values.AsSpan().SequenceEqual(goal) ? text : null;
        foreach (var (t, v, x) in level0)
            if (Hit(t, v, x) is { } bare)
                return new("found", bare, 0, 0, seen.Count, watch.Elapsed.TotalSeconds);
        for (int cost = 1; cost <= limits.SearchCost; cost++)
        {
            var level = new List<(AuthorType, int[], string)>();
            foreach (var (op, table) in ops)
            {
                int arity = op.Inputs.Count;
                // Children's costs add up to cost - 1, in every split, in increasing order.
                foreach (var split in Splits(cost - 1, arity))
                {
                    var pools = split.Select((c, i) => byCost[c].Where(x => Fits(x.Type, op.Inputs[i])).ToList()).ToArray();
                    if (pools.Any(p => p.Count == 0))
                        continue;
                    bool symmetric = commutative.Contains(op.Id) && arity == 2 && split[0] == split[1];
                    if (commutative.Contains(op.Id) && arity == 2 && split[0] > split[1])
                        continue; // the mirror of a split already enumerated
                    foreach (var pick in Product(pools))
                    {
                        cancel.ThrowIfCancellationRequested();
                        if (symmetric && string.CompareOrdinal(pick[0].Text, pick[1].Text) > 0)
                            continue;
                        if (tried >= limits.SearchCandidates)
                            return new("exhausted", null, tried, pruned, seen.Count, watch.Elapsed.TotalSeconds);
                        if (watch.Elapsed.TotalSeconds > limits.WallSeconds)
                            return new("timeout", null, tried, pruned, seen.Count, watch.Elapsed.TotalSeconds);
                        tried++;
                        var values = new int[tuples.Length];
                        bool ok = true;
                        var args = new int[arity];
                        for (int k = 0; k < tuples.Length && ok; k++)
                        {
                            for (int a = 0; a < arity; a++)
                                args[a] = pick[a].Values[k];
                            long index = AuthorDomain.Index(op.Inputs, args);
                            if (index < 0)
                                ok = false;
                            else
                                values[k] = table[(int)index];
                        }
                        if (!ok || !seen.Add(Key(op.Output, values)))
                        {
                            pruned++;
                            continue;
                        }
                        string text = op.Id + "(" + string.Join(", ", pick.Select(p => p.Text)) + ")";
                        if (Hit(op.Output, values, text) is { } found)
                            return new("found", found, tried, pruned, seen.Count, watch.Elapsed.TotalSeconds);
                        level.Add((op.Output, values, text));
                    }
                }
            }
            byCost.Add(level);
        }
        return new("exhausted", null, tried, pruned, seen.Count, watch.Elapsed.TotalSeconds);

        static string Key(AuthorType t, int[] values) => (t == AuthorType.Bool ? "b" : "d") + string.Join(",", values);
        static bool Fits(AuthorType have, AuthorType want) => want == AuthorType.Bool ? have == AuthorType.Bool : have != AuthorType.Bool;
    }

    private static bool Commutes(AuthorOperation op, IReadOnlyList<int> table)
    {
        if (op.Inputs.Count != 2 || op.Inputs[0] != op.Inputs[1])
            return false;
        int w = AuthorDomain.Width(op.Inputs[0]);
        for (int x = 0; x < w; x++)
            for (int y = 0; y < w; y++)
                if (table[x * w + y] != table[y * w + x])
                    return false;
        return true;
    }

    private static IEnumerable<int[]> Splits(int total, int parts)
    {
        if (parts == 1)
        {
            yield return [total];
            yield break;
        }
        for (int first = 0; first <= total; first++)
            foreach (var rest in Splits(total - first, parts - 1))
                yield return [first, .. rest];
    }

    private static IEnumerable<T[]> Product<T>(List<T>[] pools)
    {
        var index = new int[pools.Length];
        while (true)
        {
            yield return index.Select((k, i) => pools[i][k]).ToArray();
            int j = pools.Length - 1;
            while (j >= 0 && ++index[j] == pools[j].Count)
                index[j--] = 0;
            if (j < 0)
                yield break;
        }
    }

    /// <summary>
    /// Qualifies a composed tree as a program: the reference against the typed evaluator and the interpreter on every
    /// tuple, silence before the closing mark and on malformed frames, and with a tokenizer the same through a written,
    /// reopened sparse adapter reading the partner's real token ids.
    /// </summary>
    public static AuthorQualification Qualify(AuthorContract contract, AuthorNode inlined, string? tokenizerDir, CancellationToken cancel)
    {
        string program = AuthorLowering.ProgramName(contract);
        string source = AuthorLowering.Source(program, contract.InputTypes, contract.Output, inlined, contract.Frame, contract.Limits.MaxProgramChars);
        var mismatches = new List<string>();
        var compiled = EntailCompiler.Compile(source);
        var goal = contract.GoalTable;
        var frames = new List<(string Text, string Expected)>();
        int i = 0;
        foreach (var xs in AuthorDomain.Tuples(contract.InputTypes))
        {
            int typed = AuthorEval.Run(inlined, xs, contract.Limits.IntermediateBound);
            if (typed != goal[i])
                mismatches.Add($"typed evaluator: ({string.Join(",", xs)}) gives {typed}, the reference {goal[i]}");
            frames.Add((contract.Frame.Write(xs), goal[i].ToString(System.Globalization.CultureInfo.InvariantCulture)));
            i++;
        }
        var negatives = Negatives(contract).ToList();
        IEnumerable<string> Chars(string s) => s.Select(c => c.ToString());
        foreach (var (text, expected) in frames)
        {
            cancel.ThrowIfCancellationRequested();
            CheckSequence("interpreter", text, expected, Chars(text).ToList(), compiled, mismatches);
        }
        foreach (var text in negatives)
            CheckSequence("interpreter (malformed)", text, "", Chars(text).ToList(), compiled, mismatches);

        int adapterTuples = 0;
        if (tokenizerDir is not null)
        {
            var tokenizer = HfTokenizer.FromModelDir(tokenizerDir);
            string Text(int id) => tokenizer.DecodeText(new List<int> { id }, skipSpecialTokens: false);
            var marks = new HashSet<string>(StringComparer.Ordinal) { contract.Frame.Open, contract.Frame.Separator, contract.Frame.Close };
            for (int d = 0; d <= 9; d++)
                marks.Add(d.ToString(System.Globalization.CultureInfo.InvariantCulture));
            string dir = Path.Combine(Path.GetTempPath(), "amql-author-" + Guid.NewGuid().ToString("N"));
            try
            {
                EntailSparseAdapter.Write(source, tokenizerDir, dir);
                using var adapter = EntailSparseAdapter.Open(dir, tokenizerDir);
                var outputs = new Dictionary<string, int>(StringComparer.Ordinal);
                foreach (var o in contract.Output == AuthorType.Bool ? new[] { "0", "1" } : Enumerable.Range(0, 10).Select(d => d.ToString(System.Globalization.CultureInfo.InvariantCulture)))
                {
                    var ids = tokenizer.EncodeToIds(o);
                    if (ids.Count != 1)
                        mismatches.Add($"binding: the output '{o}' is {ids.Count} tokens for this tokenizer");
                    else
                        outputs[o] = ids[0];
                }
                foreach (var (text, expected) in frames.Select(f => (f.Text, f.Expected)).Concat(negatives.Select(n => (n, ""))))
                {
                    cancel.ThrowIfCancellationRequested();
                    var ids = tokenizer.EncodeToIds(text).ToArray();
                    var merged = ids.Select(Text).Where(t => !marks.Contains(t)).ToList();
                    if (expected.Length > 0 && merged.Count > 0)
                    {
                        mismatches.Add($"binding: '{text}' is cut into token(s) {string.Join(" ", merged.Select(m => $"'{m}'"))} that are not single marks or digits");
                        continue;
                    }
                    // The same text through the interpreter, cut as the tokenizer cuts it.
                    CheckSequence("interpreter (tokenizer)", text, expected, ids.Select(Text).ToList(), compiled, mismatches);
                    adapter.Reset();
                    for (int k = 0; k < ids.Length; k++)
                    {
                        var verdict = adapter.Step(ids[k]);
                        bool last = k == ids.Length - 1;
                        bool silent = verdict.Say is null && verdict.Allowed is null && verdict.Banned.Count == 0 && verdict.Prefers.Count == 0;
                        if (last && expected.Length > 0)
                        {
                            if (verdict.Say != outputs.GetValueOrDefault(expected, -1))
                                mismatches.Add($"adapter: '{text}' says {(verdict.Say is { } s ? $"'{Text(s)}'" : "nothing")}, the reference '{expected}'");
                            else if (verdict.Allowed is not null || verdict.Banned.Count > 0 || verdict.Prefers.Count > 0)
                                mismatches.Add($"adapter: '{text}' masks or prefers tokens beside its answer");
                        }
                        else if (!silent)
                            mismatches.Add($"adapter: '{text}' acts at token {k + 1} of {ids.Length}{(expected.Length == 0 ? " (malformed frame)" : "")}");
                    }
                    if (expected.Length > 0)
                        adapterTuples++;
                }
            }
            finally
            {
                try
                {
                    Directory.Delete(dir, recursive: true);
                }
                catch (IOException)
                {
                }
            }
        }
        return new AuthorQualification(mismatches.Count == 0, frames.Count, negatives.Count, adapterTuples, mismatches, program, source);
    }

    private static void CheckSequence(string where, string text, string expected, List<string> tokens, EntailProgram p, List<string> mismatches)
    {
        // Silent at every token before the end; at the end, the expected answer (or nothing for a malformed frame).
        var rows = EntailInterpreter.Run(p, tokens);
        for (int k = 0; k < rows.Length - 1; k++)
            if (!string.IsNullOrEmpty(EntailInterpreter.Output(p, rows[k])))
            {
                mismatches.Add($"{where}: '{text}' speaks at token {k + 1} of {tokens.Count}");
                return;
            }
        string got = EntailInterpreter.Answer(p, tokens, 2);
        if (got != expected)
            mismatches.Add($"{where}: '{text}' answers '{got}', the reference '{expected}'");
    }

    /// <summary>Frames that must get no answer: missing marks, wrong counts, out-of-domain values, bad separators, prose.</summary>
    public static IEnumerable<string> Negatives(AuthorContract contract)
    {
        var f = contract.Frame;
        int n = contract.Inputs.Count;
        var low = contract.Inputs.Select(_ => 0).ToList();
        string valid = f.Write(low);
        var set = new List<string>
        {
            f.Close,
            f.Open + f.Close,
            valid[f.Open.Length..],                                    // no opening mark
            valid[..^f.Close.Length],                                  // no closing mark
            f.Open + "x" + valid[(f.Open.Length + 1)..],               // a letter for a value
            f.Open + "0" + f.Separator + valid[f.Open.Length..],       // one value too many
            f.Open + string.Join(f.Separator, low.Select(_ => "00")) + f.Close, // two digits in a slot
            "What is the answer" + f.Close,
            "Hello, how are you today" + f.Close,
        };
        if (n > 1)
        {
            set.Add(f.Open + string.Join(f.Separator, low.Skip(1)) + f.Close);       // one value too few
            set.Add(valid.Replace(f.Separator, f.Separator + f.Separator));         // a doubled separator
            set.Add(valid.Replace(f.Separator, " "));                               // a blank for the separator
        }
        for (int i = 0; i < n; i++)
            if (contract.Inputs[i].Type == AuthorType.Bool)
            {
                var bad = low.Select(x => x.ToString(System.Globalization.CultureInfo.InvariantCulture)).ToList();
                bad[i] = "2";
                set.Add(f.Open + string.Join(f.Separator, bad) + f.Close);
            }
        return set.Distinct(StringComparer.Ordinal);
    }
}
