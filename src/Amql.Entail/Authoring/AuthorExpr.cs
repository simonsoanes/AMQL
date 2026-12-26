using System.Text;
using System.Text.RegularExpressions;

namespace Amql.Entail.Authoring;

// ── entail author: the typed expression grammar ──
//
// A small, familiar syntax, parsed by hand into a canonical typed tree. Nothing a model writes is ever
// passed to an evaluator of a general language: unknown words and operators are refused with a node path.
//
//   or            a or b                      lowest precedence
//   and           a and b
//   not           not a
//   comparison    x <= y, x < y, x >= y, x > y, x == y, x != y   (one per level, no chains)
//   sum           x + y, x - y                left to right
//   unary minus   -x
//   atoms         0..99, true, false, a slot name, (expr),
//                 min(x, y, …), max(x, y, …), abs(x), if(cond, x, y), op(args…)
//
// Types: Bool (bits, Boolean results), Digit (0..9), Int (signed intermediates). Bool never mixes with
// numbers. == and != take two Bools or two numbers. if takes a Bool condition and two branches of one kind.
// A call to a catalogue operation takes Bool for a bit input and a number for a digit input; a number
// outside 0..9 at a digit input is a composition error found by evaluation, not by typing.

/// <summary>A node of the canonical tree. Nodes are interned by <see cref="AuthorTree"/>, so equal subtrees are one object.</summary>
public sealed class AuthorNode
{
    internal AuthorNode(string op, AuthorType type, AuthorNode[] args, int value, string? call, string key)
    {
        Op = op;
        Type = type;
        Args = args;
        Value = value;
        Call = call;
        Key = key;
    }

    /// <summary>slot, const, and, or, not, le, lt, eq, ne, add, sub, min, max, abs, if, call.</summary>
    public string Op { get; }
    public AuthorType Type { get; }
    public IReadOnlyList<AuthorNode> Args { get; }
    /// <summary>The slot's index for a slot, the value for a constant.</summary>
    public int Value { get; }
    /// <summary>The operation called, for a call.</summary>
    public string? Call { get; }
    /// <summary>Canonical text: equal keys mean equal trees.</summary>
    public string Key { get; }

    public bool IsNumber => Type is AuthorType.Digit or AuthorType.Int;

    public override string ToString() => Key;
}

/// <summary>An interning factory and the shared-subexpression graph of one expression.</summary>
public sealed class AuthorTree
{
    private readonly Dictionary<string, AuthorNode> _nodes = new(StringComparer.Ordinal);

    public int Count => _nodes.Count;

    public AuthorNode Slot(int index, AuthorType type) => Intern("slot", type, [], index, null);

    public AuthorNode Const(int value, AuthorType type) => Intern("const", type, [], value, null);

    public AuthorNode Make(string op, AuthorType type, params AuthorNode[] args) => Intern(op, type, args, 0, null);

    public AuthorNode CallOf(string call, AuthorType type, params AuthorNode[] args) => Intern("call", type, args, 0, call);

    private AuthorNode Intern(string op, AuthorType type, AuthorNode[] args, int value, string? call)
    {
        string key = op switch
        {
            "slot" => "s" + value,
            "const" => type == AuthorType.Bool ? (value == 1 ? "true" : "false") : value.ToString(System.Globalization.CultureInfo.InvariantCulture),
            "call" => call + "(" + string.Join(",", args.Select(a => a.Key)) + ")",
            _ => op + "(" + string.Join(",", args.Select(a => a.Key)) + ")",
        };
        if (!_nodes.TryGetValue(key, out var node))
            _nodes[key] = node = new AuthorNode(op, type, args, value, call, key);
        return node;
    }

    /// <summary>Every distinct node below and including <paramref name="root"/>, children before parents.</summary>
    public static List<AuthorNode> Order(AuthorNode root)
    {
        var seen = new HashSet<AuthorNode>(ReferenceEqualityComparer.Instance);
        var order = new List<AuthorNode>();
        void Visit(AuthorNode n)
        {
            if (!seen.Add(n))
                return;
            foreach (var a in n.Args)
                Visit(a);
            order.Add(n);
        }
        Visit(root);
        return order;
    }

    public static int Depth(AuthorNode root)
    {
        var memo = new Dictionary<AuthorNode, int>(ReferenceEqualityComparer.Instance);
        int D(AuthorNode n) => memo.TryGetValue(n, out var d) ? d : memo[n] = 1 + (n.Args.Count == 0 ? 0 : n.Args.Max(D));
        return D(root);
    }
}

/// <summary>What a name may stand for while parsing: a slot, or a catalogue operation that may be called.</summary>
public sealed record AuthorScope(IReadOnlyDictionary<string, (int Index, AuthorType Type)> Slots,
    IReadOnlyDictionary<string, AuthorOperation> Calls)
{
    /// <summary>Positional local names a, b, c… for an operation's own inputs.</summary>
    public static AuthorScope Local(IReadOnlyList<AuthorType> inputs) =>
        new(Enumerable.Range(0, inputs.Count).ToDictionary(i => ((char)('a' + i)).ToString(), i => (i, inputs[i]), StringComparer.Ordinal),
            new Dictionary<string, AuthorOperation>(StringComparer.Ordinal));

    /// <summary>The goal's slots by position (a, b, …) and by name, and the given operations as calls.</summary>
    public static AuthorScope Goal(AuthorContract contract, IEnumerable<AuthorOperation> calls)
    {
        var slots = new Dictionary<string, (int, AuthorType)>(StringComparer.Ordinal);
        for (int i = 0; i < contract.Inputs.Count; i++)
        {
            slots[((char)('a' + i)).ToString()] = (i, contract.Inputs[i].Type);
            slots[contract.Inputs[i].Name] = (i, contract.Inputs[i].Type);
        }
        return new(slots, calls.ToDictionary(o => o.Id, StringComparer.Ordinal));
    }
}

public sealed record AuthorParsed(AuthorNode Root, AuthorTree Tree);

public static class AuthorParser
{
    private static readonly Regex Tokens = new(@"\s*(?:([A-Za-z_][A-Za-z0-9_]*)|([0-9]+)|(<=|>=|==|!=)|(\S))", RegexOptions.Compiled);

    /// <summary>Parses and types an expression against a scope, wanting <paramref name="want"/> (Digit means any number).</summary>
    public static AuthorParsed Parse(string text, AuthorScope scope, AuthorType want, AuthorLimits limits, AuthorTree? tree = null)
    {
        if (text.Length > limits.MaxReplyChars)
            throw new AuthorException(AuthorFault.UnsupportedSyntax, $"$: the expression is {text.Length} characters, above the limit of {limits.MaxReplyChars}");
        var tokens = new List<string>();
        int at = 0;
        while (at < text.Length)
        {
            var m = Tokens.Match(text, at);
            if (!m.Success || m.Index != at)
                break;
            if (m.Length == 0)
                break;
            string t = m.Value.Trim();
            if (t.Length > 0)
                tokens.Add(t);
            at += m.Length;
        }
        if (text[at..].Trim().Length > 0)
            throw new AuthorException(AuthorFault.UnsupportedSyntax, $"$: cannot read '{text[at..].Trim()}'");
        if (tokens.Count > 4 * limits.MaxNodes)
            throw new AuthorException(AuthorFault.UnsupportedSyntax, $"$: {tokens.Count} tokens, too many for {limits.MaxNodes} nodes");
        var p = new Reader(tokens, scope, tree ?? new AuthorTree(), limits);
        var root = p.Expression("$", 0);
        if (p.Pos != tokens.Count)
            throw new AuthorException(AuthorFault.UnsupportedSyntax, $"$: unexpected '{tokens[p.Pos]}' at token {p.Pos}");
        Expect(root, want, "$");
        if (p.Nodes > limits.MaxNodes)
            throw new AuthorException(AuthorFault.BudgetExhausted, $"$: {p.Nodes} nodes, above the limit of {limits.MaxNodes}");
        return new AuthorParsed(root, p.Tree);
    }

    internal static void Expect(AuthorNode n, AuthorType want, string path)
    {
        bool ok = want == AuthorType.Bool ? n.Type == AuthorType.Bool : n.IsNumber;
        if (!ok)
            throw new AuthorException(AuthorFault.TypeError, $"{path}: expected {Kind(want)}, found {Kind(n.Type)} ({Plain(n)})");
    }

    private static string Kind(AuthorType t) => t == AuthorType.Bool ? "a Boolean" : "a number";

    private sealed class Reader(List<string> tokens, AuthorScope scope, AuthorTree tree, AuthorLimits limits)
    {
        public int Pos;
        public int Nodes;
        public AuthorTree Tree => tree;

        private bool Eat(string t)
        {
            if (Pos < tokens.Count && tokens[Pos] == t)
            {
                Pos++;
                return true;
            }
            return false;
        }

        private void Need(string t, string path)
        {
            if (!Eat(t))
                throw new AuthorException(AuthorFault.UnsupportedSyntax, $"{path}: expected '{t}' at token {Pos}{(Pos < tokens.Count ? $" ('{tokens[Pos]}')" : " (end)")}");
        }

        private AuthorNode Node(string op, AuthorType type, string path, int depth, params AuthorNode[] args)
        {
            Count(path, depth);
            return tree.Make(op, type, args);
        }

        private void Count(string path, int depth)
        {
            if (++Nodes > limits.MaxNodes)
                throw new AuthorException(AuthorFault.BudgetExhausted, $"{path}: above the node limit of {limits.MaxNodes}");
            if (depth > limits.MaxDepth)
                throw new AuthorException(AuthorFault.BudgetExhausted, $"{path}: deeper than the limit of {limits.MaxDepth}");
        }

        public AuthorNode Expression(string path, int depth)
        {
            var left = And(path, depth);
            while (Eat("or"))
            {
                var right = And(path + ".or", depth + 1);
                Bools(path + ".or", left, right);
                left = Node("or", AuthorType.Bool, path, depth, left, right);
            }
            return left;
        }

        private AuthorNode And(string path, int depth)
        {
            var left = Not(path, depth);
            while (Eat("and"))
            {
                var right = Not(path + ".and", depth + 1);
                Bools(path + ".and", left, right);
                left = Node("and", AuthorType.Bool, path, depth, left, right);
            }
            return left;
        }

        private AuthorNode Not(string path, int depth)
        {
            if (Eat("not"))
            {
                var inner = Not(path + ".not", depth + 1);
                Bools(path + ".not", inner);
                return Node("not", AuthorType.Bool, path, depth, inner);
            }
            return Comparison(path, depth);
        }

        private AuthorNode Comparison(string path, int depth)
        {
            var left = Sum(path, depth);
            string? op = Pos < tokens.Count ? tokens[Pos] : null;
            if (op is not ("<=" or "<" or ">=" or ">" or "==" or "!="))
                return left;
            Pos++;
            var right = Sum(path + "." + op, depth + 1);
            if (Pos < tokens.Count && tokens[Pos] is "<=" or "<" or ">=" or ">" or "==" or "!=")
                throw new AuthorException(AuthorFault.UnsupportedSyntax, $"{path}: comparisons do not chain ('{op}' then '{tokens[Pos]}'): use and");
            if (op is "==" or "!=")
            {
                if (left.Type == AuthorType.Bool != (right.Type == AuthorType.Bool))
                    throw new AuthorException(AuthorFault.TypeError, $"{path}.{op}: compares {Plain(left)} with {Plain(right)}, a Boolean with a number");
                return Node(op == "==" ? "eq" : "ne", AuthorType.Bool, path, depth, left, right);
            }
            Numbers(path + "." + op, left, right);
            // x > y is y < x, x >= y is y <= x: two comparisons in the tree.
            return op switch
            {
                "<=" => Node("le", AuthorType.Bool, path, depth, left, right),
                "<" => Node("lt", AuthorType.Bool, path, depth, left, right),
                ">=" => Node("le", AuthorType.Bool, path, depth, right, left),
                _ => Node("lt", AuthorType.Bool, path, depth, right, left),
            };
        }

        private AuthorNode Sum(string path, int depth)
        {
            var left = Unary(path, depth);
            while (Pos < tokens.Count && tokens[Pos] is "+" or "-")
            {
                string op = tokens[Pos++];
                var right = Unary(path + "." + op, depth + 1);
                Numbers(path + "." + op, left, right);
                left = Node(op == "+" ? "add" : "sub", AuthorType.Int, path, depth, left, right);
            }
            return left;
        }

        private AuthorNode Unary(string path, int depth)
        {
            if (Eat("-"))
            {
                var inner = Unary(path + ".neg", depth + 1);
                Numbers(path + ".neg", inner);
                return Node("sub", AuthorType.Int, path, depth, tree.Const(0, AuthorType.Int), inner);
            }
            return Atom(path, depth);
        }

        private AuthorNode Atom(string path, int depth)
        {
            if (Pos >= tokens.Count)
                throw new AuthorException(AuthorFault.UnsupportedSyntax, $"{path}: the expression ends too early");
            if (Eat("("))
            {
                var inner = Expression(path + "()", depth + 1);
                Need(")", path);
                return inner;
            }
            string t = tokens[Pos++];
            if (char.IsAsciiDigit(t[0]))
            {
                if (t.Length > 2)
                    throw new AuthorException(AuthorFault.UnsupportedSyntax, $"{path}: the constant {t} is above 99");
                Count(path, depth);
                return tree.Const(int.Parse(t, System.Globalization.CultureInfo.InvariantCulture), AuthorType.Int);
            }
            if (t is "true" or "True" or "false" or "False")
            {
                Count(path, depth);
                return tree.Const(t is "true" or "True" ? 1 : 0, AuthorType.Bool);
            }
            if (!char.IsLetter(t[0]) && t[0] != '_')
                throw new AuthorException(AuthorFault.UnsupportedSyntax, $"{path}: unexpected '{t}'");
            if (Pos < tokens.Count && tokens[Pos] == "(")
                return Call(t, path + "." + t, depth);
            if (scope.Slots.TryGetValue(t, out var slot))
            {
                Count(path, depth);
                return tree.Slot(slot.Index, slot.Type);
            }
            throw new AuthorException(AuthorFault.UnsupportedSyntax,
                $"{path}: unknown name '{t}' (slots: {string.Join(", ", scope.Slots.Keys.Distinct())})");
        }

        private AuthorNode Call(string name, string path, int depth)
        {
            Need("(", path);
            var args = new List<AuthorNode>();
            if (!Eat(")"))
            {
                do
                    args.Add(Expression($"{path}[{args.Count + 1}]", depth + 1));
                while (Eat(","));
                Need(")", path);
            }
            switch (name)
            {
                case "min" or "max":
                {
                    if (args.Count < 2)
                        throw new AuthorException(AuthorFault.UnsupportedSyntax, $"{path}: {name} takes two or more numbers");
                    Numbers(path, args.ToArray());
                    // n-ary min and max fold to the left; Digit when every argument is a Digit.
                    var acc = args[0];
                    foreach (var next in args.Skip(1))
                    {
                        var type = acc.Type == AuthorType.Digit && next.Type == AuthorType.Digit ? AuthorType.Digit : AuthorType.Int;
                        acc = Node(name, type, path, depth, acc, next);
                    }
                    return acc;
                }
                case "abs":
                    if (args.Count != 1)
                        throw new AuthorException(AuthorFault.UnsupportedSyntax, $"{path}: abs takes one number");
                    Numbers(path, args[0]);
                    return Node("abs", AuthorType.Int, path, depth, args[0]);
                case "if":
                {
                    if (args.Count != 3)
                        throw new AuthorException(AuthorFault.UnsupportedSyntax, $"{path}: if takes a condition and two values");
                    Bools(path + "[1]", args[0]);
                    if (args[1].Type == AuthorType.Bool != (args[2].Type == AuthorType.Bool))
                        throw new AuthorException(AuthorFault.TypeError, $"{path}: the branches {Plain(args[1])} and {Plain(args[2])} are not of one kind");
                    var type = args[1].Type == AuthorType.Bool ? AuthorType.Bool
                        : args[1].Type == AuthorType.Digit && args[2].Type == AuthorType.Digit ? AuthorType.Digit : AuthorType.Int;
                    return Node("if", type, path, depth, args[0], args[1], args[2]);
                }
            }
            if (name is "and" or "or" && args.Count >= 2)
                throw new AuthorException(AuthorFault.UnsupportedSyntax,
                    $"{path}: '{name}' is written between its operands, not called: write {string.Join($" {name} ", args.Select(x => "(" + Plain(x) + ")"))}");
            if (name == "not" && args.Count == 1)
                throw new AuthorException(AuthorFault.UnsupportedSyntax, $"{path}: write not ({Plain(args[0])}), not not(...)");
            if (!scope.Calls.TryGetValue(name, out var op))
                throw new AuthorException(AuthorFault.UnsupportedSyntax,
                    $"{path}: unknown operation '{name}'{(scope.Calls.Count > 0 ? $" (verified: {string.Join(", ", scope.Calls.Keys)})" : "")}");
            if (args.Count != op.Inputs.Count)
                throw new AuthorException(AuthorFault.TypeError, $"{path}: {name} takes {op.Inputs.Count} inputs, given {args.Count}");
            for (int i = 0; i < args.Count; i++)
                Expect(args[i], op.Inputs[i], $"{path}[{i + 1}]");
            Count(path, depth);
            return tree.CallOf(name, op.Output, args.ToArray());
        }

        private static void Bools(string path, params AuthorNode[] xs)
        {
            foreach (var x in xs)
                Expect(x, AuthorType.Bool, path);
        }

        private static void Numbers(string path, params AuthorNode[] xs)
        {
            foreach (var x in xs)
                Expect(x, AuthorType.Digit, path);
        }
    }

    /// <summary>The node written back in the grammar, for diagnostics and reports.</summary>
    public static string Plain(AuthorNode n, IReadOnlyList<string>? names = null)
    {
        string Name(int i) => names is not null && i < names.Count ? names[i] : ((char)('a' + i)).ToString();
        string P(AuthorNode x) => x.Op switch
        {
            "slot" => Name(x.Value),
            "const" => x.Key,
            "not" => "not " + Wrap(x.Args[0]),
            "and" or "or" => Wrap(x.Args[0]) + " " + x.Op + " " + Wrap(x.Args[1]),
            "le" => Wrap(x.Args[0]) + " <= " + Wrap(x.Args[1]),
            "lt" => Wrap(x.Args[0]) + " < " + Wrap(x.Args[1]),
            "eq" => Wrap(x.Args[0]) + " == " + Wrap(x.Args[1]),
            "ne" => Wrap(x.Args[0]) + " != " + Wrap(x.Args[1]),
            "add" => Wrap(x.Args[0]) + " + " + Wrap(x.Args[1]),
            "sub" => Wrap(x.Args[0]) + " - " + Wrap(x.Args[1]),
            "call" => x.Call + "(" + string.Join(", ", x.Args.Select(P)) + ")",
            _ => x.Op + "(" + string.Join(", ", x.Args.Select(P)) + ")",
        };
        string Wrap(AuthorNode x) => x.Op is "slot" or "const" or "call" or "min" or "max" or "abs" or "if" ? P(x) : "(" + P(x) + ")";
        return P(n);
    }
}

/// <summary>Direct evaluation of a canonical tree, with checked bounds on every intermediate value.</summary>
public static class AuthorEval
{
    /// <summary>Evaluates the tree on one tuple. Calls are looked up in <paramref name="tables"/>; an argument outside the
    /// operation's domain throws with <see cref="AuthorFault.VerifierFailure"/>.</summary>
    public static int Run(AuthorNode root, IReadOnlyList<int> xs, int bound, IReadOnlyDictionary<string, (AuthorOperation Op, IReadOnlyList<int> Table)>? tables = null)
    {
        var memo = new Dictionary<AuthorNode, int>(ReferenceEqualityComparer.Instance);
        return Eval(root, xs, bound, tables, memo);
    }

    private static int Eval(AuthorNode n, IReadOnlyList<int> xs, int bound, IReadOnlyDictionary<string, (AuthorOperation Op, IReadOnlyList<int> Table)>? tables,
        Dictionary<AuthorNode, int> memo)
    {
        if (memo.TryGetValue(n, out var known))
            return known;
        int A(int i) => Eval(n.Args[i], xs, bound, tables, memo);
        long v = n.Op switch
        {
            "slot" => xs[n.Value],
            "const" => n.Value,
            "and" => A(0) == 1 && A(1) == 1 ? 1 : 0,
            "or" => A(0) == 1 || A(1) == 1 ? 1 : 0,
            "not" => A(0) == 1 ? 0 : 1,
            "le" => A(0) <= A(1) ? 1 : 0,
            "lt" => A(0) < A(1) ? 1 : 0,
            "eq" => A(0) == A(1) ? 1 : 0,
            "ne" => A(0) != A(1) ? 1 : 0,
            "add" => (long)A(0) + A(1),
            "sub" => (long)A(0) - A(1),
            "min" => Math.Min(A(0), A(1)),
            "max" => Math.Max(A(0), A(1)),
            "abs" => Math.Abs((long)A(0)),
            "if" => A(0) == 1 ? A(1) : A(2),
            "call" => Lookup(n, n.Args.Select((_, i) => A(i)).ToArray(), tables),
            _ => throw new InvalidOperationException("unknown node " + n.Op),
        };
        if (v > bound || v < -bound)
            throw new AuthorException(AuthorFault.VerifierFailure, $"{AuthorParser.Plain(n)} reaches {v} on ({string.Join(",", xs)}), beyond the bound of ±{bound}");
        memo[n] = (int)v;
        return (int)v;
    }

    private static int Lookup(AuthorNode n, int[] args, IReadOnlyDictionary<string, (AuthorOperation Op, IReadOnlyList<int> Table)>? tables)
    {
        if (tables is null || !tables.TryGetValue(n.Call!, out var t))
            throw new AuthorException(AuthorFault.VerifierFailure, $"no verified table for {n.Call}");
        long index = AuthorDomain.Index(t.Op.Inputs, args);
        if (index < 0)
            throw new AuthorException(AuthorFault.VerifierFailure, $"{AuthorParser.Plain(n)} is given ({string.Join(",", args)}), outside the domain of {n.Call}");
        return t.Table[(int)index];
    }

    /// <summary>
    /// A plan with every call replaced by the called operation's verified implementation, its local slots bound to the
    /// call's arguments once (so a shared argument stays one node). Throws past <paramref name="maxNodes"/> distinct nodes.
    /// </summary>
    public static AuthorNode Inline(AuthorNode plan, AuthorTree tree, IReadOnlyDictionary<string, AuthorNode> bodies, int maxNodes)
    {
        var memo = new Dictionary<AuthorNode, AuthorNode>(ReferenceEqualityComparer.Instance);
        AuthorNode Subst(AuthorNode body, IReadOnlyList<AuthorNode> args, Dictionary<AuthorNode, AuthorNode> local)
        {
            if (local.TryGetValue(body, out var done))
                return done;
            AuthorNode result = body.Op switch
            {
                "slot" => args[body.Value],
                "const" => tree.Const(body.Value, body.Type),
                "call" => throw new AuthorException(AuthorFault.VerifierFailure, "an operation's implementation calls another operation"),
                _ => tree.Make(body.Op, body.Type, body.Args.Select(a => Subst(a, args, local)).ToArray()),
            };
            Guard();
            return local[body] = result;
        }
        AuthorNode Walk(AuthorNode n)
        {
            if (memo.TryGetValue(n, out var done))
                return done;
            AuthorNode result;
            if (n.Op == "call")
            {
                if (!bodies.TryGetValue(n.Call!, out var body))
                    throw new AuthorException(AuthorFault.VerifierFailure, $"{n.Call} has no verified implementation");
                result = Subst(body, n.Args.Select(Walk).ToList(), new Dictionary<AuthorNode, AuthorNode>(ReferenceEqualityComparer.Instance));
            }
            else
                result = n.Op is "slot" or "const" ? tree.Make2(n) : tree.Make(n.Op, n.Type, n.Args.Select(Walk).ToArray());
            Guard();
            return memo[n] = result;
        }
        void Guard()
        {
            if (tree.Count > maxNodes)
                throw new AuthorException(AuthorFault.BudgetExhausted, $"the expanded plan has more than {maxNodes} distinct nodes");
        }
        return Walk(plan);
    }

    private static AuthorNode Make2(this AuthorTree tree, AuthorNode leaf) =>
        leaf.Op == "slot" ? tree.Slot(leaf.Value, leaf.Type) : tree.Const(leaf.Value, leaf.Type);
}
