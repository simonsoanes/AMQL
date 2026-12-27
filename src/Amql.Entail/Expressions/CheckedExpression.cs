using System.Globalization;

namespace Amql.Entail.Expressions;

// ── checked expressions: exact computation a model can ask for ──
//
// A model writes one expression in familiar (Python-style) notation. Nothing it writes is run by a general
// evaluator: the text is read by the hand-written parser below into a typed tree, and only that tree is evaluated.
//
//   conditional   x if cond else y                 lowest precedence, right to left
//   or, and, not  a or b, a and b, not a           short-circuit, bools only
//   comparison    == != < <= > >=                  chains as in Python: 0 <= x < 10
//   sum, product  + -, then * // %                 64-bit integers; overflow is an error, never a wrap
//   unary         -x, +x
//   atoms         123, 1_000, True, False, an input's name, (expr),
//                 min(x, y, …), max(x, y, …), abs(x), int(flag), bool(n), and a definition's name(args…)
//
// Two types, int and bool, and no implicit conversion between them: int(flag) and bool(n) are explicit.
// // and % floor as Python's do (-7 // 2 is -4, -7 % 2 is 1); dividing by zero is an error.
// Every error names a character position (0-based) and says what to write instead: it goes back to the model.

public enum ExprType
{
    Int,
    Bool,
}

public enum ExprFault
{
    /// <summary>The text is not in the grammar.</summary>
    Syntax,
    /// <summary>An int where a bool is needed, or the reverse.</summary>
    Type,
    /// <summary>A name that is no input and no function.</summary>
    Name,
    /// <summary>Too long, too deep, too many nodes, or too many steps to evaluate.</summary>
    Limit,
    /// <summary>A result outside 64-bit integers.</summary>
    Overflow,
    DivideByZero,
    /// <summary>A value outside the range its input declares.</summary>
    Range,
}

/// <summary>An expression that cannot be read, typed or evaluated. The message is written for the model that wrote the expression.</summary>
public sealed class ExprException(ExprFault fault, string message, int position = -1) : Exception(message)
{
    public ExprFault Fault { get; } = fault;

    /// <summary>The 0-based character the error is at, or -1 when it is at none.</summary>
    public int Position { get; } = position;

    public string Kind => Fault switch
    {
        ExprFault.Syntax => "syntax",
        ExprFault.Type => "type",
        ExprFault.Name => "unknown_name",
        ExprFault.Limit => "limit",
        ExprFault.Overflow => "overflow",
        ExprFault.DivideByZero => "divide_by_zero",
        _ => "out_of_range",
    };
}

/// <summary>An int, or a bool held as 0 or 1.</summary>
public readonly record struct ExprValue(ExprType Type, long Raw)
{
    public static ExprValue Int(long value) => new(ExprType.Int, value);

    public static ExprValue Bool(bool value) => new(ExprType.Bool, value ? 1 : 0);

    public bool IsTrue => Raw != 0;

    public override string ToString() => Type == ExprType.Bool ? (Raw != 0 ? "True" : "False") : Raw.ToString(CultureInfo.InvariantCulture);
}

public sealed record ExprLimits
{
    public int MaxChars { get; init; } = 8192;
    public int MaxNodes { get; init; } = 1000;
    /// <summary>The tree's height, counting the definitions it calls: how deep an evaluation goes. A sum of n terms is n high.</summary>
    public int MaxDepth { get; init; } = 1000;
    /// <summary>How deep brackets, calls, conditionals and unary signs nest in the text.</summary>
    public int MaxNesting { get; init; } = 100;
    public int MaxInputs { get; init; } = 16;
    public int MaxDefinitions { get; init; } = 32;
    /// <summary>The most input tuples an exhaustive check walks.</summary>
    public long MaxTuples { get; init; } = 100_000;
    public int MaxCases { get; init; } = 10_000;
    public int MaxCounterexamples { get; init; } = 5;
    /// <summary>Tree nodes visited by one operation (an evaluation, or a whole check): what bounds its time.</summary>
    public long MaxSteps { get; init; } = 50_000_000;
    /// <summary>An exhaustive check stops counting once this many tuples could not be evaluated.</summary>
    public int MaxErrors { get; init; } = 1000;

    public static ExprLimits Default { get; } = new();
}

/// <summary>A named input and its type; <paramref name="Min"/> and <paramref name="Max"/> bound an int (both are needed to enumerate it).</summary>
public sealed record ExprParameter(string Name, ExprType Type, long? Min = null, long? Max = null)
{
    public bool Bounded => Type == ExprType.Bool || (Min is not null && Max is not null);

    /// <summary>How many values it takes; 0 when it is not bounded or the count does not fit.</summary>
    public long Count => Type == ExprType.Bool ? 2 : Min is { } lo && Max is { } hi && hi - lo is >= 0 and < long.MaxValue ? hi - lo + 1 : 0;

    internal string? Outside(long value) => Type == ExprType.Int && ((Min is { } lo && value < lo) || (Max is { } hi && value > hi))
        ? $"{Name} = {value} is outside {Min?.ToString(CultureInfo.InvariantCulture) ?? "…"}..{Max?.ToString(CultureInfo.InvariantCulture) ?? "…"}"
        : null;
}

public enum ExprOp
{
    Const, Input, Neg, Not, Add, Sub, Mul, FloorDiv, Mod, Eq, Ne, Lt, Le, Gt, Ge, And, Or, If, Min, Max, Abs, ToInt, ToBool, Call,
}

/// <summary>A node of the typed tree. <see cref="ExprOp.If"/> holds condition, then, else.</summary>
public sealed class ExprNode
{
    internal ExprNode(ExprOp op, ExprType type, int position, long value, string? name, ExprFunction? function, ExprNode[] args)
    {
        Op = op;
        Type = type;
        Position = position;
        Value = value;
        Name = name;
        Function = function;
        Args = args;
        // A call is as deep as what it calls: so the height bounds how deep an evaluation goes, calls included.
        Height = 1 + Math.Max(args.Length == 0 ? 0 : args.Max(a => a.Height), function?.Body.Root.Height ?? 0);
    }

    public ExprOp Op { get; }
    public ExprType Type { get; }
    /// <summary>The 0-based character of the operator, name or constant.</summary>
    public int Position { get; }
    /// <summary>A constant's value (a bool as 0 or 1), or an input's index.</summary>
    public long Value { get; }
    /// <summary>An input's or a called definition's name.</summary>
    public string? Name { get; }
    public ExprFunction? Function { get; }
    public IReadOnlyList<ExprNode> Args { get; }
    public int Height { get; }

    public override string ToString() => ExprPrinter.Show(this);
}

/// <summary>A named expression that later ones may call: its inputs are its parameters, by position.</summary>
public sealed class ExprFunction
{
    internal ExprFunction(string name, CheckedExpression body)
    {
        Name = name;
        Body = body;
    }

    public string Name { get; }
    public CheckedExpression Body { get; }
    public IReadOnlyList<ExprParameter> Parameters => Body.Inputs;
    public ExprType Result => Body.Type;

    public string Signature => $"{Name}({string.Join(", ", Parameters.Select(p => $"{p.Name}: {ExprNames.Of(p.Type)}"))}) -> {ExprNames.Of(Result)}";
}

/// <summary>
/// Named expressions, each parsed and typed against those defined before it: so a definition never calls itself or a
/// later one, and every call ends. Defining one establishes syntax and types only; <see cref="ExprChecker"/> tests it.
/// </summary>
public sealed class ExprLibrary
{
    private readonly Dictionary<string, ExprFunction> _functions = new(StringComparer.Ordinal);

    public IReadOnlyCollection<ExprFunction> Functions => _functions.Values;

    public bool TryGet(string name, out ExprFunction function) => _functions.TryGetValue(name, out function!);

    public ExprFunction Define(string name, IReadOnlyList<ExprParameter> parameters, string text, ExprLimits? limits = null)
    {
        limits ??= ExprLimits.Default;
        if (ExprNames.Problem(name) is { } problem)
            throw new ExprException(ExprFault.Name, $"a definition cannot be named '{name}': {problem}");
        if (_functions.ContainsKey(name))
            throw new ExprException(ExprFault.Name, $"'{name}' is defined twice");
        if (_functions.Count >= limits.MaxDefinitions)
            throw new ExprException(ExprFault.Limit, $"more than {limits.MaxDefinitions} definitions");
        var function = new ExprFunction(name, CheckedExpression.Parse(text, parameters, this, limits));
        _functions[name] = function;
        return function;
    }
}

internal static class ExprNames
{
    public static readonly string[] BuiltIn = ["min", "max", "abs", "int", "bool"];

    private static readonly HashSet<string> Reserved = new(StringComparer.Ordinal)
    {
        "and", "or", "not", "if", "else", "True", "False", "true", "false", "min", "max", "abs", "int", "bool",
    };

    public static bool IsReserved(string name) => Reserved.Contains(name);

    /// <summary>Why a name cannot be an input's or a definition's; null when it can.</summary>
    public static string? Problem(string name)
    {
        if (name.Length is 0 or > 32 || !(char.IsAsciiLetter(name[0]) || name[0] == '_') || !name.All(c => char.IsAsciiLetterOrDigit(c) || c == '_'))
            return "a name is 1 to 32 letters, digits and '_', and does not begin with a digit";
        return IsReserved(name) ? "that word belongs to the expression language" : null;
    }

    public static string Of(ExprType type) => type == ExprType.Bool ? "bool" : "int";

    public static string A(ExprType type) => type == ExprType.Bool ? "a bool" : "an int";
}

/// <summary>An expression read into a typed tree: it can be evaluated, and nothing else can be done with it.</summary>
public sealed class CheckedExpression
{
    private CheckedExpression(string text, ExprNode root, IReadOnlyList<ExprParameter> inputs, int nodes)
    {
        Text = text;
        Root = root;
        Inputs = inputs;
        Nodes = nodes;
    }

    public string Text { get; }
    public ExprNode Root { get; }
    public ExprType Type => Root.Type;
    public IReadOnlyList<ExprParameter> Inputs { get; }
    public int Nodes { get; }

    /// <summary>The expression written back with every operator's operands in brackets: how it was understood.</summary>
    public string Canonical => ExprPrinter.Show(Root);

    public static CheckedExpression Parse(string text, IReadOnlyList<ExprParameter> inputs, ExprLibrary? library = null, ExprLimits? limits = null)
    {
        limits ??= ExprLimits.Default;
        if (text.Length > limits.MaxChars)
            throw new ExprException(ExprFault.Limit, $"the expression is {text.Length} characters, above the limit of {limits.MaxChars}");
        if (inputs.Count > limits.MaxInputs)
            throw new ExprException(ExprFault.Limit, $"{inputs.Count} inputs, above the limit of {limits.MaxInputs}");
        var reader = new ExprReader(text, inputs, library, limits);
        var root = reader.Whole();
        return new CheckedExpression(text, root, inputs, reader.Nodes);
    }

    /// <summary>The value on one set of inputs, given in the order of <see cref="Inputs"/>.</summary>
    public ExprValue Evaluate(IReadOnlyList<ExprValue> values, ExprLimits? limits = null, CancellationToken cancel = default)
    {
        limits ??= ExprLimits.Default;
        if (values.Count != Inputs.Count)
            throw new ArgumentException($"{Inputs.Count} input(s) are declared, {values.Count} given", nameof(values));
        var env = new long[values.Count];
        for (int i = 0; i < env.Length; i++)
        {
            if (values[i].Type != Inputs[i].Type)
                throw new ExprException(ExprFault.Type, $"input {Inputs[i].Name} is {ExprNames.A(Inputs[i].Type)}, and was given {ExprNames.A(values[i].Type)}");
            if (Inputs[i].Outside(values[i].Raw) is { } outside)
                throw new ExprException(ExprFault.Range, $"input {outside}");
            env[i] = values[i].Raw;
        }
        return new ExprValue(Type, new ExprMachine(limits.MaxSteps, cancel).Run(Root, env));
    }
}

/// <summary>The grammar, read by hand. Types are checked as the tree is built.</summary>
internal sealed class ExprReader
{
    private enum Kind
    {
        Name, Number, Sign, End,
    }

    private readonly record struct Token(Kind Kind, string Text, int Pos);

    private static readonly string[] TwoCharSigns = ["<=", ">=", "==", "!=", "//", "**", "&&", "||", "<>"];

    private readonly string _text;
    private readonly List<Token> _tokens = [];
    private readonly Dictionary<string, int> _inputIndex = new(StringComparer.Ordinal);
    private readonly IReadOnlyList<ExprParameter> _inputs;
    private readonly ExprLibrary? _library;
    private readonly ExprLimits _limits;
    private int _at;
    private int _depth;

    public int Nodes { get; private set; }

    public ExprReader(string text, IReadOnlyList<ExprParameter> inputs, ExprLibrary? library, ExprLimits limits)
    {
        _text = text;
        _inputs = inputs;
        _library = library;
        _limits = limits;
        for (int i = 0; i < inputs.Count; i++)
            _inputIndex[inputs[i].Name] = i;
        Lex();
    }

    private void Lex()
    {
        int i = 0;
        while (i < _text.Length)
        {
            char c = _text[i];
            if (char.IsWhiteSpace(c))
            {
                i++;
                continue;
            }
            int start = i;
            if (char.IsAsciiLetter(c) || c == '_')
            {
                while (i < _text.Length && (char.IsAsciiLetterOrDigit(_text[i]) || _text[i] == '_'))
                    i++;
                _tokens.Add(new(Kind.Name, _text[start..i], start));
            }
            else if (char.IsAsciiDigit(c))
            {
                while (i < _text.Length && (char.IsAsciiLetterOrDigit(_text[i]) || _text[i] == '_' || (_text[i] == '.' && i + 1 < _text.Length && char.IsAsciiDigit(_text[i + 1]))))
                    i++;
                _tokens.Add(new(Kind.Number, _text[start..i], start));
            }
            else
            {
                string? two = i + 1 < _text.Length ? TwoCharSigns.FirstOrDefault(s => s[0] == c && s[1] == _text[i + 1]) : null;
                i += two?.Length ?? 1;
                _tokens.Add(new(Kind.Sign, two ?? c.ToString(), start));
            }
            if (_tokens.Count > 4 * _limits.MaxNodes)
                throw Fail(ExprFault.Limit, start, $"the expression has too many tokens for the limit of {_limits.MaxNodes} nodes");
        }
        _tokens.Add(new(Kind.End, "", _text.Length));
    }

    private Token Peek => _tokens[_at];

    private Token Next() => _tokens[_at++];

    private bool IsSign(string sign) => Peek.Kind == Kind.Sign && Peek.Text == sign;

    private bool IsWord(string word) => Peek.Kind == Kind.Name && Peek.Text == word;

    private static ExprException Fail(ExprFault fault, int position, string message) => new(fault, $"position {position}: {message}", position);

    private ExprNode Make(ExprOp op, ExprType type, int position, params ExprNode[] args) => Make(op, type, position, 0, null, null, args);

    private ExprNode Make(ExprOp op, ExprType type, int position, long value, string? name, ExprFunction? function, params ExprNode[] args)
    {
        if (++Nodes > _limits.MaxNodes)
            throw Fail(ExprFault.Limit, position, $"the expression has more than {_limits.MaxNodes} nodes; split it into definitions or simplify it");
        var node = new ExprNode(op, type, position, value, name, function, args);
        if (node.Height > _limits.MaxDepth)
            throw Fail(ExprFault.Limit, position, $"the expression is deeper than the limit of {_limits.MaxDepth}, counting the definitions it calls");
        return node;
    }

    private void Enter(int position)
    {
        if (++_depth > _limits.MaxNesting)
            throw Fail(ExprFault.Limit, position, $"the expression nests deeper than the limit of {_limits.MaxNesting}");
    }

    public ExprNode Whole()
    {
        if (Peek.Kind == Kind.End)
            throw Fail(ExprFault.Syntax, 0, "the expression is empty");
        var root = Conditional();
        if (Peek.Kind != Kind.End)
            throw Unexpected(Peek, afterOperand: true);
        return root;
    }

    private ExprNode Conditional()
    {
        Enter(Peek.Pos);
        var then = Or();
        if (IsWord("if"))
        {
            var word = Next();
            var condition = Or();
            if (!IsWord("else"))
                throw Fail(ExprFault.Syntax, Peek.Pos, "a conditional needs both branches: write `x if cond else y`");
            Next();
            var other = Conditional();
            if (condition.Type != ExprType.Bool)
                throw Fail(ExprFault.Type, word.Pos, $"the condition `{Short(condition)}` is an int; a condition must be a bool, for example `{Short(condition, wrap: true)} != 0`");
            if (then.Type != other.Type)
                throw Fail(ExprFault.Type, word.Pos,
                    $"the two branches differ: `{Short(then)}` is {ExprNames.A(then.Type)} and `{Short(other)}` is {ExprNames.A(other.Type)}; both must be the same type");
            then = Make(ExprOp.If, then.Type, word.Pos, condition, then, other);
        }
        _depth--;
        return then;
    }

    private ExprNode Or()
    {
        var left = And();
        while (IsWord("or"))
        {
            var word = Next();
            var right = And();
            left = Make(ExprOp.Or, ExprType.Bool, word.Pos, Bool(left, word, "left"), Bool(right, word, "right"));
        }
        return left;
    }

    private ExprNode And()
    {
        var left = Not();
        while (IsWord("and"))
        {
            var word = Next();
            var right = Not();
            left = Make(ExprOp.And, ExprType.Bool, word.Pos, Bool(left, word, "left"), Bool(right, word, "right"));
        }
        return left;
    }

    private ExprNode Not()
    {
        if (!IsWord("not"))
            return Comparison();
        var word = Next();
        Enter(word.Pos);
        var inner = Not();
        _depth--;
        return Make(ExprOp.Not, ExprType.Bool, word.Pos, Bool(inner, word, null));
    }

    private ExprNode Comparison()
    {
        var left = Sum();
        ExprNode? all = null;
        while (Peek.Kind == Kind.Sign && Peek.Text is "==" or "!=" or "<" or "<=" or ">" or ">=")
        {
            var sign = Next();
            var right = Sum();
            ExprNode one;
            if (sign.Text is "==" or "!=")
            {
                if (left.Type != right.Type)
                    throw Fail(ExprFault.Type, sign.Pos,
                        $"'{sign.Text}' compares {ExprNames.A(left.Type)} (`{Short(left)}`) with {ExprNames.A(right.Type)} (`{Short(right)}`); both sides must be the same type: " +
                        "int(flag) turns a bool into 0 or 1");
                one = Make(sign.Text == "==" ? ExprOp.Eq : ExprOp.Ne, ExprType.Bool, sign.Pos, left, right);
            }
            else
            {
                var op = sign.Text switch { "<" => ExprOp.Lt, "<=" => ExprOp.Le, ">" => ExprOp.Gt, _ => ExprOp.Ge };
                one = Make(op, ExprType.Bool, sign.Pos, Int(left, sign, "left"), Int(right, sign, "right"));
            }
            // a < b < c is (a < b) and (b < c), as in Python.
            all = all is null ? one : Make(ExprOp.And, ExprType.Bool, sign.Pos, all, one);
            left = right;
        }
        return all ?? left;
    }

    private ExprNode Sum()
    {
        var left = Product();
        while (Peek.Kind == Kind.Sign && Peek.Text is "+" or "-")
        {
            var sign = Next();
            var right = Product();
            left = Make(sign.Text == "+" ? ExprOp.Add : ExprOp.Sub, ExprType.Int, sign.Pos, Int(left, sign, "left"), Int(right, sign, "right"));
        }
        return left;
    }

    private ExprNode Product()
    {
        var left = Unary();
        while (Peek.Kind == Kind.Sign && Peek.Text is "*" or "//" or "%")
        {
            var sign = Next();
            var right = Unary();
            var op = sign.Text switch { "*" => ExprOp.Mul, "//" => ExprOp.FloorDiv, _ => ExprOp.Mod };
            left = Make(op, ExprType.Int, sign.Pos, Int(left, sign, "left"), Int(right, sign, "right"));
        }
        return left;
    }

    private ExprNode Unary()
    {
        if (!(Peek.Kind == Kind.Sign && Peek.Text is "-" or "+"))
            return Atom();
        var sign = Next();
        // The one literal that has no positive twin.
        if (sign.Text == "-" && Peek.Kind == Kind.Number && Peek.Text.Replace("_", "") == "9223372036854775808")
        {
            Next();
            return Make(ExprOp.Const, ExprType.Int, sign.Pos, long.MinValue, null, null);
        }
        Enter(sign.Pos);
        var inner = Unary();
        _depth--;
        Int(inner, sign, null);
        return sign.Text == "+" ? inner : Make(ExprOp.Neg, ExprType.Int, sign.Pos, inner);
    }

    private ExprNode Atom()
    {
        var t = Next();
        switch (t.Kind)
        {
            case Kind.Number:
                return Number(t);
            case Kind.Sign when t.Text == "(":
            {
                Enter(t.Pos);
                var inner = Conditional();
                if (!IsSign(")"))
                    throw Peek.Kind == Kind.End
                        ? Fail(ExprFault.Syntax, Peek.Pos, $"the '(' at position {t.Pos} is never closed: add ')'")
                        : Unexpected(Peek, afterOperand: true);
                Next();
                _depth--;
                return inner;
            }
            case Kind.Name:
                break;
            default:
                _at--;
                throw Unexpected(t, afterOperand: false);
        }

        switch (t.Text)
        {
            case "True" or "true":
                return Make(ExprOp.Const, ExprType.Bool, t.Pos, 1, null, null);
            case "False" or "false":
                return Make(ExprOp.Const, ExprType.Bool, t.Pos, 0, null, null);
            case "and" or "or" or "else":
                throw Fail(ExprFault.Syntax, t.Pos, $"'{t.Text}' has nothing before it: a value is missing here");
            case "if":
                throw Fail(ExprFault.Syntax, t.Pos, "a conditional is written `x if cond else y`, with the value first");
            case "not":
                throw Fail(ExprFault.Syntax, t.Pos, "put brackets around the negation here: `(not x)`");
        }
        if (IsSign("("))
            return Call(t);
        if (_inputIndex.TryGetValue(t.Text, out int index))
            return Make(ExprOp.Input, _inputs[index].Type, t.Pos, index, t.Text, null);
        if (ExprNames.BuiltIn.Contains(t.Text) || (_library?.TryGet(t.Text, out _) ?? false))
            throw Fail(ExprFault.Syntax, t.Pos, $"'{t.Text}' is a function: call it with arguments, `{t.Text}(…)`");
        throw Fail(ExprFault.Name, t.Pos, $"unknown name '{t.Text}'; " +
            (_inputs.Count == 0 ? "no inputs were given, so only numbers, True and False can be used" : $"the inputs are {string.Join(", ", _inputs.Select(p => p.Name))}"));
    }

    private ExprNode Number(Token t)
    {
        string digits = t.Text.Replace("_", "");
        if (!digits.All(char.IsAsciiDigit))
            throw Fail(ExprFault.Syntax, t.Pos, t.Text.Contains('.') || t.Text.Contains('e', StringComparison.OrdinalIgnoreCase)
                ? $"'{t.Text}' is not a whole number; only integers are supported: scale the amounts (work in pence, not pounds) and divide with //"
                : $"'{t.Text}' is not a number; write decimal digits only, and put * between a number and a name");
        if (!long.TryParse(digits, NumberStyles.None, CultureInfo.InvariantCulture, out long value))
            throw Fail(ExprFault.Overflow, t.Pos, $"{t.Text} does not fit a 64-bit integer (the largest is {long.MaxValue})");
        return Make(ExprOp.Const, ExprType.Int, t.Pos, value, null, null);
    }

    private ExprNode Call(Token name)
    {
        var open = Next();
        Enter(open.Pos);
        var args = new List<ExprNode>();
        if (!IsSign(")"))
        {
            while (true)
            {
                args.Add(Conditional());
                if (IsSign(","))
                {
                    Next();
                    continue;
                }
                if (IsSign(")"))
                    break;
                throw Peek.Kind == Kind.End
                    ? Fail(ExprFault.Syntax, Peek.Pos, $"the '(' of {name.Text} at position {open.Pos} is never closed: add ')'")
                    : Unexpected(Peek, afterOperand: true);
            }
        }
        Next();
        _depth--;

        void Count(int n, string what)
        {
            if (args.Count != n)
                throw Fail(ExprFault.Type, name.Pos, $"{name.Text} takes {what}, and was given {args.Count}");
        }
        switch (name.Text)
        {
            case "min" or "max":
                if (args.Count < 2)
                    throw Fail(ExprFault.Type, name.Pos, $"{name.Text} takes two or more ints, and was given {args.Count}");
                for (int i = 0; i < args.Count; i++)
                    Int(args[i], name, $"argument {i + 1}");
                return Make(name.Text == "min" ? ExprOp.Min : ExprOp.Max, ExprType.Int, name.Pos, args.ToArray());
            case "abs":
                Count(1, "one int");
                return Make(ExprOp.Abs, ExprType.Int, name.Pos, Int(args[0], name, "argument 1"));
            case "int":
                Count(1, "one value");
                return args[0].Type == ExprType.Int ? args[0] : Make(ExprOp.ToInt, ExprType.Int, name.Pos, args[0]);
            case "bool":
                Count(1, "one value");
                return args[0].Type == ExprType.Bool ? args[0] : Make(ExprOp.ToBool, ExprType.Bool, name.Pos, args[0]);
        }
        if (_library is null || !_library.TryGet(name.Text, out var function))
        {
            var known = ExprNames.BuiltIn.Concat(_library?.Functions.Select(f => f.Name) ?? []);
            string hint = name.Text switch
            {
                "sum" => "; add the values with +",
                "pow" => "; write the multiplication out",
                "round" or "floor" or "ceil" => "; only integers exist here: // already rounds down, and -(-a // b) rounds up",
                "len" or "range" or "sorted" or "any" or "all" => "; there are no lists here",
                _ => "",
            };
            throw Fail(ExprFault.Name, name.Pos, $"unknown function '{name.Text}'; the functions are {string.Join(", ", known)}{hint}");
        }
        if (args.Count != function.Parameters.Count)
            throw Fail(ExprFault.Type, name.Pos, $"{function.Signature} takes {function.Parameters.Count} argument(s), and was given {args.Count}");
        for (int i = 0; i < args.Count; i++)
        {
            if (args[i].Type != function.Parameters[i].Type)
                throw Fail(ExprFault.Type, name.Pos,
                    $"argument {i + 1} of {function.Signature} must be {ExprNames.A(function.Parameters[i].Type)}, and `{Short(args[i])}` is {ExprNames.A(args[i].Type)}");
        }
        return Make(ExprOp.Call, function.Result, name.Pos, 0, name.Text, function, args.ToArray());
    }

    private ExprNode Int(ExprNode node, Token by, string? side)
    {
        if (node.Type == ExprType.Int)
            return node;
        string shown = Short(node);
        throw Fail(ExprFault.Type, by.Pos, $"'{by.Text}' needs {(side is null ? "an int" : "ints")}, but {Which(side)} `{shown}` is a bool; " +
            $"write int({shown}) to count True as 1 and False as 0");
    }

    private ExprNode Bool(ExprNode node, Token by, string? side)
    {
        if (node.Type == ExprType.Bool)
            return node;
        throw Fail(ExprFault.Type, by.Pos, $"'{by.Text}' needs {(side is null ? "a bool" : "bools")}, but {Which(side)} `{Short(node)}` is an int; " +
            $"compare it, for example `{Short(node, wrap: true)} != 0`");
    }

    private static string Which(string? side) => side switch
    {
        null => "its operand",
        "left" or "right" => $"its {side} operand",
        _ => side,
    };

    private static string Short(ExprNode node, bool wrap = false)
    {
        string text = wrap ? ExprPrinter.Wrapped(node) : ExprPrinter.Show(node);
        return text.Length <= 60 ? text : text[..57] + "…";
    }

    private ExprException Unexpected(Token t, bool afterOperand)
    {
        if (t.Kind == Kind.End)
            return Fail(ExprFault.Syntax, t.Pos, "the expression ends too early: a value is missing at the end");
        string? hint = t.Text switch
        {
            "/" => "'/' would give a fraction; use // for whole-number division (it rounds down)",
            "**" => "'**' is not supported; write the multiplication out, for example x * x",
            "&&" or "&" => $"write `and`, not '{t.Text}'",
            "||" or "|" => $"write `or`, not '{t.Text}'",
            "!" => "write `not x`, or != to compare",
            "<>" => "write != for 'not equal'",
            "=" => "'=' is not allowed: write == to compare, and send the expression alone, with no 'name =' before it",
            "?" or ":" => "a conditional is written `x if cond else y`",
            "`" or "\"" or "'" => "send the expression alone, without quotes or code fences",
            "[" or "]" or "{" or "}" => "there are no lists or sets here; use min(…), max(…) or write the cases out",
            "." => "only whole numbers and plain names are supported",
            ";" => "send one expression, not statements",
            "," when afterOperand => "a ',' belongs only between a function's arguments; write large numbers without separators (1000000 or 1_000_000)",
            ")" => afterOperand ? "this ')' closes nothing: remove it, or add the '(' it belongs to" : "a value is missing before this ')'",
            _ => null,
        };
        if (hint is not null)
            return Fail(ExprFault.Syntax, t.Pos, hint);
        if (afterOperand && t.Kind is Kind.Name or Kind.Number || (afterOperand && t.Text == "("))
            return Fail(ExprFault.Syntax, t.Pos, $"unexpected '{t.Text}': an operator is missing before it (write * to multiply)");
        return Fail(ExprFault.Syntax, t.Pos, $"unexpected '{t.Text}'");
    }
}

/// <summary>A tree written back in the grammar, with every operator's operands in brackets.</summary>
public static class ExprPrinter
{
    public static string Show(ExprNode n) => n.Op switch
    {
        ExprOp.Const => n.Type == ExprType.Bool ? (n.Value != 0 ? "True" : "False") : n.Value.ToString(CultureInfo.InvariantCulture),
        ExprOp.Input => n.Name!,
        ExprOp.Neg => "-" + Wrapped(n.Args[0]),
        ExprOp.Not => "not " + Wrapped(n.Args[0]),
        ExprOp.If => $"{Wrapped(n.Args[1])} if {Wrapped(n.Args[0])} else {Wrapped(n.Args[2])}",
        ExprOp.Min => Called("min", n),
        ExprOp.Max => Called("max", n),
        ExprOp.Abs => Called("abs", n),
        ExprOp.ToInt => Called("int", n),
        ExprOp.ToBool => Called("bool", n),
        ExprOp.Call => Called(n.Name!, n),
        _ => $"{Wrapped(n.Args[0])} {Sign(n.Op)} {Wrapped(n.Args[1])}",
    };

    internal static string Wrapped(ExprNode n) =>
        n.Op is ExprOp.Input or ExprOp.Min or ExprOp.Max or ExprOp.Abs or ExprOp.ToInt or ExprOp.ToBool or ExprOp.Call || (n.Op == ExprOp.Const && n.Value >= 0)
            ? Show(n)
            : "(" + Show(n) + ")";

    private static string Called(string name, ExprNode n) => name + "(" + string.Join(", ", n.Args.Select(Show)) + ")";

    internal static string Sign(ExprOp op) => op switch
    {
        ExprOp.Add => "+", ExprOp.Sub => "-", ExprOp.Mul => "*", ExprOp.FloorDiv => "//", ExprOp.Mod => "%",
        ExprOp.Eq => "==", ExprOp.Ne => "!=", ExprOp.Lt => "<", ExprOp.Le => "<=", ExprOp.Gt => ">", ExprOp.Ge => ">=",
        ExprOp.And => "and", ExprOp.Or => "or",
        _ => throw new InvalidOperationException(op.ToString()),
    };
}
