using System.Globalization;

namespace Amql.Entail;

/// <summary>A source error, with the line it came from.</summary>
public sealed class EntailException : Exception
{
    public EntailException(string message) : base(message) { }
    public EntailException(int line, string message) : base($"line {line}: {message}") { }
}

internal enum Tok { Id, Num, Str, Sym, Newline, Eof }

internal readonly record struct Token(Tok Kind, string Text, int Line);

/// <summary>Splits Entail source into tokens. Identifiers may carry
/// <c>{param}</c> templates, which expand when a <c>def</c> is called.</summary>
internal static class EntailLexer
{
    private static readonly string[] Symbols =
    {
        "<-", ">=", "<=", "==", "!=", "+", "-", "*", "/", "^", "(", ")", "[", "]", ",", ":", "=", "<", ">",
    };

    /// <summary>Stands in for a literal brace until templates have expanded.</summary>
    public const char Brace = '\uE000';

    private static string Unescape(string text) => text
        .Replace("\\n", "\n", StringComparison.Ordinal)
        .Replace("\\q", "\"", StringComparison.Ordinal)
        .Replace("\\t", "\t", StringComparison.Ordinal)
        .Replace("\\r", "\r", StringComparison.Ordinal)
        .Replace("\\{", Brace.ToString(), StringComparison.Ordinal)
        .Replace("\\e", "\\", StringComparison.Ordinal);

    public static List<Token> Lex(string source)
    {
        var tokens = new List<Token>();
        int line = 1, i = 0;
        while (i < source.Length)
        {
            char c = source[i];
            if (c == '\n')
            {
                tokens.Add(new Token(Tok.Newline, "\n", line++));
                i++;
            }
            else if (char.IsWhiteSpace(c))
            {
                i++;
            }
            else if (c == '#')
            {
                while (i < source.Length && source[i] != '\n')
                {
                    i++;
                }
            }
            else if (c == '"')
            {
                int end = source.IndexOf('"', i + 1);
                if (end < 0)
                {
                    throw new EntailException(line, "unterminated string");
                }
                tokens.Add(new Token(Tok.Str, Unescape(source[(i + 1)..end]), line));
                i = end + 1;
            }
            else if (char.IsDigit(c))
            {
                int start = i;
                while (i < source.Length && (char.IsDigit(source[i]) ||
                       (source[i] == '.' && i + 1 < source.Length && char.IsDigit(source[i + 1]))))
                {
                    i++;
                }
                tokens.Add(new Token(Tok.Num, source[start..i], line));
            }
            else if (char.IsLetter(c) || c == '_' || c == '{')
            {
                int start = i;
                while (i < source.Length && (char.IsLetterOrDigit(source[i]) || source[i] is '_' or '{' or '}'))
                {
                    i++;
                }
                tokens.Add(new Token(Tok.Id, source[start..i], line));
            }
            else
            {
                int at = i;
                var symbol = Symbols.FirstOrDefault(s => string.CompareOrdinal(source, at, s, 0, s.Length) == 0)
                    ?? throw new EntailException(line, $"unexpected character '{c}'");
                tokens.Add(new Token(Tok.Sym, symbol, line));
                i += symbol.Length;
            }
        }
        tokens.Add(new Token(Tok.Newline, "\n", line));
        tokens.Add(new Token(Tok.Eof, string.Empty, line));
        return tokens;
    }
}

// ── syntax tree ─────────────────────────────────────────────────────────────

internal abstract record Expr(int Line);
internal sealed record NumExpr(double Value, int Line) : Expr(Line);
internal sealed record RefExpr(string Name, IReadOnlyList<Expr> Index, int Line) : Expr(Line);
internal sealed record BinExpr(char Op, Expr Left, Expr Right, int Line) : Expr(Line);
internal sealed record NegExpr(Expr Inner, int Line) : Expr(Line);
internal sealed record SumExpr(string Var, Expr From, Expr To, Expr Body, int Line) : Expr(Line);
internal sealed record MinExpr(Expr Left, Expr Right, int Line) : Expr(Line);
internal sealed record FloorExpr(Expr Inner, int Line) : Expr(Line);

/// <summary>An argument of a text function: a quoted text, or the name of one (a loop's token,
/// one of its groups, or a text constant).</summary>
internal sealed record TextArg(string? Quoted, string? Name);

/// <summary>A number read from a text, while the program expands: <c>len</c>, <c>code</c>,
/// <c>find</c>, <c>hex</c>, <c>matches</c>, or <c>count</c> of the vocabulary's tokens that match.</summary>
internal sealed record TextFnExpr(string Fn, IReadOnlyList<TextArg> Texts, IReadOnlyList<Expr> Numbers, int Line) : Expr(Line);

/// <summary><c>for VAR in FROM to TO:</c> in front of a <c>when</c> item: the item once for each value.</summary>
internal sealed record CondEach(string Var, Expr From, Expr To);

/// <summary>One item of a <c>when</c> list: a fact, its negation, or a
/// threshold on a whole-number sum, or, with <c>Each</c>, one of those for each value of a variable.</summary>
internal sealed record Cond(Expr Value, string? Compare, Expr? Bound, bool Negated, int Line, CondEach? Each = null);

internal abstract record Stmt(int Line);
internal sealed record ProgramStmt(string Name, int Line) : Stmt(Line);
/// <summary>A constant: a number, or a text (<c>Text</c>, with <c>Value</c> null) that
/// <c>{NAME}</c> spells inside a quoted string.</summary>
internal sealed record ConstStmt(string Name, Expr? Value, int Line, string? Text = null) : Stmt(Line);
internal sealed record StateDecl(string Name, IReadOnlyList<Expr> Dims, Expr? Scale);
internal sealed record StateStmt(IReadOnlyList<StateDecl> Decls, int Line) : Stmt(Line);
internal sealed record LetStmt(RefExpr Target, Expr Value, int Line) : Stmt(Line);
internal sealed record TokenStmt(IReadOnlyList<string> Texts, IReadOnlyList<(RefExpr Lane, Expr Value)> Means, int Line) : Stmt(Line);
internal sealed record ForStmt(string Var, Expr From, Expr To, IReadOnlyList<Stmt> Body, int Line) : Stmt(Line);
/// <summary><c>for token VAR matching "PATTERN" [longest first] [at INDEX]</c>: the body once for
/// each token of the partner's vocabulary whose whole text the pattern matches.</summary>
internal sealed record ForTokenStmt(string Var, string Pattern, bool Longest, string? Index, IReadOnlyList<Stmt> Body, int Line) : Stmt(Line);
internal sealed record IfStmt(Expr Left, string Compare, Expr Right, IReadOnlyList<Stmt> Then, IReadOnlyList<Stmt> Else, int Line) : Stmt(Line);
internal sealed record DefStmt(string Name, IReadOnlyList<string> Params, IReadOnlyList<Stmt> Body, int Line) : Stmt(Line);
internal sealed record CallStmt(string Name, IReadOnlyList<Expr> Args, int Line) : Stmt(Line);
internal sealed record AttendStmt(Expr? Offset, string? Pointer, IReadOnlyList<Stmt> Body, int Line) : Stmt(Line);
internal sealed record CopyStmt(RefExpr Target, Expr Source, int Line) : Stmt(Line);
internal sealed record EntailStmt(RefExpr Target, Expr? Value, IReadOnlyList<Cond> When, int Line) : Stmt(Line);
/// <summary><c>emit</c>: one token, the end of the answer (a null text), or, with <c>Phrase</c>, a
/// text of any length, said token after token in the partner's own spelling.</summary>
internal sealed record EmitStmt(string? Text, RefExpr Lane, int Line, bool Phrase = false) : Stmt(Line);
/// <summary><c>only</c> or <c>forbid</c>: the texts listed, or with <c>Matching</c> every token of the
/// partner's vocabulary that one of the patterns listed matches.</summary>
internal sealed record MaskStmt(bool Allow, IReadOnlyList<string> Texts, RefExpr Lane, int Line, bool Matching = false) : Stmt(Line);
internal sealed record VoteStmt(string Text, Expr Value, int Line) : Stmt(Line);
internal sealed record PreferStmt(string Text, Expr Threshold, bool TimesPrior, bool Strict, RefExpr Lane, int Line) : Stmt(Line);
internal sealed record CarryStmt(RefExpr Target, RefExpr Source, int Line) : Stmt(Line);
internal sealed record RepeatStmt(RefExpr Target, Expr Span, Expr? Times, RefExpr? Within, int Line) : Stmt(Line);
internal sealed record RepeatBanStmt(Expr Span, RefExpr Lane, int Line) : Stmt(Line);

/// <summary>Recursive-descent parser for the statement forms of Entail.</summary>
internal sealed class EntailParser
{
    private readonly List<Token> _tokens;
    private int _at;

    private EntailParser(List<Token> tokens) => _tokens = tokens;

    public static IReadOnlyList<Stmt> Parse(string source) =>
        new EntailParser(EntailLexer.Lex(source)).Block(topLevel: true);

    private Token Peek => _tokens[_at];
    private Token Next() => _tokens[_at++];
    private bool IsSym(string s) => Peek.Kind == Tok.Sym && Peek.Text == s;
    private bool IsWord(string s) => Peek.Kind == Tok.Id && Peek.Text == s;

    private bool AcceptSym(string s)
    {
        if (IsSym(s))
        {
            _at++;
            return true;
        }
        return false;
    }

    private bool AcceptWord(string s)
    {
        if (IsWord(s))
        {
            _at++;
            return true;
        }
        return false;
    }

    private void ExpectSym(string s)
    {
        if (!AcceptSym(s))
        {
            throw new EntailException(Peek.Line, $"expected '{s}', found '{Peek.Text.Trim()}'");
        }
    }

    private void ExpectWord(string s)
    {
        if (!AcceptWord(s))
        {
            throw new EntailException(Peek.Line, $"expected '{s}', found '{Peek.Text.Trim()}'");
        }
    }

    private string Identifier()
    {
        if (Peek.Kind != Tok.Id)
        {
            throw new EntailException(Peek.Line, $"expected a name, found '{Peek.Text.Trim()}'");
        }
        return Next().Text;
    }

    private void EndOfLine()
    {
        if (Peek.Kind != Tok.Newline && Peek.Kind != Tok.Eof)
        {
            throw new EntailException(Peek.Line, $"unexpected '{Peek.Text}' at the end of a statement");
        }
    }

    private void SkipNewlines()
    {
        while (Peek.Kind == Tok.Newline)
        {
            _at++;
        }
    }

    private List<Stmt> Block(bool topLevel = false, bool stopAtElse = false)
    {
        var body = new List<Stmt>();
        while (true)
        {
            SkipNewlines();
            if (Peek.Kind == Tok.Eof)
            {
                if (!topLevel)
                {
                    throw new EntailException(Peek.Line, "missing 'end'");
                }
                return body;
            }
            if (IsWord("end") && !topLevel)
            {
                return body;
            }
            if (stopAtElse && IsWord("else"))
            {
                return body;
            }
            body.Add(Statement());
        }
    }

    private Stmt Statement()
    {
        int line = Peek.Line;
        if (AcceptWord("program"))
        {
            var name = Identifier();
            EndOfLine();
            return new ProgramStmt(name, line);
        }
        if (AcceptWord("const"))
        {
            var name = Identifier();
            ExpectSym("=");
            if (Peek.Kind == Tok.Str)
            {
                var text = Next().Text;
                EndOfLine();
                return new ConstStmt(name, null, line, text);
            }
            var value = Expression();
            EndOfLine();
            return new ConstStmt(name, value, line);
        }
        if (AcceptWord("state"))
        {
            var decls = new List<StateDecl>();
            do
            {
                SkipNewlines();
                var name = Identifier();
                var dims = new List<Expr>();
                while (AcceptSym("["))
                {
                    dims.Add(Expression());
                    ExpectSym("]");
                }
                Expr? scale = AcceptWord("scale") ? Expression() : null;
                decls.Add(new StateDecl(name, dims, scale));
            }
            while (AcceptSym(","));
            EndOfLine();
            return new StateStmt(decls, line);
        }
        if (AcceptWord("let"))
        {
            var target = Reference();
            ExpectSym("=");
            var value = Expression();
            EndOfLine();
            return new LetStmt(target, value, line);
        }
        if (AcceptWord("token"))
        {
            var texts = new List<string>();
            do
            {
                SkipNewlines();
                if (Peek.Kind != Tok.Str)
                {
                    throw new EntailException(line, "token expects a quoted string");
                }
                texts.Add(Next().Text);
            }
            while (AcceptSym(","));
            ExpectWord("means");
            var means = new List<(RefExpr, Expr)>();
            do
            {
                var lane = Reference();
                ExpectSym("=");
                means.Add((lane, Expression()));
            }
            while (AcceptSym(","));
            EndOfLine();
            return new TokenStmt(texts, means, line);
        }
        // for token VAR matching "PATTERN" [longest first] [at INDEX]. A loop variable may itself be
        // called token, so this is one only when a name and `matching` follow.
        if (IsWord("for") && _tokens[_at + 1] is { Kind: Tok.Id, Text: "token" } &&
            _tokens[_at + 2].Kind == Tok.Id && _tokens[_at + 3] is { Kind: Tok.Id, Text: "matching" })
        {
            _at += 2;
            var name = Identifier();
            ExpectWord("matching");
            if (Peek.Kind != Tok.Str)
            {
                throw new EntailException(line, "for token ... matching expects a quoted pattern");
            }
            var pattern = Next().Text;
            bool longest = false;
            if (AcceptWord("longest"))
            {
                ExpectWord("first");
                longest = true;
            }
            string? index = AcceptWord("at") ? Identifier() : null;
            EndOfLine();
            var body = Block();
            ExpectWord("end");
            return new ForTokenStmt(name, pattern, longest, index, body, line);
        }
        if (AcceptWord("for"))
        {
            var name = Identifier();
            ExpectWord("in");
            var from = Expression();
            ExpectWord("to");
            var to = Expression();
            EndOfLine();
            var body = Block();
            ExpectWord("end");
            return new ForStmt(name, from, to, body, line);
        }
        if (AcceptWord("if"))
        {
            var left = Expression();
            // A value alone (`if matches(T, "x")`) is a comparison with 0: it holds unless it is 0.
            string compare = "!=";
            Expr right = new NumExpr(0, line);
            if (Peek.Kind == Tok.Sym && Peek.Text is "<" or ">" or "<=" or ">=" or "==" or "!=")
            {
                compare = Next().Text;
                right = Expression();
            }
            else if (Peek.Kind != Tok.Newline)
            {
                throw new EntailException(line, "if expects a comparison");
            }
            EndOfLine();
            var then = Block(stopAtElse: true);
            var otherwise = new List<Stmt>();
            if (AcceptWord("else"))
            {
                otherwise = Block();
            }
            ExpectWord("end");
            return new IfStmt(left, compare, right, then, otherwise, line);
        }
        if (AcceptWord("def"))
        {
            var name = Identifier();
            ExpectSym("(");
            var parameters = new List<string>();
            if (!IsSym(")"))
            {
                do
                {
                    parameters.Add(Identifier());
                }
                while (AcceptSym(","));
            }
            ExpectSym(")");
            EndOfLine();
            var body = Block();
            ExpectWord("end");
            return new DefStmt(name, parameters, body, line);
        }
        if (AcceptWord("call"))
        {
            var name = Identifier();
            ExpectSym("(");
            var args = new List<Expr>();
            if (!IsSym(")"))
            {
                do
                {
                    args.Add(Expression());
                }
                while (AcceptSym(","));
            }
            ExpectSym(")");
            EndOfLine();
            return new CallStmt(name, args, line);
        }
        if (AcceptWord("attend"))
        {
            ExpectWord("back");
            Expr? offset = null;
            string? pointer = null;
            if (AcceptWord("by"))
            {
                pointer = Identifier();
            }
            else
            {
                offset = Expression();
            }
            EndOfLine();
            var body = Block();
            ExpectWord("end");
            return new AttendStmt(offset, pointer, body, line);
        }
        if (AcceptWord("entail"))
        {
            var target = Reference();
            Expr? value = AcceptSym("=") ? Expression() : null;
            var when = new List<Cond>();
            if (AcceptWord("when"))
            {
                do
                {
                    SkipNewlines();
                    when.Add(Condition());
                }
                while (AcceptSym(","));
            }
            EndOfLine();
            if (value is null && when.Count == 0)
            {
                throw new EntailException(line, "entail needs a value or a 'when' list");
            }
            return new EntailStmt(target, value, when, line);
        }
        if (AcceptWord("emit"))
        {
            string? text = null;
            // emit phrase "TEXT" when LANE: a text of any length, said token after token.
            bool phrase = IsWord("phrase") && _tokens[_at + 1].Kind == Tok.Str;
            if (phrase)
            {
                _at++;
            }
            if (phrase || !AcceptWord("end"))
            {
                if (Peek.Kind != Tok.Str)
                {
                    throw new EntailException(line, "emit expects a quoted token, 'phrase' and a quoted text, or 'end'");
                }
                text = Next().Text;
            }
            ExpectWord("when");
            var lane = Reference();
            EndOfLine();
            return new EmitStmt(text, lane, line, phrase);
        }

        // forbid repeat N when LANE: rules out the token that followed the latest earlier
        // run of the last N tokens, so a text that has begun to copy itself cannot go on.
        if (IsWord("forbid") && _tokens[_at + 1].Kind == Tok.Id && _tokens[_at + 1].Text == "repeat")
        {
            _at += 2;
            var span = Expression();
            ExpectWord("when");
            var lane = Reference();
            EndOfLine();
            return new RepeatBanStmt(span, lane, line);
        }

        bool only = AcceptWord("only");
        if (only || AcceptWord("forbid"))
        {
            // only/forbid matching "PATTERN", ...: every token of the vocabulary a pattern matches.
            bool matching = IsWord("matching") && _tokens[_at + 1].Kind == Tok.Str;
            if (matching)
            {
                _at++;
            }
            var texts = new List<string>();
            do
            {
                SkipNewlines();
                if (Peek.Kind != Tok.Str)
                {
                    throw new EntailException(line, matching ? "only/forbid matching expect quoted patterns" : "only and forbid expect quoted tokens");
                }
                texts.Add(Next().Text);
            }
            while (AcceptSym(","));
            ExpectWord("when");
            var lane = Reference();
            EndOfLine();
            return new MaskStmt(only, texts, lane, line, matching);
        }

        // carry DEST from SOURCE: DEST starts each token at SOURCE's final
        // value after the previous token. A state may itself be called carry,
        // so this is a carry statement only when a name follows.
        if (IsWord("carry") && _tokens[_at + 1].Kind == Tok.Id)
        {
            _at++;
            var target = Reference();
            ExpectWord("from");
            var carried = Reference();
            EndOfLine();
            return new CarryStmt(target, carried, line);
        }

        // repeat DEST over N [times K] [within LANE]: DEST is 1 at a token when the N tokens
        // ending there were seen, in that order, at least K times (1 by default) earlier in the
        // text; within LANE, only runs written where LANE was set (read as the token arrives, so
        // a token's or a carried lane) count. A state may be called repeat, so this is one only
        // when a name follows.
        if (IsWord("repeat") && _tokens[_at + 1].Kind == Tok.Id)
        {
            _at++;
            var target = Reference();
            ExpectWord("over");
            var span = Expression();
            var times = AcceptWord("times") ? Expression() : null;
            var within = AcceptWord("within") ? Reference() : null;
            EndOfLine();
            return new RepeatStmt(target, span, times, within, line);
        }

        // prefer "TEXT" at P [times prior] when LANE: say TEXT if the host gives it at
        // least P, or at least P times what it gives TEXT with the latest message blanked.
        // decide is the same, and below the threshold it also rules TEXT out.
        // A state may be called either, so this is one only when a quoted token follows.
        if ((IsWord("prefer") || IsWord("decide")) && _tokens[_at + 1].Kind == Tok.Str)
        {
            bool strict = IsWord("decide");
            _at++;
            var text = Next().Text;
            ExpectWord("at");
            var threshold = Expression();
            bool timesPrior = AcceptWord("times");
            if (timesPrior)
            {
                ExpectWord("prior");
            }
            ExpectWord("when");
            var lane = Reference();
            EndOfLine();
            return new PreferStmt(text, threshold, timesPrior, strict, lane, line);
        }

        if (AcceptWord("vote"))
        {
            if (Peek.Kind != Tok.Str)
            {
                throw new EntailException(line, "vote expects a quoted token");
            }
            var text = Next().Text;
            ExpectWord("by");
            var value = Expression();
            EndOfLine();
            return new VoteStmt(text, value, line);
        }

        // Inside an attend block: dst <- source.
        var dst = Reference();
        ExpectSym("<-");
        var source = Expression();
        EndOfLine();
        return new CopyStmt(dst, source, line);
    }

    private Cond Condition()
    {
        int line = Peek.Line;
        // for VAR in FROM to TO: ITEM, the item once for each value
        if (IsWord("for") && _tokens[_at + 1].Kind == Tok.Id && _tokens[_at + 2] is { Kind: Tok.Id, Text: "in" })
        {
            _at++;
            var name = Identifier();
            ExpectWord("in");
            var from = Expression();
            ExpectWord("to");
            var to = Expression();
            ExpectSym(":");
            var inner = Condition();
            if (inner.Each is not null)
            {
                throw new EntailException(line, "a when item takes one 'for'");
            }
            return inner with { Each = new CondEach(name, from, to) };
        }
        bool negated = AcceptWord("not");
        var value = Expression();
        if (Peek.Kind == Tok.Sym && Peek.Text is ">=" or "<=" or "==" or "<" or ">")
        {
            var compare = Next().Text;
            var bound = Expression();
            return new Cond(value, compare, bound, negated, line);
        }
        return new Cond(value, null, null, negated, line);
    }

    private RefExpr Reference()
    {
        int line = Peek.Line;
        var name = Identifier();
        var index = new List<Expr>();
        while (AcceptSym("["))
        {
            index.Add(Expression());
            ExpectSym("]");
        }
        return new RefExpr(name, index, line);
    }

    private Expr Expression()
    {
        var left = Product();
        while (IsSym("+") || IsSym("-"))
        {
            var op = Next();
            left = new BinExpr(op.Text[0], left, Product(), op.Line);
        }
        return left;
    }

    private Expr Product()
    {
        var left = Unary();
        while (IsSym("*") || IsSym("/"))
        {
            var op = Next();
            left = new BinExpr(op.Text[0], left, Unary(), op.Line);
        }
        return left;
    }

    private Expr Unary()
    {
        if (IsSym("-"))
        {
            int line = Next().Line;
            return new NegExpr(Unary(), line);
        }
        return Power();
    }

    private Expr Power()
    {
        var left = Atom();
        if (IsSym("^"))
        {
            var op = Next();
            return new BinExpr('^', left, Unary(), op.Line);
        }
        return left;
    }

    private Expr Atom()
    {
        int line = Peek.Line;
        if (Peek.Kind == Tok.Num)
        {
            return new NumExpr(double.Parse(Next().Text, CultureInfo.InvariantCulture), line);
        }
        if (AcceptSym("("))
        {
            if (AcceptWord("sum"))
            {
                var name = Identifier();
                ExpectWord("in");
                var from = Expression();
                ExpectWord("to");
                var to = Expression();
                ExpectSym(":");
                var body = Expression();
                ExpectSym(")");
                return new SumExpr(name, from, to, body, line);
            }
            var inner = Expression();
            ExpectSym(")");
            return inner;
        }
        if (IsWord("min"))
        {
            Next();
            ExpectSym("(");
            var left = Expression();
            ExpectSym(",");
            var right = Expression();
            ExpectSym(")");
            return new MinExpr(left, right, line);
        }
        if (IsWord("floor"))
        {
            Next();
            ExpectSym("(");
            var inner = Expression();
            ExpectSym(")");
            return new FloorExpr(inner, line);
        }
        // A name followed by a bracket is a function: a state is never called.
        if (Peek.Kind == Tok.Id && _tokens[_at + 1] is { Kind: Tok.Sym, Text: "(" } && TextFunctions.TryGetValue(Peek.Text, out var shape))
        {
            var fn = Next().Text;
            ExpectSym("(");
            var texts = new List<TextArg>();
            var numbers = new List<Expr>();
            for (int i = 0; i < shape.Length; i++)
            {
                if (i > 0)
                {
                    if (shape[i] == '?' && IsSym(")"))
                    {
                        break;
                    }
                    ExpectSym(",");
                }
                if (shape[i] == 't')
                {
                    texts.Add(Peek.Kind == Tok.Str ? new TextArg(Next().Text, null) : new TextArg(null, Identifier()));
                }
                else
                {
                    numbers.Add(Expression());
                }
            }
            ExpectSym(")");
            return new TextFnExpr(fn, texts, numbers, line);
        }
        return Reference();
    }

    /// <summary>The text functions and their arguments: t a text, n a number, ? a number that may be left out.</summary>
    private static readonly Dictionary<string, string> TextFunctions = new(StringComparer.Ordinal)
    {
        ["len"] = "t", ["code"] = "tn", ["find"] = "ttn", ["hex"] = "t?", ["matches"] = "tt", ["count"] = "t",
    };
}
