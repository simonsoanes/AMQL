using System.Globalization;

namespace Expressions;

/// <summary>
/// expression := term (('+' | '-') term)*
/// term       := unary (('*' | '/') unary)*
/// unary      := ('+' | '-') unary | power
/// power      := primary ('^' unary)?
/// primary    := number | identifier | identifier '(' arguments ')' | '(' expression ')'
/// </summary>
public sealed class Parser
{
    private readonly List<Token> _tokens;
    private int _position;

    private Parser(List<Token> tokens)
    {
        _tokens = tokens;
    }

    public static Node Parse(string text)
    {
        var parser = new Parser(Tokenizer.Tokenize(text));
        var node = parser.Expression();
        if (parser.Peek.Kind != TokenKind.End)
        {
            throw new ParseException($"Unexpected '{parser.Peek.Text}'", parser.Peek.Position);
        }
        return node;
    }

    private Token Peek => _tokens[_position];

    private Token Next() => _tokens[_position++];

    private bool IsOperator(params string[] ops) => Peek.Kind == TokenKind.Operator && ops.Contains(Peek.Text);

    private Node Expression()
    {
        var left = Term();
        while (IsOperator("+", "-"))
        {
            char op = Next().Text[0];
            left = new Binary(op, left, Term());
        }
        return left;
    }

    private Node Term()
    {
        var left = Unary();
        while (IsOperator("*", "/"))
        {
            char op = Next().Text[0];
            left = new Binary(op, left, Unary());
        }
        return left;
    }

    private Node Unary()
    {
        if (IsOperator("+", "-"))
        {
            char op = Next().Text[0];
            return new Unary(op, Unary());
        }
        return Power();
    }

    private Node Power()
    {
        var left = Primary();
        if (IsOperator("^"))
        {
            Next();
            return new Binary('^', left, Unary());
        }
        return left;
    }

    private Node Primary()
    {
        var token = Next();
        switch (token.Kind)
        {
            case TokenKind.Number:
                if (!double.TryParse(token.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double value))
                {
                    throw new ParseException($"Bad number '{token.Text}'", token.Position);
                }
                return new Number(value);
            case TokenKind.Identifier when Peek.Kind == TokenKind.LeftParen:
            {
                Next();
                var args = new List<Node>();
                if (Peek.Kind != TokenKind.RightParen)
                {
                    args.Add(Expression());
                    while (Peek.Kind == TokenKind.Comma)
                    {
                        Next();
                        args.Add(Expression());
                    }
                }
                Expect(TokenKind.RightParen);
                return new Call(token.Text, args);
            }
            case TokenKind.Identifier:
                return new Variable(token.Text);
            case TokenKind.LeftParen:
            {
                var inner = Expression();
                Expect(TokenKind.RightParen);
                return inner;
            }
            case TokenKind.End:
                throw new ParseException("Unexpected end of expression", token.Position);
            default:
                throw new ParseException($"Unexpected '{token.Text}'", token.Position);
        }
    }

    private void Expect(TokenKind kind)
    {
        var token = Next();
        if (token.Kind != kind)
        {
            throw new ParseException(token.Kind == TokenKind.End ? $"Expected {kind} but the expression ended" : $"Expected {kind} but found '{token.Text}'",
                token.Position);
        }
    }
}
