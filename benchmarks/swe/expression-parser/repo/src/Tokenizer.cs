namespace Expressions;

public enum TokenKind { Number, Identifier, Operator, LeftParen, RightParen, Comma, End }

public readonly record struct Token(TokenKind Kind, string Text);

public sealed class ParseException : Exception
{
    public ParseException(string message) : base(message) { }
}

public static class Tokenizer
{
    public static List<Token> Tokenize(string text)
    {
        var tokens = new List<Token>();
        int i = 0;
        while (i < text.Length)
        {
            char c = text[i];
            if (char.IsWhiteSpace(c))
            {
                i++;
                continue;
            }
            if (char.IsDigit(c) || c == '.')
            {
                int start = i;
                while (i < text.Length && (char.IsDigit(text[i]) || text[i] == '.')) i++;
                tokens.Add(new Token(TokenKind.Number, text[start..i]));
                continue;
            }
            if (char.IsLetter(c))
            {
                int start = i;
                while (i < text.Length && char.IsLetterOrDigit(text[i])) i++;
                tokens.Add(new Token(TokenKind.Identifier, text[start..i]));
                continue;
            }
            tokens.Add(c switch
            {
                '+' or '-' or '*' or '/' => new Token(TokenKind.Operator, c.ToString()),
                '(' => new Token(TokenKind.LeftParen, "("),
                ')' => new Token(TokenKind.RightParen, ")"),
                ',' => new Token(TokenKind.Comma, ","),
                _ => throw new ParseException($"Unexpected character '{c}'"),
            });
            i++;
        }
        tokens.Add(new Token(TokenKind.End, ""));
        return tokens;
    }
}
