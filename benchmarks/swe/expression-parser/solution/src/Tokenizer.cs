namespace Expressions;

public enum TokenKind { Number, Identifier, Operator, LeftParen, RightParen, Comma, End }

public readonly record struct Token(TokenKind Kind, string Text, int Position = 0);

public sealed class ParseException : Exception
{
    public ParseException(string message, int position) : base(message)
    {
        Position = position;
    }

    /// <summary>Zero-based index of the token where parsing failed (the text's length at its end).</summary>
    public int Position { get; }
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
                tokens.Add(new Token(TokenKind.Number, text[start..i], start));
                continue;
            }
            if (char.IsLetter(c))
            {
                int start = i;
                while (i < text.Length && char.IsLetterOrDigit(text[i])) i++;
                tokens.Add(new Token(TokenKind.Identifier, text[start..i], start));
                continue;
            }
            tokens.Add(c switch
            {
                '+' or '-' or '*' or '/' or '^' => new Token(TokenKind.Operator, c.ToString(), i),
                '(' => new Token(TokenKind.LeftParen, "(", i),
                ')' => new Token(TokenKind.RightParen, ")", i),
                ',' => new Token(TokenKind.Comma, ",", i),
                _ => throw new ParseException($"Unexpected character '{c}'", i),
            });
            i++;
        }
        tokens.Add(new Token(TokenKind.End, "", text.Length));
        return tokens;
    }
}
