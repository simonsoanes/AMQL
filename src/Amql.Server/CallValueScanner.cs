namespace Amql.Server;

/// <summary>
/// Where a tool call written as JSON stands, character by character: inside a string that is a value
/// (not a key), and what that string holds so far. It reads only the JSON's own punctuation, so it
/// works for any template that writes a call's arguments as JSON (the name and the arguments in one
/// object, or the arguments alone); text outside any object is ignored.
/// </summary>
public sealed class CallValueScanner
{
    private readonly Stack<bool> _objects = new();   // true: an object (keys and values), false: an array
    private readonly System.Text.StringBuilder _value = new();
    private bool _inString, _escape, _isKey, _keyNext;

    /// <summary>Inside a string that is a value.</summary>
    public bool InValue => _inString && !_isKey;

    /// <summary>The value string written so far, its escapes as written (empty outside one).</summary>
    public string Value => InValue ? _value.ToString() : "";

    public void Feed(string text)
    {
        foreach (char c in text)
        {
            Feed(c);
        }
    }

    private void Feed(char c)
    {
        if (_inString)
        {
            if (_escape)
            {
                _escape = false;
                _value.Append(c);
            }
            else if (c == '\\')
            {
                _escape = true;
                _value.Append(c);
            }
            else if (c == '"')
            {
                _inString = false;
                _value.Clear();
            }
            else
            {
                _value.Append(c);
            }
            return;
        }
        switch (c)
        {
            case '{':
                _objects.Push(true);
                _keyNext = true;
                break;
            case '[':
                _objects.Push(false);
                _keyNext = false;
                break;
            case '}' or ']':
                if (_objects.Count > 0) _objects.Pop();
                _keyNext = false;
                break;
            case ',':
                _keyNext = _objects.Count > 0 && _objects.Peek();
                break;
            case ':':
                _keyNext = false;
                break;
            case '"' when _objects.Count > 0:
                _inString = true;
                _isKey = _keyNext;
                _value.Clear();
                break;
        }
    }
}
