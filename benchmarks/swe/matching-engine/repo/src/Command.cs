namespace Exchange;

/// <summary>A parsed command line: a verb and key=value arguments.</summary>
public sealed class Command
{
    public string Verb = "";
    private readonly Dictionary<string, string> _args = new(StringComparer.Ordinal);

    public static Command Parse(string line)
    {
        if (line is null)
        {
            throw new FormatException("empty command");
        }
        string[] parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0)
        {
            throw new FormatException("empty command");
        }
        var command = new Command { Verb = parts[0] };
        for (int i = 1; i < parts.Length; i++)
        {
            int eq = parts[i].IndexOf('=');
            if (eq <= 0 || eq == parts[i].Length - 1)
            {
                throw new FormatException($"bad argument '{parts[i]}' in '{line}'");
            }
            string key = parts[i].Substring(0, eq);
            if (command._args.ContainsKey(key))
            {
                throw new FormatException($"argument '{key}' given twice in '{line}'");
            }
            command._args[key] = parts[i].Substring(eq + 1);
        }
        return command;
    }

    public bool Has(string key) => _args.ContainsKey(key);

    public string Str(string key)
    {
        if (!_args.TryGetValue(key, out string? value))
        {
            throw new FormatException($"{Verb}: missing '{key}'");
        }
        return value;
    }

    public int Int(string key)
    {
        string text = Str(key);
        if (!int.TryParse(text, System.Globalization.NumberStyles.AllowLeadingSign,
                System.Globalization.CultureInfo.InvariantCulture, out int value))
        {
            throw new FormatException($"{Verb}: '{key}' is not an integer: '{text}'");
        }
        return value;
    }

    public int IntOr(string key, int fallback) => Has(key) ? Int(key) : fallback;

    public Side SideArg()
    {
        string text = Str("side");
        return text switch
        {
            "B" => Side.Buy,
            "S" => Side.Sell,
            _ => throw new FormatException($"{Verb}: bad side '{text}'"),
        };
    }

    public OrderType TypeArg()
    {
        if (!Has("type"))
        {
            return OrderType.Limit;
        }
        string text = Str("type");
        return text switch
        {
            "LIMIT" => OrderType.Limit,
            "MARKET" => OrderType.Market,
            "STOP" => OrderType.Stop,
            "STOPLIMIT" => OrderType.StopLimit,
            _ => throw new FormatException($"{Verb}: bad type '{text}'"),
        };
    }

    public TimeInForce? TifArg()
    {
        if (!Has("tif"))
        {
            return null;
        }
        string text = Str("tif");
        return text switch
        {
            "GTC" => TimeInForce.Gtc,
            "IOC" => TimeInForce.Ioc,
            "FOK" => TimeInForce.Fok,
            "GTD" => TimeInForce.Gtd,
            _ => throw new FormatException($"{Verb}: bad tif '{text}'"),
        };
    }

    public PostMode PostArg()
    {
        if (!Has("post"))
        {
            return PostMode.None;
        }
        string text = Str("post");
        return text switch
        {
            "REJECT" => PostMode.Reject,
            "SLIDE" => PostMode.Slide,
            _ => throw new FormatException($"{Verb}: bad post '{text}'"),
        };
    }

    public StpMode StpArg()
    {
        if (!Has("stp"))
        {
            return StpMode.None;
        }
        string text = Str("stp");
        return text switch
        {
            "CR" => StpMode.CancelResting,
            "CA" => StpMode.CancelAggressor,
            "DB" => StpMode.DecrementBoth,
            _ => throw new FormatException($"{Verb}: bad stp '{text}'"),
        };
    }
}
