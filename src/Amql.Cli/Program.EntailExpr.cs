using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Entail.Expressions;

namespace Amql.Cli;

// entail expr: checked expressions from the command line (docs/server.md, "Checked expressions"). The same two
// operations a server gives at /amql/expressions, on the same JSON.
//
//   entail expr evaluate "<expression>" [--set name=value]…      a value is a whole number, true or false
//   entail expr evaluate --request <file.json>
//   entail expr check <request.json>
//
// Exit codes: 0 a value, or the check passed; 2 the request is not valid; 3 the expression is wrong, or the check failed.
internal static partial class Program
{
    private static readonly JsonSerializerOptions ExprJson = new()
    {
        WriteIndented = true,
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    private static int EntailExprCommand(string[] args)
    {
        string verb = Arg(args, 0) ?? throw new CliException("entail expr requires a verb: evaluate | check");
        var rest = args[1..];
        try
        {
            JsonObject result;
            switch (verb)
            {
                case "evaluate":
                    result = ExprService.Evaluate(ExprRequest(rest));
                    break;
                case "check":
                    string path = OptionValue(rest, "--request") ?? FirstPositional(rest, "--request") ?? throw new CliException("entail expr check needs a request file");
                    using (var doc = JsonDocument.Parse(File.ReadAllText(path)))
                        result = ExprService.Check(doc.RootElement);
                    break;
                default:
                    throw new CliException($"unknown entail expr verb '{verb}'");
            }
            Console.WriteLine(result.ToJsonString(ExprJson));
            return (bool?)result["passed"] ?? (bool)result["ok"]! ? 0 : 3;
        }
        catch (ExprRequestException e)
        {
            Console.Error.WriteLine(e.Message);
            return 2;
        }
    }

    private static JsonElement ExprRequest(string[] args)
    {
        if (OptionValue(args, "--request") is { } path)
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            return doc.RootElement.Clone();
        }
        string expression = FirstPositional(args, "--set") ?? throw new CliException("entail expr evaluate needs an expression, or --request <file.json>");
        var inputs = new JsonObject();
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (args[i] != "--set")
                continue;
            int eq = args[i + 1].IndexOf('=');
            if (eq <= 0)
                throw new CliException($"--set takes name=value, not '{args[i + 1]}'");
            string value = args[i + 1][(eq + 1)..];
            inputs[args[i + 1][..eq]] = value switch
            {
                "true" or "True" => true,
                "false" or "False" => false,
                _ => long.TryParse(value, System.Globalization.NumberStyles.AllowLeadingSign, System.Globalization.CultureInfo.InvariantCulture, out long n)
                    ? n
                    : throw new CliException($"--set {args[i + 1]}: a value is a whole number, true or false"),
            };
        }
        return JsonSerializer.SerializeToElement(new JsonObject { ["expression"] = expression, ["inputs"] = inputs });
    }
}
