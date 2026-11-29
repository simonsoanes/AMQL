namespace Expressions;

public sealed class EvaluationException : Exception
{
    public EvaluationException(string message) : base(message) { }
}

public static class Evaluator
{
    public static double Evaluate(string text, IReadOnlyDictionary<string, double>? variables = null) =>
        Evaluate(Parser.Parse(text), variables ?? new Dictionary<string, double>());

    public static double Evaluate(Node node, IReadOnlyDictionary<string, double> variables) => node switch
    {
        Number n => n.Value,
        Variable v => variables.TryGetValue(v.Name, out double x) ? x : throw new EvaluationException($"Unknown variable '{v.Name}'"),
        Binary b => Apply(b.Op, Evaluate(b.Left, variables), Evaluate(b.Right, variables)),
        Unary u => u.Op == '-' ? -Evaluate(u.Operand, variables) : Evaluate(u.Operand, variables),
        Call c => Invoke(c.Function, c.Arguments.Select(a => Evaluate(a, variables)).ToList()),
        _ => throw new EvaluationException($"Cannot evaluate {node}"),
    };

    private static double Apply(char op, double left, double right) => op switch
    {
        '+' => left + right,
        '-' => left - right,
        '*' => left * right,
        '/' => left / right,
        '^' => Math.Pow(left, right),
        _ => throw new EvaluationException($"Unknown operator '{op}'"),
    };

    private static double Invoke(string function, List<double> args) => function switch
    {
        "min" when args.Count > 0 => args.Min(),
        "max" when args.Count > 0 => args.Max(),
        "abs" when args.Count == 1 => Math.Abs(args[0]),
        "sqrt" when args.Count == 1 => Math.Sqrt(args[0]),
        _ => throw new EvaluationException($"Unknown function '{function}' with {args.Count} argument(s)"),
    };
}
