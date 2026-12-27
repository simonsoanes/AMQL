using System.Globalization;

namespace Amql.Entail.Expressions;

/// <summary>Evaluates a typed tree exactly. It counts the nodes it visits, so every evaluation ends within a budget.</summary>
internal sealed class ExprMachine(long budget, CancellationToken cancel)
{
    private readonly long _budget = budget;
    private long _left = budget;

    public long Run(ExprNode n, long[] env)
    {
        if (--_left < 0)
            throw new ExprException(ExprFault.Limit, $"evaluation needed more than {ExprChecker.Number(_budget)} steps; simplify the expression or narrow the input ranges");
        if ((_left & 0xFFFF) == 0)
            cancel.ThrowIfCancellationRequested();
        switch (n.Op)
        {
            case ExprOp.Const:
                return n.Value;
            case ExprOp.Input:
                return env[n.Value];
            case ExprOp.Not:
                return Run(n.Args[0], env) == 0 ? 1 : 0;
            case ExprOp.And:
                return Run(n.Args[0], env) != 0 && Run(n.Args[1], env) != 0 ? 1 : 0;
            case ExprOp.Or:
                return Run(n.Args[0], env) != 0 || Run(n.Args[1], env) != 0 ? 1 : 0;
            case ExprOp.If:
                return Run(n.Args[0], env) != 0 ? Run(n.Args[1], env) : Run(n.Args[2], env);
            case ExprOp.ToInt:
                return Run(n.Args[0], env);
            case ExprOp.ToBool:
                return Run(n.Args[0], env) != 0 ? 1 : 0;
            case ExprOp.Neg or ExprOp.Abs:
            {
                long a = Run(n.Args[0], env);
                if (n.Op == ExprOp.Abs && a >= 0)
                    return a;
                if (a == long.MinValue)
                    throw Overflow(n, $"{(n.Op == ExprOp.Abs ? "abs" : "-")}({a})");
                return -a;
            }
            case ExprOp.Min or ExprOp.Max:
            {
                long best = Run(n.Args[0], env);
                for (int i = 1; i < n.Args.Count; i++)
                {
                    long next = Run(n.Args[i], env);
                    best = n.Op == ExprOp.Min ? Math.Min(best, next) : Math.Max(best, next);
                }
                return best;
            }
            case ExprOp.Call:
            {
                var function = n.Function!;
                var frame = new long[n.Args.Count];
                for (int i = 0; i < frame.Length; i++)
                {
                    frame[i] = Run(n.Args[i], env);
                    if (function.Parameters[i].Outside(frame[i]) is { } outside)
                        throw new ExprException(ExprFault.Range, $"position {n.Position}: {function.Name} is called with {outside}, the range it was defined for", n.Position);
                }
                return Run(function.Body.Root, frame);
            }
        }

        long x = Run(n.Args[0], env), y = Run(n.Args[1], env);
        switch (n.Op)
        {
            case ExprOp.Eq: return x == y ? 1 : 0;
            case ExprOp.Ne: return x != y ? 1 : 0;
            case ExprOp.Lt: return x < y ? 1 : 0;
            case ExprOp.Le: return x <= y ? 1 : 0;
            case ExprOp.Gt: return x > y ? 1 : 0;
            case ExprOp.Ge: return x >= y ? 1 : 0;
            case ExprOp.Add:
            {
                long r = unchecked(x + y);
                return ((x ^ r) & (y ^ r)) < 0 ? throw Overflow(n, $"{x} + {y}") : r;
            }
            case ExprOp.Sub:
            {
                long r = unchecked(x - y);
                return ((x ^ y) & (x ^ r)) < 0 ? throw Overflow(n, $"{x} - {y}") : r;
            }
            case ExprOp.Mul:
            {
                long high = Math.BigMul(x, y, out long low);
                return high != (low >> 63) ? throw Overflow(n, $"{x} * {y}") : low;
            }
            case ExprOp.FloorDiv:
            {
                if (y == 0)
                    throw Zero(n, $"{x} // 0");
                if (x == long.MinValue && y == -1)
                    throw Overflow(n, $"{x} // {y}");
                long q = x / y;
                return x % y != 0 && (x < 0) != (y < 0) ? q - 1 : q;
            }
            case ExprOp.Mod:
            {
                if (y == 0)
                    throw Zero(n, $"{x} % 0");
                if (y == -1)
                    return 0;
                long r = x % y;
                return r != 0 && (r < 0) != (y < 0) ? r + y : r;
            }
            default:
                throw new InvalidOperationException(n.Op.ToString());
        }
    }

    private static ExprException Overflow(ExprNode n, string what) =>
        new(ExprFault.Overflow, $"position {n.Position}: {what} does not fit a 64-bit integer, in `{Short(n)}`", n.Position);

    private static ExprException Zero(ExprNode n, string what) =>
        new(ExprFault.DivideByZero, $"position {n.Position}: division by zero ({what}), in `{Short(n)}`; guard it, for example `x // y if y != 0 else 0`", n.Position);

    private static string Short(ExprNode n)
    {
        string text = ExprPrinter.Show(n);
        return text.Length <= 60 ? text : text[..57] + "…";
    }
}

/// <summary>One case: input values in the order the expression declares them, and the value expected.</summary>
public sealed record ExprCase(IReadOnlyList<ExprValue> Inputs, ExprValue Expected);

/// <summary>An input on which the expression is wrong: what it gave, or why it could not be evaluated.</summary>
/// <param name="From">"case" or "exhaustive".</param>
/// <param name="Index">The case's index, or the tuple's place in the enumeration.</param>
/// <param name="ExpectedError">The reference expression could not be evaluated here.</param>
public sealed record ExprCounterexample(string From, long Index, IReadOnlyList<ExprValue> Inputs, ExprValue? Expected, ExprValue? Got,
    ExprException? Error = null, ExprException? ExpectedError = null);

public sealed class ExprCheckReport
{
    public bool Passed => CasesFailed == 0 && TuplesFailed == 0 && Errors == 0;
    public int Cases { get; internal set; }
    public int CasesFailed { get; internal set; }
    public bool Exhaustive { get; internal set; }
    /// <summary>False when the exhaustive pass stopped early, at <see cref="ExprLimits.MaxErrors"/> tuples that could not be evaluated.</summary>
    public bool Complete { get; internal set; } = true;
    public long Tuples { get; internal set; }
    /// <summary>Tuples whose value differs from the reference (none when there is no reference).</summary>
    public long TuplesFailed { get; internal set; }
    /// <summary>Tuples on which the expression (or the reference) could not be evaluated.</summary>
    public long Errors { get; internal set; }
    /// <summary>The smallest and largest value over the tuples evaluated; for a bool, 0 and 1.</summary>
    public long? Min { get; internal set; }
    public long? Max { get; internal set; }
    /// <summary>For a bool: on how many tuples it is true.</summary>
    public long TrueCount { get; internal set; }
    public List<ExprCounterexample> Counterexamples { get; } = [];
}

/// <summary>Tests an expression against cases, and over every tuple of a small domain.</summary>
public static class ExprChecker
{
    /// <summary>How many tuples the inputs take together; -1 when an int has no range or the count is past <paramref name="most"/>.</summary>
    public static long DomainSize(IReadOnlyList<ExprParameter> inputs, long most = long.MaxValue / 2)
    {
        long size = 1;
        foreach (var p in inputs)
        {
            long count = p.Count;
            if (count <= 0 || size > most / count)
                return -1;
            size *= count;
        }
        return size;
    }

    /// <summary>
    /// Runs the cases; then, when <paramref name="exhaustive"/>, every tuple of the declared ranges in lexicographic order
    /// (the last input changing fastest), against <paramref name="equals"/> (a reference expression over the same inputs)
    /// or <paramref name="table"/> (one value per tuple) when one is given, and otherwise only to see that every tuple
    /// evaluates. Throws <see cref="ExprException"/> with <see cref="ExprFault.Limit"/> when the step budget runs out.
    /// </summary>
    public static ExprCheckReport Check(CheckedExpression expression, IReadOnlyList<ExprCase> cases, bool exhaustive = false,
        CheckedExpression? equals = null, IReadOnlyList<ExprValue>? table = null, ExprLimits? limits = null, CancellationToken cancel = default)
    {
        limits ??= ExprLimits.Default;
        var inputs = expression.Inputs;
        var machine = new ExprMachine(limits.MaxSteps, cancel);
        var report = new ExprCheckReport { Cases = cases.Count };
        if (cases.Count > limits.MaxCases)
            throw new ExprException(ExprFault.Limit, $"{cases.Count} cases, above the limit of {limits.MaxCases}");
        void Note(ExprCounterexample c)
        {
            if (report.Counterexamples.Count < limits.MaxCounterexamples)
                report.Counterexamples.Add(c);
        }
        ExprValue[] Values(long[] env) => env.Select((v, i) => new ExprValue(inputs[i].Type, v)).ToArray();

        var env = new long[inputs.Count];
        for (int c = 0; c < cases.Count; c++)
        {
            var one = cases[c];
            if (one.Inputs.Count != inputs.Count || one.Expected.Type != expression.Type || one.Inputs.Where((v, i) => v.Type != inputs[i].Type).Any())
                throw new ArgumentException($"case {c} does not match the expression's inputs and type", nameof(cases));
            for (int i = 0; i < env.Length; i++)
                env[i] = one.Inputs[i].Raw;
            try
            {
                long got = machine.Run(expression.Root, env);
                if (got != one.Expected.Raw)
                {
                    report.CasesFailed++;
                    Note(new("case", c, one.Inputs, one.Expected, new ExprValue(expression.Type, got)));
                }
            }
            catch (ExprException e) when (e.Fault != ExprFault.Limit)
            {
                report.CasesFailed++;
                Note(new("case", c, one.Inputs, one.Expected, null, e));
            }
        }
        if (!exhaustive)
            return report;

        long size = DomainSize(inputs, limits.MaxTuples);
        if (size < 0)
            throw new ExprException(ExprFault.Limit, $"the inputs' ranges are open or hold more than {Number(limits.MaxTuples)} tuples: too many to walk");
        if (equals is not null && (equals.Type != expression.Type || !ReferenceEquals(equals.Inputs, inputs) && !equals.Inputs.SequenceEqual(inputs)))
            throw new ArgumentException("the reference expression must have the expression's inputs and type", nameof(equals));
        if (table is not null && (table.Count != size || table.Any(v => v.Type != expression.Type)))
            throw new ArgumentException($"the table must hold {size} value(s) of the expression's type", nameof(table));
        report.Exhaustive = true;
        for (int i = 0; i < env.Length; i++)
            env[i] = inputs[i].Type == ExprType.Bool ? 0 : inputs[i].Min!.Value;
        for (long t = 0; t < size; t++)
        {
            ExprValue? expected = table is not null ? table[(int)t] : null;
            ExprException? expectedError = null;
            if (equals is not null)
            {
                try
                {
                    expected = new ExprValue(equals.Type, machine.Run(equals.Root, env));
                }
                catch (ExprException e) when (e.Fault != ExprFault.Limit)
                {
                    expectedError = e;
                }
            }
            try
            {
                long got = machine.Run(expression.Root, env);
                report.Min = report.Min is { } lo ? Math.Min(lo, got) : got;
                report.Max = report.Max is { } hi ? Math.Max(hi, got) : got;
                report.TrueCount += expression.Type == ExprType.Bool && got != 0 ? 1 : 0;
                if (expectedError is not null)
                {
                    report.Errors++;
                    Note(new("exhaustive", t, Values(env), null, new ExprValue(expression.Type, got), null, expectedError));
                }
                else if (expected is { } want && want.Raw != got)
                {
                    report.TuplesFailed++;
                    Note(new("exhaustive", t, Values(env), want, new ExprValue(expression.Type, got)));
                }
            }
            catch (ExprException e) when (e.Fault != ExprFault.Limit)
            {
                report.Errors++;
                Note(new("exhaustive", t, Values(env), expected, null, e, expectedError));
            }
            report.Tuples++;
            if (report.Errors >= limits.MaxErrors && t + 1 < size)
            {
                report.Complete = false;
                break;
            }
            // The next tuple: the last input changes fastest.
            for (int i = env.Length - 1; i >= 0; i--)
            {
                long top = inputs[i].Type == ExprType.Bool ? 1 : inputs[i].Max!.Value;
                if (env[i] < top)
                {
                    env[i]++;
                    break;
                }
                env[i] = inputs[i].Type == ExprType.Bool ? 0 : inputs[i].Min!.Value;
            }
        }
        return report;
    }

    internal static string Number(long n) => n.ToString("N0", CultureInfo.InvariantCulture);
}
