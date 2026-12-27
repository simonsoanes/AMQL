using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Entail.Expressions;
using Xunit;

namespace Amql.Tests;

/// <summary>Checked expressions (docs/server.md): the grammar, the types, exact evaluation, and the check over cases and whole domains.</summary>
public sealed class CheckedExpressionTests
{
    private static (List<ExprParameter>, List<ExprValue>) Inputs((string Name, object Value)[] inputs)
    {
        var declared = inputs.Select(i => new ExprParameter(i.Name, i.Value is bool ? ExprType.Bool : ExprType.Int)).ToList();
        var values = inputs.Select(i => i.Value is bool b ? ExprValue.Bool(b) : ExprValue.Int(Convert.ToInt64(i.Value))).ToList();
        return (declared, values);
    }

    private static ExprValue Eval(string text, params (string Name, object Value)[] inputs)
    {
        var (declared, values) = Inputs(inputs);
        return CheckedExpression.Parse(text, declared).Evaluate(values);
    }

    private static long Int(string text, params (string Name, object Value)[] inputs)
    {
        var v = Eval(text, inputs);
        Assert.Equal(ExprType.Int, v.Type);
        return v.Raw;
    }

    private static bool Bool(string text, params (string Name, object Value)[] inputs)
    {
        var v = Eval(text, inputs);
        Assert.Equal(ExprType.Bool, v.Type);
        return v.IsTrue;
    }

    private static ExprException Fails(string text, params (string Name, object Value)[] inputs) =>
        Assert.Throws<ExprException>(() => Eval(text, inputs));

    private static List<ExprParameter> Digits(int n) => Enumerable.Range(0, n).Select(i => new ExprParameter(((char)('a' + i)).ToString(), ExprType.Int, 0, 9)).ToList();

    private static List<ExprParameter> Bits(int n) => Enumerable.Range(0, n).Select(i => new ExprParameter(((char)('a' + i)).ToString(), ExprType.Bool)).ToList();

    // ── the grammar ─────────────────────────────────────────────────────

    [Theory]
    [InlineData("1 + 2 * 3", 7)]
    [InlineData("(1 + 2) * 3", 9)]
    [InlineData("10 - 4 - 3", 3)]
    [InlineData("2 * 3 % 4", 2)]
    [InlineData("-2 * 3", -6)]
    [InlineData("--5", 5)]
    [InlineData("+5 - -5", 10)]
    [InlineData("1_000_000 // 7", 142857)]
    [InlineData("7 // 2", 3)]
    [InlineData("-7 // 2", -4)]
    [InlineData("7 // -2", -4)]
    [InlineData("-7 // -2", 3)]
    [InlineData("7 % 3", 1)]
    [InlineData("-7 % 3", 2)]
    [InlineData("7 % -3", -2)]
    [InlineData("-7 % -3", -1)]
    [InlineData("6 % -3", 0)]
    [InlineData("min(3, 1, 2)", 1)]
    [InlineData("max(3, 1, 2, 9, 4)", 9)]
    [InlineData("abs(-4) + abs(4)", 8)]
    [InlineData("1 if 2 < 3 else 0", 1)]
    [InlineData("1 if False else 2 if False else 3", 3)]
    [InlineData("int(True) + int(3 > 2) + int(False)", 2)]
    [InlineData("-9223372036854775808", long.MinValue)]
    [InlineData("9223372036854775807", long.MaxValue)]
    [InlineData("9223372036854775807 % -1", 0)]
    public void Integers_follow_Pythons_precedence_and_floor(string text, long expected) => Assert.Equal(expected, Int(text));

    [Theory]
    [InlineData("1 < 2", true)]
    [InlineData("1 < 2 < 3", true)]
    [InlineData("1 < 3 < 2", false)]
    [InlineData("0 <= 5 <= 9 != 10", true)]
    [InlineData("not 1 == 2", true)]
    [InlineData("True or False and False", true)]
    [InlineData("(True or False) and False", false)]
    [InlineData("not True or True", true)]
    [InlineData("True == (1 < 2)", true)]
    [InlineData("true != false", true)]
    [InlineData("bool(0) or bool(-3)", true)]
    [InlineData("1 + 1 == 2 and 2 * 2 >= 4", true)]
    [InlineData("(1 if True else 2) == 1", true)]
    public void Booleans_and_comparisons(string text, bool expected) => Assert.Equal(expected, Bool(text));

    [Fact]
    public void Inputs_are_read_by_name()
    {
        Assert.Equal(150, Int("(price * qty) // 100 if qty >= 10 else price * qty", ("price", 1250), ("qty", 12)));
        Assert.Equal(2500, Int("(price * qty) // 100 if qty >= 10 else price * qty", ("price", 1250), ("qty", 2)));
        Assert.True(Bool("late and not paid or total_due > 100", ("late", true), ("paid", true), ("total_due", 101)));
    }

    [Fact]
    public void And_or_and_the_conditional_evaluate_only_what_they_need()
    {
        Assert.False(Bool("b != 0 and a // b > 1", ("a", 5), ("b", 0)));
        Assert.True(Bool("b == 0 or a // b > 1", ("a", 5), ("b", 0)));
        Assert.Equal(0, Int("a // b if b != 0 else 0", ("a", 5), ("b", 0)));
    }

    [Fact]
    public void The_canonical_text_shows_how_it_was_read_and_reads_back_the_same()
    {
        foreach (var (text, shown) in new[]
                 {
                     ("a+b*c", "a + (b * c)"), ("not a < b or f", "(not (a < b)) or f"), ("-a - -b", "(-a) - (-b)"),
                     ("a if f else b if a<b else c", "a if f else (b if (a < b) else c)"), ("0<=a<b", "(0 <= a) and (a < b)"),
                     ("min(a, b+1, abs(c))", "min(a, b + 1, abs(c))"), ("int(f)+int(a)", "int(f) + a"), ("a - -9223372036854775808", "a - (-9223372036854775808)"),
                 })
        {
            var inputs = new List<ExprParameter> { new("a", ExprType.Int), new("b", ExprType.Int), new("c", ExprType.Int), new("f", ExprType.Bool) };
            var e = CheckedExpression.Parse(text, inputs);
            Assert.Equal(shown, e.Canonical);
            Assert.Equal(shown, CheckedExpression.Parse(e.Canonical, inputs).Canonical);
        }
    }

    // ── errors, written for the model that reads them ───────────────────

    [Theory]
    [InlineData("a + ", ExprFault.Syntax, 4, "ends too early")]
    [InlineData("", ExprFault.Syntax, 0, "empty")]
    [InlineData("a / 2", ExprFault.Syntax, 2, "use //")]
    [InlineData("a ** 2", ExprFault.Syntax, 2, "write the multiplication out")]
    [InlineData("f && f", ExprFault.Syntax, 2, "write `and`")]
    [InlineData("f || f", ExprFault.Syntax, 2, "write `or`")]
    [InlineData("!f", ExprFault.Syntax, 0, "write `not x`")]
    [InlineData("x = a + 1", ExprFault.Name, 0, "unknown name 'x'; the inputs are a, f")]
    [InlineData("a = 1", ExprFault.Syntax, 2, "write == to compare")]
    [InlineData("a ? 1 : 2", ExprFault.Syntax, 2, "x if cond else y")]
    [InlineData("if(f, 1, 2)", ExprFault.Syntax, 0, "x if cond else y")]
    [InlineData("1 if f", ExprFault.Syntax, 6, "both branches")]
    [InlineData("(a + 1", ExprFault.Syntax, 6, "never closed")]
    [InlineData("a + 1)", ExprFault.Syntax, 5, "closes nothing")]
    [InlineData("(a + )", ExprFault.Syntax, 5, "a value is missing")]
    [InlineData("1.5 * a", ExprFault.Syntax, 0, "not a whole number")]
    [InlineData("2a", ExprFault.Syntax, 0, "put * between")]
    [InlineData("2 a", ExprFault.Syntax, 2, "an operator is missing")]
    [InlineData("1,000 + a", ExprFault.Syntax, 1, "without separators")]
    [InlineData("`a + 1`", ExprFault.Syntax, 0, "without quotes or code fences")]
    [InlineData("[a, 1]", ExprFault.Syntax, 0, "no lists")]
    [InlineData("a + b", ExprFault.Name, 4, "unknown name 'b'; the inputs are a, f")]
    [InlineData("sum(a, 1)", ExprFault.Name, 0, "add the values with +")]
    [InlineData("min + 1", ExprFault.Syntax, 0, "call it with arguments")]
    [InlineData("min(a)", ExprFault.Type, 0, "two or more")]
    [InlineData("abs(a, a)", ExprFault.Type, 0, "takes one int")]
    [InlineData("a + f", ExprFault.Type, 2, "its right operand `f` is a bool; write int(f)")]
    [InlineData("f * 2", ExprFault.Type, 2, "its left operand `f` is a bool")]
    [InlineData("-f", ExprFault.Type, 0, "is a bool")]
    [InlineData("a and f", ExprFault.Type, 2, "its left operand `a` is an int; compare it, for example `a != 0`")]
    [InlineData("not a", ExprFault.Type, 0, "is an int")]
    [InlineData("f < f", ExprFault.Type, 2, "needs ints")]
    [InlineData("a == f", ExprFault.Type, 2, "compares an int (`a`) with a bool (`f`)")]
    [InlineData("1 if a else 2", ExprFault.Type, 2, "the condition `a` is an int")]
    [InlineData("1 if f else f", ExprFault.Type, 2, "the two branches differ")]
    [InlineData("max(a, f)", ExprFault.Type, 0, "argument 2 `f` is a bool")]
    [InlineData("9223372036854775808", ExprFault.Overflow, 0, "does not fit a 64-bit integer")]
    public void A_wrong_expression_says_where_and_what_to_write(string text, ExprFault fault, int position, string says)
    {
        var e = Assert.Throws<ExprException>(() => CheckedExpression.Parse(text, [new("a", ExprType.Int), new("f", ExprType.Bool)]));
        Assert.Equal(fault, e.Fault);
        Assert.Equal(position, e.Position);
        Assert.Contains(says, e.Message);
        Assert.StartsWith($"position {position}: ", e.Message);
    }

    [Fact]
    public void With_no_inputs_an_unknown_name_says_so()
    {
        var e = Fails("x + 1");
        Assert.Equal(ExprFault.Name, e.Fault);
        Assert.Contains("no inputs were given", e.Message);
    }

    [Theory]
    [InlineData("9223372036854775807 + 1", "9223372036854775807 + 1")]
    [InlineData("-9223372036854775807 - 2", "-9223372036854775807 - 2")]
    [InlineData("4611686018427387904 * 2", "4611686018427387904 * 2")]
    [InlineData("3037000500 * 3037000500", "*")]
    [InlineData("-9223372036854775808 // -1", "//")]
    [InlineData("-(-9223372036854775808)", "-(")]
    [InlineData("abs(-9223372036854775808)", "abs(")]
    public void Overflow_is_an_error_and_never_wraps(string text, string says)
    {
        var e = Fails(text);
        Assert.Equal(ExprFault.Overflow, e.Fault);
        Assert.Contains(says, e.Message);
        Assert.True(e.Position >= 0);
    }

    [Fact]
    public void The_largest_products_that_fit_are_exact()
    {
        Assert.Equal(9223372030926249001, Int("3037000499 * 3037000499"));
        Assert.Equal(long.MaxValue, Int("3037000499 * 3037000499 + (9223372036854775807 - 3037000499 * 3037000499)"));
        Assert.Equal(long.MinValue, Int("-4611686018427387904 * 2"));
        Assert.Equal(long.MinValue, Int("4611686018427387904 * -2"));
        Assert.Equal(long.MaxValue, Int("-9223372036854775807 * -1"));
    }

    [Theory]
    [InlineData("a // b", 2)]
    [InlineData("a % b", 2)]
    [InlineData("1 + a // (b * 2)", 6)]
    public void Division_by_zero_is_an_error_at_the_operator(string text, int position)
    {
        var e = Fails(text, ("a", 5), ("b", 0));
        Assert.Equal(ExprFault.DivideByZero, e.Fault);
        Assert.Equal(position, e.Position);
        Assert.Contains("division by zero", e.Message);
    }

    [Fact]
    public void Size_depth_and_steps_are_limited()
    {
        var limits = new ExprLimits { MaxNodes = 20, MaxDepth = 8, MaxNesting = 8, MaxChars = 200 };
        ExprException Parse(string text) => Assert.Throws<ExprException>(() => CheckedExpression.Parse(text, [], null, limits));
        Assert.Equal(ExprFault.Limit, Parse(string.Join(" + ", Enumerable.Repeat("1", 30))).Fault);       // nodes
        Assert.Equal(ExprFault.Limit, Parse(new string('(', 20) + "1" + new string(')', 20)).Fault);      // nesting
        Assert.Equal(ExprFault.Limit, Parse(string.Join(" + ", Enumerable.Repeat("1", 9))).Fault);        // height
        Assert.Equal(ExprFault.Limit, Parse(new string('-', 20) + "1").Fault);
        Assert.Equal(ExprFault.Limit, Parse(new string(' ', 201)).Fault);                                 // characters
        Assert.Contains("nests deeper", Assert.Throws<ExprException>(() => CheckedExpression.Parse(new string('(', 150) + "1" + new string(')', 150), [])).Message);
        Assert.Equal(200200, CheckedExpression.Parse(string.Join(" + ", Enumerable.Range(1, 200).Select(i => $"{i} + {1001 - i}")), []).Evaluate([]).Raw);   // a long sum is not deep text
        // Far past any limit: refused, not a stack overflow.
        Assert.Equal(ExprFault.Limit, Assert.Throws<ExprException>(() => CheckedExpression.Parse(new string('(', 4000) + "1" + new string(')', 4000), [])).Fault);
        Assert.Equal(ExprFault.Limit, Assert.Throws<ExprException>(() => CheckedExpression.Parse("not " + string.Concat(Enumerable.Repeat("not ", 4000)) + "True", [])).Fault);

        var e = CheckedExpression.Parse("1 + 2 + 3 + 4", []);
        Assert.Equal(ExprFault.Limit, Assert.Throws<ExprException>(() => e.Evaluate([], new ExprLimits { MaxSteps = 3 })).Fault);
        Assert.Equal(10, e.Evaluate([], new ExprLimits { MaxSteps = 7 }).Raw);
    }

    // ── definitions: named expressions that later ones call ─────────────

    [Fact]
    public void A_definition_is_called_by_later_ones_and_never_by_itself()
    {
        var library = new ExprLibrary();
        library.Define("clamp", [new("x", ExprType.Int)], "max(0, min(9, x))");
        library.Define("both", [new("p", ExprType.Bool), new("q", ExprType.Bool)], "p and q");
        library.Define("stock", [new("a", ExprType.Int, 0, 9), new("b", ExprType.Int, 0, 9), new("c", ExprType.Int, 0, 9)], "clamp(a + b - c)");
        var e = CheckedExpression.Parse("stock(a, 2, 1) + int(both(a > 3, True))", [new("a", ExprType.Int)], library);
        Assert.Equal(8, e.Evaluate([ExprValue.Int(6)]).Raw);
        Assert.Equal("stock(a, 2, 1) + int(both(a > 3, True))", e.Canonical);

        // An argument outside the range the definition was declared (and so tested) for is refused where it is called.
        var outside = Assert.Throws<ExprException>(() => e.Evaluate([ExprValue.Int(12)]));
        Assert.Equal(ExprFault.Range, outside.Fault);
        Assert.Contains("stock is called with a = 12", outside.Message);

        ExprException Bad(string name, string text) => Assert.Throws<ExprException>(() => library.Define(name, [new("x", ExprType.Int)], text));
        Assert.Contains("unknown function 'loop'", Bad("loop", "loop(x)").Message);            // not itself
        Assert.Contains("unknown function 'later'", Bad("early", "later(x)").Message);         // nor one not yet defined
        Assert.Contains("defined twice", Bad("clamp", "x").Message);
        Assert.Contains("belongs to the expression language", Bad("min", "x").Message);
        Assert.Contains("takes 1 argument(s), and was given 2", Bad("two", "clamp(x, x)").Message);
        Assert.Contains("argument 1 of both(p: bool, q: bool) -> bool must be a bool", Bad("mixed", "int(both(x, True))").Message);
        Assert.Contains("the functions are min, max, abs, int, bool, clamp, both, stock", Bad("nosuch", "nothing(x)").Message);
    }

    [Fact]
    public void Calls_count_towards_depth_and_steps_so_a_chain_of_definitions_stays_bounded()
    {
        // Each definition calls the one before it twice: 2^30 evaluations of the first, were it allowed to run.
        var library = new ExprLibrary();
        library.Define("f0", [new("x", ExprType.Int)], "x + 1");
        for (int i = 1; i <= 30; i++)
            library.Define("f" + i, [new("x", ExprType.Int)], $"f{i - 1}(x) + f{i - 1}(x)");
        var e = CheckedExpression.Parse("f30(1)", [], library);
        Assert.Equal(ExprFault.Limit, Assert.Throws<ExprException>(() => e.Evaluate([], new ExprLimits { MaxSteps = 100_000 })).Fault);

        // And one that calls the one before it once, each a little deeper, meets the depth limit when it is defined.
        var deep = new ExprLibrary();
        var limits = new ExprLimits { MaxDepth = 12 };
        deep.Define("g0", [new("x", ExprType.Int)], "x", limits);
        var refused = Assert.Throws<ExprException>(() =>
        {
            for (int i = 1; i <= 12; i++)
                deep.Define("g" + i, [new("x", ExprType.Int)], $"g{i - 1}(x)", limits);
        });
        Assert.Equal(ExprFault.Limit, refused.Fault);
    }

    // ── check: cases, and every tuple of a small domain ─────────────────

    /// <summary>The five tasks of the typed-authoring prototype (scripts/entail/typed_tasks.mjs), each with an
    /// expression known to be right, tested against the task's reference on every tuple.</summary>
    public static TheoryData<string, string, string, int> Tasks => new()
    {
        { "routes", "bbbb", "(a and b) or (c and d)", 16 },
        { "quorum", "bbbb", "int(a) + int(b) + int(c) >= 2 and not d", 16 },
        { "quorum", "bbbb", "(a and b and not d) or (a and c and not d) or (b and c and not d)", 16 },
        { "stock", "ddd", "max(0, min(9, a + b - c))", 1000 },
        { "median", "ddd", "min(max(a, b), max(a, c), max(b, c))", 1000 },
        { "median", "ddd", "max(min(a, b), min(max(a, b), c))", 1000 },
        { "median", "ddd", "a + b + c - min(a, b, c) - max(a, b, c)", 1000 },
        { "overlap", "dddd", "a <= b and c <= d and max(a, c) <= min(b, d)", 10000 },
        { "overlap", "dddd", "a <= b and c <= d and a <= d and c <= b", 10000 },
    };

    private static long Reference(string task, long[] x) => task switch
    {
        "routes" => (x[0] != 0 && x[1] != 0) || (x[2] != 0 && x[3] != 0) ? 1 : 0,
        "quorum" => x[0] + x[1] + x[2] >= 2 && x[3] == 0 ? 1 : 0,
        "stock" => Math.Max(0, Math.Min(9, x[0] + x[1] - x[2])),
        "median" => x.Order().ElementAt(1),
        "overlap" => Math.Max(x[0], x[2]) <= Math.Min(x[1], x[3]) ? 1 : 0,
        _ => throw new ArgumentException(task),
    };

    private static (CheckedExpression Expression, List<ExprValue> Table) Task(string task, string types, string text)
    {
        var inputs = types[0] == 'b' ? Bits(types.Length) : Digits(types.Length);
        var e = CheckedExpression.Parse(text, inputs);
        var table = new List<ExprValue>();
        long size = ExprChecker.DomainSize(inputs);
        int width = types[0] == 'b' ? 2 : 10;
        for (long t = 0; t < size; t++)
        {
            var x = new long[types.Length];
            long rest = t;
            for (int i = x.Length - 1; i >= 0; i--, rest /= width)
                x[i] = rest % width;
            table.Add(new ExprValue(e.Type, Reference(task, x)));
        }
        return (e, table);
    }

    [Theory]
    [MemberData(nameof(Tasks))]
    public void The_prototypes_tasks_pass_on_every_tuple(string task, string types, string text, int tuples)
    {
        var (e, table) = Task(task, types, text);
        var report = ExprChecker.Check(e, [], exhaustive: true, table: table);
        Assert.True(report.Passed, report.Counterexamples.FirstOrDefault()?.ToString());
        Assert.Equal(tuples, report.Tuples);
        Assert.Equal(0, report.TuplesFailed + report.Errors);
        Assert.Empty(report.Counterexamples);
    }

    /// <summary>The wrong answers the prototype's model gave (docs/entail-typed-authoring.md) fail by the counts recorded there.</summary>
    [Theory]
    [InlineData("routes", "bbbb", "a or b or c or d", 8)]                               // any edge present: 8/16 right
    [InlineData("median", "ddd", "min(a, b, c)", 855)]                                  // the smallest input: 145/1,000 right
    [InlineData("overlap", "dddd", "a <= b and c <= d and b < c and d < a", 2035)]      // never true: the 7,965 negatives are right
    public void The_prototypes_wrong_answers_fail_with_counterexamples(string task, string types, string text, int failed)
    {
        var (e, table) = Task(task, types, text);
        var report = ExprChecker.Check(e, [], exhaustive: true, table: table);
        Assert.False(report.Passed);
        Assert.Equal(failed, report.TuplesFailed);
        Assert.Equal(ExprLimits.Default.MaxCounterexamples, report.Counterexamples.Count);
        var first = report.Counterexamples[0];
        Assert.Equal("exhaustive", first.From);
        Assert.NotEqual(first.Expected!.Value.Raw, first.Got!.Value.Raw);
        Assert.Equal(first.Expected.Value.Raw, table[(int)first.Index].Raw);
        if (task == "overlap")
            Assert.Equal(0, report.TrueCount);   // what total accuracy hides, the summary shows
    }

    [Fact]
    public void Two_expressions_are_compared_on_every_tuple()
    {
        var inputs = Digits(3);
        var plain = CheckedExpression.Parse("a + b + c - min(a, b, c) - max(a, b, c)", inputs);
        Assert.True(ExprChecker.Check(CheckedExpression.Parse("max(min(a, b), min(max(a, b), c))", inputs), [], true, plain).Passed);
        var wrong = ExprChecker.Check(CheckedExpression.Parse("min(max(a, b), c)", inputs), [], true, plain);
        Assert.False(wrong.Passed);
        var c = wrong.Counterexamples[0];
        Assert.Equal([1, 1, 0], c.Inputs.Select(v => v.Raw));   // the first in order, the last input changing fastest
        Assert.Equal(110, c.Index);
        Assert.Equal(1, c.Expected!.Value.Raw);
        Assert.Equal(0, c.Got!.Value.Raw);
    }

    [Fact]
    public void A_tuple_that_cannot_be_evaluated_fails_the_check_and_many_stop_it_early()
    {
        var inputs = new List<ExprParameter> { new("a", ExprType.Int, -3, 3), new("b", ExprType.Int, -3, 3) };
        var report = ExprChecker.Check(CheckedExpression.Parse("a // b", inputs), [], exhaustive: true);
        Assert.False(report.Passed);
        Assert.Equal(49, report.Tuples);
        Assert.Equal(7, report.Errors);
        Assert.Equal(0, report.TuplesFailed);
        Assert.Equal(ExprFault.DivideByZero, report.Counterexamples[0].Error!.Fault);
        Assert.Equal([-3, 0], report.Counterexamples[0].Inputs.Select(v => v.Raw));
        Assert.Equal(-3, report.Min);
        Assert.Equal(3, report.Max);
        Assert.True(ExprChecker.Check(CheckedExpression.Parse("a // b if b != 0 else 0", inputs), [], exhaustive: true).Passed);

        var wide = new List<ExprParameter> { new("a", ExprType.Int, 1, 300), new("b", ExprType.Int, 1, 300) };
        var stopped = ExprChecker.Check(CheckedExpression.Parse("a // (b - b)", wide), [], exhaustive: true);
        Assert.False(stopped.Complete);
        Assert.Equal(ExprLimits.Default.MaxErrors, stopped.Errors);
    }

    [Fact]
    public void A_check_is_bounded_by_tuples_and_steps()
    {
        var inputs = new List<ExprParameter> { new("a", ExprType.Int, 0, 999), new("b", ExprType.Int, 0, 999) };
        var e = CheckedExpression.Parse("a + b", inputs);
        Assert.Equal(ExprFault.Limit, Assert.Throws<ExprException>(() => ExprChecker.Check(e, [], exhaustive: true)).Fault);                       // 1,000,000 tuples
        Assert.Equal(ExprFault.Limit, Assert.Throws<ExprException>(() => ExprChecker.Check(CheckedExpression.Parse("a", [new("a", ExprType.Int)]), [], exhaustive: true)).Fault);   // no range
        var small = Digits(4);
        Assert.Equal(ExprFault.Limit, Assert.Throws<ExprException>(() =>
            ExprChecker.Check(CheckedExpression.Parse("a + b + c + d", small), [], exhaustive: true, limits: new ExprLimits { MaxSteps = 1000 })).Fault);
        Assert.Equal(-1, ExprChecker.DomainSize([new("a", ExprType.Int, long.MinValue, long.MaxValue)]));
        Assert.Equal(100_000, ExprChecker.DomainSize(Digits(5), 100_000));
        Assert.Equal(-1, ExprChecker.DomainSize(Digits(6), 100_000));
    }

    // ── the two operations, as a route, a tool and the command line give them ──

    private static JsonObject Evaluate(string json) => ExprService.Evaluate(JsonDocument.Parse(json).RootElement);

    private static JsonObject Check(string json) => ExprService.Check(JsonDocument.Parse(json).RootElement);

    [Fact]
    public void Evaluate_answers_a_value_or_a_structured_error()
    {
        var ok = Evaluate("""{"expression": "(price * qty) // 100 if qty >= 10 else price * qty", "inputs": {"price": 1250, "qty": 12}}""");
        Assert.Equal("""{"object":"expression_value","ok":true,"type":"int","value":150,"expression":"((price * qty) // 100) if (qty >= 10) else (price * qty)"}""", ok.ToJsonString(Relaxed));

        var flag = Evaluate("""{"expression": "late and total > 100", "inputs": {"late": true, "total": 101}}""");
        Assert.True((bool)flag["value"]!);
        Assert.Equal("bool", (string?)flag["type"]);

        var wrong = Evaluate("""{"expression": "total + late", "inputs": {"late": true, "total": 101}}""");
        Assert.False((bool)wrong["ok"]!);
        Assert.Equal("type", (string?)wrong["error"]!["kind"]);
        Assert.Equal(6, (int)wrong["error"]!["position"]!);
        Assert.Equal("expression", (string?)wrong["error"]!["in"]);
        Assert.Contains("write int(late)", (string?)wrong["error"]!["message"]);

        var zero = Evaluate("""{"expression": "10 // n", "inputs": {"n": 0}}""");
        Assert.Equal("divide_by_zero", (string?)zero["error"]!["kind"]);
        Assert.Equal("overflow", (string?)Evaluate("""{"expression": "9223372036854775807 * 2"}""")["error"]!["kind"]);

        var defined = Evaluate("""
            {"expression": "clamp(a + b - c)", "inputs": {"a": 2, "b": 3, "c": 9},
             "definitions": [{"name": "clamp", "inputs": [{"name": "x", "type": "int"}], "expression": "max(0, min(9, x))"}]}
            """);
        Assert.Equal(0, (long)defined["value"]!);
        var badDefinition = Evaluate("""{"expression": "f(1)", "definitions": [{"name": "f", "inputs": [{"name": "x", "type": "int"}], "expression": "x +"}]}""");
        Assert.Equal("definition f", (string?)badDefinition["error"]!["in"]);
    }

    [Theory]
    [InlineData("""{"inputs": {}}""", "expression")]
    [InlineData("""{"expression": 5}""", "expression")]
    [InlineData("""{"expression": "1", "input": {}}""", "input")]
    [InlineData("""{"expression": "a", "inputs": {"a": 1.5}}""", "inputs.a")]
    [InlineData("""{"expression": "a", "inputs": {"a": "7"}}""", "inputs.a")]
    [InlineData("""{"expression": "a", "inputs": {"if": 1}}""", "inputs.if")]
    [InlineData("""{"expression": "a", "inputs": [1]}""", "inputs")]
    [InlineData("""{"expression": "1", "definitions": [{"name": "f"}]}""", "definitions[0].expression")]
    public void A_misshapen_evaluate_request_is_refused_by_field(string json, string param)
    {
        var e = Assert.Throws<ExprRequestException>(() => Evaluate(json));
        Assert.Equal(param, e.Param);
    }

    private static readonly JsonSerializerOptions Relaxed = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private const string DigitsAbc = """[{"name": "a", "type": "int", "min": 0, "max": 9}, {"name": "b", "type": "digit"}, {"name": "c", "type": "int", "min": 0, "max": 9}]""";

    [Fact]
    public void Check_passes_on_cases_and_on_the_whole_domain()
    {
        var r = Check($$"""
            {"expression": "max(0, min(9, a + b - c))", "inputs": {{DigitsAbc}}, "output": "int",
             "cases": [{"inputs": {"a": 2, "b": 3, "c": 9}, "expected": 0}, {"inputs": {"a": 9, "b": 9, "c": 0}, "expected": 9}], "exhaustive": true}
            """);
        Assert.Equal("""{"object":"expression_check","ok":true,"passed":true,"type":"int","expression":"max(0, min(9, (a + b) - c))","cases":{"total":2,"failed":0},"exhaustive":{"tuples":1000,"failed":0,"errors":0,"min":0,"max":9},"counterexamples":[]}""",
            r.ToJsonString(Relaxed));
    }

    [Fact]
    public void Check_answers_the_first_counterexamples()
    {
        var r = Check($$"""
            {"expression": "min(a, b, c)", "inputs": {{DigitsAbc}}, "equals": "a + b + c - min(a, b, c) - max(a, b, c)",
             "cases": [{"inputs": {"a": 1, "b": 1, "c": 5}, "expected": 1}, {"inputs": {"a": 1, "b": 2, "c": 3}, "expected": 2}]}
            """);
        Assert.False((bool)r["passed"]!);
        Assert.True((bool)r["ok"]!);
        Assert.Equal(1, (int)r["cases"]!["failed"]!);
        Assert.Equal(855L, (long)r["exhaustive"]!["failed"]!);
        var list = r["counterexamples"]!.AsArray();
        Assert.Equal(5, list.Count);
        Assert.Equal("""{"from":"case","index":1,"inputs":{"a":1,"b":2,"c":3},"expected":2,"got":1}""", list[0]!.ToJsonString());
        Assert.Equal("""{"from":"exhaustive","index":11,"inputs":{"a":0,"b":1,"c":1},"expected":1,"got":0}""", list[1]!.ToJsonString());
    }

    [Fact]
    public void Check_takes_a_table_and_a_condition_that_must_always_hold()
    {
        // Two of three votes with a veto, as an authoring contract's table would give it (bit is a bool).
        string bits = """[{"name": "a", "type": "bit"}, {"name": "b", "type": "bit"}, {"name": "c", "type": "bit"}, {"name": "d", "type": "bit"}]""";
        string table = "[" + string.Join(",", Enumerable.Range(0, 16).Select(t => ((t >> 3 & 1) + (t >> 2 & 1) + (t >> 1 & 1) >= 2 && (t & 1) == 0) ? "true" : "false")) + "]";
        var r = Check($$"""{"expression": "int(a) + int(b) + int(c) >= 2 and not d", "inputs": {{bits}}, "table": {{table}}}""");
        Assert.True((bool)r["passed"]!);
        Assert.Equal((16L, 4L, 12L), ((long)r["exhaustive"]!["tuples"]!, (long)r["exhaustive"]!["true"]!, (long)r["exhaustive"]!["false"]!));

        var always = Check($$"""{"expression": "min(a, b) <= max(a, b) and a + b == b + a", "inputs": {{DigitsAbc}}, "equals": "True"}""");
        Assert.True((bool)always["passed"]!);
        var large = Check("""{"expression": "x * x >= x", "inputs": [{"name": "x", "type": "int", "min": -3037000499, "max": -3037000490}], "equals": "True"}""");
        Assert.True((bool)large["passed"]!);
        var sometimes = Check("""{"expression": "x // y * y == x", "inputs": [{"name": "x", "type": "int", "min": 1, "max": 4}, {"name": "y", "type": "int", "min": 0, "max": 2}], "equals": "True"}""");
        Assert.False((bool)sometimes["passed"]!);
        Assert.Equal(4L, (long)sometimes["exhaustive"]!["errors"]!);
        Assert.Equal("divide_by_zero", (string?)sometimes["counterexamples"]![0]!["error"]!["kind"]);
    }

    [Fact]
    public void Check_says_when_the_expression_or_its_type_is_wrong()
    {
        var syntax = Check($$"""{"expression": "max(0, a + )", "inputs": {{DigitsAbc}}, "exhaustive": true}""");
        Assert.Equal((false, false, "syntax"), ((bool)syntax["ok"]!, (bool)syntax["passed"]!, (string?)syntax["error"]!["kind"]));

        var type = Check($$"""{"expression": "a + b", "inputs": {{DigitsAbc}}, "cases": [{"inputs": {"a": 1, "b": 2, "c": 0}, "expected": true}]}""");
        Assert.Equal("type", (string?)type["error"]!["kind"]);
        Assert.Contains("the expression gives an int, and the cases expect a bool", (string?)type["error"]!["message"]);
        var declared = Check($$"""{"expression": "a < b", "inputs": {{DigitsAbc}}, "output": "int", "exhaustive": true}""");
        Assert.Contains("the expression gives a bool, and 'output' says an int", (string?)declared["error"]!["message"]);
        var reference = Check($$"""{"expression": "a + b", "inputs": {{DigitsAbc}}, "equals": "a +* b"}""");
        Assert.Equal("equals", (string?)reference["error"]!["in"]);
    }

    [Fact]
    public void A_definition_is_checked_on_its_own_cases_before_anything_built_on_it()
    {
        string Request(string clamp) => $$"""
            {"expression": "clamp(a + b - c)", "inputs": {{DigitsAbc}}, "equals": "max(0, min(9, a + b - c))",
             "definitions": [{"name": "clamp", "inputs": [{"name": "x", "type": "int", "min": -9, "max": 18}], "expression": "{{clamp}}",
                              "cases": [{"inputs": {"x": -4}, "expected": 0}, {"inputs": {"x": 12}, "expected": 9}, {"inputs": {"x": 5}, "expected": 5}]}]}
            """;
        Assert.True((bool)Check(Request("max(0, min(9, x))"))["passed"]!);
        var failed = Check(Request("min(9, x)"));
        Assert.False((bool)failed["passed"]!);
        Assert.Equal("clamp", (string?)failed["failed_definition"]);
        Assert.Equal("""{"from":"case","index":0,"inputs":{"x":-4},"expected":0,"got":-4}""", failed["counterexamples"]![0]!.ToJsonString());
    }

    [Theory]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "int"}]}""", "cases", "nothing to check")]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "int"}], "exhaustive": true}""", "inputs", "give 'min' and 'max' for input 'a'")]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "int", "min": 0, "max": 100000}], "exhaustive": true}""", "inputs", "more than 100,000 tuples")]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "int", "min": 5, "max": 1}], "exhaustive": true}""", "inputs[0]", "min 5 above max 1")]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "float"}], "exhaustive": true}""", "inputs[0].type", "\"int\" or \"bool\"")]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "bool", "min": 0}], "exhaustive": true}""", "inputs[0]", "is a bool")]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "bool"}, {"name": "a", "type": "bool"}], "exhaustive": true}""", "inputs[1].name", "declared twice")]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "bool"}], "table": [true]}""", "table", "holds 1 value(s) and the inputs take 2")]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "bool"}], "table": [true, false], "equals": "a"}""", "table", "not both")]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "bool"}], "cases": [{"inputs": {"a": 1}, "expected": true}]}""", "cases[0].inputs.a", "must be true or false")]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "bool"}], "cases": [{"inputs": {}, "expected": true}]}""", "cases[0].inputs.a", "is missing")]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "bool"}], "cases": [{"inputs": {"a": true, "b": 1}, "expected": true}]}""", "cases[0].inputs.b", "not a declared input")]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "bool"}], "cases": [{"inputs": {"a": true}}]}""", "cases[0].expected", "is missing")]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "digit"}], "cases": [{"inputs": {"a": 12}, "expected": 12}]}""", "cases[0].inputs.a", "a = 12 is outside 0..9")]
    [InlineData("""{"expression": "a", "inputs": [{"name": "a", "type": "digit"}], "cases": [{"inputs": {"a": 1}, "expected": 1, "why": "x"}]}""", "cases[0].why", "unknown field")]
    public void A_misshapen_check_request_is_refused_by_field(string json, string param, string says)
    {
        var e = Assert.Throws<ExprRequestException>(() => Check(json));
        Assert.Equal(param, e.Param);
        Assert.Contains(says, e.Message);
    }

    [Fact]
    public void The_same_request_gives_the_same_answer()
    {
        string json = $$"""{"expression": "min(a, b, c)", "inputs": {{DigitsAbc}}, "equals": "max(a, b, c)"}""";
        Assert.Equal(Check(json).ToJsonString(), Check(json).ToJsonString());
    }
}
