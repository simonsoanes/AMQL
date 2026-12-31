namespace Amql.Oracle;

/// <summary>
/// Generated Python with a known outcome. The families are about what the model gets wrong on
/// its own code — binding (a name bound in a branch and used outside it, a loop variable, a
/// comprehension's scope, aliasing, closures), evaluation (precedence, floor division and
/// modulo of negatives, float repr, slicing, f-strings), exceptions (which one a line raises) and
/// small multi-step programs. Every program is run by the interpreter, whose output or exception
/// is the answer; the solution text is the method in steps, written by the template that knows
/// the path. Names are drawn from a pool so nothing depends on <c>x</c> and <c>y</c> habits.
/// </summary>
public static class PythonOracle
{
    private static readonly string[] Names = ["count", "total", "value", "index", "step", "limit", "result", "base", "delta", "width", "height", "price", "score", "level", "offset", "factor", "rest", "seed_", "mark", "pin"];
    private static readonly string[] CodeNames = ["count", "total", "value", "index", "step", "limit", "result", "base", "delta", "width", "height", "price", "score", "level", "offset", "factor", "rest", "mark", "pin", "n", "k", "m", "x", "y", "z"];

    public static readonly string[] Families = ["py.vars", "py.ops", "py.errors", "py.seqs"];

    /// <summary>One case: the question to ask, the program the oracle runs, the solution as steps,
    /// and what the template itself expects the interpreter to answer (null when only the
    /// interpreter can say, as for a float's repr).</summary>
    public sealed record Draft(string Prompt, string Code, string Solution, string? Expect);

    public static Draft DraftCase(string family, Random r)
    {
        return family switch
        {
            "py.vars" => Vars(r),
            "py.ops" => Ops(r),
            "py.errors" => Errors(r),
            "py.seqs" => Seqs(r),
            _ => throw new ArgumentException($"unknown Python family '{family}'"),
        };
    }

    private static string Name(Random r, params string[] not) => CodeNames.Where(n => !not.Contains(n)).OrderBy(_ => r.Next()).First();
    private static int Int(Random r, int lo, int hi) => r.Next(lo, hi + 1);
    private static string List(int[] xs) => "[" + string.Join(", ", xs) + "]";

    private static Draft Q(Random r, string code, string sol, string? expect = null)
    {
        string prompt = "What does this Python 3 program print? If it raises an exception, give the exception's name. Answer with the exact printed output, or the exception name.\n\n```python\n" + code + "\n```";
        return new(prompt, code, sol, expect);
    }

    private static Draft Q(string code, string sol, string? expect = null) => Q(new Random(1), code, sol, expect);

    // ── py.vars: binding ───────────────────────────────────────────────────────────────────────

    private static Draft Vars(Random r) => r.Next(14) switch
    {
        0 => BranchBind(r),
        1 => Rebind(r),
        2 => LoopVar(r),
        3 => ComprehensionScope(r),
        4 => FunctionLocal(r),
        5 => SelfReference(r),
        6 => Alias(r),
        7 => CondAccum(r),
        8 => TupleUnpack(r),
        9 => Walrus(r),
        10 => Del(r),
        11 => NestedFunction(r),
        12 => GlobalVsLocal(r),
        _ => LateBind(r),
    };

    private static Draft BranchBind(Random r)
    {
        string n = Name(r), y = Name(r, n);
        int v = Int(r, 1, 40), t = Int(r, 5, 35), a = Int(r, 1, 9);
        string op = new[] { ">", ">=", "<", "<=", "==", "!=" }[r.Next(6)];
        bool taken = op switch { ">" => v > t, ">=" => v >= t, "<" => v < t, "<=" => v <= t, "==" => v == t, _ => v != t };
        string code = $"{n} = {v}\nif {n} {op} {t}:\n    {y} = {n} + {a}\nprint({y})\n";
        string sol = $"{n} is {v}. The condition `{n} {op} {t}` is {Bool(taken)}. " +
            (taken ? $"The branch runs and binds {y} = {v} + {a} = {v + a}. print({y}) prints {v + a}." : $"The branch does not run, so {y} is never bound. print({y}) looks {y} up, finds no binding, and raises NameError.");
        return Q(code, sol, taken ? (v + a).ToString() : "NameError");
    }

    private static Draft Rebind(Random r)
    {
        string a = Name(r), b = Name(r, a);
        int v = Int(r, 1, 20), d = Int(r, 1, 9);
        string code = $"{a} = {v}\n{b} = {a}\n{a} = {b} + {d}\nprint({a}, {b})\n";
        string sol = $"{a} = {v}. {b} = {a} copies the value {v} into {b}. Then {a} = {b} + {d} = {v + d}: only {a} changes; {b} still holds {v}. print({a}, {b}) prints the two values separated by a space: {v + d} {v}.";
        return Q(code, sol, $"{v + d} {v}");
    }

    private static Draft LoopVar(Random r)
    {
        string total = Name(r), i = r.Next(2) == 0 ? "i" : Name(r);
        int k = Int(r, 3, 9);
        bool showIndex = r.Next(2) == 0;
        string code = $"{total} = 0\nfor {i} in range({k}):\n    {total} += {i}\n" + (showIndex ? $"print({i}, {total})\n" : $"print({total})\n");
        int sum = k * (k - 1) / 2;
        string sol = $"{total} starts at 0. The loop runs {i} = 0, 1, …, {k - 1}, adding each to {total}: the sum 0 + 1 + … + {k - 1} = {sum}." +
            (showIndex ? $" After the loop {i} still holds its last value, {k - 1}: a for-loop's variable is an ordinary name in the enclosing scope. print({i}, {total}) prints {k - 1} {sum}." : $" print({total}) prints {sum}.");
        return Q(code, sol, showIndex ? $"{k - 1} {sum}" : sum.ToString());
    }

    private static Draft ComprehensionScope(Random r)
    {
        string squares = Name(r), i = "i", last = Name(r, squares);
        int k = Int(r, 3, 8);
        string code = $"{squares} = [{i} * {i} for {i} in range({k})]\n{last} = {squares}[-1]\nprint({last}, {i})\n";
        int lastValue = (k - 1) * (k - 1);
        string sol = $"The list comprehension binds {i} only inside itself: after it, {squares} = [{string.Join(", ", Enumerable.Range(0, k).Select(x => x * x))}], and {i} is not defined in the enclosing scope. {last} = {squares}[-1] = {lastValue}. print({last}, {i}) needs {i}, which has no binding here, and raises NameError.";
        return Q(code, sol, "NameError");
    }

    private static Draft FunctionLocal(Random r)
    {
        string f = "f", total = Name(r);
        int a = Int(r, 1, 99);
        bool callFirst = r.Next(2) == 0;
        string code = $"def {f}():\n    {total} = {a}\n    return {total}\n\n" + (callFirst ? $"print({f}())\nprint({total})\n" : $"print({total})\n");
        string sol = $"{total} = {a} inside {f} is a local: it exists only while {f} runs and is gone when it returns." +
            (callFirst ? $" print({f}()) calls the function, which returns {a}, so {a} is printed. Then print({total}) runs at module level, where {total} was never bound, and raises NameError." : $" print({total}) runs at module level, where {total} was never bound, and raises NameError.");
        return Q(code, sol, callFirst ? $"{a}\nNameError" : "NameError");
    }

    private static Draft SelfReference(Random r)
    {
        string x = Name(r);
        int a = Int(r, 1, 50);
        if (r.Next(2) == 0)
        {
            string y = Name(r, x);
            string code = $"print({y})\n{y} = 1\n";
            return Q(code, $"print({y}) runs before the line that binds {y}: a name is looked up when the line runs, and nothing has assigned {y} yet. The program raises NameError; the assignment below is never reached.", "NameError");
        }
        string code2 = $"{x} = {a}\n{x} = {x} + 1\nprint({x})\n";
        string sol = $"{x} = {a}. Then {x} = {x} + 1 reads the current {x} ({a}), adds 1, and binds the result to {x}: {a + 1}. print({x}) prints {a + 1}.";
        return Q(code2, sol, (a + 1).ToString());
    }

    private static Draft Alias(Random r)
    {
        string a = Name(r), b = Name(r, a);
        int[] xs = Enumerable.Range(0, Int(r, 2, 4)).Select(_ => Int(r, 1, 9)).ToArray();
        int add = Int(r, 1, 9);
        bool copy = r.Next(2) == 0;
        string code = $"{a} = {List(xs)}\n{b} = {(copy ? $"list({a})" : a)}\n{b}.append({add})\nprint({a})\n";
        string sol = copy
            ? $"{b} = list({a}) makes a new list with the same elements. append({add}) changes {b} only; {a} is still {List(xs)}. print({a}) prints {List(xs)}."
            : $"{b} = {a} binds a second name to the same list, not a copy. append({add}) changes that one list, so {a} shows it too. print({a}) prints {List(xs.Concat([add]).ToArray())}.";
        return Q(code, sol, copy ? List(xs) : List(xs.Concat([add]).ToArray()));
    }

    private static Draft CondAccum(Random r)
    {
        string total = Name(r), n = "n", m = Name(r, total);
        int mod = Int(r, 2, 5);
        int[] nums = Enumerable.Range(0, Int(r, 4, 7)).Select(_ => Int(r, 1, 30)).ToArray();
        string code = $"{total} = 0\nfor {n} in {List(nums)}:\n    if {n} % {mod} == 0:\n        {total} += {n}\nprint({total})\n";
        int[] hits = nums.Where(x => x % mod == 0).ToArray();
        string sol = $"{total} starts at 0. The loop takes each element of {List(nums)}; {total} grows only when `{n} % {mod} == 0`, that is for {string.Join(", ", hits)}" + (hits.Length == 0 ? " (none of them)" : "") + $". The sum is {hits.Sum()}. print({total}) prints {hits.Sum()}.";
        return Q(code, sol, hits.Sum().ToString());
    }

    private static Draft TupleUnpack(Random r)
    {
        string a = Name(r), b = Name(r, a);
        int v1 = Int(r, 1, 9), v2 = Int(r, 1, 9), d = Int(r, 1, 9);
        string code = $"{a}, {b} = {v1}, {v2}\n{a}, {b} = {b}, {a} + {d}\nprint({a}, {b})\n";
        string sol = $"{a}, {b} = {v1}, {v2} binds {a} = {v1} and {b} = {v2}. The right side of the second line is evaluated first, with the current values: ({v2}, {v1} + {d}) = ({v2}, {v1 + d}). Then {a} = {v2} and {b} = {v1 + d}. print({a}, {b}) prints {v2} {v1 + d}.";
        return Q(code, sol, $"{v2} {v1 + d}");
    }

    private static Draft Walrus(Random r)
    {
        string n = Name(r);
        int v = Int(r, 1, 40), t = Int(r, 5, 35);
        bool taken = v > t;
        string code = $"if ({n} := {v}) > {t}:\n    print({n})\nelse:\n    print({n} * 2)\n";
        string sol = $"({n} := {v}) binds {n} to {v} and yields {v}; the test is `{v} > {t}`, which is {Bool(taken)}. The walrus binds in the enclosing scope, so {n} is available in both branches." + (taken ? $" The if branch runs: print({n}) prints {v}." : $" The else branch runs: print({n} * 2) prints {v * 2}.");
        return Q(code, sol, taken ? v.ToString() : (v * 2).ToString());
    }

    private static Draft Del(Random r)
    {
        string x = Name(r);
        int a = Int(r, 1, 50);
        string code = $"{x} = {a}\ndel {x}\nprint({x})\n";
        return Q(code, $"{x} = {a} binds the name. del {x} removes the binding (not the value). print({x}) then finds no binding for {x} and raises NameError.", "NameError");
    }

    private static Draft NestedFunction(Random r)
    {
        string inner = "inner", x = Name(r);
        int a = Int(r, 1, 20), d = Int(r, 1, 9);
        bool localTrap = r.Next(2) == 0;
        string body = localTrap ? $"        {x} = {x} + {d}\n        return {x}\n" : $"        return {x} + {d}\n";
        string code = $"def outer():\n    {x} = {a}\n    def {inner}():\n{body}    return {inner}()\n\nprint(outer())\n";
        string sol = localTrap
            ? $"outer binds {x} = {a}. Inside {inner}, the assignment `{x} = {x} + {d}` makes {x} a local of {inner}, so the `{x}` on the right is looked up among {inner}'s own locals, where nothing is bound yet: UnboundLocalError."
            : $"outer binds {x} = {a}. {inner} reads {x} from the enclosing scope (a closure over outer's local) and returns {a} + {d} = {a + d}. print(outer()) prints {a + d}.";
        return Q(code, sol, localTrap ? "UnboundLocalError" : (a + d).ToString());
    }

    private static Draft GlobalVsLocal(Random r)
    {
        string x = Name(r), f = "f";
        int a = Int(r, 1, 20), b = Int(r, 21, 40);
        string code = $"{x} = {a}\ndef {f}():\n    {x} = {b}\n    return {x}\n\nprint({f}(), {x})\n";
        return Q(code, $"{x} = {a} is the module-level name. Inside {f}, the assignment `{x} = {b}` creates a new local also called {x}; it does not touch the module-level one. {f}() returns {b}. print({f}(), {x}) prints {b} {a}: the local from the call and the module-level value.", $"{b} {a}");
    }

    private static Draft LateBind(Random r)
    {
        string f = "f", y = Name(r);
        int a = Int(r, 1, 20);
        bool definedAfter = r.Next(2) == 0;
        string code = $"def {f}():\n    return {y}\n\n" + (definedAfter ? $"print({f}())\n{y} = {a}\n" : $"{y} = {a}\nprint({f}())\n");
        string sol = $"A function body looks its free names up when it runs, not when it is defined. " + (definedAfter
            ? $"{f}() runs first, and at that moment {y} has no binding at module level, so the lookup raises NameError; the assignment below is never reached."
            : $"By the time {f}() runs, {y} = {a} is bound at module level, so the lookup finds {a}. print({f}()) prints {a}.");
        return Q(code, sol, definedAfter ? "NameError" : a.ToString());
    }

    // ── py.ops: evaluation ─────────────────────────────────────────────────────────────────────

    private static Draft Ops(Random r) => r.Next(14) switch
    {
        0 => Precedence(r), 1 => FloorDiv(r), 2 => ModNeg(r), 3 => FloatRepr(r), 4 => Round(r), 5 => Power(r),
        6 => Slice(r), 7 => Join(r), 8 => Fstring(r), 9 => BoolInt(r), 10 => Chain(r), 11 => ListOps(r), 12 => DictOps(r), _ => Find(r),
    };

    private static Draft Expr(Random r, string expr, string sol, string? expect = null)
    {
        string code = $"print({expr})\n";
        return Q(r, code, sol + $" print({expr}) prints the result.", expect);
    }

    private static Draft Precedence(Random r)
    {
        int a = Int(r, 1, 9), b = Int(r, 2, 9), c = Int(r, 2, 9);
        return r.Next(3) switch
        {
            0 => Expr(r, $"{a} + {b} * {c}", $"{b} * {c} is done first, since * binds tighter than +: {b * c}. Then {a} + {b * c} = {a + b * c}.", (a + b * c).ToString()),
            1 => Expr(r, $"({a} + {b}) * {c}", $"The parentheses come first: {a} + {b} = {a + b}. Then {a + b} * {c} = {(a + b) * c}.", ((a + b) * c).ToString()),
            _ => Expr(r, $"{a} - {b} - {c}", $"Subtraction is left-associative: {a} - {b} = {a - b}, then {a - b} - {c} = {a - b - c}.", (a - b - c).ToString()),
        };
    }

    private static Draft FloorDiv(Random r)
    {
        int a = r.Next(2) == 0 ? -Int(r, 3, 20) : Int(r, 3, 20), b = Int(r, 2, 9);
        return Expr(r, $"{a} // {b}", $"// is floor division: the quotient rounded toward negative infinity. {a} / {b} = {Math.Round((double)a / b, 3)}, and the greatest whole number not above it is {Floor(a, b)}.", Floor(a, b).ToString());
    }

    private static Draft ModNeg(Random r)
    {
        int a = r.Next(2) == 0 ? -Int(r, 3, 20) : Int(r, 3, 20), b = Int(r, 2, 9);
        return Expr(r, $"{a} % {b}", $"% takes the remainder of floor division, with the sign of the divisor. {a} // {b} = {Floor(a, b)}, and {a} - {Floor(a, b)} * {b} = {Mod(a, b)}.", Mod(a, b).ToString());
    }

    private static Draft FloatRepr(Random r)
    {
        return r.Next(3) switch
        {
            0 => Expr(r, "0.1 + 0.2", "0.1 and 0.2 have no exact binary representation; the nearest doubles are slightly off, and their sum's nearest double prints as 0.30000000000000004."),
            1 => Expr(r, "1e16 + 1", "A float has 53 bits of precision: 1e16 is exactly representable, and the next double after it is 2 away, so 1e16 + 1 rounds to 1e16, printed as 1e+16."),
            _ => Expr(r, "2 ** 0.5", "2 ** 0.5 is a float: the square root of 2 as a double, printed with the shortest repr that round-trips: 1.4142135623730951."),
        };
    }

    private static Draft Round(Random r)
    {
        int a = Int(r, 1, 40);
        double half = a + 0.5;
        bool odd = a % 2 == 1;
        return Expr(r, $"round({half})", $"round rounds a .5 to the nearest even number (banker's rounding). {half} lies between {a} and {a + 1}; the even one is {(odd ? a + 1 : a)}.", (odd ? a + 1 : a).ToString());
    }

    private static Draft Power(Random r)
    {
        int a = Int(r, 2, 5);
        return r.Next(2) == 0
            ? Expr(r, $"-{a} ** 2", $"** binds tighter than unary minus: {a} ** 2 = {a * a}, then the minus applies: -{a * a}.", (-a * a).ToString())
            : Expr(r, $"2 ** {a} ** 2", $"** is right-associative: {a} ** 2 = {a * a} first, then 2 ** {a * a} = {Math.Pow(2, a * a):F0}.", Math.Pow(2, a * a).ToString("F0"));
    }

    private static Draft Slice(Random r)
    {
        string s = new[] { "python", "oracle", "amql", "listing", "binding", "riddle", "grounding", "swap" }[r.Next(8)];
        int i = Int(r, 1, s.Length - 1), j = Int(r, i + 1, s.Length);
        return r.Next(3) switch
        {
            0 => Expr(r, $"\"{s}\"[::-1]", $"A step of -1 walks from the end to the start: \"{s}\" reversed is \"{new string(s.Reverse().ToArray())}\".", new string(s.Reverse().ToArray())),
            1 => Expr(r, $"\"{s}\"[{i}:{j}]", $"The slice [{i}:{j}] takes the characters from index {i} up to but not including {j}: \"{s[i..j]}\".", s[i..j]),
            _ => Expr(r, $"\"{s}\"[{i}]", $"Index {i} (from 0) of \"{s}\" is '{s[i]}'; print shows it without quotes.", s[i].ToString()),
        };
    }

    private static Draft Join(Random r)
    {
        int[] xs = Enumerable.Range(0, Int(r, 2, 5)).Select(_ => Int(r, 1, 99)).ToArray();
        string sep = new[] { ", ", "-", " | ", " " }[r.Next(4)];
        return Expr(r, $"\"{sep}\".join(str(x) for x in {List(xs)})", $"Each element is turned into text and the pieces are joined with \"{sep}\": {string.Join(sep, xs)}.", string.Join(sep, xs));
    }

    private static Draft Fstring(Random r)
    {
        int a = Int(r, 1, 9999), width = Int(r, 5, 8);
        double x = Int(r, 1, 99) / 4.0;
        return r.Next(2) == 0
            ? Expr(r, $"f\"{{{a}:0{width}d}}\"", $"The format 0{width}d pads the integer with leading zeros to {width} digits: {a.ToString().PadLeft(width, '0')}.", a.ToString().PadLeft(width, '0'))
            : Expr(r, $"f\"{{{x.ToString("0.0#", System.Globalization.CultureInfo.InvariantCulture)}:.2f}}\"", $"The format .2f shows two digits after the decimal point: {x.ToString("0.00", System.Globalization.CultureInfo.InvariantCulture)}.", x.ToString("0.00", System.Globalization.CultureInfo.InvariantCulture));
    }

    private static Draft BoolInt(Random r)
    {
        return r.Next(4) switch
        {
            0 => Expr(r, "True + True", "bool is a subtype of int: True is 1 and False is 0, so True + True = 2.", "2"),
            1 => Expr(r, "bool([]), bool(\" \")", "An empty list is false; a string with any character, including a space, is true.", "False True"),
            2 => Expr(r, "3 == 3.0", "int and float compare by value: 3 == 3.0 is True.", "True"),
            _ => Expr(r, "\"ab\" * 3", "Repeating a string concatenates it: \"ab\" * 3 is \"ababab\"; print shows it without quotes.", "ababab"),
        };
    }

    private static Draft Chain(Random r)
    {
        int a = Int(r, 1, 5), b = a + Int(r, 1, 4), c = b + Int(r, 1, 4);
        bool flip = r.Next(2) == 0;
        int middle = flip ? c + 1 : b;
        return Expr(r, $"{a} < {middle} < {c}", $"A chained comparison is {a} < {middle} and {middle} < {c}, evaluated once each. {a} < {middle} is {Bool(a < middle)}; {middle} < {c} is {Bool(middle < c)}. Both must hold.", (a < middle && middle < c) ? "True" : "False");
    }

    private static Draft ListOps(Random r)
    {
        int[] xs = Enumerable.Range(0, Int(r, 3, 6)).Select(_ => Int(r, 1, 20)).ToArray();
        return r.Next(4) switch
        {
            0 => Expr(r, $"{List(xs)} + {List(xs)}", "+ concatenates lists into a new list of {xs.Length * 2} elements.", List(xs.Concat(xs).ToArray())),
            1 => Expr(r, $"sorted({List(xs)}, reverse=True)", "sorted returns a new list in descending order; the original is unchanged.", List(xs.OrderByDescending(x => x).ToArray())),
            2 => Expr(r, $"max({List(xs)}) - min({List(xs)})", $"The largest is {xs.Max()} and the smallest {xs.Min()}; their difference is {xs.Max() - xs.Min()}.", (xs.Max() - xs.Min()).ToString()),
            _ => Expr(r, $"sum({List(xs)}) // len({List(xs)})", $"The sum is {xs.Sum()} over {xs.Length} elements; floor division gives {Floor(xs.Sum(), xs.Length)}.", Floor(xs.Sum(), xs.Length).ToString()),
        };
    }

    private static Draft DictOps(Random r)
    {
        string[] keys = ["a", "b", "c"];
        int[] vals = keys.Select(_ => Int(r, 1, 9)).ToArray();
        string d = "{" + string.Join(", ", keys.Zip(vals, (k, v) => $"\"{k}\": {v}")) + "}";
        return r.Next(3) switch
        {
            0 => Expr(r, $"{d}.get(\"zz\", -1)", "get returns the value for the key, or the default when the key is absent; \"zz\" is absent.", "-1"),
            1 => Expr(r, $"len({d})", $"The dictionary has {keys.Length} keys.", keys.Length.ToString()),
            _ => Expr(r, $"list({d}.keys())", "keys() follows insertion order: the keys in the order they were written.", "[" + string.Join(", ", keys.Select(k => $"'{k}'")) + "]"),
        };
    }

    private static Draft Find(Random r)
    {
        string s = new[] { "entailment", "adapter", "compiler", "scheduler", "kernel" }[r.Next(5)];
        string sub = new[] { "er", "a", "in", "le" }[r.Next(4)];
        int at = s.IndexOf(sub, StringComparison.Ordinal);
        return Expr(r, $"\"{s}\".find(\"{sub}\")", $"find returns the index of the first occurrence, or -1 when there is none: \"{sub}\" in \"{s}\" is at {at}.", at.ToString());
    }

    // ── py.errors ──────────────────────────────────────────────────────────────────────────────

    private static Draft Errors(Random r) => r.Next(8) switch
    {
        0 => Q("print(1 // 0)\n", "Integer division by zero has no defined result: the interpreter raises ZeroDivisionError before anything is printed.", "ZeroDivisionError"),
        1 => Q("items = [10, 20]\nprint(items[2])\n", "The list has indexes 0 and 1; index 2 is past the end, so the lookup raises IndexError.", "IndexError"),
        2 => Q("d = {\"a\": 1}\nprint(d[\"b\"])\n", "The dictionary has no key \"b\"; indexing a missing key raises KeyError.", "KeyError"),
        3 => Q($"print(\"{Int(r, 1, 9)}\" + 1)\n", "A str and an int cannot be added: the + operator raises TypeError.", "TypeError"),
        4 => Q("print(int(\"twelve\"))\n", "int() on text that is not a whole number raises ValueError.", "ValueError"),
        5 => Q("x = None\nprint(x.upper())\n", "None has no attribute upper: the attribute lookup raises AttributeError.", "AttributeError"),
        6 => Q($"total = {Int(r, 1, 9)}\nprint(totl * 2)\n", "The name bound is `total`; `totl` is a different name with no binding, and the lookup raises NameError.", "NameError"),
        _ => Q("print(len(5))\n", "len() needs a sized object; an int has no length, and the call raises TypeError.", "TypeError"),
    };

    // ── py.seqs: small programs ────────────────────────────────────────────────────────────────

    private static Draft Seqs(Random r) => r.Next(4) switch
    {
        0 => WordCount(r), 1 => Dedupe(r), 2 => MatrixSum(r), _ => SwapInPlace(r),
    };

    private static Draft WordCount(Random r)
    {
        string[] words = ["red", "blue", "green", "red", "blue", "red", "amber"];
        int k = Int(r, 4, words.Length);
        string[] take = words.Take(k).ToArray();
        string code = $"counts = {{}}\nfor w in \"{string.Join(" ", take)}\".split(\" \"):\n    counts[w] = counts.get(w, 0) + 1\nprint(counts[\"red\"], counts[\"blue\"])\n";
        int red = take.Count(w => w == "red"), blue = take.Count(w => w == "blue");
        string sol = $"The list is turned into a string and split on spaces, giving the same {k} words. counts.get(w, 0) + 1 starts each word at 0 and adds 1 each time it is seen. \"red\" appears {red} times and \"blue\" {blue} times. print(counts[\"red\"], counts[\"blue\"]) prints {red} {blue}.";
        return Q(code, sol, $"{red} {blue}");
    }

    private static Draft Dedupe(Random r)
    {
        int[] xs = Enumerable.Range(0, Int(r, 5, 8)).Select(_ => Int(r, 1, 6)).ToArray();
        string code = $"seen = {{}}\nfor v in {List(xs)}:\n    seen.setdefault(v, True)\nprint(list(seen))\n";
        int[] uniq = xs.Distinct().ToArray();
        string sol = $"A dictionary keeps its keys in insertion order and never repeats a key, so setdefault records each value the first time it appears. The first appearances in order are {List(uniq)}. list(seen) gives those keys. print(list(seen)) prints {List(uniq)}.";
        return Q(code, sol, List(uniq));
    }

    private static Draft MatrixSum(Random r)
    {
        int rows = Int(r, 2, 3), cols = Int(r, 2, 3);
        int[][] m = Enumerable.Range(0, rows).Select(_ => Enumerable.Range(0, cols).Select(_ => Int(r, 1, 9)).ToArray()).ToArray();
        string code = $"grid = [{string.Join(", ", m.Select(row => List(row)))}]\ntotal = 0\nfor row in grid:\n    for v in row:\n        total += v\nprint(total)\n";
        int sum = m.SelectMany(x => x).Sum();
        string sol = $"The outer loop takes each row and the inner loop each value in it, adding all {rows * cols} values: {string.Join(" + ", m.SelectMany(x => x))} = {sum}. print(total) prints {sum}.";
        return Q(code, sol, sum.ToString());
    }

    private static Draft SwapInPlace(Random r)
    {
        int[] xs = Enumerable.Range(0, Int(r, 4, 6)).Select(_ => Int(r, 1, 9)).ToArray();
        int i = Int(r, 0, xs.Length - 2);
        string code = $"a = {List(xs)}\na[{i}], a[{i + 1}] = a[{i + 1}], a[{i}]\nprint(a)\n";
        int[] outp = (int[])xs.Clone(); (outp[i], outp[i + 1]) = (outp[i + 1], outp[i]);
        string sol = $"The right side is evaluated first with the current values, so the tuple is ({xs[i + 1]}, {xs[i]}); the two targets then receive them, swapping the elements at {i} and {i + 1}. The list becomes {List(outp)}.";
        return Q(code, sol, List(outp));
    }

    private static int Floor(int a, int b) => (int)Math.Floor((double)a / b);
    private static int Mod(int a, int b) => a - Floor(a, b) * b;
    private static string Bool(bool b) => b ? "true" : "false";
}
