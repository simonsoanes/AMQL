using System.Globalization;
using System.Reflection;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;

namespace Amql.Oracle;

/// <summary>
/// Generated C# with a known outcome. Every snippet is compiled by Roslyn against the runtime's
/// own reference assemblies, so the compiler is the oracle for <c>cs.compile</c> (does it compile;
/// if not, which diagnostic — CS0103 for a name that does not exist, CS0165 for a local read before
/// assignment, the conversion and operator codes). Programs that compile are run in this process
/// with their output captured, which is the oracle for <c>cs.vars</c>: what the snippet prints, or
/// the exception it raises. <c>cs.reflect</c> asks facts of the loaded runtime, and <c>cs.bcl</c>
/// computes the result of a BCL call by making it. As with Python, the solution is written by the
/// template that knows the path.
/// </summary>
public static class DotNetOracle
{
    public static readonly string[] Families = ["cs.compile", "cs.vars", "cs.reflect", "cs.bcl"];

    private const string Usings = "using System; using System.Collections.Generic; using System.Linq; using System.Globalization; using System.IO; using System.Text;\n";

    /// <summary>One case: the question to ask, the full program the oracle compiles and runs, the
    /// solution as steps, and what the template itself expects the compiler or runtime to answer.</summary>
    public sealed record Draft(string Prompt, string Source, string Solution, string? Expect);

    public static Draft DraftCase(string family, Random r) => family switch
    {
        "cs.compile" => Compile(r),
        "cs.vars" => Vars(r),
        "cs.reflect" => Reflect(r),
        "cs.bcl" => Bcl(r),
        _ => throw new ArgumentException($"unknown C# family '{family}'"),
    };

    private static int Int(Random r, int lo, int hi) => r.Next(lo, hi + 1);
    private static string Q(string code, string extra = "") => "What does this C# program print? Assume the common namespaces are imported (System, System.Collections.Generic, System.Linq, System.Globalization, System.IO, System.Text) and the culture is invariant. If it does not compile, give the compiler's diagnostic id (for example CS0103). If it throws, give the exception type's name.\n" + extra + "\n```csharp\n" + code + "\n```";

    private static string Wrap(string body, string types = "") => Usings + types + "public static class Program {\n    public static void Main() {\n" + string.Join("\n", body.Split('\n').Select(l => "        " + l)) + "\n    }\n}\n";

    // ── the oracle: compile and run ────────────────────────────────────────────────────────────

    private static readonly Lazy<MetadataReference[]> References = new(() =>
        ((string?)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") ?? "").Split(Path.PathSeparator)
            .Where(File.Exists).Select(p => MetadataReference.CreateFromFile(p)).ToArray());

    /// <summary>Compiles the program and returns its diagnostics, in order.</summary>
    public static IReadOnlyList<Diagnostic> Diagnose(string source)
    {
        var tree = CSharpSyntaxTree.ParseText(source);
        var compilation = CSharpCompilation.Create("oracle", [tree], References.Value,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary, optimizationLevel: OptimizationLevel.Release));
        return compilation.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error).ToList();
    }

    /// <summary>Compiles and runs the program; what it printed, or the exception it raised.</summary>
    public static (string? Output, string? Error) Run(string source)
    {
        var tree = CSharpSyntaxTree.ParseText(source);
        var compilation = CSharpCompilation.Create("oracle", [tree], References.Value,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary, optimizationLevel: OptimizationLevel.Release));
        using var ms = new MemoryStream();
        var result = compilation.Emit(ms);
        if (!result.Success)
        {
            return (null, "does not compile: " + string.Join(", ", result.Diagnostics.Where(d => d.Severity == DiagnosticSeverity.Error).Select(d => d.Id)));
        }
        var assembly = Assembly.Load(ms.ToArray());
        var program = assembly.GetType("Program") ?? throw new InvalidOperationException("no Program type");
        var main = program.GetMethod("Main", BindingFlags.Public | BindingFlags.Static) ?? throw new InvalidOperationException("no Main");
        var captured = new StringWriter();
        var was = Console.Out;
        try
        {
            Console.SetOut(captured);
            main.Invoke(null, null);
            return (captured.ToString().Trim(), null);
        }
        catch (TargetInvocationException e) when (e.InnerException is not null)
        {
            return (captured.ToString().Trim().Length == 0 ? null : captured.ToString().Trim(), e.InnerException.GetType().Name);
        }
        finally
        {
            Console.SetOut(was);
        }
    }

    /// <summary>The answer for a program: the first diagnostic id, else what it printed, else the exception.</summary>
    public static string AnswerOf(string source)
    {
        var errors = Diagnose(source);
        if (errors.Count > 0)
        {
            return errors[0].Id;
        }
        var (output, error) = Run(source);
        return error is not null ? (error.StartsWith("does not compile") ? errors.Select(e => e.Id).FirstOrDefault() ?? "compiles" : error) : output ?? string.Empty;
    }

    // ── cs.compile ──────────────────────────────────────────────────────────────────────────────

    private static Draft Compile(Random r)
    {
        // Names whose capitalised form is not a type in the imported namespaces (Index would be
        // System.Index, and the case-sensitivity template reads the name capitalised).
        string n = new[] { "count", "total", "value", "step", "limit", "result" }[r.Next(6)];
        int a = Int(r, 1, 20), b = Int(r, 2, 9);
        (string Body, string Sol, string Expect) t = r.Next(11) switch
        {
            0 => ($"int {n} = {a};\nConsole.WriteLine({n} + stepSize);", $"`stepSize` is never declared anywhere in the program: a name that does not exist is CS0103.", "CS0103"),
            1 => ($"int {n} = {a};\nConsole.WriteLine({char.ToUpper(n[0])}{n[1..]} + 1);", "C# names are case-sensitive: the program declares `total` and reads `Total`, which is a different, undeclared name: CS0103.", "CS0103"),
            2 => ($"if ({a} > {b}) {{\n    int inner = {a} * {b};\n}}\nConsole.WriteLine(inner);", "A local declared inside a block exists only to the end of that block. `inner` is gone after the if, so reading it below is CS0103.", "CS0103"),
            3 => ($"int {n};\nif (Environment.TickCount > 0) {{\n    {n} = {a};\n}}\nConsole.WriteLine({n});", $"A local variable must be assigned on every path before it is read. The condition depends on the clock, so the compiler cannot tell whether the if runs, and there is no else: at WriteLine it cannot prove {n} was assigned: CS0165.", "CS0165"),
            4 => ($"int {n} = {a}.{b};", $"A double literal cannot be assigned to an int implicitly (the conversion could lose the fraction): CS0266. Write `(int){a}.{b}` or `double {n}`.", "CS0266"),
            5 => ($"int {n} = \"{a}\";", "A string is not a number to the compiler: no implicit conversion from string to int exists. Use int.Parse: CS0029.", "CS0029"),
            6 => ($"bool flag = {a};", "An int does not convert to bool implicitly (C# has no truthiness for numbers): CS0029. Compare instead, as in `flag = {a} != 0`.", "CS0029"),
            7 => ($"var {n} = null;", "`var` needs a type to infer from, and null has none: CS0815. Give the type, as in `string {n} = null;`.", "CS0815"),
            8 => ($"int {n} = {a}\nConsole.WriteLine({n});", "The first statement has no semicolon; the parser reads the next line as part of it and reports the missing one: CS1002.", "CS1002"),
            9 => ($"string text = 'a';\nConsole.WriteLine(text + 'b');", "A char is not a string: `'a'` is a char and cannot be assigned to string (CS0029). It would be `\"a\"`.", "CS0029"),
            _ => ($"int {n} = {a} / {b};\nConsole.WriteLine({n});", $"This compiles: two ints divide as whole numbers, {a} / {b} = {a / b}, and the result is an int.", (a / b).ToString()),
        };
        string src = Wrap(t.Body);
        string answer = AnswerOf(src);
        bool diagnostic = answer.StartsWith("CS", StringComparison.Ordinal);
        string sol = t.Sol + (diagnostic ? $" The first error the compiler reports is {answer}." : $" The program compiles and prints {Describe(answer)}.");
        return new(Q(t.Body), src, sol, t.Expect);
    }

    // ── cs.vars: what a compiled program does ───────────────────────────────────────────────────

    private static Draft Vars(Random r)
    {
        (string Body, string Sol, string? Expect) t = r.Next(10) switch
        {
            0 => Division(r),
            1 => Overflow(r),
            2 => Closure(r),
            3 => StructCopy(r),
            4 => ModifyWhileEnumerating(r),
            5 => NullableValue(r),
            6 => StringEquality(r),
            7 => Checked(r),
            8 => Compound(r),
            _ => DeferredLinq(r),
        };
        bool isStruct = t.Sol.Contains("struct", StringComparison.Ordinal);
        string src = Wrap(t.Body, isStruct ? "struct Point { public int X; }\n" : "");
        var (output, error) = Run(src);
        return new(Q(isStruct ? "struct Point { public int X; }\n" + t.Body : t.Body), src, t.Sol + " " + (error is null ? $"The program prints {Describe(output)}." : $"The program throws {error}."), t.Expect);
    }

    private static string Describe(string? output) => output is null || output.Length == 0 ? "nothing" : $"\"{output}\"";
    private static (string, string, string?) Division(Random r)
    {
        int a = Int(r, 3, 50), b = Int(r, 2, 9);
        return ($"Console.WriteLine({a} / {b});", $"Integer division truncates toward zero: {a} / {b} = {a / b}, with the remainder dropped. To keep the fraction, one side must be a double.", (a / b).ToString());
    }

    private static (string, string, string?) Overflow(Random r)
    {
        bool wrap = r.Next(2) == 0;
        return wrap
            ? ($"int max = int.MaxValue;\nConsole.WriteLine(max + 1);", "By default integer arithmetic is unchecked: int.MaxValue + 1 wraps around to int.MinValue, which is -2147483648.", int.MinValue.ToString())
            : ($"int max = int.MaxValue;\nConsole.WriteLine(checked(max + 1));", "Inside checked, an overflow is not wrapped but thrown: System.OverflowException, before anything is printed.", "OverflowException");
    }

    private static (string, string, string?) Closure(Random r)
    {
        string n = new[] { "count", "step", "factor" }[r.Next(3)];
        int a = Int(r, 1, 9), d = Int(r, 1, 9);
        return ($"int {n} = {a};\nFunc<int> read = () => {n} + {d};\n{n} = {n} * 10;\nConsole.WriteLine(read());", $"The lambda closes over the variable, not its value at capture time. By the time read() runs, {n} is {a * 10}, so it returns {a * 10 + d}.", (a * 10 + d).ToString());
    }

    private static (string, string, string?) StructCopy(Random r)
    {
        int a = Int(r, 1, 9);
        return ($"var p1 = new Point {{ X = {a} }};\nvar p2 = p1;\np2.X = 99;\nConsole.WriteLine(p1.X + \" \" + p2.X);", $"A struct is copied on assignment. p2 is a separate copy, so changing p2.X leaves p1.X at {a}. The program prints {a} 99.", $"{a} 99");
    }

    private static (string, string, string?) ModifyWhileEnumerating(Random r)
    {
        int a = Int(r, 1, 9);
        return ($"var list = new List<int> {{ 1, 2, 3 }};\nforeach (var v in list) {{\n    if (v == 2) list.Add({a});\n    Console.WriteLine(v);\n}}", "A List<T>'s enumerator notices when the list changes during enumeration and throws InvalidOperationException on the next MoveNext; the 1 is printed first.", "InvalidOperationException");
    }

    private static (string, string, string?) NullableValue(Random r)
    {
        int a = Int(r, 1, 9);
        return ($"int? maybe = null;\nConsole.WriteLine(maybe.HasValue ? maybe.Value : {a});", "maybe is null, so HasValue is false and the program prints the fallback, without touching .Value (which would throw).", a.ToString());
    }

    private static (string, string, string?) StringEquality(Random r)
    {
        int a = Int(r, 1, 9);
        return ($"string s1 = new string('x', {a});\nstring s2 = new string('x', {a});\nConsole.WriteLine(s1 == s2);\nConsole.WriteLine((object)s1 == (object)s2);", "string's == compares contents, so two equal strings are equal even when they are different objects: True. Cast to object, the comparison is by reference, and the two separate strings are different objects: False.", "True False");
    }

    private static (string, string, string?) Checked(Random r)
    {
        int a = Int(r, 1000, 9999), m = Int(r, 10, 40);
        short v = unchecked((short)(a * m));
        return ($"short s = {a};\ns = (short)(s * {m});\nConsole.WriteLine(s);", $"The multiplication is done as int ({a} * {m} = {a * m}) and then cast to short, which keeps the low 16 bits with no check: {v}. There is no exception; the value is simply truncated.", v.ToString());
    }

    private static (string, string, string?) Compound(Random r)
    {
        int a = Int(r, 1, 20), b = Int(r, 2, 9);
        return ($"int total = {a};\ntotal /= {b};\ntotal += 1;\nConsole.WriteLine(total);", $"Compound assignment on ints uses integer division: {a} / {b} = {a / b}, then + 1 = {a / b + 1}.", (a / b + 1).ToString());
    }

    private static (string, string, string?) DeferredLinq(Random r)
    {
        int a = Int(r, 1, 5);
        return ($"var numbers = new List<int> {{ 1, 2, 3 }};\nvar query = numbers.Where(n => n > 1);\nnumbers.Add({a + 10});\nConsole.WriteLine(string.Join(\",\", query));", "A LINQ query is evaluated when it is enumerated, not when it is built, so the element added afterwards is seen: the query yields every number greater than 1 at enumeration time.", $"2,3,{a + 10}");
    }

    // ── cs.reflect: facts of the loaded runtime ─────────────────────────────────────────────────

    private static Draft Reflect(Random r)
    {
        (string Prompt, string Sol, string Answer) t = r.Next(6) switch
        {
            0 => ("What does typeof(string).Name evaluate to?", "`Name` is the type's simple name, without its namespace: \"String\".", typeof(string).Name),
            1 => ("Is System.DateTime a class, a struct, or an interface?", $"Reflection says DateTime IsClass={typeof(DateTime).IsClass}, IsValueType={typeof(DateTime).IsValueType}, IsInterface={typeof(DateTime).IsInterface}.", typeof(DateTime).IsValueType ? "struct" : "class"),
            2 => ("What is the return type of the property List<int>.Count? Write the type's name.", $"Reflection gives the property's type as {typeof(List<int>).GetProperty(nameof(List<int>.Count))!.PropertyType.Name}.", typeof(List<int>).GetProperty(nameof(List<int>.Count))!.PropertyType.Name),
            3 => ("What is the name of the generic type definition behind IEnumerable<int>, as reflection spells it?", "IEnumerable<int> is a closed generic type; its generic type definition is the open IEnumerable<T>, whose name reflection writes with its arity: IEnumerable`1.", typeof(IEnumerable<int>).GetGenericTypeDefinition().Name),
            4 => ("How many public instance methods does System.String declare itself (DeclaredOnly, Public | Instance)?", $"Reflection over typeof(string).GetMethods(BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly) gives {typeof(string).GetMethods(BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly).Length} methods.", typeof(string).GetMethods(BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly).Length.ToString()),
            _ => ("What is the underlying type of the enum System.DayOfWeek? Write the type's name.", $"An enum's underlying type is found with Enum.GetUnderlyingType: {Enum.GetUnderlyingType(typeof(DayOfWeek)).Name}.", Enum.GetUnderlyingType(typeof(DayOfWeek)).Name),
        };
        return new(t.Prompt + "\n\n" + OracleCase.Instruction, string.Empty, t.Sol, t.Answer);
    }

    // ── cs.bcl: what a BCL call gives ───────────────────────────────────────────────────────────

    private static Draft Bcl(Random r)
    {
        (string Body, string Sol, string? Expect) t = r.Next(10) switch
        {
            0 => ($"Console.WriteLine(string.Join(\"-\", new[] {{ {Int(r, 1, 9)}, {Int(r, 10, 99)} }}));", "string.Join places the separator between the elements, not around them.", null),
            1 => ($"Console.WriteLine(Math.Round(2.5));\nConsole.WriteLine(Math.Round(3.5));", "Math.Round with one argument rounds to the nearest even (banker's rounding): 2.5 → 2, 3.5 → 4.", "2\n4"),
            2 => ($"Console.WriteLine((0.1 + 0.2).ToString(CultureInfo.InvariantCulture));", "0.1 and 0.2 are not exact in binary floating point, and their sum prints as the nearest double's shortest form: 0.30000000000000004.", "0.30000000000000004"),
            3 => ($"Console.WriteLine(int.Parse(\"{Int(r, 1, 99)}\") + int.Parse(\"{Int(r, 1, 99)}\"));", "int.Parse reads each string as a whole number; the two are added.", null),
            4 => ($"var d = new DateTime(2026, 1, {Int(r, 25, 31)});\nConsole.WriteLine(d.AddDays({Int(r, 1, 9)}).ToString(\"yyyy-MM-dd\", CultureInfo.InvariantCulture));", "AddDays moves the date by whole days, across the month boundary as needed.", null),
            5 => ($"Console.WriteLine(string.Format(CultureInfo.InvariantCulture, \"{{0,5}}|{{1,-5}}|\", {Int(r, 1, 99)}, \"ab\"));", "An alignment of 5 pads to five characters: right-aligned for a positive width, left-aligned for a negative one.", null),
            6 => ($"Console.WriteLine(\"{Int(r, 1, 9)}\".PadLeft({Int(r, 4, 8)}, '0'));", "PadLeft pads on the left with the given character up to the total width.", null),
            7 => ($"Console.WriteLine(Enumerable.Range(1, {Int(r, 3, 8)}).Where(n => n % 2 == 1).Sum());", "Range(1, k) gives 1..k; Where keeps the odd numbers; Sum adds them.", null),
            8 => ($"Console.WriteLine(TimeSpan.FromMinutes({Int(r, 60, 200)}).ToString());", "TimeSpan prints days, hours and minutes in the canonical form d.hh:mm:ss.", null),
            _ => ($"Console.WriteLine(string.Join(\",\", new[] {{ 3, 1, 2 }}.OrderBy(n => n).Select(n => n * {Int(r, 2, 5)})));", "OrderBy sorts ascending, then Select multiplies each.", null),
        };
        string src = Wrap(t.Body);
        var (output, error) = Run(src);
        string answer = error ?? output ?? string.Empty;
        string sol = (t.Sol ?? "The call's result follows from the BCL's documented behaviour; the oracle made the same call to be sure.") + $" The program prints {Describe(output)}.";
        return new(Q(t.Body), src, sol, t.Expect ?? answer);
    }
}
