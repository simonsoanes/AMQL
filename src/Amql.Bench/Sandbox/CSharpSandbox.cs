using System.Collections.Immutable;
using System.Diagnostics;
using System.Reflection;
using System.Runtime.Loader;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Emit;

namespace Amql.Bench.Sandbox;

/// <summary>One compiler message, shaped the way dotnet build prints it.</summary>
public sealed record BuildMessage(string File, int Line, int Column, string Severity, string Code, string Message)
{
    public override string ToString() => $"{File}({Line},{Column}): {Severity} {Code}: {Message}";
}

public sealed record BuildResult(bool Succeeded, IReadOnlyList<BuildMessage> Errors, IReadOnlyList<BuildMessage> Warnings, int SourceFiles,
    double Milliseconds)
{
    internal byte[]? Image { get; init; }
    internal byte[]? Symbols { get; init; }
}

public sealed record TestOutcome(string Name, string Outcome, double Milliseconds, string? Message, string? StackTrace, string Output);

public sealed record TestRun(BuildResult Build, IReadOnlyList<TestOutcome> Results)
{
    public int Passed => Results.Count(r => r.Outcome == "passed");
    public int Failed => Results.Count(r => r.Outcome == "failed");
    public int Skipped => Results.Count(r => r.Outcome == "skipped");
}

/// <summary>
/// Compiles the C# files of a virtual workspace in memory and runs their
/// xUnit-style tests in this process: every file is checked against
/// <see cref="ApiPolicy"/>, rewritten to call the step budget
/// (<see cref="BudgetRewriter"/>), compiled with Roslyn, loaded into a
/// collectible load context and run test by test on a thread of its own,
/// under a step, time, memory and stack budget. Nothing it runs can reach the
/// file system, start a process or open a socket.
/// </summary>
public static class CSharpSandbox
{
    private static readonly Lazy<ImmutableArray<MetadataReference>> References = new(LoadReferences);

    private static readonly CSharpParseOptions ParseOptions = new(LanguageVersion.Latest, DocumentationMode.None);

    /// <summary>Limits for each test: steps (loop iterations and calls), wall time, bytes allocated.</summary>
    public sealed record Limits(long MaxSteps = 50_000_000, int Milliseconds = 10_000, long MaxAllocatedBytes = 512L << 20);

    public static BuildResult Build(VirtualFileSystem vfs) => Compile(vfs, emit: false);

    private static BuildResult Compile(VirtualFileSystem vfs, bool emit)
    {
        var clock = Stopwatch.StartNew();
        var sources = vfs.Files.Where(f => f.EndsWith(".cs", StringComparison.OrdinalIgnoreCase)).ToList();
        var trees = sources.Select(f => CSharpSyntaxTree.ParseText(Text(vfs.Read(f)), ParseOptions, f)).ToList();
        var framework = CSharpSyntaxTree.ParseText(Text(TestFrameworkSource.Text), ParseOptions, TestFrameworkSource.Path);
        var options = new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary,
                nullableContextOptions: NullableContextOptions.Enable, optimizationLevel: OptimizationLevel.Debug,
                allowUnsafe: false, concurrentBuild: false)
            .WithUsings("System", "System.Collections.Generic", "System.Linq", "System.Text");
        string name = "Workspace_" + Guid.NewGuid().ToString("N")[..8];
        var compilation = CSharpCompilation.Create(name, trees.Append(framework), References.Value, options);

        // Implicit usings, the way an SDK project has them.
        var globalUsings = CSharpSyntaxTree.ParseText(
            Text("global using System; global using System.Collections.Generic; global using System.Linq; global using System.Text;"),
            ParseOptions, "<bench>/GlobalUsings.cs");
        compilation = compilation.AddSyntaxTrees(globalUsings);

        var diagnostics = compilation.GetDiagnostics();
        var errors = diagnostics.Where(d => d.Severity == DiagnosticSeverity.Error).Select(Message).ToList();
        var warnings = diagnostics.Where(d => d.Severity == DiagnosticSeverity.Warning && !d.Location.GetLineSpan().Path.StartsWith("<bench>", StringComparison.Ordinal))
            .Select(Message).ToList();
        if (errors.Count == 0)
        {
            errors.AddRange(ApiPolicy.Check(compilation, trees)
                .Select(v => new BuildMessage(v.Path, v.Line, v.Column, "error", "BENCH001", v.Message)));
        }
        if (errors.Count > 0 || !emit)
        {
            return new BuildResult(errors.Count == 0, errors, warnings, sources.Count, clock.Elapsed.TotalMilliseconds);
        }

        // The budget goes in only now, so that what the model sees matches its own files.
        var rewritten = trees.Select(t => BudgetRewriter.Rewrite(t, compilation.GetSemanticModel(t))).ToList();
        var guarded = compilation.RemoveAllSyntaxTrees().AddSyntaxTrees(rewritten.Append(framework).Append(globalUsings));
        using var pe = new MemoryStream();
        using var pdb = new MemoryStream();
        var result = guarded.Emit(pe, pdb, options: new EmitOptions(debugInformationFormat: DebugInformationFormat.PortablePdb));
        if (!result.Success)
        {
            var internalErrors = result.Diagnostics.Where(d => d.Severity == DiagnosticSeverity.Error)
                .Select(d => Message(d) with { Code = "BENCH000", Message = "internal sandbox error: " + d.GetMessage() }).ToList();
            return new BuildResult(false, internalErrors, warnings, sources.Count, clock.Elapsed.TotalMilliseconds);
        }
        return new BuildResult(true, errors, warnings, sources.Count, clock.Elapsed.TotalMilliseconds)
        {
            Image = pe.ToArray(),
            Symbols = pdb.ToArray(),
        };
    }

    private static Microsoft.CodeAnalysis.Text.SourceText Text(string text) =>
        Microsoft.CodeAnalysis.Text.SourceText.From(text, System.Text.Encoding.UTF8);

    private static BuildMessage Message(Diagnostic d)
    {
        var span = d.Location.GetLineSpan();
        return new BuildMessage(span.Path.Length == 0 ? "<project>" : span.Path, span.StartLinePosition.Line + 1, span.StartLinePosition.Character + 1,
            d.Severity == DiagnosticSeverity.Error ? "error" : "warning", d.Id, d.GetMessage(System.Globalization.CultureInfo.InvariantCulture));
    }

    /// <summary>
    /// Builds the workspace and runs its tests. A filter keeps tests whose full
    /// name equals it, or contains it (case-insensitive) when no name equals it;
    /// several filters may be given separated by '|'.
    /// </summary>
    public static TestRun RunTests(VirtualFileSystem vfs, string? filter = null, Limits? limits = null)
    {
        limits ??= new Limits();
        var build = Compile(vfs, emit: true);
        if (!build.Succeeded || build.Image is null)
        {
            return new TestRun(build, []);
        }
        var context = new AssemblyLoadContext("bench-" + Guid.NewGuid().ToString("N")[..8], isCollectible: true);
        try
        {
            var assembly = context.LoadFromStream(new MemoryStream(build.Image), new MemoryStream(build.Symbols!));
            var tests = Discover(assembly);
            var selected = Select(tests, filter);
            var results = new List<TestOutcome>();
            foreach (var test in selected)
            {
                results.Add(Execute(assembly, test, limits));
            }
            return new TestRun(build, results);
        }
        finally
        {
            context.Unload();
        }
    }

    /// <summary>The full names of a workspace's tests, without running them.</summary>
    public static (BuildResult Build, List<string> Tests) ListTests(VirtualFileSystem vfs)
    {
        var build = Compile(vfs, emit: true);
        if (!build.Succeeded || build.Image is null)
        {
            return (build, []);
        }
        var context = new AssemblyLoadContext("bench-list", isCollectible: true);
        try
        {
            var assembly = context.LoadFromStream(new MemoryStream(build.Image));
            return (build, Discover(assembly).Select(t => t.Name).ToList());
        }
        finally
        {
            context.Unload();
        }
    }

    private sealed record Test(string Name, MethodInfo Method, object?[][]? Cases, string? Skip);

    private static List<Test> Discover(Assembly assembly)
    {
        var tests = new List<Test>();
        foreach (var type in assembly.GetTypes().Where(t => t.IsClass && !t.IsAbstract && t.Namespace is not ("Xunit" or "BenchRuntime")))
        {
            foreach (var method in type.GetMethods(BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly))
            {
                var attributes = method.GetCustomAttributes(inherit: false);
                var fact = attributes.FirstOrDefault(a => a.GetType().FullName is "Xunit.FactAttribute" or "Xunit.TheoryAttribute");
                if (fact is null)
                {
                    continue;
                }
                string? skip = fact.GetType().GetProperty("Skip")?.GetValue(fact) as string;
                object?[][]? cases = null;
                if (fact.GetType().FullName == "Xunit.TheoryAttribute")
                {
                    cases = attributes.Where(a => a.GetType().FullName == "Xunit.InlineDataAttribute")
                        .Select(a => (object?[])a.GetType().GetProperty("Data")!.GetValue(a)!).ToArray();
                }
                tests.Add(new Test($"{type.FullName!.Replace('+', '.')}.{method.Name}", method, cases, skip));
            }
        }
        return tests.OrderBy(t => t.Name, StringComparer.Ordinal).ToList();
    }

    private static List<Test> Select(List<Test> tests, string? filter)
    {
        if (string.IsNullOrWhiteSpace(filter))
        {
            return tests;
        }
        var parts = filter.Split('|', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        // "FullyQualifiedName~X" and "Name=X" (dotnet test's filter forms) are accepted too.
        parts = parts.Select(p => p.Contains('~') ? p[(p.IndexOf('~') + 1)..] : p.Contains('=') ? p[(p.IndexOf('=') + 1)..] : p).ToArray();
        return tests.Where(t => parts.Any(p => t.Name == p || t.Name.Contains(p, StringComparison.OrdinalIgnoreCase))).ToList();
    }

    private static readonly object ConsoleGate = new();

    private static TestOutcome Execute(Assembly assembly, Test test, Limits limits)
    {
        if (test.Skip is not null)
        {
            return new TestOutcome(test.Name, "skipped", 0, test.Skip, null, "");
        }
        var budget = assembly.GetType("BenchRuntime.Budget")!;
        var start = budget.GetMethod("Start")!;
        var tripped = budget.GetField("Tripped")!;
        var clock = Stopwatch.StartNew();
        Exception? failure = null;
        var output = new StringWriter();
        var cases = test.Cases ?? [null!];
        if (test.Cases is { Length: 0 })
        {
            return new TestOutcome(test.Name, "failed", 0, "A [Theory] has no [InlineData]", null, "");
        }

        void Body()
        {
            foreach (var data in cases)
            {
                start.Invoke(null, [limits.MaxSteps, (long)limits.Milliseconds, limits.MaxAllocatedBytes]);
                try
                {
                    object? instance = test.Method.IsStatic ? null : Activator.CreateInstance(test.Method.DeclaringType!);
                    var args = data is null ? null : Arguments(test.Method, data);
                    test.Method.Invoke(instance, args);
                    if (tripped.GetValue(null) is string why)
                    {
                        failure = new TimeoutException(why);
                        return;
                    }
                }
                catch (TargetInvocationException e) when (e.InnerException is not null)
                {
                    failure = tripped.GetValue(null) is string why ? new TimeoutException(why) : e.InnerException;
                    if (data is not null && failure is not TimeoutException)
                    {
                        failure = new CaseFailure($"[{string.Join(", ", data.Select(Show))}] {failure.Message}", failure);
                    }
                    return;
                }
                catch (Exception e) when (e is ArgumentException or MissingMethodException or MemberAccessException)
                {
                    failure = e;
                    return;
                }
            }
        }

        bool finished;
        lock (ConsoleGate)
        {
            var previous = Console.Out;
            Console.SetOut(output);
            try
            {
                var thread = new Thread(Body, 64 << 20) { IsBackground = true, Priority = ThreadPriority.BelowNormal, Name = "bench-test" };
                thread.Start();
                finished = thread.Join(limits.Milliseconds + 5_000);
            }
            finally
            {
                Console.SetOut(previous);
            }
        }
        string text = output.ToString();
        if (text.Length > 8_000)
        {
            text = text[..8_000] + "\n... [output truncated]";
        }
        double ms = clock.Elapsed.TotalMilliseconds;
        if (!finished)
        {
            return new TestOutcome(test.Name, "failed", ms, "the test did not finish within its time limit", null, text);
        }
        if (failure is null)
        {
            return new TestOutcome(test.Name, "passed", ms, null, null, text);
        }
        var root = failure is CaseFailure { InnerException: { } inner } ? inner : failure;
        string message = failure is TimeoutException ? failure.Message
            : root.GetType().FullName is "Xunit.XunitException" ? failure.Message
            : $"{root.GetType().FullName}: {failure.Message}";
        return new TestOutcome(test.Name, "failed", ms, message, Trace(root), text);
    }

    private sealed class CaseFailure(string message, Exception inner) : Exception(message, inner);

    private static string Show(object? value) => value switch
    {
        null => "null",
        string s => $"\"{s}\"",
        _ => Convert.ToString(value, System.Globalization.CultureInfo.InvariantCulture) ?? "",
    };

    private static object?[] Arguments(MethodInfo method, object?[] data)
    {
        var parameters = method.GetParameters();
        if (parameters.Length != data.Length)
        {
            throw new ArgumentException($"[InlineData] has {data.Length} values for {parameters.Length} parameters");
        }
        var args = new object?[data.Length];
        for (int i = 0; i < data.Length; i++)
        {
            var target = Nullable.GetUnderlyingType(parameters[i].ParameterType) ?? parameters[i].ParameterType;
            args[i] = data[i] is null || target.IsInstanceOfType(data[i]) ? data[i]
                : target.IsEnum ? Enum.ToObject(target, data[i]!)
                : Convert.ChangeType(data[i], target, System.Globalization.CultureInfo.InvariantCulture);
        }
        return args;
    }

    /// <summary>The frames of a stack trace that are in the workspace's own files.</summary>
    private static string? Trace(Exception e)
    {
        var lines = (e.StackTrace ?? "").Split('\n').Select(l => l.TrimEnd())
            .Where(l => l.Contains(" in ", StringComparison.Ordinal) && !l.Contains("<bench>", StringComparison.Ordinal))
            .Select(l => l.Replace("global::BenchRuntime.Budget.", "")).ToList();
        return lines.Count == 0 ? null : string.Join('\n', lines);
    }

    private static unsafe ImmutableArray<MetadataReference> LoadReferences()
    {
        string[] names =
        [
            "System.Private.CoreLib", "System.Runtime", "System.Collections", "System.Linq", "System.Text.RegularExpressions",
            "System.Runtime.Numerics", "System.Console", "System.Memory", "System.Collections.Concurrent", "System.ObjectModel",
            "netstandard",
        ];
        var references = ImmutableArray.CreateBuilder<MetadataReference>();
        foreach (string name in names)
        {
            Assembly assembly;
            try
            {
                assembly = name == "System.Private.CoreLib" ? typeof(object).Assembly : Assembly.Load(name);
            }
            catch (IOException)
            {
                continue;
            }
            // Works in a single-file build too, where assemblies have no path.
            if (System.Reflection.Metadata.AssemblyExtensions.TryGetRawMetadata(assembly, out byte* blob, out int length))
            {
                var module = ModuleMetadata.CreateFromMetadata((IntPtr)blob, length);
                references.Add(AssemblyMetadata.Create(module).GetReference(display: name));
            }
        }
        return references.ToImmutable();
    }
}
