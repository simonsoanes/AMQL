using System.Text.Json.Nodes;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Amql.Oracle;

/// <summary>
/// Diagnostic pairs from real code. The substrate is a method from a repository on this machine
/// that compiles on its own (wrapped in a class with the common namespaces, checked with Roslyn);
/// one programmatic mutation is applied, the compiler names the first error, and the pair is kept
/// only when the unmutated method compiles cleanly and the mutated one fails with the diagnostic
/// the mutation intends — the mutation's intent and the compiler are the two constructions. The
/// row asks for the diagnostic id, so the answer is exact; the solution says what it means here
/// and the fix (the line as it was). Real code, real diagnostics, no model in the loop.
/// </summary>
public static class CSharpDiagnoseOracle
{
    public static readonly string[] Families = ["cs.diagnose"];

    public sealed record Case(string Prompt, string Diagnostic, string Solution);

    private const string Usings = "using System; using System.Collections.Generic; using System.Linq; using System.Globalization; using System.Text; using System.IO; using System.Threading; using System.Threading.Tasks;\n";
    private const string Header = "The C# method below does not compile. Give the compiler's diagnostic code for its first error (the CS number), then the fix in one line.\n\n";

    /// <summary>Where the methods come from: repositories under this root, their source trees.</summary>
    public static string RepoRoot = "D:\\Dev\\AMQL";

    /// <summary>Compiles a method wrapped for standing alone; empty when it compiles.</summary>
    public static IReadOnlyList<Microsoft.CodeAnalysis.Diagnostic> Diagnose(string method) =>
        DotNetOracle.Diagnose(Wrap(method));

    private static string Wrap(string method) => Usings + "public static class Wrap\n{\n" + string.Join("\n", method.TrimEnd().Split('\n').Select(l => "    " + l)) + "\n}\n";

    /// <summary>Methods under the repositories' source trees that compile on their own, in file
    /// order. Candidates are compiled forty at a time in one wrapper — a full compile against the
    /// runtime's assemblies is the cost, and one compile settles forty — and a method is kept when
    /// no error lands on its lines.</summary>
    public static IReadOnlyList<string> FindMethods(int wanted, int maxPerFile = 2)
    {
        var found = new List<string>();
        var pending = new List<(string Rebuilt, string Source, int Id, int Lines)>();
        int examined = 0, limit = Math.Max(600, wanted * 40);
        var files = Directory.EnumerateFiles(RepoRoot, "*.cs", SearchOption.AllDirectories)
            .Where(f => !ContainsDir(f, "obj") && !ContainsDir(f, "bin") && !ContainsDir(f, "tests") && !ContainsDir(f, ".qwen"))
            .OrderBy(f => f, StringComparer.Ordinal);
        void Flush()
        {
            if (pending.Count == 0) return;
            string text = Usings + "public static class Wrap\n{\n" + string.Join("\n", pending.Select(p => p.Rebuilt)) + "\n}\n";
            var errors = DotNetOracle.Diagnose(text);
            var lines = text.Split('\n');
            // A candidate's signature line carries its unique prefix; an error anywhere on its
            // lines means it does not stand alone (it uses a type or member of its project).
            foreach (var p in pending)
            {
                int start = Array.FindIndex(lines, l => l.Contains("__M_" + p.Id + "_"));
                if (start < 0) continue;
                int end = start + p.Lines - 1;
                bool clean = !errors.Any(e => e.Location.GetLineSpan().StartLinePosition.Line >= start && e.Location.GetLineSpan().StartLinePosition.Line <= end);
                if (clean) found.Add(p.Source);
            }
            pending.Clear();
        }
        foreach (string file in files)
        {
            if (found.Count >= wanted || examined >= limit) break;
            string text;
            try { text = File.ReadAllText(file); } catch { continue; }
            var tree = Microsoft.CodeAnalysis.CSharp.CSharpSyntaxTree.ParseText(text);
            int taken = 0;
            foreach (var m in tree.GetRoot().DescendantNodes().OfType<MethodDeclarationSyntax>())
            {
                if (found.Count >= wanted || examined >= limit || taken >= maxPerFile) break;
                if (m.Body is null || m.Modifiers.Any(k => k.IsKind(SyntaxKind.AbstractKeyword) || k.IsKind(SyntaxKind.ExternKeyword) || k.IsKind(SyntaxKind.PartialKeyword))) continue;
                // Public and static, with the spaces a signature needs (a bare token has no trivia).
                var rebuilt = m.WithModifiers(TokenList(SyntaxFactory.Token(SyntaxKind.PublicKeyword).WithTrailingTrivia(SyntaxFactory.Space), SyntaxFactory.Token(SyntaxKind.StaticKeyword).WithTrailingTrivia(SyntaxFactory.Space)))
                    .WithAttributeLists(SyntaxFactory.List<AttributeListSyntax>())
                    .ToFullString().Trim();
                if (rebuilt.Contains("Wrap") || rebuilt.Contains("__M_") || rebuilt.Contains("publicstatic")) continue;
                int id = examined++;
                var prefixed = NamePrefix.Replace(rebuilt, $"$1__M_{id}_$2(", 1);
                if (prefixed == rebuilt) continue;
                pending.Add((prefixed, rebuilt, id, rebuilt.Split('\n').Length));
                taken++;
                if (pending.Count >= 40) Flush();
            }
        }
        Flush();
        return found;
    }

    private static readonly System.Text.RegularExpressions.Regex NamePrefix = new(@"(\b(?:public|private|protected|internal)?\s*static\s+[\w<>\[\],\s\?]+\s+)(\w+)\s*\(");

    private static SyntaxTokenList TokenList(params SyntaxToken[] tokens) => SyntaxFactory.TokenList(tokens);

    private static bool ContainsDir(string path, string dir) => path.Split(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar).Any(p => p.Equals(dir, StringComparison.OrdinalIgnoreCase));

    /// <summary>One mutated case from a clean method, or null when no mutation applies cleanly.</summary>
    public static Case? Draft(Random r, string method)
    {
        var root = Microsoft.CodeAnalysis.CSharp.CSharpSyntaxTree.ParseText(method).GetRoot();
        // Uses of lowercase names (not declarations, not parameters): a name read.
        var uses = root.DescendantNodes().OfType<Microsoft.CodeAnalysis.CSharp.Syntax.IdentifierNameSyntax>()
            .Where(i => i.Parent is not (Microsoft.CodeAnalysis.CSharp.Syntax.MethodDeclarationSyntax or Microsoft.CodeAnalysis.CSharp.Syntax.VariableDeclaratorSyntax
                or Microsoft.CodeAnalysis.CSharp.Syntax.ParameterSyntax or Microsoft.CodeAnalysis.CSharp.Syntax.TypeDeclarationSyntax) && i.Identifier.ValueText.Length > 0 && char.IsLower(i.Identifier.ValueText[0]))
            .ToList();
        var semicolons = root.DescendantTokens().Where(t => t.IsKind(Microsoft.CodeAnalysis.CSharp.SyntaxKind.SemicolonToken)
            && t.Parent is Microsoft.CodeAnalysis.CSharp.Syntax.StatementSyntax).ToList();
        var initialisers = root.DescendantNodes().OfType<Microsoft.CodeAnalysis.CSharp.Syntax.EqualsValueClauseSyntax>()
            .Where(e => e.Parent is Microsoft.CodeAnalysis.CSharp.Syntax.VariableDeclaratorSyntax).ToList();
        var calls = root.DescendantNodes().OfType<Microsoft.CodeAnalysis.CSharp.Syntax.InvocationExpressionSyntax>()
            .Where(c => c.ArgumentList.Arguments.Count is > 0 and < 4).ToList();

        int kind = r.Next(4);
        string mutated, diagnostic, fix;
        switch (kind)
        {
            case 0 when uses.Count > 0:
            {
                var pick = uses[r.Next(uses.Count)];
                string name = pick.Identifier.ValueText;
                mutated = Cut(method, pick.SpanStart, pick.Span.Length, name + "2");
                diagnostic = "CS0103";
                fix = $"`{name}2` does not exist in this scope: the method has `{name}`; use that name, or declare the one meant.";
                break;
            }
            case 1 when semicolons.Count > 0:
            {
                var pick = semicolons[r.Next(semicolons.Count)];
                mutated = Cut(method, pick.SpanStart, pick.Span.Length, "");
                diagnostic = "CS1002";
                fix = "A statement is missing its `;`, so the next statement is read as part of this one. Put the semicolon back.";
                break;
            }
            case 2 when initialisers.Count > 0:
            {
                var pick = initialisers[r.Next(initialisers.Count)];
                var declarator = (Microsoft.CodeAnalysis.CSharp.Syntax.VariableDeclaratorSyntax)pick.Parent!;
                mutated = Cut(method, pick.SpanStart, pick.Span.Length, "");
                diagnostic = "CS0165";
                fix = $"`{declarator.Identifier.ValueText}` is read before it has a value: give it one where it is declared (or on every path before the first read).";
                break;
            }
            case 3 when calls.Count > 0:
            {
                var pick = calls[r.Next(calls.Count)];
                mutated = Cut(method, pick.ArgumentList.SpanStart, pick.ArgumentList.Span.Length, pick.ArgumentList.AddArguments(
                    Microsoft.CodeAnalysis.CSharp.SyntaxFactory.Argument(Microsoft.CodeAnalysis.CSharp.SyntaxFactory.LiteralExpression(Microsoft.CodeAnalysis.CSharp.SyntaxKind.NumericLiteralExpression,
                        Microsoft.CodeAnalysis.CSharp.SyntaxFactory.Literal(0)))).ToFullString());
                diagnostic = "CS7036";
                fix = "More arguments than the method takes: remove the extra one, or name the overload meant.";
                break;
            }
            default:
                return null;
        }
        var errors = Diagnose(mutated);
        if (errors.Count == 0 || errors[0].Id != diagnostic) return null;
        string originalLine = LineOf(method, root, kind switch { 0 => mutated, _ => mutated });
        string prompt = Header + "```csharp\n" + mutated.TrimEnd() + "\n```\n\n" + OracleCase.Instruction;
        return new Case(prompt, diagnostic, $"{diagnostic}: {fix} The line as it was: `{originalLine}`.");
    }

    private static string Cut(string source, int start, int length, string text) => source.Remove(start, length).Insert(start, text);

    /// <summary>The first line of the method that differs between the original and the mutated text.</summary>
    private static string LineOf(string original, Microsoft.CodeAnalysis.SyntaxNode root, string mutated)
    {
        var a = original.Split('\n');
        var b = mutated.Split('\n');
        for (int i = 0; i < a.Length && i < b.Length; i++)
        {
            if (a[i] != b[i]) return a[i].Trim();
        }
        return a.FirstOrDefault()?.Trim() ?? "";
    }
}
