using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Amql.Bench.Sandbox;

/// <summary>
/// What code in a benchmark workspace may use. The model's code runs in this
/// process, so it is held to pure computation: the core types, collections,
/// LINQ, text, regular expressions, globalisation and numerics. Nothing that
/// reaches files, processes, the network, threads, reflection, native code or
/// the environment compiles, and neither do the language features that step
/// around the step budget (goto, unsafe code, stackalloc, finalisers).
/// </summary>
public static class ApiPolicy
{
    private static readonly HashSet<string> AllowedNamespaces = new(StringComparer.Ordinal)
    {
        "System",
        "System.Collections",
        "System.Collections.Generic",
        "System.Collections.ObjectModel",
        "System.Linq",
        "System.Text",
        "System.Text.RegularExpressions",
        "System.Globalization",
        "System.Numerics",
    };

    /// <summary>Types in an allowed namespace that are still off limits.</summary>
    private static readonly HashSet<string> DeniedTypes = new(StringComparer.Ordinal)
    {
        "System.Environment", "System.AppDomain", "System.AppContext", "System.Activator", "System.GC",
        "System.TypedReference", "System.ArgIterator", "System.RuntimeArgumentHandle", "System.RuntimeTypeHandle",
        "System.RuntimeMethodHandle", "System.RuntimeFieldHandle", "System.ModuleHandle", "System.Buffer",
        "System.LocalDataStoreSlot", "System.WeakReference", "System.WeakReference`1", "System.Text.EncodingProvider",
        "System.Text.CodePagesEncodingProvider", "System.TimeZoneInfo",
    };

    /// <summary>Types of which only some members may be used.</summary>
    private static readonly Dictionary<string, HashSet<string>> AllowedMembers = new(StringComparer.Ordinal)
    {
        ["System.Type"] = new(StringComparer.Ordinal) { "Name", "FullName", "Namespace", "ToString", "Equals", "GetHashCode", "op_Equality", "op_Inequality" },
        ["System.Console"] = new(StringComparer.Ordinal) { "Write", "WriteLine" },
        ["System.Delegate"] = new(StringComparer.Ordinal) { "Combine", "Remove", "Equals", "GetHashCode", "op_Equality", "op_Inequality", "Invoke" },
        ["System.MulticastDelegate"] = new(StringComparer.Ordinal) { "Equals", "GetHashCode", "op_Equality", "op_Inequality" },
    };

    public sealed record Violation(string Path, int Line, int Column, string Message)
    {
        public override string ToString() => $"{Path}({Line},{Column}): error BENCH001: {Message}";
    }

    /// <summary>Every use of something the sandbox does not allow, in the trees given.</summary>
    public static List<Violation> Check(CSharpCompilation compilation, IEnumerable<SyntaxTree> trees)
    {
        var found = new List<Violation>();
        var seen = new HashSet<(string, int, int, string)>();
        foreach (var tree in trees)
        {
            var model = compilation.GetSemanticModel(tree);
            foreach (var node in tree.GetRoot().DescendantNodesAndSelf())
            {
                string? syntaxProblem = SyntaxProblem(node);
                if (syntaxProblem is not null)
                {
                    Add(node, syntaxProblem);
                    continue;
                }
                if (node is not (ExpressionSyntax or TypeSyntax or AttributeSyntax or ConstructorInitializerSyntax))
                {
                    continue;
                }
                var info = model.GetSymbolInfo(node);
                foreach (var symbol in info.Symbol is null ? info.CandidateSymbols : [info.Symbol])
                {
                    if (Problem(symbol, compilation.Assembly) is { } problem)
                    {
                        Add(node, problem);
                    }
                }
                if (node is ExpressionSyntax)
                {
                    var type = model.GetTypeInfo(node);
                    foreach (var t in new[] { type.Type, type.ConvertedType })
                    {
                        if (t is not null && TypeProblem(t, compilation.Assembly) is { } problem)
                        {
                            Add(node, problem);
                        }
                    }
                }
            }
        }
        return found;

        void Add(SyntaxNode node, string message)
        {
            var span = node.GetLocation().GetLineSpan();
            var key = (span.Path, span.StartLinePosition.Line, span.StartLinePosition.Character, message);
            if (seen.Add(key))
            {
                found.Add(new Violation(span.Path, span.StartLinePosition.Line + 1, span.StartLinePosition.Character + 1, message));
            }
        }
    }

    private static string? SyntaxProblem(SyntaxNode node) => node switch
    {
        GotoStatementSyntax => "goto is not allowed in the benchmark sandbox",
        UnsafeStatementSyntax => "unsafe code is not allowed in the benchmark sandbox",
        FixedStatementSyntax => "fixed is not allowed in the benchmark sandbox",
        StackAllocArrayCreationExpressionSyntax or ImplicitStackAllocArrayCreationExpressionSyntax => "stackalloc is not allowed in the benchmark sandbox",
        PointerTypeSyntax or FunctionPointerTypeSyntax => "pointers are not allowed in the benchmark sandbox",
        DestructorDeclarationSyntax => "finalisers are not allowed in the benchmark sandbox",
        MemberDeclarationSyntax m when m.Modifiers.Any(SyntaxKind.UnsafeKeyword) => "unsafe code is not allowed in the benchmark sandbox",
        MemberDeclarationSyntax m when m.Modifiers.Any(SyntaxKind.ExternKeyword) => "extern members are not allowed in the benchmark sandbox",
        LocalFunctionStatementSyntax f when f.Modifiers.Any(SyntaxKind.UnsafeKeyword) || f.Modifiers.Any(SyntaxKind.ExternKeyword) => "unsafe code is not allowed in the benchmark sandbox",
        RefTypeExpressionSyntax or RefValueExpressionSyntax or MakeRefExpressionSyntax => "__makeref and friends are not allowed in the benchmark sandbox",
        _ => null,
    };

    private static string? Problem(ISymbol symbol, IAssemblySymbol own)
    {
        switch (symbol)
        {
            case INamespaceSymbol:
            case ILocalSymbol:
            case IParameterSymbol:
            case ILabelSymbol:
            case IRangeVariableSymbol:
            case IDiscardSymbol:
                return null;
            case ITypeSymbol type:
                return TypeProblem(type, own);
        }
        if (SymbolEqualityComparer.Default.Equals(symbol.ContainingAssembly, own))
        {
            return null;
        }
        var containing = symbol.ContainingType;
        if (containing is null)
        {
            return null;
        }
        if (TypeProblem(containing, own) is { } problem)
        {
            return problem;
        }
        string typeName = Name(containing.OriginalDefinition);
        if (AllowedMembers.TryGetValue(typeName, out var members) && !members.Contains(symbol.Name))
        {
            return $"{typeName}.{symbol.Name} is not allowed in the benchmark sandbox";
        }
        if (symbol is IMethodSymbol method)
        {
            foreach (var t in method.TypeArguments)
            {
                if (TypeProblem(t, own) is { } p)
                {
                    return p;
                }
            }
        }
        return null;
    }

    private static string? TypeProblem(ITypeSymbol type, IAssemblySymbol own)
    {
        switch (type)
        {
            case IArrayTypeSymbol array:
                return TypeProblem(array.ElementType, own);
            case IPointerTypeSymbol or IFunctionPointerTypeSymbol:
                return "pointers are not allowed in the benchmark sandbox";
            case IDynamicTypeSymbol:
                return "dynamic is not allowed in the benchmark sandbox";
            case ITypeParameterSymbol or IErrorTypeSymbol:
                return null;
        }
        if (type is not INamedTypeSymbol named)
        {
            return null;
        }
        if (named.IsTupleType)
        {
            foreach (var element in named.TupleElements)
            {
                if (TypeProblem(element.Type, own) is { } p)
                {
                    return p;
                }
            }
            return null;
        }
        foreach (var argument in named.TypeArguments)
        {
            if (TypeProblem(argument, own) is { } p)
            {
                return p;
            }
        }
        if (SymbolEqualityComparer.Default.Equals(named.ContainingAssembly, own))
        {
            return null;
        }
        // A nested type is judged by its outermost type's namespace.
        var outer = named;
        while (outer.ContainingType is not null)
        {
            outer = outer.ContainingType;
        }
        string ns = outer.ContainingNamespace?.ToDisplayString() ?? "";
        string name = Name(named.OriginalDefinition);
        if (!AllowedNamespaces.Contains(ns))
        {
            return $"{name} ({(ns.Length == 0 ? "global namespace" : ns)}) is not allowed in the benchmark sandbox: " +
                   "code here may use only System, collections, LINQ, text, regular expressions, globalisation and numerics";
        }
        if (DeniedTypes.Contains(Name(outer.OriginalDefinition)) || DeniedTypes.Contains(name))
        {
            return $"{name} is not allowed in the benchmark sandbox";
        }
        return null;
    }

    private static string Name(INamedTypeSymbol type) =>
        type.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat.WithGlobalNamespaceStyle(SymbolDisplayGlobalNamespaceStyle.Omitted)
            .WithGenericsOptions(SymbolDisplayGenericsOptions.None)) + (type.Arity > 0 ? $"`{type.Arity}" : "");
}
