using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using static Microsoft.CodeAnalysis.CSharp.SyntaxFactory;

namespace Amql.Bench.Sandbox;

/// <summary>
/// Puts a call to the step budget at the top of every loop body and every
/// method, accessor, local function and lambda, so that an endless loop, an
/// unbounded recursion or a runaway allocation in the workspace's code throws
/// instead of hanging or crashing the benchmark. Expression bodies become
/// block bodies. Nothing is inserted on a new line, so line numbers in errors
/// and stack traces still match the files the model sees.
/// </summary>
internal sealed class BudgetRewriter : CSharpSyntaxRewriter
{
    private static readonly StatementSyntax Tick =
        ParseStatement("global::BenchRuntime.Budget.Tick();").WithoutTrivia();

    private readonly SemanticModel _model;

    public BudgetRewriter(SemanticModel model)
    {
        _model = model;
    }

    public static SyntaxTree Rewrite(SyntaxTree tree, SemanticModel model)
    {
        var root = new BudgetRewriter(model).Visit(tree.GetRoot());
        return CSharpSyntaxTree.Create((CSharpSyntaxNode)root, (CSharpParseOptions)tree.Options, tree.FilePath, System.Text.Encoding.UTF8);
    }

    private static BlockSyntax Guard(BlockSyntax block) =>
        block.WithStatements(block.Statements.Insert(0, Tick));

    private static StatementSyntax GuardBody(StatementSyntax body) => body switch
    {
        BlockSyntax block => Guard(block),
        _ => Block(Tick, body).WithTriviaFrom(body),
    };

    /// <summary>An expression body as statements: return it, throw it, or run it.</summary>
    private static BlockSyntax FromExpression(ExpressionSyntax expression, bool returnsValue)
    {
        StatementSyntax statement = expression switch
        {
            ThrowExpressionSyntax thrown => ThrowStatement(thrown.Expression),
            _ when returnsValue => ReturnStatement(expression),
            _ => ExpressionStatement(expression),
        };
        return Block(Tick, statement);
    }

    private bool ReturnsValue(SyntaxNode declaration)
    {
        var symbol = declaration is LambdaExpressionSyntax or AnonymousMethodExpressionSyntax
            ? _model.GetSymbolInfo(declaration).Symbol
            : _model.GetDeclaredSymbol(declaration);
        return symbol switch
        {
            IMethodSymbol m => !m.ReturnsVoid,
            IPropertySymbol => true,
            _ => true,
        };
    }

    // Loops.
    public override SyntaxNode? VisitWhileStatement(WhileStatementSyntax node)
    {
        var visited = (WhileStatementSyntax)base.VisitWhileStatement(node)!;
        return visited.WithStatement(GuardBody(visited.Statement));
    }

    public override SyntaxNode? VisitDoStatement(DoStatementSyntax node)
    {
        var visited = (DoStatementSyntax)base.VisitDoStatement(node)!;
        return visited.WithStatement(GuardBody(visited.Statement));
    }

    public override SyntaxNode? VisitForStatement(ForStatementSyntax node)
    {
        var visited = (ForStatementSyntax)base.VisitForStatement(node)!;
        return visited.WithStatement(GuardBody(visited.Statement));
    }

    public override SyntaxNode? VisitForEachStatement(ForEachStatementSyntax node)
    {
        var visited = (ForEachStatementSyntax)base.VisitForEachStatement(node)!;
        return visited.WithStatement(GuardBody(visited.Statement));
    }

    public override SyntaxNode? VisitForEachVariableStatement(ForEachVariableStatementSyntax node)
    {
        var visited = (ForEachVariableStatementSyntax)base.VisitForEachVariableStatement(node)!;
        return visited.WithStatement(GuardBody(visited.Statement));
    }

    // Members.
    public override SyntaxNode? VisitMethodDeclaration(MethodDeclarationSyntax node)
    {
        bool returns = node.ExpressionBody is not null && ReturnsValue(node);
        var visited = (MethodDeclarationSyntax)base.VisitMethodDeclaration(node)!;
        if (visited.Body is { } body)
        {
            return visited.WithBody(Guard(body));
        }
        if (visited.ExpressionBody is { } arrow)
        {
            return visited.WithExpressionBody(null).WithSemicolonToken(default)
                .WithBody(FromExpression(arrow.Expression, returns).WithTrailingTrivia(visited.SemicolonToken.TrailingTrivia));
        }
        return visited;
    }

    public override SyntaxNode? VisitLocalFunctionStatement(LocalFunctionStatementSyntax node)
    {
        bool returns = node.ExpressionBody is not null && ReturnsValue(node);
        var visited = (LocalFunctionStatementSyntax)base.VisitLocalFunctionStatement(node)!;
        if (visited.Body is { } body)
        {
            return visited.WithBody(Guard(body));
        }
        if (visited.ExpressionBody is { } arrow)
        {
            return visited.WithExpressionBody(null).WithSemicolonToken(default)
                .WithBody(FromExpression(arrow.Expression, returns).WithTrailingTrivia(visited.SemicolonToken.TrailingTrivia));
        }
        return visited;
    }

    public override SyntaxNode? VisitConstructorDeclaration(ConstructorDeclarationSyntax node)
    {
        var visited = (ConstructorDeclarationSyntax)base.VisitConstructorDeclaration(node)!;
        if (visited.Body is { } body)
        {
            return visited.WithBody(Guard(body));
        }
        if (visited.ExpressionBody is { } arrow)
        {
            return visited.WithExpressionBody(null).WithSemicolonToken(default)
                .WithBody(FromExpression(arrow.Expression, false).WithTrailingTrivia(visited.SemicolonToken.TrailingTrivia));
        }
        return visited;
    }

    public override SyntaxNode? VisitOperatorDeclaration(OperatorDeclarationSyntax node)
    {
        var visited = (OperatorDeclarationSyntax)base.VisitOperatorDeclaration(node)!;
        if (visited.Body is { } body)
        {
            return visited.WithBody(Guard(body));
        }
        if (visited.ExpressionBody is { } arrow)
        {
            return visited.WithExpressionBody(null).WithSemicolonToken(default)
                .WithBody(FromExpression(arrow.Expression, true).WithTrailingTrivia(visited.SemicolonToken.TrailingTrivia));
        }
        return visited;
    }

    public override SyntaxNode? VisitConversionOperatorDeclaration(ConversionOperatorDeclarationSyntax node)
    {
        var visited = (ConversionOperatorDeclarationSyntax)base.VisitConversionOperatorDeclaration(node)!;
        if (visited.Body is { } body)
        {
            return visited.WithBody(Guard(body));
        }
        if (visited.ExpressionBody is { } arrow)
        {
            return visited.WithExpressionBody(null).WithSemicolonToken(default)
                .WithBody(FromExpression(arrow.Expression, true).WithTrailingTrivia(visited.SemicolonToken.TrailingTrivia));
        }
        return visited;
    }

    public override SyntaxNode? VisitPropertyDeclaration(PropertyDeclarationSyntax node)
    {
        var visited = (PropertyDeclarationSyntax)base.VisitPropertyDeclaration(node)!;
        if (visited.ExpressionBody is { } arrow)
        {
            var getter = AccessorDeclaration(SyntaxKind.GetAccessorDeclaration, FromExpression(arrow.Expression, true));
            return visited.WithExpressionBody(null).WithSemicolonToken(default)
                .WithAccessorList(AccessorList(SingletonList(getter)).WithTrailingTrivia(visited.SemicolonToken.TrailingTrivia));
        }
        return visited;
    }

    public override SyntaxNode? VisitIndexerDeclaration(IndexerDeclarationSyntax node)
    {
        var visited = (IndexerDeclarationSyntax)base.VisitIndexerDeclaration(node)!;
        if (visited.ExpressionBody is { } arrow)
        {
            var getter = AccessorDeclaration(SyntaxKind.GetAccessorDeclaration, FromExpression(arrow.Expression, true));
            return visited.WithExpressionBody(null).WithSemicolonToken(default)
                .WithAccessorList(AccessorList(SingletonList(getter)).WithTrailingTrivia(visited.SemicolonToken.TrailingTrivia));
        }
        return visited;
    }

    public override SyntaxNode? VisitAccessorDeclaration(AccessorDeclarationSyntax node)
    {
        bool returns = node.IsKind(SyntaxKind.GetAccessorDeclaration);
        var visited = (AccessorDeclarationSyntax)base.VisitAccessorDeclaration(node)!;
        if (visited.Body is { } body)
        {
            return visited.WithBody(Guard(body));
        }
        if (visited.ExpressionBody is { } arrow)
        {
            return visited.WithExpressionBody(null).WithSemicolonToken(default)
                .WithBody(FromExpression(arrow.Expression, returns).WithTrailingTrivia(visited.SemicolonToken.TrailingTrivia));
        }
        return visited;
    }

    // Lambdas and anonymous methods.
    public override SyntaxNode? VisitParenthesizedLambdaExpression(ParenthesizedLambdaExpressionSyntax node)
    {
        bool returns = node.ExpressionBody is not null && ReturnsValue(node);
        var visited = (ParenthesizedLambdaExpressionSyntax)base.VisitParenthesizedLambdaExpression(node)!;
        return visited.Block is { } block
            ? visited.WithBlock(Guard(block))
            : visited.ExpressionBody is { } e ? visited.WithExpressionBody(null).WithBlock(FromExpression(e, returns)) : visited;
    }

    public override SyntaxNode? VisitSimpleLambdaExpression(SimpleLambdaExpressionSyntax node)
    {
        bool returns = node.ExpressionBody is not null && ReturnsValue(node);
        var visited = (SimpleLambdaExpressionSyntax)base.VisitSimpleLambdaExpression(node)!;
        return visited.Block is { } block
            ? visited.WithBlock(Guard(block))
            : visited.ExpressionBody is { } e ? visited.WithExpressionBody(null).WithBlock(FromExpression(e, returns)) : visited;
    }

    public override SyntaxNode? VisitAnonymousMethodExpression(AnonymousMethodExpressionSyntax node)
    {
        var visited = (AnonymousMethodExpressionSyntax)base.VisitAnonymousMethodExpression(node)!;
        return visited.WithBlock(Guard(visited.Block));
    }
}
