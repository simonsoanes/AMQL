namespace Expressions;

public abstract record Node;

public sealed record Number(double Value) : Node;

public sealed record Variable(string Name) : Node;

public sealed record Binary(char Op, Node Left, Node Right) : Node;

public sealed record Call(string Function, IReadOnlyList<Node> Arguments) : Node;
