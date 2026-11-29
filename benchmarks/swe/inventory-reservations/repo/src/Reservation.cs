namespace Inventory;

public sealed record Allocation(Warehouse Warehouse, int Quantity);

public sealed class Reservation
{
    internal Reservation(int id, string sku, IReadOnlyList<Allocation> allocations)
    {
        Id = id;
        Sku = sku;
        Allocations = allocations;
    }

    public int Id { get; }
    public string Sku { get; }
    public IReadOnlyList<Allocation> Allocations { get; }
    public int Quantity => Allocations.Sum(a => a.Quantity);
    public bool Released { get; internal set; }
}

public sealed class InsufficientStockException : Exception
{
    public InsufficientStockException(string sku, int requested, int available)
        : base($"Cannot reserve {requested} of {sku}: only {available} available")
    {
        Sku = sku;
        Requested = requested;
        Available = available;
    }

    public string Sku { get; }
    public int Requested { get; }
    public int Available { get; }
}
