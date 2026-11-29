namespace Inventory;

public sealed class Warehouse
{
    private readonly Dictionary<string, int> _stock = new();

    public Warehouse(string name, int priority)
    {
        Name = name;
        Priority = priority;
    }

    public string Name { get; }

    /// <summary>Warehouses with a lower priority number are used first.</summary>
    public int Priority { get; }

    public int OnHand(string sku) => _stock.GetValueOrDefault(sku);

    public void Receive(string sku, int quantity)
    {
        if (quantity <= 0) throw new ArgumentOutOfRangeException(nameof(quantity));
        _stock[sku] = OnHand(sku) + quantity;
    }

    internal void Take(string sku, int quantity)
    {
        if (OnHand(sku) < quantity) throw new InvalidOperationException($"{Name} has only {OnHand(sku)} of {sku}");
        _stock[sku] = OnHand(sku) - quantity;
    }

    internal void Return(string sku, int quantity) => _stock[sku] = OnHand(sku) + quantity;
}
