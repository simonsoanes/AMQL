namespace Inventory;

public enum OrderStatus { Placed, Cancelled }

public sealed record OrderLine(string Sku, int Quantity);

public sealed class Order
{
    internal Order(int id, IReadOnlyList<OrderLine> lines)
    {
        Id = id;
        Lines = lines;
    }

    public int Id { get; }
    public IReadOnlyList<OrderLine> Lines { get; }
    public List<int> ReservationIds { get; } = new();
    public OrderStatus Status { get; internal set; }
}

public sealed class OrderService
{
    private readonly InventoryService _inventory;
    private int _nextId = 1;

    public OrderService(InventoryService inventory)
    {
        _inventory = inventory;
    }

    /// <summary>Places an order, reserving stock for every line.</summary>
    public Order Place(params OrderLine[] lines)
    {
        var order = new Order(_nextId++, lines);
        try
        {
            foreach (var line in lines)
            {
                order.ReservationIds.Add(_inventory.Reserve(line.Sku, line.Quantity).Id);
            }
        }
        catch
        {
            foreach (int id in order.ReservationIds) _inventory.Release(id);
            throw;
        }
        order.Status = OrderStatus.Placed;
        return order;
    }

    public void Cancel(Order order)
    {
        foreach (int id in order.ReservationIds) _inventory.Release(id);
        order.Status = OrderStatus.Cancelled;
    }
}
