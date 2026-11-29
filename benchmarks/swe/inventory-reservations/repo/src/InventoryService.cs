namespace Inventory;

public sealed class InventoryService
{
    private readonly List<Warehouse> _warehouses = new();
    private readonly Dictionary<int, Reservation> _reservations = new();
    private int _nextId = 1;

    public void AddWarehouse(Warehouse warehouse) => _warehouses.Add(warehouse);

    public int Available(string sku) => _warehouses.Sum(w => w.OnHand(sku));

    public Reservation Get(int id) => _reservations[id];

    /// <summary>Reserves stock of a SKU, taking from warehouses in priority order.</summary>
    public Reservation Reserve(string sku, int quantity)
    {
        if (quantity <= 0) throw new ArgumentOutOfRangeException(nameof(quantity));
        var warehouse = _warehouses.OrderBy(w => w.Priority).FirstOrDefault(w => w.OnHand(sku) > 0)
            ?? throw new InsufficientStockException(sku, quantity, 0);
        warehouse.Take(sku, quantity);
        var reservation = new Reservation(_nextId++, sku, [new Allocation(warehouse, quantity)]);
        _reservations[reservation.Id] = reservation;
        return reservation;
    }

    /// <summary>Puts a reservation's stock back where it came from.</summary>
    public void Release(int reservationId)
    {
        var reservation = _reservations[reservationId];
        foreach (var allocation in reservation.Allocations)
        {
            allocation.Warehouse.Return(reservation.Sku, allocation.Quantity);
        }
        reservation.Released = true;
    }
}
