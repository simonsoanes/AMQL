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
        int available = Available(sku);
        if (available < quantity) throw new InsufficientStockException(sku, quantity, available);
        var allocations = new List<Allocation>();
        int left = quantity;
        foreach (var warehouse in _warehouses.OrderBy(w => w.Priority))
        {
            int take = Math.Min(left, warehouse.OnHand(sku));
            if (take == 0) continue;
            warehouse.Take(sku, take);
            allocations.Add(new Allocation(warehouse, take));
            left -= take;
            if (left == 0) break;
        }
        var reservation = new Reservation(_nextId++, sku, allocations);
        _reservations[reservation.Id] = reservation;
        return reservation;
    }

    /// <summary>Puts a reservation's stock back where it came from; a second release does nothing.</summary>
    public void Release(int reservationId)
    {
        var reservation = _reservations[reservationId];
        if (reservation.Released) return;
        foreach (var allocation in reservation.Allocations)
        {
            allocation.Warehouse.Return(reservation.Sku, allocation.Quantity);
        }
        reservation.Released = true;
    }
}
