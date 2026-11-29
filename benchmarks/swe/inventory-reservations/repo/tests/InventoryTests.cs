using Xunit;

namespace Inventory.Tests;

public class InventoryTests
{
    private static (InventoryService Service, Warehouse North, Warehouse South) Setup()
    {
        var service = new InventoryService();
        var north = new Warehouse("north", priority: 1);
        var south = new Warehouse("south", priority: 2);
        service.AddWarehouse(south);
        service.AddWarehouse(north);
        return (service, north, south);
    }

    [Fact]
    public void ReservesFromOneWarehouse()
    {
        var (service, north, _) = Setup();
        north.Receive("bolt", 10);
        var r = service.Reserve("bolt", 4);
        Assert.Equal(4, r.Quantity);
        Assert.Equal(6, north.OnHand("bolt"));
    }

    [Fact]
    public void PrefersLowerPriority()
    {
        var (service, north, south) = Setup();
        north.Receive("nut", 5);
        south.Receive("nut", 5);
        service.Reserve("nut", 3);
        Assert.Equal(2, north.OnHand("nut"));
        Assert.Equal(5, south.OnHand("nut"));
    }

    [Fact]
    public void ReleaseReturnsStock()
    {
        var (service, north, _) = Setup();
        north.Receive("bolt", 10);
        var r = service.Reserve("bolt", 4);
        service.Release(r.Id);
        Assert.Equal(10, north.OnHand("bolt"));
        Assert.True(service.Get(r.Id).Released);
    }

    [Fact]
    public void ReceiveRejectsNonPositive() => Assert.Throws<ArgumentOutOfRangeException>(() => new Warehouse("w", 1).Receive("x", 0));

    [Fact]
    public void PlacesOrder()
    {
        var (service, north, _) = Setup();
        north.Receive("bolt", 10);
        var orders = new OrderService(service);
        var order = orders.Place(new OrderLine("bolt", 2), new OrderLine("bolt", 3));
        Assert.Equal(OrderStatus.Placed, order.Status);
        Assert.Equal(2, order.ReservationIds.Count);
        Assert.Equal(5, north.OnHand("bolt"));
    }
}
