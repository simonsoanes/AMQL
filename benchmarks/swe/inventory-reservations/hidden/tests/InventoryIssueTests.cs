using Xunit;

namespace Inventory.Tests;

public class InventoryIssueTests
{
    private static (InventoryService Service, Warehouse North, Warehouse South, Warehouse East) Setup()
    {
        var service = new InventoryService();
        var north = new Warehouse("north", priority: 1);
        var south = new Warehouse("south", priority: 2);
        var east = new Warehouse("east", priority: 3);
        service.AddWarehouse(east);
        service.AddWarehouse(south);
        service.AddWarehouse(north);
        return (service, north, south, east);
    }

    [Fact]
    public void SplitsAcrossWarehouses()
    {
        var (service, north, south, east) = Setup();
        north.Receive("bolt", 3);
        east.Receive("bolt", 10);
        south.Receive("bolt", 4);
        var r = service.Reserve("bolt", 9);
        Assert.Equal(9, r.Quantity);
        Assert.Equal(["north", "south", "east"], r.Allocations.Select(a => a.Warehouse.Name).ToList());
        Assert.Equal([3, 4, 2], r.Allocations.Select(a => a.Quantity).ToList());
        Assert.Equal(0, north.OnHand("bolt"));
        Assert.Equal(8, east.OnHand("bolt"));
    }

    [Fact]
    public void ShortageTakesNothing()
    {
        var (service, north, south, _) = Setup();
        north.Receive("bolt", 3);
        south.Receive("bolt", 4);
        var e = Assert.Throws<InsufficientStockException>(() => service.Reserve("bolt", 8));
        Assert.Equal(8, e.Requested);
        Assert.Equal(7, e.Available);
        Assert.Equal(3, north.OnHand("bolt"));
        Assert.Equal(4, south.OnHand("bolt"));
    }

    [Fact]
    public void SplitReleaseReturnsToEach()
    {
        var (service, north, south, _) = Setup();
        north.Receive("bolt", 2);
        south.Receive("bolt", 2);
        var r = service.Reserve("bolt", 3);
        service.Release(r.Id);
        Assert.Equal(2, north.OnHand("bolt"));
        Assert.Equal(2, south.OnHand("bolt"));
    }

    [Fact]
    public void DoubleReleaseIsNoOp()
    {
        var (service, north, _, _) = Setup();
        north.Receive("bolt", 5);
        var r = service.Reserve("bolt", 5);
        service.Release(r.Id);
        service.Release(r.Id);
        Assert.Equal(5, north.OnHand("bolt"));
    }

    [Fact]
    public void CancelReleases()
    {
        var (service, north, _, _) = Setup();
        north.Receive("bolt", 5);
        var orders = new OrderService(service);
        var order = orders.Place(new OrderLine("bolt", 2), new OrderLine("bolt", 1));
        orders.Cancel(order);
        Assert.Equal(OrderStatus.Cancelled, order.Status);
        Assert.Equal(5, north.OnHand("bolt"));
        Assert.All(order.ReservationIds, id => Assert.True(service.Get(id).Released));
    }

    [Fact]
    public void FailedPlaceRollsBack()
    {
        var (service, north, _, _) = Setup();
        north.Receive("bolt", 5);
        north.Receive("nut", 1);
        var orders = new OrderService(service);
        Assert.Throws<InsufficientStockException>(() => orders.Place(new OrderLine("bolt", 4), new OrderLine("nut", 2)));
        Assert.Equal(5, north.OnHand("bolt"));
        Assert.Equal(1, north.OnHand("nut"));
    }
}
