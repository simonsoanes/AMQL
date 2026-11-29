using Xunit;

namespace Banking.Tests;

public class LedgerIssueTests
{
    private static Money Gbp(decimal amount) => new(amount, "GBP");

    private static Ledger TwoAccounts(decimal a, decimal b = 0)
    {
        var ledger = new Ledger();
        var first = ledger.Open("a", "GBP");
        if (a > 0) first.Deposit(Gbp(a));
        var second = ledger.Open("b", "GBP");
        if (b > 0) second.Deposit(Gbp(b));
        return ledger;
    }

    [Fact]
    public void FailedTransferChangesNothing()
    {
        var ledger = TwoAccounts(2);
        Assert.Throws<InsufficientFundsException>(() => ledger.Transfer("a", "b", Gbp(5)));
        Assert.Equal(Gbp(2), ledger["a"].Balance);
        Assert.Equal(Gbp(0), ledger["b"].Balance);
        Assert.Empty(ledger.History);
    }

    [Fact]
    public void CurrencyMismatchChangesNothing()
    {
        var ledger = TwoAccounts(10);
        ledger.Open("e", "EUR");
        Assert.Throws<InvalidOperationException>(() => ledger.Transfer("a", "e", Gbp(1)));
        Assert.Throws<InvalidOperationException>(() => ledger.Transfer("a", "b", new Money(1, "EUR")));
        Assert.Equal(Gbp(10), ledger["a"].Balance);
        Assert.Empty(ledger.History);
    }

    [Fact]
    public void AllocateAddsUp() =>
        Assert.Equal([0.02m, 0.02m, 0.01m], Gbp(0.05m).Allocate(1, 1, 1).Select(m => m.Amount).ToList());

    [Fact]
    public void AllocateByRatio()
    {
        Assert.Equal([0.30m, 0.70m], Gbp(1m).Allocate(3, 7).Select(m => m.Amount).ToList());
        Assert.Equal([33.34m, 33.33m, 33.33m], Gbp(100m).Allocate(1, 1, 1).Select(m => m.Amount).ToList());
        Assert.Equal([0m, 1m], Gbp(1m).Allocate(0, 1).Select(m => m.Amount).ToList());
    }

    [Fact]
    public void AllocateRejectsBadRatios()
    {
        Assert.Throws<ArgumentException>(() => Gbp(1).Allocate(0, 0));
        Assert.Throws<ArgumentException>(() => Gbp(1).Allocate(2, -1));
    }

    [Fact]
    public void SplitMovesShares()
    {
        var ledger = TwoAccounts(10);
        ledger.Open("c", "GBP");
        ledger.Split("a", Gbp(1), ("b", 1), ("c", 2));
        Assert.Equal(Gbp(9), ledger["a"].Balance);
        Assert.Equal(Gbp(0.34m), ledger["b"].Balance);
        Assert.Equal(Gbp(0.66m), ledger["c"].Balance);
        Assert.Equal(2, ledger.History.Count);
    }

    [Fact]
    public void SplitIsAllOrNothing()
    {
        var ledger = TwoAccounts(1);
        ledger.Open("c", "GBP");
        Assert.Throws<InsufficientFundsException>(() => ledger.Split("a", Gbp(5), ("b", 1), ("c", 1)));
        Assert.Equal(Gbp(1), ledger["a"].Balance);
        Assert.Equal(Gbp(0), ledger["b"].Balance);
        Assert.Equal(Gbp(0), ledger["c"].Balance);
        Assert.Empty(ledger.History);
    }
}
