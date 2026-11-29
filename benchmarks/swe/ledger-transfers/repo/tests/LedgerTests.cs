using Xunit;

namespace Banking.Tests;

public class LedgerTests
{
    private static Money Gbp(decimal amount) => new(amount, "GBP");

    [Fact]
    public void DepositAndWithdraw()
    {
        var account = new Account("a", "GBP");
        account.Deposit(Gbp(10));
        account.Withdraw(Gbp(4));
        Assert.Equal(Gbp(6), account.Balance);
        Assert.Throws<InsufficientFundsException>(() => account.Withdraw(Gbp(7)));
    }

    [Fact]
    public void TransferMovesMoney()
    {
        var ledger = new Ledger();
        ledger.Open("a", "GBP").Deposit(Gbp(10));
        ledger.Open("b", "GBP");
        ledger.Transfer("a", "b", Gbp(3));
        Assert.Equal(Gbp(7), ledger["a"].Balance);
        Assert.Equal(Gbp(3), ledger["b"].Balance);
        Assert.Single(ledger.History);
    }

    [Fact]
    public void AddsSameCurrency() => Assert.Equal(Gbp(3), Gbp(1) + Gbp(2));

    [Fact]
    public void RefusesMixedCurrency() => Assert.Throws<InvalidOperationException>(() => Gbp(1) + new Money(1, "EUR"));

    [Fact]
    public void AllocatesEvenly() => Assert.Equal([Gbp(5), Gbp(5)], Gbp(10).Allocate(1, 1));
}
