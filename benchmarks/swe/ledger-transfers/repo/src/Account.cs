namespace Banking;

public sealed class InsufficientFundsException : Exception
{
    public InsufficientFundsException(string account, Money balance, Money requested)
        : base($"{account} has {balance}, cannot withdraw {requested}") { }
}

public sealed class Account
{
    public Account(string id, string currency)
    {
        Id = id;
        Balance = Money.Zero(currency);
    }

    public string Id { get; }
    public Money Balance { get; private set; }
    public string Currency => Balance.Currency;

    public void Deposit(Money amount)
    {
        if (amount.Amount <= 0) throw new ArgumentOutOfRangeException(nameof(amount), "Deposits must be positive");
        Balance += amount;
    }

    public void Withdraw(Money amount)
    {
        if (amount.Amount <= 0) throw new ArgumentOutOfRangeException(nameof(amount), "Withdrawals must be positive");
        if (Balance.Amount < amount.Amount) throw new InsufficientFundsException(Id, Balance, amount);
        Balance -= amount;
    }
}
