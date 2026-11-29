namespace Banking;

public sealed record LedgerEntry(string From, string To, Money Amount);

public sealed class Ledger
{
    private readonly Dictionary<string, Account> _accounts = new();
    private readonly List<LedgerEntry> _history = new();

    public IReadOnlyList<LedgerEntry> History => _history;

    public Account Open(string id, string currency)
    {
        var account = new Account(id, currency);
        _accounts.Add(id, account);
        return account;
    }

    public Account this[string id] => _accounts[id];

    public void Transfer(string from, string to, Money amount)
    {
        _history.Add(new LedgerEntry(from, to, amount));
        _accounts[to].Deposit(amount);
        _accounts[from].Withdraw(amount);
    }
}
