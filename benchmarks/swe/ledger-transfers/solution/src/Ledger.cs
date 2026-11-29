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

    public void Transfer(string from, string to, Money amount) => Move(from, [(to, amount)]);

    public void Split(string from, Money amount, params (string To, int Ratio)[] shares)
    {
        var parts = amount.Allocate(shares.Select(s => s.Ratio).ToArray());
        Move(from, shares.Select((s, i) => (s.To, parts[i])).ToList());
    }

    private void Move(string from, List<(string To, Money Amount)> moves)
    {
        var source = _accounts[from];
        var targets = moves.Select(m => (Account: _accounts[m.To], m.Amount)).ToList();
        foreach (var (account, amount) in targets)
        {
            if (amount.Currency != source.Currency || account.Currency != source.Currency)
            {
                throw new InvalidOperationException($"Cannot move {amount} from {source.Id} ({source.Currency}) to {account.Id} ({account.Currency})");
            }
        }
        var total = targets.Aggregate(Money.Zero(source.Currency), (sum, t) => sum + t.Amount);
        source.Withdraw(total);
        foreach (var (account, amount) in targets)
        {
            if (amount.Amount > 0) account.Deposit(amount);
            _history.Add(new LedgerEntry(from, account.Id, amount));
        }
    }
}
