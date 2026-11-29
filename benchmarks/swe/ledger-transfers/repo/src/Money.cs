namespace Banking;

/// <summary>An amount in a currency, kept to whole cents.</summary>
public readonly record struct Money(decimal Amount, string Currency)
{
    public static Money Zero(string currency) => new(0m, currency);

    public static Money operator +(Money a, Money b) => new(a.Amount + b.Amount, Same(a, b));

    public static Money operator -(Money a, Money b) => new(a.Amount - b.Amount, Same(a, b));

    private static string Same(Money a, Money b) =>
        a.Currency == b.Currency ? a.Currency : throw new InvalidOperationException($"Cannot combine {a.Currency} and {b.Currency}");

    /// <summary>Splits the amount in proportion to the ratios.</summary>
    public List<Money> Allocate(params int[] ratios)
    {
        int total = ratios.Sum();
        var currency = Currency;
        var amount = Amount;
        return ratios.Select(r => new Money(Math.Round(amount * r / total, 2), currency)).ToList();
    }

    public override string ToString() => $"{Amount:0.00} {Currency}";
}
