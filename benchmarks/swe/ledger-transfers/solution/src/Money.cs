namespace Banking;

/// <summary>An amount in a currency, kept to whole cents.</summary>
public readonly record struct Money(decimal Amount, string Currency)
{
    public static Money Zero(string currency) => new(0m, currency);

    public static Money operator +(Money a, Money b) => new(a.Amount + b.Amount, Same(a, b));

    public static Money operator -(Money a, Money b) => new(a.Amount - b.Amount, Same(a, b));

    private static string Same(Money a, Money b) =>
        a.Currency == b.Currency ? a.Currency : throw new InvalidOperationException($"Cannot combine {a.Currency} and {b.Currency}");

    /// <summary>
    /// Splits the amount in proportion to the ratios, in whole cents: each share rounded down, and the cents left
    /// over given one each to the first shares.
    /// </summary>
    public List<Money> Allocate(params int[] ratios)
    {
        if (ratios.Length == 0 || ratios.Any(r => r < 0) || ratios.Sum() == 0)
        {
            throw new ArgumentException("Ratios must not be negative and must not all be zero", nameof(ratios));
        }
        long cents = (long)(Amount * 100m);
        long total = ratios.Sum();
        var shares = ratios.Select(r => cents * r / total).ToArray();
        long left = cents - shares.Sum();
        for (int i = 0; left > 0; i++, left--)
        {
            shares[i % shares.Length]++;
        }
        var currency = Currency;
        return shares.Select(s => new Money(s / 100m, currency)).ToList();
    }

    public override string ToString() => $"{Amount:0.00} {Currency}";
}
