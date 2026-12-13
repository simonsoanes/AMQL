namespace Exchange;

/// <summary>Volume tiers of maker and taker rates, in 1/10000 of the traded value.</summary>
public sealed class FeeSchedule
{
    private sealed class Tier
    {
        public long Volume;
        public int Maker;
        public int Taker;
    }

    public const int RateScale = 10000;

    // Ascending by volume threshold.
    private readonly List<Tier> _tiers = new();

    public void SetTier(long volume, int maker, int taker)
    {
        int at = 0;
        while (at < _tiers.Count && _tiers[at].Volume < volume)
        {
            at++;
        }
        if (at < _tiers.Count && _tiers[at].Volume == volume)
        {
            _tiers[at].Maker = maker;
            _tiers[at].Taker = taker;
            return;
        }
        _tiers.Insert(at, new Tier { Volume = volume, Maker = maker, Taker = taker });
    }

    /// <summary>The rate of the highest tier whose threshold the account's volume has reached.</summary>
    public int Rate(long accountVolume, bool maker)
    {
        int rate = 0;
        foreach (var tier in _tiers)
        {
            if (accountVolume >= tier.Volume)
            {
                rate = maker ? tier.Maker : tier.Taker;
            }
            else
            {
                break;
            }
        }
        return rate;
    }

    /// <summary>The fee for one side of a fill: the exact value rounded up to the next integer.</summary>
    public static long Fee(int price, int qty, int rate)
    {
        long exact = (long)price * qty * rate;
        long fee = exact / RateScale;
        if (exact % RateScale > 0)
        {
            fee++;
        }
        return fee;
    }
}
