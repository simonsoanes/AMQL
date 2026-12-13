namespace Exchange;

/// <summary>The event log. Every line the engine reports is written here, in order.</summary>
public sealed class EventLog
{
    private readonly List<string> _lines = new();

    public IReadOnlyList<string> Lines => _lines;

    public int Count => _lines.Count;

    public void Ack(int id) => _lines.Add("ACK id=" + id);

    public void Reject(string verb, int id, string reason) => _lines.Add("REJECT " + verb + " id=" + id + " reason=" + reason);

    public void RejectSymbol(string verb, string symbol, string reason) =>
        _lines.Add("REJECT " + verb + " sym=" + symbol + " reason=" + reason);

    public void RejectAccount(string verb, string account, string reason) =>
        _lines.Add("REJECT " + verb + " acct=" + account + " reason=" + reason);

    public void RejectPlain(string verb, string reason) => _lines.Add("REJECT " + verb + " reason=" + reason);

    public void Trade(string symbol, int price, int qty, int buyId, int sellId, char aggressor, long buyFee, long sellFee) =>
        _lines.Add("TRADE sym=" + symbol + " px=" + price + " qty=" + qty + " buy=" + buyId + " sell=" + sellId +
                   " aggr=" + aggressor + " bfee=" + buyFee + " sfee=" + sellFee);

    public void Cancel(int id, int qty, string reason) => _lines.Add("CANCEL id=" + id + " qty=" + qty + " reason=" + reason);

    public void Refresh(int id, int display) => _lines.Add("REFRESH id=" + id + " qty=" + display);

    public void StpDecrement(int aggressorId, int restingId, int qty) =>
        _lines.Add("STPDEC aggr=" + aggressorId + " rest=" + restingId + " qty=" + qty);

    public void Trigger(int id) => _lines.Add("TRIGGER id=" + id);

    public void Slide(int id, int price) => _lines.Add("SLIDE id=" + id + " px=" + price);

    public void Amended(int id, int price, int qty) => _lines.Add("AMENDED id=" + id + " px=" + price + " qty=" + qty);

    public void Uncross(string symbol, int price, long qty) =>
        _lines.Add("UNCROSS sym=" + symbol + " px=" + (price == 0 ? "-" : price.ToString()) + " qty=" + qty);

    public void PhaseChange(string symbol, Phase phase) => _lines.Add("PHASE sym=" + symbol + " phase=" + PhaseName(phase));

    public void Bbo(string symbol, string sides) => _lines.Add("BBO sym=" + symbol + " " + sides);

    public void AccountSummary(Account account) =>
        _lines.Add("ACCOUNT acct=" + account.Name + " vol=" + account.Volume + " fees=" + account.Fees);

    public void Position(Account account, string symbol, PositionRecord record) =>
        _lines.Add("POSITION acct=" + account.Name + " sym=" + symbol + " pos=" + record.Position +
                   " buy=" + record.OpenBuy + " sell=" + record.OpenSell);

    public static string PhaseName(Phase phase) => phase switch
    {
        Phase.Call => "CALL",
        Phase.Continuous => "CONT",
        Phase.Halt => "HALT",
        _ => "CLOSED",
    };
}
