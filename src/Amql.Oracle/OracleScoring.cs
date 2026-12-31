using System.Text.Json.Nodes;
using Amql.Inference.Reasoning;

namespace Amql.Oracle;

/// <summary>How a reply to a case fares, judged the way the case's family is judged: a reading
/// case by its answer line, a writing case by running the program the reply holds.</summary>
public static class OracleScoring
{
    public static (bool Right, string? Why) ScoreReply(OracleCase c, string reply)
    {
        if (c.IsWriting)
        {
            var scored = OracleSet.Score([c], new JsonObject { ["cases"] = new JsonArray(new JsonObject { ["case"] = c.Id, ["reply"] = reply }) }).Single();
            return scored.All ? (true, null) : (false, scored.Summary);
        }
        string want = c.Answer;
        var read = ReplyAnalysis.Read([], [reply], want, thinking: false, hitBudget: false, text: true);
        return read.Outcome == ReplyOutcome.Correct ? (true, null) : (false, $"expected '{want}', got '{read.Answer}'");
    }
}
