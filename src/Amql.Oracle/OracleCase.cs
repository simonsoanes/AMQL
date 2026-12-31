using System.Text.Json.Nodes;
using Amql.Inference.Reasoning;

namespace Amql.Oracle;

/// <summary>
/// A case an oracle made and checked: the <see cref="Prompt"/> to ask, the <see cref="Answer"/>
/// the oracle itself produced (the interpreter's output or exception, the compiler's diagnostic,
/// a reflection fact, a BCL call's result), and the <see cref="Solution"/> the oracle wrote — the
/// method in steps, which is the point: a training row teaches a way of working, not only an
/// answer. Answers are text, scored exactly (<c>score: text</c>).
/// </summary>
public sealed record OracleCase(string Id, string Family, string Prompt, string Answer, string Solution)
{
    public const string Instruction = "Give the final answer on its own line in the form \"Answer: ...\".";

    public JsonObject ToJson() => new()
    {
        ["id"] = Id, ["category"] = Family, ["prompt"] = Prompt + "\n\n" + Instruction, ["answer"] = Answer, ["score"] = "text", ["solution"] = Solution,
    };

    /// <summary>The prompt as the bench takes it: the problem and the instruction to answer.</summary>
    public Problem ToProblem() => new(Family, Prompt + "\n\n" + Instruction, 0, Raw: false, Id: Id, Text: Answer);

    /// <summary>A training row: the prompt as the bench renders it, and the oracle's solution with
    /// the answer line the scorer reads.</summary>
    public (string Prompt, string Completion) ToRow() => (ToProblem().Prompt, Solution.TrimEnd() + "\n\nAnswer: " + Answer);

    public static OracleCase FromJson(string line)
    {
        var o = JsonNode.Parse(line)!.AsObject();
        return new(o["id"]!.GetValue<string>(), o["category"]!.GetValue<string>(), o["prompt"]!.GetValue<string>(),
            o["answer"]!.GetValue<string>(), o["solution"]?.GetValue<string>() ?? "");
    }
}
