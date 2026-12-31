using System.Text.Json.Nodes;
using Amql.Inference.Reasoning;

namespace Amql.Oracle;

/// <summary>
/// A case an oracle made and checked. A reading case holds the <see cref="Prompt"/> to ask, the
/// <see cref="Answer"/> the oracle itself produced (the interpreter's output or exception, the
/// compiler's diagnostic, a reflection fact, a BCL call's result) and the <see cref="Solution"/>
/// the oracle wrote — the method in steps, which is the point: a training row teaches a way of
/// working, not only an answer. Reading answers are text, scored exactly (<c>score: text</c>).
/// A writing case holds the specification, the <see cref="Reference"/> program, and the hidden
/// <see cref="Tests"/>; its reply is a program, scored by running it (<c>score: execute</c>,
/// <c>oracle score</c>), and its training row is the reference program.
/// </summary>
public sealed record OracleCase(string Id, string Family, string Prompt, string Answer, string Solution,
    string? Reference = null, JsonArray? Tests = null, string? Function = null)
{
    public const string Instruction = "Give the final answer on its own line in the form \"Answer: ...\".";

    public bool IsWriting => Tests is not null && Reference is not null;

    public JsonObject ToJson()
    {
        var o = new JsonObject
        {
            ["id"] = Id, ["category"] = Family, ["prompt"] = IsWriting ? Prompt : Prompt + "\n\n" + Instruction, ["answer"] = Answer,
            ["score"] = IsWriting ? "execute" : "text", ["solution"] = Solution,
        };
        if (IsWriting)
        {
            o["reference"] = Reference;
            o["tests"] = Tests!.DeepClone();
            o["function"] = Function;
        }
        return o;
    }

    /// <summary>The prompt as the bench takes it: the problem and the instruction to answer.</summary>
    public Problem ToProblem() => new(Family, Prompt + "\n\n" + Instruction, 0, Raw: false, Id: Id, Text: Answer);

    public Problem ToWritingProblem() => new(Family, Prompt, 0, Raw: false, Id: Id, Text: null, Execute: Function ?? "");

    /// <summary>A training row: the prompt as the bench renders it, and the solution (a reading
    /// case: the steps and the answer line the scorer reads; a writing case: the reference program
    /// in the block the prompt asks for).</summary>
    public (string Prompt, string Completion) ToRow() => IsWriting
        ? (Prompt, (Family.StartsWith("cs.", StringComparison.Ordinal) ? "```csharp\n" : "```python\n") + Reference!.TrimEnd() + "\n```")
        : (ToProblem().Prompt, Solution.TrimEnd() + "\n\nAnswer: " + Answer);

    public static OracleCase FromJson(string line)
    {
        var o = JsonNode.Parse(line)!.AsObject();
        return new OracleCase(o["id"]!.GetValue<string>(), o["category"]!.GetValue<string>(), o["prompt"]!.GetValue<string>(),
            o["answer"]!.GetValue<string>(), o["solution"]?.GetValue<string>() ?? "", o["reference"]?.GetValue<string>(),
            o["tests"]?.DeepClone().AsArray(), o["function"]?.GetValue<string>());
    }
}
