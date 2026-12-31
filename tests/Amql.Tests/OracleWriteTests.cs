using Amql.Oracle;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The writing oracle without a model: generation is fixed by its seed, every reference program
/// passes its tests (whose expected values a second implementation produced), a candidate's
/// program is found in a reply and run against them, and the failure kinds are told apart.
/// </summary>
public class OracleWriteTests
{
    [Fact]
    public void Reference_Programs_Pass_Their_Tests_And_Generation_Is_Fixed()
    {
        var a = OracleSet.Generate(2, ["py.write"], 12);
        var b = OracleSet.Generate(2, ["py.write"], 12);
        Assert.Equal(a.Select(c => c.Id), b.Select(c => c.Id));
        Assert.Equal(a.Select(c => c.Reference), b.Select(c => c.Reference));
        Assert.Equal(12, a.Count);
        Assert.All(a, c => Assert.Equal("execute", c.ToJson()["score"]!.GetValue<string>()));
        Assert.All(a, c => Assert.StartsWith("```python\n", c.ToRow().Completion));
    }

    [Fact]
    public void A_Candidate_Is_Found_In_A_Reply_And_Scored_By_Running_It()
    {
        var c = OracleSet.Generate(4, ["py.write"], 6).First(x => x.Function == "running_total");
        string reply = "Here is the function.\n\n```python\ndef running_total(values):\n    out = []\n    s = 0\n    for v in values:\n        s += v\n    return out\n```\nHope that helps.";
        string code = PythonTestRunner.CodeFromReply(reply);
        var wrong = PythonTestRunner.Run(code, c.Function!, c.Tests!);
        Assert.False(wrong.All);
        string right = "```python\ndef running_total(values):\n    totals = []\n    current = 0\n    for v in values:\n        current += v\n        totals.append(current)\n    return totals\n```";
        Assert.True(PythonTestRunner.Run(PythonTestRunner.CodeFromReply(right), c.Function!, c.Tests!).All);
        // The failure this family is for: a name the program never bound.
        string nameError = "```python\ndef running_total(values):\n    return total\n```";
        Assert.Equal("NameError", PythonTestRunner.Run(PythonTestRunner.CodeFromReply(nameError), c.Function!, c.Tests!).Error);
    }

    [Fact]
    public void A_CSharp_Candidate_Is_Compiled_And_Run_Either_Way()
    {
        var c = OracleSet.Generate(3, ["cs.write"], 8).First(x => x.Function == "TopKSum");
        // A bare method (no class) is the shape the prompt asks for; the class form is accepted too.
        string bare = "public static int TopKSum(int[] values, int k)\n{\n    int sum = 0;\n    foreach (int v in values.OrderByDescending(x => x).Take(k)) sum += v;\n    return sum;\n}\n";
        var bareReport = CSharpCandidateRunner.Run(CSharpCandidateRunner.CodeFromReply("```csharp\n" + bare + "```"), c.Function!, c.Tests!);
        Assert.True(bareReport.All, bareReport.Summary);
        var classReport = CSharpCandidateRunner.Run(CSharpCandidateRunner.CodeFromReply("```csharp\npublic static class Solution\n{\n    public static int TopKSum(int[] values, int k) => values.OrderByDescending(x => x).Take(k).Sum();\n}\n```"), c.Function!, c.Tests!);
        Assert.True(classReport.All, classReport.Summary);
        // The failure the family is for: a name never declared is a compiler diagnostic, not a runtime error.
        string missing = "public static int TopKSum(int[] values, int k)\n{\n    return values.OrderByDescending(x => x).Take(k).Sum(total);\n}\n";
        Assert.Equal("CS0103", CSharpCandidateRunner.Run(missing, c.Function!, c.Tests!).Error);
        // A wrong method: compiles, runs, and fails the tests that notice.
        string wrong = "public static int TopKSum(int[] values, int k) => values.Take(k).Sum();\n";
        var r = CSharpCandidateRunner.Run(wrong, c.Function!, c.Tests!);
        Assert.False(r.All);
        Assert.Null(r.Error);
    }

    [Fact]
    public void The_Gate_Scores_A_Reply_The_Way_Its_Family_Is_Scored()
    {
        var reading = OracleSet.Generate(6, ["py.vars"], 12).First(c => c.Answer == "NameError");
        Assert.True(OracleScoring.ScoreReply(reading, "The branch does not run.\n\nAnswer: NameError").Right);
        Assert.False(OracleScoring.ScoreReply(reading, "Answer: 7").Right);
        var writing = OracleSet.Generate(6, ["cs.write"], 4).First();
        Assert.True(OracleScoring.ScoreReply(writing, "```csharp\n" + writing.Reference + "\n```").Right);
        Assert.False(OracleScoring.ScoreReply(writing, "```csharp\npublic static class Solution { }\n```").Right);
    }

    [Fact]
    public void Scoring_A_Report_Runs_Each_Writing_Case()
    {
        var cases = OracleSet.Generate(9, ["py.write"], 5);
        var report = new System.Text.Json.Nodes.JsonObject { ["cases"] = new System.Text.Json.Nodes.JsonArray() };
        foreach (var c in cases)
        {
            report["cases"]!.AsArray().Add(new System.Text.Json.Nodes.JsonObject { ["case"] = c.Id, ["reply"] = "```python\n" + c.Reference + "\n```" });
        }
        var results = OracleSet.Score(cases, report);
        Assert.Equal(cases.Count, results.Count);
        Assert.All(results, r => Assert.True(r.All, r.Case.Id + ": " + r.Summary));
    }
}
