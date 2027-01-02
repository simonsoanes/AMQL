using Amql.Inference.Reasoning;
using Amql.Oracle;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The oracles without a model: generation is fixed by its seed, every case's answer is the one
/// the interpreter or compiler gave (the generator's own expectation is checked against it at
/// generation), and the text scorer reads a text answer as the oracle writes one.
/// </summary>
public class OracleTests
{
    [Fact]
    public void Generation_Is_Fixed_By_Its_Seed_And_Answered_By_The_Oracle()
    {
        var a = OracleSet.Generate(3, ["py.vars", "py.errors", "cs.compile"], 4);
        var b = OracleSet.Generate(3, ["py.vars", "py.errors", "cs.compile"], 4);
        Assert.Equal(a.Select(c => (c.Id, c.Prompt, c.Answer)), b.Select(c => (c.Id, c.Prompt, c.Answer)));
        Assert.Equal(12, a.Count);
        Assert.All(a, c => Assert.False(string.IsNullOrWhiteSpace(c.Answer)));
        Assert.Contains(a, c => c.Family == "py.vars" && c.Answer == "NameError");
        Assert.Contains(a, c => c.Family == "cs.compile" && c.Answer.StartsWith("CS", StringComparison.Ordinal));
    }

    [Fact]
    public void A_Binding_Trap_Answers_With_The_Exception_The_Interpreter_Raised()
    {
        // 40 of each binding template: enough that each branch is drawn at least once.
        var vars = OracleSet.Generate(11, ["py.vars"], 40);
        Assert.Contains(vars, c => c.Answer == "NameError");
        Assert.Contains(vars, c => c.Answer != "NameError" && !c.Answer.Contains(' '));
        Assert.All(vars, c => Assert.Contains("print", c.Prompt));
    }

    [Fact]
    public void CSharp_Compilation_Cases_Generate_Across_Many_Seeds()
    {
        // Every template's name pool must stay clear of types the imported namespaces define:
        // a capitalised `index` is System.Index and answers CS0119, not the CS0103 the template
        // expects (caught at seed 11 over 120 cases). Sixty seeds of the family exercise every branch.
        var cases = Enumerable.Range(1, 60).SelectMany(s => OracleSet.Generate(s, ["cs.compile"], 2)).ToList();
        Assert.Equal(120, cases.Count);
        Assert.Contains(cases, c => c.Answer == "CS0103");
        Assert.Contains(cases, c => c.Answer == "CS0165");
        Assert.Contains(cases, c => c.Answer == "CS0815");
        Assert.Contains(cases, c => !c.Answer.StartsWith("CS", StringComparison.Ordinal));
    }

    [Fact]
    public void Diagnostic_Pairs_Come_From_Methods_That_Compile_Alone()
    {
        var methods = CSharpDiagnoseOracle.FindMethods(12);
        Assert.True(methods.Count >= 6, $"found {methods.Count}");
        foreach (var m in methods)
        {
            Assert.Empty(CSharpDiagnoseOracle.Diagnose(m));
            Assert.DoesNotContain("publicstatic", m);
        }
        var r = new Random(1);
        var cases = new List<CSharpDiagnoseOracle.Case>();
        for (int i = 0; i < 60 && cases.Count < 4; i++)
        {
            var c = CSharpDiagnoseOracle.Draft(r, methods[r.Next(methods.Count)]);
            if (c is not null) cases.Add(c);
        }
        Assert.True(cases.Count >= 2, $"drafted {cases.Count}");
        foreach (var c in cases)
        {
            // The compiler is the oracle: the mutated method in the prompt fails with the case's diagnostic.
            var mutated = c.Prompt[(c.Prompt.IndexOf("```csharp\n", StringComparison.Ordinal) + 10)..c.Prompt.LastIndexOf("```", StringComparison.Ordinal)];
            Assert.Equal(c.Diagnostic, CSharpDiagnoseOracle.Diagnose(mutated)[0].Id);
            Assert.StartsWith(c.Diagnostic + ": ", c.Solution);
        }
    }

    [Fact]
    public void Cases_Round_Trip_And_Rows_End_With_The_Answer_Line()
    {
        var cases = OracleSet.Generate(5, ["py.ops", "cs.bcl"], 3);
        foreach (var c in cases)
        {
            var back = OracleCase.FromJson(c.ToJson().ToJsonString());
            Assert.Equal((c.Id, c.Family, c.Answer), (back.Id, back.Family, back.Answer));
            var (prompt, completion) = c.ToRow();
            Assert.EndsWith(OracleCase.Instruction, prompt);
            Assert.EndsWith("Answer: " + c.Answer, completion);
            Assert.True(c.ToProblem().Text == c.Answer);
        }
    }

    [Fact]
    public void The_Text_Scorer_Reads_An_Answer_Line_As_Written()
    {
        string[] pieces = ["The name is never bound.\n", "Answer: ", "Name", "Error"];
        var read = ReplyAnalysis.Read([1, 2, 3, 4], pieces, "NameError", false, false, text: true);
        Assert.Equal(ReplyOutcome.Correct, read.Outcome);
        // A list over one line or folded reads the same; a different list does not.
        var list = ReplyAnalysis.Read([1], ["Answer: [1, 2, 3]"], "[1, 2, 3]", false, false, text: true);
        Assert.Equal(ReplyOutcome.Correct, list.Outcome);
        var other = ReplyAnalysis.Read([1], ["Answer: [1, 2]"], "[1, 2, 3]", false, false, text: true);
        Assert.Equal(ReplyOutcome.Wrong, other.Outcome);
        // Numbers still read as numbers when asked as text.
        var number = ReplyAnalysis.Read([1], ["Answer: 42"], "42", false, false, text: true);
        Assert.Equal(ReplyOutcome.Correct, number.Outcome);
    }
}
