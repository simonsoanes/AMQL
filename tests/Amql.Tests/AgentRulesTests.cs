using System.Text.Json;
using Amql.Cli;
using Amql.Server;
using Xunit;

namespace Amql.Tests;

public class AgentRulesTests
{
    private static ChatMessage Call(string name, string args = "{}") =>
        new("assistant", "") { ToolCalls = [new ChatToolCall(name, JsonDocument.Parse(args).RootElement.Clone())] };

    private static ChatMessage Result(string text) => new("tool", text);

    private static readonly string[] Offered = ["read", "list", "search", "edit", "build"];

    private const string Rule = "public sealed class RecurrenceRule\n{\n    public DateTime Next(DateTime from) => from.AddMonths(Interval);\n}";
    private const string Listing = "src/\n  RecurrenceRule.cs\n  Schedule.cs\ntests/\n  RecurrenceTests.cs";

    /// <summary>A turn that reads a file and lists the tree, then goes round reading and listing them again.</summary>
    private static List<ChatMessage> Reading(int rounds)
    {
        var turn = new List<ChatMessage> { new("user", "Months should clamp to their last day.") };
        turn.Add(Call("list", """{"path":"."}"""));
        turn.Add(Result(Listing));
        turn.Add(Call("read", """{"path":"src/RecurrenceRule.cs"}"""));
        turn.Add(Result(Rule));
        for (int i = 0; i < rounds; i++)
        {
            turn.Add(Call("read", """{"path":"src/RecurrenceRule.cs"}"""));
            turn.Add(Result(Rule));
            turn.Add(Call("list", """{"path":"src"}"""));
            turn.Add(Result("RecurrenceRule.cs\nSchedule.cs"));
        }
        return turn;
    }

    [Fact]
    public void First_Reads_Bring_Something_New_And_Rereads_Do_Not()
    {
        var calls = ConversationCalls.Made(Reading(2));
        Assert.Equal([true, true, false, false, false, false], StallRule.Novelty(calls));
    }

    [Fact]
    public void A_Streak_Of_K_Withholds_Its_Tools_And_Leaves_The_Others()
    {
        Assert.Null(StallRule.Decide(Reading(2), Offered, 6));   // a streak of 4
        var verdict = StallRule.Decide(Reading(3), Offered, 6);   // 6
        Assert.NotNull(verdict);
        Assert.Equal(6, verdict.Streak);
        Assert.False(verdict.CloseCalls);
        Assert.Equal(["list", "read"], verdict.Withheld.Order(StringComparer.Ordinal));
    }

    [Fact]
    public void A_Streak_Of_2K_Closes_Calls()
    {
        var verdict = StallRule.Decide(Reading(6), Offered, 6);
        Assert.NotNull(verdict);
        Assert.True(verdict.CloseCalls);
    }

    [Fact]
    public void Off_Or_With_Nothing_Left_To_Steer_To_It_Does_Not_Act()
    {
        Assert.Null(StallRule.Decide(Reading(3), Offered, 0));
        Assert.Null(StallRule.Decide(Reading(3), ["read", "list"], 6));   // every tool on offer went round
    }

    [Fact]
    public void A_Result_That_Changes_Is_News_Even_With_Nothing_Unseen()
    {
        // Edit and build: the build's result changes each time, so the turn is not stalled.
        var turn = new List<ChatMessage> { new("user", "fix it") };
        for (int i = 0; i < 8; i++)
        {
            turn.Add(Call("edit", $$"""{"path":"src/A.cs","line":{{i}},"text":"x"}"""));
            turn.Add(Result("ok"));
            turn.Add(Call("build"));
            turn.Add(Result(i % 2 == 0 ? "Build failed: error in A" : "Build succeeded"));
        }
        var novelty = StallRule.Novelty(ConversationCalls.Made(turn));
        Assert.All(Enumerable.Range(1, 7), i => Assert.True(novelty[2 * i + 1]));
        Assert.Null(StallRule.Decide(turn, Offered, 4));
    }

    [Fact]
    public void A_Search_That_Echoes_Its_Pattern_Over_Known_Lines_Is_Not_News()
    {
        var turn = Reading(0);
        turn.Add(Call("search", """{"pattern":"AddMonths"}"""));
        turn.Add(Result("""{"pattern":"AddMonths","matches":[{"file":"src/RecurrenceRule.cs","line":3,"text":"public DateTime Next(DateTime from) => from.AddMonths(Interval);"}]}"""));
        turn.Add(Call("search", """{"pattern":"DaysInMonth"}"""));
        turn.Add(Result("""{"pattern":"DaysInMonth","matches":[]}"""));
        var novelty = StallRule.Novelty(ConversationCalls.Made(turn));
        // The first search is news only for its result's keys (pattern, matches, file, line, text): seen after.
        Assert.False(novelty[^1]);
    }

    [Fact]
    public void Json_Results_Are_Read_Unescaped()
    {
        // "\nusing" in the raw JSON would read as the word "nusing".
        Assert.Equal("content\nusing System;", StallRule.Text("""{"content":"using System;"}"""));
        Assert.Contains("\nusing System;\nclass A", StallRule.Text("""{"content":"\nusing System;\nclass A"}"""));
        Assert.Equal("not json {", StallRule.Text("not json {"));
    }

    [Fact]
    public void A_Relation_Parses_From_The_Option_And_The_Request()
    {
        var r = CheckRelation.Parse("edit_file|create_file:run_build|run_tests:report_completion");
        Assert.Equal(("edit_file|create_file", "run_build|run_tests", "report_completion", CheckRelation.DefaultMax), (r.After, r.Check, r.Finish, r.Max));
        Assert.Equal(5, CheckRelation.Parse("edit*:build::5").Max);
        Assert.Null(CheckRelation.Parse("edit*:build::5").Finish);
        Assert.Throws<ArgumentException>(() => CheckRelation.Parse("edit"));
        Assert.Throws<ArgumentException>(() => CheckRelation.Parse(":build"));
        Assert.Throws<ArgumentException>(() => CheckRelation.Parse("a:b:c:many"));

        var many = CheckRelation.FromJson(JsonDocument.Parse("""[{"after":"edit","check":"build","finish":"done","max":1},"write:test"]""").RootElement);
        Assert.Equal(2, many.Count);
        Assert.Equal(new CheckRelation("edit", "build", "done", 1), many[0]);
        Assert.Equal(new CheckRelation("write", "test"), many[1]);
        Assert.Empty(CheckRelation.FromJson(JsonDocument.Parse("[]").RootElement));
        Assert.Throws<ArgumentException>(() => CheckRelation.FromJson(JsonDocument.Parse("""{"after":"edit"}""").RootElement));
        Assert.Throws<ArgumentException>(() => CheckRelation.FromJson(JsonDocument.Parse("7").RootElement));
    }

    [Fact]
    public void Patterns_Match_Whole_Names()
    {
        Assert.True(FinishCheck.Matches("run_build|run_tests", "run_tests"));
        Assert.False(FinishCheck.Matches("run_build|run_tests", "run_tests_now"));
        Assert.True(FinishCheck.Matches("edit_*|create_file", "edit_file"));
        Assert.True(FinishCheck.Matches("*", "anything"));
        Assert.False(FinishCheck.Matches("build", "Build"));
        Assert.False(FinishCheck.Matches("a.c", "abc"));   // a dot is a dot
    }

    private static readonly CheckRelation Relation = new("edit", "build|test", "done");

    [Fact]
    public void A_Change_With_No_Check_Since_Is_Owed()
    {
        var turn = new List<ChatMessage> { new("user", "fix it"), Call("read"), Result("a"), Call("edit"), Result("ok") };
        Assert.Equal(Relation, FinishCheck.Owed(turn, [Relation], Offered));
        turn.AddRange([Call("test"), Result("2 passed")]);
        Assert.Null(FinishCheck.Owed(turn, [Relation], Offered));
        turn.AddRange([Call("edit"), Result("ok")]);   // changed again after the check
        Assert.Equal(Relation, FinishCheck.Owed(turn, [Relation], Offered));
    }

    [Fact]
    public void Nothing_Is_Owed_Without_A_Change_Or_A_Check_Tool()
    {
        var reads = new List<ChatMessage> { new("user", "what does it do?"), Call("read"), Result("a") };
        Assert.Null(FinishCheck.Owed(reads, [Relation], Offered));
        var edited = new List<ChatMessage> { new("user", "fix it"), Call("edit"), Result("ok") };
        Assert.Null(FinishCheck.Owed(edited, [Relation], ["read", "edit"]));   // no check tool on offer
        Assert.Null(FinishCheck.Owed(edited, [], Offered));
        // A tool that both changes and checks satisfies itself.
        Assert.Null(FinishCheck.Owed([new("user", "go"), Call("terminal"), Result("ok")], [new CheckRelation("terminal|edit", "terminal")], ["terminal"]));
    }

    [Fact]
    public void The_Rule_Steers_A_Turn_At_Most_Max_Times()
    {
        var turn = new List<ChatMessage> { new("user", "fix it"), Call("edit"), Result("ok") };
        for (int i = 0; i < CheckRelation.DefaultMax; i++)
        {
            Assert.NotNull(FinishCheck.Owed(turn, [Relation], Offered));
            // The rule fired: the reply said the lead-in and called the check; then the model edited again.
            turn.Add(new ChatMessage("assistant", "Done.\n\n" + FinishCheck.Lead) { ToolCalls = [new ChatToolCall("build", JsonDocument.Parse("{}").RootElement.Clone())] });
            turn.Add(Result("Build failed"));
            turn.AddRange([Call("edit"), Result("ok")]);
        }
        Assert.Null(FinishCheck.Owed(turn, [Relation], Offered));
        Assert.Null(FinishCheck.Owed(turn, [Relation with { Max = 0 }], Offered));
        Assert.NotNull(FinishCheck.Owed(turn, [Relation with { Max = 4 }], Offered));
    }
}
