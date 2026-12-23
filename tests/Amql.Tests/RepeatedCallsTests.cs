using System.Text.Json;
using Amql.Cli;
using Amql.Server;
using Xunit;

namespace Amql.Tests;

public class RepeatedCallsTests
{
    private static ChatMessage Call(string name, string args) =>
        new("assistant", "") { ToolCalls = [new ChatToolCall(name, JsonDocument.Parse(args).RootElement.Clone())] };

    private static ChatMessage Result(string text) => new("tool", text);

    [Fact]
    public void A_Call_With_The_Same_Result_Twice_Is_Stale()
    {
        var messages = new List<ChatMessage>
        {
            new("user", "run it"),
            Call("run", """{"command":"dotnet run","wait_ms":5000}"""),
            Result("""{"output":"bin (0 MB)","durationMs":1077}"""),
            Call("run", """{"wait_ms":5000,"command":"dotnet run"}"""),   // the same call, keys in another order
            Result("""{"output":"bin (0 MB)","durationMs":1159}"""),   // the same result but for its timing
        };
        var stale = RepeatedCalls.Stale(messages);
        Assert.Contains(RepeatedCalls.Key("run", """{"command":"dotnet run","wait_ms":5000}"""), stale);
        Assert.DoesNotContain(RepeatedCalls.Key("run", """{"command":"dotnet build"}"""), stale);
    }

    [Fact]
    public void Once_Or_With_A_New_Result_Is_Not()
    {
        var once = new List<ChatMessage> { new("user", "go"), Call("build", "{}"), Result("failed: CS1002") };
        Assert.Empty(RepeatedCalls.Stale(once));
        var changed = new List<ChatMessage>(once) { Call("build", "{}"), Result("succeeded") };
        Assert.Empty(RepeatedCalls.Stale(changed));
        // after a change the same result twice again makes it stale
        changed.Add(Call("build", "{}"));
        changed.Add(Result("succeeded"));
        Assert.Single(RepeatedCalls.Stale(changed));
    }

    [Fact]
    public void A_Result_That_Comes_Back_After_Another_Is_Stale_Too()
    {
        // A harness answers a re-read with a note, then the file again, then the note again.
        string file = """{"content":"using System;"}""", note = """{"unchanged":true,"same_as_call":"call_c73f79"}""";
        var messages = new List<ChatMessage> { new("user", "go"), Call("read", """{"path":"P.cs"}"""), Result(file), Call("read", """{"path":"P.cs"}"""), Result(note) };
        Assert.Empty(RepeatedCalls.Stale(messages));
        messages.Add(Call("read", """{"path":"P.cs"}"""));
        messages.Add(Result(file));
        Assert.Single(RepeatedCalls.Stale(messages));
    }

    [Fact]
    public void A_Call_Not_Made_Before_Lets_The_Others_Be_Made_Again()
    {
        const string failed = "1 failed: CsvTests.Quotes";
        ChatMessage Edit(string text) => Call("edit", $$"""{"path":"Csv.cs","text":"{{text}}"}""");
        var messages = new List<ChatMessage>
        {
            new("user", "fix the tests"), Call("run_tests", "{}"), Result(failed), Edit("a"), Result("ok"), Call("run_tests", "{}"), Result(failed),
        };
        Assert.Empty(RepeatedCalls.Stale(messages));   // an edit lay between them
        messages.AddRange([Edit("b"), Result("ok"), Call("run_tests", "{}"), Result(failed)]);
        Assert.Empty(RepeatedCalls.Stale(messages));
        // Again with nothing tried in between: it can only say the same.
        messages.AddRange([Call("run_tests", "{}"), Result(failed)]);
        Assert.Equal([RepeatedCalls.Key("run_tests", "{}")], RepeatedCalls.Stale(messages));
        // A call made before is not something new; an edit not made before is.
        messages.AddRange([Edit("b"), Result("ok")]);
        Assert.Contains(RepeatedCalls.Key("run_tests", "{}"), RepeatedCalls.Stale(messages));
        messages.AddRange([Edit("c"), Result("ok")]);
        Assert.Empty(RepeatedCalls.Stale(messages));
    }

    [Theory]
    [InlineData("3 failed, 12 passed", "1 failed, 14 passed", false)]
    [InlineData("{\"failed\":3}", "{\"failed\":1}", false)]
    [InlineData("items: 3", "items: 5", false)]
    [InlineData("Csv.cs(12,5): error CS1002", "Csv.cs(14,5): error CS1002", false)]
    [InlineData("csv.c:12:34: error", "csv.c:14:34: error", false)]
    [InlineData("job 40% done", "job 60% done", false)]
    [InlineData("1 failed (0.42 s)", "1 failed (1.3 s)", true)]
    [InlineData("1 failed in 812ms", "1 failed in 1204ms", true)]
    [InlineData("{\"failed\":1,\"durationMs\":1077}", "{\"failed\":1,\"durationMs\":959}", true)]
    [InlineData("{\"failed\":1,\"elapsed_time\": 1.5}", "{\"failed\":1,\"elapsed_time\": 2.25}", true)]
    [InlineData("at 2026-12-23T08:14:52.648Z: 1 failed", "at 2026-12-23T08:19:03.101Z: 1 failed", true)]
    [InlineData("[08:14:52] 1 failed", "[08:19:03] 1 failed", true)]
    [InlineData("build bg-95c9: 1 failed", "build bg-a17e: 1 failed", true)]
    [InlineData("run 6f9619ff-8b86-d011-b42d-00c04fc964ff: 1 failed", "run 11111111-2222-3333-4444-555555555555: 1 failed", true)]
    public void Counts_Are_News_And_Ids_And_Times_Are_Not(string first, string second, bool stale)
    {
        var messages = new List<ChatMessage> { new("user", "go"), Call("run_tests", "{}"), Result(first), Call("run_tests", "{}"), Result(second) };
        Assert.Equal(stale ? 1 : 0, RepeatedCalls.Stale(messages).Count);
    }

    [Fact]
    public void A_Turn_Begins_At_The_Users_Message_Not_At_Notes_After_It()
    {
        var messages = new List<ChatMessage>
        {
            new("system", "s"), new("assistant", "[Context cleared]"),
            new("user", "write it with create_file"), new("user", "<|rag|> tool:edit_file"),   // the harness's notes
            Call("read", "{}"), Result("x"),
            new("user", "[System] same action 3 times"),   // a note inside the turn
            Call("read", "{}"), Result("x"),
        };
        Assert.Equal(2, ServerApp.TurnStart(messages));
        Assert.Equal(1, ServerApp.TurnStart([new("system", "s"), new("user", "hi")]));
        Assert.Equal(-1, ServerApp.TurnStart([new("system", "s")]));
    }

    [Fact]
    public void Parallel_Calls_Pair_With_Their_Results_In_Order()
    {
        var two = new ChatMessage("assistant", "")
        {
            ToolCalls = [new ChatToolCall("a", JsonDocument.Parse("{}").RootElement.Clone()), new ChatToolCall("b", JsonDocument.Parse("{}").RootElement.Clone())],
        };
        var messages = new List<ChatMessage> { new("user", "go"), two, Result("A"), Result("B"), two, Result("A"), Result("B2") };
        var stale = RepeatedCalls.Stale(messages);
        Assert.Contains(RepeatedCalls.Key("a", "{}"), stale);
        Assert.DoesNotContain(RepeatedCalls.Key("b", "{}"), stale);
    }

    [Fact]
    public void A_Number_Written_Back_As_A_String_Is_The_Same_Call()
    {
        Assert.Equal(RepeatedCalls.Key("run_tests", """{"test_suite_id":1}"""), RepeatedCalls.Key("run_tests", """{"test_suite_id":"1"}"""));
        Assert.Equal(RepeatedCalls.Key("t", """{"all":true}"""), RepeatedCalls.Key("t", """{"all":"true"}"""));
        Assert.NotEqual(RepeatedCalls.Key("t", """{"id":1}"""), RepeatedCalls.Key("t", """{"id":"01a"}"""));
        Assert.NotEqual(RepeatedCalls.Key("t", """{"id":1}"""), RepeatedCalls.Key("t", """{"id":2}"""));
    }
}
