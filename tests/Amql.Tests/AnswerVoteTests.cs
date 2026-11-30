using System.Text.Json;
using Amql.Server;
using Xunit;

namespace Amql.Tests;

/// <summary>Fork and vote's choosing rule (<see cref="AnswerVote"/>): how answers are keyed, which wins,
/// the fallback to the reply's own answer, and the request field.</summary>
public class AnswerVoteTests
{
    [Theory]
    [InlineData("42", "#42")]
    [InlineData("**42**", "#42")]
    [InlineData("The total is 42 apples.", "#42")]
    [InlineData("We add them up.\n\nSo the total is 1,234.", "#1234")]
    [InlineData("12.0", "#12")]
    [InlineData("-0", "#0")]
    [InlineData("Working: 3 + 4 = 7, then doubled.\n\n\\boxed{14}", "#14")]
    [InlineData("First 3, then 5.\nAnswer: 8\n\nThat is because 3 + 5 = 8 and 2 > 1.", "#8")]
    [InlineData("**Final answer:** 12\n\nChecked with 4 * 3.", "#12")]
    [InlineData("The answer is 31.\nIt took 2 steps.", "#31")]
    [InlineData("B", "b")]
    [InlineData("**B**.", "b")]
    [InlineData("Answer: B", "b")]
    [InlineData("\\boxed{\\text{yes}}", "\\text{yes}")]
    [InlineData("Paris\n```\n```\n", "paris")]
    [InlineData("The capital of France is   *Paris*!", "the capital of france is paris")]
    public void An_answer_is_keyed_by_what_it_commits_to(string answer, string key) =>
        Assert.Equal(key, AnswerVote.Key(answer));

    [Theory]
    [InlineData("")]
    [InlineData("   \n\n")]
    [InlineData("```\n---\n```")]
    public void An_answer_with_nothing_in_it_abstains(string answer) => Assert.Null(AnswerVote.Key(answer));

    [Fact]
    public void Different_wordings_of_one_result_agree()
    {
        var keys = new[] { "42", "The answer is 42.", "\\boxed{42}", "So we get **42** in total." }.Select(AnswerVote.Key).Distinct().ToList();
        Assert.Single(keys);
    }

    [Fact]
    public void The_majority_wins_over_the_replys_own_answer()
    {
        var (chosen, agreed, abstained, key) = AnswerVote.Choose([("41", true), ("42", true), ("The answer is 42.", true), ("43", true), ("**42**", true)]);
        Assert.Equal(1, chosen);   // the first of the winning group
        Assert.Equal(3, agreed);
        Assert.Equal(0, abstained);
        Assert.Equal("#42", key);
    }

    [Fact]
    public void The_replys_own_answer_is_returned_when_it_is_in_the_winning_group()
    {
        var (chosen, agreed, _, _) = AnswerVote.Choose([("Answer: 7", true), ("6", true), ("7", true), ("6", true), ("7.", true)]);
        Assert.Equal(0, chosen);
        Assert.Equal(3, agreed);
    }

    [Fact]
    public void A_tie_goes_to_the_replys_own_group_else_the_earliest()
    {
        Assert.Equal(0, AnswerVote.Choose([("5", true), ("6", true), ("6", true), ("5", true)]).Chosen);
        Assert.Equal(1, AnswerVote.Choose([("4", true), ("6", true), ("5", true), ("6", true), ("5", true)]).Chosen);
    }

    [Fact]
    public void When_nothing_agrees_the_replys_own_answer_is_kept()
    {
        var (chosen, agreed, abstained, key) = AnswerVote.Choose([("1", true), ("2", true), ("3", true)]);
        Assert.Equal(0, chosen);
        Assert.Equal(1, agreed);
        Assert.Equal(0, abstained);
        Assert.Equal("#1", key);
    }

    [Fact]
    public void An_answer_cut_at_the_limit_abstains_and_the_others_still_decide()
    {
        // The reply's own answer was cut short; two complete answers agree.
        var (chosen, agreed, abstained, key) = AnswerVote.Choose([("The answer is 9", false), ("9", true), ("9", true)]);
        Assert.Equal(1, chosen);
        Assert.Equal(2, agreed);
        Assert.Equal(1, abstained);
        Assert.Equal("#9", key);
    }

    [Fact]
    public void When_every_answer_abstains_the_replys_own_is_kept()
    {
        var (chosen, agreed, abstained, key) = AnswerVote.Choose([("", true), ("half an ans", false), ("   ", true)]);
        Assert.Equal(0, chosen);
        Assert.Equal(0, agreed);
        Assert.Equal(3, abstained);
        Assert.Null(key);
    }

    [Theory]
    [InlineData("""{"vote": 5}""", 5, VoteSettings.DefaultTemperature)]
    [InlineData("""{"vote": {"answers": 4, "temperature": 0.9}}""", 4, 0.9f)]
    [InlineData("""{"vote": {"temperature": 1.0}}""", 5, 1.0f)]
    [InlineData("""{"vote": true}""", 5, VoteSettings.DefaultTemperature)]
    public void A_request_asks_for_a_vote(string json, int answers, float temperature)
    {
        using var doc = JsonDocument.Parse(json);
        var vote = AnswerVote.Read(doc.RootElement, null);
        Assert.NotNull(vote);
        Assert.Equal(answers, vote!.Answers);
        Assert.Equal(temperature, vote.Temperature, 5);
    }

    [Theory]
    [InlineData("""{"vote": 0}""")]
    [InlineData("""{"vote": 1}""")]
    [InlineData("""{"vote": false}""")]
    [InlineData("""{"vote": null}""")]
    public void A_request_turns_the_servers_vote_off(string json)
    {
        using var doc = JsonDocument.Parse(json);
        Assert.Null(AnswerVote.Read(doc.RootElement, new VoteSettings(5)));
    }

    [Fact]
    public void A_request_that_says_nothing_gets_the_servers_vote()
    {
        using var doc = JsonDocument.Parse("""{"model": "m"}""");
        var server = new VoteSettings(6, 0.8f);
        Assert.Same(server, AnswerVote.Read(doc.RootElement, server));
        Assert.Null(AnswerVote.Read(doc.RootElement, null));
    }

    [Theory]
    [InlineData("""{"vote": 2}""")]
    [InlineData("""{"vote": 9}""")]
    [InlineData("""{"vote": -1}""")]
    [InlineData("""{"vote": "five"}""")]
    [InlineData("""{"vote": {"answers": 5, "temperature": 0}}""")]
    [InlineData("""{"vote": {"answers": 5, "temperature": "hot"}}""")]
    public void A_bad_vote_is_refused(string json)
    {
        using var doc = JsonDocument.Parse(json);
        var e = Assert.Throws<ApiException>(() => AnswerVote.Read(doc.RootElement, null));
        Assert.Equal(400, e.Status);
        Assert.Equal("vote", e.Param);
    }

    [Fact]
    public void The_report_says_how_many_agreed()
    {
        var json = new VoteReport(5, 3, 1, 2, "#42", 180, null).ToJson();
        Assert.Equal(5, (int)json["answers"]!);
        Assert.Equal(3, (int)json["agreed"]!);
        Assert.Equal(1, (int)json["abstained"]!);
        Assert.Equal(2, (int)json["chosen"]!);
        Assert.Equal(180, (int)json["answer_tokens"]!);
        Assert.Equal("#42", (string)json["key"]!);
        Assert.False(json.ContainsKey("note"));
        Assert.Contains("3 of 5 answers agree", new VoteReport(5, 3, 1, 2, "#42", 180, null).Summary());
        Assert.Contains("not run (the request offers tools", new VoteReport(1, 1, 0, 0, null, 0, "the request offers tools: …").Summary());
    }
}
