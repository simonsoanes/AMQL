using Amql.Server;

namespace Amql.Tests;

public sealed class EntailRouterTests
{
    private static EntailRouter Router() => EntailRouter.ForTest("Choose.\nRequest: {request}",
        new() { ["ledger"] = "L", ["goal_stack"] = "G", ["clarify"] = "Q", ["normal"] = "N" },
        new() { ["goal_stack"] = ["goal-stack"], ["ledger"] = ["ledger"] });

    [Fact]
    public void The_answer_is_read_from_its_first_word()
    {
        var r = Router();
        Assert.Equal("ledger", r.ClassOf("L"));
        Assert.Equal("goal_stack", r.ClassOf(" G and more"));
        Assert.Null(r.ClassOf("X"));
        Assert.Null(r.ClassOf(""));
    }

    [Fact]
    public void A_long_request_is_not_asked()
    {
        Assert.True(EntailRouter.Asked(200));
        Assert.True(EntailRouter.Asked(EntailRouter.LongestPrompt));
        Assert.False(EntailRouter.Asked(EntailRouter.LongestPrompt + 1));
        Assert.False(EntailRouter.Asked(80_000));
        // Too long in characters to be short in tokens: answered (unrouted) without a tokenizer or a model.
        Assert.Null(Router().Route(null!, new string('a', EntailRouter.LongestPrompt * 16 + 1), CancellationToken.None));
    }

    [Fact]
    public void A_request_is_asked_once()
    {
        var r = Router();
        int asked = 0;
        Assert.Equal("ledger", r.Remembered("add 4 to 9", () => { asked++; return "ledger"; }));
        Assert.Equal("ledger", r.Remembered("add 4 to 9", () => { asked++; return "normal"; }));
        Assert.Null(r.Remembered("something else", () => { asked++; return null; }));
        Assert.Null(r.Remembered("something else", () => { asked++; return "ledger"; }));   // "no label" is remembered too
        Assert.Equal(2, asked);
        // Another router (a retrained one) starts with nothing remembered.
        Assert.Equal("normal", Router().Remembered("add 4 to 9", () => "normal"));
    }

    [Fact]
    public void A_program_runs_only_its_adapter_clarify_runs_none_normal_and_unknown_run_all()
    {
        var r = Router();
        string[] live = ["calculator", "Goal_Stack", "ledger"];
        Assert.Equal(["Goal_Stack"], r.AdaptersFor("goal_stack", live));
        Assert.Equal(["ledger"], r.AdaptersFor("ledger", live));
        Assert.Empty(r.AdaptersFor("clarify", live)!);
        Assert.Null(r.AdaptersFor("normal", live));
        Assert.Null(r.AdaptersFor(null, live));
        // A program whose adapter is no longer loaded: nothing of its runs, and nothing else either.
        Assert.Empty(r.AdaptersFor("ledger", ["calculator"])!);
    }

    [Fact]
    public void The_prompt_is_the_instruction_with_the_request_put_in()
    {
        string folder = Path.Combine(AppContext.BaseDirectory, "router-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            string labels = Path.Combine(folder, "labels.json");
            File.WriteAllText(labels, """{"labels":{"ledger":"L","clarify":"Q","normal":"N"},"instruction":"Choose.\nRequest: {request}"}""");
            var json = EntailRouter.Describe(labels, new Dictionary<string, IReadOnlyList<string>> { ["ledger"] = ["ledger"] });
            Assert.Equal("amql-entail-router-v1", (string?)json["format"]);
            Assert.Equal("Choose.\nRequest: {request}", (string?)json["instruction"]);
            Assert.Equal("ledger", (string?)json["adapters"]!["ledger"]![0]);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }
}
