using Amql.Persona;

namespace Amql.Cli;

// ── persona: choosing and connecting to the judge and the generator ──────────
//
//   --judge <server>[:model]          the judge (or --judge-server / --judge-model; else the spec's judge)
//   --generator <server>[:model]      the generator (or --generator-server / --generator-model; else the judge's server)
//   --judge-api-key, AMQL_JUDGE_API_KEY            the judge's key, if the server needs one
//   --generator-api-key, AMQL_GENERATOR_API_KEY    the generator's (else the judge's, on the judge's server)
//   --judge-max-tokens <n>            the judge's answer budget (512; a reasoning judge needs room)
// Without a model the largest the server lists is taken (ServerModels.Largest). A key is never printed or written.

internal static partial class Program
{
    /// <summary>Whether the command line or the spec names a judge.</summary>
    private static bool JudgeNamed(string[] args, PersonaSpec? spec) =>
        OptionValue(args, "--judge") is not null || OptionValue(args, "--judge-server") is not null || spec?.Judge?.Server is not null;

    private static ServerChoice? Choice(string[] args, string option, string? server, string? model)
    {
        try
        {
            if (OptionValue(args, option) is { } text)
            {
                var c = ServerChoice.Parse(text);
                return OptionValue(args, option + "-model") is { } m ? c with { Model = m } : c;
            }
            string? s = OptionValue(args, option + "-server") ?? server;
            return s is null ? null : ServerChoice.Parse(s) with { Model = OptionValue(args, option + "-model") ?? model };
        }
        catch (FormatException e)
        {
            throw new CliException($"{option}: {e.Message}");
        }
    }

    private static string? KeyFor(string[] args, string option, string env) =>
        OptionValue(args, option) is { Length: > 0 } k ? k : Environment.GetEnvironmentVariable(env) is { Length: > 0 } e ? e : null;

    private static ServerChat Connect(HttpClient http, ServerChoice choice, string? key, string what)
    {
        try
        {
            var chat = ServerChat.Connect(http, choice, key);
            Console.WriteLine($"{what}: {chat.Identity} ({(chat.Chosen == "named" ? "named" : chat.Chosen)})");
            return chat;
        }
        catch (Exception e) when (e is HttpRequestException or InvalidOperationException or TaskCanceledException)
        {
            // Confined (a server's run for someone else), the reason is not repeated: it can carry another host's words.
            throw new CliException(ServerChat.QuoteBodies ? $"{what}: {e.Message}" : $"{what}: {choice.Server}: unreachable or refused");
        }
    }

    /// <summary>The judge the options or the spec name, with its answers cached at <paramref name="cachePath"/>.</summary>
    private static PersonaJudge ConnectJudge(HttpClient http, string[] args, PersonaSpec? spec, string? cachePath)
    {
        var choice = Choice(args, "--judge", spec?.Judge?.Server, spec?.Judge?.Model)
            ?? throw new CliException("a judge is needed: --judge <server>[:model] (the largest model the server lists when no model is named), or judge.server in the spec");
        var chat = Connect(http, choice, KeyFor(args, "--judge-api-key", "AMQL_JUDGE_API_KEY"), "judge");
        return new PersonaJudge(chat, cachePath, IntOption(args, "--judge-max-tokens", 512));
    }

    /// <summary>The generator the options name, else the largest model on the judge's server.</summary>
    private static IPersonaChat ConnectGenerator(HttpClient http, string[] args, PersonaSpec? spec)
    {
        var judgeChoice = Choice(args, "--judge", spec?.Judge?.Server, null);
        var choice = Choice(args, "--generator", null, null)
            ?? (judgeChoice is null ? throw new CliException("a generator is needed for a described trait: --generator <server>[:model]") : judgeChoice with { Model = null });
        string? key = KeyFor(args, "--generator-api-key", "AMQL_GENERATOR_API_KEY")
            ?? (judgeChoice is not null && judgeChoice.Server == choice.Server ? KeyFor(args, "--judge-api-key", "AMQL_JUDGE_API_KEY") : null);
        return Connect(http, choice, key, "generator");
    }
}
