using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Entail.Authoring;

namespace Amql.Cli;

// entail author: contract in, qualified Entail program out (docs/entail-authoring.md).
//
//   entail author validate <contract.json>
//   entail author run <contract.json> --run <dir> (--responses <file.jsonl> | --server <url> --model <id>) [--search off|on-failure|only]
//                     [--catalogue all|typed] [--tokenizer <dir>] [--api-key <key>] [--seed N] [--no-text]
//   entail author resume <dir> (same proposer options)
//   entail author verify <dir> [--tokenizer <dir>]
//   entail author export <dir> --out <new dir> [--tokenizer <dir>]
//
// Exit codes: 0 qualified or exported, 2 invalid, 3 unresolved, 4 a budget ran out, 5 cancelled, 6 failed.
internal static partial class Program
{
    private static readonly JsonSerializerOptions AuthorJson = new() { WriteIndented = true };

    private static int EntailAuthorCommand(string[] args)
    {
        string verb = Arg(args, 0) ?? throw new CliException("entail author requires a verb: validate | run | resume | verify | export");
        var rest = args[1..];
        try
        {
            return verb switch
            {
                "validate" => AuthorValidate(rest),
                "run" => AuthorRun(rest, resume: false),
                "resume" => AuthorRun(rest, resume: true),
                "verify" => AuthorVerify(rest),
                "export" => AuthorExport(rest),
                _ => throw new CliException($"unknown entail author verb '{verb}'"),
            };
        }
        catch (AuthorException e)
        {
            Console.Error.WriteLine($"{e.Fault}: {e.Message}");
            return e.Fault switch
            {
                AuthorFault.InvalidContract or AuthorFault.UnsupportedSyntax or AuthorFault.TypeError => 2,
                AuthorFault.BudgetExhausted => 4,
                AuthorFault.Cancelled => 5,
                _ => 6,
            };
        }
    }

    private static int AuthorValidate(string[] args)
    {
        string path = Arg(args, 0) ?? throw new CliException("entail author validate needs a contract file");
        var problems = new List<string>();
        var contract = AuthorContract.TryParse(File.ReadAllText(path), problems);
        if (contract is null)
        {
            foreach (var p in problems)
                Console.Error.WriteLine(p);
            return 2;
        }
        Console.WriteLine($"{contract.Id}: {contract.Inputs.Count} input(s), {AuthorDomain.Size(contract.InputTypes)} tuple(s), {contract.Operations.Count} operation(s)");
        Console.WriteLine($"digest {contract.Digest}");
        Console.WriteLine($"program name {AuthorLowering.ProgramName(contract)}");
        return 0;
    }

    private static int AuthorRun(string[] args, bool resume)
    {
        string dir, contractText;
        if (resume)
        {
            dir = Path.GetFullPath(Arg(args, 0) ?? throw new CliException("entail author resume needs a run directory"));
            contractText = File.ReadAllText(Path.Combine(dir, AuthorRunner.ContractFile));
        }
        else
        {
            string path = Arg(args, 0) ?? throw new CliException("entail author run needs a contract file");
            dir = Path.GetFullPath(OptionValue(args, "--run") ?? throw new CliException("entail author run needs --run <dir>"));
            if (File.Exists(Path.Combine(dir, AuthorRunner.ManifestFile)))
                throw new CliException($"{dir} already holds a run: use 'entail author resume {dir}'");
            contractText = File.ReadAllText(path);
        }
        var contract = AuthorContract.Parse(contractText);
        var options = new AuthorRunOptions
        {
            Search = OptionValue(args, "--search") ?? (resume ? ManifestString(dir, "search") : null) ?? "on-failure",
            Catalogue = OptionValue(args, "--catalogue") ?? (resume ? ManifestString(dir, "catalogue") : null) ?? "all",
            Tokenizer = OptionValue(args, "--tokenizer") is { } t ? Path.GetFullPath(t) : null,
            Seed = IntOption(args, "--seed", 1234),
            KeepText = !HasOption(args, "--no-text"),
            Build = typeof(Program).Assembly.GetName().Version?.ToString() ?? "",
        };
        if (options.Search is not ("off" or "on-failure" or "only"))
            throw new CliException("--search must be off, on-failure or only");
        if (options.Catalogue is not ("all" or "typed"))
            throw new CliException("--catalogue must be all or typed");
        using var proposer = AuthorProposerFrom(args, options);
        using var cancel = new CancellationTokenSource();
        Console.CancelKeyPress += (_, e) =>
        {
            e.Cancel = true;
            cancel.Cancel();
        };
        var outcome = AuthorRunner.RunAsync(contract, proposer.Proposer, options, dir, Console.WriteLine, cancel.Token).GetAwaiter().GetResult();
        Console.WriteLine($"{outcome.Status}: {outcome.Message}");
        Console.WriteLine($"run: {dir}");
        return outcome.ExitCode;
    }

    private static string? ManifestString(string dir, string key)
    {
        string path = Path.Combine(dir, AuthorRunner.ManifestFile);
        return File.Exists(path) ? (string?)JsonNode.Parse(File.ReadAllText(path))?[key] : null;
    }

    private sealed class ProposerHandle(IAuthorProposer proposer) : IDisposable
    {
        public IAuthorProposer Proposer { get; } = proposer;

        public void Dispose() => (Proposer as IDisposable)?.Dispose();
    }

    private static ProposerHandle AuthorProposerFrom(string[] args, AuthorRunOptions options)
    {
        if (OptionValue(args, "--responses") is { } responses)
            return new ProposerHandle(AuthorReplayProposer.FromJsonl(File.ReadAllText(responses)));
        if (OptionValue(args, "--server") is { } server)
        {
            string model = OptionValue(args, "--model") ?? throw new CliException("--server needs --model <id>");
            string? key = OptionValue(args, "--api-key") ?? Environment.GetEnvironmentVariable("AMQL_API_KEY");
            return new ProposerHandle(new AuthorChatProposer(server, model, key, IntOption(args, "--max-tokens", 512), options.Seed));
        }
        if (options.Search == "only")
            return new ProposerHandle(new AuthorReplayProposer([]));
        throw new CliException("give a proposer: --responses <file.jsonl> or --server <url> --model <id> (or --search only, for search alone)");
    }

    private static int AuthorVerify(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("entail author verify needs a run directory");
        string? tokenizer = OptionValue(args, "--tokenizer") is { } t ? Path.GetFullPath(t) : null;
        var (contract, composed, q, catalogue) = AuthorRunner.Reverify(dir, tokenizer);
        Console.WriteLine($"{contract.Id}: {catalogue.Count} operation(s) re-verified; plan {composed.Plan?.Key}");
        Console.WriteLine(q.ToJson().ToJsonString(AuthorJson));
        return q.Passed ? 0 : 6;
    }

    private static int AuthorExport(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("entail author export needs a run directory");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("entail author export needs --out <new dir>");
        string? tokenizer = OptionValue(args, "--tokenizer") is { } t ? Path.GetFullPath(t) : null;
        var export = AuthorRunner.Export(dir, outDir, tokenizer);
        Console.WriteLine($"exported {(string?)export["program"]} to {Path.GetFullPath(outDir)}{(tokenizer is null ? " (program only: give --tokenizer for an adapter)" : " as an adapter")}");
        Console.WriteLine("not loaded or registered anywhere; training hand-off: structured-only");
        return 0;
    }
}
