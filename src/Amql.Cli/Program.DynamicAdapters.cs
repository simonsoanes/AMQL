using System.Text.Json.Nodes;
using Amql.Inference;

namespace Amql.Cli;

// ── dynamic-adapters: the store of dynamically learned adapters, and the bake (offline, or on a server) ─────────

internal static partial class Program
{
    private static int DynamicAdaptersCommand(string[] args)
    {
        string sub = Arg(args, 0) ?? throw new CliException("dynamic-adapters needs a subcommand: status, bake, activate or delete");
        return sub switch
        {
            "status" => DynamicAdaptersStatus(args[1..]),
            "bake" => DynamicAdaptersBake(args[1..]),
            "activate" => DynamicAdaptersActivate(args[1..]),
            "delete" => DynamicAdaptersDelete(args[1..]),
            _ => throw new CliException($"unknown dynamic-adapters subcommand '{sub}' (status, bake, activate, delete)"),
        };
    }

    private static int DynamicAdaptersStatus(string[] args)
    {
        if (OptionValue(args, "--server") is { } server)
        {
            using var http = DynamicBakeClient.Http(server, OptionValue(args, "--api-key") ?? Environment.GetEnvironmentVariable("AMQL_API_KEY"));
            return DynamicBakeClient.Status(http, ServerModel(args, "status"), HasOption(args, "--json"), Console.Out);
        }
        string root = Arg(args, 0) is { } r && !r.StartsWith("--", StringComparison.Ordinal) ? r
            : OptionValue(args, "--root") ?? throw new CliException("dynamic-adapters status needs the model's dynamic-adapters folder: amql-cli dynamic-adapters status <root> [--json], or --server <url> --model <id>");
        return DynamicBake.Status(root, HasOption(args, "--json"), Console.Out);
    }

    private static int DynamicAdaptersBake(string[] args)
    {
        if (OptionValue(args, "--server") is { } server)
        {
            return DynamicAdaptersBakeOnServer(server, args);
        }
        string containerDir = Arg(args, 0) is { } c && !c.StartsWith("--", StringComparison.Ordinal) ? c
            : throw new CliException("dynamic-adapters bake needs a container directory: amql-cli dynamic-adapters bake <container-dir> --root <dynamic-adapters-dir>, " +
                                     "or --server <url> --model <id> to bake on a server");
        string root = OptionValue(args, "--root")
            ?? throw new CliException("dynamic-adapters bake needs --root <dir>: the model's dynamic-adapters folder (the server prints it)");
        string tokenizerDir = ResolveTokenizerDir(containerDir, args);
        var tokenizer = Tokenizer(tokenizerDir);
        double holdout = DoubleOption(args, "--holdout", 0.2);
        if (holdout is < 0 or >= 1)
        {
            throw new CliException($"--holdout {holdout} is outside [0, 1)");
        }
        var settings = new DynamicBakeSettings
        {
            ContainerDir = containerDir,
            Root = root,
            TokenizerDir = OptionValue(args, "--tokenizer") ?? OptionValue(args, "--model-dir"),
            StopTokens = ResolveStopTokens(tokenizerDir, tokenizer),
            Prefix = OptionValue(args, "--prefix"),
            MinSeen = IntOption(args, "--min-seen", 20),
            Holdout = holdout,
            MaxPerScenario = IntOption(args, "--max-per-scenario", 24),
            MaxTokens = IntOption(args, "--max-tokens", 4096),
            Layers = OptionValue(args, "--layers") is { } layers ? ParseIntList(layers, Array.Empty<int>()) : null,
            Rank = IntOption(args, "--rank", 8),
            Alpha = DoubleOption(args, "--alpha", 16),
            LearningRate = DoubleOption(args, "--lr", 2e-3),
            Steps = IntOption(args, "--steps", 120),
            BatchSize = IntOption(args, "--batch", 0),
            EvalEvery = IntOption(args, "--eval-every", 10),
            StopMargin = DoubleOption(args, "--stop-margin", 0.03),
            EarlyStop = !HasOption(args, "--no-early-stop"),
            GradChecks = IntOption(args, "--grad-checks", 0),
            Seed = IntOption(args, "--seed", 1234),
            SolveMode = OptionValue(args, "--solve"),
            SolveLambda = DoubleOption(args, "--solve-lambda", 1e-3),
            SolveReplyWeight = DoubleOption(args, "--solve-reply-weight", 1.0),
            SolveSuffixRows = HasOption(args, "--solve-suffix"),
            SolveUnitA = HasOption(args, "--solve-unit-a"),
            Device = HasOption(args, "--device"),
            MinPass = DoubleOption(args, "--min-pass", 0.9),
            MinTail = DoubleOption(args, "--min-tail", 0.9),
            DryRun = HasOption(args, "--dry-run"),
            Force = HasOption(args, "--force"),
            Activate = !HasOption(args, "--no-activate"),
            KeepRun = HasOption(args, "--keep-run"),
            Component = OptionValue(args, "--component") ?? "target",
            WorkingSet = OptionValue(args, "--weights") switch
            {
                null => null,
                "f32" or "fp32" => WeightWorkingSet.ResidentF32,
                "stored" or "lean" => WeightWorkingSet.Lean,
                var other => throw new CliException($"unknown --weights '{other}' for dynamic-adapters bake: f32 (resident, exact) or stored (lean, as stored)"),
            },
        };
        return DynamicBake.Bake(settings, Console.Out);
    }

    // The bake run by a server on the model it serves: the options as the route takes them, the scope as --prefix (a
    // hash or "all") or --system/--system-file with --tools-file (the system prompt and tools a request sends).
    private static int DynamicAdaptersBakeOnServer(string server, string[] args)
    {
        string model = ServerModel(args, "bake");
        foreach (string offline in new[] { "--root", "--device", "--weights", "--keep-run", "--grad-checks", "--component", "--tokenizer", "--seed", "--no-activate" })
        {
            if (HasOption(args, offline) || OptionValue(args, offline) is not null)
            {
                throw new CliException($"{offline} is for the offline bake: a server's bake runs on the engine it serves from");
            }
        }
        var body = new JsonObject();
        void Number(string option, string name, bool whole)
        {
            if (OptionValue(args, option) is not null)
            {
                body[name] = whole ? IntOption(args, option, 0) : DoubleOption(args, option, 0);
            }
        }
        if (OptionValue(args, "--prefix") is { } prefix)
        {
            body["prefix"] = prefix;
        }
        string? system = OptionValue(args, "--system") ?? (OptionValue(args, "--system-file") is { } sf ? File.ReadAllText(sf) : null);
        if (system is not null)
        {
            body["system"] = system;
        }
        if (OptionValue(args, "--tools-file") is { } tf)
        {
            body["tools"] = JsonNode.Parse(File.ReadAllText(tf)) switch
            {
                JsonArray a => a,
                JsonObject o when o["tools"] is JsonArray a => a.DeepClone(),
                _ => throw new CliException($"{tf} holds neither a list of tools nor an object with 'tools'"),
            };
        }
        Number("--min-seen", "min_seen", true);
        Number("--holdout", "holdout", false);
        Number("--max-per-scenario", "max_per_scenario", true);
        Number("--max-tokens", "max_tokens", true);
        if (OptionValue(args, "--layers") is { } layers)
        {
            body["layers"] = new JsonArray(ParseIntList(layers, Array.Empty<int>()).Select(l => (JsonNode?)l).ToArray());
        }
        Number("--rank", "rank", true);
        Number("--alpha", "alpha", false);
        Number("--lr", "lr", false);
        Number("--steps", "steps", true);
        Number("--batch", "batch", true);
        Number("--eval-every", "eval_every", true);
        Number("--min-pass", "min_pass", false);
        Number("--min-tail", "min_tail", false);
        Number("--stop-margin", "stop_margin", false);
        if (HasOption(args, "--no-early-stop"))
        {
            body["early_stop"] = false;
        }
        if (HasOption(args, "--force"))
        {
            body["force"] = true;
        }
        if (HasOption(args, "--dry-run"))
        {
            body["dry_run"] = true;
        }
        if (HasOption(args, "--activate"))
        {
            body["activate"] = true;
        }
        if (OptionValue(args, "--samples-file") is { } samplesFile)
        {
            body["samples_file"] = samplesFile;   // a saved sample set on the server (development only)
        }
        using var http = DynamicBakeClient.Http(server, OptionValue(args, "--api-key") ?? Environment.GetEnvironmentVariable("AMQL_API_KEY"));
        using var cancel = new CancellationTokenSource();
        ConsoleCancelEventHandler stop = (_, e) =>
        {
            e.Cancel = true;   // the bake on the server is cancelled, then the command ends
            cancel.Cancel();
        };
        Console.CancelKeyPress += stop;
        try
        {
            return DynamicBakeClient.Bake(http, model, body, Console.Out, cancel.Token);
        }
        finally
        {
            Console.CancelKeyPress -= stop;
        }
    }

    // A ready version put into service by the server that baked it.
    private static int DynamicAdaptersActivate(string[] args)
    {
        string server = OptionValue(args, "--server")
            ?? throw new CliException("dynamic-adapters activate needs --server <url> --model <id> --prefix <hash> [--version vNNNN]");
        string prefix = OptionValue(args, "--prefix") ?? throw new CliException("dynamic-adapters activate needs --prefix <hash>");
        using var http = DynamicBakeClient.Http(server, OptionValue(args, "--api-key") ?? Environment.GetEnvironmentVariable("AMQL_API_KEY"));
        return DynamicBakeClient.Activate(http, ServerModel(args, "activate"), prefix, OptionValue(args, "--version"), Console.Out);
    }

    // A prefix left unserved on a server, or with --purge every trace of it removed.
    private static int DynamicAdaptersDelete(string[] args)
    {
        string server = OptionValue(args, "--server")
            ?? throw new CliException("dynamic-adapters delete needs --server <url> --model <id> --prefix <hash> [--purge]");
        string prefix = OptionValue(args, "--prefix") ?? throw new CliException("dynamic-adapters delete needs --prefix <hash>");
        using var http = DynamicBakeClient.Http(server, OptionValue(args, "--api-key") ?? Environment.GetEnvironmentVariable("AMQL_API_KEY"));
        return DynamicBakeClient.Delete(http, ServerModel(args, "delete"), prefix, HasOption(args, "--purge"), HasOption(args, "--candidates"),
            HasOption(args, "--local"), Console.Out);
    }

    private static string ServerModel(string[] args, string sub) => OptionValue(args, "--model")
        ?? throw new CliException($"dynamic-adapters {sub} --server needs --model <id>: the model as the server serves it");
}
