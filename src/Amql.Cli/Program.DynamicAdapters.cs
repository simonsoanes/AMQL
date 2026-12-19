using Amql.Inference;

namespace Amql.Cli;

// ── dynamic-adapters: the store of dynamically learned adapters, and the offline bake ─────────

internal static partial class Program
{
    private static int DynamicAdaptersCommand(string[] args)
    {
        string sub = Arg(args, 0) ?? throw new CliException("dynamic-adapters needs a subcommand: status or bake");
        return sub switch
        {
            "status" => DynamicAdaptersStatus(args[1..]),
            "bake" => DynamicAdaptersBake(args[1..]),
            _ => throw new CliException($"unknown dynamic-adapters subcommand '{sub}' (status, bake)"),
        };
    }

    private static int DynamicAdaptersStatus(string[] args)
    {
        string root = Arg(args, 0) is { } r && !r.StartsWith("--", StringComparison.Ordinal) ? r
            : OptionValue(args, "--root") ?? throw new CliException("dynamic-adapters status needs the model's dynamic-adapters folder: amql-cli dynamic-adapters status <root> [--json]");
        return DynamicBake.Status(root, HasOption(args, "--json"), Console.Out);
    }

    private static int DynamicAdaptersBake(string[] args)
    {
        string containerDir = Arg(args, 0) is { } c && !c.StartsWith("--", StringComparison.Ordinal) ? c
            : throw new CliException("dynamic-adapters bake needs a container directory: amql-cli dynamic-adapters bake <container-dir> --root <dynamic-adapters-dir>");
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
            Steps = IntOption(args, "--steps", 60),
            BatchSize = IntOption(args, "--batch", 0),
            EvalEvery = IntOption(args, "--eval-every", 10),
            GradChecks = IntOption(args, "--grad-checks", 0),
            Seed = IntOption(args, "--seed", 1234),
            Device = HasOption(args, "--device"),
            MinPass = DoubleOption(args, "--min-pass", 0.9),
            MinTail = DoubleOption(args, "--min-tail", 0.9),
            DryRun = HasOption(args, "--dry-run"),
            Force = HasOption(args, "--force"),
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
}
