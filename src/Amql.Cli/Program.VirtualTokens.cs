using System.Text.Json;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// virtual-tokens show|run|bake|unbake|default: prompt- and prefix-tuning adapters (docs/prompt-prefix-tuning.md).

internal static partial class Program
{
    private static int VirtualTokensCommand(string[] args)
    {
        string? sub = Arg(args, 0);
        var rest = args.Length > 0 ? args[1..] : args;
        return sub switch
        {
            "show" => VirtualTokensShow(rest),
            "run" => VirtualTokensRun(rest),
            "bake" => VirtualTokensBake(rest),
            "unbake" => VirtualTokensUnbake(rest),
            "default" => VirtualTokensDefault(rest),
            _ => throw new CliException("virtual-tokens show|run|bake|unbake|default (see amql-cli help)"),
        };
    }

    private static VirtualTokenAdapter LoadVirtual(string dir)
    {
        try
        {
            return VirtualTokenAdapter.Load(dir);
        }
        catch (InvalidDataException e)
        {
            throw new CliException(e.Message);
        }
    }

    private static int VirtualTokensShow(string[] args)
    {
        string dir = FirstPositional(args) ?? throw new CliException("virtual-tokens show <adapter-dir>");
        var a = LoadVirtual(dir);
        Console.WriteLine($"format:    {a.Format}");
        Console.WriteLine($"tokens:    {a.Tokens} virtual tokens before the prompt");
        Console.WriteLine($"model:     {a.BaseModel ?? "(not recorded)"}, hidden size {a.Hidden}, {a.LayerCount} layers");
        if (a.Tuning == VirtualTuning.Prefix)
        {
            Console.WriteLine($"layers:    {string.Join(", ", a.Layers.Select(l => $"{l.Layer} ({l.KvDim})"))}");
        }
        Console.WriteLine($"sha256:    {a.Fingerprint}");
        if (a.Trained is { } t)
        {
            Console.WriteLine($"trained:   {t.ToJsonString()}");
        }
        return 0;
    }

    private static int VirtualTokensRun(string[] args)
    {
        var positionals = Positionals(args, "--prompt", "--max-tokens", "--component", "--tokenizer", "--model-dir");
        string containerDir = positionals.Length > 0 ? positionals[0] : throw new CliException("virtual-tokens run <container> [<adapter-dir>] --prompt \"<text>\"");
        string prompt = OptionValue(args, "--prompt") ?? throw new CliException("virtual-tokens run needs --prompt \"<text>\"");
        int maxTokens = IntOption(args, "--max-tokens", 64);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        VirtualTokenAdapter? adapter = positionals.Length > 1 ? LoadVirtual(positionals[1])
            : HasOption(args, "--no-default") ? null
            : VirtualTokenDefaults.Default(containerDir);
        if (adapter?.Refusal(plan, container.Index.Model) is { } why)
        {
            throw new CliException($"virtual-token adapter '{adapter.Name}': {why}");
        }
        string tokenizerDir = ResolveTokenizerDir(containerDir, args);
        var tokenizer = Tokenizer(tokenizerDir);
        int? eos = EosToken(tokenizerDir);
        using var session = new DecodeSession(plan, store) { VirtualTokens = adapter };
        var ids = tokenizer.EncodeToIds(prompt).ToArray();
        if (ids.Length == 0)
        {
            throw new CliException("--prompt has no tokens");
        }
        Console.Error.WriteLine(adapter is null ? "virtual:   none (the model alone)" : $"virtual:   {adapter.Format} '{adapter.Name}', {adapter.Tokens} tokens");
        var logits = session.Prefill(ids);
        var output = new List<int>();
        for (int i = 0; i < maxTokens; i++)
        {
            int next = Sampler.ArgMax(logits);
            if (next == eos)
            {
                break;
            }
            output.Add(next);
            logits = session.Step(next);
        }
        Console.WriteLine(tokenizer.DecodeText(output));
        return 0;
    }

    private static int VirtualTokensBake(string[] args)
    {
        var positionals = Positionals(args, "--name", "--component");
        if (positionals.Length < 2)
        {
            throw new CliException("virtual-tokens bake <adapter-dir> <container> [--name <n>] [--no-default]");
        }
        string adapterDir = positionals[0], containerDir = positionals[1];
        string name = OptionValue(args, "--name") ?? Path.GetFileName(Path.GetFullPath(adapterDir).TrimEnd('/', '\\'));
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        bool makeDefault = !HasOption(args, "--no-default");
        string to;
        try
        {
            to = VirtualTokenDefaults.Bake(adapterDir, containerDir, name, plan, container.Index.Model, makeDefault);
        }
        catch (Exception e) when (e is InvalidDataException or ArgumentException)
        {
            throw new CliException(e.Message);
        }
        Console.WriteLine($"baked:     '{name}' into {to}" + (makeDefault
            ? "; it is the container's default, put before every prompt of a session on it that chooses no other ('virtual-tokens default <container> none' stops that)"
            : "; not the default (carried only)"));
        return 0;
    }

    private static int VirtualTokensUnbake(string[] args)
    {
        var positionals = Positionals(args);
        if (positionals.Length < 2)
        {
            throw new CliException("virtual-tokens unbake <container> <name>");
        }
        if (!VirtualTokenDefaults.Unbake(positionals[0], positionals[1]))
        {
            string held = string.Join(", ", VirtualTokenDefaults.List(positionals[0]));
            throw new CliException($"{positionals[0]} holds no baked virtual-token adapter '{positionals[1]}' (it holds: {(held.Length > 0 ? held : "none")})");
        }
        Console.WriteLine($"unbaked:   '{positionals[1]}' taken out of {positionals[0]}");
        return 0;
    }

    private static int VirtualTokensDefault(string[] args)
    {
        var positionals = Positionals(args);
        if (positionals.Length < 2)
        {
            throw new CliException("virtual-tokens default <container> <name>|none");
        }
        string? name = positionals[1] == "none" ? null : positionals[1];
        try
        {
            VirtualTokenDefaults.SetDefault(positionals[0], name);
        }
        catch (InvalidDataException e)
        {
            throw new CliException(e.Message);
        }
        Console.WriteLine(name is null ? $"default:   none; {positionals[0]} puts no virtual tokens before prompts" : $"default:   '{name}'");
        return 0;
    }
}
