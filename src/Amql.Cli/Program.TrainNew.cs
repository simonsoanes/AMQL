using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf.Datasets;
using Amql.Hf;
using Amql.Hf.TokenizerBuild;
using Amql.Inference;
using Amql.Merge;

namespace Amql.Cli;

// ── train --new: create the model, then train it, in one command ──────────
// docs/training.md, "From scratch". The creation is ModelInitializer's (create-model's): the spec is
// read here, the tokenizer named (or generated from the data), the container written at <out>/model,
// and the record of it — spec, seed, where the tokenizer came from — into run.json, so a resume
// continues the run and never creates again.

internal static partial class Program
{
    /// <summary>
    /// Creates the model a <c>train --new</c> run trains: the container at <paramref name="outDir"/>/model from the
    /// spec file, its weights a function of <c>--seed</c>, and the tokenizer the spec names, the command names, or
    /// one generated from the training data. Returns the container's path and the <c>run.json</c> "created" record.
    /// </summary>
    private static (string ContainerDir, JsonObject Created) TrainNewModel(string[] args, string specPath, string outDir)
    {
        if (TensorParallelRequested(args))
        {
            throw new CliException("--new is one node: create the model first (amql-cli create-model …, a tokenizer with --apply) " +
                                   "and train it across nodes");
        }
        var (spec, vocabGiven, specTokenizer, normalised) = ParseNewSpec(specPath);
        string containerDir = Path.Combine(outDir, "model");
        string runFile = Path.Combine(outDir, "run.json");
        int seed = IntOption(args, "--seed", 1234);

        // A run that died before its first checkpoint may have created the model already. The same spec and
        // seed would write the same weights, so the model is used as it is, not created over. (The recorded
        // spec holds the resolved vocabulary; a freshly parsed one does not yet, so it is dropped for the
        // comparison.)
        if (Directory.Exists(containerDir))
        {
            if (File.Exists(runFile) && JsonNode.Parse(File.ReadAllText(runFile))?["created"] is JsonObject saved &&
                (int?)saved["seed"] == seed &&
                JsonNode.DeepEquals(SpecWithoutVocab(saved["spec"]?.AsObject()),
                    SpecWithoutVocab(JsonNode.Parse(normalised.ToJsonString())!.AsObject())))
            {
                Console.WriteLine($"created:  {containerDir}, by this run's earlier attempt (it never checkpointed); used as it is");
                return (containerDir, saved);
            }
            throw new CliException($"{containerDir} already exists but no run of it is recorded: choose another --out, or move it away");
        }

        // The tokenizer: the one the command names (--tokenizer), the one the spec names, or one generated
        // from the training data (docs/tokenizer-generator.md) into <out>/tokenizer.
        string? given = TokenizerDir(args);
        string? fromSpec = specTokenizer is null ? null
            : Path.GetFullPath(Path.Combine(Path.GetDirectoryName(Path.GetFullPath(specPath))!, specTokenizer));
        if (given is not null && fromSpec is not null &&
            !string.Equals(Path.GetFullPath(given), fromSpec, StringComparison.OrdinalIgnoreCase))
        {
            throw new CliException($"--tokenizer {given} and the spec's tokenizer '{specTokenizer}' disagree: give one of them");
        }
        string tokenizerDir;
        string tokenizerSource;
        bool tokenizerGiven = given is not null || fromSpec is not null;
        if (tokenizerGiven)
        {
            tokenizerDir = given ?? fromSpec!;
            tokenizerSource = $"given: {Path.GetFullPath(tokenizerDir)}";
            if (!File.Exists(Path.Combine(tokenizerDir, "tokenizer.json")))
            {
                throw new CliException($"the tokenizer directory '{tokenizerDir}' has no tokenizer.json");
            }
        }
        else
        {
            tokenizerDir = Path.Combine(outDir, "tokenizer");
            tokenizerSource = "generated from the training data";
            TrainNewTokenizer(args, spec, vocabGiven, tokenizerDir);
        }

        // The size the model is created at: the tokenizer's. A given tokenizer must agree with the spec's
        // vocab; a generated one aimed at it (the spec's vocab is its target), and stops where the data ends.
        int vocab = CreateModelVocabOf(tokenizerDir);
        if (tokenizerGiven && vocabGiven is { } asked && asked != vocab)
        {
            throw new CliException($"the spec's vocab {asked} and the tokenizer's {vocab} disagree: give one of them");
        }
        spec = spec with { VocabSize = vocab };
        normalised["vocab"] = vocab;
        ModelInitializer.Create(spec, containerDir, seed);
        foreach (string name in TokenizerRemap.TokenizerFiles.Append("chat_template.jinja").Append("generation_config.json"))
        {
            if (File.Exists(Path.Combine(tokenizerDir, name)))
            {
                File.Copy(Path.Combine(tokenizerDir, name), Path.Combine(containerDir, name));
            }
        }
        Console.WriteLine($"created:  {containerDir} ({spec.NumLayers}L × {spec.HiddenSize}H, {spec.NumQHeads}Q/{spec.NumKvHeads}KV " +
                          $"heads × {spec.HeadDim}D, vocab {vocab}, context {spec.ContextLength}, {(spec.TieEmbeddings ? "tied" : "untied")}), " +
                          $"from {specPath}, seed {seed}");
        Console.WriteLine($"init:     Xavier-uniform, o_proj and down_proj scaled by 1/sqrt(2×{spec.NumLayers}); norm weights 1.0");
        var created = new JsonObject
        {
            ["seed"] = seed,
            ["spec"] = normalised,
            ["tokenizer"] = tokenizerSource,
            ["init"] = "xavier-uniform (o_proj and down_proj scaled by 1/sqrt(2×layers)); norm weights 1.0",
        };
        return (containerDir, created);
    }

    /// <summary>A spec record without its "vocab" member — the one member a freshly parsed spec does not
    /// carry yet (the tokenizer resolves it when the model is created).</summary>
    private static JsonObject? SpecWithoutVocab(JsonObject? spec)
    {
        if (spec is null)
        {
            return null;
        }
        var copy = (JsonObject)spec.DeepClone()!;
        copy.Remove("vocab");
        return copy;
    }

    /// <summary>Generates the tokenizer a <c>--new</c> run needs from its training data, into
    /// <paramref name="tokenizerDir"/>: a finished generation is used as it is, a partial one resumed, and
    /// the spec's vocab (when given) is the target size; otherwise the sweet spot for the model the spec describes.</summary>
    private static void TrainNewTokenizer(string[] args, ModelSpec spec, int? vocabGiven, string tokenizerDir)
    {
        var data = RepeatedValues(args, "--data");
        if (data.Count == 0)
        {
            throw new CliException("train requires '--data <file>' (a model created with --new has its tokenizer made from it when neither " +
                                   "--tokenizer nor the spec's \"tokenizer\" names one)");
        }
        foreach (string file in data)
        {
            if (!DataFiles.Exists(file))
            {
                throw new CliException($"--data {file}: no such file");
            }
        }
        if (File.Exists(Path.Combine(tokenizerDir, "tokenizer.json")))
        {
            Console.WriteLine($"tokenizer: {tokenizerDir} was already generated; used as it is");
            return;
        }
        bool partial = File.Exists(Path.Combine(tokenizerDir, TokenizerGenerator.LogFile));
        CliProgress.Phase("tokenizer");
        var tokenizerSpec = new TokenizerSpec { Vocab = vocabGiven };
        var model = TokenizerModelFacts.FromNumbers(spec.HiddenSize, TrainNewBodyParams(spec), null, !spec.TieEmbeddings, spec.ContextLength);
        try
        {
            var result = TokenizerGenerator.Run(partial ? null : tokenizerSpec, data, null, new TokenizerRunOptions
            {
                RunDir = tokenizerDir,
                Resume = partial,
                Model = model,
                OnEvent = e => TokenizerEventLine(e, json: false),
                OnReading = (_, bytes) => CliProgress.Advance(bytes),
            });
            Console.WriteLine($"tokenizer: generated from the data: {result.Vocab} tokens, {result.BytesPerToken:0.000} bytes a token, " +
                              $"{result.Seconds:0.0} s ({result.StoppedBecause})");
            CliProgress.Complete($"{result.Vocab} tokens");
        }
        catch (TokenizerException e)
        {
            throw new CliException(e.Message);
        }
    }

    /// <summary>The body parameters of a created model, as the tokenizer's estimates count them: every weight
    /// but the embedding (and an untied head) — the projections, the feed-forward, the norms.</summary>
    private static long TrainNewBodyParams(ModelSpec spec)
    {
        long qDim = (long)spec.NumQHeads * spec.HeadDim, kvDim = (long)spec.NumKvHeads * spec.HeadDim;
        long layer = 2 * qDim * spec.HiddenSize + 2 * kvDim * spec.HiddenSize +
                     3 * (long)spec.IntermediateSize * spec.HiddenSize + 4 * spec.HiddenSize;
        return spec.NumLayers * layer + spec.HiddenSize;   // + the final norm
    }

    /// <summary>Whether the plan routes experts (MoE): a from-scratch run of one is told at start-up that the
    /// router's choice is not differentiated and no load-balancing loss exists (docs/training.md, "From scratch").</summary>
    internal static bool HasRoutedExperts(ComponentOpPlan plan) =>
        plan.Layers.Any(l => l.Ffn?.Routed is not null);

    // ── the spec file ────────────────────────────────────────────────────

    private static readonly string[] NewSpecKeys =
    [
        "name", "family", "hidden", "layers", "heads", "kv-heads", "head-dim", "intermediate", "vocab",
        "context", "norm-eps", "untied", "layer-types", "tokenizer",
    ];

    /// <summary>
    /// The architecture description <c>--new</c> reads: a JSON object whose members are create-model's options
    /// (kebab-case, all optional, the same defaults), plus "tokenizer" (a directory, relative to the spec file).
    /// "layer-types" is one value or a list, repeated to "layers"; "vocab" is the size to create at — with a
    /// tokenizer it must agree, with one generated it is the target. Unknown members are refused by name.
    /// Returns the spec (vocabulary 0 until resolved against the tokenizer), the vocabulary asked for, the
    /// tokenizer the spec names, and the spec as normalised JSON (for run.json).
    /// </summary>
    private static (ModelSpec Spec, int? Vocab, string? Tokenizer, JsonObject Normalised) ParseNewSpec(string path)
    {
        if (!File.Exists(path))
        {
            throw new CliException($"--new {path}: no such file");
        }
        JsonNode? parsed;
        try
        {
            parsed = JsonNode.Parse(File.ReadAllText(path));
        }
        catch (JsonException e)
        {
            throw new CliException($"--new {path}: not JSON ({e.Message})");
        }
        if (parsed is not JsonObject root)
        {
            throw new CliException($"--new {path}: not a JSON object");
        }
        foreach (var member in root)
        {
            if (member.Key is not null && !NewSpecKeys.Contains(member.Key))
            {
                throw new CliException($"--new {path}: '{member.Key}' is not a member of a model spec ({string.Join(", ", NewSpecKeys)})");
            }
        }
        string Text(string key)
        {
            return root[key] is JsonValue v && v.TryGetValue<string>(out string? s) && s is not null
                ? s
                : throw new CliException($"--new {path}: '{key}' must be text");
        }
        string Str(string key, string fallback) => root[key] is null ? fallback : Text(key);
        int Num(string key, int fallback)
        {
            if (root[key] is not { } v)
            {
                return fallback;
            }
            return v is JsonValue number && number.TryGetValue<int>(out int n) && n > 0
                ? n
                : throw new CliException($"--new {path}: '{key}' must be a whole number above 0");
        }
        bool Untied()
        {
            if (root["untied"] is not { } v)
            {
                return false;
            }
            return v is JsonValue b && b.TryGetValue<bool>(out bool value)
                ? value
                : throw new CliException($"--new {path}: 'untied' must be true or false");
        }
        int? Vocab()
        {
            if (root["vocab"] is not { } v)
            {
                return null;
            }
            return v is JsonValue number && number.TryGetValue<int>(out int n) && n > 0
                ? n
                : throw new CliException($"--new {path}: 'vocab' must be a whole number above 0 (or left out: the tokenizer's size, or its target)");
        }

        bool untied = Untied();
        int layers = Num("layers", 12);
        var layerTypes = NewSpecLayerTypes(root["layer-types"], layers, path);
        int? vocab = Vocab();
        string? tokenizer = root["tokenizer"] is null ? null
            : Text("tokenizer") is { Length: > 0 } dir ? dir
            : throw new CliException($"--new {path}: 'tokenizer' must be a directory's path");
        double eps = root["norm-eps"] is null ? 1e-5 : NormEpsOf(root["norm-eps"], path);

        var spec = new ModelSpec(
            ModelName: Str("name", "untitled-model"),
            Family: Str("family", "qwen3_5"),
            HiddenSize: Num("hidden", 768),
            NumLayers: layers,
            NumQHeads: Num("heads", 12),
            NumKvHeads: Num("kv-heads", 2),
            HeadDim: Num("head-dim", 64),
            IntermediateSize: Num("intermediate", 2048),
            VocabSize: vocab ?? 0,
            ContextLength: Num("context", 2048),
            NormEps: eps,
            TieEmbeddings: !untied,
            LayerTypes: layerTypes);
        var normalised = new JsonObject
        {
            ["name"] = spec.ModelName,
            ["family"] = spec.Family,
            ["hidden"] = spec.HiddenSize,
            ["layers"] = spec.NumLayers,
            ["heads"] = spec.NumQHeads,
            ["kv-heads"] = spec.NumKvHeads,
            ["head-dim"] = spec.HeadDim,
            ["intermediate"] = spec.IntermediateSize,
            ["context"] = spec.ContextLength,
            ["norm-eps"] = spec.NormEps,
            ["untied"] = untied,
            ["layer-types"] = new JsonArray(layerTypes.Select(t => (JsonNode)t).ToArray()),
            // "vocab" joins once the tokenizer resolves it (TrainNewModel).
        };
        return (spec, vocab, tokenizer, normalised);
    }

    private static double NormEpsOf(JsonNode? v, string path)
    {
        return v is JsonValue number && number.TryGetValue<double>(out double e) && e > 0 && e < 1
            ? e
            : throw new CliException($"--new {path}: 'norm-eps' must be a number between 0 and 1");
    }

    /// <summary>"layer-types" as create-model takes it: one value or a list, repeated to
    /// <paramref name="layers"/>; more entries than layers is refused.</summary>
    private static List<string> NewSpecLayerTypes(JsonNode? node, int layers, string path)
    {
        var given = node switch
        {
            null => new List<string>(),
            JsonValue value => new List<string> { (string?)value ?? throw new CliException($"--new {path}: 'layer-types' must be a value or a list") },
            JsonArray array => array.Select(t => (string?)t ?? throw new CliException($"--new {path}: 'layer-types' must hold text")).ToList(),
            _ => throw new CliException($"--new {path}: 'layer-types' must be a value or a list"),
        };
        if (given.Count == 0)
        {
            return Enumerable.Repeat("full_attention", layers).ToList();
        }
        foreach (string type in given)
        {
            if (type is not ("full_attention" or "linear_attention"))
            {
                throw new CliException($"--new {path}: layer type '{type}' is not one this creates (full_attention or linear_attention)");
            }
        }
        if (given.Count > layers)
        {
            throw new CliException($"--new {path}: layer-types has {given.Count} entries but the model has {layers} layers");
        }
        var result = new List<string>(layers);
        while (result.Count < layers)
        {
            result.AddRange(given);
        }
        return result.Take(layers).ToList();
    }
}
