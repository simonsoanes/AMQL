using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

using Amql.Hf;
using Amql.Hf.Bootstrap;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// bootstrap: support for an architecture this build has not seen. The source
// that defines the architecture (a transformers tree, or a checkpoint's own
// remote code) is read as text, a model on a running server answers a closed
// questionnaire about it, and the answers become an architecture definition
// the importer applies. No Python runs, and the model that reads the source
// has no tools: its replies are checked values, never instructions.
internal static partial class Program
{
    private const string BootstrapPassage =
        "The old lighthouse stood at the edge of the cliff, where the land fell away into the sea. Every evening the keeper climbed " +
        "the narrow stairs to light the lamp, and every morning he climbed them again to put it out. He had done this for thirty years, " +
        "and in all that time no ship had been lost on the rocks below. People in the village said that he could tell the weather from " +
        "the colour of the water, and that he knew the name of every boat that passed. When the storm came in the winter of that year, " +
        "it was the worst that anyone could remember. The wind tore the roofs from the houses and the waves broke over the harbour wall. " +
        "But the light did not go out, and in the morning the fishing boats came home one by one.";

    private static int Bootstrap(string[] args)
    {
        string[] valued =
        {
            "--source", "--endpoint", "--model", "--out", "--model-type", "--max-source-chars", "--max-tokens", "--retries",
            "--show-prompts", "--answers", "--encode", "--api-key-env", "--effort", "--plain", "--verify",
        };
        string? modelDir = FirstPositional(args, valued);
        string? modelType = OptionValue(args, "--model-type");
        if (HasOption(args, "--known"))
        {
            return BootstrapKnown(args);
        }
        if (OptionValue(args, "--verify") is { } verifyDir)
        {
            // The plain-English check alone, on a container already encoded.
            return BootstrapVerify(verifyDir) ? 0 : 1;
        }
        if (modelDir is null && modelType is null)
        {
            throw new CliException("bootstrap requires a checkpoint directory, or --model-type <type> to read a source tree alone");
        }

        JsonObject? root = null, text = null;
        IReadOnlyList<(string, long[])>? tensors = null;
        if (modelDir is not null)
        {
            if (!Directory.Exists(modelDir))
            {
                throw new CliException($"'{modelDir}' is not a checkpoint directory");
            }
            string configPath = Path.Combine(modelDir, "config.json");
            try
            {
                root = JsonNode.Parse(File.ReadAllText(configPath)) as JsonObject ?? throw new CliException($"'{configPath}' is not a JSON object");
            }
            catch (Exception e) when (e is IOException or JsonException)
            {
                throw new CliException($"cannot read '{configPath}': {e.Message}");
            }
            text = root["text_config"] as JsonObject ?? root;
            modelType ??= (text["model_type"] ?? root["model_type"])?.GetValue<string>()
                          ?? throw new CliException($"'{configPath}' states no model_type; give --model-type");
            using var inventory = HfInventory.Open(modelDir);
            tensors = inventory.TensorNames.Select(n => (n, inventory.Get(n).Shape)).ToList();
        }

        string sourceRoot = OptionValue(args, "--source") ?? modelDir
                            ?? throw new CliException("bootstrap --model-type requires --source <transformers source directory>");
        var definition = BootstrapOne(args, sourceRoot, modelType!, root, text, tensors, Console.Out, out var questionnaire);

        string outPath = OptionValue(args, "--out") ?? (modelDir is not null
            ? Path.Combine(modelDir, ArchitectureDefinition.CheckpointFile)
            : $"{modelType}.{ArchitectureDefinition.CheckpointFile}");
        PrintDefinition(definition, questionnaire);
        if (HasOption(args, "--dry-run"))
        {
            Console.WriteLine("dry run: nothing written.");
            return definition.Unserved.Count > 0 ? 1 : 0;
        }
        File.WriteAllText(outPath, definition.ToJson());
        Console.WriteLine($"wrote:        {outPath}");
        if (definition.Unserved.Count > 0)
        {
            Console.WriteLine("This architecture needs something this build has no operator for (listed above); it is not encoded.");
            return 1;
        }

        if (OptionValue(args, "--encode") is { } containerDir)
        {
            if (modelDir is null)
            {
                throw new CliException("--encode needs a checkpoint directory");
            }
            Console.WriteLine($"encoding '{modelDir}' → '{containerDir}' under the definition");
            var report = ModelToContainer.Encode(modelDir, containerDir, null,
                new ArchMapper.EncodeOptions { IncludeVision = !HasOption(args, "--no-vision"), Architecture = definition });
            Console.WriteLine($"encoded:      {report.Tensors} tensors, {FormatBytes(report.PayloadBytes)}");
            if (!HasOption(args, "--no-verify"))
            {
                return BootstrapVerify(containerDir) ? 0 : 1;
            }
        }
        else if (modelDir is not null)
        {
            Console.WriteLine(OptionValue(args, "--out") is { } elsewhere
                ? $"encode it with: amql-cli encode \"{modelDir}\" --out <container-dir> --architecture \"{elsewhere}\""
                : $"encode it with: amql-cli encode \"{modelDir}\" --out <container-dir>   (the definition beside the config is picked up)");
        }
        return 0;
    }

    private static void PrintDefinition(ArchitectureDefinition definition, ArchQuestionnaire questionnaire)
    {
        Console.WriteLine();
        Console.WriteLine($"architecture: {definition.ModelType}{(definition.ComputedAs is { } kin ? $", computed as {kin}" : "")}");
        foreach (var note in questionnaire.Notes)
        {
            Console.WriteLine($"  note:       {note}");
        }
        foreach (var (standard, actual) in definition.ConfigKeys)
        {
            Console.WriteLine($"  config:     {standard} is '{actual}'");
        }
        if (definition.Tensors is { } t)
        {
            Console.WriteLine($"  tensors:    layers '{t.Stack}.N', embedding '{t.Embedding}', final norm '{t.FinalNorm ?? "none"}', head '{t.Head ?? "tied"}'");
            foreach (var (role, stem) in t.Roles)
            {
                Console.WriteLine($"              {role,-14} {stem}");
            }
        }
        if (definition.Conventions.Count == 0 && definition.ComputedAs is not null)
        {
            Console.WriteLine($"  conventions: those of {definition.ComputedAs}");
        }
        else if (definition.Conventions.Count == 0)
        {
            Console.WriteLine("  conventions: the defaults (norm times w, unscaled embeddings, half-split rotary pairs, scores over the root of head_dim)");
        }
        foreach (var (fact, value) in definition.Conventions)
        {
            string where = definition.Evidence.TryGetValue("conventions." + fact, out var e) ? $"   {e.File}:{e.Line}  {e.Text}" : string.Empty;
            Console.WriteLine($"  convention: {fact} = {value?.ToJsonString()}{where}");
        }
        foreach (var what in definition.Unserved)
        {
            Console.WriteLine($"  NOT SERVED: {what}");
        }
    }

    /// <summary>Reads the source, asks the questionnaire and returns the definition.</summary>
    private static ArchitectureDefinition BootstrapOne(string[] args, string sourceRoot, string modelType, JsonObject? root, JsonObject? text,
        IReadOnlyList<(string, long[])>? tensors, TextWriter log, out ArchQuestionnaire questionnaire)
    {
        if (!Directory.Exists(sourceRoot))
        {
            throw new CliException($"--source '{sourceRoot}' is not a directory");
        }
        ArchSource source;
        try
        {
            using var rootDoc = root is null ? null : JsonDocument.Parse(root.ToJsonString());
            source = ArchSource.Load(sourceRoot, modelType, rootDoc?.RootElement, IntOption(args, "--max-source-chars", 120_000));
        }
        catch (ModelConfigException e)
        {
            throw new CliException(e.Message);
        }
        log.WriteLine($"source:       {string.Join(", ", source.Provenance.Select(p => p.Path))}");
        log.WriteLine($"              entry {source.Entry}, config {source.ConfigClass ?? "none found"}; {source.Included.Count} classes and functions, " +
                      $"{source.Digest.Count} lines of code{(source.Omitted.Count > 0 ? $"; left out for size: {string.Join(", ", source.Omitted)}" : "")}");
        // The families this build already imports, read from the same tree: an architecture that is
        // one of them under another name is computed as that one.
        var known = new List<ArchSource>();
        if (!HasOption(args, "--known") && !FamilyConventions.Known.Contains(modelType))
        {
            foreach (string family in FamilyConventions.Known)
            {
                try
                {
                    known.Add(ArchSource.Load(sourceRoot, family, null, IntOption(args, "--max-source-chars", 120_000)));
                }
                catch (ModelConfigException)
                {
                    // Not in this source tree.
                }
            }
        }
        questionnaire = new ArchQuestionnaire(source, text, tensors, known);

        string? showDir = OptionValue(args, "--show-prompts");
        string? answersDir = OptionValue(args, "--answers");
        string endpoint = (OptionValue(args, "--endpoint") ?? "http://127.0.0.1:8080/v1").TrimEnd('/');
        string? model = OptionValue(args, "--model");
        int retries = IntOption(args, "--retries", 2);
        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
        if (OptionValue(args, "--api-key-env") is { } keyEnv && Environment.GetEnvironmentVariable(keyEnv) is { Length: > 0 } key)
        {
            http.DefaultRequestHeaders.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", key);
        }
        string? readBy = null;
        foreach (var question in questionnaire.Questions)
        {
            if (questionnaire.Skipped(question.Id))
            {
                continue;
            }
            if (showDir is not null)
            {
                Directory.CreateDirectory(showDir);
                File.WriteAllText(Path.Combine(showDir, $"{modelType}.{question.Id}.prompt.txt"), question.System + "\n\n" + question.User);
                File.WriteAllText(Path.Combine(showDir, $"{modelType}.{question.Id}.schema.json"),
                    question.Schema.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            }
            if (answersDir is not null)
            {
                // Recorded answers, for a run with no server: still checked like any reply.
                string file = Path.Combine(answersDir, $"{modelType}.{question.Id}.json");
                try
                {
                    questionnaire.Answer(question.Id, File.ReadAllText(file));
                }
                catch (Exception e) when (e is IOException or ArchAnswerException)
                {
                    throw new CliException($"{file}: {e.Message}");
                }
                continue;
            }
            if (HasOption(args, "--prompts-only"))
            {
                continue;
            }
            var messages = new JsonArray
            {
                new JsonObject { ["role"] = "system", ["content"] = question.System },
                new JsonObject { ["role"] = "user", ["content"] = question.User },
            };
            for (int attempt = 0; ; attempt++)
            {
                var body = new JsonObject
                {
                    ["messages"] = messages.DeepClone(),
                    ["temperature"] = 0,
                    ["max_tokens"] = IntOption(args, "--max-tokens", 2048),
                    // The reply is held to the schema. No tools are offered, so there is nothing for it to call.
                    ["response_format"] = new JsonObject
                    {
                        ["type"] = "json_schema",
                        ["json_schema"] = new JsonObject { ["name"] = question.Id, ["strict"] = true, ["schema"] = question.Schema.DeepClone() },
                    },
                };
                if (model is not null)
                {
                    body["model"] = model;
                }
                if (OptionValue(args, "--effort") is { } effort)
                {
                    body["reasoning_effort"] = effort;
                }
                JsonObject message;
                long promptTokens, completionTokens;
                try
                {
                    message = Complete(http, endpoint, body, out promptTokens, out completionTokens, out string? served);
                    readBy ??= served ?? model;
                }
                catch (Exception e) when (e is HttpRequestException or TaskCanceledException or JsonException)
                {
                    throw new CliException($"the endpoint {endpoint} did not answer the '{question.Id}' question: {e.Message}");
                }
                string reply = message["content"]?.GetValue<string>() ?? string.Empty;
                try
                {
                    if (message["tool_calls"] is JsonArray { Count: > 0 })
                    {
                        throw new ArchAnswerException("the reply is a tool call; none was offered and none is run");
                    }
                    questionnaire.Answer(question.Id, reply);
                    log.WriteLine($"asked:        {question.Id} ({promptTokens} prompt tokens, {completionTokens} reply{(attempt > 0 ? $", accepted on attempt {attempt + 1}" : "")})");
                    break;
                }
                catch (ArchAnswerException e)
                {
                    if (attempt >= retries)
                    {
                        throw new CliException($"the model's answer to '{question.Id}' was not accepted after {attempt + 1} attempts: {e.Message}");
                    }
                    log.WriteLine($"asked:        {question.Id}: not accepted ({e.Message}); asking again");
                    messages.Add(new JsonObject { ["role"] = "assistant", ["content"] = reply.Length > 4000 ? reply[..4000] : reply });
                    messages.Add(new JsonObject { ["role"] = "user", ["content"] = $"That reply was not accepted: {e.Message}. Answer the whole questionnaire again." });
                }
            }
        }
        return questionnaire.Build(readBy);
    }

    private static JsonObject Complete(HttpClient http, string endpoint, JsonObject body, out long promptTokens, out long completionTokens, out string? model)
    {
        using var response = http.PostAsync($"{endpoint}/chat/completions",
            new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json")).GetAwaiter().GetResult();
        string text = response.Content.ReadAsStringAsync().GetAwaiter().GetResult();
        if (!response.IsSuccessStatusCode)
        {
            throw new HttpRequestException($"{(int)response.StatusCode}: {(text.Length > 300 ? text[..300] : text)}");
        }
        var root = JsonNode.Parse(text) ?? throw new JsonException("empty response");
        promptTokens = root["usage"]?["prompt_tokens"]?.GetValue<long>() ?? 0;
        completionTokens = root["usage"]?["completion_tokens"]?.GetValue<long>() ?? 0;
        model = root["model"] is JsonValue m && m.TryGetValue<string>(out var name) && name.Length <= 200 ? name : null;
        return root["choices"]?[0]?["message"] as JsonObject ?? throw new JsonException("the response has no message");
    }

    /// <summary>Runs the encoded model over a passage of plain English: a model put together rightly predicts it far better than chance.</summary>
    private static bool BootstrapVerify(string containerDir)
    {
        try
        {
            int[] ids = HfTokenizer.FromModelDir(containerDir).EncodeToIds(BootstrapPassage).ToArray();
            using var container = Vindex3Container.Open(containerDir);
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, "target", store);
            using var session = new DecodeSession(plan, store);
            double nll = 0;
            int hits = 0, counted = 0;
            int vocab = plan.Output!.VocabSize;
            void Score(ReadOnlySpan<float> row, int next)
            {
                double max = double.NegativeInfinity;
                int arg = 0;
                for (int i = 0; i < row.Length; i++)
                {
                    if (row[i] > max)
                    {
                        max = row[i];
                        arg = i;
                    }
                }
                double sum = 0;
                for (int i = 0; i < row.Length; i++)
                {
                    sum += Math.Exp(row[i] - max);
                }
                nll += max + Math.Log(sum) - row[next];
                hits += arg == next ? 1 : 0;
                counted++;
            }
            if (plan.RunsByVisit)
            {
                var row = session.Prefill([ids[0]]);
                for (int t = 1; t < ids.Length; t++)
                {
                    Score(row.FirstRow(), ids[t]);
                    row = session.Step(ids[t]);
                }
            }
            else
            {
                var logits = session.PrefillLogits(ids);
                for (int t = 0; t + 1 < ids.Length; t++)
                {
                    Score(logits.Row(t), ids[t + 1]);
                }
            }
            double mean = nll / Math.Max(1, counted), chance = Math.Log(vocab);
            double share = (double)hits / Math.Max(1, counted);
            // A language model reads plain English at a small fraction of chance;
            // one assembled wrongly is near chance, or worse.
            bool reads = mean < 0.45 * chance && share >= 0.2;
            Console.WriteLine($"verify:       plain English, {counted} tokens: {mean:F2} nats a token (chance {chance:F2}), the next token first {share:P0} of the time");
            Console.WriteLine(reads
                ? "verify:       reads English: the definition assembles a working model."
                : "verify:       DOES NOT read English: some part of the definition, or of what this build assumed, is wrong for this model.");
            return reads;
        }
        catch (Exception e) when (e is not OutOfMemoryException and not AccessViolationException)
        {
            Console.WriteLine($"verify:       could not run the encoded model: {e.Message}");
            return false;
        }
    }

    /// <summary>
    /// <c>bootstrap --known</c>: reads the source of every family this build
    /// already has conventions for and compares what the model answers with
    /// them. A measure of the reader, not a way to import anything.
    /// </summary>
    private static int BootstrapKnown(string[] args)
    {
        string sourceRoot = OptionValue(args, "--source") ?? throw new CliException("bootstrap --known requires --source <transformers source directory>");
        string? only = OptionValue(args, "--model-type");
        int families = 0, agreed = 0, facts = 0, factsRight = 0, skipped = 0;
        var rows = new List<string>();
        var plain = OptionValue(args, "--plain") is { } plainFile
            ? File.ReadAllLines(plainFile).Select(l => l.Trim()).Where(l => l.Length > 0 && !l.StartsWith('#')).ToList()
            : new List<string>();
        foreach (var family in KnownFamilies().Concat(plain).Distinct())
        {
            if (only is not null && !only.Split(',').Contains(family))
            {
                continue;
            }
            var expected = FamilyConventions.For(family);
            ArchitectureDefinition definition;
            try
            {
                definition = BootstrapOne(args, sourceRoot, family, null, null, null, TextWriter.Null, out _);
            }
            catch (CliException e)
            {
                rows.Add($"  {family,-22} skipped: {e.Message}");
                Console.WriteLine(rows[^1]);
                skipped++;
                continue;
            }
            var got = definition.Conventions.Count > 0 ? definition.ToConventions() : FamilyConventions.None;
            var compared = new (string Fact, object? Expected, object? Got)[]
            {
                ("norm_weight_offset", expected.NormWeightOffset, got.NormWeightOffset),
                ("embed_scale", expected.EmbedScaleSqrtHidden, got.EmbedScaleSqrtHidden),
                ("rope_interleaved", expected.RopeInterleaved, got.RopeInterleaved),
                ("partial_rotary", expected.ZeroTailPartialRotary, got.ZeroTailPartialRotary),
                ("rope_on_full_layers", expected.RopeOnFullLayers, got.RopeOnFullLayers),
                ("attention_scale", expected.AttentionScale, got.AttentionScale),
                ("value_norm", expected.ValueRmsNorm, got.ValueRmsNorm),
                ("router_input_norm", expected.RouterInputRmsNorm, got.RouterInputRmsNorm),
            };
            var wrong = compared.Where(c => !Equals(c.Expected, c.Got)).ToList();
            families++;
            agreed += wrong.Count == 0 ? 1 : 0;
            facts += compared.Length;
            factsRight += compared.Length - wrong.Count;
            rows.Add(wrong.Count == 0
                ? $"  {family,-22} agrees{(definition.Unserved.Count > 0 ? $"   (flags: {string.Join("; ", definition.Unserved)})" : "")}"
                : $"  {family,-22} DIFFERS: {string.Join(", ", wrong.Select(w => $"{w.Fact} {w.Got ?? "default"} (table: {w.Expected ?? "default"})"))}");
            Console.WriteLine(rows[^1]);
        }
        Console.WriteLine();
        Console.WriteLine($"known families: {agreed} of {families} read with every convention as the table has it; {factsRight} of {facts} facts{(skipped > 0 ? $"; {skipped} not read" : "")}.");
        CliProgress.Result(new { families, agreed, facts, facts_right = factsRight });
        return agreed == families ? 0 : 1;
    }

    private static IEnumerable<string> KnownFamilies()
    {
        using var stream = typeof(FamilyConventions).Assembly.GetManifestResourceStream("Amql.Hf.family-conventions.json")!;
        using var doc = JsonDocument.Parse(stream);
        return doc.RootElement.EnumerateObject().Where(p => !p.Name.StartsWith('_')).Select(p => p.Name).ToList();
    }
}
