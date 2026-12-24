using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Hf.TokenizerBuild;
using Amql.Merge;

namespace Amql.Cli;

/// <summary>
/// <c>amql-cli tokenizer apply | adapt | diff</c> and <c>generate --apply</c>: a tokenizer put into a container,
/// the embedding and head re-mapped by token bytes (<see cref="TokenizerRemap"/>), and the re-training the change
/// calls for (docs/tokenizer-generator.md, "Changing the tokenizer of a trained model").
/// </summary>
internal static partial class Program
{
    private static readonly JsonSerializerOptions TokenizerReportJson = new()
    {
        WriteIndented = true,
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    /// <summary>A container with no tokenizer of its own (a create-model one) takes the new one fresh.</summary>
    private static bool TokenizerApplyFresh(string container, string[] args) =>
        HasOption(args, "--fresh") || !File.Exists(Path.Combine(container, "tokenizer.json"));

    private static TokenizerRemapOptions TokenizerApplyOptions(string[] args, bool fresh, bool inPlace, string? outDir, bool? levelChanged = null) => new()
    {
        InPlace = inPlace,
        OutDir = outDir,
        Fresh = fresh,
        Init = OptionValue(args, "--init") ?? "mean",
        KeepRemoved = HasOption(args, "--keep-removed"),
        DropDependents = HasOption(args, "--drop-dependents"),
        Data = RepeatedValues(args, "--data"),
        SampleBytes = LongOptionOrNull(args, "--sample-bytes"),
        Seed = IntOption(args, "--seed", 42),
        LevelChanged = levelChanged,
    };

    /// <summary>Refuses, before a tokenizer is generated for it, a container the result could not go into.</summary>
    private static void TokenizerApplyPrecheck(string container, string[] args, bool fresh)
    {
        var (inPlace, outDir) = TokenizerApplyTarget(args, defaultInPlace: true);
        try
        {
            TokenizerRemap.CheckContainer(container, TokenizerApplyOptions(args, fresh, inPlace, outDir));
        }
        catch (MergeException e)
        {
            throw new CliException(e.Message);
        }
    }

    /// <summary>Where the change goes: <c>--in-place</c> or <c>--out</c> (apply, adapt), or in place
    /// (generate --apply, whose <c>--out</c> is the run).</summary>
    private static (bool InPlace, string? OutDir) TokenizerApplyTarget(string[] args, bool defaultInPlace, string outOption = "--apply-to")
    {
        string? outDir = OptionValue(args, outOption);
        bool inPlace = HasOption(args, "--in-place");
        if (inPlace && outDir is not null)
        {
            throw new CliException($"--in-place and {outOption} <new-container> are two different results: give one of them");
        }
        if (!inPlace && outDir is null && !defaultInPlace)
        {
            throw new CliException($"give {outOption} <new-container> (a copy with the new tokenizer) or --in-place (the container itself, undone by --restore)");
        }
        return (outDir is null, outDir);
    }

    /// <summary>Applies the tokenizer in <paramref name="tokenizerDir"/> and prints the report.</summary>
    private static int TokenizerApplyRun(string container, string tokenizerDir, string[] args, bool fresh, bool? levelChanged,
        string outOption = "--apply-to", bool defaultInPlace = true)
    {
        var (inPlace, outDir) = TokenizerApplyTarget(args, defaultInPlace, outOption);
        bool json = HasOption(args, "--json");
        TokenizerRemapPlan plan;
        try
        {
            plan = TokenizerRemap.Plan(container, tokenizerDir, TokenizerApplyOptions(args, fresh, inPlace, outDir, levelChanged));
        }
        catch (Exception e) when (e is MergeException or TokenizerException)
        {
            throw new CliException(e.Message);
        }
        JsonObject report;
        if (HasOption(args, "--dry-run"))
        {
            report = plan.Report();
            report["dry_run"] = true;
        }
        else
        {
            CliProgress.Phase("re-mapping");
            report = plan.Write(json ? null : line => Console.WriteLine($"apply:  {line}"));
            if (HasOption(args, "--ngram-embed"))
            {
                // A hashed n-gram embedding over the new tokenizer, from the same data (Program.NGramEmbed.cs).
                CliProgress.Phase("n-gram embedding");
                report["ngram_embedding_built"] = TokenizerNgramEmbed(plan.Target, args, json);
            }
        }
        if (json)
        {
            Console.WriteLine(report.ToJsonString(TokenizerReportJson));
        }
        else
        {
            PrintTokenizerChange(report);
        }
        return ExitOk;
    }

    private static long? AsLong(JsonNode? n) =>
        n is JsonValue v ? v.TryGetValue(out long l) ? l : v.TryGetValue(out int i) ? i : null : null;

    private static void PrintTokenizerChange(JsonObject r)
    {
        bool dry = (bool?)r["dry_run"] == true;
        Console.WriteLine($"{(dry ? "would write" : "container")}: {r["container"]}{((bool?)r["fresh"] == true ? " (fresh embedding and head)" : "")}");
        Console.WriteLine($"vocab:  {Num(AsLong(r["old_size"]))} -> {Num(AsLong(r["new_size"]))} ({Num(AsLong(r["rows"]))} rows)  " +
                          $"kept {Num(AsLong(r["kept"]))}, new {Num(AsLong(r["new"]))}, dropped {Num(AsLong(r["dropped"]))}, moved {Num(AsLong(r["moved"]))}; init {r["init"]}");
        if (r["new_system_tokens"] is JsonArray st && st.Count > 0)
        {
            Console.WriteLine("new system tokens: " + string.Join(", ", st.Select(t => $"{t!["text"]} ({t["id"]})")));
        }
        if (r["data"] is JsonObject d)
        {
            Console.WriteLine($"data:   {Num(AsLong(d["bytes"]))} bytes; tokens per byte {Fixed((double?)d["tokens_per_byte_before"], "0.0000")} -> {Fixed((double?)d["tokens_per_byte_after"], "0.0000")}; " +
                              $"new tokens are {Fixed((double?)d["affected"] * 100, "0.0")}% of the data's tokens");
        }
        if ((bool?)r["split_changed"] == true || (bool?)r["level_changed"] == true)
        {
            Console.WriteLine("        the level or split changed");
        }
        foreach (var s in r["stale"]?.AsArray() ?? [])
        {
            Console.WriteLine($"stale:  {s}");
        }
        foreach (var s in r["dropped_dependents"]?.AsArray() ?? [])
        {
            Console.WriteLine($"detached: {s}");
        }
        if (r["ngram_embedding"] is JsonObject ng)
        {
            Console.WriteLine((bool?)ng["rehashed"] == true
                ? $"n-gram embedding: re-hashed for the new ids; the data reached {Fixed((double?)ng["rows_reached"] * 100, "0.0")}% of its rows " +
                  $"({Num(AsLong(ng["positions"]))} positions); document separator {ng["document_separator"]}"
                : "n-gram embedding: will be re-hashed for the new ids over the data");
        }
        foreach (var s in r["notes"]?.AsArray() ?? [])
        {
            Console.WriteLine($"note:   {s}");
        }
        if (r["undo"] is { } undo)
        {
            Console.WriteLine($"undo:   {undo} (amql-cli tokenizer apply {r["container"]} --restore)");
        }
        var rec = r["recommended"]!.AsArray();
        Console.WriteLine(rec.Count == 0 ? "re-train: nothing recommended" : "re-train (recommended):");
        foreach (var s in rec)
        {
            Console.WriteLine($"  stage {s!["stage"]}: {s["why"]}");
            Console.WriteLine($"    {s["command"]}");
        }
    }

    // ── apply ─────────────────────────────────────────────────────────────

    private static int TokenizerApply(string[] args)
    {
        string container = FirstPositional(args, TokenizerValueOptions) ?? throw new CliException("tokenizer apply needs the container: tokenizer apply <container> --tokenizer <dir> (--out <new-container> | --in-place)");
        if (HasOption(args, "--restore"))
        {
            string? which = OptionValue(args, "--restore") is { } w && !w.StartsWith("--", StringComparison.Ordinal) && w != container ? w : null;
            try
            {
                string from = TokenizerRemap.Restore(container, which, HasOption(args, "--force"));
                Console.WriteLine($"restored: {container} from {from}");
                return ExitOk;
            }
            catch (MergeException e)
            {
                throw new CliException(e.Message);
            }
        }
        string tokenizerDir = OptionValue(args, "--tokenizer") ?? throw new CliException("tokenizer apply needs --tokenizer <dir> (a folder with tokenizer.json: a generate run, or another model's)");
        return TokenizerApplyRun(container, tokenizerDir, args, fresh: HasOption(args, "--fresh"), levelChanged: null,
            outOption: "--out", defaultInPlace: false);
    }

    // ── diff ──────────────────────────────────────────────────────────────

    private static int TokenizerDiffCommand(string[] args)
    {
        string oldDir = FirstPositional(args, TokenizerValueOptions) ?? throw new CliException("tokenizer diff needs two folders: tokenizer diff <old-dir> <new-dir>");
        string newDir = SecondPositional(args, TokenizerValueOptions) ?? throw new CliException("tokenizer diff needs two folders: tokenizer diff <old-dir> <new-dir>");
        foreach (var dir in new[] { oldDir, newDir })
        {
            if (!File.Exists(Path.Combine(dir, "tokenizer.json")))
            {
                throw new CliException($"'{dir}' has no tokenizer.json");
            }
        }
        var diff = TokenizerDiff.Compare(oldDir, newDir);
        var o = diff.ToJson();
        var newTok = HfTokenizer.FromTokenizerFile(Path.Combine(newDir, "tokenizer.json"));
        var oldTok = HfTokenizer.FromTokenizerFile(Path.Combine(oldDir, "tokenizer.json"));
        int top = IntOption(args, "--top", 20);
        o["added_tokens"] = new JsonArray(diff.Added.Take(top).Select(id => (JsonNode)new JsonObject { ["id"] = id, ["text"] = newTok.DecodeText([id], false) }).ToArray());
        o["removed_tokens"] = new JsonArray(diff.Removed.Take(top).Select(id => (JsonNode)new JsonObject { ["id"] = id, ["text"] = oldTok.DecodeText([id], false) }).ToArray());
        if (RepeatedValues(args, "--data") is { Count: > 0 } data)
        {
            var added = new HashSet<int>(diff.Added);
            long bytes = 0, before = 0, after = 0, affected = 0;
            foreach (string doc in TokenizerCorpus.Documents(data, LongOptionOrNull(args, "--sample-bytes"), ["\n"]))
            {
                bytes += System.Text.Encoding.UTF8.GetByteCount(doc);
                before += oldTok.EncodeToIds(doc).Count;
                foreach (int id in newTok.EncodeToIds(doc))
                {
                    after++;
                    if (added.Contains(id)) affected++;
                }
            }
            o["data"] = new JsonObject
            {
                ["bytes"] = bytes,
                ["tokens_before"] = before,
                ["tokens_after"] = after,
                ["tokens_per_byte_before"] = bytes == 0 ? null : Math.Round((double)before / bytes, 6),
                ["tokens_per_byte_after"] = bytes == 0 ? null : Math.Round((double)after / bytes, 6),
                ["affected"] = after == 0 ? null : Math.Round((double)affected / after, 6),
            };
        }
        if (HasOption(args, "--json"))
        {
            Console.WriteLine(o.ToJsonString(TokenizerReportJson));
            return ExitOk;
        }
        Console.WriteLine($"sizes:   {Num(diff.OldSize)} -> {Num(diff.NewSize)}");
        Console.WriteLine($"tokens:  kept {Num(diff.Kept.Count)} ({Num(diff.Moved)} at another id), added {Num(diff.Added.Count)}, removed {Num(diff.Removed.Count)}");
        if (diff.Added.Count > 0)
        {
            Console.WriteLine("added:   " + string.Join("  ", o["added_tokens"]!.AsArray().Select(t => $"{t!["id"]}:{JsonSerializer.Serialize((string?)t["text"], TokenizerTextJson)}")));
        }
        if (diff.Removed.Count > 0)
        {
            Console.WriteLine("removed: " + string.Join("  ", o["removed_tokens"]!.AsArray().Select(t => $"{t!["id"]}:{JsonSerializer.Serialize((string?)t["text"], TokenizerTextJson)}")));
        }
        if (o["data"] is JsonObject d)
        {
            Console.WriteLine($"data:    {Num(AsLong(d["bytes"]))} bytes; tokens per byte {Fixed((double?)d["tokens_per_byte_before"], "0.0000")} -> {Fixed((double?)d["tokens_per_byte_after"], "0.0000")}; " +
                              $"added tokens are {Fixed((double?)d["affected"] * 100, "0.0")}% of the new encoding");
        }
        return ExitOk;
    }

    // ── adapt ─────────────────────────────────────────────────────────────

    /// <summary>
    /// <c>generate</c> starting from the container's own tokenizer (its merges first, then more under the
    /// settings given), then <c>apply</c>, then (with <c>--retrain</c>) the recommended re-training.
    /// </summary>
    private static int TokenizerAdapt(string[] args)
    {
        string container = FirstPositional(args, TokenizerValueOptions) ?? throw new CliException("tokenizer adapt needs the container: tokenizer adapt <container> --data <file> --out-run <run> (--out <new-container> | --in-place)");
        string run = OptionValue(args, "--out-run") ?? throw new CliException("tokenizer adapt needs --out-run <run-folder> (the generation's log, control.json and tokenizer files)");
        var data = RepeatedValues(args, "--data");
        if (data.Count == 0)
        {
            throw new CliException("tokenizer adapt needs --data <file>: the merges are counted on it");
        }
        string retrain = OptionValue(args, "--retrain") ?? "none";
        if (retrain is not ("auto" or "1" or "2" or "3" or "none"))
        {
            throw new CliException($"--retrain {retrain}: auto, 1, 2, 3 or none");
        }
        int ways = (OptionValue(args, "--grow") is null ? 0 : 1) + (OptionValue(args, "--shrink") is null ? 0 : 1) + (OptionValue(args, "--vocab") is null ? 0 : 1);
        if (ways > 1)
        {
            throw new CliException("give one of --grow n, --shrink n and --vocab n|auto");
        }
        var (inPlace, outDir) = TokenizerApplyTarget(args, defaultInPlace: false, outOption: "--out");
        if (!File.Exists(Path.Combine(container, TokenizerSpec.FileName)))
        {
            throw new CliException($"{container} has no {TokenizerSpec.FileName}: adapt continues a tokenizer made by the generator. " +
                                   "For another tokenizer, generate a new one and apply it: amql-cli tokenizer generate … then tokenizer apply");
        }
        try
        {
            TokenizerRemap.CheckContainer(container, TokenizerApplyOptions(args, fresh: false, inPlace, outDir));
        }
        catch (MergeException e)
        {
            throw new CliException(e.Message);
        }

        // The container's own settings, with the options given over them.
        var existing = TokenizerFiles.Read(container);
        var oldLevel = existing.Spec.EffectiveStages()[^1].Level;
        var spec = TokenizerSpecFrom(args, existing.Spec);
        if (OptionValue(args, "--level") is null && RepeatedValues(args, "--stage").Count == 0)
        {
            spec.Level = oldLevel;
        }
        if (RepeatedValues(args, "--stage").Count == 0)
        {
            spec.Stages = [];
        }
        // A system token added to a trained model takes a reserved slot, so no byte or merge id moves.
        int addedSystem = spec.SystemTokens.Count(t => existing.Spec.SystemTokens.All(o => o.Text != t.Text));
        int removedSystem = existing.Spec.SystemTokens.Count(o => spec.SystemTokens.All(t => t.Text != o.Text));
        if (OptionValue(args, "--reserved") is null && addedSystem > removedSystem)
        {
            int slotsFree = existing.Spec.Reserved - existing.Spec.Tokens.Count;
            int take = Math.Min(addedSystem - removedSystem, Math.Max(0, slotsFree));
            spec.Reserved = Math.Max(spec.Tokens.Count, spec.Reserved - take);
            if (take < addedSystem - removedSystem)
            {
                Console.WriteLine($"note:   {addedSystem - removedSystem - take} system token(s) found no reserved slot: the byte and merge ids move up (matched by bytes, they keep their rows)");
            }
        }
        var bans = RepeatedValues(args, "--ban").Select(TokenizerSpec.Unescape).ToList();
        var pins = RepeatedValues(args, "--pin").Select(TokenizerSpec.Unescape).ToList();
        spec.Ban = [.. spec.Ban, .. bans.Where(b => !spec.Ban.Contains(b))];
        spec.Data = TokenizerCorpus.Files(data).Select(Amql.Hf.Datasets.DataFiles.Full).ToList();
        spec.SampleBytes = LongOptionOrNull(args, "--sample-bytes");
        TokenizerModelFacts model;
        try
        {
            model = TokenizerModelFacts.FromContainer(container);
            spec.Validate();
        }
        catch (TokenizerException e)
        {
            throw new CliException(e.Message);
        }
        if (Directory.Exists(run) && File.Exists(Path.Combine(run, TokenizerGenerator.LogFile)))
        {
            throw new CliException($"'{run}' already holds a tokenizer run: give another --out-run");
        }

        bool json = HasOption(args, "--json");
        using var cancel = new CancellationTokenSource();
        ConsoleCancelEventHandler stop = (_, e) =>
        {
            e.Cancel = true;
            cancel.Cancel();
        };
        Console.CancelKeyPress += stop;
        TokenizerRunResult result;
        try
        {
            CliProgress.Phase("reading");
            // The bans in the spec keep them from being made; the replayed merges are the container's own and are
            // replayed whole, so a banned token already there is removed after.
            spec.Ban = spec.Ban.Where(b => !bans.Contains(b)).ToList();
            var builder = TokenizerBuilder.FromTokenizer(container, spec.Data, spec.SampleBytes, spec, b => CliProgress.Advance(b));
            int current = builder.Trainer.Vocab;
            Console.WriteLine($"from:   {container}: {Num(current)} tokens replayed on the data, {builder.Trainer.Bytes / (double)Math.Max(1, builder.Trainer.Tokens):0.000} bytes per token");
            foreach (string b in bans)
            {
                var (removed, refused) = builder.Trainer.Ban(b, builder.Nfc);
                builder.Trainer.AddBans([Amql.Hf.Tokenizers.ByteLevel.EncodeWord(builder.Nfc ? b.Normalize(System.Text.NormalizationForm.FormC) : b)]);
                Console.WriteLine(refused is null ? $"ban:    {JsonSerializer.Serialize(b, TokenizerTextJson)}: {removed} token(s) removed" : $"ban:    {JsonSerializer.Serialize(b, TokenizerTextJson)} refused: {refused}");
            }
            spec.Ban = [.. spec.Ban, .. bans];
            foreach (string p in pins)
            {
                string? refused = builder.Trainer.Pin(p, builder.Nfc);
                Console.WriteLine(refused is null ? $"pin:    {JsonSerializer.Serialize(p, TokenizerTextJson)}" : $"pin:    {JsonSerializer.Serialize(p, TokenizerTextJson)} refused: {refused}");
            }
            current = builder.Trainer.Vocab;
            if (OptionValue(args, "--grow") is { } grow)
            {
                spec.Vocab = current + (int)ParseCount(grow, "--grow");
            }
            else if (OptionValue(args, "--shrink") is { } shrink)
            {
                spec.Vocab = Math.Max(builder.Trainer.BaseVocab, current - (int)ParseCount(shrink, "--shrink"));
            }
            else if (OptionValue(args, "--vocab") is null)
            {
                spec.Vocab = current;
            }
            if (spec.Vocab is { } target && target < current)
            {
                builder.Trainer.Truncate(target);
            }
            result = TokenizerGenerator.Run(builder, new TokenizerRunOptions
            {
                RunDir = run,
                Model = model,
                Cancel = cancel.Token,
                OnEvent = e => TokenizerEventLine(e, json),
            });
        }
        catch (TokenizerException e)
        {
            throw new CliException(e.Message);
        }
        finally
        {
            Console.CancelKeyPress -= stop;
        }
        if (result.StoppedBecause == "stopped" && cancel.IsCancellationRequested)
        {
            Console.WriteLine($"stopped: the tokenizer so far is in {run}; amql-cli tokenizer apply {container} --tokenizer {run} … applies it");
            return ExitOk;
        }
        Console.WriteLine($"done:   {result.StoppedBecause} at {Num(result.Vocab)} tokens, {result.BytesPerToken:0.000} bytes per token");
        bool levelChanged = spec.EffectiveStages().Any(s => s.Level != oldLevel);
        // The data report and the recommendations use the same data.
        int rc = TokenizerApplyRun(container, run, args, fresh: false, levelChanged: levelChanged, outOption: "--out", defaultInPlace: false);
        if (rc != ExitOk || retrain == "none" || HasOption(args, "--dry-run"))
        {
            return rc;
        }
        string target2 = inPlace ? container : outDir!;
        var report = JsonNode.Parse(File.ReadAllText(Path.Combine(target2, TokenizerRemap.ReportFile)))!.AsObject();
        var stages = report["recommended"]!.AsArray().Select(s => s!.AsObject()).ToList();
        var chosen = retrain == "auto" ? stages : stages.Where(s => (int)s["stage"]! == int.Parse(retrain, CultureInfo.InvariantCulture)).ToList();
        if (chosen.Count == 0 && retrain != "auto")
        {
            // A stage asked for that was not recommended: its command, built the same way.
            Console.WriteLine($"re-train: stage {retrain} was not recommended for this change; running it as asked");
            chosen = [TokenizerStageCommand(report, int.Parse(retrain, CultureInfo.InvariantCulture))];
        }
        foreach (var s in chosen)
        {
            var trainArgs = s["args"]!.AsArray().Select(a => (string)a!).ToArray();
            Console.WriteLine();
            Console.WriteLine($"re-train stage {s["stage"]}: amql-cli {string.Join(" ", trainArgs)}");
            int trc = Train(trainArgs[1..]);
            if (trc != 0)
            {
                return trc;
            }
        }
        return ExitOk;
    }

    /// <summary>A re-training stage's command for a change report, whether or not it was recommended.</summary>
    private static JsonObject TokenizerStageCommand(JsonObject report, int stage)
    {
        string c = (string)report["container"]!;
        var args = new List<string> { "train", c };
        var files = report["data"]?["files"]?.AsArray().Select(f => (string)f!).ToList() ?? [];
        if (files.Count == 0)
        {
            throw new CliException("re-training needs the data: give --data");
        }
        foreach (var f in files) args.AddRange(["--data", f]);
        args.AddRange(["--out", c.TrimEnd('/', '\\') + $"-retrain-{stage}", "--epochs", "1"]);
        args.AddRange(stage switch
        {
            1 => ["--train-rows", "new", "--lr", "1e-3", "--warmup", "0"],
            2 => ["--train-only", TokenizerHeadPattern(c, embedding: true), "--train-only", TokenizerHeadPattern(c, embedding: false), "--lr", "1e-4"],
            _ => ["--lr", "1e-5"],
        });
        return new JsonObject { ["stage"] = stage, ["args"] = new JsonArray(args.Select(a => (JsonNode)a).ToArray()) };
    }

    /// <summary>A pattern for the primary component's embedding (or output head) object, from the graph.</summary>
    private static string TokenizerHeadPattern(string container, bool embedding)
    {
        var graph = JsonNode.Parse(File.ReadAllText(Path.Combine(container, "system_graph.json")))!;
        string primary = (string)graph["components"]!.AsArray().First(c => (string?)c!["role"] == "primary_text")!["id"]!;
        string kind = embedding ? "embedding" : "output_head";
        string id = graph["objects"]!.AsArray().Select(o => o!).FirstOrDefault(o => (string?)o["component"] == primary && (string?)o["kind"] == kind)?["id"]?.GetValue<string>()
                    ?? throw new CliException($"the graph has no {kind} object");
        return "^" + System.Text.RegularExpressions.Regex.Escape(id) + "/";
    }
}
