using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf.Datasets;
using Amql.Inference;
using Amql.Train.Block;
using Amql.Vindex3;

namespace Amql.Cli;

internal static partial class Program
{
    // drafter replies <container> --out <replies.jsonl> [--data <file|hf://datasets/owner/name>]... [--skip-source <text>]...
    //   [--held-out <prompts.txt>] (prompts left out) [--held 32] [--batch 8] [--temperature 0 | --temperatures 0,0.8] [--max-tokens 768]
    //   [--thinking] (the prompt with the template's thinking on) [--reserve-gb 4] (device memory kept for the live sequences) [--until HH:mm] [--stop-file <path>] (stop there, resumable)
    //   [--max-positions 4096] [--tokens N] (reply tokens to make, 0: the data's every first user turn) [--seed 1]
    //   [--drafter-from <container>] (draft with that container's block drafter: it must hold the same model apart from
    //   its drafter, and the replies are still this container's model's; this container's own drafter is not loaded)
    //   [--no-draft] (plain decode; by default the container's own block drafter drafts when it has one)
    //   The model's replies to the data's first user turns, several sequences at a time, appended to --out as
    //   conversations ({"messages": [user, assistant], "prompt_tokens": [...], "reply_tokens": [...], "index": i}) that
    //   drafter train reads with --data (its --greedy-share 0 trains on them alone, as text; --all-rows trains every
    //   row). Run it again with the same options to carry on: the prompts already answered are skipped.
    //   Drafting leaves the replies the model's own (BlockReplies): the same tokens as a plain decode at temperature 0,
    //   and at any temperature with the same seed while verify rows equal a step's; a later sitting may draft or not.
    private static int DrafterReplies(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("drafter replies requires a container directory");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("drafter replies requires --out <replies.jsonl>");
        var data = RepeatedValues(args, "--data");
        var skips = RepeatedValues(args, "--skip-source");
        if (data.Count == 0)
        {
            data = [DefaultDrafterData];
            if (skips.Count == 0)
            {
                skips = [.. DefaultDrafterSkips];
            }
        }
        int batch = IntOption(args, "--batch", 8), maxTokens = IntOption(args, "--max-tokens", 768), maxPositions = IntOption(args, "--max-positions", 4096);
        int seed = IntOption(args, "--seed", 1), heldCount = IntOption(args, "--held", 32);
        long budget = (long)DoubleOption(args, "--tokens", 0);
        // --temperatures 0,0.8: prompt i at the (i mod n)th, so the data holds each in turn (each row says its own).
        double[] temperatures = OptionValue(args, "--temperatures") is { } list
            ? list.Split(',').Select(t => double.Parse(t, System.Globalization.CultureInfo.InvariantCulture)).ToArray()
            : [DoubleOption(args, "--temperature", 0)];
        if (batch < 1 || maxTokens < 1 || temperatures.Length == 0 || temperatures.Any(t => t is < 0 or > 10 || double.IsNaN(t)))
        {
            throw new CliException("--batch and --max-tokens are at least 1, temperatures from 0 to 10");
        }
        double TemperatureOf(long index) => temperatures[(int)(index % temperatures.Length)];
        using var stopping = DrafterStopSignal(args);
        var held = new HashSet<string>(StringComparer.Ordinal);
        if (OptionValue(args, "--held-out") is { } heldPath)
        {
            held.UnionWith(Lines(heldPath).Select(l => l.Replace("\\n", "\n")).Take(heldCount));
        }
        // --thinking: the prompt as the template renders it with thinking on (its own default for a request that
        // does not say); off unless given, as drafter train's own prompts are.
        bool thinking = HasOption(args, "--thinking");
        var (prompt, stop, tokenizer, _) = DrafterPrompter(dir, thinking);
        // The engine runs from the drafter's container when it is another's: the same model, so the same replies.
        string? donor = OptionValue(args, "--drafter-from");
        bool plain = HasOption(args, "--no-draft");
        if (donor is not null && plain)
        {
            throw new CliException("--drafter-from and --no-draft cannot be given together");
        }
        if (donor is not null && DrafterDonorRefusal(dir, donor) is { } refused)
        {
            throw new CliException($"--drafter-from {donor}: {refused}");
        }

        // The job a sitting belongs to: a later sitting carries on only the same job (its prompts are found at the
        // same indices only with the same data, skips, seed and held-out prompts; its rows mean the same only with
        // the same temperatures, prompt rendering and lengths).
        var job = new JsonObject
        {
            ["container"] = Path.GetFullPath(dir),
            ["data"] = new JsonArray(data.Select(d => (JsonNode?)d).ToArray()),
            ["skips"] = new JsonArray(skips.Select(d => (JsonNode?)d).ToArray()),
            ["held"] = new JsonArray(held.Order(StringComparer.Ordinal).Select(h => (JsonNode?)h).ToArray()),
            ["seed"] = seed,
            ["temperatures"] = new JsonArray(temperatures.Select(t => (JsonNode?)t).ToArray()),
            ["thinking"] = thinking,
            ["max_tokens"] = maxTokens,
            ["max_positions"] = maxPositions,
        }.ToJsonString();
        string jobPath = outPath + ".job.json";
        if (File.Exists(jobPath) && File.ReadAllText(jobPath) != job)
        {
            throw new CliException($"{outPath} was made by another job ({jobPath}): give it the same options, or another --out");
        }
        if (!File.Exists(jobPath) && File.Exists(outPath) && new FileInfo(outPath).Length > 0)
        {
            throw new CliException($"{outPath} holds replies but no {jobPath}: give another --out");
        }
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outPath))!);
        File.WriteAllText(jobPath, job);

        // What an earlier sitting made: its prompts are skipped and its tokens count to the budget. A line that does
        // not read (a sitting stopped mid-write) is dropped, the file rewritten beside it and moved over it.
        var done = new HashSet<long>();
        long madeBefore = 0;
        if (File.Exists(outPath))
        {
            bool bad = false;
            foreach (var line in File.ReadLines(outPath))
            {
                if (Done(line) is { } d)
                {
                    done.Add(d.Index);
                    madeBefore += d.Tokens;
                }
                else
                {
                    bad = true;
                }
            }
            if (bad)
            {
                Console.WriteLine($"replies:    lines of {outPath} that do not read are left out");
                string fixedPath = outPath + ".fixed";
                File.WriteAllLines(fixedPath, File.ReadLines(outPath).Where(l => Done(l) is not null));
                File.Move(fixedPath, outPath, overwrite: true);
            }
        }
        static (long Index, int Tokens)? Done(string line)
        {
            try
            {
                using var doc = JsonDocument.Parse(line);
                return (doc.RootElement.GetProperty("index").GetInt64(), doc.RootElement.GetProperty(DrafterJob.ReplyTokensField).GetArrayLength());
            }
            catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException)
            {
                return null;
            }
        }
        Console.WriteLine($"replies:    {done.Count} made before ({madeBefore:N0} reply tokens); batch {batch}, temperatures {string.Join(", ", temperatures)}");

        var files = DrafterJob.Files(data, Console.WriteLine);
        var sampler = new RecordSampler(files, new Random(seed));
        var users = new Dictionary<long, string>();
        long made = madeBefore, replies = 0, promptTokens = 0, skipped = 0;
        IEnumerable<ReplyPrompt> Prompts()
        {
            // Records in the sampler's order for this seed: a record's index is its place in that order, so a later
            // sitting finds the same prompts at the same indices.
            long index = -1;
            while (sampler.Next() is { } record)
            {
                index++;
                if (budget > 0 && made >= budget)
                {
                    yield break;
                }
                if (done.Contains(index))
                {
                    continue;
                }
                var messages = DrafterConversation(record, skips);
                int u = messages?.FindIndex(m => m.Role == "user") ?? -1;
                if (messages is null || u < 0 || held.Contains(messages[u].Content))
                {
                    skipped++;
                    continue;
                }
                var ids = prompt(messages[u].Content);
                int room = Math.Min(maxTokens, maxPositions - ids.Length);
                if (room < 16)
                {
                    skipped++;
                    continue;
                }
                users[index] = messages[u].Content;
                yield return new ReplyPrompt(index, ids, room, TemperatureOf(index));
            }
        }

        // Room beside the weights for the live sequences: without it the engine fills the cap with expert stacks.
        long reserve = DeviceBudget.Cap is { } cap ? DeviceBudget.WorkingReserve(cap) : 2L << 30;
        Environment.SetEnvironmentVariable("AMQL_GPU_RESERVE_GB",
            ((reserve + DoubleOption(args, "--reserve-gb", 4) * (1L << 30)) / (double)(1L << 30)).ToString(System.Globalization.CultureInfo.InvariantCulture));
        using var container = Vindex3Container.Open(donor ?? dir);
        using var store = container.CreateOperandStore();
        var (session, engine, _) = DistilEngine(store, container, args);
        using var _s = session;
        var replyEngine = new GpuReplyEngine(engine, draft: !plain);
        if (replyEngine.Refusal is { } off)
        {
            if (donor is not null)
            {
                throw new CliException($"--drafter-from {donor}: {off}");
            }
            Console.WriteLine($"drafting:   off ({off}): plain decode");
        }
        else
        {
            Console.WriteLine(replyEngine.Drafts ? $"drafting:   with the block drafter of {Path.GetFullPath(donor ?? dir)}" : "drafting:   off (--no-draft): plain decode");
        }
        var maker = new BlockReplies(replyEngine) { Batch = batch, Seed = seed };
        var watch = Stopwatch.StartNew();
        using var writer = new StreamWriter(outPath, append: true);
        foreach (var r in maker.Make(Prompts(), stop, stopping.Token))
        {
            int[] text = r.Stopped ? r.Reply[..^1] : r.Reply;
            var line = new JsonObject
            {
                ["messages"] = new JsonArray(
                    new JsonObject { ["role"] = "user", ["content"] = users[r.Index] },
                    new JsonObject { ["role"] = "assistant", ["content"] = tokenizer.DecodeText(text, skipSpecialTokens: false) }),
                ["source"] = "amql-drafter-replies",
                ["index"] = r.Index,
                ["temperature"] = TemperatureOf(r.Index),
                ["thinking"] = thinking,
                ["stopped"] = r.Stopped,
                [DrafterJob.PromptTokensField] = new JsonArray(r.Prompt.Select(t => (JsonNode?)t).ToArray()),
                [DrafterJob.ReplyTokensField] = new JsonArray(r.Reply.Select(t => (JsonNode?)t).ToArray()),
            };
            users.Remove(r.Index);
            writer.WriteLine(line.ToJsonString());
            writer.Flush();
            made += r.Reply.Length;
            promptTokens += r.Prompt.Length;
            replies++;
            if (replies % 50 == 0)
            {
                Console.WriteLine($"replies:    {replies:N0} made ({made - madeBefore:N0} reply tokens, {(made - madeBefore) / watch.Elapsed.TotalSeconds:F1} tok/s; " +
                                  $"with prompts {(made - madeBefore + promptTokens) / watch.Elapsed.TotalSeconds:F1} tok/s), {watch.Elapsed.TotalMinutes:F1} min; " +
                                  DraftNote(maker));
            }
        }
        double seconds = watch.Elapsed.TotalSeconds;
        if (stopping.IsCancellationRequested)
        {
            Console.WriteLine("stopped:    at the stop time or the stop file; replies being made were left for the next sitting");
        }
        Console.WriteLine($"done:       {replies:N0} replies, {made - madeBefore:N0} reply tokens and {promptTokens:N0} prompt tokens in {seconds:F0} s: " +
                          $"{(made - madeBefore) / Math.Max(1e-9, seconds):F1} reply tok/s, {(made - madeBefore + promptTokens) / Math.Max(1e-9, seconds):F1} with prompts; " +
                          $"{skipped:N0} records left out; {made:N0} reply tokens in {outPath}");
        Console.WriteLine($"passes:     {DraftNote(maker)}");
        return 0;
    }

    private static string DraftNote(BlockReplies maker) =>
        $"{maker.Passes:N0} passes, {maker.Kept:N0} of {maker.Drafted:N0} drafts kept ({(double)maker.Kept / Math.Max(1, maker.Drafted):P0})";

    /// <summary>
    /// Why <paramref name="donor"/>'s block drafter cannot draft for <paramref name="target"/>'s model by running the
    /// engine from <paramref name="donor"/>, or null when it can: the donor has a block drafter, and the two hold the
    /// same model apart from it. Their indexes agree once the drafter's representation and segment are left out (so
    /// every other object has the same stored bytes, by their hashes), their graphs once its object and component are
    /// left out, and every other file outside the segments (tokenizer, template, settings, adapters) is the same byte
    /// for byte. The index's and graph's earlier copies (<c>*.before-*</c>) are not read.
    /// </summary>
    internal static string? DrafterDonorRefusal(string target, string donor)
    {
        string t = Path.GetFullPath(target), d = Path.GetFullPath(donor);
        if (string.Equals(t.TrimEnd('\\', '/'), d.TrimEnd('\\', '/'), StringComparison.OrdinalIgnoreCase))
        {
            return "it is the container the replies are for (its own drafter drafts by default)";
        }
        foreach (var dir in new[] { t, d })
        {
            if (!File.Exists(Path.Combine(dir, "index.json")) || !File.Exists(Path.Combine(dir, "system_graph.json")))
            {
                return $"{dir} is not a container (no index.json and system_graph.json)";
            }
        }
        JsonObject Read(string dir, string file) => JsonNode.Parse(File.ReadAllText(Path.Combine(dir, file)))!.AsObject();
        var (ti, di) = (Read(t, "index.json"), Read(d, "index.json"));
        var (tg, dg) = (Read(t, "system_graph.json"), Read(d, "system_graph.json"));
        string stack = BlockDrafterPlan.Stack;
        if (dg["objects"]?.AsArray().FirstOrDefault(o => (string?)o?["id"] == stack) is null)
        {
            return "it has no block drafter";
        }
        void LeaveOutDrafter(JsonObject index, JsonObject graph)
        {
            if (index["representations"] is JsonObject reps)
            {
                foreach (var (key, rep) in reps.ToList())
                {
                    if ((string?)rep?["object"] == stack)
                    {
                        if ((string?)rep?["segment"] is { } segment && index["segments"] is JsonObject segments)
                        {
                            segments.Remove(Path.ChangeExtension(segment, null).Replace('\\', '/'));
                        }
                        reps.Remove(key);
                    }
                }
            }
            var components = new HashSet<string>(StringComparer.Ordinal);
            if (graph["objects"] is JsonArray objects)
            {
                foreach (var o in objects.ToList())
                {
                    if ((string?)o?["id"] == stack)
                    {
                        if ((string?)o?["component"] is { } c)
                        {
                            components.Add(c);
                        }
                        objects.Remove(o);
                    }
                }
            }
            if (graph["components"] is JsonArray list)
            {
                foreach (var c in list.Where(c => components.Contains((string?)c?["id"] ?? "")).ToList())
                {
                    list.Remove(c);
                }
            }
            if (graph["edges"] is JsonArray edges)
            {
                foreach (var e in edges.Where(e => e is not null && (e.ToJsonString().Contains($"\"{stack}\"", StringComparison.Ordinal) ||
                             components.Any(c => e.ToJsonString().Contains($"\"{c}\"", StringComparison.Ordinal)))).ToList())
                {
                    edges.Remove(e);
                }
            }
        }
        LeaveOutDrafter(ti, tg);
        LeaveOutDrafter(di, dg);
        if (!JsonNode.DeepEquals(ti, di))
        {
            return "its index differs from this container's apart from the drafter (another model, other weights or another format)";
        }
        if (!JsonNode.DeepEquals(tg, dg))
        {
            return "its graph differs from this container's apart from the drafter";
        }
        static bool Compared(string relative)
        {
            string r = relative.Replace('\\', '/');
            return !r.StartsWith("segments/", StringComparison.Ordinal) && r is not ("index.json" or "system_graph.json") &&
                   !Path.GetFileName(r).Contains(".before-", StringComparison.Ordinal);
        }
        List<string> Files(string dir) => Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories)
            .Select(f => Path.GetRelativePath(dir, f).Replace('\\', '/')).Where(Compared).Order(StringComparer.Ordinal).ToList();
        var (tf, df) = (Files(t), Files(d));
        if (tf.Except(df).Concat(df.Except(tf)).FirstOrDefault() is { } apart)
        {
            return $"'{apart}' is in one container and not the other";
        }
        foreach (var f in tf)
        {
            if (!SameBytes(Path.Combine(t, f), Path.Combine(d, f)))
            {
                return $"'{f}' differs between the containers";
            }
        }
        return null;
    }

    private static bool SameBytes(string a, string b)
    {
        var (fa, fb) = (new FileInfo(a), new FileInfo(b));
        if (fa.Length != fb.Length)
        {
            return false;
        }
        using var sa = fa.OpenRead();
        using var sb = fb.OpenRead();
        var (ba, bb) = (new byte[1 << 16], new byte[1 << 16]);
        while (true)
        {
            int na = sa.ReadAtLeast(ba, ba.Length, throwOnEndOfStream: false);
            int nb = sb.ReadAtLeast(bb, bb.Length, throwOnEndOfStream: false);
            if (na != nb || !ba.AsSpan(0, na).SequenceEqual(bb.AsSpan(0, nb)))
            {
                return false;
            }
            if (na == 0)
            {
                return true;
            }
        }
    }

    /// <summary>A stop for a long drafter job: at <c>--until HH:mm</c> (local; the next such time) or once
    /// <c>--stop-file</c> exists (checked every 10 s). Neither given: never.</summary>
    internal static CancellationTokenSource DrafterStopSignal(string[] args)
    {
        var cts = new CancellationTokenSource();
        if (OptionValue(args, "--until") is { } until)
        {
            if (!TimeOnly.TryParseExact(until, "HH:mm", System.Globalization.CultureInfo.InvariantCulture, System.Globalization.DateTimeStyles.None, out var t))
            {
                throw new CliException("--until is a time of day, HH:mm");
            }
            var now = DateTime.Now;
            var at = now.Date + t.ToTimeSpan();
            if (at <= now)
            {
                at = at.AddDays(1);
            }
            cts.CancelAfter(at - now);
            Console.WriteLine($"stop:       at {at:yyyy-MM-dd HH:mm}");
        }
        if (OptionValue(args, "--stop-file") is { } file)
        {
            var timer = new System.Threading.Timer(_ =>
            {
                if (File.Exists(file))
                {
                    try { cts.Cancel(); } catch (ObjectDisposedException) { }
                }
            }, null, TimeSpan.Zero, TimeSpan.FromSeconds(10));
            cts.Token.Register(() => timer.Dispose());
        }
        return cts;
    }
}
