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
    //   The model's replies to the data's first user turns, several sequences at a time, appended to --out as
    //   conversations ({"messages": [user, assistant], "prompt_tokens": [...], "reply_tokens": [...], "index": i}) that
    //   drafter train reads with --data (its --greedy-share 0 trains on them alone, as text; --all-rows trains every
    //   row). Run it again with the same options to carry on: the prompts already answered are skipped.
    //   Replies are made with the container's own drafter when it has one; they are the model's own either way.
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
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, _) = DistilEngine(store, container, args);
        using var _s = session;
        var replyEngine = new GpuReplyEngine(engine, draft: true);
        Console.WriteLine(replyEngine.Refusal is { } off ? $"drafting:   off ({off}): plain decode" : "drafting:   with the container's block drafter");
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
