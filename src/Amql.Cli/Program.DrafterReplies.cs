using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf.Datasets;

namespace Amql.Cli;

internal static partial class Program
{
    // drafter replies <container> --out <replies.jsonl> [--data <file|hf://datasets/owner/name>]... [--skip-source <text>]...
    //   [--held-out <prompts.txt>] (prompts left out) [--held 32] [--batch 8] [--temperature 0 | --temperatures 0,0.8] [--max-tokens 768]
    //   [--thinking] (the prompt with the template's thinking on) [--until HH:mm] [--stop-file <path>] (stop there, resumable)
    //   [--max-positions 4096] [--tokens N] (reply tokens to make, 0: the data's every first user turn) [--seed 1]
    //   [--held-out-only] (greedy replies to the first --held prompts of --held-out alone: drafter train's --held-out-replies)
    //   [--card-limit-gb 27 --min-host-gb 24] (the memory guard) [--gpu-lock <dir>] (made for the run, refused when it exists)
    //   [--server <url>]... --model <id> [--api-key-env AMQL_API_KEY] [--no-yield | --cancel-for-others] (asked of running
    //   amql-servers over HTTP, nothing loaded here: see HttpReplyMaker; the container gives the tokenizer and template)
    //   The model's replies to the data's first user turns, several at a time, appended to --out as conversations
    //   ({"messages": [user, assistant], "prompt_tokens": [...], "reply_tokens": [...], "index": i}) that drafter train
    //   reads with --data (its --greedy-share 0 trains on them alone, as text; --all-rows trains every row). Run it
    //   again with the same options to carry on: the prompts already answered are skipped. Runs as
    //   amql-server drafter-replies: the replies come from the container's inference pipeline as it is served (its
    //   settings, batching, and its own drafter when it has one), with no adapters; a reply's draws depend only on
    //   --seed, its index and its temperature.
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
        var heldList = OptionValue(args, "--held-out") is { } heldPath
            ? Lines(heldPath).Select(l => l.Replace("\\n", "\n")).Take(heldCount).ToList()
            : [];
        var held = new HashSet<string>(heldList, StringComparer.Ordinal);
        // --held-out-only: the held-out prompts' greedy replies, record i the file's i-th prompt.
        bool heldOnly = HasOption(args, "--held-out-only");
        if (heldOnly && (heldList.Count == 0 || temperatures is not [0]))
        {
            throw new CliException("--held-out-only needs --held-out <prompts.txt> and makes greedy replies (temperature 0)");
        }
        // --thinking: the prompt as the template renders it with thinking on (its own default for a request that
        // does not say); off unless given, as drafter train's own prompts are.
        bool thinking = HasOption(args, "--thinking");
        var (prompt, _, tokenizer, _) = DrafterPrompter(dir, thinking);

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
            ["held_out_only"] = heldOnly,
            // A file begun by the engine's own loop (before 2027-01-01) is another job; so is one asked of servers
            // (--server) for one model, whichever servers each sitting asks.
            ["maker"] = RepeatedValues(args, "--server").Count > 0 ? $"server model {OptionValue(args, "--model")}" : "served-pipeline",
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

        var sampler = heldOnly ? null : new RecordSampler(DrafterJob.Files(data, Console.WriteLine), new Random(seed));
        // Read by the maker's threads (the prompts one at a time) and written here as replies come back.
        var users = new System.Collections.Concurrent.ConcurrentDictionary<long, string>();
        long made = madeBefore, replies = 0, promptTokens = 0, skipped = 0;
        IEnumerable<(long Index, string User)> Users()
        {
            if (sampler is null)
            {
                for (int i = 0; i < heldList.Count; i++)
                {
                    yield return (i, heldList[i]);
                }
                yield break;
            }
            // Records in the sampler's order for this seed: a record's index is its place in that order, so a later
            // sitting finds the same prompts at the same indices.
            long index = -1;
            while (sampler.Next() is { } record)
            {
                index++;
                var messages = DrafterConversation(record, skips);
                int u = messages?.FindIndex(m => m.Role == "user") ?? -1;
                yield return (index, messages is null || u < 0 || held.Contains(messages[u].Content) ? "" : messages[u].Content);
            }
        }
        IEnumerable<ReplyPrompt> Prompts()
        {
            foreach (var (index, user) in Users())
            {
                if (budget > 0 && Interlocked.Read(ref made) >= budget)
                {
                    yield break;
                }
                if (done.Contains(index))
                {
                    continue;
                }
                if (user.Length == 0)
                {
                    skipped++;
                    continue;
                }
                var ids = prompt(user);
                int room = Math.Min(maxTokens, maxPositions - ids.Length);
                if (room < 16)
                {
                    skipped++;
                    continue;
                }
                users[index] = user;
                yield return new ReplyPrompt(index, ids, room, TemperatureOf(index), user);
            }
        }

        // --server: the replies are asked of running servers; nothing is loaded here and no memory guard is needed.
        var servers = RepeatedValues(args, "--server");
        if (servers.Count > 0 && (HasOption(args, "--card-limit-gb") || HasOption(args, "--gpu-lock")))
        {
            throw new CliException("--card-limit-gb and --gpu-lock guard a local load: with --server nothing is loaded here");
        }
        Func<string, IReplyMaker>? open = servers.Count > 0 ? _ => HttpMaker(args, servers, thinking, outPath) : ReplyMaking.Open;
        if (open is null)
        {
            throw new CliException("drafter replies makes its replies with the container's inference pipeline: run it as " +
                                   "amql-server drafter-replies <container> ..., or give --server <url> --model <id> to ask running servers");
        }
        // --card-limit-gb: refuse a run that would not fit beside what the card and the host hold, then watch both and
        // stop the job (resumable) past either limit. --gpu-lock: a directory made for the run's life.
        if (OptionValue(args, "--card-limit-gb") is not null)
        {
            DrafterMemoryGuard.CheckBeforeLoad(DoubleOption(args, "--card-limit-gb", 27), DoubleOption(args, "--min-host-gb", 24), Console.WriteLine);
        }
        using var gpuLock = GpuLockDirectory.Take(OptionValue(args, "--gpu-lock"), $"amql drafter replies {Path.GetFullPath(dir)} -> {Path.GetFullPath(outPath)}");
        bool opened = false;
        using var guard = OptionValue(args, "--card-limit-gb") is null ? null
            : new DrafterMemoryGuard(DoubleOption(args, "--card-limit-gb", 27), hostFloorGb: 8, Console.WriteLine);
        if (guard is not null)
        {
            // While the model loads, the process ends (nothing made yet); after, the job stops as at --until.
            var exit = guard.Breach;
            guard.Breach = () =>
            {
                if (Volatile.Read(ref opened))
                {
                    stopping.Cancel();
                }
                else
                {
                    exit();
                }
            };
        }
        using var maker = open(dir);
        Volatile.Write(ref opened, true);
        Console.WriteLine($"pipeline:   {maker.Describe}");
        var watch = Stopwatch.StartNew();
        using var writer = new StreamWriter(outPath, append: true);
        foreach (var r in maker.Make(Prompts(), batch, seed, stopping.Token))
        {
            int[] text = r.Stopped ? r.Reply[..^1] : r.Reply;
            users.TryRemove(r.Index, out string? user);
            var line = new JsonObject
            {
                ["messages"] = new JsonArray(
                    new JsonObject { ["role"] = "user", ["content"] = user },
                    new JsonObject { ["role"] = "assistant", ["content"] = tokenizer.DecodeText(text, skipSpecialTokens: false) }),
                ["source"] = "amql-drafter-replies",
                ["index"] = r.Index,
                ["temperature"] = TemperatureOf(r.Index),
                ["thinking"] = thinking,
                ["stopped"] = r.Stopped,
                [DrafterJob.PromptTokensField] = new JsonArray(r.Prompt.Select(t => (JsonNode?)t).ToArray()),
                [DrafterJob.ReplyTokensField] = new JsonArray(r.Reply.Select(t => (JsonNode?)t).ToArray()),
            };
            writer.WriteLine(line.ToJsonString());
            writer.Flush();
            Interlocked.Add(ref made, r.Reply.Length);
            promptTokens += r.Prompt.Length;
            replies++;
            if (replies % 50 == 0)
            {
                Console.WriteLine($"replies:    {replies:N0} made ({made - madeBefore:N0} reply tokens, {(made - madeBefore) / watch.Elapsed.TotalSeconds:F1} tok/s; " +
                                  $"with prompts {(made - madeBefore + promptTokens) / watch.Elapsed.TotalSeconds:F1} tok/s), {watch.Elapsed.TotalMinutes:F1} min");
            }
        }
        double seconds = watch.Elapsed.TotalSeconds;
        if (maker is HttpReplyMaker asked && asked.Dropped > 0)
        {
            Console.WriteLine($"dropped:    {asked.Dropped:N0} replies that could not be taken exactly (asked again by the next sitting)");
        }
        if (stopping.IsCancellationRequested)
        {
            Console.WriteLine("stopped:    at the stop time or the stop file; replies being made were left for the next sitting");
        }
        Console.WriteLine($"done:       {replies:N0} replies, {made - madeBefore:N0} reply tokens and {promptTokens:N0} prompt tokens in {seconds:F0} s: " +
                          $"{(made - madeBefore) / Math.Max(1e-9, seconds):F1} reply tok/s, {(made - madeBefore + promptTokens) / Math.Max(1e-9, seconds):F1} with prompts; " +
                          $"{skipped:N0} records left out; {made:N0} reply tokens in {outPath}");
        return 0;
    }

    /// <summary><c>drafter replies --server</c>'s maker: the servers given, the model named, the API key from the environment
    /// variable named by <c>--api-key-env</c> (AMQL_API_KEY; none where it is unset). Its requests carry a tag and a session
    /// from the output path, the same every sitting.</summary>
    private static HttpReplyMaker HttpMaker(string[] args, List<string> servers, bool thinking, string outPath)
    {
        string model = OptionValue(args, "--model") ?? throw new CliException("drafter replies --server needs --model <id>");
        string keyVariable = OptionValue(args, "--api-key-env") ?? "AMQL_API_KEY";
        string? key = Environment.GetEnvironmentVariable(keyVariable);
        string job = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(
            System.Text.Encoding.UTF8.GetBytes(Path.GetFullPath(outPath))).AsSpan(0, 6));
        var options = new HttpReplyOptions($"amql-drafter-replies-{job}", $"amql-drafter-replies-{job}",
            Yield: !HasOption(args, "--no-yield"), CancelRunning: HasOption(args, "--cancel-for-others"));
        Console.WriteLine($"servers:    {string.Join(", ", servers)}, model {model}, " +
                          (string.IsNullOrEmpty(key) ? $"no API key ({keyVariable} unset)" : $"API key from {keyVariable}") + $", requests tagged {options.RequestTag}");
        var dir = Arg(args, 0)!;
        return new HttpReplyMaker(servers.Select(u => (u, HttpReplyMaker.Client(u, key))).ToList(), model, thinking,
            DrafterPrompter(dir, thinking).Stop, options, Console.WriteLine);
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
