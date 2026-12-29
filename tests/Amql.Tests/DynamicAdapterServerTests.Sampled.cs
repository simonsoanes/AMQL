using System.Text.Json.Nodes;
using Amql.Inference.DynamicAdapters;
using Amql.Server;

namespace Amql.Tests;

// Bakes from samples: a prefix whose sightings on disk reach the trigger is baked the next time it is seen. The adapter
// carries the whole prefix; the user turns are opening turns from the example source and requests the model writes for
// each tool, answered by the server with the exact system prompt and tools. No client's turn is used.
public sealed partial class DynamicAdapterServerTests
{
    [Fact]
    public async Task A_prefix_seen_often_enough_is_baked_from_samples_of_its_prompt_and_the_samples_count_no_sighting()
    {
        if (!Gpu())
        {
            return;
        }
        Assert.True(SeamBuilt(), "amql_cuda.dll has no amqe_lora_add: rebuild native/amql_cuda");
        var log = CaptureLog(out var was);
        using var examples = new TempDir();
        string turns = Path.Combine(examples.Path, "turns.jsonl");
        File.WriteAllLines(turns, Enumerable.Range(0, 6).Select(i =>
            new JsonObject { ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = $"Explain photosynthesis, take {i}." },
                new JsonObject { ["role"] = "assistant", ["content"] = "Plants make sugar from light." }) }.ToJsonString()));
        try
        {
            var settings = InMemory(DynamicAdapterMode.Auto, collectAfter: 2) with
            {
                BakeAfter = 3,
                AutoBake = new DynamicBakeOptions { MinSeen = 5, Steps = 2, EvalEvery = 2 },   // promotes lookup_qxparcel (20 seen), not cancel_qxorder (3)
            };
            await using var s = await Start(settings, ("on", null));
            string root = Root("on");
            var host = s.Registry.Find("on")!.Host!;
            var dynamic = host.DynamicAdapters(s.Settings)!;
            dynamic.ExamplesSource = turns;
            dynamic.SampleGeneral = 4;
            dynamic.SamplePerTool = 3;
            dynamic.SampleMaxTools = 2;
            dynamic.SampleOthers = 2;
            dynamic.SampleMaxTokens = 64;
            var written = new List<(string? Tool, int Count, string System)>();
            dynamic.SampleWriter = (prefix, tool, count) =>
            {
                lock (written)
                {
                    written.Add((tool, count, prefix.System));
                }
                return Enumerable.Range(0, count).Select(i => $"{tool ?? "no tool"}: where is parcel QX{i:D4}?").ToList();
            };
            var prefix = ScenarioHash.Prefix(DynamicAdapterMemoryTests.System, SecretTools());

            // Two requests: collecting from the second; the head's counts as the store keeps them.
            await Chat(s, AskSecret("on", "Prudence Quillfeather asks after parcel 1"));
            await Chat(s, AskSecret("on", "Prudence Quillfeather asks after parcel 2"));
            Assert.Null(dynamic.Bake);
            SeedSecret(dynamic, prefix, host.Generator!.Tokenizer);

            // A field without this server's secret is a client's request like any other: counted, and the third
            // sighting starts the bake from samples.
            var forged = AskSecret("on", "Prudence Quillfeather asks after parcel 3");
            forged[DynamicAdapterHost.SampleField] = "not-the-secret:x";
            await Chat(s, forged);
            int heldBefore = dynamic.Store.Counts(prefix.Hash)!.Held;
            var job = dynamic.Bake;
            Assert.NotNull(job);
            Assert.Equal("sampled", job!.Trigger);
            Assert.Equal([prefix.Hash], job.Prefixes);
            await job.Done.WaitAsync(TimeSpan.FromMinutes(5));
            var json = job.ToJson(0);
            _out.WriteLine(json.ToJsonString());
            string text = string.Join("\n", json["log"]!.AsArray().Select(l => l!.GetValue<string>()));

            // Opening turns from the example source; requests written for every tool, the most called first, and for no
            // tool, from the exact system prompt; every one answered with the full prompt; the whole prompt baked.
            Assert.Contains("sample: 4 opening turns from", text);
            Assert.Equal([("lookup_qxparcel", 3), ("cancel_qxorder", 3), (null, 2)], written.Select(w => (w.Tool, w.Count)).ToList());
            Assert.All(written, w => Assert.Equal(DynamicAdapterMemoryTests.System, w.System));
            Assert.Contains("sample: 12 answered with the full prompt", text);
            Assert.Contains("the whole prompt", text);
            Assert.Contains(json["state"]!.GetValue<string>(), new[] { "activated", "rejected", "nothing_to_bake" });

            // The samples were no sightings, recorded nothing in the store, and left no text on disk or in the log.
            Assert.Equal(3, dynamic.Store.Counts(prefix.Hash)!.Seen);
            Assert.Equal(heldBefore, dynamic.Store.Counts(prefix.Hash)!.Held);   // nothing of the samples
            dynamic.Store.FlushCounts();
            NoLeak("after a bake from samples", log, [], root);
            Assert.Empty(LeakScan.Text(json.ToJsonString(), DynamicAdapterMemoryTests.Secrets));

            // Nothing to train on: tried again in an hour, the schedule kept with the counts on disk.
            var schedule = dynamic.Store.SampleSchedule(prefix.Hash);
            Assert.NotNull(schedule);
            Assert.Equal(1, schedule!.Value.Failures);
            Assert.InRange(schedule.Value.Next - DateTime.UtcNow, TimeSpan.FromMinutes(55), TimeSpan.FromMinutes(61));
            Assert.Contains("\"sample_failures\": 1", File.ReadAllText(Path.Combine(root, "counts", prefix.Hash + ".json")));
            await Chat(s, AskSecret("on", "Prudence Quillfeather asks after parcel 4"));
            Assert.Same(job, dynamic.Bake);
            Assert.Equal(4, dynamic.Store.Counts(prefix.Hash)!.Seen);

            // A request with this server's secret whose bake has ended is not counted, held or handed on.
            var late = AskSecret("on", "Prudence Quillfeather asks after parcel 5");
            late[DynamicAdapterHost.SampleField] = DynamicAdapterHost.SampleTag("gone");
            int held = dynamic.Store.Counts(prefix.Hash)!.Held;
            await Chat(s, late);
            Assert.Equal(4, dynamic.Store.Counts(prefix.Hash)!.Seen);
            Assert.Equal(held, dynamic.Store.Counts(prefix.Hash)!.Held);
            Assert.Same(job, dynamic.Bake);
        }
        finally
        {
            Console.SetError(was);
        }
    }

    [Fact]
    public async Task A_version_of_the_whole_prefix_serves_its_requests_with_neither_the_system_prompt_nor_the_tools()
    {
        if (!Gpu())
        {
            return;
        }
        Assert.True(SeamBuilt(), "amql_cuda.dll has no amqe_lora_add: rebuild native/amql_cuda");
        await using var s = await Start(new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Memory, CollectAfter = 1, Mode = DynamicAdapterMode.Record, Control = 0 }, ("on", "on"), ("off", "off"));
        var prefix = ScenarioHash.Prefix(SystemPrompt, Tools());
        Activate(Root("on"), prefix, tools: [BakedTools.WholePrefix]);
        using (var refresh = await s.Http.PostAsync("/v1/models/on/dynamic-adapters/refresh", null))
        {
            Assert.True(refresh.IsSuccessStatusCode, await refresh.Content.ReadAsStringAsync());
        }

        // Adapted: the prompt is the user's turn alone, as a request with no system message and no tools renders it.
        var adapted = await Chat(s, Ask("on", Tools()));
        Assert.Equal(prefix.Hash, adapted["dynamic_adapter"]!["prefix"]!.GetValue<string>());
        int saved = adapted["usage"]!["prompt_tokens_details"]!["dynamic_saved_tokens"]!.GetValue<int>();
        var full = await Chat(s, Ask("off", Tools()));
        Assert.Equal(PromptTokens(full), PromptTokens(adapted) + saved);
        var bare = Ask("off", null);
        bare["messages"]!.AsArray().RemoveAt(0);
        var plain = await Chat(s, bare);
        Assert.Equal(PromptTokens(plain), PromptTokens(adapted));
        Assert.True(saved > PromptTokens(adapted), $"saved {saved}, adapted prompt {PromptTokens(adapted)}");

        // The same prompt without the adapter gives other logits: the LoRA ran.
        float moved = First(adapted).Zip(First(plain), (a, b) => a.Token == b.Token ? Math.Abs(a.Logprob - b.Logprob) : float.PositiveInfinity).Max();
        Assert.True(moved > 1e-3, $"the adapter did not change the first token's distribution ({moved})");

        // Another system prompt is another prefix: served in full, unadapted.
        var other = await Chat(s, Ask("on", Tools(), system: "You are another assistant entirely."));
        Assert.Null(other["dynamic_adapter"]);
    }
}
