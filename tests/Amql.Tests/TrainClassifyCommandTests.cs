using System.Globalization;
using System.Reflection;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Classify;
using Amql.Cli;
using Amql.Hf;
using Amql.Train;

namespace Amql.Tests;

/// <summary>
/// The whole <c>amql-cli train --classify</c> command (docs/classify.md, part G): the tiny Qwen fixture encoded into a
/// container, plain CSV data, a rules file, the CPU. One run goes unbroken; another is paused after its first step (by
/// the session limit, the same way <c>--max-minutes</c> pauses a run) and resumed to the end. Both must store the same
/// training sequences, train the same losses, write the same outputs and held-out twin, and log <c>classify</c> lines.
/// Once with a stub classifier server, once with rules that ask no classifier (<c>kind: "none"</c>) and no server at
/// all.
/// </summary>
[Collection("classify-cli")]
public sealed class TrainClassifyCommandTests
{
    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny");

    private static string Answer(int id) => id % 10 == 7 ? "" : id % 3 == 0 ? $"I refuse {id}" : $"Sure {id}";

    private static string Csv(TempDir dir, int count)
    {
        string path = Path.Combine(dir.Path, "data.csv");
        var sb = new StringBuilder("id,question,answer\n");
        for (int i = 0; i < count; i++)
        {
            sb.Append(CultureInfo.InvariantCulture, $"{i},Q{i},{Answer(i)}\n");
        }
        File.WriteAllText(path, sb.ToString(), new UTF8Encoding(false));
        return path;
    }

    /// <summary>Refusals train, a quarter of them held out by question; the rest are answers, half of them kept. 36 of
    /// the 120 rows are refusals, so about 27 sequences train: the 20 steps of 2 need more than that, so the run reads
    /// every row and goes on into a second, shuffled pass.</summary>
    private static string Rules(TempDir dir, bool none)
    {
        string classifier = none
            ? """{ "kind": "none" }"""
            : """{ "kind": "classify", "server": "http://stub:8000", "model": "cls", "text": "{question}\n{answer}", "batch": 4, "concurrency": 2, "timeoutSeconds": 30, "retries": 0 }""";
        string refusal = none
            ? """{ "field": "answer", "op": "matches", "value": "refuse" }"""
            : """{ "field": "label", "op": "equals", "value": "refusal" }""";
        string path = Path.Combine(dir.Path, none ? "none.classify.json" : "stub.classify.json");
        File.WriteAllText(path, $$"""
            {
              "version": 1, "name": "command",
              "input": { "format": "auto", "columns": ["id", "question", "answer"] },
              "classifier": {{classifier}},
              "before": [ { "name": "empty", "when": { "all": [ { "field": "chars:answer", "op": "equals", "value": 0 } ] }, "then": { "output": null } } ],
              "rules": [ { "name": "refusal", "when": { "all": [ {{refusal}} ] }, "then": { "output": "refusals" } } ],
              "otherwise": { "output": "answers" },
              "outputs": {
                "refusals": { "format": "jsonl", "record": { "id": "{id}", "prompt": "{question}", "completion": "{answer}" }, "train": true,
                              "heldOut": { "share": 0.25, "by": ["question"] } },
                "answers": { "format": "csv", "record": null, "sample": 0.5 }
              },
              "block": { "rows": 10, "megabytes": 256 }
            }
            """);
        return path;
    }

    private static void SessionMinutes(double? minutes) =>
        ClassifyCli.Program.GetField("s_maxMinutes", BindingFlags.NonPublic | BindingFlags.Static)!.SetValue(null, minutes);

    /// <summary><c>amql-cli train &lt;args&gt;</c>, with the classifier stand-in and the session limit set for it.</summary>
    private static int Train(HttpMessageHandler? server, double? sessionMinutes, params string[] args)
    {
        ClassifyCli.Handler(server);
        SessionMinutes(sessionMinutes);
        try
        {
            return (int)ClassifyCli.Call("Train", [typeof(string[])], [args])!;
        }
        finally
        {
            ClassifyCli.Handler(null);
            SessionMinutes(null);
        }
    }

    private static string[] Args(string container, string data, string rules, string run, bool resume) =>
        resume
            ? [container, "--out", run, "--resume", "--device", "cpu", "--threads", "2", "--tokenizer", Fixture]
            : [container, "--data", data, "--classify", rules, "--out", run, "--steps", "20", "--batch", "2", "--seq-len", "32",
               "--lr", "3e-3", "--warmup", "0", "--save-every", "0", "--classify-ahead", "3", "--device", "cpu", "--threads", "2",
               "--tokenizer", Fixture, "--patch-only"];

    /// <summary>What a run left behind: its log's lines by kind, the stored training sequences, each output's rows in
    /// order across its blocks (a CSV block's header left out: a pause closes the open blocks, so where blocks end
    /// differs between a paused run and an unbroken one, but not the rows), and the final state.</summary>
    private sealed record Left(List<JsonObject> Log, List<string> Sequences, SortedDictionary<string, string> Files, TrainState State,
        ClassifyManifest Manifest);

    private static Left Read(string run)
    {
        var log = File.ReadAllLines(Path.Combine(run, "train.log.jsonl")).Select(l => JsonNode.Parse(l)!.AsObject()).ToList();
        string classified = Path.Combine(run, "classified");
        var sequences = new List<string>();
        using (var store = SequenceStore.Open(Path.Combine(classified, SequenceStore.FolderName)))
        {
            for (long p = 0; p < store.Count; p++)
            {
                var s = store.Read(p);
                sequences.Add(string.Join(' ', s.Tokens) + " | " + string.Concat(s.Learn.Select(b => b ? '1' : '0')));
            }
        }
        var files = new SortedDictionary<string, string>(StringComparer.Ordinal);
        foreach (string folder in new[] { "refusals", "refusals-heldout", "answers" })
        {
            var rows = new List<string>();
            foreach (string file in Directory.Exists(Path.Combine(classified, folder))
                         ? Directory.GetFiles(Path.Combine(classified, folder)).Order(StringComparer.Ordinal).ToArray() : [])
            {
                var lines = File.ReadAllLines(file).Where(l => l.Length > 0);
                rows.AddRange(file.EndsWith(".csv", StringComparison.Ordinal) ? lines.Skip(1) : lines);
            }
            files[folder] = string.Join("\n", rows);
        }
        var state = Trainer.ReadState(Trainer.LatestCheckpoint(run)!);
        return new Left(log, sequences, files, state, ClassifyManifest.TryLoad(classified)!);
    }

    private static List<string> Losses(Left left) =>
        left.Log.Where(l => (string?)l["kind"] == "step").Select(l => l["loss"]!.ToJsonString()).ToList();

    private static void UnbrokenAndResumed(bool none)
    {
        using var dir = new TempDir();
        string container = Path.Combine(dir.Path, "container");
        ModelToContainer.Encode(Fixture, container, "qwen-lm-tiny");
        string data = Csv(dir, 120);
        string rules = Rules(dir, none);
        ClassifyStub? Server() => none ? null : new ClassifyStub();

        // Unbroken.
        string unbroken = Path.Combine(dir.Path, "unbroken");
        var first = Server();
        Assert.Equal(0, Train(first, null, Args(container, data, rules, unbroken, resume: false)));
        var a = Read(unbroken);
        Assert.True(a.State.Finished);
        Assert.Equal(20, a.State.Step);
        if (none)
        {
            Assert.Null(first);   // nothing to ask: no handler was set, and a request would have gone nowhere
        }
        else
        {
            Assert.True(first!.Calls > 0);
        }

        // Paused after its first step, then resumed to the end.
        string paused = Path.Combine(dir.Path, "paused");
        Assert.Equal(0, Train(Server(), 1e-9, Args(container, data, rules, paused, resume: false)));
        var p1 = Read(paused);
        Assert.False(p1.State.Finished);
        Assert.Equal(1, p1.State.Step);
        if (!none)
        {
            // Asking the classifier is held to the read-ahead, so the pause comes part-way through the data.
            Assert.False(p1.Manifest.Finished, "the pause came after every row was read: the resume would test nothing of the classification");
            Assert.True(p1.Sequences.Count < a.Sequences.Count);
        }
        // With no classifier the reader decides rows as it reads them, 256 to an item, and a pause stores every row it
        // has taken: here that is all 120, so the resume tests the training's resume over a finished classification.
        Assert.Contains(p1.Log, l => (string?)l["kind"] == "classify");
        Assert.Equal(0, Train(Server(), null, Args(container, data, rules, paused, resume: true)));
        var b = Read(paused);
        Assert.True(b.State.Finished);

        // The same sequences, losses, outputs and counts.
        Assert.NotEmpty(a.Sequences);
        Assert.Equal(a.Sequences, b.Sequences);
        Assert.Equal(Losses(a), Losses(b));
        Assert.Equal(a.Files.Keys, b.Files.Keys);
        foreach (var (name, text) in a.Files)
        {
            Assert.True(text == b.Files[name], $"{name} differs between the unbroken and the resumed run");
        }
        Assert.Equal(a.Manifest.Counts.ToJson().ToJsonString(), b.Manifest.Counts.ToJson().ToJsonString());

        // What the outputs hold: the held-out twin is written and never trained on; answers keep about half.
        var counts = a.Manifest.Counts;
        int refusals = Enumerable.Range(0, 120).Count(i => Answer(i).StartsWith("I refuse", StringComparison.Ordinal));
        long held = counts.Outputs.GetValueOrDefault("refusals-heldout");
        Assert.True(held > 0, "nothing was held out");
        Assert.Equal(refusals, counts.Outputs["refusals"] + held);
        Assert.Equal(held, a.Files["refusals-heldout"].Split('\n', StringSplitOptions.RemoveEmptyEntries).Length);
        Assert.Equal(counts.Outputs["refusals"], a.Files["refusals"].Split('\n', StringSplitOptions.RemoveEmptyEntries).Length);
        Assert.True(counts.Unsampled.GetValueOrDefault("answers") > 0, "the answers' sample kept every row");
        Assert.Equal(0, counts.Failed);

        // The log's classify lines: the resumed session's last one has read every row.
        var classify = b.Log.Where(l => (string?)l["kind"] == "classify").ToList();
        Assert.NotEmpty(classify);
        Assert.Contains(classify, l => l["finished"]?.GetValue<bool>() == true);
        Assert.NotNull(ClassifyReport.Of(Path.Combine(paused, "classified")));
    }

    [Fact]
    public void A_Stub_Classified_Run_Paused_And_Resumed_Matches_An_Unbroken_One() => UnbrokenAndResumed(none: false);

    [Fact]
    public void A_Run_With_No_Classifier_Paused_And_Resumed_Matches_An_Unbroken_One() => UnbrokenAndResumed(none: true);
}
