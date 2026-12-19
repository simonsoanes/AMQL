using System.Text.RegularExpressions;
using Amql.Entail;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>A program as a blank model beside a partner: what its verdicts mean,
/// and that the two stay on the same text.</summary>
public class EntailAdapterTests
{
    private static EntailAdapterManifest Manifest(params EntailAdapterOutput[] outputs) =>
        new("test", "00", new Dictionary<int, int> { [5] = 2 }, outputs);

    private static EntailAdapterOutput Output(int row, EntailOutputKind kind, params int[] tokens) => new(row, kind, tokens);

    private static float[] Lanes(int count, params int[] set)
    {
        var logits = new float[count];
        foreach (int i in set)
        {
            logits[i] = 1;
        }
        return logits;
    }

    [Fact]
    public void All_Zero_Logits_Are_Silence()
    {
        var verdict = EntailVerdict.Read(Manifest(Output(0, EntailOutputKind.Say, 7)), new float[1]);
        Assert.True(verdict.Silent);
        Assert.Equal((2, EntailTokenSource.Partner), verdict.Choose(new[] { 0f, 1f, 3f }));
    }

    [Fact]
    public void A_Token_That_Must_Come_Next_Overrides_The_Partner()
    {
        var verdict = EntailVerdict.Read(Manifest(Output(0, EntailOutputKind.Say, 1)), Lanes(1, 0));
        Assert.Equal((1, EntailTokenSource.Entail), verdict.Choose(new[] { 0f, -50f, 3f }));
    }

    [Fact]
    public void The_First_Emit_Counts_And_Every_Mask_Applies()
    {
        var manifest = Manifest(
            Output(0, EntailOutputKind.End, 1),
            Output(1, EntailOutputKind.Say, 2),
            Output(2, EntailOutputKind.Forbid, 3));
        var verdict = EntailVerdict.Read(manifest, Lanes(3, 0, 1, 2));
        Assert.Null(verdict.Say);
        Assert.False(verdict.Permits(1));
        Assert.False(verdict.Permits(3));
        Assert.True(verdict.Permits(2));
    }

    [Fact]
    public void A_Mask_Steers_Only_When_It_Changes_The_Choice()
    {
        var verdict = EntailVerdict.Read(Manifest(Output(0, EntailOutputKind.Only, 0, 1)), Lanes(1, 0));
        Assert.Equal((1, EntailTokenSource.Partner), verdict.Choose(new[] { 0f, 2f, 1f }));
        Assert.Equal((1, EntailTokenSource.Narrowed), verdict.Choose(new[] { 0f, 2f, 9f }));
    }

    [Fact]
    public void Adapters_Combine_In_Order()
    {
        var one = EntailVerdict.Read(Manifest(Output(0, EntailOutputKind.Say, 1), Output(1, EntailOutputKind.Only, 1, 2)), Lanes(2, 0, 1));
        var two = EntailVerdict.Read(Manifest(Output(0, EntailOutputKind.Say, 2), Output(1, EntailOutputKind.Only, 2, 3)), Lanes(2, 0, 1));
        var merged = EntailVerdict.Merge(new[] { EntailVerdict.Silence, one, two });
        Assert.Equal(1, merged.Say);
        Assert.True(merged.Conflict);
        Assert.Equal(new[] { 2 }, merged.Allowed!.ToArray());
        Assert.True(EntailVerdict.Merge(new[] { EntailVerdict.Silence, EntailVerdict.Silence }).Silent);
    }

    [Fact]
    public void Rules_That_Leave_Nothing_Set_The_Partner_Free()
    {
        var verdict = EntailVerdict.Read(
            Manifest(Output(0, EntailOutputKind.Only, 1), Output(1, EntailOutputKind.Forbid, 1)), Lanes(2, 0, 1));
        Assert.Equal((2, EntailTokenSource.Partner), verdict.Choose(new[] { 0f, 1f, 3f }));
        Assert.True(verdict.Conflict);
    }

    /// <summary>A partner with nothing to say, and its tokenizer.</summary>
    private static (string Checkpoint, string Container) Partner(string root)
    {
        var checkpoint = Path.Combine(root, "partner.checkpoint");
        var container = Path.Combine(root, "partner");
        EntailWeights.WriteFresh(EntailCompiler.Compile("state a, b\ntoken \"x\" means a = 1\nentail b when a"), checkpoint);
        ModelToContainer.Encode(checkpoint, container, "partner");
        return (checkpoint, container);
    }

    private static string Adapter(string root, string name, EntailProgram program, string tokenizer)
    {
        var checkpoint = Path.Combine(root, name + ".checkpoint");
        var container = Path.Combine(root, name);
        var (_, manifest) = EntailWeights.WriteAdapter(program, tokenizer, checkpoint);
        ModelToContainer.Encode(checkpoint, container, name);
        manifest.Save(container);
        return container;
    }

    [Fact]
    public void A_Manifest_Survives_The_Disk_And_Refuses_Another_Tokenizer()
    {
        using var dir = new TempDir();
        var manifest = Manifest(Output(0, EntailOutputKind.Forbid, 3, 4));
        manifest.Save(dir.Path);
        var loaded = EntailAdapterManifest.Load(dir.Path);
        Assert.Equal(2, loaded.Row(5));
        Assert.Equal(0, loaded.Row(6));
        Assert.Equal(EntailOutputKind.Forbid, loaded.Outputs[0].Kind);
        Assert.Equal(new[] { 3, 4 }, loaded.Outputs[0].Tokens);

        File.WriteAllText(Path.Combine(dir.Path, "tokenizer.json"), "{}");
        Assert.Throws<EntailException>(() => loaded.RequirePartner(dir.Path));
    }

    /// <summary>The whole path: both models read the same tokens, the program
    /// answers, every token of the answer is marked as its own, and it lets go.</summary>
    [Fact]
    public void An_Adapter_Answers_Beside_A_Partner_And_Lets_Go()
    {
        using var dir = new TempDir();
        var (checkpoint, partnerDir) = Partner(dir.Path);
        var adapterDir = Adapter(dir.Path, "maths",
            EntailCompiler.Compile(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "mathematics.entail.txt"))), checkpoint);

        var tokenizer = HfTokenizer.FromModelDir(checkpoint);
        using var container = Vindex3Container.Open(partnerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var adapter = EntailAdapterRunner.Open(adapterDir, checkpoint);
        var side = new SideBySideSession(new DecodeSession(plan, store, null, WeightWorkingSet.ResidentF32), new IEntailAdapter[] { adapter });

        side.Prefill(tokenizer.EncodeToIds(" 12+34=").ToArray());
        var reply = new List<int>();
        for (int i = 0; i < 8; i++)
        {
            var (token, source) = side.Choose();
            if (token <= 1)
            {
                break;
            }
            Assert.Equal(EntailTokenSource.Entail, source);
            reply.Add(token);
            side.Step(token);
        }
        Assert.Equal("46", tokenizer.DecodeText(reply));

        side.Reset();
        side.Prefill(tokenizer.EncodeToIds(" no sums here").ToArray());
        Assert.True(side.Verdict.Silent);

        var alone = new SideBySideSession(new DecodeSession(plan, store, null, WeightWorkingSet.ResidentF32), Array.Empty<IEntailAdapter>());
        alone.Prefill(tokenizer.EncodeToIds(" 12+34=").ToArray());
        Assert.True(alone.Verdict.Silent);
        Assert.Equal(0, alone.Choose().Token);
    }

    private static string Maths => File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "mathematics.entail.txt"));

    /// <summary>The ring has to give the same answers as holding every token,
    /// so the text runs well past the program's window, and past it again.</summary>
    [Fact]
    public void Running_The_Statements_Agrees_With_The_Interpreter_At_Every_Token()
    {
        using var dir = new TempDir();
        var (checkpoint, _) = Partner(dir.Path);
        EntailSparseAdapter.Write(Maths, checkpoint, Path.Combine(dir.Path, "sparse"));
        using var sparse = EntailSparseAdapter.Open(Path.Combine(dir.Path, "sparse"), checkpoint);
        var tokenizer = HfTokenizer.FromModelDir(checkpoint);
        var program = EntailCompiler.Compile(Maths);

        string text = string.Concat(Enumerable.Range(0, 40).Select(i => $" {i * 37}+{i * 91 + 5}= and {i + 2}*{i + 3}={(i + 2) * (i + 3)} then"));
        var ids = tokenizer.EncodeToIds(text).ToArray();
        var lanes = EntailInterpreter.Run(program, ids.Select(id => tokenizer.DecodeText(new List<int> { id })).ToList());
        int spoke = 0;
        for (int t = 0; t < ids.Length; t++)
        {
            var verdict = sparse.Step(ids[t]);
            var expected = EntailInterpreter.Output(program, lanes[t]);
            string? said = verdict.Say is { } id ? tokenizer.DecodeText(new List<int> { id }) : verdict.Silent ? null : string.Empty;
            Assert.Equal(expected, said);
            spoke += said is null ? 0 : 1;
        }
        Assert.True(spoke > 40);
    }

    /// <summary>A server keeps a copy of each reader beside a conversation's saved state and reads the next
    /// turn on from a copy of that. The copy has to go on exactly as the reader it was made from: every lane
    /// and every verdict, through a rewind, and without either changing the other.</summary>
    [Theory]
    [InlineData("mathematics")]
    [InlineData("calendar")]
    [InlineData("programmer")]
    [InlineData("brackets")]
    [InlineData("reverse")]
    public void A_Copied_Reader_Reads_On_As_The_One_It_Was_Copied_From(string name)
    {
        using var dir = new TempDir();
        string source = File.ReadAllText(EntailTests.RepoFile("scripts", "entail", name + ".entail.txt"));
        var (checkpoint, _) = Partner(dir.Path);
        EntailSparseAdapter.Write(source, checkpoint, Path.Combine(dir.Path, "sparse"));
        using var straight = EntailSparseAdapter.Open(Path.Combine(dir.Path, "sparse"), checkpoint);
        var tokenizer = HfTokenizer.FromModelDir(checkpoint);
        string text = string.Concat(Enumerable.Range(0, 10).Select(i =>
            $" The sum {i * 37}+{i * 91 + 5}= and 0x{i * 29 + 3:X} ^ 0x{i * 7 + 1:X} = and what day of the week was {i + 1} March 20{i + 10}? " +
            $"Is ([{{}}]){(i % 2 == 0 ? ")" : "")} balanced? Write the string \"ab{i}c d\" backwards. The sum {i * 37}+{i * 91 + 5}= again, only words after it."));
        var ids = new List<int>();
        foreach (Match word in Regex.Matches(text, @" ?\S+"))
        {
            try
            {
                ids.AddRange(tokenizer.EncodeToIds(word.Value));
            }
            catch (TokenizerException)
            {
            }
        }
        Assert.True(ids.Count > 400);

        static string Said(EntailVerdict v) =>
            $"{v.Say}|{string.Join(',', (v.Allowed ?? new HashSet<int>()).Order())}|{string.Join(',', v.Banned.Order())}";

        // Read on from a copy made at each of several places, the copy of a copy included.
        IEntailAdapter reader = straight.Sibling();
        int rewound = -1;
        for (int t = 0; t < ids.Count; t++)
        {
            if (t % 61 == 60)
            {
                var copy = reader.Copy();
                Assert.NotNull(copy);
                // The one it was copied from reads something else, and the copy is none the wiser.
                reader.Step(ids[(t * 7) % ids.Count]);
                reader.Dispose();
                reader = copy!;
            }
            var a = straight.Step(ids[t]);
            var b = reader.Step(ids[t]);
            Assert.True(straight.Row.SequenceEqual(((EntailSparseAdapter)reader).Row), $"token {t}");
            Assert.True(straight.Outputs.SequenceEqual(((EntailSparseAdapter)reader).Outputs), $"token {t}");
            Assert.Equal(Said(a), Said(b));
            Assert.Equal(straight.RewindLimit, reader.RewindLimit);
            if (t % 97 == 96 && t > rewound && reader.RewindLimit >= 3)
            {
                straight.Rewind(3);
                reader.Rewind(3);
                rewound = t;
                t -= 3;
            }
        }
        reader.Dispose();
    }

    /// <summary>A step runs only the neurons whose inputs differ from rest. Every lane has to come
    /// out as it does when every neuron runs, to the last bit, through sums, prose and a rewind.</summary>
    [Theory]
    [InlineData("mathematics")]
    [InlineData("calendar")]
    [InlineData("programmer")]
    [InlineData("brackets")]
    [InlineData("reverse")]
    public void Running_Only_What_Changed_Leaves_Every_Lane_As_Running_Everything_Does(string name)
    {
        using var dir = new TempDir();
        string source = File.ReadAllText(EntailTests.RepoFile("scripts", "entail", name + ".entail.txt"));
        var (checkpoint, _) = Partner(dir.Path);
        EntailSparseAdapter.Write(source, checkpoint, Path.Combine(dir.Path, "sparse"));
        using var quick = EntailSparseAdapter.Open(Path.Combine(dir.Path, "sparse"), checkpoint);
        using var all = EntailSparseAdapter.Open(Path.Combine(dir.Path, "sparse"), checkpoint, changesOnly: false);
        var tokenizer = HfTokenizer.FromModelDir(checkpoint);

        string text = string.Concat(Enumerable.Range(0, 12).Select(i =>
            $" The sum {i * 37}+{i * 91 + 5}= and 0x{i * 29 + 3:X} ^ 0x{i * 7 + 1:X} = so, in GF(2^8) with polynomial 0x11B, 0x{i * 19 + 2:X} * 0x{i + 3:X} = " +
            $"and what day of the week was {i + 1} March 20{i + 10}? Is ([{{}}]){(i % 2 == 0 ? ")" : "")} balanced? Write the string \"ab{i}c d\" backwards. Nothing here is a sum, only words, for a while."));
        // (word by word: the partner's tokens are single characters, and it does not have them all)
        var ids = new List<int>();
        foreach (Match word in Regex.Matches(text, @" ?\S+"))
        {
            try
            {
                ids.AddRange(tokenizer.EncodeToIds(word.Value));
            }
            catch (TokenizerException)
            {
            }
        }
        Assert.True(ids.Count > 400);
        int most = 0, least = int.MaxValue, rewound = -1;
        for (int t = 0; t < ids.Count; t++)
        {
            quick.Step(ids[t]);
            all.Step(ids[t]);
            Assert.True(all.Row.SequenceEqual(quick.Row), $"token {t}");
            Assert.True(all.Outputs.SequenceEqual(quick.Outputs));
            most = Math.Max(most, quick.NeuronsRun);
            least = Math.Min(least, quick.NeuronsRun);
            // Three tokens taken back and read again, once at each such place.
            if (t % 97 == 96 && t > rewound && quick.RewindLimit >= 3)
            {
                quick.Rewind(3);
                all.Rewind(3);
                rewound = t;
                t -= 3;
            }
        }
        Assert.Equal(all.Neurons, all.NeuronsRun);
        Assert.True(most > least);
        Assert.True(least < quick.Neurons / 2, $"{least} of {quick.Neurons} neurons at the quietest token");
    }

    [Fact]
    public void Statements_And_Dense_Weights_Give_The_Same_Verdicts()
    {
        using var dir = new TempDir();
        var (checkpoint, _) = Partner(dir.Path);
        var denseDir = Adapter(dir.Path, "dense", EntailCompiler.Compile(Maths), checkpoint);
        EntailSparseAdapter.Write(Maths, checkpoint, Path.Combine(dir.Path, "sparse"));
        using var dense = EntailAdapterRunner.Load(denseDir, checkpoint);
        using var sparse = EntailAdapterRunner.Load(Path.Combine(dir.Path, "sparse"), checkpoint);
        Assert.IsType<EntailAdapterRunner>(dense);
        Assert.IsType<EntailSparseAdapter>(sparse);

        var ids = HfTokenizer.FromModelDir(checkpoint).EncodeToIds(" 12+34=46 and 7*8=56, not 99-1 but 144/12=12").ToArray();
        dense.Prefill(ids[..1]);
        sparse.Prefill(ids[..1]);
        foreach (int id in ids[1..])
        {
            var a = dense.Step(id);
            var b = sparse.Step(id);
            Assert.Equal(a.Say, b.Say);
            Assert.Equal(a.Silent, b.Silent);
            Assert.Equal(a.Banned.Order(), b.Banned.Order());
        }
    }

    /// <summary>Speculation steps an adapter through drafts and takes back the
    /// ones not kept: what it says on the kept text must be what reading the
    /// text straight through says, for a program with heads over a window and
    /// for one that matches the text against itself (repeat).</summary>
    [Theory]
    [InlineData("maths")]
    [InlineData("repeat")]
    public void Rewinding_Drafts_Gives_What_Reading_Straight_Through_Gives(string which)
    {
        using var dir = new TempDir();
        var (checkpoint, _) = Partner(dir.Path);
        string source = which == "maths"
            ? Maths
            : "program circling\nstate again, a\nrepeat again over 2 times 1\ntoken \"x\" means a = 1\nstate both\nentail both when again, a\nemit \"y\" when both";
        EntailSparseAdapter.Write(source, checkpoint, Path.Combine(dir.Path, "sparse"));
        using var straight = EntailSparseAdapter.Open(Path.Combine(dir.Path, "sparse"), checkpoint);
        var drafted = (EntailSparseAdapter)straight.Sibling();
        var tokenizer = HfTokenizer.FromModelDir(checkpoint);
        string text = which == "maths"
            ? string.Concat(Enumerable.Repeat(" 12+34=46 and 7*8=56, not 99-1 but 144/12=12;", 6))
            : string.Concat(Enumerable.Repeat(" a x b x a x c x a x", 8));
        var ids = tokenizer.EncodeToIds(text).ToArray();
        var vocabulary = ids.Distinct().ToArray();
        var random = new Random(7);

        var expected = ids.Select(straight.Step).ToArray();
        Assert.Contains(expected, v => !v.Silent);
        int at = 0;
        while (at < ids.Length)
        {
            // A step: the true next token, then up to 7 drafts that follow the
            // text for a while and then go wrong.
            int drafts = random.Next(0, 8);
            int right = random.Next(0, drafts + 1);
            var rows = new List<int> { ids[at] };
            for (int d = 1; d <= drafts; d++)
            {
                rows.Add(d <= right && at + d < ids.Length ? ids[at + d] : vocabulary[random.Next(vocabulary.Length)]);
            }
            Assert.True(drafted.CanRewind(rows.Count - 1));
            var verdicts = rows.Select(drafted.Step).ToArray();
            int kept = 0;
            while (kept < rows.Count && at + kept < ids.Length && rows[kept] == ids[at + kept])
            {
                var (a, b) = (expected[at + kept], verdicts[kept]);
                Assert.Equal(a.Say, b.Say);
                Assert.Equal(a.Silent, b.Silent);
                Assert.Equal(a.Banned.Order(), b.Banned.Order());
                kept++;
            }
            drafted.Rewind(rows.Count - kept);
            at += kept;
        }
    }

    [Fact]
    public void Readers_Of_One_Program_Keep_Their_Own_Place()
    {
        using var dir = new TempDir();
        var (checkpoint, _) = Partner(dir.Path);
        EntailSparseAdapter.Write(Maths, checkpoint, Path.Combine(dir.Path, "sparse"));
        using var one = EntailSparseAdapter.Open(Path.Combine(dir.Path, "sparse"), checkpoint);
        var two = one.Sibling();
        var tokenizer = HfTokenizer.FromModelDir(checkpoint);
        one.Prefill(tokenizer.EncodeToIds(" 12+3").ToArray());
        var other = two.Prefill(tokenizer.EncodeToIds(" 2+2=").ToArray());
        var first = one.Step(tokenizer.EncodeToIds("4")[0]);
        Assert.Equal(tokenizer.EncodeToIds("4")[0], other.Say);
        Assert.True(first.Silent);
        one.Reset();
        Assert.Equal(tokenizer.EncodeToIds("4")[0], one.Prefill(tokenizer.EncodeToIds(" 2+2=").ToArray()).Say);
    }

    [Fact]
    public void A_Mask_Reaches_The_Sampler_Through_The_Weights()
    {
        using var dir = new TempDir();
        var (checkpoint, _) = Partner(dir.Path);
        var program = EntailCompiler.Compile("state a, b\ntoken \"x\" means a = 1\nentail b when a\nonly \"y\", \"z\" when b");
        var adapterDir = Adapter(dir.Path, "mask", program, checkpoint);
        var tokenizer = HfTokenizer.FromModelDir(checkpoint);
        using var adapter = EntailAdapterRunner.Open(adapterDir, checkpoint);

        var verdict = adapter.Prefill(tokenizer.EncodeToIds("x").ToArray());
        Assert.False(verdict.Silent);
        Assert.True(verdict.Permits(tokenizer.EncodeToIds("y")[0]));
        Assert.False(verdict.Permits(tokenizer.EncodeToIds("q")[0]));

        adapter.Reset();
        Assert.True(adapter.Prefill(tokenizer.EncodeToIds("q").ToArray()).Silent);
    }
}
