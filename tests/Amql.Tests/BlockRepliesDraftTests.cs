using System.Text.Json.Nodes;
using Amql.Train.Block;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Replies made with drafts (<see cref="BlockReplies"/> on an engine that drafts) on a made-up model on the CPU: a
/// verify's rows are read in order and a draft kept only while the token taken equals it, so the replies are a plain
/// decode's, at temperature 0 and, with the same seed, at 0.8, whatever the batch and however good the drafts. And
/// the check that lets <c>drafter replies --drafter-from</c> run the engine from another container.
/// </summary>
public sealed class BlockRepliesDraftTests
{
    /// <summary>A model of 13 tokens whose logits after a context are a hash of its last three tokens and length,
    /// with a drafter that drafts the model's best tokens but gets about one in eight wrong (or all, when
    /// <see cref="Wrong"/>). A step and a verify row after the same context give the same logits, as the engine's do
    /// with row invariance.</summary>
    private sealed class Made : IReplyEngine
    {
        private const int Vocab = 13;

        private sealed class Seq
        {
            public List<int> Tokens { get; } = [];
            public int[]? Verified;
        }

        private readonly List<float[]> _rows = [];

        public bool Drafts { get; init; }
        public bool Wrong { get; init; }
        public int PassRows => 8;
        public int Live { get; private set; }

        public static float[] LogitsAfter(IReadOnlyList<int> context)
        {
            var logits = new float[Vocab];
            int n = context.Count;
            for (int v = 0; v < Vocab; v++)
            {
                uint h = (uint)(n * 2654435761u) ^ (uint)v * 40503u;
                for (int k = Math.Max(0, n - 3); k < n; k++)
                {
                    h = (h ^ (uint)context[k]) * 16777619u;
                }
                logits[v] = (h >> 8 & 0xFFFF) / 65536f * 3;
            }
            return logits;
        }

        private static int Best(float[] logits) => Array.IndexOf(logits, logits.Max());

        public object NewSequence()
        {
            Live++;
            return new Seq();
        }

        public void Release(object seq) => Live--;

        public float[] Prefill(object seq, int[] prompt)
        {
            var s = (Seq)seq;
            s.Tokens.AddRange(prompt);
            return LogitsAfter(s.Tokens);
        }

        public void Step(IReadOnlyList<object> seqs, int[] tokens)
        {
            Assert.InRange(seqs.Count, 1, PassRows);
            _rows.Clear();
            for (int i = 0; i < seqs.Count; i++)
            {
                var s = (Seq)seqs[i];
                s.Tokens.Add(tokens[i]);
                s.Verified = null;
                _rows.Add(LogitsAfter(s.Tokens));
            }
        }

        public int[][] Draft(IReadOnlyList<object> seqs, int[] tokens, int count)
        {
            Assert.True(Drafts);
            return seqs.Select((q, i) =>
            {
                var context = new List<int>(((Seq)q).Tokens) { tokens[i] };
                var drafts = new int[count];
                for (int d = 0; d < count; d++)
                {
                    int best = Best(LogitsAfter(context));
                    drafts[d] = Wrong || ((uint)(context.Count * 31 + d * 17) * 2654435761u >> 16 & 7) == 0 ? (best + 1) % Vocab : best;
                    context.Add(drafts[d]);
                }
                return drafts;
            }).ToArray();
        }

        public void Verify(IReadOnlyList<object> seqs, IReadOnlyList<int[]> rows)
        {
            Assert.True(Drafts);
            Assert.InRange(rows.Sum(r => r.Length), 1, PassRows);
            _rows.Clear();
            for (int i = 0; i < seqs.Count; i++)
            {
                var s = (Seq)seqs[i];
                for (int r = 0; r < rows[i].Length; r++)
                {
                    _rows.Add(LogitsAfter([.. s.Tokens, .. rows[i][..(r + 1)]]));
                }
                s.Verified = rows[i];
            }
        }

        public ReadOnlySpan<float> Logits(int row) => _rows[row];

        public void Accept(object seq, int rows)
        {
            var s = (Seq)seq;
            Assert.NotNull(s.Verified);
            Assert.InRange(rows, 1, s.Verified!.Length);
            s.Tokens.AddRange(s.Verified[..rows]);
            s.Verified = null;
        }
    }

    private static List<ReplyPrompt> Prompts(double temperature) => Enumerable.Range(0, 11)
        .Select(i => new ReplyPrompt(100 + i, Enumerable.Range(0, 3 + i % 4).Select(k => (i * 5 + k * 3) % 13).ToArray(), 9 + 7 * (i % 5), temperature))
        .ToList();

    private static Dictionary<long, MadeReply> Replies(Made engine, int batch, List<ReplyPrompt> prompts, IReadOnlySet<int> stop, out BlockReplies maker)
    {
        maker = new BlockReplies(engine) { Batch = batch, Seed = 3 };
        var made = maker.Make(prompts, stop).ToDictionary(r => r.Index);
        Assert.Equal(0, engine.Live);
        return made;
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.8)]
    public void Drafted_Replies_Are_A_Plain_Decodes_Whatever_The_Batch_And_The_Drafts(double temperature)
    {
        var prompts = Prompts(temperature);
        foreach (var stop in new[] { new HashSet<int>(), new HashSet<int> { 4 } })
        {
            var plain = Replies(new Made(), 1, prompts, stop, out var plainMaker);
            Assert.Equal(prompts.Count, plain.Count);
            Assert.Equal(0, plainMaker.Drafted);
            if (stop.Count > 0)
            {
                Assert.Contains(plain.Values, r => r.Stopped);
            }
            foreach (bool wrong in new[] { false, true })
            {
                foreach (int batch in new[] { 1, 2, 3, 4, 8, 11 })
                {
                    var drafted = Replies(new Made { Drafts = true, Wrong = wrong }, batch, prompts, stop, out var maker);
                    foreach (var p in prompts)
                    {
                        Assert.Equal(plain[p.Index].Reply, drafted[p.Index].Reply);
                        Assert.Equal(plain[p.Index].Stopped, drafted[p.Index].Stopped);
                    }
                    if (batch == 1)
                    {
                        // One sequence checks seven drafts a pass; with good drafts it needs far fewer passes.
                        Assert.True(maker.Drafted > 0);
                        if (wrong && temperature == 0)
                        {
                            Assert.Equal(0, maker.Kept);   // above it a wrong draft is kept when it is what was drawn
                        }
                        else if (!wrong && temperature == 0)
                        {
                            Assert.True(maker.Kept > maker.Drafted / 3, $"{maker.Kept} of {maker.Drafted} kept");
                            Assert.True(maker.Passes < plainMaker.Passes / 2, $"{maker.Passes} passes against {plainMaker.Passes}");
                        }
                    }
                }
            }
        }
    }

    [Fact]
    public void Greedy_Drafted_Replies_Are_The_Models_Best_Tokens()
    {
        // Against the model itself, not only against the plain path: each token the best after the prompt and the reply so far.
        var prompts = Prompts(0);
        var drafted = Replies(new Made { Drafts = true }, 3, prompts, new HashSet<int>(), out _);
        foreach (var p in prompts)
        {
            var context = new List<int>(p.Prompt);
            foreach (int t in drafted[p.Index].Reply)
            {
                var logits = Made.LogitsAfter(context);
                Assert.Equal(Array.IndexOf(logits, logits.Max()), t);
                context.Add(t);
            }
            Assert.Equal(p.MaxTokens, drafted[p.Index].Reply.Length);
        }
    }

    private static string? Refusal(string target, string donor) =>
        (string?)ClassifyCli.Call("DrafterDonorRefusal", [typeof(string), typeof(string)], target, donor);

    /// <summary>A container's index, graph and tokenizer, enough for the check (no segments are read).</summary>
    private static void Container(string dir, string weights, string? drafter, string tokenizer = "tok")
    {
        Directory.CreateDirectory(Path.Combine(dir, "adapters", "a"));
        var reps = new JsonObject
        {
            ["target.decoder_stack@BF16"] = new JsonObject { ["object"] = "target.decoder_stack", ["segment"] = "segments/target.decoder_stack.bin", ["payload_sha256"] = weights },
        };
        var segments = new JsonObject { ["segments/target.decoder_stack"] = 1 };
        var components = new JsonArray(new JsonObject { ["id"] = "target" });
        var objects = new JsonArray(new JsonObject { ["id"] = "target.decoder_stack", ["component"] = "target" });
        if (drafter is not null)
        {
            reps["drafter.block@BF16"] = new JsonObject { ["object"] = "drafter.block", ["segment"] = "segments/drafter.block.bin", ["payload_sha256"] = drafter };
            segments["segments/drafter.block"] = 1;
            components.Add(new JsonObject { ["id"] = "block_drafter", ["layers"] = drafter.Length });
            objects.Add(new JsonObject { ["id"] = "drafter.block", ["component"] = "block_drafter" });
        }
        File.WriteAllText(Path.Combine(dir, "index.json"), new JsonObject { ["model"] = "m", ["representations"] = reps, ["segments"] = segments }.ToJsonString());
        File.WriteAllText(Path.Combine(dir, "system_graph.json"), new JsonObject { ["components"] = components, ["objects"] = objects, ["edges"] = new JsonArray() }.ToJsonString());
        File.WriteAllText(Path.Combine(dir, "tokenizer.json"), tokenizer);
        File.WriteAllText(Path.Combine(dir, "adapters", "a", "adapter.json"), "{}");
        File.WriteAllText(Path.Combine(dir, "index.json.before-block-drafter"), drafter ?? "none");   // earlier copies are not read
    }

    [Fact]
    public void Another_Containers_Drafter_Drafts_Only_For_The_Same_Model()
    {
        using var temp = new TempDir();
        string D(string name) => Path.Combine(temp.Path, name);
        Container(D("target"), "w1", "trained-drafter");
        Container(D("donor"), "w1", "radix");
        Container(D("other-weights"), "w2", "radix");
        Container(D("other-tokenizer"), "w1", "radix", tokenizer: "tok2");
        Container(D("no-drafter"), "w1", null);
        Container(D("target-without"), "w1", null);

        Assert.Null(Refusal(D("target"), D("donor")));
        Assert.Null(Refusal(D("target-without"), D("donor")));   // a target need not have a drafter of its own
        Assert.Contains("index differs", Refusal(D("target"), D("other-weights")));
        Assert.Contains("tokenizer.json", Refusal(D("target"), D("other-tokenizer")));
        Assert.Contains("no block drafter", Refusal(D("target"), D("no-drafter")));
        Assert.Contains("the container the replies are for", Refusal(D("target"), D("target")));
        File.WriteAllText(Path.Combine(D("donor"), "adapters", "a", "extra.txt"), "x");
        Assert.Contains("extra.txt", Refusal(D("target"), D("donor")));
    }
}
