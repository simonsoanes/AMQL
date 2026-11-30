using System.Globalization;
using Amql.Inference;
using Amql.Merge;
using Amql.Vindex3;

namespace Amql.Cli;

// ── distil drafter: a drafter fitted for a model that ships none ─────────────
//
// A drafter guesses the tokens after the one just chosen, and the model checks the guesses in one
// pass; each guess it would have made itself is a token for the price of a row. A model with no
// drafter of its own gets one here by calculation. After a step the model's last hidden state h_t
// is to hand, and so is the embedding e of the token just chosen. One matrix reads both,
//
//     ŷ = W [ norm(e) ; norm(norm(h_t)) ]
//
// and ŷ goes through the final norm and the model's head, as the model's own last residual does.
// W is the ridge least-squares fit of ŷ to the residual the model really had at the next position.
// Nothing else is added: no layer, no cache. `distil lens` is where this shape came from: read
// through a fitted map, the model's first layers give its choice no more often than these two
// inputs do, and they cost a share of a step each draft.
//
// A copy of a late layer between W and the head (what generate-mtp builds) held half as many
// drafts on the same model: that layer expects the residual of a position the model has worked
// through, and a linear map cannot make one.
//
// What it is fitted on matters as much as how. --prompts takes questions, lets the model answer
// each (greedily, reasoning and all) and fits on its own replies, which is the text it will be
// drafting. --text fits on a file as it stands.
//
// The second and later drafts of a step read the drafter's own normed ŷ in place of h. A map
// fitted on the model's states alone has never seen one of those, so after the first fit the
// positions are added again with the drafter's own ŷ as the state, and W is fitted to both
// (--rounds, 2 by default; 1 is the plain fit).
//
// How sure a draft is of itself decides whether it is checked: a draft is checked when its share
// is over a fixed floor. Checking costs a row of the verify (--row-cost of a step, 0.15 unless
// given), so the floor should fall where a draft holds about that often. The drafter's own norm
// gain is scaled by one number, chosen on the held-out positions as the scale at which checking
// the drafts over the floor gains most. Its choices do not change, only which are checked.

internal static partial class Program
{
    // distil drafter <container> (--prompts <file> [--max-tokens 384] | --text <corpus.txt> [--window 512])
    //   [--sample 32768] [--eval 2048] [--rounds 2] [--ridge 1e-2] [--vocab 32768] [--row-cost 0.15] [--no-calibration] [--replace] [--dry-run]
    private static int DistilDrafter(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil drafter requires a container directory");
        string? textPath = OptionValue(args, "--text"), promptsPath = OptionValue(args, "--prompts");
        if ((textPath is null) == (promptsPath is null))
        {
            throw new CliException("give --prompts <file> (the model's own replies to them are fitted on) or --text <corpus.txt>");
        }
        int sample = IntOption(args, "--sample", 32768), eval = IntOption(args, "--eval", 2048), window = IntOption(args, "--window", 512);
        int maxTokens = IntOption(args, "--max-tokens", 384), rounds = Math.Max(1, IntOption(args, "--rounds", 2));
        double ridge = DoubleOption(args, "--ridge", 1e-2);
        bool replace = HasOption(args, "--replace"), dryRun = HasOption(args, "--dry-run"), thinking = HasOption(args, "--think");
        var tokenizer = Tokenizer(dir);

        // A row is a position: the embedding of its token, the residual the final norm reads there,
        // the model's choice after it, and whether the row before it is the position before it.
        var embed = new List<float[]>();
        var last = new List<float[]>();
        var truth = new List<int>();
        var token = new List<int>();
        var follows = new List<bool>();
        float[] gain, head;
        float[]? shift;
        int d, vocab;
        NormOp norm;
        {
            using var container = Vindex3Container.Open(dir);
            using var store = container.CreateOperandStore();
            var (session, engine, plan) = DistilEngine(store, container, args);
            using var _s = session;
            norm = plan.FinalNorm ?? throw new CliException("a fitted drafter reads a final norm, and this model ends in a mixer over several streams");
            var output = plan.Output ?? throw new CliException("the model has no output head");
            if (plan.RunsByVisit)
            {
                throw new CliException("this model runs its layers by visits, and drafts are not checked on that path yet");
            }
            d = plan.HiddenSize;
            int final = plan.Schedule.Count - 1;
            vocab = Math.Min(IntOption(args, "--vocab", engine.DraftVocab), output.VocabSize);

            // Runs a sequence a token at a time, keeping the rows from `from` on.
            void Read(IReadOnlyList<int> ids, int from)
            {
                float[]? e = null, y = null;
                engine.ResidualTap = (i, r) =>
                {
                    if (i == -1) e = r;
                    if (i == final) y = r;
                };
                var seq = engine.NewSequence();
                try
                {
                    if (from > 0)
                    {
                        engine.Prefill(seq, ids.Take(from).ToArray());
                    }
                    for (int t = from; t < ids.Count && embed.Count < sample; t++)
                    {
                        int choice = LensMax(engine.Prefill(seq, new[] { ids[t] }));
                        embed.Add(e!);
                        last.Add(y!);
                        truth.Add(choice);
                        token.Add(ids[t]);
                        follows.Add(t > from);
                    }
                }
                finally
                {
                    engine.ResidualTap = null;
                    engine.Release(seq);
                }
                Console.Error.Write($"\rread {embed.Count}/{sample} positions");
            }

            if (textPath is not null)
            {
                var ids = tokenizer.EncodeToIds(File.ReadAllText(textPath));
                for (int start = 0; start < ids.Count && embed.Count < sample; start += window)
                {
                    Read(ids.Skip(start).Take(window).ToList(), 0);
                }
            }
            else
            {
                var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
                var stop = ResolveStopTokens(dir, tokenizer);
                var variables = EffortVariables(args);
                foreach (string prompt in Lines(promptsPath!))
                {
                    if (embed.Count >= sample)
                    {
                        break;
                    }
                    var ids = PromptIds(template, tokenizer, [], prompt, thinking, variables);
                    var reply = Greedy(engine, ids, stop, maxTokens);
                    // From the prompt's last token on: its row is where the reply's first token is chosen.
                    Read([.. ids, .. reply], ids.Length - 1);
                }
            }
            Console.Error.WriteLine();
            gain = store.ResolveWidened(norm.Weight).Values;
            shift = norm.Bias is { } b ? store.ResolveWidened(b).Values : null;
            head = store.ResolveWidened(output.Projection).Values.AsSpan(0, checked(vocab * d)).ToArray();
        }
        int n = embed.Count;
        if (eval < 1 || n - eval < 4 * d)
        {
            throw new CliException($"{n} positions were read: after {eval} held out, a model {d} wide wants at least {4 * d} to fit on (more prompts, or a longer text)");
        }

        // What the drafter reads at a position: the token's embedding, normed, beside a hidden state
        // (the model's, final-normed, or the drafter's own from the draft before), normed again.
        int w = 2 * d;
        var options = new ParallelOptions { MaxDegreeOfParallelism = ComputeBudget.Cores };
        void Features(ReadOnlySpan<float> embedding, ReadOnlySpan<float> hidden, Span<float> x)
        {
            FinalNormalise(embedding, gain, shift, norm, x[..d]);
            FinalNormalise(hidden, gain, shift, norm, x[d..]);
        }
        var normedLast = new float[n][];
        Parallel.For(0, n, options, i =>
        {
            normedLast[i] = new float[d];
            FinalNormalise(last[i], gain, shift, norm, normedLast[i]);
        });

        // The drafter's residual at each of some rows, from the given state before each.
        float[] Drafted(float[] projector, int[] rows, Func<int, float[]> stateBefore)
        {
            var residuals = new float[(long)rows.Length * d];
            Parallel.For(0, rows.Length, options, () => new float[w], (r, _, x) =>
            {
                Features(embed[rows[r]], stateBefore(r), x);
                for (int o = 0; o < d; o++)
                {
                    residuals[r * d + o] = LensDot(projector.AsSpan(o * w, w), x);
                }
                return x;
            }, _ => { });
            return residuals;
        }
        float[][] Normed(float[] residuals, int count)
        {
            var normed = new float[count][];
            Parallel.For(0, count, options, r =>
            {
                normed[r] = new float[d];
                FinalNormalise(residuals.AsSpan(r * d, d), gain, shift, norm, normed[r]);
            });
            return normed;
        }

        int fit = n - eval;
        var fitRows = Enumerable.Range(0, fit).Where(i => follows[i]).ToArray();
        var heldRows = Enumerable.Range(fit, eval).Where(i => follows[i]).ToArray();
        // Rows whose state can also be the drafter's own: the row before has a state before it too.
        var fedRows = fitRows.Where(i => follows[i - 1]).ToArray();

        // The solver fits square maps: the targets are padded to the inputs' width and the first
        // half of the map's rows kept.
        float[] Fit(float[][]? ownState)
        {
            int count = fitRows.Length + (ownState is null ? 0 : fedRows.Length);
            var inputs = new float[(long)count * w];
            var targets = new float[(long)count * w];
            Parallel.For(0, count, options, r =>
            {
                bool own = r >= fitRows.Length;
                int i = own ? fedRows[r - fitRows.Length] : fitRows[r];
                Features(embed[i], own ? ownState![r - fitRows.Length] : normedLast[i - 1], inputs.AsSpan(r * w, w));
                last[i].CopyTo(targets.AsSpan(r * w, d));
            });
            return LeastSquares.Fit(targets, inputs, count, w, ridge).AsSpan(0, d * w).ToArray();
        }

        var projector = Fit(null);
        for (int round = 1; round < rounds; round++)
        {
            // The state the drafter itself would hand on at the row before each fed row.
            var before = fedRows.Select(i => i - 1).ToArray();
            var own = Normed(Drafted(projector, before, r => normedLast[before[r] - 1]), before.Length);
            projector = Fit(own);
        }

        // First drafts: from the model's own state.
        var first = Drafted(projector, heldRows, r => normedLast[heldRows[r] - 1]);
        var scales = Enumerable.Range(4, 27).Select(k => k * 0.05f).ToArray();   // 0.20 … 1.50
        var scaled = scales.Select(_ => new double[heldRows.Length]).ToArray();
        var (firstTokens, _) = HeadChoices(head, vocab, d, gain, shift, norm, first, heldRows.Length, scales, scaled);
        int held = Enumerable.Range(0, heldRows.Length).Count(r => firstTokens[r] == truth[heldRows[r]]);
        // The scale at which checking what is over the floor gains most: a checked draft costs a row,
        // and gains a token as often as it holds.
        double rowCost = DoubleOption(args, "--row-cost", 0.15);
        double Gain(double[] shares)
        {
            int over = 0, hits = 0;
            for (int r = 0; r < shares.Length; r++)
            {
                if (shares[r] >= DraftPace.Floor)
                {
                    over++;
                    hits += firstTokens[r] == truth[heldRows[r]] ? 1 : 0;
                }
            }
            return (1.0 + (double)hits / shares.Length) / (1.0 + rowCost * over / shares.Length);
        }
        int calibrated = Enumerable.Range(0, scales.Length).MaxBy(k => Gain(scaled[k]));
        float scale = HasOption(args, "--no-calibration") ? 1f : scales[calibrated];
        var firstShares = HasOption(args, "--no-calibration") ? scaled[Array.IndexOf(scales, scales.MinBy(x => Math.Abs(x - 1f)))] : scaled[calibrated];
        int sure = 0, sureHeld = 0;
        for (int r = 0; r < heldRows.Length; r++)
        {
            bool hit = firstTokens[r] == truth[heldRows[r]];
            sure += firstShares[r] >= DraftPace.Floor ? 1 : 0;
            sureHeld += firstShares[r] >= DraftPace.Floor && hit ? 1 : 0;
        }

        // Second drafts: where the first held and the text went the way the model chose, the next
        // position is read from the drafter's own state.
        var chain = Enumerable.Range(0, heldRows.Length - 1)
            .Where(r => heldRows[r + 1] == heldRows[r] + 1 && firstTokens[r] == truth[heldRows[r]] && token[heldRows[r] + 1] == truth[heldRows[r]]).ToArray();
        int secondHeld = 0;
        if (chain.Length > 0)
        {
            var firstNormed = Normed(first, heldRows.Length);
            var nextRows = chain.Select(r => heldRows[r + 1]).ToArray();
            var second = Drafted(projector, nextRows, c => firstNormed[chain[c]]);
            var (secondTokens, _) = HeadChoices(head, vocab, d, gain, shift, norm, second, nextRows.Length);
            secondHeld = secondTokens.Where((t, c) => t == truth[nextRows[c]]).Count();
        }

        double a1 = (double)held / heldRows.Length, a2 = chain.Length > 0 ? (double)secondHeld / chain.Length : 0;
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{fitRows.Length} positions fitted{(rounds > 1 ? $" ({fedRows.Length} again from the drafter's own state)" : "")}, {heldRows.Length} held out; a first draft holds at {100 * a1:F1}% of them"));
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"its norm scaled by {scale:F2}: sure of itself ({DraftPace.Floor:F2} or more) at {100.0 * sure / heldRows.Length:F1}%, and right at {(sure > 0 ? 100.0 * sureHeld / sure : 0):F1}% of those"));
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"a second draft holds at {100 * a2:F1}% of the {chain.Length} positions where the first did; about {1 + a1 + a1 * a2:F2} tokens a step with two drafts"));
        if (dryRun)
        {
            Console.WriteLine("dry run: nothing written");
            return ExitOk;
        }
        var report = Attach.LinearDrafter(dir, projector, scale, replace);
        Console.WriteLine($"attached: {string.Join("; ", report.Notes)} ({report.PayloadBytes / (1024.0 * 1024):F0} MiB)");
        return ExitOk;
    }
}
