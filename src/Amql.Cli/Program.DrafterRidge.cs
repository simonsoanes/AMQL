using System.Text.Json;
using Amql.Inference;
using Amql.Train;
using Amql.Train.Block;

namespace Amql.Cli;

// drafter train … --score --study --study-ridge <conversations> --study-text <conversations.jsonl>
//   Study C8: the best linear reader. Ridge regression from the taps at the position before an anchor (one prompt
//   pass, as training stores them) to the model's own hidden state at the anchor and the next rows (each read
//   through the model's head): what a drafter that only reads its newest context row, linearly, would keep. Fitted
//   on data replies (the first records of --study-text), scored on the held-out anchors. Also the same reader from
//   the drafter's fc output (fc of the same taps, then hidden_norm): how much of what it needs the fc keeps.
internal static partial class Program
{
    private static int DrafterRidge(string[] args, IBackend gpu, DrafterTrainerParts parts, DrafterJobOptions o, BlockTapSource source,
        List<BlockExample> heldOut, IReadOnlyList<string> heldPrompts, string dir, string outDir, Action<string> log)
    {
        var trainer = parts.Trainer;
        int block = parts.Policy.Block, drafts = block - 1, width = source.TapWidth, h = parts.Hidden;
        int conversations = IntOption(args, "--study-ridge", 200);
        string textPath = OptionValue(args, "--study-text") ?? throw new CliException("--study-ridge reads data replies from --study-text <conversations.jsonl>");
        var (prompt, _, tokenizer, endOfTurn) = DrafterPrompter(dir);
        var held = new HashSet<string>(heldPrompts, StringComparer.Ordinal);
        int targets = drafts * h;   // the hidden rows at the anchor and after it: row j (1 … drafts) reads s0 − 1 + j

        // XᵀX and XᵀY on the device, a few thousand rows at a time.
        using var g = gpu.Zeros(width, width);
        using var gy = gpu.Zeros(width, targets);
        const int chunk = 1024;
        var xs = new float[chunk * width];
        var ys = new float[(long)chunk * targets];
        int inChunk = 0;
        long rows = 0;
        using var xc = gpu.Alloc(chunk, width);
        using var yc = gpu.Alloc(chunk, targets);
        void Flush()
        {
            if (inChunk == 0) return;
            gpu.Upload(xc, xs.AsSpan(0, inChunk * width));
            gpu.Upload(yc, ys.AsSpan(0, inChunk * targets));
            gpu.Gemm(true, false, width, width, inChunk, 1f, xc, 0, width, xc, 0, width, 1f, g, 0, width);
            gpu.Gemm(true, false, width, targets, inChunk, 1f, xc, 0, width, yc, 0, targets, 1f, gy, 0, targets);
            rows += inChunk;
            inChunk = 0;
        }
        var keep = source.KeepHidden;
        source.KeepHidden = true;
        int used = 0;
        var rng = new Random(99);
        foreach (string line in File.ReadLines(textPath))
        {
            if (used >= conversations) break;
            var messages = DrafterConversation(line, o.Skips);
            int u = messages?.FindIndex(m => m.Role == "user") ?? -1;
            if (messages is null || u < 0 || u + 1 >= messages.Count || messages[u + 1].Role != "assistant" || held.Contains(messages[u].Content)) continue;
            var ids = prompt(messages[u].Content);
            var reply = tokenizer.EncodeToIds(messages[u + 1].Content).ToArray();
            int[] all = [.. ids, .. reply.Take(o.MaxTokens)];
            if (endOfTurn >= 0 && reply.Length <= o.MaxTokens) all = [.. all, endOfTurn];
            if (all.Length > o.MaxPositions || reply.Length < 64) continue;
            if (source.Text(all, ids.Length, rng) is not { } t) continue;
            used++;
            var taps = t.With([]).Taps;
            var hid = t.With([]).Hidden!;
            // Anchors at s0 in the reply: features the taps at s0 − 1, targets the hidden rows s0 … s0 + drafts − 1.
            for (int s0 = ids.Length; s0 + drafts < all.Length; s0++)
            {
                Array.Copy(taps, (long)(s0 - 1) * width, xs, (long)inChunk * width, width);
                Array.Copy(hid, (long)s0 * h, ys, (long)inChunk * targets, targets);
                if (++inChunk == chunk) Flush();
            }
        }
        Flush();
        source.KeepHidden = keep;
        log($"ridge:      {used} data replies, {rows:N0} positions, {width} features (the taps at the position before the anchor)");

        // The held-out anchors' features, and the truth.
        var eval = heldOut.SelectMany(ex => ex.Anchors.Select(s0 => (ex, s0))).Where(p => p.s0 >= 1 && p.s0 + drafts < p.ex.Tokens.Length).ToList();
        var ex0 = new float[(long)eval.Count * width];
        for (int i = 0; i < eval.Count; i++) Array.Copy(eval[i].ex.Taps, (long)(eval[i].s0 - 1) * width, ex0, (long)i * width, width);

        var result = new Dictionary<string, object> { ["fit_positions"] = rows, ["fit_replies"] = used, ["eval_anchors"] = eval.Count };
        var gHost = g.ToArray();
        double trace = 0;
        for (int i = 0; i < width; i++) trace += gHost[(long)i * width + i];
        // --study-ridge-fc: only the reader from the drafter's fc (the one from the taps is the same for every drafter).
        void Save() => File.WriteAllText(Path.Combine(outDir, "ridge.json"), JsonSerializer.Serialize(result, new JsonSerializerOptions { WriteIndented = true }));
        // Largest λ first, each on its own: a Gram summed in f32 may not factor at the smallest.
        foreach (double rel in HasOption(args, "--study-ridge-fc") ? [] : new[] { 1e-2, 1e-3, 1e-4 })
        {
            try
            {
                using var w = RidgeSolve(gpu, gHost, gy, width, targets, rel * trace / width);
                var line = ReaderScore(gpu, trainer, ex0, eval, w, width, h, drafts, out var rowsKept, out double kept);
                log($"ridge:      taps, λ {rel:G1}·mean(diag): {line}");
                result[$"taps_lambda_{rel:G1}"] = new { kept_a_block = kept, rows = rowsKept };
            }
            catch (InvalidOperationException e)
            {
                log($"ridge:      taps, λ {rel:G1}·mean(diag): {e.Message}");
            }
            Save();
        }

        // The same through the drafter's fc (before hidden_norm): features F·x, so F G Fᵀ and F·XᵀY.
        if (trainer.Parameters.FirstOrDefault(p => p.Name == "fc.weight") is { } fc)
        {
            var f = fc.Var.Value.ToArray();   // [h × width]
            var norm = trainer.Parameters.FirstOrDefault(p => p.Name == "hidden_norm.weight")?.Var.Value.ToArray();
            using var fd = gpu.Alloc(h, width);
            gpu.Upload(fd, f);
            using var gf = gpu.Alloc(h, width);
            gpu.Gemm(false, false, h, width, width, 1f, fd, 0, width, g, 0, width, 0f, gf, 0, width);
            using var gff = gpu.Alloc(h, h);
            gpu.Gemm(false, true, h, h, width, 1f, gf, 0, width, fd, 0, width, 0f, gff, 0, h);
            using var gyf = gpu.Alloc(h, targets);
            gpu.Gemm(false, false, h, targets, width, 1f, fd, 0, width, gy, 0, targets, 0f, gyf, 0, targets);
            var gffHost = gff.ToArray();
            double tf = 0;
            for (int i = 0; i < h; i++) tf += gffHost[(long)i * h + i];
            // Features of the eval anchors through fc (before the norm: a linear reader of fc's output, scale aside).
            var fx = new float[(long)eval.Count * h];
            using (var xe = gpu.Alloc(eval.Count, width))
            using (var fe = gpu.Alloc(eval.Count, h))
            {
                gpu.Upload(xe, ex0);
                gpu.Gemm(false, true, eval.Count, h, width, 1f, xe, 0, width, fd, 0, width, 0f, fe, 0, h);
                fe.ToArray().CopyTo(fx, 0);
            }
            foreach (double rel in new[] { 1e-2, 1e-3, 1e-4 })
            {
                try
                {
                    using var w = RidgeSolve(gpu, gffHost, gyf, h, targets, rel * tf / h);
                    var line = ReaderScore(gpu, trainer, fx, eval, w, h, h, drafts, out var rowsKept, out double kept);
                    log($"ridge:      fc output, λ {rel:G1}·mean(diag): {line}");
                    result[$"fc_lambda_{rel:G1}"] = new { kept_a_block = kept, rows = rowsKept };
                }
                catch (InvalidOperationException e)
                {
                    log($"ridge:      fc output, λ {rel:G1}·mean(diag): {e.Message}");
                }
            }
            result["hidden_norm_present"] = norm is not null;
        }
        Save();
        return 0;
    }

    /// <summary>W = (G + λI)⁻¹ B, G [n × n] on the host, B [n × m] on the device: G + λI = LLᵀ by Cholesky (double, on
    /// the host), L⁻¹ likewise, then W = L⁻ᵀ (L⁻¹ B) on the device.</summary>
    private static Tensor RidgeSolve(IBackend gpu, float[] g, Tensor b, int n, int m, double lambda)
    {
        var l = new double[(long)n * n];
        for (long i = 0; i < (long)n * n; i++) l[i] = g[i];
        for (int i = 0; i < n; i++) l[(long)i * n + i] += lambda;
        var par = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, Environment.ProcessorCount / 2) };
        for (int j = 0; j < n; j++)
        {
            long jj = (long)j * n;
            double d = l[jj + j];
            for (int k = 0; k < j; k++) d -= l[jj + k] * l[jj + k];
            if (d <= 0) throw new InvalidOperationException($"the ridge system is not positive definite at {j} ({d})");
            double s = Math.Sqrt(d);
            l[jj + j] = s;
            Parallel.For(j + 1, n, par, i =>
            {
                long ii = (long)i * n;
                double v = l[ii + j];
                for (int k = 0; k < j; k++) v -= l[ii + k] * l[jj + k];
                l[ii + j] = v / s;
            });
        }
        // L⁻¹, a column at a time (lower triangular).
        var inv = new float[(long)n * n];
        Parallel.For(0, n, par, c =>
        {
            var y = new double[n];
            y[c] = 1.0 / l[(long)c * n + c];
            inv[(long)c * n + c] = (float)y[c];
            for (int i = c + 1; i < n; i++)
            {
                long ii = (long)i * n;
                double v = 0;
                for (int k = c; k < i; k++) v -= l[ii + k] * y[k];
                y[i] = v / l[ii + i];
                inv[ii + c] = (float)y[i];
            }
        });
        using var li = gpu.Alloc(n, n);
        gpu.Upload(li, inv);
        using var t = gpu.Alloc(n, m);
        gpu.Gemm(false, false, n, m, n, 1f, li, 0, n, b, 0, m, 0f, t, 0, m);
        var w = gpu.Alloc(n, m);
        gpu.Gemm(true, false, n, m, n, 1f, li, 0, n, t, 0, m, 0f, w, 0, m);
        return w;
    }

    /// <summary>The reader X·W at each eval anchor, rows 1 … drafts through the model's head, against the truth.</summary>
    private static string ReaderScore(IBackend gpu, BlockDrafterTrainer trainer, float[] x, List<(BlockExample ex, int s0)> eval, Tensor wd,
        int n, int h, int drafts, out double[] rowsKept, out double kept)
    {
        int targets = wd.Cols;
        using var xd = gpu.Alloc(eval.Count, n);
        gpu.Upload(xd, x);
        using var yd = gpu.Alloc(eval.Count, targets);
        gpu.Gemm(false, false, eval.Count, targets, n, 1f, xd, 0, n, wd, 0, targets, 0f, yd, 0, targets);
        var y = yd.ToArray();
        var past = new int[drafts];
        long sum = 0;
        for (int i = 0; i < eval.Count; i++)
        {
            var tokens = trainer.Predict(y.AsSpan((int)((long)i * targets), drafts * h), drafts);
            var (ex, s0) = eval[i];
            int k = 0;
            while (k < drafts && tokens[k] == ex.Tokens[s0 + 1 + k]) k++;
            for (int j = 0; j < k; j++) past[j]++;
            sum += k;
        }
        rowsKept = past.Select(p => p / (double)eval.Count).ToArray();
        kept = sum / (double)eval.Count;
        return $"{eval.Count} anchors, {kept:F2} kept a block, rows 1-{drafts} kept [{string.Join(" ", rowsKept.Select(r => $"{100 * r:F1}"))}] %";
    }
}
