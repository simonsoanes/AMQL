using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Merge;
using Amql.Train;
using Amql.Train.Block;
using Amql.Vindex3;

namespace Amql.Cli;

// ── drafter measure: section 6's gate for a trained candidate (docs/block-drafter-generation.md) ──
//
// The candidate container holds the trained drafter (a server's drafter run writes its weights into its own linked
// copy of the served container). One engine at a time: the candidate's first (agreement with the trainer on the
// held-out anchors, then the bench with its drafts and plainly), then, with --served, the served container's (the
// bench with the drafter in service). The figures and the gate's verdict go to --out as JSON.

internal static partial class Program
{
    // drafter measure <candidate container> --state <trainer state dir> --held-out <prompts.txt> [--held-out-replies <replies.jsonl>] --out <measure.json>
    //   [--write] (the state's weights into the candidate first) [--served <container>] [--held 32] [--max-tokens 768] [--max-positions 4096] [--bench-tokens 256]
    //   [--agreement 0.97] [--over-service 0.03] [--over-plain 0.10]
    private static int DrafterMeasure(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("drafter measure requires the candidate's container directory");
        string state = OptionValue(args, "--state") ?? throw new CliException("drafter measure requires --state <the run's trainer state>");
        string heldPath = OptionValue(args, "--held-out") ?? throw new CliException("drafter measure requires --held-out <prompts.txt>");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("drafter measure requires --out <measure.json>");
        string? served = OptionValue(args, "--served");
        int steps = IntOption(args, "--bench-tokens", 256);
        var o = new DrafterJobOptions
        {
            Held = IntOption(args, "--held", 32), MaxTokens = IntOption(args, "--max-tokens", 768), MaxPositions = IntOption(args, "--max-positions", 4096),
        };
        var gate = new BlockDrafterGate
        {
            Agreement = DoubleOption(args, "--agreement", 0.97), OverService = DoubleOption(args, "--over-service", 0.03),
            OverPlain = DoubleOption(args, "--over-plain", 0.10),
        };
        var (prompt, stop, _, _) = DrafterPrompter(dir);
        var prompts = Lines(heldPath).Select(l => l.Replace("\\n", "\n")).Take(o.Held).ToList();

        var gpu = CudaBackend.TryCreate(out string? why) ?? throw new CliException($"drafter measure runs on the GPU ({why})");
        using var _g = gpu;
        gpu.CapBytes = ComputeBudget.GpuMemoryBytes is > 0 and var cap ? cap : null;
        if (HasOption(args, "--write"))
        {
            // The state's weights into the candidate first (a segment, the index and the graph replaced, never written in place).
            using var writer = DrafterJob.OpenTrainer(dir, gpu, o, forwardOnly: true);
            writer.Trainer.LoadWeights(state);
            var written = Attach.BlockDrafterWeights(dir, writer.Trainer.Weights(), null);
            Console.WriteLine($"written:    step {writer.Trainer.Steps}: {string.Join("; ", written.Notes)}");
        }
        gpu.Trim();
        DrafterAgreement agreement;
        DrafterBench candidate;
        using (var parts = DrafterJob.OpenTrainer(dir, gpu, o, forwardOnly: true))
        {
            parts.Trainer.LoadWeights(state);
            using var container = Vindex3Container.Open(dir);
            using var store = container.CreateOperandStore();
            var (session, engine, _) = DistilEngine(store, container, args);
            using var _s = session;
            if (!engine.DraftsInBlocks)
            {
                throw new CliException("the candidate's container has no block drafter the engine drafts with");
            }
            var source = new BlockTapSource(engine, parts.Policy.Block, (_, _) => throw new InvalidOperationException("greedy replies need no model choices"));
            var heldOut = OptionValue(args, "--held-out-replies") is { } madeHeld
                ? DrafterJob.HeldOutFromReplies(source, madeHeld, prompts, prompt, o.MaxTokens, log: Console.WriteLine)
                : DrafterJob.HeldOut(source, prompts, prompt, stop, o.MaxTokens);
            Console.WriteLine($"held out:   {heldOut.Count} greedy replies, {heldOut.Sum(e => e.Anchors.Length)} anchors");
            agreement = DrafterJob.Agreement(engine, parts.Trainer, parts.Policy, heldOut);
            foreach (var line in AgreementLines(agreement, parts.Policy))
            {
                Console.WriteLine(line);
            }
            gpu.Trim();
            var bench = DrafterJob.BenchPrompts.Select(prompt).ToList();
            candidate = DrafterJob.Bench(engine, bench, steps);
            Console.WriteLine($"candidate:  {candidate.Drafted:F1} tok/s ({candidate.TokensAStep:F2} tokens a step), plain {candidate.Plain:F1} tok/s, " +
                              $"{candidate.Replies - candidate.Mismatches} of {candidate.Replies} replies as plain decode");
        }
        double? inService = null;
        if (served is not null)
        {
            using var container = Vindex3Container.Open(served);
            using var store = container.CreateOperandStore();
            var (session, engine, _) = DistilEngine(store, container, args);
            using var _s = session;
            if (engine.HasDrafter)
            {
                var (servedPrompt, _, _, _) = DrafterPrompter(served);
                var bench = DrafterJob.Bench(engine, DrafterJob.BenchPrompts.Select(servedPrompt).ToList(), steps);
                inService = bench.Drafted;
                Console.WriteLine($"in service: {bench.Drafted:F1} tok/s ({bench.TokensAStep:F2} tokens a step), plain {bench.Plain:F1} tok/s");
            }
            else
            {
                Console.WriteLine("in service: no drafter");
            }
        }
        var result = gate.Judge(new BlockDrafterGate.Measured(agreement.Same, agreement.All, candidate.Replies, candidate.Mismatches,
            candidate.Plain, inService, candidate.Drafted, agreement.MarginMedian, agreement.MarginMax, agreement.Differences));
        Console.WriteLine($"gate:       {result.Summary}");
        File.WriteAllText(outPath, MeasureJson(result, agreement, candidate, inService).ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        return result.Passed ? 0 : 3;
    }

    /// <summary>What drafter measure writes: the gate's verdict and figures, the agreement's splits, the bench.</summary>
    internal static JsonObject MeasureJson(BlockDrafterGate.Result result, DrafterAgreement a, DrafterBench candidate, double? inService) => new()
    {
        ["passed"] = result.Passed,
        ["measured"] = DateTime.UtcNow.ToString("o"),
        ["figures"] = new JsonArray(result.Figures.Select(f => (JsonNode)new JsonObject
        {
            ["name"] = f.Name, ["value"] = f.Value, ["bar"] = f.Bar, ["pass"] = f.Pass, ["detail"] = f.Detail,
        }).ToArray()),
        ["agreement"] = new JsonObject
        {
            ["same"] = a.Same, ["all"] = a.All, ["whole_blocks"] = a.WholeBlocks, ["blocks"] = a.Blocks,
            ["engine_kept_a_block"] = a.EngineKept, ["trainer_kept_a_block"] = a.TrainerKept,
            ["by_place"] = new JsonObject(a.ByPlace.Select(kv => KeyValuePair.Create(kv.Key, (JsonNode?)new JsonObject { ["same"] = kv.Value.Same, ["all"] = kv.Value.All }))),
            ["by_row"] = new JsonArray(a.ByRow.Select(r => (JsonNode)new JsonObject { ["same"] = r.Same, ["all"] = r.All }).ToArray()),
            ["row_1_by_margin"] = new JsonArray(a.RowOneByMargin.Select(b => (JsonNode)new JsonObject
            {
                ["from"] = b.From, ["to"] = float.IsPositiveInfinity(b.To) ? null : b.To, ["same"] = b.Same, ["all"] = b.All,
            }).ToArray()),
            ["differences"] = a.Differences, ["margin_median"] = a.MarginMedian, ["margin_max"] = a.MarginMax,
            ["taps"] = a.TapsApart is null ? "held-out" : "engine", ["taps_apart"] = a.TapsApart, ["taps_apart_from"] = "whole",
        },
        ["bench"] = new JsonObject
        {
            ["replies"] = candidate.Replies, ["mismatches"] = candidate.Mismatches, ["plain_tok_s"] = candidate.Plain,
            ["candidate_tok_s"] = candidate.Drafted, ["tokens_a_step"] = candidate.TokensAStep, ["in_service_tok_s"] = inService,
        },
    };
}
