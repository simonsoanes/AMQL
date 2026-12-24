using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf.Datasets;
using Amql.Hf;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Cli;

// ── train --teacher: on-policy distillation (docs/training.md, "On-policy distillation") ──

internal static partial class Program
{
    /// <summary>The on-policy options of a new run (<c>--teacher</c>, <c>--samples</c>, <c>--max-new</c>,
    /// <c>--sync-every</c>), or of a resumed one, where only the sync interval may change.</summary>
    private static void OnPolicyOptionsFrom(string[] args, TrainOptions o, bool resumed)
    {
        if (o.Grpo is not null && !HasOption(args, "--teacher"))
        {
            return;     // --reward samples too, and has read these options (Program.TrainReward.cs)
        }
        string[] fixedOptions = ["--teacher", "--samples", "--max-new"];
        if (resumed)
        {
            foreach (var name in fixedOptions.Where(n => HasOption(args, n)))
            {
                throw new CliException($"{name} cannot change on a resumed run: start a new run instead");
            }
            if (IntOptionOrNull(args, "--sync-every") is { } sync)
            {
                if (o.OnPolicy is null)
                {
                    throw new CliException("--sync-every is for a run with a --teacher");
                }
                if (sync < 1)
                {
                    throw new CliException("--sync-every must be at least 1");
                }
                o.OnPolicy.SyncEvery = sync;
            }
            return;
        }
        if (OptionValue(args, "--teacher") is not { } teacher)
        {
            foreach (var name in new[] { "--samples", "--max-new", "--sync-every" }.Where(n => HasOption(args, n)))
            {
                throw new CliException($"{name} is for on-policy distillation: name the teacher with --teacher <container> (or for reward training: --reward expect|command)");
            }
            return;
        }
        o.Teacher = Path.GetFullPath(teacher);
        o.OnPolicy = new OnPolicyOptions
        {
            Samples = IntOptionOrNull(args, "--samples") ?? 4,
            MaxNewTokens = IntOptionOrNull(args, "--max-new") ?? 256,
            SyncEvery = IntOptionOrNull(args, "--sync-every") ?? 1,
        };
        if (o.OnPolicy.Samples < 1 || o.OnPolicy.MaxNewTokens < 1 || o.OnPolicy.SyncEvery < 1)
        {
            throw new CliException("--samples, --max-new and --sync-every must each be at least 1");
        }
        if (o.OnPolicy.MaxNewTokens >= o.SeqLen)
        {
            throw new CliException($"--max-new {o.OnPolicy.MaxNewTokens} leaves no room for a prompt in --seq-len {o.SeqLen}");
        }
    }

    /// <summary>
    /// The prompts of on-policy distillation: JSONL with a <c>"prompt"</c> on each line, used as written (render it
    /// with the student's chat template first). Any <c>"completion"</c> is ignored: the student writes its own. A
    /// prompt too long to leave <paramref name="maxNew"/> tokens in a sequence loses its start.
    /// </summary>
    private static List<TrainSequence> ReadPromptSequences(string path, HfTokenizer tokenizer, int seqLen, int maxNew, out string summary)
    {
        var result = new List<TrainSequence>();
        int cut = 0, line = 0;
        int room = seqLen + 1 - maxNew;
        foreach (var raw in DataFiles.Records(path))
        {
            line++;
            if (raw.Trim().Length == 0)
            {
                continue;
            }
            JsonObject o;
            try
            {
                o = JsonNode.Parse(raw)!.AsObject();
            }
            catch (JsonException e)
            {
                throw new CliException($"{path}:{line}: not JSON ({e.Message})");
            }
            if (o["prompt"] is not JsonValue value || value.GetValueKind() != JsonValueKind.String)
            {
                throw new CliException($"{path}:{line}: each line needs a \"prompt\" (already rendered with the chat template); the student writes the completion");
            }
            var prompt = tokenizer.EncodeToIds((string)value!).ToArray();
            if (prompt.Length == 0)
            {
                throw new CliException($"{path}:{line}: empty prompt");
            }
            if (prompt.Length > room)
            {
                prompt = prompt[^room..];
                cut++;
            }
            result.Add(new TrainSequence(prompt, new bool[prompt.Length]));
        }
        if (result.Count == 0)
        {
            throw new CliException($"{path}: no prompts");
        }
        summary = $"{result.Count} prompts, {result.Sum(s => s.Tokens.Length):N0} prompt tokens" +
                  (cut > 0 ? $" ({cut} cut at the start to leave {maxNew} new tokens)" : "");
        return result;
    }

    /// <summary>
    /// The teacher, checked to share the student's token ids: every id both tokenizers know must be the same token
    /// (its string form and whether it is special), and the teacher's head must score every token the student's can.
    /// </summary>
    private static TokenPolicy OpenTeacher(string teacherDir, HfTokenizer studentTokenizer, ComponentOpPlan studentPlan, bool gpu,
        out Vindex3Container container, out OperandStore store)
    {
        if (!Directory.Exists(teacherDir))
        {
            throw new CliException($"--teacher {teacherDir}: no such container");
        }
        var teacherTokenizer = Tokenizer(ResolveTokenizerDir(teacherDir, []));
        int common = Math.Min(studentTokenizer.VocabSize, teacherTokenizer.VocabSize);
        for (int id = 0; id < common; id++)
        {
            var s = studentTokenizer.TokenInfo(id);
            var t = teacherTokenizer.TokenInfo(id);
            if (s.Representation != t.Representation || s.IsSpecial != t.IsSpecial)
            {
                throw new CliException($"the teacher's tokenizer differs from the student's at id {id} ('{s.Representation}' vs '{t.Representation}'): " +
                                       "on-policy distillation grades the student's own token ids, so both models need the same vocabulary");
            }
        }
        if (teacherTokenizer.VocabSize < studentTokenizer.VocabSize)
        {
            throw new CliException($"the teacher's tokenizer has {teacherTokenizer.VocabSize} tokens, the student's {studentTokenizer.VocabSize}");
        }
        container = Vindex3Container.Open(teacherDir);
        store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        if (plan.Output!.VocabSize < studentPlan.Output!.VocabSize)
        {
            throw new CliException($"the teacher's head scores {plan.Output.VocabSize} tokens, fewer than the student's {studentPlan.Output.VocabSize}");
        }
        return TokenPolicy.Open(plan, store, null, gpu);
    }

    /// <summary>The distiller of an on-policy run: the teacher opened (on the device engine when training on CUDA),
    /// the student's sampler built from the trainer's current weights. <paramref name="owned"/> holds the teacher's
    /// container and model, for the caller to dispose after the distiller.</summary>
    private static OnPolicyDistiller OpenDistiller(TrainOptions o, HfTokenizer tokenizer, string tokenizerDir, TrainableModel model,
        ComponentOpPlan plan, OperandStore store, WeightPatch? startPatch, IReadOnlyList<TrainSequence> prompts,
        Action<string, object> log, out IDisposable? owned)
    {
        bool gpu = model.Backend is CudaBackend;
        var teacher = OpenTeacher(o.Teacher!, tokenizer, plan, gpu, out var teacherContainer, out var teacherStore);
        owned = new Owned(teacher, teacherStore, teacherContainer);
        if (gpu && teacher.Device != "gpu")
        {
            throw new CliException($"the device engine cannot run the teacher ({teacher.Refusal}); grading on the CPU beside CUDA training " +
                                   "would be far slower than the training itself (train with --device cpu to accept that)");
        }
        var stop = ResolveStopTokens(tokenizerDir, tokenizer);
        Console.WriteLine($"teacher:   {o.Teacher} on the {teacher.Device}");
        if (stop.Count == 0)
        {
            Console.WriteLine("stop:      the student's tokenizer names no end-of-sequence token: every continuation runs to --max-new");
        }
        var distil = new OnPolicyDistiller(model, plan, store, startPatch, teacher, prompts, stop, o.SeqLen, o.Seed, gpu, o.OnPolicy!, log);
        if (gpu && distil.SamplerDevice != "gpu")
        {
            string why = distil.SamplerRefusal ?? "unknown";
            distil.Dispose();
            throw new CliException($"the device engine cannot run the student's sampler ({why}); sampling on the CPU beside CUDA " +
                                   "training would be far slower than the training itself (train with --device cpu to accept that)");
        }
        Console.WriteLine($"student:   samples on the {distil.SamplerDevice}" +
                          $"; {o.OnPolicy!.Samples} per prompt, up to {o.OnPolicy.MaxNewTokens} new tokens, " +
                          $"weights put into the sampler every {o.OnPolicy.SyncEvery} step(s)");
        return distil;
    }

    private sealed class Owned(params IDisposable[] items) : IDisposable
    {
        public void Dispose()
        {
            foreach (var item in items)
            {
                item.Dispose();
            }
        }
    }

    private static void PrintRatios(System.Text.Json.Nodes.JsonObject node) =>
        Console.WriteLine($"ratios  {node["step"],5}  |log r| mean {(double)node["meanAbsLogRatio"]!:0.0e+0}  max {(double)node["maxAbsLogRatio"]!:0.0e+0}  " +
                          $"over {node["tokens"]} tokens (sampler against trainer)");

    private static void PrintRollout(RolloutRecord r) =>
        Console.WriteLine($"rollout {r.Step,5}  {r.Sequences} seqs  {r.Tokens:N0} tokens (mean {r.MeanLength:F0}, {r.Stopped:P0} stopped)  " +
                          $"reverse KL {r.ReverseKl:F4}  sample {r.SampleSeconds:F1} s  teacher {r.ScoreSeconds:F1} s" +
                          (r.SyncSeconds > 0 ? $"  sync {r.SyncSeconds:F1} s" : ""));
}
