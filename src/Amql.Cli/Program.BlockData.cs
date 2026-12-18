using System.Text.Json;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Cli;

// ── block-data: what a block drafter is trained on ───────────────────────────
//
// A block drafter reads the mixer input of a few of the model's layers at every position (its
// taps) and guesses the tokens after the one just chosen. It is trained on the model's own
// replies: for each prompt the model answers greedily, then prompt and reply are run again in one
// prefill with every chunk tapped. What is written:
//
//   data.bin    per sequence, its tokens (int32) then its taps ([tokens, taps × hidden], BF16)
//   index.json  the taps' layers and width, and each sequence's offset, length and prompt length
//
// The reply's tokens after a position are the model's own greedy choices there, so they are the
// drafter's targets. The container's block drafter decides which layers are tapped (attach one,
// trained or not, first: amql-cli attach <container> --block-from-mtp).

internal static partial class Program
{
    // block-data <container> --prompts <file> --out <dir> [--max-tokens 768] [--think] [--effort <level>] [--append]
    private static int BlockData(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("block-data requires a container directory");
        string prompts = OptionValue(args, "--prompts") ?? throw new CliException("block-data requires --prompts <file> (one a line)");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("block-data requires --out <dir>");
        int maxTokens = IntOption(args, "--max-tokens", 768);
        bool thinking = HasOption(args, "--think"), append = HasOption(args, "--append");
        Directory.CreateDirectory(outDir);
        string dataPath = Path.Combine(outDir, "data.bin"), indexPath = Path.Combine(outDir, "index.json");
        var index = append && File.Exists(indexPath)
            ? JsonSerializer.Deserialize<BlockDataIndex>(File.ReadAllText(indexPath), BlockDataIndex.Json) ?? throw new CliException($"'{indexPath}' is not a block-data index")
            : new BlockDataIndex();
        if (!append && File.Exists(dataPath))
        {
            throw new CliException($"'{outDir}' holds block data already; --append adds to it");
        }

        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var stop = ResolveStopTokens(dir, tokenizer);
        var variables = EffortVariables(args);
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, plan) = DistilEngine(store, container, args);
        using var _s = session;
        var layers = engine.BlockTapLayers ?? throw new CliException("the container has no block drafter to say which layers to tap (amql-cli attach --block-from-mtp)");
        int width = layers.Count * plan.HiddenSize;
        if (index.TapLayers.Count > 0 && (!index.TapLayers.SequenceEqual(layers) || index.TapWidth != width))
        {
            throw new CliException($"the data taps layers {string.Join(", ", index.TapLayers)}; this container's drafter taps {string.Join(", ", layers)}");
        }
        index.TapLayers = layers.ToList();
        index.TapWidth = width;

        using var data = new FileStream(dataPath, append ? FileMode.Append : FileMode.CreateNew, FileAccess.Write, FileShare.Read, 1 << 22);
        // One prompt a line; a prompt's own line breaks are written \n.
        var lines = Lines(prompts).Select(l => l.Replace("\\n", "\n")).ToList();
        long tokens = index.Sequences.Sum(s => (long)s.Length);
        var started = System.Diagnostics.Stopwatch.StartNew();
        for (int p = 0; p < lines.Count; p++)
        {
            var ids = PromptIds(template, tokenizer, [], lines[p], thinking, variables);
            var reply = Greedy(engine, ids, stop, maxTokens);
            int[] all = [.. ids, .. reply];
            var taps = new ushort[(long)all.Length * width];
            int seen = 0;
            engine.BlockTapProbe = (position, rows, values) =>
            {
                for (long i = 0; i < (long)rows * width; i++)
                {
                    taps[(long)position * width + i] = BitPattern.EncodeBf16(values[i]);
                }
                seen += rows;
            };
            var seq = engine.NewSequence();
            try
            {
                engine.Prefill(seq, all);
            }
            finally
            {
                engine.BlockTapProbe = null;
                engine.Release(seq);
            }
            if (seen != all.Length)
            {
                throw new CliException($"the prefill tapped {seen} of {all.Length} rows");
            }
            index.Sequences.Add(new BlockDataSequence { Offset = data.Position, Length = all.Length, Prompt = ids.Length });
            var bytes = new byte[all.Length * 4L + taps.LongLength * 2];
            Buffer.BlockCopy(all, 0, bytes, 0, all.Length * 4);
            Buffer.BlockCopy(taps, 0, bytes, all.Length * 4, checked((int)(taps.LongLength * 2)));
            data.Write(bytes);
            tokens += all.Length;
            Console.Error.Write($"\r{p + 1}/{lines.Count} prompts, {tokens:N0} tokens, {started.Elapsed.TotalMinutes:F1} min   ");
            if ((p + 1) % 16 == 0 || p + 1 == lines.Count)
            {
                data.Flush();
                File.WriteAllText(indexPath + ".new", JsonSerializer.Serialize(index, BlockDataIndex.Json));
                File.Move(indexPath + ".new", indexPath, overwrite: true);
            }
        }
        Console.Error.WriteLine();
        Console.WriteLine($"wrote:      {index.Sequences.Count} sequences, {tokens:N0} tokens, taps of layers {string.Join(", ", layers)} into {outDir}");
        return 0;
    }
}

/// <summary>The index of <c>block-data</c>'s output.</summary>
public sealed class BlockDataIndex
{
    internal static readonly JsonSerializerOptions Json = new() { WriteIndented = true, PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };

    public List<int> TapLayers { get; set; } = [];
    public int TapWidth { get; set; }
    public List<BlockDataSequence> Sequences { get; set; } = [];
}

public sealed class BlockDataSequence
{
    public long Offset { get; set; }
    public int Length { get; set; }
    public int Prompt { get; set; }
}
