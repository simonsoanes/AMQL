using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Train;

namespace Amql.Cli;

// train: bits per byte beside the loss and in eval log lines, the measure comparable across tokenizers.
// Program.Train.cs calls these at marked places.

internal static partial class Program
{
    /// <summary>
    /// Bytes of text per learned target of some sequences: Σ bytes of each target token / number of targets. Mean
    /// loss in nats × targets / bytes / ln 2 is bits per byte. Null when there is no target or no byte.
    /// </summary>
    private static double? TrainBytesPerTarget(IReadOnlyList<TrainSequence> sequences, HfTokenizer tokenizer)
    {
        var lengths = new Dictionary<int, int>();
        long bytes = 0, targets = 0;
        foreach (var s in sequences)
        {
            for (int i = 1; i < s.Tokens.Length; i++)
            {
                if (!s.Learn[i])
                {
                    continue;
                }
                int id = s.Tokens[i];
                if (!lengths.TryGetValue(id, out int n))
                {
                    n = tokenizer.DecodeBytes([id], skipSpecialTokens: false).Length;
                    lengths[id] = n;
                }
                bytes += n;
                targets++;
            }
        }
        return targets == 0 || bytes == 0 ? null : (double)bytes / targets;
    }

    private static double? BitsPerByte(double? loss, double? bytesPerTarget) =>
        loss is { } l && bytesPerTarget is { } b && double.IsFinite(l) ? l / b / Math.Log(2) : null;

    /// <summary>Adds bits per byte to a train log line: <c>eval</c> lines (exact: the evaluation set's own bytes) and
    /// <c>step</c> lines (an estimate from the training data's average bytes per target; with an evaluation, its
    /// exact value as <c>eval_bits_per_byte</c>).</summary>
    private static void TrainBitsPerByte(string kind, JsonObject node, double? trainBytes, double? evalBytes)
    {
        switch (kind)
        {
            case "eval":
                node["bits_per_byte"] = BitsPerByte((double?)node["loss"], evalBytes) is { } e ? Math.Round(e, 6) : null;
                break;
            case "step":
                node["bits_per_byte"] = BitsPerByte((double?)node["loss"], trainBytes) is { } t ? Math.Round(t, 6) : null;
                if (node["eval"] is JsonValue)
                {
                    node["eval_bits_per_byte"] = BitsPerByte((double?)node["eval"], evalBytes) is { } ev ? Math.Round(ev, 6) : null;
                }
                break;
        }
    }

    /// <summary>The text after the loss on a step line: its bits per byte.</summary>
    private static string TrainBitsPerByteText(JsonObject node) =>
        (node["bits_per_byte"] is JsonValue b ? $"  bpb {(double)b:F3}" : "") +
        (node["eval_bits_per_byte"] is JsonValue e ? $"  eval bpb {(double)e:F3}" : "");
}
