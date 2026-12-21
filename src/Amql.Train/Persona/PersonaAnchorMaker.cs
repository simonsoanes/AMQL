using System.Text.Json.Nodes;

namespace Amql.Train;

/// <summary>
/// The anchors of a persona run (docs/persona-vectors.md, section 4): each prompt (already rendered with the chat
/// template) with a reply, the given one or the model's own greedy one at the weights the run starts from, decoded on
/// the trainer's model itself, so the replies and the base projections are the same model's. Kept in
/// <c>&lt;run&gt;/persona/anchors/anchors.jsonl</c> so a resume reads them back instead of generating again.
/// </summary>
public static class PersonaAnchorMaker
{
    public const string File = "anchors.jsonl";

    /// <summary>A prompt to answer: its tokens (rendered), a given reply or null, and what it is. <paramref name="Cut"/>:
    /// the span of the user's own text (start, length) a long prompt is shortened in, so the template's opening (BOS,
    /// system prompt) and its close (the assistant turn's opener) are kept; null: the whole prompt.</summary>
    public sealed record Prompt(int[] Ids, int[]? Reply, bool Neutral, bool HeldOut, (int Start, int Length)? Cut = null);

    /// <summary>A prompt no longer than <paramref name="limit"/>: the tokens past it taken out of the middle of its cut
    /// span (the user's text), so what precedes and follows the span is kept whole.</summary>
    public static int[] Shorten(Prompt p, int limit)
    {
        int excess = p.Ids.Length - limit;
        if (excess <= 0) return p.Ids;
        var (start, length) = p.Cut ?? (0, p.Ids.Length);
        if (excess > length)
        {
            throw new InvalidOperationException($"a prompt of {p.Ids.Length} tokens cannot be cut to {limit} within its user text ({length} tokens): " +
                                                "the template around it alone is too long for the sequence (raise --seq-len)");
        }
        int keepBefore = (length - excess) / 2;
        int from = start + keepBefore;
        return [.. p.Ids[..from], .. p.Ids[(from + excess)..]];
    }

    /// <summary>
    /// Every prompt with its reply: a chunk of <paramref name="batch"/> prompts decoded together, one forward a token.
    /// <paramref name="lead"/> gives what goes between a prompt and its reply (an empty reasoning block, say) from the
    /// prompt and the logits after it. A reply ends at a <paramref name="stop"/> token (kept, as the reply's last token:
    /// the turn ends there), at <paramref name="maxTokens"/>, or where the whole would pass <paramref name="seqLen"/>
    /// tokens; a prompt longer than half of <paramref name="seqLen"/> is shortened in the middle of its user text
    /// (<see cref="Shorten"/>).
    /// </summary>
    public static List<PersonaAnchor> Make(TrainableModel model, IReadOnlyList<Prompt> prompts, Func<int[], float[], int[]> lead,
        IReadOnlySet<int> stop, int maxTokens, int seqLen, int batch, Action<int>? progress = null)
    {
        int vocab = model.Plan.Output!.VocabSize;
        var result = new PersonaAnchor[prompts.Count];
        int done = 0;
        for (int start = 0; start < prompts.Count; start += Math.Max(1, batch))
        {
            var chunk = Enumerable.Range(start, Math.Min(Math.Max(1, batch), prompts.Count - start)).ToList();
            var tokens = chunk.Select(i => Shorten(prompts[i], seqLen / 2).ToList()).ToList();
            var replyStart = chunk.Select(_ => -1).ToArray();
            var finished = new bool[chunk.Count];
            while (finished.Any(f => !f))
            {
                int seq = tokens.Max(t => t.Count);
                var ids = new int[chunk.Count * seq];
                for (int b = 0; b < chunk.Count; b++)
                {
                    for (int t = 0; t < seq; t++)
                    {
                        ids[b * seq + t] = t < tokens[b].Count ? tokens[b][t] : tokens[b][^1];
                    }
                }
                var logits = model.Logits(new TokenBatch { Ids = ids, Targets = new int[ids.Length], Batch = chunk.Count, Seq = seq });
                for (int b = 0; b < chunk.Count; b++)
                {
                    if (finished[b]) continue;
                    var row = logits.AsSpan((b * seq + tokens[b].Count - 1) * vocab, vocab).ToArray();
                    var p = prompts[chunk[b]];
                    if (replyStart[b] < 0)
                    {
                        var l = lead(tokens[b].ToArray(), row);
                        tokens[b].AddRange(l);
                        replyStart[b] = tokens[b].Count;
                        if (p.Reply is { } given)
                        {
                            tokens[b].AddRange(given.Take(Math.Max(0, seqLen - tokens[b].Count)));
                            finished[b] = true;
                            continue;
                        }
                        if (l.Length > 0) continue;   // the logits after the lead, next round
                    }
                    int best = 0;
                    for (int v = 1; v < vocab; v++)
                    {
                        if (row[v] > row[best]) best = v;
                    }
                    if (stop.Contains(best))
                    {
                        tokens[b].Add(best);
                        finished[b] = true;
                        continue;
                    }
                    tokens[b].Add(best);
                    if (tokens[b].Count - replyStart[b] >= maxTokens || tokens[b].Count >= seqLen)
                    {
                        finished[b] = true;
                    }
                }
            }
            for (int b = 0; b < chunk.Count; b++)
            {
                var p = prompts[chunk[b]];
                var reply = tokens[b].Select((_, t) => t >= replyStart[b]).ToArray();
                // A generated reply that is only the stop token is empty: the model stopped at once.
                bool onlyStop = p.Reply is null && tokens[b].Count - replyStart[b] == 1 && stop.Contains(tokens[b][^1]);
                if (!reply.Any(r => r) || onlyStop)
                {
                    throw new InvalidOperationException($"prompt {chunk[b] + 1} has an empty reply (the model stopped at once, or the prompt fills the sequence)");
                }
                result[chunk[b]] = new PersonaAnchor(tokens[b].ToArray(), reply, p.Neutral, p.HeldOut);
            }
            done += chunk.Count;
            progress?.Invoke(done);
        }
        return result.ToList();
    }

    public static void Save(string path, IReadOnlyList<PersonaAnchor> anchors)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        System.IO.File.WriteAllLines(path, anchors.Select(a => new JsonObject
        {
            ["ids"] = new JsonArray(a.Tokens.Select(t => (JsonNode)t).ToArray()),
            ["reply"] = Array.IndexOf(a.Reply, true),
            ["neutral"] = a.Neutral,
            ["heldOut"] = a.HeldOut,
        }.ToJsonString()));
    }

    public static List<PersonaAnchor> Load(string path) =>
        System.IO.File.ReadLines(path).Where(l => l.Trim().Length > 0).Select(l =>
        {
            var o = JsonNode.Parse(l)!;
            var ids = o["ids"]!.AsArray().Select(n => n!.GetValue<int>()).ToArray();
            int reply = o["reply"]!.GetValue<int>();
            return new PersonaAnchor(ids, ids.Select((_, t) => t >= reply).ToArray(), o["neutral"]!.GetValue<bool>(), o["heldOut"]!.GetValue<bool>());
        }).ToList();
}
