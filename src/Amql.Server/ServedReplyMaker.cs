using System.Collections.Concurrent;
using Amql.Cli;

namespace Amql.Server;

/// <summary>
/// <c>amql-server drafter-replies</c>'s replies: the container loaded as amql-server loads a model it serves (its
/// settings, its batching and its own drafter when it has one), with no Entail adapters, so each reply is the model's
/// own. <see cref="Make"/> calls <see cref="TextGenerator.Generate"/> from as many threads as the batch holds, so
/// the replies run together in the batch scheduler as concurrent requests do (one at a time where the model is not
/// batched), and records each reply's tokens and
/// the stop token it ended on.
/// <para>A reply's draws come from its own seed (<see cref="ReplyMaking.SeedFor"/>), one random source a request.
/// Greedy replies do not depend on the batch or on drafting while the engine's verify rows equal a step's (row
/// invariance, on with a drafter). A sampled reply takes its draws in order from its own source; where the
/// engine's rows for the same context differ in the last bits with the batch's shape, a draw near a boundary can
/// differ, so sampled replies are promised the model's distribution, not the same tokens under another batch.</para>
/// </summary>
internal sealed class ServedReplyMaker : IReplyMaker
{
    private readonly ModelHost _host;
    private readonly TextGenerator _generator;

    private ServedReplyMaker(ModelHost host)
    {
        _host = host;
        _generator = host.Generator ?? throw new InvalidOperationException("the container is not a text model amql-server generates with");
    }

    public static IReplyMaker Open(string dir)
    {
        string path = Path.GetFullPath(dir);
        Console.WriteLine($"loading {path} as amql-server serves it (no adapters) …");
        var host = ModelHost.Load(Path.GetFileName(path.TrimEnd('\\', '/')), path, adapters: []);
        try
        {
            return new ServedReplyMaker(host);
        }
        catch
        {
            host.Dispose();
            throw;
        }
    }

    public string Describe
    {
        get
        {
            var engine = _generator.Batch?.Engine;
            string batching = _generator.BatchRefusal is { } why ? $"not batched ({why})" : $"batched, up to {Amql.Inference.GpuEngine.MaxBatch} a pass";
            string drafting = engine is null ? "no device engine" : engine.DraftsInBlocks ? "drafts with its block drafter"
                : engine.HasDrafter ? "drafts with its drafter" : "no drafter";
            string experts = engine is null ? "on the CPU" : engine.ExpertPlacementReport ?? "every expert stack on the device";
            return $"{batching}; {drafting}; {experts}";
        }
    }

    public IEnumerable<MadeReply> Make(IEnumerable<ReplyPrompt> prompts, int batch, int seed, CancellationToken cancel)
    {
        if (batch < 1)
        {
            throw new ArgumentException("a batch holds at least one reply");
        }
        // Unbatched, the generator runs one request at a time (it is not safe from several threads).
        if (_generator.BatchRefusal is not null)
        {
            batch = 1;
        }
        using var source = prompts.GetEnumerator();
        var gate = new object();
        using var made = new BlockingCollection<MadeReply>();
        var failures = new ConcurrentQueue<Exception>();
        int running = batch;
        bool Next(out ReplyPrompt p)
        {
            lock (gate)
            {
                if (!cancel.IsCancellationRequested && failures.IsEmpty && source.MoveNext())
                {
                    p = source.Current;
                    return true;
                }
                p = default;
                return false;
            }
        }
        var workers = Enumerable.Range(0, batch).Select(_ => new Thread(() =>
        {
            try
            {
                while (Next(out var p))
                {
                    var r = _generator.Generate(p.Prompt, Params(p, seed), null, cancel);
                    if (cancel.IsCancellationRequested || r.FinishReason == "cancelled")
                    {
                        break;   // broken off: made again by the next sitting
                    }
                    int[] reply = r.StopToken is { } stop ? [.. r.Tokens, stop] : [.. r.Tokens];
                    made.Add(new MadeReply(p.Index, p.Prompt, reply, r.StopToken is not null));
                }
            }
            catch (Exception e) when (!(e is OperationCanceledException && cancel.IsCancellationRequested))
            {
                failures.Enqueue(e);
            }
            catch (OperationCanceledException)
            {
            }
            finally
            {
                if (Interlocked.Decrement(ref running) == 0)
                {
                    made.CompleteAdding();
                }
            }
        }) { IsBackground = true, Name = "drafter-replies" }).ToList();
        foreach (var w in workers)
        {
            w.Start();
        }
        foreach (var r in made.GetConsumingEnumerable())
        {
            yield return r;
        }
        foreach (var w in workers)
        {
            w.Join();
        }
        if (failures.TryDequeue(out var first))
        {
            throw new InvalidOperationException($"a reply failed: {first.Message}", first);
        }
    }

    /// <summary>A reply's request as the chat route would make it for this prompt, with nothing the route adds on its
    /// own (no stop strings, no thinking budget, no rules beyond the model's settings).</summary>
    private GenerationParams Params(ReplyPrompt p, int seed)
    {
        string rendered = _generator.Tokenizer.DecodeText(p.Prompt, skipSpecialTokens: false);
        bool opened = _generator.Dialect.OpensThinking(rendered);
        return new GenerationParams(p.MaxTokens, (float)p.Temperature, 1f, ReplyMaking.SeedFor(seed, p.Index, p.Temperature), [])
        {
            Thinking = opened || (!_generator.Thinks && _generator.Dialect.ThinkOpen is not null),
            ThinkOpened = opened,
        };
    }

    public void Dispose() => _host.Dispose();
}
