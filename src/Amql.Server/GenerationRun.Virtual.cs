using Amql.Inference;

namespace Amql.Server;

// A prompt- or prefix-tuning adapter on the batch path (docs/prompt-prefix-tuning.md, "Serving"). The reply's prompt
// starts with the adapter's ids (VirtualTokenAdapter.Ids): P ids below zero, below every image's, taken from the
// adapter's kind and values. Everything that keeps or shares a prompt's state by its ids (kept sequences and their
// marks, restart points, the disk store, stored system blocks, peers) then tells a run with an adapter from one without,
// or with another, with no case of its own; the batch scheduler reads the rows there (BatchScheduler.Virtual.cs). The
// client's prompt, its images and clips, and a kept residual's positions are counted from after them, and the usage a
// reply reports leaves them out.

internal sealed partial class GenerationRun
{
    /// <summary>The virtual-token adapter whose ids start <see cref="Prompt"/> (null: none).</summary>
    public VirtualTokenAdapter? Virtual { get; init; }

    /// <summary>How many of <see cref="Prompt"/>'s first ids are the adapter's.</summary>
    public int VirtualCount => Virtual?.Tokens ?? 0;
}

public sealed partial class TextGenerator
{
    /// <summary>The virtual-token adapter a reply with <paramref name="p"/> runs: the one it names, else the container's
    /// default unless it asked for none; null for the model alone.</summary>
    internal VirtualTokenAdapter? VirtualTokensFor(GenerationParams p) =>
        p.VirtualTokens ?? (p.NoVirtualTokens ? null : VirtualTokensDefault?.Invoke());

    /// <summary>Why the batch path does not run <paramref name="adapter"/> for a reply with <paramref name="p"/>; null
    /// when it does. What the engine refuses, and a prefix beside a loop adapter's further passes (its rows are for the
    /// model's own layers, and a further pass has caches of its own).</summary>
    internal string? BatchVirtualRefusal(VirtualTokenAdapter adapter, GenerationParams p) =>
        _batch?.VirtualTokensRefusal(adapter.Tuning) is { } why ? why
        : adapter.Tuning == VirtualTuning.Prefix && p.Passes > 1 ? "a prefix has no rows for a loop adapter's further passes (ask for \"loop\": 1)"
        : null;

    /// <summary>The prompt with <paramref name="adapter"/>'s ids before it, and the reply's settings with what counts
    /// positions in the prompt moved past them. A contrast is not run beside it: its second sequence would read the
    /// prompt without the adapter, and the contrast would then be the adapter's as well as the context's.</summary>
    internal (int[] Prompt, GenerationParams P) WithVirtualTokens(int[] prompt, GenerationParams p, VirtualTokenAdapter adapter)
    {
        if (BatchVirtualRefusal(adapter, p) is { } why)
        {
            throw new InvalidOperationException($"the virtual-token adapter '{adapter.Name}' cannot run with this request: {why}");
        }
        int n = adapter.Tokens;
        var ids = new int[n + prompt.Length];
        adapter.Ids().CopyTo(ids, 0);
        prompt.CopyTo(ids, n);
        if (p.Images is { Count: > 0 } images)
        {
            p = p with { Images = images.Select(i => i with { Start = i.Start + n }).ToList() };
        }
        if (p.Audio is { Count: > 0 } clips)
        {
            p = p with { Audio = clips.Select(c => c with { Start = c.Start + n }).ToList() };
        }
        if (p.Residual is { } residual)
        {
            residual.Skip = n;
        }
        if (p.Contrast is not null)
        {
            ContrastPrompt.Log($"runs plain: the reply runs the virtual-token adapter '{adapter.Name}'");
            p = p with { Contrast = null };
        }
        return (ids, p);
    }
}
