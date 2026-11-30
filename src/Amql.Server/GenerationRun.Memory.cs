using Amql.Inference.Memory;

namespace Amql.Server;

/// <summary>The current hidden state of one reply (its row of the last pass), wherever it is.</summary>
internal delegate ReadOnlySpan<float> HiddenRow();

// A hidden-state memory in a reply's step (Inference/Memory): after the n-gram and copy priors,
// the model's own final-normed state looks up the memory's packs, and their next tokens are mixed
// into the row everything after reads (the grammar of a call or schema, the adapters, the
// sampler), so a constraint still has the last word. The state comes from the batch scheduler: the
// engine keeps each row's hidden state after a pass (GpuEngine.KeepHidden) once a reply with a
// memory has been admitted.
internal sealed partial class GenerationRun
{
    private HiddenRow? _hidden;
    private float[]? _firstHidden;   // the prompt's last state, copied at admission
    private float[]? _memoryIn;
    private readonly List<(int Pack, int Entry, double Distance)> _neighbours = new();
    private bool _neighboursNow;

    /// <summary>This reply's memory counts (null without a memory).</summary>
    public MemoryStats? Memory { get; private set; }

    /// <summary>Whether the reply mixes a memory in, and so needs the hidden state.</summary>
    public bool WantsHidden => _p.Memory is not null;

    /// <summary>Where the reply's hidden state is read: <paramref name="first"/> after the prompt
    /// (a copy), then <paramref name="row"/> after each step.</summary>
    public void UseHidden(float[]? first, HiddenRow row)
    {
        _firstHidden = first;
        _hidden = row;
    }

    private ReadOnlySpan<float> HiddenNow() => _firstHidden is { } first ? first : _hidden is { } row ? row() : default;

    private void MemoryStep()
    {
        _neighboursNow = false;
        if (_p.Memory is not { } memory || _forced.Count > 0)
        {
            return;
        }
        Memory ??= new MemoryStats();
        if (_hidden is null && _firstHidden is null)
        {
            return;   // no hidden state here (the reply does not run in the batch)
        }
        var hidden = HiddenNow();
        if (hidden.Length == 0)
        {
            return;
        }
        var row = Row();
        _memoryIn ??= new float[row.Length];
        row.CopyTo(_memoryIn);
        _blended ??= new float[row.Length];
        var hit = memory.Apply(_memoryIn, hidden, _blended, Memory, _neighbours);
        _neighboursNow = _neighbours.Count > 0;
        if (hit is not null)
        {
            _blendedNow = true;
        }
    }

    /// <summary>Drafts for speculative decoding from this step's neighbours once
    /// <paramref name="chosen"/> was chosen: what followed the nearest stored state that chose it
    /// too. Null without a memory or a lookup this step.</summary>
    public int[]? MemoryDraft(int chosen, int max)
    {
        if (_p.Memory is not { } memory || !_neighboursNow)
        {
            return null;
        }
        var draft = memory.Draft(_neighbours, chosen, max);
        if (draft is not null && Memory is { } stats)
        {
            stats.Drafts++;
            stats.DraftTokens += draft.Length;
        }
        return draft;
    }

    private void MemoryFinished()
    {
        if (_p.Memory is { } memory)
        {
            Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} memory: {string.Join(", ", memory.Packs.Select(p => p.Name))}: " +
                (_hidden is null ? "no lookups (no hidden state: the reply did not run in the GPU engine's batch, or is a vote's fork)" : $"{Memory ?? new MemoryStats()}"));
        }
    }
}
