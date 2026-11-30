namespace Amql.Inference.Memory;

/// <summary>What a memory pack is built from: a model that reads tokens and gives its state at each.</summary>
public interface IHiddenStates
{
    /// <summary>The width of a state.</summary>
    int Width { get; }

    /// <summary>Reads <paramref name="tokens"/> from a fresh start and returns, for each position i,
    /// the final-normed hidden state after reading tokens[i] (the one that predicts tokens[i + 1]):
    /// tokens.Length × <see cref="Width"/>, row-major.</summary>
    float[] Read(ReadOnlySpan<int> tokens);
}

/// <summary>
/// Builds a memory pack from documents run through a model (<see cref="IHiddenStates"/>), in
/// windows: a document longer than <see cref="Window"/> tokens is read in windows that overlap by
/// <see cref="Overlap"/>, and only positions past the overlap of a later window are stored, so each
/// stored state saw at least that much context. The first <see cref="FitRows"/> states are held to
/// fit the projection (<see cref="MemoryProjection"/>); every state after is projected as it comes,
/// so a build holds count × dim floats, not count × width. Feed documents in a shuffled order so
/// the fit sees more than the first file.
/// </summary>
public sealed class MemoryBuilder(IHiddenStates model, int dim = 64, int window = 1024, int overlap = 128, int fitRows = 16384, int seed = 1)
{
    public int Dim { get; } = dim;
    public int Window { get; } = window;
    public int Overlap { get; } = overlap;
    public int FitRows { get; } = fitRows;

    private readonly List<float> _keys = new();       // projected (count × dim), once the projection is fitted
    private readonly List<float[]> _held = new();     // states before the fit
    private readonly List<int> _positions = new();
    private readonly List<int> _corpus = new();
    private float[]? _mean, _projection;
    private int _documents;
    private long _tokens;

    /// <summary>Entries stored so far.</summary>
    public int Count => _positions.Count;

    public int Documents => _documents;
    public long Tokens => _tokens;

    /// <summary>
    /// Reads a document and stores the states at positions <paramref name="from"/> onward that have
    /// a next token (for a question and answer, <paramref name="from"/> is the last prompt token, so
    /// only the answer's tokens are remembered, each with the question in view).
    /// </summary>
    public void Add(ReadOnlySpan<int> tokens, int from = 0)
    {
        if (Window <= Overlap)
        {
            throw new InvalidOperationException("the window must be longer than the overlap");
        }
        if (tokens.Length < 2)
        {
            return;
        }
        int corpusBase = _corpus.Count;
        for (int i = 1; i < tokens.Length; i++)
        {
            _corpus.Add(tokens[i]);
        }
        _corpus.Add(-1);
        _documents++;
        _tokens += tokens.Length;
        for (int start = 0; ; start += Window - Overlap)
        {
            int end = Math.Min(tokens.Length, start + Window);
            int keepFrom = Math.Max(from, start == 0 ? 0 : start + Overlap);
            int keepTo = Math.Min(end, tokens.Length - 1);   // the last token has no next
            if (keepFrom < keepTo)
            {
                var states = model.Read(tokens[start..end]);
                if (states.Length != (long)(end - start) * model.Width)
                {
                    throw new InvalidOperationException($"the model gave {states.Length} values for {end - start} positions of width {model.Width}");
                }
                for (int p = keepFrom; p < keepTo; p++)
                {
                    Store(states.AsSpan((p - start) * model.Width, model.Width), corpusBase + p);
                }
            }
            if (end == tokens.Length)
            {
                break;
            }
        }
    }

    private void Store(ReadOnlySpan<float> state, int position)
    {
        _positions.Add(position);
        if (_projection is null)
        {
            _held.Add(state.ToArray());
            if (_held.Count >= FitRows)
            {
                Fit();
            }
            return;
        }
        Span<float> z = stackalloc float[Dim];
        MemoryProjection.Apply(_mean!, _projection, Dim, state, z);
        foreach (float v in z)
        {
            _keys.Add(v);
        }
    }

    private void Fit()
    {
        int w = model.Width;
        var rows = new float[(long)_held.Count * w];
        for (int i = 0; i < _held.Count; i++)
        {
            _held[i].CopyTo(rows, (long)i * w);
        }
        (_mean, _projection) = MemoryProjection.Fit(rows, _held.Count, w, Dim, seed);
        var z = new float[Dim];
        foreach (var state in _held)
        {
            MemoryProjection.Apply(_mean, _projection, Dim, state, z);
            _keys.AddRange(z);
        }
        _held.Clear();
    }

    /// <summary>The pack of everything added (<paramref name="cells"/>: 0 for about √count).</summary>
    public MemoryPack Finish(MemoryPackInfo info, int cells = 0)
    {
        if (Count == 0)
        {
            throw new InvalidOperationException("nothing was stored: the documents were empty or shorter than two tokens");
        }
        if (_projection is null)
        {
            if (_held.Count <= Dim)
            {
                throw new InvalidOperationException($"{_held.Count} states are too few to fit a {Dim}-dimensional projection");
            }
            Fit();
        }
        return MemoryPack.Create(info, model.Width, Dim, _mean!, _projection!, _keys.ToArray(), _positions.ToArray(), _corpus.ToArray(), cells, seed);
    }
}
