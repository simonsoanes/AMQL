namespace Amql.Entail;

/// <summary>A program running beside a partner, fed the partner's token ids.</summary>
public interface IEntailAdapter : IDisposable
{
    EntailAdapterManifest Manifest { get; }

    /// <summary>A separate reader of the same program, for another thread.</summary>
    IEntailAdapter Sibling();

    void Reset();

    /// <summary>Reads a text and says what must follow it.</summary>
    EntailVerdict Prefill(int[] partnerTokens);

    /// <summary>Reads one more token and says what must follow it.</summary>
    EntailVerdict Step(int partnerToken);

    /// <summary>How many of the latest tokens <see cref="Rewind"/> can un-read now; 0 when it cannot.</summary>
    int RewindLimit => 0;

    /// <summary>Whether, stepped through <paramref name="drafts"/> more tokens
    /// than will be kept, it can take every one of them back.</summary>
    bool CanRewind(int drafts) => false;

    /// <summary>Un-reads the latest <paramref name="tokens"/> tokens, at most
    /// <see cref="RewindLimit"/>, as if they had never been read: speculation
    /// steps an adapter through drafts and takes back those not kept.</summary>
    void Rewind(int tokens) => throw new NotSupportedException($"adapter '{Manifest.Program}' cannot rewind");

    /// <summary>How many tokens back what it says can depend on, or null when it can depend on any of them: one
    /// with a reach reads a long text from where it can see, so it has no use for a state kept from earlier.</summary>
    int? Reach => null;

    /// <summary>A separate reader that has read what this one has: stepped through the same tokens from here,
    /// the two say the same, and neither changes the other. Null when it cannot be copied. A server keeps one
    /// beside a conversation's saved state, so the next turn reads only what is new.</summary>
    IEntailAdapter? Copy() => null;
}

/// <summary>
/// A program run as what it is: only 0.06% of a compiled adapter's weights are
/// not zero, and those are its own statements. So this executes the statements,
/// in doubles, one token at a time. A head reads a place in a ring of recent
/// tokens rather than attending to it, so the length of a text doesn't matter,
/// and memory is one row of lanes for each token the program can see back.
/// </summary>
/// <remarks>
/// A row kept from an earlier token holds that token's final values, which are
/// the values a head would have read at its layer: a state is closed once read.
/// <para>
/// Most of a program is at rest on most tokens: a calculator's circuits have nothing to do in
/// prose. So a step works out only what differs from the row a token that means nothing gives
/// after a row of zeros (the rest row, found once when the program is loaded). A lane is
/// touched when a token, a carry or a repeat sets it, or when a neuron or a head adds to it
/// otherwise than at rest; only the neurons that read a touched lane are run. A neuron that
/// reads no touched lane has the inputs it has at rest, bit for bit, and so adds what it adds
/// at rest: nothing for most, and for the rest a number found when the program was loaded,
/// which is added without running them. The row is the same as running every neuron, sum for
/// sum in the same order.
/// </para>
/// </remarks>
public sealed class EntailSparseAdapter : IEntailAdapter
{
    public const string ProgramFile = "program.entail.txt";

    private readonly Compiled _plan;
    private readonly double[][] _ring;
    private readonly double[] _first;
    private readonly float[] _outputs;
    // A program with a table of offers has tens of thousands of outputs and says nothing at
    // nearly every token. While no output lane differs from rest the outputs are those of rest,
    // read once and kept, and if none of them is set the verdict is silence without a look.
    private readonly bool[] _isOutput;
    private bool _outputTouched, _outputsAtRest, _restSilent;
    private float[]? _restOutputs;
    private readonly List<(int Lane, double Value)> _delta = new();
    private int _position;
    private readonly EntailRepeat _repeat;

    // What the step in hand has touched (see the remarks): a lane or a neuron is marked with the
    // step's number, so nothing is cleared between steps but the lists of neurons to run.
    private readonly bool _changesOnly;
    private readonly int[] _laneStep;
    private readonly int[] _neuronStep;
    private readonly List<int>[] _toRun;
    private int _step;

    private EntailSparseAdapter(Compiled plan, bool changesOnly, EntailRepeat? repeat = null)
    {
        _plan = plan;
        _changesOnly = changesOnly;
        _laneStep = new int[plan.Lanes];
        _neuronStep = new int[plan.Neurons];
        _toRun = new List<int>[plan.Stages.Length];
        for (int i = 0; i < _toRun.Length; i++)
        {
            _toRun[i] = new List<int>();
        }
        _repeat = repeat ?? new EntailRepeat(plan.RepeatSpans, MaxRewind);
        // Rows beyond the window let the latest MaxRewind tokens be taken back:
        // their steps overwrite no row a later step at the rewound position reads.
        _ring = new double[plan.Window + 1 + MaxRewind][];
        for (int i = 0; i < _ring.Length; i++)
        {
            _ring[i] = new double[plan.Lanes];
        }
        _first = new double[plan.Lanes];
        _outputs = new float[plan.Manifest.Outputs.Count];
        _isOutput = new bool[plan.Lanes];
        foreach (int lane in plan.Outputs)
        {
            _isOutput[lane] = true;
        }
        _phrase = new (int, int)[_ring.Length];
    }

    /// <summary>After each position in the ring: the phrase under way (its output row) and the
    /// index of its token that must come next, or <see cref="NoPhrase"/>.</summary>
    private readonly (int Output, int Next)[] _phrase;
    private static readonly (int Output, int Next) NoPhrase = (-1, 0);

    public EntailAdapterManifest Manifest => _plan.Manifest;

    /// <summary>Writes an adapter: the program and how it joins its partner.</summary>
    public static EntailAdapterManifest Write(string source, string partnerTokenizerDir, string outDir)
    {
        Directory.CreateDirectory(outDir);
        // The program's token loops are expanded over the partner's own vocabulary.
        var binding = EntailWeights.BindAdapter(
            EntailCompiler.Compile(source, vocabulary: EntailVocabulary.FromTokenizer(partnerTokenizerDir)), partnerTokenizerDir);
        File.WriteAllText(Path.Combine(outDir, ProgramFile), source);
        binding.Manifest.Save(outDir);
        return binding.Manifest;
    }

    /// <summary>Loads an adapter, refusing one built for another tokenizer.</summary>
    /// <param name="changesOnly">False runs every neuron at every token: the same rows, slower.
    /// It is there to check the other way against.</param>
    public static EntailSparseAdapter Open(string dir, string partnerTokenizerDir, bool changesOnly = true)
    {
        EntailAdapterManifest.Load(dir).RequirePartner(partnerTokenizerDir);
        var program = EntailCompiler.Compile(File.ReadAllText(Path.Combine(dir, ProgramFile)),
            vocabulary: EntailVocabulary.FromTokenizer(partnerTokenizerDir));
        return new EntailSparseAdapter(new Compiled(program, EntailWeights.BindAdapter(program, partnerTokenizerDir)), changesOnly);
    }

    public IEntailAdapter Sibling() => new EntailSparseAdapter(_plan, _changesOnly);

    /// <summary>A reader with this one's rows, outputs, phrase and repeat table. What a step marks as touched is
    /// scratch for that step alone, and is not copied.</summary>
    public IEntailAdapter Copy()
    {
        var copy = new EntailSparseAdapter(_plan, _changesOnly, _repeat.Copy());
        for (int i = 0; i < _ring.Length; i++)
        {
            _ring[i].CopyTo(copy._ring[i], 0);
        }
        _first.CopyTo(copy._first, 0);
        _outputs.CopyTo(copy._outputs, 0);
        _phrase.CopyTo(copy._phrase, 0);
        copy._outputTouched = _outputTouched;
        copy._outputsAtRest = _outputsAtRest;
        copy._restSilent = _restSilent;
        copy._restOutputs = _restOutputs;   // written once, then only read
        copy._position = _position;
        copy._furthest = _furthest;
        copy.NeuronsRun = NeuronsRun;
        return copy;
    }

    /// <summary>The lanes a program's outputs are read from, as the latest step left them.</summary>
    public ReadOnlySpan<float> Outputs => _outputs;

    /// <summary>Every lane as the latest step left it.</summary>
    public ReadOnlySpan<double> Row => _position > 0 ? _ring[(_position - 1) % _ring.Length] : default;

    /// <summary>How many neurons the program has.</summary>
    public int Neurons => _plan.Neurons;

    /// <summary>How many of the program's neurons add something at rest.</summary>
    public int NeuronsAtRest => _plan.AtRest.Sum(a => a.Length);

    /// <summary>How many neurons the latest step ran.</summary>
    public int NeuronsRun { get; private set; }

    /// <summary>How many of the latest tokens can be taken back: more than a
    /// speculative step drafts (<c>GpuEngine.MaxDrafts</c>, 7).</summary>
    public const int MaxRewind = 16;

    // The furthest position stepped: a row is safe to read again only while no
    // step since has run more than MaxRewind positions past it.
    private int _furthest;

    public int RewindLimit => Math.Max(0, Math.Min(_position, Math.Min(MaxRewind - (_furthest - _position), _repeat.Undoable)));

    public bool CanRewind(int drafts)
    {
        int after = _position + drafts + 1;
        int furthest = Math.Max(_furthest, after);
        long undoable = _repeat.Any ? Math.Min(MaxRewind, (long)_repeat.Undoable + drafts + 1) : long.MaxValue;
        return drafts >= 0 && MaxRewind - (furthest - after) >= drafts && undoable >= drafts;
    }

    public void Reset()
    {
        _position = 0;
        _furthest = 0;
        _repeat.Reset();
    }

    /// <summary>Un-reads the latest tokens. A row is rebuilt whole when its
    /// position is stepped again, and the ring keeps <see cref="MaxRewind"/>
    /// rows past the window, so moving the position back is the whole of it,
    /// with the repeat table's own undo.</summary>
    public void Rewind(int tokens)
    {
        if (tokens < 0 || tokens > RewindLimit)
        {
            throw new ArgumentOutOfRangeException(nameof(tokens), $"can rewind 0 to {RewindLimit} tokens, not {tokens}");
        }
        _position -= tokens;
        _repeat.Rewind(tokens);
    }

    /// <summary>How many tokens back the program's state can depend on, or null when a
    /// carry or a repeat lets it depend on any of them (see <see cref="Compiled.Reach"/>).</summary>
    public int? Reach => _plan.Reach;

    public EntailVerdict Prefill(int[] partnerTokens)
    {
        // A program that cannot see further back than its reach reads a long text from where it
        // can: every row from there on, and so the verdict, is what reading all of it gives.
        int from = 0;
        if (_position == 0 && _plan.Reach is { } reach && partnerTokens.Length > reach + _plan.Window + 2)
        {
            from = partnerTokens.Length - (reach + _plan.Window + 2);
        }
        var verdict = EntailVerdict.Silence;
        for (int i = from; i < partnerTokens.Length; i++)
        {
            verdict = Step(partnerTokens[i]);
        }
        return verdict;
    }

    public EntailVerdict Step(int partnerToken)
    {
        var x = _ring[_position % _ring.Length];
        Array.Clear(x);
        _outputTouched = !_changesOnly;
        if (++_step == int.MaxValue)
        {
            Array.Clear(_laneStep);
            Array.Clear(_neuronStep);
            _step = 1;
        }
        if (_plan.Tokens.TryGetValue(partnerToken, out var writes))
        {
            foreach (var (lane, value) in writes)
            {
                x[lane] = value;
                Touch(lane, -1);
            }
        }
        if (_position > 0)
        {
            var previous = _ring[(_position - 1) % _ring.Length];
            foreach (var (from, to) in _plan.Carries)
            {
                double carried = previous[from];
                if (carried != 0)
                {
                    x[to] += carried;
                    Touch(to, -1);
                }
            }
        }
        if (_repeat.Any)
        {
            _repeat.Push(partnerToken, _plan.RepeatScope is not { } scope || x[scope] > 0.5);
            foreach (var (lane, span, times) in _plan.Repeats)
            {
                if (_repeat.Seen(span, times))
                {
                    x[lane] = 1;
                    Touch(lane, -1);
                }
            }
        }

        // Every op in a stage sees the state before the stage, as a layer does.
        int ran = 0;
        for (int s = 0; s < _plan.Stages.Length; s++)
        {
            var stage = _plan.Stages[s];
            _delta.Clear();
            for (int h = 0; h < stage.Heads.Length; h++)
            {
                int before = _delta.Count;
                Read(stage.Heads[h], x);
                // A head reads other rows, so it is always run; what it adds otherwise than at rest touches the lane.
                var rest = _plan.HeadsAtRest[s][h];
                if (_delta.Count - before != rest.Length)
                {
                    foreach (var (dest, _) in stage.Heads[h].Copies)
                    {
                        Touch(dest, s);
                    }
                }
                else
                {
                    for (int c = 0; c < rest.Length; c++)
                    {
                        if (_delta[before + c].Value != rest[c])
                        {
                            Touch(_delta[before + c].Lane, s);
                        }
                    }
                }
            }
            if (!_changesOnly)
            {
                foreach (var n in stage.Neurons)
                {
                    if (Fire(n, x, out double value))
                    {
                        _delta.Add((n.Dest, value));
                    }
                }
                ran += stage.Neurons.Length;
            }
            else if (stage.Neurons.Length > 0)
            {
                // The neurons that add something at rest, and those that read a touched lane, in
                // the order the stage holds them: sums to one lane are then made in the same order
                // as when every neuron runs.
                var atRest = _plan.AtRest[s];
                var toRun = _toRun[s];
                if (toRun.Count > 1)
                {
                    toRun.Sort();
                }
                int first = _plan.FirstNeuron[s];
                int a = 0, b = 0;
                while (a < atRest.Length || b < toRun.Count)
                {
                    int i;
                    if (b >= toRun.Count || (a < atRest.Length && atRest[a] < toRun[b]))
                    {
                        // Nothing it reads was touched: it adds what it adds at rest, and need not be run.
                        i = atRest[a++];
                        _delta.Add((stage.Neurons[i].Dest, _plan.ValueAtRest[first + i]));
                        continue;
                    }
                    i = toRun[b++];
                    if (a < atRest.Length && atRest[a] == i)
                    {
                        a++;
                    }
                    var n = stage.Neurons[i];
                    bool fired = Fire(n, x, out double value);
                    if (fired)
                    {
                        _delta.Add((n.Dest, value));
                    }
                    if (fired != _plan.FiresAtRest[first + i] || value != _plan.ValueAtRest[first + i])
                    {
                        Touch(n.Dest, s);
                    }
                }
                ran += toRun.Count;
                toRun.Clear();
            }
            foreach (var (lane, value) in _delta)
            {
                x[lane] += value;
            }
        }
        NeuronsRun = ran;

        if (_position == 0)
        {
            x.CopyTo(_first, 0);
        }
        _position++;
        _furthest = Math.Max(_furthest, _position);

        bool quiet = !_outputTouched && _restOutputs is not null;
        if (quiet)
        {
            if (!_outputsAtRest)
            {
                _restOutputs!.CopyTo(_outputs, 0);
                _outputsAtRest = true;
            }
        }
        else
        {
            for (int i = 0; i < _outputs.Length; i++)
            {
                _outputs[i] = (float)x[_plan.Outputs[i]];
            }
            _outputsAtRest = !_outputTouched;
            if (!_outputTouched)
            {
                _restOutputs = (float[])_outputs.Clone();
                _restSilent = true;
                foreach (float o in _outputs)
                {
                    _restSilent &= o <= 0.5f;
                }
            }
        }

        // A phrase under way says its next token, whatever else the program would say, for as
        // long as the text follows it; a token that departs from it (another adapter's word won)
        // ends it. Its place is kept per position, so a rewind takes it back with the rows.
        int at = _position - 1;
        var place = at > 0 ? _phrase[(at - 1) % _phrase.Length] : NoPhrase;
        _phrase[at % _phrase.Length] = NoPhrase;
        if (place.Output >= 0)
        {
            var phrase = _plan.Manifest.Outputs[place.Output].Tokens;
            if (partnerToken == phrase[place.Next] && place.Next + 1 < phrase.Count)
            {
                _phrase[at % _phrase.Length] = (place.Output, place.Next + 1);
                return EntailVerdict.Saying(phrase[place.Next + 1]);
            }
        }

        if (quiet && _restSilent)
        {
            return EntailVerdict.Silence;
        }
        var verdict = EntailVerdict.Read(_plan.Manifest, _outputs);
        // The first emit that fires is what is said (as in EntailVerdict.Read); a phrase begins there.
        foreach (var o in _plan.Manifest.Outputs)
        {
            if (o.Kind is EntailOutputKind.Say or EntailOutputKind.End && _outputs[o.Row] > 0.5f)
            {
                if (o.Kind == EntailOutputKind.Say && o.Tokens.Count > 1)
                {
                    _phrase[at % _phrase.Length] = (o.Row, 0);
                }
                break;
            }
        }
        // A repeat ban names no token of its own: it rules out whatever continued the
        // earlier run, which only the text so far can say.
        foreach (var o in _plan.Manifest.Outputs)
        {
            if (o.Kind == EntailOutputKind.ForbidRepeat && _outputs[o.Row] > 0.5f && _repeat.Continuation(o.Span) is { } next)
            {
                verdict = verdict.Banning(next);
            }
        }
        return verdict;
    }

    private static bool Fire(CompiledNeuron n, double[] x, out double value)
    {
        double up = n.Up.Eval(x);
        double gate = n.Gate.Eval(x);
        // A closed gate adds nothing a double could hold.
        if (up != 0 && gate > -40)
        {
            value = n.Coef * gate / (1 + Math.Exp(-gate)) * up;
            return true;
        }
        value = 0;
        return false;
    }

    /// <summary>Marks a lane as differing from rest once stage <paramref name="stage"/> has run (-1:
    /// from the start), and lists the neurons of later stages that read it. An earlier stage read
    /// the lane before it changed, and a lane is touched once: its readers are all listed then.</summary>
    private void Touch(int lane, int stage)
    {
        if (!_changesOnly || _laneStep[lane] == _step)
        {
            return;
        }
        _laneStep[lane] = _step;
        _outputTouched |= _isOutput[lane];
        foreach (var (s, i) in _plan.Readers[lane])
        {
            int neuron = _plan.FirstNeuron[s] + i;
            if (s > stage && _neuronStep[neuron] != _step)
            {
                _neuronStep[neuron] = _step;
                _toRun[s].Add(i);
            }
        }
    }

    private void Read(CompiledHead head, double[] x)
    {
        int offset = head.Offset;
        if (head.Pointer is { } pointer)
        {
            offset = -1;
            foreach (var (lane, o) in pointer)
            {
                if (x[lane] > 0.5)
                {
                    offset = o;
                }
            }
            if (offset < 0)
            {
                return;
            }
        }
        // Past the start of the text a head finds the first token.
        var source = offset == 0 ? x : offset >= _position ? (_position == 0 ? x : _first) : _ring[(_position - offset) % _ring.Length];
        foreach (var (dest, form) in head.Copies)
        {
            _delta.Add((dest, form.Eval(source)));
        }
    }

    public void Dispose()
    {
    }

    private sealed record CompiledHead(int Offset, (int Lane, int Offset)[]? Pointer, (int Dest, Form Form)[] Copies);

    private sealed record CompiledNeuron(Form Gate, Form Up, int Dest, double Coef);

    private sealed record Stage(CompiledHead[] Heads, CompiledNeuron[] Neurons);

    /// <summary>A linear form flattened for reading.</summary>
    private sealed class Form
    {
        private readonly double _constant;
        private readonly int[] _lanes;
        private readonly double[] _factors;

        public Form(Lin lin)
        {
            _constant = lin.Const;
            _lanes = lin.Terms.Keys.ToArray();
            _factors = lin.Terms.Values.ToArray();
        }

        public double Eval(double[] x)
        {
            double sum = _constant;
            for (int i = 0; i < _lanes.Length; i++)
            {
                sum += _factors[i] * x[_lanes[i]];
            }
            return sum;
        }

        public ReadOnlySpan<int> Lanes => _lanes;
    }

    /// <summary>What every reader of a program shares.</summary>
    private sealed class Compiled
    {
        public Compiled(EntailProgram p, EntailAdapterBinding binding)
        {
            Manifest = binding.Manifest;
            Lanes = p.Lanes.Count;
            Outputs = binding.Outputs.OrderBy(o => o.Row).Select(o => o.Lane).ToArray();
            var texts = binding.Inputs.ToDictionary(i => i.Row, i => i.Text);
            Tokens = binding.Manifest.Rows.ToDictionary(r => r.Key, r =>
                p.Tokens[texts[r.Value]].Select(w => (w.Key, w.Value)).ToArray());

            // Heads run before the neurons of their layer.
            var stages = new List<Stage>();
            foreach (var layer in p.Ops.GroupBy(o => o.Layer).OrderBy(g => g.Key))
            {
                var heads = layer.OfType<Head>().Select(h => new CompiledHead(h.Offset, h.Pointer?.ToArray(),
                    h.Copies.Select(c => (c.Item1, new Form(c.Item2))).ToArray())).ToArray();
                var neurons = layer.OfType<Neuron>().Select(n => new CompiledNeuron(new Form(n.Gate), new Form(n.Up), n.Dest, n.Coef)).ToArray();
                if (heads.Length > 0)
                {
                    stages.Add(new Stage(heads, Array.Empty<CompiledNeuron>()));
                }
                if (neurons.Length > 0)
                {
                    stages.Add(new Stage(Array.Empty<CompiledHead>(), neurons));
                }
            }
            Stages = stages.ToArray();
            Rest();
            Window = p.Ops.OfType<Head>().Select(h => Math.Max(h.Offset, h.Pointer?.Max(x => x.Offset) ?? 0)).DefaultIfEmpty(0).Max();
            Carries = p.Carries.ToArray();
            Repeats = p.Repeats.ToArray();
            RepeatSpans = p.RepeatSpans.Distinct().ToArray();
            RepeatScope = p.RepeatScope;
            // A carry reads the previous row, so the ring keeps at least one.
            if (Carries.Length > 0)
            {
                Window = Math.Max(Window, 1);
            }
            Reach = ReachOf(p);
        }

        /// <summary>
        /// How far back any lane of a row can depend on the text, in tokens: what a token writes
        /// reaches 0; a carry one more than the lane it copies; a head its offset more than what it
        /// reads (its pointer's lanes too); a neuron as far as its inputs. Worked to a fixed point,
        /// since a head reads the finished rows of earlier tokens. A cycle through a carry, such as
        /// a count, never settles: such a program, and one with a repeat or a phrase, depends on the whole text.
        /// </summary>
        public int? Reach { get; }

        private static int? ReachOf(EntailProgram p)
        {
            // A phrase keeps its place from token to token, however long it is.
            if (p.Repeats.Count > 0 || p.Phrases.Count > 0)
            {
                return null;
            }
            const int Unbounded = 1 << 16;
            var reach = new int[p.Lanes.Count];
            bool changed = true;
            for (int pass = 0; changed; pass++)
            {
                changed = false;
                void Raise(int lane, int to)
                {
                    if (to > reach[lane])
                    {
                        reach[lane] = Math.Min(to, Unbounded);
                        changed = true;
                    }
                }
                int Max(Lin lin) => lin.Terms.Keys.Select(l => reach[l]).DefaultIfEmpty(0).Max();
                foreach (var (from, to) in p.Carries)
                {
                    Raise(to, reach[from] + 1);
                }
                foreach (var op in p.Ops.OrderBy(o => o.Layer))
                {
                    switch (op)
                    {
                        case Neuron n:
                            Raise(n.Dest, Math.Max(Max(n.Gate), Max(n.Up)));
                            break;
                        case Head h:
                            int back = Math.Max(h.Offset, h.Pointer?.Max(x => x.Offset) ?? 0);
                            int choose = h.Pointer?.Select(x => reach[x.Lane]).DefaultIfEmpty(0).Max() ?? 0;
                            foreach (var (dest, source) in h.Copies)
                            {
                                Raise(dest, Math.Max(choose, back + Max(source)));
                            }
                            break;
                    }
                }
                // A chain settles within a pass for each head or carry along it; one that has not
                // settled by then runs round a cycle.
                if (reach.Any(r => r >= Unbounded) || pass > 256)
                {
                    return null;
                }
            }
            return reach.DefaultIfEmpty(0).Max();
        }

        /// <summary>
        /// The rest row: what the stages make of a row of zeros, with every other row zero too.
        /// For each neuron, whether it adds something then and how much; for each head, what it
        /// copies then; for each lane, the neurons that read it.
        /// </summary>
        [System.Diagnostics.CodeAnalysis.MemberNotNull(nameof(FirstNeuron), nameof(AtRest), nameof(FiresAtRest), nameof(ValueAtRest), nameof(HeadsAtRest), nameof(Readers))]
        private void Rest()
        {
            FirstNeuron = new int[Stages.Length];
            for (int s = 0; s < Stages.Length; s++)
            {
                FirstNeuron[s] = Neurons;
                Neurons += Stages[s].Neurons.Length;
            }
            FiresAtRest = new bool[Neurons];
            ValueAtRest = new double[Neurons];
            AtRest = new int[Stages.Length][];
            HeadsAtRest = new double[Stages.Length][][];
            var readers = new List<(int, int)>[Lanes];
            var x = new double[Lanes];
            var zeros = new double[Lanes];
            var delta = new List<(int Lane, double Value)>();
            for (int s = 0; s < Stages.Length; s++)
            {
                delta.Clear();
                HeadsAtRest[s] = new double[Stages[s].Heads.Length][];
                for (int h = 0; h < Stages[s].Heads.Length; h++)
                {
                    var head = Stages[s].Heads[h];
                    int offset = head.Offset;
                    if (head.Pointer is { } pointer)
                    {
                        offset = -1;
                        foreach (var (lane, o) in pointer)
                        {
                            if (x[lane] > 0.5)
                            {
                                offset = o;
                            }
                        }
                    }
                    var copied = offset < 0 ? Array.Empty<double>() : head.Copies.Select(c => c.Form.Eval(offset == 0 ? x : zeros)).ToArray();
                    HeadsAtRest[s][h] = copied;
                    for (int c = 0; c < copied.Length; c++)
                    {
                        delta.Add((head.Copies[c].Dest, copied[c]));
                    }
                }
                var atRest = new List<int>();
                for (int i = 0; i < Stages[s].Neurons.Length; i++)
                {
                    var n = Stages[s].Neurons[i];
                    if (Fire(n, x, out double value))
                    {
                        FiresAtRest[FirstNeuron[s] + i] = true;
                        ValueAtRest[FirstNeuron[s] + i] = value;
                        atRest.Add(i);
                        delta.Add((n.Dest, value));
                    }
                    foreach (int lane in n.Gate.Lanes)
                    {
                        (readers[lane] ??= new()).Add((s, i));
                    }
                    foreach (int lane in n.Up.Lanes)
                    {
                        if (readers[lane] is not { Count: > 0 } list || list[^1] != (s, i))
                        {
                            (readers[lane] ??= new()).Add((s, i));
                        }
                    }
                }
                AtRest[s] = atRest.ToArray();
                foreach (var (lane, value) in delta)
                {
                    x[lane] += value;
                }
            }
            Readers = readers.Select(r => r?.ToArray() ?? Array.Empty<(int, int)>()).ToArray();
        }

        public int Neurons { get; private set; }

        public int[] FirstNeuron { get; private set; }

        public int[][] AtRest { get; private set; }

        public bool[] FiresAtRest { get; private set; }

        public double[] ValueAtRest { get; private set; }

        public double[][][] HeadsAtRest { get; private set; }

        public (int Stage, int Index)[][] Readers { get; private set; }

        public (int From, int To)[] Carries { get; }

        public (int Lane, int Span, int Times)[] Repeats { get; }

        public int[] RepeatSpans { get; }

        /// <summary>See <see cref="EntailProgram.RepeatScope"/>.</summary>
        public int? RepeatScope { get; }

        public EntailAdapterManifest Manifest { get; }

        public int Lanes { get; }

        public int[] Outputs { get; }

        public Dictionary<int, (int Key, double Value)[]> Tokens { get; }

        public Stage[] Stages { get; }

        public int Window { get; private set; }
    }
}
