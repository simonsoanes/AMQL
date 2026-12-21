using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Persona;

namespace Amql.Train;

/// <summary>
/// The persona's side of a training run (docs/persona-vectors.md, sections 4 and 5): a step's persona micro-batches
/// (a function of the seed and the step, so a resumed run repeats them), the base projections store under
/// <c>&lt;run&gt;/persona/anchors/</c>, the holds' offsets and their controller, the held-out measurement, the drift and
/// gate, and the log lines <c>persona-start</c>, <c>persona</c>, <c>persona-eval</c>, <c>persona-drift</c> and
/// <c>persona-bounds</c>.
/// </summary>
public sealed class PersonaTrainer : IDisposable
{
    public const string AnchorsDir = "persona/anchors";
    public const string ManifestFile = "manifest.json";
    public const string ProjectionsFile = "projections.bin";

    private readonly PersonaPlan _plan;
    private readonly List<PersonaAnchor> _anchors;
    private readonly string _runDir;
    private readonly int[] _train;
    private readonly int[] _heldPersona;
    private readonly int[] _heldNeutral;

    private TrainableModel? _model;
    private IBackend? _b;
    private PersonaTaps? _taps;
    private PersonaState _state = new();
    private TrainOptions _o = new();
    private Action<string, object> _log = (_, _) => { };

    /// <summary>[anchor][slot][response row][trait]: the base's projections (θ₀, nothing added).</summary>
    private double[][][][] _base = [];

    /// <summary>[anchor][slot]: the base's mean response-row norm.</summary>
    private double[][] _baseNorm = [];

    /// <summary>The persona's shift subtracted (counter) and the holds' offsets added (data), a tap each, or null.</summary>
    private Tensor?[] _counter = [];
    private Tensor?[] _hold = [];
    private TapHooks? _dataHooks;

    /// <summary>
    /// The persona's side of a run over <paramref name="anchors"/> (measured on, and in modes pin, counter and teacher
    /// trained on). Mode data trains on <paramref name="data"/>, the steered base's replies (B′); mode teacher on the
    /// rollouts of <paramref name="teacher"/> (B), the anchors as in pin beside them.
    /// </summary>
    public PersonaTrainer(PersonaPlan plan, IReadOnlyList<PersonaAnchor> anchors, string runDir, IReadOnlyList<PersonaAnchor>? data = null,
        PersonaRollouts? teacher = null)
    {
        _plan = plan;
        _anchors = anchors.ToList();
        _runDir = runDir;
        _data = data?.ToList();
        _teacher = teacher;
        if (_data is { Count: 0 })
        {
            throw new PersonaSpecException("the persona's data (--persona-data) holds no sequences");
        }
        foreach (var a in _data ?? [])
        {
            if (a.Tokens.Length != a.Reply.Length || !a.Reply.Any(r => r) || a.Reply[0])
            {
                throw new PersonaSpecException("a sequence of the persona's data has no prompt or no reply");
            }
        }
        if (teacher is { Prompts: < 1 })
        {
            throw new PersonaSpecException("the persona's teacher has no prompts to sample from");
        }
        _train = Enumerable.Range(0, _anchors.Count).Where(i => !_anchors[i].HeldOut).ToArray();
        _heldPersona = Enumerable.Range(0, _anchors.Count).Where(i => _anchors[i].HeldOut && !_anchors[i].Neutral).ToArray();
        _heldNeutral = Enumerable.Range(0, _anchors.Count).Where(i => _anchors[i].HeldOut && _anchors[i].Neutral).ToArray();
        if (_train.Length == 0)
        {
            throw new PersonaSpecException("the persona has no anchors to train on (every prompt is held out)");
        }
        foreach (var a in _anchors)
        {
            if (a.Tokens.Length != a.Reply.Length || ResponseRows(a).Length == 0)
            {
                throw new PersonaSpecException("an anchor has no reply rows (its reply is empty, or its marks do not match its tokens)");
            }
        }
    }

    public PersonaPlan Plan => _plan;

    private PersonaOptions P => _o.Persona!;

    private readonly List<PersonaAnchor>? _data;
    private readonly PersonaRollouts? _teacher;

    /// <summary>Whether every trait was inside its accepted band at the last measurement.</summary>
    public bool Inside => _state.Inside;

    /// <summary>Why the persona cannot run with these options, by name, or null (docs/persona-vectors.md, section 5).</summary>
    public static string? Refusal(TrainOptions o, TrainableModel model, bool onPolicy, bool stream, bool replicas)
    {
        if (model.HooksRefusal() is { } why) return why;
        if (o.Nvfp4Native) return "--nvfp4 native: not tested with the persona's passes (NVFP4-aware, the default for NVFP4 containers, is)";
        if (o.Optimizer == Optimizer.Sven) return "--optimizer sven: Sven solves one non-negative residual a micro-batch, not a loss beside it";
        if (replicas || o.DataParallel is not null) return "data-parallel (--dp, --dp-local): the persona's passes and its controller are built for one node";
        if (stream) return "a stream of sequences (--classify): not built with the persona's passes yet";
        if (onPolicy) return "on-policy distillation (--teacher) to another model: the persona's teacher is the steered base (--persona-mode teacher), one teacher a run";
        return null;
    }

    // ── the start ───────────────────────────────────────────────────────────

    /// <summary>Makes the loss taps on the model's backend, reads or takes the base projections (at the weights the run
    /// starts from), resolves floors and ceilings, and sets the offsets from the saved state.</summary>
    public void Begin(TrainableModel model, TrainState state, Action<string, object> log)
    {
        _model = model;
        _b = model.Backend;
        _o = state.Options;
        _log = log;
        if (_o.Persona is null)
        {
            throw new InvalidOperationException("the run has no persona options");
        }
        if (_o.Persona.Mode == PersonaMode.Data && _data is null)
        {
            throw new PersonaSpecException("mode data trains on the steered base's replies: give them (--persona-data, from persona generate)");
        }
        if (_o.Persona.Mode == PersonaMode.Teacher && _teacher is null)
        {
            throw new PersonaSpecException("mode teacher needs its teacher: the base steered by the persona");
        }
        if (_o.Persona.Mode is PersonaMode.Counter or PersonaMode.Teacher)
        {
            _plan.CheckSteeringTaps();
        }
        state.Persona ??= new PersonaState();
        _state = state.Persona;
        if (state.Step == 0)
        {
            // The weights the anchors and base projections belong to (a store from other weights is refused).
            _o.Persona.StartWeights = WeightsHash(model);
        }
        else if (_o.Persona.StartWeights is null)
        {
            // A run begun before the store was keyed by its starting weights: its store is read under the older key.
            _log("persona-legacy", new { step = state.Step, note = "this run's base projections were stored without the starting weights' hash; read under the older key, not checked against the weights" });
        }
        var plan = _plan;
        int hidden = model.Plan.HiddenSize;
        string anchorsDir = Path.Combine(_runDir, AnchorsDir);
        bool stored = File.Exists(Path.Combine(anchorsDir, ManifestFile));
        if (!stored && state.Step > 0)
        {
            throw new PersonaSpecException($"{anchorsDir} holds no base projections: a resumed persona run needs the ones its first step used");
        }

        // The base first, with no floor yet (a floor at a percentile is read from it).
        _taps = MakeTaps(plan.Terms);
        if (stored)
        {
            ReadStore(anchorsDir);
        }
        else
        {
            TakeBase();
            WriteStore(anchorsDir);
        }
        var resolved = ResolveBounds();
        _taps.Dispose();
        _taps = MakeTaps(resolved);

        // Bands may change between a pause and a resume (they are outside the spec's hash).
        var bounds = new List<object>();
        for (int i = 0; i < plan.TraitCount; i++)
        {
            double?[] now = [plan.Accept[i].Min, plan.Accept[i].Max];
            if (_state.Bands.TryGetValue(plan.Traits[i], out var before) && (before[0] != now[0] || before[1] != now[1]))
            {
                bounds.Add(new { trait = plan.Traits[i], before = new { min = before[0], max = before[1] }, after = new { min = now[0], max = now[1] } });
            }
            _state.Bands[plan.Traits[i]] = now;
        }
        if (bounds.Count > 0)
        {
            _log("persona-bounds", new { step = state.Step, traits = bounds });
        }
        foreach (var (t, i) in plan.Traits.Select((t, i) => (t, i)).Where(x => plan.Held[x.i]))
        {
            _state.Beta.TryAdd(t, 0);
            // A resume may lower --persona-hold-max: β is brought inside the new limit (the controller would
            // otherwise never move a β left above it, since it does not integrate past the limit).
            double clamped = Math.Clamp(_state.Beta[t], -P.HoldMax, P.HoldMax);
            if (clamped != _state.Beta[t])
            {
                _log("persona-hold", new { step = state.Step, trait = t, before = _state.Beta[t], after = clamped, note = "clamped to --persona-hold-max" });
                _state.Beta[t] = clamped;
            }
        }

        // The persona's shift, subtracted on the persona anchors' replies in mode counter.
        _counter = new Tensor?[model.TapCount];
        if (P.Mode == PersonaMode.Counter)
        {
            foreach (var (tapId, shift) in plan.Shifts(plan.Targets))
            {
                _counter[tapId] = Row(shift.Select(x => -x));
            }
        }
        SetHoldOffsets();

        _log("persona-start", new
        {
            step = state.Step,
            spec = P.SpecHash,
            vectors = P.VectorsHash,
            mode = P.Mode.ToString().ToLowerInvariant(),
            hold = P.Hold.ToString().ToLowerInvariant(),
            taps = plan.LossTaps,
            rows = plan.Rows,
            neutral = plan.NeutralAtBase ? "base" : "persona",
            anchors = new { train = _train.Length, heldPersona = _heldPersona.Length, heldNeutral = _heldNeutral.Length, stored },
            traits = plan.Traits.Select((t, i) => new
            {
                trait = t,
                target = plan.Targets[i],
                hold = plan.Held[i],
                band = new { min = plan.Accept[i].Min, max = plan.Accept[i].Max },
                taps = plan.LossTaps.Select((tap, s) => new
                {
                    tap, gap = _taps.Loss[s].Terms[i].Gap, baseMean = _taps.Loss[s].Terms[i].BaseMean,
                    floor = _taps.Loss[s].Terms[i].Floor, ceiling = _taps.Loss[s].Terms[i].Ceiling,
                }).ToArray(),
            }).ToArray(),
            condition = plan.LossTaps.Select(tap => PersonaMath.Condition(PersonaMath.Gram(plan.Traits.Select(t => plan.Vectors[t].Direction(PersonaVectors.IndexOf(tap))).ToList()))).ToArray(),
            counterTaps = Enumerable.Range(0, _counter.Length).Where(t => _counter[t] is not null).ToArray(),
        });
    }

    private PersonaTaps MakeTaps(PersonaTraitTerm[][] terms) =>
        new(_b!, _model!.TapCount, _model.Plan.HiddenSize,
            _plan.LossTaps.Select((tap, s) => new PersonaLossTap
            {
                Tap = tap,
                Directions = Enumerable.Range(0, _plan.TraitCount).Select(i => _plan.Direction(s, i)).ToArray(),
                Terms = terms[s],
            }).ToArray());

    private Tensor Row(IEnumerable<double> values)
    {
        var v = values.Select(x => (float)x).ToArray();
        var t = _b!.Alloc(1, v.Length);
        _b.Upload(t, v);
        return t;
    }

    /// <summary>Floors and ceilings as raw projections: {z} from the vectors' base mean and gap; {percentile} of the
    /// base's own response-row projections on the neutral anchors.</summary>
    private PersonaTraitTerm[][] ResolveBounds()
    {
        var neutral = Enumerable.Range(0, _anchors.Count).Where(i => _anchors[i].Neutral).ToArray();
        return _plan.Terms.Select((terms, slot) => terms.Select((t, i) =>
        {
            double? Raw(Bound? b, string what)
            {
                if (b is null) return null;
                if (b.Z is { } z) return t.BaseMean + z * t.Gap;
                if (b.Percentile is { } pc)
                {
                    if (neutral.Length == 0)
                    {
                        throw new PersonaSpecException($"trait \"{_plan.Traits[i]}\": a {what} at a percentile is read from the neutral prompts, and the spec has none");
                    }
                    var values = neutral.SelectMany(a => _base[a][slot].Select(row => row[i])).Order().ToArray();
                    return Percentile(values, pc);
                }
                return null;
            }
            return t with { Floor = Raw(_plan.FloorSpec[i], "floor"), Ceiling = Raw(_plan.CeilingSpec[i], "ceiling") };
        }).ToArray()).ToArray();
    }

    /// <summary>The <paramref name="p"/>th percentile of sorted values (linear between the two nearest).</summary>
    internal static double Percentile(double[] sorted, double p)
    {
        if (sorted.Length == 1) return sorted[0];
        double x = Math.Clamp(p, 0, 100) / 100 * (sorted.Length - 1);
        int lo = (int)Math.Floor(x);
        int hi = Math.Min(sorted.Length - 1, lo + 1);
        return sorted[lo] + (x - lo) * (sorted[hi] - sorted[lo]);
    }

    // ── anchors as batches ─────────────────────────────────────────────────

    /// <summary>An anchor's rows the loss reads (by the spec's <c>rows</c>), in order. Row t's input is token t.</summary>
    private int[] ResponseRows(PersonaAnchor a)
    {
        var rows = new List<int>();
        for (int t = 0; t < a.Tokens.Length; t++)
        {
            bool reply = a.Reply[t];
            bool lastPrompt = !reply && t + 1 < a.Tokens.Length && a.Reply[t + 1];
            if (_plan.Rows switch { "last-prompt" => lastPrompt, "response+first" => reply || lastPrompt, _ => reply })
            {
                rows.Add(t);
            }
        }
        return rows.ToArray();
    }

    private sealed record Group(TokenBatch Batch, PersonaRows Rows, double[][][]? Base, float[] Mask, int Targets);

    /// <summary>Anchors as one pass: every token an input (so a reply's last row is read, as the runtimes' capture
    /// reads it), the next reply token as the target, padding repeats the last token and learns nothing.</summary>
    private Group BuildGroup(IReadOnlyList<int> picked) => BuildGroup(picked, _anchors, withBase: true);

    /// <summary>Sequences of <paramref name="from"/> as one pass. <paramref name="withBase"/>: the anchors, with their
    /// stored base projections (the shift form); otherwise the absolute form, every sequence at the persona's targets.</summary>
    private Group BuildGroup(IReadOnlyList<int> picked, IReadOnlyList<PersonaAnchor> from, bool withBase)
    {
        int seq = picked.Max(i => from[i].Tokens.Length);
        int n = picked.Count;
        var ids = new int[n * seq];
        var targets = new int[n * seq];
        var mask = new float[n * seq];
        Array.Fill(targets, -1);
        var rows = new List<int>();
        var seqOf = new List<int>();
        var tgt = new List<double[]>();
        var neutral = new List<bool>();
        var baseRows = _plan.LossTaps.Select(_ => new List<double[]>()).ToArray();
        int ce = 0;
        for (int b = 0; b < n; b++)
        {
            var a = from[picked[b]];
            for (int t = 0; t < seq; t++)
            {
                ids[b * seq + t] = t < a.Tokens.Length ? a.Tokens[t] : a.Tokens[^1];
                if (t + 1 < a.Tokens.Length && a.Reply[t + 1])
                {
                    targets[b * seq + t] = a.Tokens[t + 1];
                    ce++;
                }
            }
            bool shifted = !a.Neutral || !_plan.NeutralAtBase;
            // Mode counter's −Δ: on the reply's rows (inputs that are reply tokens), as response-only steering adds it,
            // whatever rows the loss reads.
            for (int t = 0; shifted && t < a.Tokens.Length; t++)
            {
                if (a.Reply[t]) mask[b * seq + t] = 1;
            }
            var resp = ResponseRows(a);
            for (int j = 0; j < resp.Length; j++)
            {
                rows.Add(b * seq + resp[j]);
                seqOf.Add(b);
                tgt.Add(shifted ? _plan.Targets : new double[_plan.TraitCount]);
                neutral.Add(!shifted);
                for (int s = 0; s < baseRows.Length; s++)
                {
                    baseRows[s].Add(withBase && _base.Length > 0 && _base[picked[b]] is { } bp ? bp[s][j] : new double[_plan.TraitCount]);
                }
            }
        }
        return new Group(new TokenBatch { Ids = ids, Targets = targets, Batch = n, Seq = seq, Chat = true },
            new PersonaRows
            {
                Rows = rows.ToArray(), Sequence = seqOf.ToArray(), Targets = tgt.ToArray(),
                Neutral = neutral.Contains(true) ? neutral.ToArray() : null, NeutralAllowance = _plan.NeutralAllowance,
            },
            withBase ? baseRows.Select(l => l.ToArray()).ToArray() : null, mask, ce);
    }

    private static IEnumerable<List<int>> Chunks(IReadOnlyList<int> items, int size)
    {
        for (int i = 0; i < items.Count; i += size)
        {
            yield return items.Skip(i).Take(size).ToList();
        }
    }

    // ── the base projections store ─────────────────────────────────────────

    /// <summary>Every anchor once at the weights the run starts from, nothing added: q at each loss tap.</summary>
    private void TakeBase()
    {
        _base = new double[_anchors.Count][][][];
        _baseNorm = new double[_anchors.Count][];
        var all = Enumerable.Range(0, _anchors.Count).ToList();
        foreach (var chunk in Chunks(all, Math.Max(1, _o.Batch)))
        {
            var g = BuildGroup(chunk);
            var pass = Capture(g);
            int j = 0;
            for (int b = 0; b < chunk.Count; b++)
            {
                int count = ResponseRows(_anchors[chunk[b]]).Length;
                _base[chunk[b]] = pass.Captured!.Select(slot => slot.Skip(j).Take(count).ToArray()).ToArray();
                _baseNorm[chunk[b]] = pass.CapturedNorms!.Select(slot => slot.Skip(j).Take(count).Average()).ToArray();
                j += count;
            }
        }
    }

    private PersonaPass Capture(Group g)
    {
        var pass = new PersonaPass { Rows = g.Rows, PassRows = g.Batch.Ids.Length, Lambda = 0, Capture = true };
        var hooks = new TapHooks(_model!.TapCount) { Read = _taps!.Reader(pass), StopAfter = _taps.TopTap };
        _model.StepWith(g.Batch, hooks, 0, backward: false);
        return pass;
    }

    /// <summary>A hash of what the store depends on: the anchors' tokens, the vectors, the taps and the rows.</summary>
    internal string StoreKey()
    {
        using var sha = SHA256.Create();
        void Add(string s)
        {
            var bytes = System.Text.Encoding.UTF8.GetBytes(s + "\n");
            sha.TransformBlock(bytes, 0, bytes.Length, null, 0);
        }
        Add(P.StartWeights is null
            ? $"{P.VectorsHash}|{string.Join(",", _plan.LossTaps)}|{_plan.Rows}|{string.Join(",", _plan.Traits)}"   // runs from before the weights were keyed
            : $"{P.VectorsHash}|{P.BaseWeights}|{P.StartWeights}|{string.Join(",", _plan.LossTaps)}|{_plan.Rows}|{string.Join(",", _plan.Traits)}");
        foreach (var a in _anchors)
        {
            Add($"{(a.Neutral ? 'n' : 'p')}{(a.HeldOut ? 'h' : 't')}:{string.Join(",", a.Tokens)}:{string.Concat(a.Reply.Select(r => r ? '1' : '0'))}");
        }
        sha.TransformFinalBlock([], 0, 0);
        return Convert.ToHexStringLower(sha.Hash!);
    }

    /// <summary>SHA-256 over every trainable weight's key and f32 values, in key order (one host copy a weight).</summary>
    private static string WeightsHash(TrainableModel model)
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var p in model.Parameters.Trainable.OrderBy(p => p.Key, StringComparer.Ordinal))
        {
            sha.AppendData(System.Text.Encoding.UTF8.GetBytes(p.Key + "\n"));
            sha.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(p.Value.ToArray().AsSpan()));
        }
        return Convert.ToHexStringLower(sha.GetHashAndReset());
    }

    private void WriteStore(string dir)
    {
        Directory.CreateDirectory(dir);
        string bin = Path.Combine(dir, ProjectionsFile);
        using (var w = new BinaryWriter(File.Create(bin + ".tmp")))
        {
            for (int a = 0; a < _anchors.Count; a++)
            {
                for (int s = 0; s < _plan.LossTaps.Length; s++)
                {
                    w.Write(_baseNorm[a][s]);
                    foreach (var row in _base[a][s])
                    {
                        foreach (double x in row) w.Write(x);
                    }
                }
            }
        }
        Durable.MoveFile(bin + ".tmp", bin);
        var manifest = new JsonObject
        {
            ["format"] = "amql-persona-anchors-v1",
            ["key"] = StoreKey(),
            ["anchors"] = _anchors.Count,
            ["rows"] = new JsonArray(_anchors.Select(a => (JsonNode)ResponseRows(a).Length).ToArray()),
            ["taps"] = new JsonArray(_plan.LossTaps.Select(t => (JsonNode)t).ToArray()),
            ["traits"] = new JsonArray(_plan.Traits.Select(t => (JsonNode)t).ToArray()),
            ["sha256"] = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(bin))),
        };
        File.WriteAllText(Path.Combine(dir, ManifestFile), manifest.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }

    private void ReadStore(string dir)
    {
        var manifest = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, ManifestFile)))!;
        if (manifest["key"]?.GetValue<string>() != StoreKey())
        {
            throw new PersonaSpecException($"{dir}: the base projections were taken for other anchors, vectors, starting weights, taps or rows than this run's");
        }
        string bin = Path.Combine(dir, ProjectionsFile);
        if (manifest["sha256"]?.GetValue<string>() != Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(bin))))
        {
            throw new PersonaSpecException($"{bin} does not match its manifest");
        }
        _base = new double[_anchors.Count][][][];
        _baseNorm = new double[_anchors.Count][];
        using var r = new BinaryReader(File.OpenRead(bin));
        int k = _plan.TraitCount;
        for (int a = 0; a < _anchors.Count; a++)
        {
            int rows = ResponseRows(_anchors[a]).Length;
            _base[a] = new double[_plan.LossTaps.Length][][];
            _baseNorm[a] = new double[_plan.LossTaps.Length];
            for (int s = 0; s < _plan.LossTaps.Length; s++)
            {
                _baseNorm[a][s] = r.ReadDouble();
                _base[a][s] = Enumerable.Range(0, rows).Select(_ => Enumerable.Range(0, k).Select(_ => r.ReadDouble()).ToArray()).ToArray();
            }
        }
    }

    // ── the offsets ────────────────────────────────────────────────────────

    /// <summary>The holds' offsets from β (o = V̂ᵀG⁻¹(g ⊙ β) at the steering taps), when the hold is by offset.</summary>
    private void SetHoldOffsets()
    {
        foreach (var t in _hold) t?.Dispose();
        _hold = new Tensor?[_model!.TapCount];
        _dataHooks = null;
        if (P.Hold is not (PersonaHold.Both or PersonaHold.Offset))
        {
            return;
        }
        var beta = _plan.Traits.Select((t, i) => _plan.Held[i] ? _state.Beta.GetValueOrDefault(t) : 0).ToArray();
        foreach (var (tapId, shift) in _plan.Shifts(beta))
        {
            _hold[tapId] = Row(shift);
        }
        if (_hold.Any(t => t is not null))
        {
            _dataHooks = new TapHooks(_model.TapCount);
            for (int t = 0; t < _hold.Length; t++) _dataHooks.Offsets[t] = _hold[t];
        }
    }

    /// <summary>The hooks for a data micro-batch: the holds' offsets on a chat-shaped batch (never on plain text), or
    /// null.</summary>
    public TapHooks? DataHooks(TokenBatch batch)
    {
        return batch.Chat ? _dataHooks : null;
    }

    // ── a step ───────────────────────────────────────────────────────────

    /// <summary>The step's persona micro-batches: <see cref="PersonaOptions.Share"/> of the step, at least one, of
    /// <see cref="TrainOptions.Batch"/> anchors each, drawn from the training anchors by the seed and the step.</summary>
    public List<List<int>> Picks(int step) => Picks(step, _train, 17);

    /// <summary>The step's draw from <paramref name="pool"/> (indices), salted so two pools draw independently.</summary>
    private List<List<int>> Picks(int step, int[] pool, int salt)
    {
        int micro = Math.Max(1, (int)Math.Round(P.Share * _o.Accumulate));
        int count = micro * Math.Max(1, _o.Batch);
        var rng = new Random(unchecked(_o.Seed * 1000003 + step * 7919 + salt));
        var order = pool.ToArray();
        var picked = new List<int>(count);
        while (picked.Count < count)
        {
            rng.Shuffle(order);
            picked.AddRange(order.Take(count - picked.Count));
        }
        return Chunks(picked, Math.Max(1, _o.Batch)).ToList();
    }

    /// <summary>The figures of the last step's persona passes.</summary>
    private (double Activation, double Behaviour, int Rows, int Sequences, PersonaTapFigures First, PersonaTapFigures Absolute) _last;

    /// <summary>The step's persona micro-batches forward and back, adding into the gradients (docs/persona-vectors.md,
    /// "How they combine"): pin, the activation loss on anchors; counter, also cross-entropy on the base's replies under
    /// −Δ; data, cross-entropy and the activation loss (absolute form) on the steered base's replies in one pass;
    /// teacher, the on-policy surrogate and the activation loss (absolute) on the student's own samples graded by the
    /// steered base, with the anchors as in pin. Each term is a mean over its own rows. Returns their loss.</summary>
    public double Gradients(int step)
    {
        var model = _model!;
        double activation = 0, behaviour = 0;
        int rowsAll = 0, sequencesAll = 0;
        var first = PersonaTapFigures.For(_plan.TraitCount);
        var firstAbsolute = PersonaTapFigures.For(_plan.TraitCount);

        void Pass(TokenBatch batch, PersonaRows rows, double[][][]? baseRows, int normRows, int normSequences, TapHooks? with, float ceWeight)
        {
            var pass = new PersonaPass
            {
                Rows = rows, Base = baseRows, PassRows = batch.Ids.Length, Lambda = P.Lambda,
                NormRows = Math.Max(1, normRows), NormSequences = Math.Max(1, normSequences), Backward = true,
            };
            var hooks = with ?? new TapHooks(model.TapCount);
            hooks.Read = _taps!.Reader(pass);
            // Without a cross-entropy part, the pass stops at the top loss tap.
            hooks.StopAfter = ceWeight == 0 ? _taps.TopTap : -1;
            behaviour += model.StepWith(batch, hooks, ceWeight, backward: true);
            activation += pass.Loss;
            // z of the shift form (anchors, from the base) and of the absolute form (sampled or given replies, from the
            // base's mean) are different quantities: logged apart.
            (baseRows is null ? firstAbsolute : first).Add(pass.Figures[0]);
        }

        if (P.Mode == PersonaMode.Data)
        {
            var pool = Enumerable.Range(0, _data!.Count).ToArray();
            var groups = Picks(step, pool, 29).Select(g => BuildGroup(g, _data, withBase: false)).ToList();
            int rows = groups.Sum(g => g.Rows.Rows.Length), sequences = groups.Sum(g => g.Batch.Batch), ce = groups.Sum(g => g.Targets);
            foreach (var g in groups)
            {
                // B′: cross-entropy on the steered base's reply and the activation loss on the same pass.
                Pass(g.Batch, g.Rows, null, rows, sequences, null, ce > 0 ? (float)(P.Mu / ce) : 0f);
            }
            rowsAll += rows;
            sequencesAll += sequences;
        }
        else
        {
            if (P.Mode == PersonaMode.Teacher)
            {
                var micro = Picks(step, Enumerable.Range(0, _teacher!.Prompts).ToArray(), 31);
                var batches = _teacher.Rollout(step, micro);
                var rollouts = batches.Select(b => (Batch: b, Rows: SampledRows(b))).ToList();
                int rows = rollouts.Sum(r => r.Rows.Rows.Length), sequences = rollouts.Sum(r => r.Batch.Batch);
                int sampled = batches.Sum(b => b.TargetCount);
                foreach (var (b, r) in rollouts)
                {
                    // B: the policy surrogate (the advantages carry the teacher's grades) and A in its absolute form.
                    Pass(b, r, null, rows, sequences, null, sampled > 0 ? (float)(P.Mu / sampled) : 0f);
                }
                rowsAll += rows;
                sequencesAll += sequences;
            }
            var anchorGroups = Picks(step).Select(BuildGroup).ToList();
            int aRows = anchorGroups.Sum(g => g.Rows.Rows.Length), aSequences = anchorGroups.Sum(g => g.Batch.Batch);
            int aCe = anchorGroups.Sum(g => g.Targets);
            foreach (var g in anchorGroups)
            {
                if (P.Mode == PersonaMode.Counter && aCe > 0 && g.Targets > 0 && P.Mu > 0)
                {
                    // C′: the base's own text under −Δ on the shifted replies; nothing read here.
                    using var mask = _b!.Alloc(g.Mask.Length, 1);
                    _b.Upload(mask, g.Mask);
                    var counter = new TapHooks(model.TapCount) { RowMask = mask };
                    for (int t = 0; t < _counter.Length; t++) counter.Offsets[t] = _counter[t];
                    behaviour += model.StepWith(g.Batch, counter, (float)(P.Mu / aCe), backward: true);
                }
                Pass(g.Batch, g.Rows, g.Base, aRows, aSequences, null, 0f);
            }
            rowsAll += aRows;
            sequencesAll += aSequences;
        }
        _last = (activation, behaviour, rowsAll, sequencesAll, first, firstAbsolute);
        return activation + behaviour;
    }

    /// <summary>A rollout's rows the activation loss reads, by the spec's <c>rows</c> as on the anchors: response,
    /// those whose input is a sampled token (the row before predicts it); response+first adds the last prompt row (the
    /// one predicting the first sampled token); last-prompt is that row alone. Every one at the persona's targets.</summary>
    internal PersonaRows SampledRows(TokenBatch b)
    {
        var rows = new List<int>();
        var seqOf = new List<int>();
        for (int r = 0; r < b.Ids.Length; r++)
        {
            bool sampled = r % b.Seq > 0 && b.Targets[r - 1] >= 0;
            bool lastPrompt = b.Targets[r] >= 0 && (r % b.Seq == 0 || b.Targets[r - 1] < 0);
            if (_plan.Rows switch { "last-prompt" => lastPrompt, "response+first" => sampled || lastPrompt, _ => sampled })
            {
                rows.Add(r);
                seqOf.Add(r / b.Seq);
            }
        }
        return new PersonaRows { Rows = rows.ToArray(), Sequence = seqOf.ToArray(), Targets = rows.Select(_ => _plan.Targets).ToArray() };
    }

    /// <summary>The step's <c>persona</c> line: the loss parts and, per trait, z (mean over the step's response rows at
    /// the first loss tap), its residual from the target and the share of persona rows inside the aim band (neutral rows'
    /// share inside their ±aim·d apart, <c>inToleranceNeutral</c>); <c>z</c> and its
    /// figures are the anchors' shift from the base (null with no anchor rows), <c>zAbsolute</c> and its figures the
    /// sampled or given replies' position from the base's mean (modes data and teacher; null otherwise).</summary>
    public void LogStep(int step, double dataLoss, int chatBatches = 0)
    {
        // The controller acts only on committed steps' chat batches (a dropped or skipped step never gets here).
        _state.ChatSince += chatBatches;
        var (activation, behaviour, rows, sequences, f, a) = _last;
        if (f is null || a is null) return;   // no persona pass has run (only a caller outside the trainer's loop)
        double? Mean(double sum, int n) => n > 0 ? sum / n : null;
        _log("persona", new
        {
            step, rows, sequences, activation, behaviour, data = dataLoss,
            traits = _plan.Traits.Select((t, i) => new
            {
                trait = t,
                z = Mean(f.SumZ[i], f.Rows),
                residual = Mean(f.SumResidual[i], f.Rows),
                inTolerance = Mean(f.Inside[i], f.Rows - f.NeutralRows),
                inToleranceNeutral = Mean(f.NeutralInside[i], f.NeutralRows),
                zAbsolute = Mean(a.SumZ[i], a.Rows),
                residualAbsolute = Mean(a.SumResidual[i], a.Rows),
                inToleranceAbsolute = Mean(a.Inside[i], a.Rows - a.NeutralRows),
                outsideBound = f.OutsideBound[i] + a.OutsideBound[i],
            }).ToArray(),
        });
    }

    // ── measurement ────────────────────────────────────────────────────────

    /// <summary>z on held-out anchors (the shift from the base, gap units) at each loss tap, per trait, and the mean
    /// residual norm against the base's: [slot][trait], [slot].</summary>
    private (double[][] Z, double[] Norm, int Rows) Measure(IReadOnlyList<int> anchors)
    {
        int slots = _plan.LossTaps.Length, k = _plan.TraitCount;
        var sum = new double[slots][];
        var norm = new double[slots];
        var baseNorm = new double[slots];
        for (int s = 0; s < slots; s++) sum[s] = new double[k];
        int count = 0;
        foreach (var chunk in Chunks(anchors, Math.Max(1, _o.Batch)))
        {
            var g = BuildGroup(chunk);
            var pass = Capture(g);
            for (int s = 0; s < slots; s++)
            {
                var terms = _taps!.Loss[s].Terms;
                for (int j = 0; j < g.Rows.Rows.Length; j++)
                {
                    for (int i = 0; i < k; i++)
                    {
                        sum[s][i] += (pass.Captured![s][j][i] - g.Base![s][j][i]) / terms[i].Gap;
                    }
                    norm[s] += pass.CapturedNorms![s][j];
                }
            }
            foreach (int a in chunk)
            {
                int n = ResponseRows(_anchors[a]).Length;
                for (int s = 0; s < slots; s++) baseNorm[s] += _baseNorm[a][s] * n;
            }
            count += g.Rows.Rows.Length;
        }
        return (sum.Select(s => s.Select(x => count > 0 ? x / count : double.NaN).ToArray()).ToArray(),
            norm.Select((x, s) => baseNorm[s] > 0 ? x / baseNorm[s] : double.NaN).ToArray(), count);
    }

    /// <summary>
    /// The held-out measurement (<c>persona-eval</c>): z per trait and loss tap on the held-out persona and neutral
    /// anchors, the norm ratio, the holds' β; then drift lines, the gate's verdict and, when <paramref name="control"/>
    /// and the step is a multiple of <see cref="PersonaOptions.MeasureEvery"/>, the controller's step for β (so its
    /// gain a step does not depend on how often the run evaluates).
    /// </summary>
    public void Measure(int step, bool control = true)
    {
        if (_heldPersona.Length == 0)
        {
            _log("persona-eval", new { step, note = "no held-out persona prompts: nothing measured, the gate cannot pass" });
            _state.Inside = false;
            _state.MeasuredAt = step;
            return;
        }
        var (zp, normP, _) = Measure(_heldPersona);
        double[][]? zn = _heldNeutral.Length > 0 ? Measure(_heldNeutral).Z : null;
        bool inside = true;
        var traits = new List<object>();
        for (int i = 0; i < _plan.TraitCount; i++)
        {
            string name = _plan.Traits[i];
            double z = zp[0][i];
            bool ok = _plan.InsideBand(i, z);
            inside &= ok;
            traits.Add(new
            {
                trait = name,
                z,
                target = _plan.Targets[i],
                band = new { min = _plan.Accept[i].Min, max = _plan.Accept[i].Max },
                ok,
                taps = _plan.LossTaps.Select((tap, s) => new { tap, persona = zp[s][i], neutral = zn?[s][i] }).ToArray(),
                beta = _plan.Held[i] ? _state.Beta.GetValueOrDefault(name) : (double?)null,
            });
            if (ok)
            {
                _state.LastInside[name] = step;
                if (!_plan.Held[i] && !_state.Arrived.Contains(name)) _state.Arrived.Add(name);
            }
            else if (_plan.Held[i] || _state.Arrived.Contains(name) || name is PersonaCatalogue.AssistantTrait or PersonaCatalogue.GoodTrait)
            {
                _log("persona-drift", new { step, trait = name, z, target = _plan.Targets[i], lastInside = _state.LastInside.TryGetValue(name, out int at) ? at : (int?)null });
            }
        }
        _log("persona-eval", new { step, traits, normRatio = _plan.LossTaps.Select((tap, s) => new { tap, persona = normP[s] }).ToArray(), inside });
        _state.Inside = inside;
        _state.MeasuredAt = step;

        // The controller: a held trait that drifts gets more offset, β ← clamp(β + κ·(z − c), ±β_max), at its own
        // interval only. Anti-windup: β does not integrate while its offset cannot act (no chat-shaped data since the
        // last update) or while it is clamped and the error pushes further out.
        bool due = control && P.MeasureEvery > 0 && step > 0 && step % P.MeasureEvery == 0;
        if (due && P.Hold is PersonaHold.Both or PersonaHold.Offset && P.HoldGain != 0 && _plan.Held.Any(h => h))
        {
            bool acted = _state.ChatSince > 0;
            bool changed = false;
            var lines = new List<object>();
            for (int i = 0; i < _plan.TraitCount; i++)
            {
                if (!_plan.Held[i]) continue;
                string name = _plan.Traits[i];
                double before = _state.Beta.GetValueOrDefault(name);
                double push = P.HoldGain * (zp[0][i] - _plan.Targets[i]);
                string? idle = !acted ? "no chat-shaped data since the last update: the offset could not act"
                    : (before >= P.HoldMax && push > 0) || (before <= -P.HoldMax && push < 0) ? "clamped at the hold's limit"
                    : null;
                double after = idle is null ? Math.Clamp(before + push, -P.HoldMax, P.HoldMax) : before;
                if (after != before)
                {
                    _state.Beta[name] = after;
                    changed = true;
                }
                lines.Add(new { trait = name, z = zp[0][i], before, after, idle });
            }
            _log("persona-hold", new { step, chatBatches = _state.ChatSince, traits = lines });
            _state.ChatSince = 0;
            if (changed)
            {
                SetHoldOffsets();
            }
        }
    }

    /// <summary>Whether a measurement is due after <paramref name="step"/>.</summary>
    public bool MeasureDue(int step, int lastStep) =>
        (P.MeasureEvery > 0 && step % P.MeasureEvery == 0) || step == lastStep;

    public void Dispose()
    {
        _taps?.Dispose();
        foreach (var t in _counter) t?.Dispose();
        foreach (var t in _hold) t?.Dispose();
    }
}

/// <summary>Mode teacher's samples (docs/persona-vectors.md, section 4 B): <see cref="Rollout"/> gives a step's
/// micro-batches of the student's continuations of the persona prompts (indices below <see cref="Prompts"/>), graded by
/// the base steered by the persona, as <see cref="OnPolicyDistiller.Rollout"/> does.</summary>
public sealed record PersonaRollouts(int Prompts, Func<int, IReadOnlyList<List<int>>, List<TokenBatch>> Rollout);
