using System.Collections.Concurrent;
using Amql.Cluster.Memory;
using Amql.Cluster.Storage;

namespace Amql.Train;

/// <summary>
/// Streamed training's tiered parameter store (docs/training.md, "Streaming"). Every trainable unit of the model
/// (<see cref="StreamUnit"/>) has its parts (weight, gradient, optimiser state) in the cheapest tier that has room:
/// the container (a weight never changed, state never stepped), the disk store, host RAM, the device. A part is made
/// resident when the model reads it (<see cref="ParameterSet.Get"/> calls <see cref="Use"/>) inside a scope the model
/// opens (the embedding, a layer's forward or recomputed backward, a micro-batch's outer weights); it stays pinned
/// until the scope closes, and is evicted, its contents copied down only when no lower tier holds them, when another
/// part needs its room. The victim is the part whose next use in the walk (forward up the layers, backward down) is
/// furthest away. Layers ahead are read into host RAM in the background.
///
/// <para>The arithmetic is the resident trainer's: the same kernels on the same tensors, so a streamed run is
/// bit-identical to a resident one (the tests check this on the CPU and on CUDA).</para>
/// </summary>
public sealed partial class ParameterStream : IDisposable
{
    private readonly TrainableModel _model;
    private readonly IBackend _b;
    private readonly StreamOptions _o;
    private readonly TrainOptions _t;
    private readonly ParameterSet _set;
    private readonly Action<string, object>? _log;
    private readonly Dictionary<Parameter, StreamParam> _params = new(ReferenceEqualityComparer.Instance);
    private readonly List<StreamParam> _trained = new();
    private readonly List<StreamSlot> _slots = new();
    private readonly HashSet<StreamSlot> _resident = new();
    private readonly HashSet<StreamSlot> _hosted = new();
    private readonly List<Scope> _scopes = new();
    private readonly object _gate = new();
    private readonly object _sourceGate = new();
    private readonly string _dir;
    private readonly IStreamRemote? _remote;
    private const string RemoteFile = "(head)";
    private readonly bool _pinnedHost;
    private readonly int _layers;
    private long _deviceBytes;
    private long _hostBytes;
    private long _diskBytes;
    private long _clock;
    private int _position;
    private int _serial;

    /// <summary>
    /// Attaches a stream to a model built streamed (<c>new TrainableModel(..., streamed: true)</c>): from here on the
    /// model's weights are read through it.
    /// </summary>
    public ParameterStream(TrainableModel model, StreamOptions options, TrainOptions train, Action<string, object>? log = null)
    {
        if (!model.Parameters.Deferred)
        {
            throw new ArgumentException("a stream needs a model built streamed (its weights as shells)");
        }
        if (model.StreamRefusal() is { } refusal)
        {
            throw new NotSupportedException($"streamed training does not take {refusal}");
        }
        if (train.Optimizer is not (Optimizer.AdamW or Optimizer.Rowan))
        {
            throw new NotSupportedException($"streamed training steps AdamW and Rowan, not {train.Optimizer}");
        }
        if (train.RowMasked)
        {
            throw new NotSupportedException("streamed training does not take --train-rows or --train-expert-routes");
        }
        if (model.Parameters.NativeSettings is not null && train.Optimizer != Optimizer.AdamW)
        {
            throw new NotSupportedException($"--nvfp4 native streams with AdamW only, not --optimizer {train.Optimizer.ToString().ToLowerInvariant()}");
        }
        if (train.OptimizerState == StateFormat.Blockwise8 && train.Optimizer == Optimizer.Rowan)
        {
            throw new NotSupportedException("--optimizer rowan streams a compact moment as bf16 (--optimizer-state bf16); " +
                                            "8-bit blockwise is not built for it");
        }
        if (train.OptimizerState != StateFormat.F32 && train.Optimizer is not (Optimizer.AdamW or Optimizer.Rowan))
        {
            throw new NotSupportedException($"a compact --optimizer-state streams with AdamW and Rowan, not --optimizer {train.Optimizer.ToString().ToLowerInvariant()}");
        }
        _model = model;
        _b = model.Backend;
        _o = options;
        _t = train;
        _set = model.Parameters;
        _log = log;
        _layers = model.Plan.Layers.Count;
        _remote = options.Remote;
        if (_remote is null)
        {
            _dir = Path.GetFullPath(options.DiskDirectory ?? throw new ArgumentException("a stream needs a disk directory"));
            Directory.CreateDirectory(_dir);
        }
        else
        {
            // A worker: no disk store of its own; a directory, if given, takes only gradients spilled mid-step.
            _dir = options.DiskDirectory is { } spill ? Path.GetFullPath(spill) : "";
            if (_dir.Length > 0)
            {
                Directory.CreateDirectory(_dir);
            }
        }
        _pinnedHost = _b.Kind == DeviceKind.Cuda && Amql.Cluster.Gpu.GpuDevice.Available;
        SeedSerial();
        Units = BuildUnits();
        if (_remote is not null)
        {
            MarkAllRemote();
        }
        _set.Use = Use;
        _set.ResetGrads = DropStep;
        model.Stream = this;
        _prefetcher = new Thread(PrefetchLoop) { IsBackground = true, Name = "amql stream prefetch" };
        _prefetcher.Start();
    }

    public IReadOnlyList<StreamUnit> Units { get; }

    public StreamOptions Options => _o;

    /// <summary>Bytes moved since the last <see cref="ResetTraffic"/>.</summary>
    public StreamTraffic Traffic { get; private set; } = new();

    public StreamTraffic ResetTraffic()
    {
        var t = Traffic;
        Traffic = new StreamTraffic { DevicePeak = _deviceBytes, HostPeak = _hostBytes, DiskPeak = _diskBytes };
        return t;
    }

    public long DeviceBytes => _deviceBytes;
    public long HostBytes => _hostBytes;
    public long DiskBytes => _diskBytes;

    /// <summary>The disk store's directory.</summary>
    public string StoreDirectory => _dir;

    // ── units ────────────────────────────────────────────────────────────

    private List<StreamUnit> BuildUnits()
    {
        var byName = new Dictionary<string, StreamUnit>(StringComparer.Ordinal);
        var units = new List<StreamUnit>();
        int trainIndex = 0;
        foreach (var p in _set.All)
        {
            string name = _set.ScopeOf(p);
            if (!byName.TryGetValue(name, out var unit))
            {
                unit = new StreamUnit(units.Count, name, _layers);
                byName[name] = unit;
                units.Add(unit);
            }
            unit.Parameters.Add(p);
            if (p.Native is { } held)
            {
                _params[p] = NativeParam(unit, p, held, ref trainIndex);
                continue;
            }
            bool fp4 = p.Master is not null;
            var w = Slot(unit, p, StreamPart.Weight, p.Updated, SlotOrigin.Source);
            var sp = new StreamParam
            {
                P = p,
                Unit = unit,
                W = w,
                Value = fp4 ? Slot(unit, p, StreamPart.Value, p.Value, SlotOrigin.Derived) : null,
                Scales = fp4 ? Slot(unit, p, StreamPart.Scales, p.Fp4Scales!, SlotOrigin.Source) : null,
                G = p.Trainable ? Slot(unit, p, StreamPart.Grad, p.Grad!, SlotOrigin.Zero) : null,
                TrainIndex = p.Trainable ? trainIndex++ : -1,
            };
            if (p.Trainable)
            {
                // The optimiser's state, as its resident form keeps it: AdamW both moments; Rowan one moment, a second
                // for the weights it steps with AdamW, and two rows of a matrix weight.
                bool matrix = _t.Optimizer == Optimizer.Rowan && Rowan.IsMatrix(p);
                sp.RowanMatrix = matrix;
                bool compact = _t.OptimizerState != StateFormat.F32 && !(p.Elements < ParameterSet.CompactMinimum || p.FullMoments);
                if (compact)
                {
                    // A compact --optimizer-state, by ParameterSet.AllocateMoments' rule: packed, unless the weight is small
                    // or a table read by rows. A Rowan matrix weight keeps no V: its moment alone packs.
                    p.MomentFormat = _t.OptimizerState;
                    int packed = checked((int)Nvfp4Codec.PackedFloats(_t.OptimizerState, p.Elements));
                    p.M ??= _set.Shell(1, packed);
                    if (!matrix)
                    {
                        p.V ??= _set.Shell(1, packed);
                    }
                }
                p.M ??= _set.Shell(p.Value.Rows, p.Value.Cols);
                sp.M = Slot(unit, p, StreamPart.M, p.M, SlotOrigin.Zero);
                if (!matrix)
                {
                    p.V ??= _set.Shell(p.Value.Rows, p.Value.Cols);
                    sp.V = Slot(unit, p, StreamPart.V, p.V, SlotOrigin.Zero);
                }
                else
                {
                    int rows = (int)p.Shape[0];
                    p.RowV ??= _set.Shell(1, rows);
                    p.RowW ??= _set.Shell(1, rows);
                    sp.RowV = Slot(unit, p, StreamPart.RowV, p.RowV, SlotOrigin.Zero);
                    // Made from the weights at their first step (as Rowan's constructor makes it at the run's start,
                    // from the same weights: nothing changes them before).
                    sp.RowW = Slot(unit, p, StreamPart.RowW, p.RowW, SlotOrigin.None);
                }
                _trained.Add(sp);
            }
            _params[p] = sp;
        }
        return units;
    }

    /// <summary>
    /// A weight held natively as NVFP4 codes: its codes are the weight part (from the container until stepped), its
    /// block scales the container's always; trained, its gradient, its moments in the run's state format and its
    /// residual, each a part of its own, zero until the unit's first step.
    /// </summary>
    private StreamParam NativeParam(StreamUnit unit, Parameter p, Nvfp4Native held, ref int trainIndex)
    {
        if (held.Units.Count != 1)
        {
            throw new NotSupportedException($"'{p.Key}': a weight of {held.Units.Count} NVFP4 units (a packed expert stack) does not stream");
        }
        var u = held.Units[0];
        var sp = new StreamParam
        {
            P = p,
            Unit = unit,
            W = Slot(unit, p, StreamPart.Weight, u.Codes, SlotOrigin.Source),
            Scales = Slot(unit, p, StreamPart.Scales, u.Scales, SlotOrigin.Source),
            G = p.Trainable ? Slot(unit, p, StreamPart.Grad, u.Grad!, SlotOrigin.Zero) : null,
            TrainIndex = p.Trainable ? trainIndex++ : -1,
            Native = u,
        };
        if (p.Trainable)
        {
            int packed = checked((int)Nvfp4Codec.PackedFloats(_t.OptimizerState, u.Elements));
            p.MomentFormat = _t.OptimizerState;
            u.M ??= _set.Shell(1, packed);
            u.V ??= _set.Shell(1, packed);
            sp.M = Slot(unit, p, StreamPart.M, u.M, SlotOrigin.Zero);
            sp.V = Slot(unit, p, StreamPart.V, u.V, SlotOrigin.Zero);
            if (u.Residual is { } residual)
            {
                sp.Residual = Slot(unit, p, StreamPart.Residual, residual, SlotOrigin.Zero);
            }
            _trained.Add(sp);
        }
        return sp;
    }

    private StreamSlot Slot(StreamUnit unit, Parameter p, StreamPart part, Tensor shell, SlotOrigin origin)
    {
        if (shell.Host is not null || shell.Device != IntPtr.Zero)
        {
            throw new InvalidOperationException($"'{p.Key}' {part} already has storage: the model was not built streamed");
        }
        var slot = new StreamSlot { Id = _slots.Count, Unit = unit, P = p, Part = part, Shell = shell, Origin = origin };
        _slots.Add(slot);
        unit.Slots.Add(slot);
        return slot;
    }

    // ── scopes ───────────────────────────────────────────────────────────

    internal enum ScopeKind
    {
        Micro,
        Embedding,
        Layer,
        Internal,
    }

    /// <summary>A stretch of the walk whose parts stay pinned on the device until it closes.</summary>
    internal sealed class Scope : IDisposable
    {
        public required ParameterStream Owner { get; init; }
        public required ScopeKind Kind { get; init; }
        public int Layer { get; init; }
        public bool Grads { get; init; }
        public bool Backward { get; init; }
        public List<StreamSlot> Pinned { get; } = new();
        public HashSet<StreamSlot> PinnedSet { get; } = new();
        public HashSet<StreamUnit> Units { get; } = new();
        public bool Closed;

        public void Dispose() => Owner.Close(this);
    }

    private Scope Open(ScopeKind kind, int layer, bool grads, bool backward, int position)
    {
        var scope = new Scope { Owner = this, Kind = kind, Layer = layer, Grads = grads, Backward = backward };
        _scopes.Add(scope);
        _position = position;
        return scope;
    }

    // Positions in the walk, for choosing what to evict (the part used furthest ahead goes first): the embedding
    // forward 0, layer l forward 1 + l, the head and final norm n + 1, layer l backward 2n + 1 − l, the embedding's
    // backward 2n + 2; a cycle of 2n + 3.
    private int Cycle => 2 * _layers + 3;
    private int ForwardAt(int layer) => 1 + layer;
    private int BackwardAt(int layer) => 2 * _layers + 1 - layer;
    private int OuterAt => _layers + 1;
    private int EmbedBackwardAt => 2 * _layers + 2;

    private int NextUse(StreamSlot s)
    {
        var u = s.Unit;
        int c = _position, n = Cycle;
        int Dist(int v) => ((v - c) % n + n) % n;
        int d = u.Layer < 0 ? Math.Min(Dist(0), Dist(EmbedBackwardAt))
            : u.Layer >= _layers ? Dist(OuterAt)
            : Math.Min(Dist(ForwardAt(u.Layer)), Dist(BackwardAt(u.Layer)));
        // An expert may not be chosen again: it goes before its layer's dense weights. Gradients and state are not
        // needed by a forward pass: they go before weights at the same distance.
        return d * 4 + (u.Expert >= 0 ? 2 : 0) + (s.Part is StreamPart.Weight or StreamPart.Scales or StreamPart.Value ? 0 : 1);
    }

    /// <summary>A micro-batch's outer scope: the final norm and head (with gradients when it learns), held until it
    /// ends; the embedding's gradient joins it once the backward pass has left layer 0.</summary>
    internal IDisposable OpenMicro(bool backward)
    {
        if (_scopes.Count > 0)
        {
            throw new InvalidOperationException("a micro-batch opened inside another stream scope");
        }
        MicroStarted(backward);
        return Open(ScopeKind.Micro, -1, grads: backward, backward: false, position: OuterAt);
    }

    private readonly List<StreamParam> _embedUsed = new();

    /// <summary>The embedding's forward: its weights only. What it read is taken again, with gradients, for its backward.</summary>
    internal IDisposable OpenEmbedding()
    {
        _embedUsed.Clear();
        return Open(ScopeKind.Embedding, -1, grads: false, backward: false, position: 0);
    }

    /// <summary>A layer's forward (weights) or its recomputed backward (weights and gradients).</summary>
    internal IDisposable OpenLayer(int layer, bool backward)
    {
        var scope = Open(ScopeKind.Layer, layer, grads: backward, backward: backward, position: backward ? BackwardAt(layer) : ForwardAt(layer));
        Prefetch(layer, backward);
        return scope;
    }

    private void Close(Scope scope)
    {
        if (scope.Closed)
        {
            return;
        }
        if (!_scopes.Contains(scope))
        {
            throw new InvalidOperationException("a stream scope closed that is not open");
        }
        while (!ReferenceEquals(_scopes[^1], scope))
        {
            // Left open by an exception thrown inside it: unpinned without its end-of-scope work, so the exception
            // that left it reaches the caller instead of this one.
            var abandoned = _scopes[^1];
            foreach (var s in abandoned.Pinned)
            {
                s.Pins--;
            }
            abandoned.Closed = true;
            _scopes.RemoveAt(_scopes.Count - 1);
        }
        if (scope.Grads)
        {
            // The backward kernels added into these gradients.
            foreach (var s in scope.Pinned)
            {
                if (s.Part == StreamPart.Grad && s.Resident)
                {
                    Modified(s);
                }
            }
        }
        if (scope.Kind == ScopeKind.Layer && scope.Backward)
        {
            LayerBackwardDone(scope);
        }
        foreach (var s in scope.Pinned)
        {
            s.Pins--;
        }
        scope.Closed = true;
        _scopes.RemoveAt(_scopes.Count - 1);
        if (scope.Kind == ScopeKind.Micro)
        {
            MicroEnded();
        }
        if (scope.Kind == ScopeKind.Layer && scope.Backward && scope.Layer == 0 && _scopes.Count > 0 && _scopes[^1].Kind == ScopeKind.Micro)
        {
            // The backward pass reaches the embedding next (its norm, then the table): its weights and gradients
            // resident for it, held by the micro-batch's scope.
            var micro = _scopes[^1];
            _position = EmbedBackwardAt;
            foreach (var sp in _embedUsed)
            {
                AcquireParam(sp, micro);
            }
        }
    }

    /// <summary>Called by <see cref="ParameterSet.Get"/>: the weight is about to be read.</summary>
    private void Use(Parameter p)
    {
        if (_scopes.Count == 0)
        {
            throw new InvalidOperationException($"'{p.Key}' was read outside a stream scope");
        }
        var scope = _scopes[^1];
        var sp = _params[p];
        if (scope.Kind == ScopeKind.Embedding && !_embedUsed.Contains(sp))
        {
            _embedUsed.Add(sp);
        }
        RecordUse(sp.Unit, scope);
        AcquireParam(sp, scope);
    }

    /// <summary>The weight (with its block scales and rounded value) and, in a scope that learns, its gradient,
    /// resident and pinned in the scope. A unit behind on its updates is caught up first.</summary>
    private void AcquireParam(StreamParam sp, Scope scope)
    {
        if (sp.Unit.Trainable && sp.Unit.SteppedThrough < _lastApplied)
        {
            CatchUp(sp.Unit);
        }
        scope.Units.Add(sp.Unit);
        Acquire(sp.W, scope);
        if (sp.Scales is not null)
        {
            Acquire(sp.Scales, scope);
            if (sp.Value is not null)
            {
                AcquireValue(sp, scope);   // NVFP4-aware; a native weight's codes are decoded by the product that reads them
            }
        }
        if (scope.Grads && sp.G is not null)
        {
            Acquire(sp.G, scope);
            sp.Unit.Touched |= _inStep;
        }
    }

    /// <summary>An NVFP4 master's rounded value: computed from the master and its scales (both resident) when it is
    /// not already of the master's current version.</summary>
    private void AcquireValue(StreamParam sp, Scope scope)
    {
        var s = sp.Value!;
        if (!s.Resident)
        {
            Reserve(s.Bytes);
            Materialize(s);
            s.DerivedFrom = -1;
        }
        if (s.DerivedFrom != sp.W.Version)
        {
            // The rounding also clamps the master to its blocks' range, in place: a master not yet clamped (read from
            // the container or a copy made before) has changed, and its lower copies are stale.
            sp.P.Round(_b);
            if (sp.ClampedVersion != sp.W.Version)
            {
                Modified(sp.W);
                sp.ClampedVersion = sp.W.Version;
            }
            s.DerivedFrom = sp.W.Version;
        }
        Pin(s, scope);
    }

    private void Pin(StreamSlot s, Scope scope)
    {
        s.Clock = ++_clock;
        if (scope.PinnedSet.Add(s))
        {
            s.Pins++;
            scope.Pinned.Add(s);
        }
    }

    /// <summary>Makes a part resident (reading it from the nearest tier that holds it) and pins it in the scope.</summary>
    private void Acquire(StreamSlot s, Scope scope)
    {
        if (!s.Resident)
        {
            Load(s);
        }
        Pin(s, scope);
    }

    private unsafe void Load(StreamSlot s)
    {
        if (s.Pending is { } pending)
        {
            pending.GetAwaiter().GetResult();
        }
        Reserve(s.Bytes);
        Materialize(s);
        lock (_gate)
        {
            if (s.HostValid)
            {
                Upload(s, s.Host!);
                s.Clock = ++_clock;
                return;
            }
        }
        if (s.DiskValid)
        {
            var buffer = ReadDisk(s)!;
            Upload(s, buffer);
            KeepOnHost(s, buffer, s.Version);
            return;
        }
        if (s.OriginValid && s.Origin == SlotOrigin.Zero)
        {
            _b.Fill(s.Shell, 0f);
            return;
        }
        if (s.OriginValid && s.Origin == SlotOrigin.Source)
        {
            var values = ReadSource(s);
            _b.Upload(s.Shell, values);
            Interlocked.Add(ref Traffic.HostToDevice, s.Bytes);
            // Kept in host RAM when there is room: a second read of the container widens it again.
            if (_hostBytes + s.Bytes <= _o.HostBytes)
            {
                var buffer = AllocHost(s.Bytes);
                values.AsSpan().CopyTo(Floats(buffer, s.Shell.Length));
                KeepOnHost(s, buffer, s.Version);
            }
            return;
        }
        if (s.Part == StreamPart.RowW && s.Origin == SlotOrigin.None && s.Version == 0)
        {
            // Rowan's row norms before the weight's first step: made by the caller (StepParam).
            _b.Fill(s.Shell, 0f);
            return;
        }
        throw new InvalidOperationException($"{s}: its contents are in no tier (version {s.Version})");
    }

    private float[] ReadSource(StreamSlot s)
    {
        float[] values;
        lock (_sourceGate)
        {
            values = s.P.Native is not null ? _set.SourceNative(s.P, scales: s.Part == StreamPart.Scales)
                : s.Part == StreamPart.Scales ? _set.SourceScales(s.P) : _set.SourceValues(s.P);
        }
        if (values.LongLength != s.Shell.Length)
        {
            throw new InvalidDataException($"{s}: the container gives {values.LongLength} values for {s.Shell.Length}");
        }
        Interlocked.Add(ref Traffic.SourceRead, s.Bytes);
        return values;
    }

    private void KeepOnHost(StreamSlot s, NativeBuffer buffer, int version)
    {
        lock (_gate)
        {
            if (s.Host is not null || s.Version != version)
            {
                FreeHost(buffer);
                return;
            }
            s.Host = buffer;
            s.HostVersion = version;
            _hosted.Add(s);
            _hostBytes += s.Bytes;
            Traffic.HostPeak = Math.Max(Traffic.HostPeak, _hostBytes);
        }
        EnforceHost();
    }

    private void Materialize(StreamSlot s)
    {
        var fresh = _b.Alloc(s.Shell.Rows, s.Shell.Cols);
        s.Shell.Host = fresh.Host;
        s.Shell.Device = fresh.Device;
        fresh.Host = null;
        fresh.Device = IntPtr.Zero;
        _resident.Add(s);
        _deviceBytes += s.Bytes;
        Traffic.DevicePeak = Math.Max(Traffic.DevicePeak, _deviceBytes);
        s.Clock = ++_clock;
    }

    private void Dematerialize(StreamSlot s)
    {
        _b.Release(s.Shell);
        _resident.Remove(s);
        _deviceBytes -= s.Bytes;
        if (s.Part == StreamPart.Value)
        {
            s.DerivedFrom = -1;
        }
    }

    private void Upload(StreamSlot s, NativeBuffer buffer)
    {
        _b.Upload(s.Shell, Floats(buffer, s.Shell.Length));
        Interlocked.Add(ref Traffic.HostToDevice, s.Bytes);
    }

    private static unsafe Span<float> Floats(NativeBuffer buffer, long count) => new((void*)buffer.Pointer, checked((int)count));

    /// <summary>The part's contents changed on the device: every lower copy is now stale.</summary>
    private void Modified(StreamSlot s)
    {
        lock (_gate)
        {
            s.Version++;
            if (s.Host is not null)
            {
                DropHost(s);
            }
        }
    }

    /// <summary>Back to all zeros (a gradient after its step), held nowhere.</summary>
    private void ResetToZero(StreamSlot s)
    {
        if (s.Resident)
        {
            Dematerialize(s);
        }
        lock (_gate)
        {
            s.Version++;
            s.Origin = SlotOrigin.Zero;
            s.OriginVersion = s.Version;
            if (s.Host is not null)
            {
                DropHost(s);
            }
        }
    }

    // ── device room ──────────────────────────────────────────────────────

    /// <summary>Evicts unpinned parts, furthest next use first, until <paramref name="bytes"/> more fit the device budget.</summary>
    private void Reserve(long bytes)
    {
        while (_deviceBytes + bytes > _o.DeviceBytes)
        {
            StreamSlot? victim = null;
            int best = -1;
            foreach (var s in _resident)
            {
                if (s.Pins > 0)
                {
                    continue;
                }
                int d = NextUse(s);
                if (d > best || (d == best && s.Clock < victim!.Clock))
                {
                    best = d;
                    victim = s;
                }
            }
            if (victim is null)
            {
                // Everything resident is in use: the working set is larger than the budget. Allowed (the arithmetic
                // must go on), and counted, so the plan can say so.
                Overcommitted = Math.Max(Overcommitted, _deviceBytes + bytes - _o.DeviceBytes);
                break;
            }
            EvictDevice(victim);
        }
    }

    /// <summary>The most the device held over its budget because every resident part was in use.</summary>
    public long Overcommitted { get; private set; }

    private unsafe void EvictDevice(StreamSlot s)
    {
        if (s.Part != StreamPart.Value && !s.Below)
        {
            var buffer = AllocHost(s.Bytes);
            _b.Download(s.Shell, Floats(buffer, s.Shell.Length));
            Interlocked.Add(ref Traffic.DeviceToHost, s.Bytes);
            Dematerialize(s);
            KeepOnHost(s, buffer, s.Version);
            return;
        }
        Dematerialize(s);
    }

    // ── host room ────────────────────────────────────────────────────────

    /// <summary>Drops or writes down host copies, furthest next use first, until host RAM is within its budget.</summary>
    private void EnforceHost()
    {
        while (true)
        {
            StreamSlot? victim;
            lock (_gate)
            {
                if (_hostBytes <= _o.HostBytes)
                {
                    return;
                }
                victim = null;
                int best = -1;
                foreach (var s in _hosted)
                {
                    if (_remote is not null && _dir.Length == 0 && s.Part == StreamPart.Grad && s.HostValid && !s.DiskValid && !s.Resident)
                    {
                        // A worker without a spill directory keeps a step's gradients in RAM past the budget.
                        continue;
                    }
                    int d = NextUse(s) + (s.DiskValid || s.OriginValid || s.Resident ? 1 << 20 : 0);
                    if (d > best || (d == best && s.Clock < victim!.Clock))
                    {
                        best = d;
                        victim = s;
                    }
                }
                if (victim is null)
                {
                    return;
                }
                // A stale copy, or one the disk, the container or the device also holds: dropped.
                if (!victim.HostValid || victim.DiskValid || victim.OriginValid || victim.Resident)
                {
                    DropHost(victim);
                    continue;
                }
            }
            // Only here: the host copy is the newest. Written to the disk store first.
            WriteDisk(victim, victim.Host!, pinnedByCheckpoint: false);
            lock (_gate)
            {
                DropHost(victim);
            }
        }
    }

    private void DropHost(StreamSlot s)
    {
        var buffer = s.Host!;
        s.Host = null;
        _hosted.Remove(s);
        _hostBytes -= s.Bytes;
        FreeHost(buffer);
    }

    // Host buffers by padded size, reused (pinning memory is slow); at most a few spare.
    private readonly Dictionary<long, Stack<NativeBuffer>> _spare = new();
    private long _spareBytes;

    private static long Pad(long bytes) => (bytes + DirectFile.BlockSize - 1) / DirectFile.BlockSize * DirectFile.BlockSize;

    private NativeBuffer AllocHost(long bytes)
    {
        long size = Pad(bytes);
        lock (_spare)
        {
            if (_spare.TryGetValue(size, out var stack) && stack.Count > 0)
            {
                _spareBytes -= size;
                return stack.Pop();
            }
        }
        return _pinnedHost ? NativeBuffer.AllocatePinned(size) : NativeBuffer.AllocateHost(size);
    }

    private void FreeHost(NativeBuffer buffer)
    {
        long size = buffer.Length;
        lock (_spare)
        {
            if (_spareBytes + size <= Math.Min(1L << 30, Math.Max(64L << 20, _o.HostBytes / 8)))
            {
                if (!_spare.TryGetValue(size, out var stack))
                {
                    _spare[size] = stack = new Stack<NativeBuffer>();
                }
                stack.Push(buffer);
                _spareBytes += size;
                return;
            }
        }
        buffer.Dispose();
    }

    // ── disk store ───────────────────────────────────────────────────────

    private StorageEngine? _engine;
    private StorageEngine Engine => _engine ??= new StorageEngine();

    /// <summary>Files of the disk store kept by checkpoints (file → checkpoint names).</summary>
    private readonly Dictionary<string, HashSet<string>> _fileRefs = new(StringComparer.Ordinal);

    private bool Pinned(string file) => _fileRefs.TryGetValue(file, out var refs) && refs.Count > 0;

    /// <summary>Writes a part's contents (from a host buffer of its current version) to the disk store: over its own
    /// working file, or a new one when a checkpoint keeps the old.</summary>
    private void WriteDisk(StreamSlot s, NativeBuffer buffer, bool pinnedByCheckpoint)
    {
        int version = s.Version;
        if (_remote is not null && s.Part != StreamPart.Grad)
        {
            // The network tier: the head's store is this run's lower tier.
            _remote.Write(s.P.Key, s.Part, Floats(buffer, s.Shell.Length));
            Interlocked.Add(ref Traffic.NetSent, s.Bytes);
            lock (_gate)
            {
                s.DiskFile = RemoteFile;
                s.DiskVersion = version;
            }
            return;
        }
        string? file = s.DiskFile;
        if (file is null || Pinned(file))
        {
            file = NewFileName(s);
        }
        string path = Path.Combine(_dir, file);
        long size = Pad(s.Bytes);
        bool existed = File.Exists(path);
        if (!existed && _diskBytes + size > _o.DiskBytes)
        {
            throw new IOException($"the disk store is full: {StreamOptions.Gb(_diskBytes)} of its {StreamOptions.Gb(_o.DiskBytes)} " +
                                  $"(--stream-disk) and {s} needs {StreamOptions.Gb(size)} more");
        }
        ulong sum = Checksum.Of(buffer, s.Bytes);
        using (var f = DirectFile.Open(path, DirectFileMode.Create))
        {
            Engine.WriteAsync(f, 0, buffer, 0, size).GetAwaiter().GetResult();
        }
        if (pinnedByCheckpoint)
        {
            using var flush = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite);
            flush.Flush(flushToDisk: true);
        }
        else
        {
            lock (_gate)
            {
                _unflushed.Add(file);
            }
        }
        Interlocked.Add(ref Traffic.DiskWrite, s.Bytes);
        lock (_gate)
        {
            if (!existed)
            {
                _diskBytes += size;
                Traffic.DiskPeak = Math.Max(Traffic.DiskPeak, _diskBytes);
            }
            if (s.DiskFile is { } old && old != file && !Pinned(old))
            {
                DeleteFile(old, s.Bytes);
            }
            s.DiskFile = file;
            s.DiskVersion = version;
            s.DiskChecksum = sum;
        }
    }

    /// <summary>A store file name no file has: the serial goes on from the largest in the directory (another process's
    /// files, a kept checkpoint's), and a name that exists is never reused.</summary>
    private string NewFileName(StreamSlot s)
    {
        while (true)
        {
            string file = $"{s.Id:D7}-{Interlocked.Increment(ref _serial):D6}.bin";
            if (!File.Exists(Path.Combine(_dir, file)))
            {
                return file;
            }
        }
    }

    /// <summary>The serial past every store file already in the directory.</summary>
    private void SeedSerial()
    {
        if (_dir.Length == 0 || !Directory.Exists(_dir))
        {
            return;
        }
        foreach (var path in Directory.EnumerateFiles(_dir, "*.bin"))
        {
            string name = Path.GetFileNameWithoutExtension(path);
            int dash = name.LastIndexOf('-');
            if (dash > 0 && int.TryParse(name.AsSpan(dash + 1), out int n) && n > _serial)
            {
                _serial = n;
            }
        }
    }

    private void DeleteFile(string file, long bytes)
    {
        try
        {
            File.Delete(Path.Combine(_dir, file));
            _diskBytes -= Pad(bytes);
        }
        catch (IOException)
        {
        }
    }

    /// <summary>Reads a part's disk copy into a fresh host buffer, checking its checksum. A prefetch (<paramref
    /// name="mayFail"/>) can race a newer write of the same working file: it gets null and reads nothing.</summary>
    private NativeBuffer? ReadDisk(StreamSlot s, bool mayFail = false)
    {
        if (_remote is not null && s.DiskFile == RemoteFile)
        {
            var remote = AllocHost(s.Bytes);
            var status = _remote.Read(s.P.Key, s.Part, Floats(remote, s.Shell.Length));
            Interlocked.Add(ref Traffic.NetReceived, status == RemotePartStatus.Values ? s.Bytes : 0);
            if (s.Part == StreamPart.RowW && status == RemotePartStatus.Values)
            {
                _params[s.P].RowWReady = true;
            }
            return remote;
        }
        string file;
        int version;
        ulong sum;
        lock (_gate)
        {
            (file, version, sum) = (s.DiskFile!, s.DiskVersion, s.DiskChecksum);
        }
        var buffer = AllocHost(s.Bytes);
        using (var f = DirectFile.Open(Path.Combine(_dir, file)))
        {
            Engine.ReadAsync(f, 0, buffer, 0, Pad(s.Bytes)).GetAwaiter().GetResult();
        }
        Interlocked.Add(ref Traffic.DiskRead, s.Bytes);
        if (Checksum.Of(buffer, s.Bytes) != sum)
        {
            FreeHost(buffer);
            if (mayFail)
            {
                return null;
            }
            throw new InvalidDataException($"{s}: the disk store's copy {file} (version {version}) fails its checksum");
        }
        return buffer;
    }

    // ── prefetch ─────────────────────────────────────────────────────────

    private readonly Thread _prefetcher;
    private readonly BlockingCollection<StreamSlot> _prefetch = new();
    private volatile bool _stopping;

    /// <summary>Asks for the dense units of the next layers of the walk to be read into host RAM.</summary>
    private void Prefetch(int layer, bool backward)
    {
        for (int k = 1; k <= _o.Prefetch; k++)
        {
            int next = backward ? layer - k : layer + k;
            if (next < 0 || next >= _layers)
            {
                break;
            }
            if (!_denseOf.TryGetValue(next, out var unit))
            {
                continue;
            }
            foreach (var s in unit.Slots)
            {
                if (s.Part is StreamPart.Weight or StreamPart.Scales || (backward && s.Part == StreamPart.Grad))
                {
                    lock (_gate)
                    {
                        if (s.Resident || s.HostValid || s.Pending is not null || s.OriginValid && s.Origin == SlotOrigin.Zero)
                        {
                            continue;
                        }
                        if (!s.DiskValid && !(s.OriginValid && s.Origin == SlotOrigin.Source))
                        {
                            continue;
                        }
                        if (_hostBytes + s.Bytes > _o.HostBytes)
                        {
                            return;
                        }
                        var done = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                        s.Pending = done.Task;
                        _pendingDone[s] = done;
                    }
                    _prefetch.Add(s);
                }
            }
        }
    }

    private Dictionary<int, StreamUnit>? _denseOfCache;
    private Dictionary<int, StreamUnit> _denseOf => _denseOfCache ??= Units.Where(u => u.Expert < 0 && u.Layer >= 0 && u.Layer < _layers)
        .ToDictionary(u => u.Layer);

    private readonly ConcurrentDictionary<StreamSlot, TaskCompletionSource> _pendingDone = new();

    private unsafe void PrefetchLoop()
    {
        foreach (var s in _prefetch.GetConsumingEnumerable())
        {
            if (_stopping)
            {
                Finish(s);
                continue;
            }
            try
            {
                int version;
                bool disk;
                lock (_gate)
                {
                    version = s.Version;
                    disk = s.DiskValid;
                    if (s.Resident || s.HostValid || !(disk || s.OriginValid && s.Origin == SlotOrigin.Source))
                    {
                        Finish(s);
                        continue;
                    }
                }
                if (TestPrefetchFault?.Invoke(s) is { } fault)
                {
                    throw fault;
                }
                NativeBuffer buffer;
                if (disk)
                {
                    if (ReadDisk(s, mayFail: true) is not { } read)
                    {
                        Finish(s);
                        continue;
                    }
                    buffer = read;
                }
                else
                {
                    var values = ReadSource(s);
                    buffer = AllocHost(s.Bytes);
                    values.AsSpan().CopyTo(Floats(buffer, s.Shell.Length));
                }
                lock (_gate)
                {
                    if (s.Host is null && s.Version == version && _hostBytes + s.Bytes <= _o.HostBytes)
                    {
                        s.Host = buffer;
                        s.HostVersion = version;
                        _hosted.Add(s);
                        _hostBytes += s.Bytes;
                        Interlocked.Add(ref Traffic.Prefetched, s.Bytes);
                    }
                    else
                    {
                        FreeHost(buffer);
                    }
                }
            }
            catch (Exception e)
            {
                // Not fatal (the part is read when it is needed), but reported in the next step's log.
                Interlocked.CompareExchange(ref _prefetchFailure, e, null);
            }
            Finish(s);
        }
    }

    private Exception? _prefetchFailure;

    /// <summary>The first background read that failed since the last call (the part was then read when needed).</summary>
    public Exception? TakePrefetchFailure() => Interlocked.Exchange(ref _prefetchFailure, null);

    /// <summary>Tests: a failure to raise in the background reader for a part.</summary>
    internal Func<StreamSlot, Exception?>? TestPrefetchFault { get; set; }

    private void Finish(StreamSlot s)
    {
        lock (_gate)
        {
            s.Pending = null;
        }
        if (_pendingDone.TryRemove(s, out var done))
        {
            done.TrySetResult();
        }
    }

    public void Dispose()
    {
        _stopping = true;
        _prefetch.CompleteAdding();
        _prefetcher.Join();
        foreach (var s in _slots)
        {
            if (s.Resident)
            {
                Dematerialize(s);
            }
            if (s.Host is not null)
            {
                DropHost(s);
            }
        }
        lock (_spare)
        {
            foreach (var stack in _spare.Values)
            {
                while (stack.Count > 0)
                {
                    stack.Pop().Dispose();
                }
            }
            _spare.Clear();
        }
        _engine?.Dispose();
        _maps?.Dispose();
        _stats?.Dispose();
        _set.Use = null;
        _set.ResetGrads = null;
        _model.Stream = null;
    }
}

/// <summary>A fast 64-bit checksum of a part's bytes (four interleaved multiply-rotate lanes), for every copy that
/// leaves memory: the disk store and the network.</summary>
internal static class Checksum
{
    public static unsafe ulong Of(NativeBuffer buffer, long bytes)
    {
        // Over 1 GiB at a time (a span holds at most 2 GiB), folded.
        const long chunk = 1L << 30;
        if (bytes <= chunk)
        {
            return Of(new ReadOnlySpan<byte>((void*)buffer.Pointer, (int)bytes));
        }
        ulong h = 0;
        for (long at = 0; at < bytes; at += chunk)
        {
            h = System.Numerics.BitOperations.RotateLeft(h, 7) ^ Of(new ReadOnlySpan<byte>((void*)(buffer.Pointer + (nint)at), (int)Math.Min(chunk, bytes - at)));
        }
        return h;
    }

    public static ulong Of(ReadOnlySpan<byte> data)
    {
        const ulong k = 0x9E3779B97F4A7C15UL;
        ulong a = 1, b = 2, c = 3, d = 4;
        var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ulong>(data);
        int i = 0;
        for (; i + 4 <= words.Length; i += 4)
        {
            a = System.Numerics.BitOperations.RotateLeft((a ^ words[i]) * k, 31);
            b = System.Numerics.BitOperations.RotateLeft((b ^ words[i + 1]) * k, 29);
            c = System.Numerics.BitOperations.RotateLeft((c ^ words[i + 2]) * k, 27);
            d = System.Numerics.BitOperations.RotateLeft((d ^ words[i + 3]) * k, 23);
        }
        for (; i < words.Length; i++)
        {
            a = System.Numerics.BitOperations.RotateLeft((a ^ words[i]) * k, 31);
        }
        for (int j = words.Length * 8; j < data.Length; j++)
        {
            b = System.Numerics.BitOperations.RotateLeft((b ^ data[j]) * k, 29);
        }
        ulong h = a ^ System.Numerics.BitOperations.RotateLeft(b, 17) ^ System.Numerics.BitOperations.RotateLeft(c, 34) ^
                  System.Numerics.BitOperations.RotateLeft(d, 51) ^ (ulong)data.Length;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdUL;
        h ^= h >> 33;
        return h;
    }
}
