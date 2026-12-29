using System.Runtime.InteropServices;

namespace Amql.Inference;

// ── residual steering on the device ─────────────────────────────────────────
//
// The engine's half of the residual steering seam (docs/persona-vectors.md, sections 4 B and F; the managed half is
// GenericRuntime.Steering.cs): after each layer of the layer path and each visit of the visit path, the ops the
// steering names for that tap, one amqe_steer_rows launch each over the pass's rows. An addend's vector goes up
// already scaled (the f32 product the managed runtime adds), a clamp's as its unit direction.
//
// Ops limited to response rows read each row's position on the device: a small table, one entry a sequence of the
// pass (the sequence's device position and its response start, and its first row in the pass), written before a pass
// or a replay when it differs from the one there. So a captured decode graph replays right as its sequences move on
// and as their response starts change, without being captured again.
//
// With no steering (the default) nothing is uploaded, nothing is launched, and no graph is dropped.

public sealed partial class GpuEngine
{
    private sealed class DeviceSteerOp
    {
        public IntPtr Vector;
        public int Mode;          // 0 add, 1 clamp
        public float Lo, Hi;
        public bool ResponseOnly;
    }

    private ResidualSteering? _steering;
    private DeviceSteerOp[][] _steerOps = [];
    private IntPtr _steerTable;
    private long[] _steerTableHost = [];
    private int _steerEntries;
    private bool _steerCapturing;

    /// <summary>Why this engine cannot run <paramref name="steering"/>, or null when it can.</summary>
    public string? SteeringRefusal(ResidualSteering steering)
    {
        if (_shard is not null)
        {
            return "a model spread over nodes is not steered (its residual rows live on the coordinator between layers)";
        }
        if (_streams > 1 || _visits?.Walk is not null)
        {
            return "a multi-stream gated residual has no single residual row to steer";
        }
        if (_sequences.Any(s => s.Passes > 1))
        {
            return "a sequence goes round a loop adapter's layers more than once";
        }
        return steering.Refusal(_plan);
    }

    /// <summary>
    /// The residual ops to apply after layers (the layer path) or visits (the visit path), on every sequence this
    /// engine runs; null, the default, applies none. Setting it drops captured passes so the next step records the
    /// launches again. Ops limited to response rows act from each sequence's <see cref="GpuSequence.ResponseStart"/>.
    /// </summary>
    public ResidualSteering? Steering
    {
        get => _steering;
        set
        {
            if (ReferenceEquals(value, _steering))
            {
                return;
            }
            if (value is not null && SteeringRefusal(value) is { } why)
            {
                throw new UnsupportedOperatorException($"residual steering: {why}");
            }
            Check(Native.amqe_sync(_engine), "steering");
            FreeSteering();
            _steering = value;
            DropCapturedPasses();
            if (value is null)
            {
                return;
            }
            int taps = _visits?.Schedule.Count ?? _layers.Length;
            _steerOps = value.ByTap(taps).Select(ops => ops.Select(op =>
            {
                var host = op switch
                {
                    ResidualAddend a => a.Scaled(),
                    ResidualClamp c => c.Direction,
                    _ => throw new ArgumentException(op.GetType().Name),
                };
                var device = Alloc(host.Length * 4L);
                Upload(device, host);
                var clamp = op as ResidualClamp;
                return new DeviceSteerOp
                {
                    Vector = device,
                    Mode = clamp is null ? 0 : 1,
                    Lo = clamp?.Floor ?? float.NegativeInfinity,
                    Hi = clamp?.Ceiling ?? float.PositiveInfinity,
                    ResponseOnly = op.ResponseOnly,
                };
            }).ToArray()).ToArray();
            if (value.AnyResponseOnly)
            {
                _steerTable = Alloc(MaxBatch * 16L);
            }
        }
    }

    /// <summary>The response start of the engine's own sequence (the one <see cref="Prefill(ReadOnlySpan{int})"/> and
    /// <see cref="Step(int)"/> run): see <see cref="GpuSequence.ResponseStart"/>.</summary>
    public int ResponseStart
    {
        get => _main.ResponseStart;
        set => _main.ResponseStart = value;
    }

    /// <summary>What a saved state depends on from the steering (<see cref="MarkGeometry"/>): "" without one, so states
    /// saved before steering existed restore as they did.</summary>
    private string SteeringGeometry() => _steering is null ? "" : ";steer-" + _steering.Fingerprint[..16];

    private void FreeSteering()
    {
        foreach (var op in _steerOps.SelectMany(o => o))
        {
            Free(op.Vector);
        }
        _steerOps = [];
        if (_steerTable != IntPtr.Zero)
        {
            Free(_steerTable);
            _steerTable = IntPtr.Zero;
        }
        _steerTableHost = [];
        _steerEntries = 0;
    }

    /// <summary>Every captured pass that runs the layers: the decode graph and each visit-path sequence's graphs.</summary>
    private void DropCapturedPasses()
    {
        _graphReady = false;
        if (_visits is not null)
        {
            foreach (var seq in _sequences)
            {
                if (seq.Depth is { } depth)
                {
                    DropDepthGraph(depth);
                }
            }
        }
    }

    /// <summary>The response table's entries for a layer-path pass over <paramref name="seqs"/>: one a sequence, at the
    /// first row it has in the pass (a batch step: row i is sequence i; a shared pass: the segments in order).</summary>
    private (IntPtr Position, int From, int First)[] SteerEntries(GpuSequence[] seqs, int rows)
    {
        var entries = new (IntPtr, int, int)[seqs.Length];
        bool segmented = Segmented;
        for (int s = 0, first = 0; s < seqs.Length; s++)
        {
            entries[s] = (seqs[s].Pos, seqs[s].ResponseStart, first);
            first += segmented ? SegRows(s, rows) : 1;
        }
        return entries;
    }

    /// <summary>Writes the response table when it differs from the one on the device (outside any capture: a pass that
    /// records a graph has it written first, and finds it unchanged).</summary>
    private void PrepareSteerTable((IntPtr Position, int From, int First)[] entries)
    {
        if (_steerTable == IntPtr.Zero)
        {
            return;
        }
        if (entries.Length > MaxBatch)
        {
            throw new InvalidOperationException($"steering over {entries.Length} sequences in a pass (at most {MaxBatch})");
        }
        var host = new long[entries.Length * 2];
        for (int e = 0; e < entries.Length; e++)
        {
            host[2 * e] = entries[e].Position;
            host[2 * e + 1] = (uint)entries[e].From | ((long)entries[e].First << 32);
        }
        if (host.AsSpan().SequenceEqual(_steerTableHost))
        {
            return;
        }
        if (_steerCapturing)
        {
            throw new InvalidOperationException("the steering table changed inside a captured pass");
        }
        Upload(_steerTable, host);
        _steerTableHost = host;
        _steerEntries = entries.Length;
    }

    /// <summary>Before a layer-path pass over <paramref name="seqs"/> (a step about to be captured or replayed, or any
    /// pass run directly).</summary>
    private void PrepareSteer(GpuSequence[] seqs, int rows)
    {
        if (_steering is not null && _steerTable != IntPtr.Zero)
        {
            PrepareSteerTable(SteerEntries(seqs, rows));
        }
    }

    /// <summary>Before a visit-path pass: the one sequence, its position read where the pass's tokens are.</summary>
    private void PrepareDepthSteer(GpuSequence seq)
    {
        if (_steering is not null && _steerTable != IntPtr.Zero)
        {
            var vd = _visits!;
            PrepareSteerTable([(At(vd.W.Tokens, vd.W.Rows), seq.ResponseStart, 0)]);
        }
    }

    /// <summary>The ops of <paramref name="tap"/> over the pass's <paramref name="rows"/> rows at <paramref name="x"/>.</summary>
    private void SteerResidual(int tap, IntPtr x, int rows)
    {
        if (_steering is null || tap >= _steerOps.Length)
        {
            return;
        }
        foreach (var op in _steerOps[tap])
        {
            bool table = op.ResponseOnly;
            Check(Native.amqe_steer_rows(_engine, x, _visits is null ? _resWidth : _hidden, rows, _hidden, op.Vector, op.Mode, op.Lo, op.Hi,
                table ? _steerTable : IntPtr.Zero, table ? _steerEntries : 0), "steer");
        }
    }
}
