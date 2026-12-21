using Amql.MicroModel.Engine;

namespace Amql.MicroModel.Hosting;

/// <summary>
/// One connection's side of the binary data plane (<see cref="MicroWire"/>), independent of the
/// transport: give it each received frame, send the reply it writes (when it says there is one).
/// Predictions and observations from a frame run as one piece of work, combined with other
/// connections' by <see cref="MicroModelHost.RunAsync"/>. Payloads are read in place from the frame's
/// buffer, which must not change until <see cref="HandleAsync"/> completes.
/// <para>A connection that is not allowed to change models (<paramref name="mayLearn"/> false: no management
/// rights) may bind frozen versions only: binding the live model (whose observations train it) is refused.</para>
/// </summary>
public sealed class MicroStreamSession(IMicroModelCatalog catalog, bool mayLearn = true)
{
    private readonly MicroModelHost host = catalog.Host;
    private readonly Dictionary<ushort, MicroBinding> _channels = [];
    private readonly List<MicroSection> _sections = [];
    private readonly MicroTick _tick = new();
    private readonly List<(int Section, MicroBinding Binding, int At, int Count)> _predictions = [];
    private float[] _out = new float[1024];

    /// <summary>Channels bound now.</summary>
    public int Channels => _channels.Count;

    /// <summary>Handles a frame; returns whether <paramref name="reply"/> holds a frame to send.</summary>
    public async ValueTask<bool> HandleAsync(FloatBuffer frame, int length, MicroFrameWriter reply)
    {
        var bytes = frame.Bytes[..length];
        if (!MicroFrameReader.TryParse(bytes, out ulong seq, out byte flags, _sections, out string? bad))
        {
            reply.Begin(seq);
            reply.Error(0, (uint)MicroWireError.BadFrame, bad!);
            return true;
        }
        _tick.Clear();
        _predictions.Clear();
        long outFloats = 0;
        // the reply's own bytes beside its predictions: its header and a section header per section
        long replyBytes = 16 + 12L * _sections.Count;
        var errors = new List<(ushort Channel, uint Code, string Message)>();
        var bound = new List<(ushort Channel, MicroBinding Binding)>();
        var floats = frame.Floats;

        for (int i = 0; i < _sections.Count; i++)
        {
            var s = _sections[i];
            switch (s.Kind)
            {
                case MicroWire.Bind:
                    try
                    {
                        var (version, key, hash) = MicroFrameReader.ReadBind(frame.Bytes[..length], s);
                        if (version == MicroWire.Live && !mayLearn)
                        {
                            throw new MicroModelException(403, "management_required",
                                "the live model learns from what it is sent: binding it needs the server's API key (frozen versions do not)");
                        }
                        await catalog.EnsureOpenAsync(key, CancellationToken.None);
                        var b = host.Bind(key, hash, version);
                        _channels[s.Channel] = b;
                        bound.Add((s.Channel, b));
                    }
                    catch (MicroModelException e)
                    {
                        _channels.Remove(s.Channel);
                        errors.Add((s.Channel, CodeOf(e), e.Message));
                    }
                    catch (InvalidDataException e)
                    {
                        errors.Add((s.Channel, (uint)MicroWireError.BadFrame, e.Message));
                    }
                    break;
                case MicroWire.Unbind:
                    _channels.Remove(s.Channel);
                    break;
                case MicroWire.Predict:
                {
                    if (!Channel(s, errors, out var b))
                    {
                        break;
                    }
                    if ((long)s.Rows * b.Inputs * 4 != s.PayloadBytes)
                    {
                        errors.Add((s.Channel, (uint)MicroWireError.Shape, $"PREDICT of {s.Rows} rows needs {s.Rows}×{b.Inputs} floats"));
                        break;
                    }
                    long count = (long)s.Rows * b.Outputs;
                    if (replyBytes + 4 * (outFloats + count) > MicroWire.MaxFrameBytes)
                    {
                        errors.Add((s.Channel, (uint)MicroWireError.Shape,
                            $"the predictions of this frame would not fit a reply ({MicroWire.MaxFrameBytes >> 20} MB): ask for fewer rows at once"));
                        break;
                    }
                    // the binding as it is now: a later BIND of the channel in this frame does not change this section's model
                    _predictions.Add((i, b, (int)outFloats, (int)count));
                    outFloats += count;
                    break;
                }
                case MicroWire.Observe:
                {
                    if (!Channel(s, errors, out var b))
                    {
                        break;
                    }
                    if (!b.Live)
                    {
                        errors.Add((s.Channel, (uint)MicroWireError.NotLive, "observations go to the live model (bind version -1)"));
                        break;
                    }
                    bool extra = (s.Flags & (MicroWire.ObserveWeights | MicroWire.ObserveRewards)) != 0;
                    long want = (long)s.Rows * (b.Inputs + b.Outputs + (extra ? 1 : 0)) * 4;
                    if (want != s.PayloadBytes || (s.Flags & 3) == 3)
                    {
                        errors.Add((s.Channel, (uint)MicroWireError.Shape, $"OBSERVE of {s.Rows} rows needs {want / 4} floats"));
                        break;
                    }
                    int at = s.PayloadFloat;
                    int xs = s.Rows * b.Inputs, ts = s.Rows * b.Outputs;
                    if (MicroTick.Refusal(floats.AsSpan(at, xs), floats.AsSpan(at + xs, ts), extra ? floats.AsSpan(at + xs + ts, s.Rows) : default,
                            (s.Flags & MicroWire.ObserveRewards) != 0) is { } refusal)
                    {
                        errors.Add((s.Channel, (uint)MicroWireError.Shape, refusal));
                        break;
                    }
                    _tick.Observe(b.Slot, new ReadOnlyMemory<float>(floats, at, xs), new ReadOnlyMemory<float>(floats, at + xs, ts), s.Rows,
                        extra ? new ReadOnlyMemory<float>(floats, at + xs + ts, s.Rows) : default,
                        rewards: (s.Flags & MicroWire.ObserveRewards) != 0);
                    break;
                }
                default:
                    errors.Add((s.Channel, (uint)MicroWireError.BadFrame, $"unknown section kind {s.Kind}"));
                    break;
            }
        }

        if (_out.Length < outFloats)
        {
            _out = new float[Math.Max((int)outFloats, _out.Length * 2)];
        }
        foreach (var (i, b, at, count) in _predictions)
        {
            var s = _sections[i];
            _tick.Predict(b.Slot, new ReadOnlyMemory<float>(floats, s.PayloadFloat, s.Rows * b.Inputs), s.Rows, new Memory<float>(_out, at, count));
        }
        bool failed = false;
        if (!_tick.IsEmpty)
        {
            try
            {
                await host.RunAsync(_tick);
            }
            catch (ArgumentException e)
            {
                failed = true;   // the frame's work did not fit a tick: nothing of it ran
                errors.Add((0, (uint)MicroWireError.Shape, e.Message));
            }
            catch (MicroModelException e)
            {
                failed = true;
                errors.Add((0, (uint)MicroWireError.Internal, e.Message));
            }
            catch (InvalidOperationException e)
            {
                failed = true;
                errors.Add((0, e.Message.Contains("removed", StringComparison.Ordinal) ? (uint)UnavailableReason.Stale : (uint)MicroWireError.Internal, e.Message));
            }
        }

        if (bound.Count == 0 && _predictions.Count == 0 && errors.Count == 0 && (flags & MicroWire.FrameAck) == 0)
        {
            return false;
        }
        reply.Begin(seq);
        foreach (var (ch, b) in bound)
        {
            reply.Bound(ch, b.Version, b.Inputs, b.Outputs, (b.Live ? MicroWire.BoundLive : 0) | (b.Slot.Device == Engine.MicroDevice.Gpu ? MicroWire.BoundGpu : 0));
        }
        if (!failed)
        {
            foreach (var (i, _, at, count) in _predictions)
            {
                var s = _sections[i];
                int p = reply.Section(MicroWire.Prediction, 0, s.Channel, s.Rows, 4 * count);
                _out.AsSpan(at, count).CopyTo(reply.Floats(p, count));
            }
        }
        foreach (var (ch, code, msg) in errors)
        {
            reply.Error(ch, code, msg);
        }
        return true;
    }

    private bool Channel(MicroSection s, List<(ushort, uint, string)> errors, out MicroBinding b)
    {
        if (!_channels.TryGetValue(s.Channel, out b!))
        {
            errors.Add((s.Channel, (uint)MicroWireError.UnknownChannel, $"channel {s.Channel} is not bound"));
            return false;
        }
        if (b.Slot.Removed)
        {
            _channels.Remove(s.Channel);
            errors.Add((s.Channel, (uint)UnavailableReason.Stale, $"'{b.Key}' was deleted"));
            return false;
        }
        return true;
    }

    private static uint CodeOf(MicroModelException e) => e.Code switch
    {
        "schema_mismatch" => (uint)UnavailableReason.SchemaMismatch,
        "version_not_found" or "no_promoted_version" => (uint)UnavailableReason.ArtifactNotFound,
        "artifact_checksum_fail" => (uint)UnavailableReason.ArtifactChecksumFail,
        "placement_impossible" => (uint)UnavailableReason.PlacementImpossible,
        "management_required" or "schema_hash_required" => (uint)MicroWireError.BadFrame,
        "micromodel_not_found" => (uint)MicroWireError.UnknownModel,
        _ => (uint)UnavailableReason.LoaderError,
    };
}
