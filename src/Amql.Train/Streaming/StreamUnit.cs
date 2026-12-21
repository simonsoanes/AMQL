using Amql.Cluster.Memory;

namespace Amql.Train;

/// <summary>A part of a streamed weight: the weight the optimiser updates (a native NVFP4 weight's codes), what the
/// forward pass reads of an NVFP4 master (derived), its block scales, its gradient and its optimiser state (a native
/// weight's moments in their packed form, and its rounding residual).</summary>
public enum StreamPart : byte
{
    Weight,
    Value,
    Scales,
    Grad,
    M,
    V,
    RowV,
    RowW,
    Residual,
}

/// <summary>
/// One trainable unit of a streamed model: the weights the model touches together (the embedding, one layer's dense
/// weights, one routed expert of a layer, the final norm, the head), with their gradients and optimiser state. A
/// unit moves between the tiers as a set of parts (<see cref="StreamSlot"/>), each on its own.
/// </summary>
public sealed class StreamUnit
{
    internal StreamUnit(int index, string name, int layers)
    {
        Index = index;
        Name = name;
        (Layer, Expert) = Parse(name, layers);
    }

    public int Index { get; }
    public string Name { get; }

    /// <summary>The layer the unit belongs to: −1 for the embedding, the layer count for the final norm and the head
    /// (and anything else read outside the layers).</summary>
    public int Layer { get; }

    /// <summary>The routed expert, or −1 for a unit that is not one.</summary>
    public int Expert { get; }

    public List<Parameter> Parameters { get; } = new();
    internal List<StreamSlot> Slots { get; } = new();

    public bool Trainable => Parameters.Any(p => p.Trainable);

    /// <summary>Bytes of one part across the unit's weights.</summary>
    public long Bytes(StreamPart part) => Slots.Where(s => s.Part == part).Sum(s => s.Bytes);

    /// <summary>Bytes of every part the unit keeps between steps (weights, state; not gradients or derived values).</summary>
    public long PersistentBytes => Slots.Where(s => StreamSlot.Persistent(s.Part)).Sum(s => s.Bytes);

    // ── per-step tracking (ParameterStream.Steps.cs) ─────────────────────
    internal int MinLayer = int.MaxValue;
    internal bool OuterUse;
    internal bool Touched;
    internal bool Finalized;
    internal bool Stepped;

    /// <summary>The last step whose update this unit has had (lagging units are caught up before they are read).</summary>
    internal int SteppedThrough;

    private static (int Layer, int Expert) Parse(string name, int layers)
    {
        if (name == TrainableModel.EmbedUnit) return (-1, -1);
        if (name.StartsWith('L'))
        {
            int dot = name.IndexOf(".E", StringComparison.Ordinal);
            int layer = int.Parse(dot < 0 ? name[1..] : name[1..dot], System.Globalization.CultureInfo.InvariantCulture);
            int expert = dot < 0 ? -1 : int.Parse(name[(dot + 2)..], System.Globalization.CultureInfo.InvariantCulture);
            return (layer, expert);
        }
        return (layers, -1);
    }

    public override string ToString() => Name;
}

/// <summary>Where a part's current contents can be had from without a stored copy.</summary>
internal enum SlotOrigin : byte
{
    /// <summary>Only from a copy (device, host or disk).</summary>
    None,

    /// <summary>All zeros (a gradient at the start of a step, optimiser state never stepped).</summary>
    Zero,

    /// <summary>The container (a weight never changed, an NVFP4 weight's block scales).</summary>
    Source,

    /// <summary>Computed from other parts (an NVFP4 weight's rounded value).</summary>
    Derived,
}

/// <summary>
/// One part of one weight in the stream: its tensor (a shell the stream gives storage when the part is on the
/// device), and the copies of its contents in the lower tiers. <see cref="Version"/> counts the changes made to it
/// on the device; a copy is good when it was taken at the current version.
/// </summary>
internal sealed class StreamSlot
{
    public required int Id { get; init; }
    public required StreamUnit Unit { get; init; }
    public required Parameter P { get; init; }
    public required StreamPart Part { get; init; }
    public required Tensor Shell { get; init; }

    public long Bytes => Shell.Length * 4;

    public int Version;
    public SlotOrigin Origin;
    public int OriginVersion;

    /// <summary>A host copy (pinned for a GPU), taken at <see cref="HostVersion"/>.</summary>
    public NativeBuffer? Host;
    public int HostVersion;

    /// <summary>The disk file holding a copy taken at <see cref="DiskVersion"/> (relative to the store directory).</summary>
    public string? DiskFile;
    public int DiskVersion = -1;
    public ulong DiskChecksum;

    /// <summary>A read into host RAM in flight (prefetch).</summary>
    public Task? Pending;

    /// <summary>Derived: the weight version it was computed from.</summary>
    public int DerivedFrom = -1;

    public int Pins;
    public long Clock;

    public bool Resident => Shell.Host is not null || Shell.Device != IntPtr.Zero;
    public bool HostValid => Host is not null && HostVersion == Version;
    public bool DiskValid => DiskFile is not null && DiskVersion == Version;
    public bool OriginValid => Origin is SlotOrigin.Zero or SlotOrigin.Source && OriginVersion == Version;

    /// <summary>Whether the contents can be had from somewhere other than the device.</summary>
    public bool Below => HostValid || DiskValid || OriginValid;

    /// <summary>The parts a checkpoint keeps (gradients are zero between steps; derived values are recomputed;
    /// block scales are the container's).</summary>
    public static bool Persistent(StreamPart part) =>
        part is StreamPart.Weight or StreamPart.M or StreamPart.V or StreamPart.RowV or StreamPart.RowW or StreamPart.Residual;

    public override string ToString() => $"{P.Key}:{Part}";
}

/// <summary>The slots of one weight.</summary>
internal sealed class StreamParam
{
    public required Parameter P { get; init; }
    public required StreamUnit Unit { get; init; }
    public required StreamSlot W { get; init; }
    public StreamSlot? Value { get; init; }
    public StreamSlot? Scales { get; init; }
    public StreamSlot? G { get; init; }
    public StreamSlot? M { get; set; }
    public StreamSlot? V { get; set; }
    public StreamSlot? RowV { get; set; }
    public StreamSlot? RowW { get; set; }

    /// <summary>Native NVFP4: the residual the rounding left (with <c>--nvfp4-residual</c>).</summary>
    public StreamSlot? Residual { get; set; }

    /// <summary>Native NVFP4: the weight's one unit, whose codes, scales, residual, gradient and moments the slots hold.
    /// Stepped only when a backward reached it (<see cref="Nvfp4Unit.Reached"/>), as resident; never caught up.</summary>
    public Nvfp4Unit? Native { get; init; }

    /// <summary>The weight's position among the trained weights (the order of the gradient norm's sum); −1 if frozen.</summary>
    public int TrainIndex { get; init; } = -1;

    /// <summary>Rowan steps it as a matrix weight (<see cref="Rowan.IsMatrix"/>).</summary>
    public bool RowanMatrix { get; set; }

    /// <summary>Rowan: the row norms have been made (from the weight before its first step) or restored.</summary>
    public bool RowWReady { get; set; }

    /// <summary>NVFP4-aware: the master's version that was last clamped to its blocks' range (by a rounding).</summary>
    public int ClampedVersion { get; set; } = -1;

    public IEnumerable<StreamSlot> ForwardSlots()
    {
        yield return W;
        if (Scales is not null) yield return Scales;
    }

    public IEnumerable<StreamSlot> StateSlots()
    {
        if (M is not null) yield return M;
        if (V is not null) yield return V;
        if (RowV is not null) yield return RowV;
        if (RowW is not null) yield return RowW;
        if (Residual is not null) yield return Residual;
    }
}

/// <summary>Bytes moved between the tiers, counted from when it was last reset (a step).</summary>
public sealed class StreamTraffic
{
    public long SourceRead;
    public long DiskRead;
    public long DiskWrite;
    public long HostToDevice;
    public long DeviceToHost;
    public long NetReceived;
    public long NetSent;
    public long Prefetched;
    public long CatchUpSteps;
    public long DevicePeak;
    public long HostPeak;
    public long DiskPeak;

    public StreamTraffic Clone() => (StreamTraffic)MemberwiseClone();
}
