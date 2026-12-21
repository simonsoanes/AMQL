namespace Amql.Train;

/// <summary>One unit's line of a stream plan: its sizes and where it is expected to live between uses.</summary>
public sealed record StreamPlanRow(string Name, int Parameters, long WeightBytes, long StateBytes, long GradBytes, string Tier);

/// <summary>
/// What a stream will hold and move (train --stream-plan): sizes from the shapes alone (nothing read), and a per-step
/// estimate of the bytes crossing each tier. The estimate takes every unit as used every step (an upper bound for a
/// model with routed experts, where only the chosen ones move), and the log's "stream" lines give the measured bytes.
/// </summary>
public sealed record StreamPlan(
    int Units, int Layers, int Experts, long WeightBytes, long StateBytes, long GradBytes, long LargestWorkingSet,
    string DeviceTier, long HostToDevicePerStep, long DeviceToHostPerStep, long DiskReadPerStep, long DiskWritePerStep,
    IReadOnlyList<StreamPlanRow> Rows);

public sealed partial class ParameterStream
{
    private static long Weights(StreamUnit u) => u.Bytes(StreamPart.Weight) + u.Bytes(StreamPart.Scales) + u.Bytes(StreamPart.Value);

    private static long State(StreamUnit u) =>
        u.Bytes(StreamPart.M) + u.Bytes(StreamPart.V) + u.Bytes(StreamPart.RowV) + u.Bytes(StreamPart.RowW) + u.Bytes(StreamPart.Residual);

    public StreamPlan Plan()
    {
        long weights = Units.Sum(Weights), state = Units.Sum(State), grads = Units.Sum(u => u.Bytes(StreamPart.Grad));
        long total = weights + state + grads;
        // A layer computing holds its dense unit and (at most) all of its experts, weights and gradients.
        long largest = Units.GroupBy(u => u.Layer).Max(g => g.Sum(u => Weights(u) + u.Bytes(StreamPart.Grad)));
        long overflow = Math.Max(0, total - _o.DeviceBytes);
        long h2d = 0, d2h = 0, diskRead = 0, diskWrite = 0;
        if (overflow > 0)
        {
            // Not all resident: each micro-batch reads the weights for its forward pass and again for its backward,
            // with the gradients (from the second micro-batch on, the sums so far), which go back down; the step
            // reads the state and sends the new weights and state down.
            int micros = Math.Max(1, _t.Accumulate);
            double fraction = Math.Min(1.0, overflow / (double)total);
            h2d = (long)((micros * 2.0 * weights + (micros - 1) * (double)grads + state) * fraction);
            d2h = (long)(((micros - 1) * (double)grads + weights + state) * fraction);
            long belowHost = Math.Max(0, overflow - _o.HostBytes);
            if (belowHost > 0)
            {
                double onDisk = belowHost / (double)overflow;
                diskRead = (long)(h2d * onDisk);
                diskWrite = (long)(d2h * onDisk);
            }
        }
        string deviceTier = overflow == 0 ? "everything" : $"about {Math.Max(0, 1 - overflow / (double)total):P0} of it";
        var rows = new List<StreamPlanRow>();
        long deviceLeft = _o.DeviceBytes, hostLeft = _o.HostBytes;
        // Placement as the walk leaves it at the start of a step: the units used first are the ones on the device.
        foreach (var u in Units.OrderBy(u => u.Layer).ThenBy(u => u.Expert))
        {
            long bytes = Weights(u) + State(u);
            string tier;
            if (bytes <= deviceLeft)
            {
                tier = "device";
                deviceLeft -= bytes;
            }
            else if (bytes <= hostLeft)
            {
                tier = "host";
                hostLeft -= bytes;
            }
            else
            {
                tier = u.Trainable ? "disk" : "container";
            }
            rows.Add(new StreamPlanRow(u.Name, u.Parameters.Count, Weights(u), State(u), u.Bytes(StreamPart.Grad), tier));
        }
        return new StreamPlan(Units.Count, _layers, Units.Count(u => u.Expert >= 0), weights, state, grads, largest, deviceTier,
            h2d, d2h, diskRead, diskWrite, rows);
    }
}
