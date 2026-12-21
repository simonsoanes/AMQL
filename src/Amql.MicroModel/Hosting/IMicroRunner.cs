using Amql.MicroModel.Engine;

namespace Amql.MicroModel.Hosting;

/// <summary>
/// Runs micromodels by key, wherever they live: in this process (<see cref="LocalMicroRunner"/>, the same
/// library a server uses) or on a server over the binary stream (Amql.MicroModel.Client's
/// MicroStreamClient). Code written against this runs unchanged in either placement.
/// </summary>
public interface IMicroRunner : IAsyncDisposable
{
    /// <summary>Binds a model for use (live: -1, promoted: 0, or a version), checking the caller's feature schema hash (required).</summary>
    ValueTask<MicroChannel> BindAsync(string key, string schemaHash, int version = MicroWire.Live, CancellationToken ct = default);

    /// <summary>Writes <paramref name="rows"/> predictions into <paramref name="outputs"/>.</summary>
    ValueTask PredictAsync(MicroChannel channel, ReadOnlyMemory<float> features, int rows, Memory<float> outputs, CancellationToken ct = default);

    /// <summary>Sends observations to a live model (fire and forget on a stream).</summary>
    ValueTask ObserveAsync(MicroChannel channel, ReadOnlyMemory<float> features, ReadOnlyMemory<float> targets, int rows,
        ReadOnlyMemory<float> weightsOrRewards = default, bool rewards = false, CancellationToken ct = default);
}

/// <summary>A bound model: its channel number and shape.</summary>
public sealed record MicroChannel(ushort Id, string Key, int Version, int Inputs, int Outputs, bool Live, bool Gpu);

/// <summary>Micromodels in this process, through a <see cref="MicroModelHost"/>.</summary>
public sealed class LocalMicroRunner(MicroModelHost host) : IMicroRunner
{
    private readonly Dictionary<ushort, MicroBinding> _bindings = [];
    private int _next;

    public ValueTask<MicroChannel> BindAsync(string key, string schemaHash, int version = MicroWire.Live, CancellationToken ct = default)
    {
        var b = host.Bind(key, schemaHash, version);
        var id = (ushort)Interlocked.Increment(ref _next);
        lock (_bindings)
        {
            _bindings[id] = b;
        }
        return ValueTask.FromResult(new MicroChannel(id, key, b.Version, b.Inputs, b.Outputs, b.Live, b.Slot.Device == Engine.MicroDevice.Gpu));
    }

    private MicroBinding Of(MicroChannel c)
    {
        lock (_bindings)
        {
            return _bindings.TryGetValue(c.Id, out var b) ? b : throw new InvalidOperationException($"channel {c.Id} is not bound here");
        }
    }

    public async ValueTask PredictAsync(MicroChannel channel, ReadOnlyMemory<float> features, int rows, Memory<float> outputs, CancellationToken ct = default)
    {
        var tick = new MicroTick();
        tick.Predict(Of(channel).Slot, features, rows, outputs);
        await host.RunAsync(tick);
    }

    public async ValueTask ObserveAsync(MicroChannel channel, ReadOnlyMemory<float> features, ReadOnlyMemory<float> targets, int rows,
        ReadOnlyMemory<float> weightsOrRewards = default, bool rewards = false, CancellationToken ct = default)
    {
        var tick = new MicroTick();
        tick.Observe(Of(channel).Slot, features, targets, rows, weightsOrRewards, rewards);
        await host.RunAsync(tick);
    }

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}
