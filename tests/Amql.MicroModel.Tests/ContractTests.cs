using Amql.MicroModel;
using Amql.MicroModel.Runtimes;

namespace Amql.MicroModel.Tests;

// Ported from Ariadne.Onnx.Tests (MicroModelHandleTests, FeatureSchemaHashTests,
// BoundedObservationBufferTests, MicroModelPlacementPolicyTests), NUnit → xunit.

public class MicroModelHandleTests
{
    [Fact]
    public void Available_WithModel_IsResolved_WithNoneReason()
    {
        var model = new StubModel();
        var handle = MicroModelHandle.Available(model);
        Assert.True(handle.IsResolved);
        Assert.Equal(UnavailableReason.None, handle.Reason);
        Assert.Same(model, handle.Model);
        Assert.NotEqual(DateTime.MinValue, handle.CreatedAtUtc);
    }

    [Fact]
    public void Available_WithNullModel_Throws() =>
        Assert.Throws<ArgumentNullException>(() => MicroModelHandle.Available(null!));

    [Theory]
    [InlineData(UnavailableReason.SchemaMismatch)]
    [InlineData(UnavailableReason.ArtifactNotFound)]
    [InlineData(UnavailableReason.ArtifactChecksumFail)]
    [InlineData(UnavailableReason.RuntimeUnavailable)]
    [InlineData(UnavailableReason.LoaderError)]
    [InlineData(UnavailableReason.PlacementImpossible)]
    [InlineData(UnavailableReason.Stale)]
    public void Unavailable_PreservesReason(UnavailableReason reason)
    {
        var handle = MicroModelHandle.Unavailable(reason);
        Assert.False(handle.IsResolved);
        Assert.Null(handle.Model);
        Assert.Equal(reason, handle.Reason);
    }

    [Fact]
    public void Unavailable_WithNone_Throws()
    {
        var ex = Assert.Throws<ArgumentOutOfRangeException>(() => MicroModelHandle.Unavailable(UnavailableReason.None));
        Assert.Equal("reason", ex.ParamName);
        Assert.Contains("not unavailable", ex.Message);
    }

    internal sealed class StubModel : IMicroModel
    {
        public MicroModelDescriptor Descriptor { get; } = Descriptors.Gate("test.model");
        public MicroModelPrediction Predict(ReadOnlySpan<float> features) => new(0.5f, null, false, 0.5f, 0);
    }
}

public class FeatureSchemaHashTests
{
    [Fact]
    public void Compute_IsDeterministic()
    {
        var schema = new FeatureSchema("passobservation.v3", "pass_index", "tool_onehot", "elapsed_ms");
        Assert.Equal(FeatureSchemaHash.Compute(schema), FeatureSchemaHash.Compute(schema));
    }

    [Fact]
    public void Compute_DiffersAcrossSchemaId_Names_AndOrder()
    {
        string baseline = FeatureSchemaHash.Compute(new FeatureSchema("s.v1", "a", "b", "c"));
        Assert.NotEqual(baseline, FeatureSchemaHash.Compute(new FeatureSchema("s.v2", "a", "b", "c")));
        Assert.NotEqual(baseline, FeatureSchemaHash.Compute(new FeatureSchema("s.v1", "a", "b", "d")));
        Assert.NotEqual(baseline, FeatureSchemaHash.Compute(new FeatureSchema("s.v1", "c", "b", "a")));
    }

    [Fact]
    public void Compute_IsLowercaseHexOfDeclaredLength()
    {
        string hash = FeatureSchemaHash.Compute(new FeatureSchema("s.v1", "a"));
        Assert.Equal(FeatureSchemaHash.HexLength, hash.Length);
        Assert.Matches("^[0-9a-f]+$", hash);
    }

    [Fact]
    public void Compute_MatchesAriadnesValue()
    {
        // The same algorithm as Ariadne.MicroModel: a schema hashed there matches here.
        // sha256("s.v1\u001f1\u001fa\u001f")[0..8] as hex.
        var bytes = System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes("s.v1\u001f1\u001fa\u001f"));
        Assert.Equal(Convert.ToHexString(bytes, 0, 8).ToLowerInvariant(), FeatureSchemaHash.Compute(new FeatureSchema("s.v1", "a")));
    }

    [Fact]
    public void FeatureSchema_Constructor_EnforcesShape()
    {
        Assert.Throws<ArgumentException>(() => new FeatureSchema("s", 3, ["a", "b"]));
        Assert.Throws<ArgumentException>(() => new FeatureSchema("s", "a", ""));
        Assert.Throws<ArgumentException>(() => new FeatureSchema("", "a"));
    }

    [Fact]
    public void FeatureSchema_ParamsConstructor_DerivesDimension()
    {
        var schema = new FeatureSchema("s", "a", "b", "c");
        Assert.Equal(3, schema.InputDimension);
        Assert.Equal(["a", "b", "c"], schema.FeatureNames);
    }

    [Fact]
    public void Matches_IsOrdinal_AndRefusesNull()
    {
        Assert.True(FeatureSchemaHash.Matches("abc123", "abc123"));
        Assert.False(FeatureSchemaHash.Matches("abc123", "ABC123"));
        Assert.False(FeatureSchemaHash.Matches("abc123", null));
    }
}

public class BoundedObservationBufferTests
{
    private static MicroModelObservation Obs(long id) => new() { ModelKey = "test.model", Version = 1, ObservationId = id };

    [Fact]
    public void UnderCapacity_KeepsEverything_InFifoOrder()
    {
        var buffer = new BoundedObservationBuffer(4);
        buffer.Add(Obs(1));
        buffer.Add(Obs(2));
        buffer.Add(Obs(3));
        var sink = new List<MicroModelObservation>();
        Assert.Equal(3, buffer.Count);
        Assert.Equal(3, buffer.Drain(sink));
        Assert.Equal([1L, 2, 3], sink.Select(o => o.ObservationId));
        Assert.Equal(0, buffer.Count);
    }

    [Fact]
    public void Overflow_DropsOldest_AndCountsDrops()
    {
        var buffer = new BoundedObservationBuffer(2);
        for (int i = 1; i <= 4; i++)
        {
            buffer.Add(Obs(i));
        }
        var sink = new List<MicroModelObservation>();
        buffer.Drain(sink);
        Assert.Equal([3L, 4], sink.Select(o => o.ObservationId));
        Assert.Equal(4, buffer.TotalAdded);
        Assert.Equal(2, buffer.TotalDropped);
    }

    [Fact]
    public void Constructor_ZeroOrNegativeCapacity_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new BoundedObservationBuffer(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new BoundedObservationBuffer(-1));
    }

    [Fact]
    public void Add_Null_Throws() => Assert.Throws<ArgumentNullException>(() => new BoundedObservationBuffer(2).Add(null!));

    [Fact]
    public void ConcurrentAdds_NeverLoseNorDuplicate_BeyondCapacity()
    {
        var buffer = new BoundedObservationBuffer(500);
        Parallel.For(0, 1000, i => buffer.Add(Obs(i)));
        var sink = new List<MicroModelObservation>();
        buffer.Drain(sink);
        Assert.Equal(500, sink.Count);
        Assert.Equal(500, sink.Select(o => o.ObservationId).Distinct().Count());
    }
}

public class MicroModelPlacementPolicyTests
{
    private static PlacementContext Base() => new(
        Budget: new(50, false),
        FeaturesAreProcessLocalOnly: false,
        NetworkRoundTripP95Ms: 20,
        ServerPredictP95Ms: 10,
        LocalArtifactPresent: false,
        LocalSchemaMatched: false,
        LocalModelFresh: false,
        LocalRuntimeAvailable: false,
        ServerReachable: true);

    private static PlacementContext LocalUsable() => Base() with
    {
        LocalArtifactPresent = true,
        LocalSchemaMatched = true,
        LocalModelFresh = true,
        LocalRuntimeAvailable = true,
    };

    [Fact]
    public void Rule1_ProcessLocal_LocalUsable_IsLocal()
    {
        var r = MicroModelPlacementPolicy.Decide(LocalUsable() with { FeaturesAreProcessLocalOnly = true });
        Assert.Equal(PlacementDecision.Local, r.Decision);
        Assert.Equal(UnavailableReason.None, r.Reason);
    }

    [Fact]
    public void Rule1_ProcessLocal_LocalUnusable_IsPlacementImpossible_NotServer()
    {
        var r = MicroModelPlacementPolicy.Decide(Base() with { FeaturesAreProcessLocalOnly = true, ServerReachable = true });
        Assert.Equal(PlacementDecision.Unavailable, r.Decision);
        Assert.Equal(UnavailableReason.PlacementImpossible, r.Reason);
    }

    [Fact]
    public void Rule2_BudgetTight_LocalUsable_IsLocal() =>
        Assert.Equal(PlacementDecision.Local, MicroModelPlacementPolicy.Decide(LocalUsable() with { Budget = new(16, true) }).Decision);

    [Fact]
    public void Rule2_BudgetTight_LocalUnusable_IsPlacementImpossible_NotServer()
    {
        var r = MicroModelPlacementPolicy.Decide(Base() with { Budget = new(16, true), ServerReachable = true });
        Assert.Equal(PlacementDecision.Unavailable, r.Decision);
        Assert.Equal(UnavailableReason.PlacementImpossible, r.Reason);
    }

    [Fact]
    public void Rule3_LocalUsable_BudgetOk_IsLocal() =>
        Assert.Equal(PlacementDecision.Local, MicroModelPlacementPolicy.Decide(LocalUsable()).Decision);

    [Fact]
    public void Rule4_LocalUnusable_ServerReachable_IsServer() =>
        Assert.Equal(PlacementDecision.Server, MicroModelPlacementPolicy.Decide(Base()).Decision);

    [Fact]
    public void Fallback_ServerDown_FreshLocalCopy_IsLocal()
    {
        var ctx = Base() with { ServerReachable = false, LocalArtifactPresent = true, LocalSchemaMatched = true, LocalModelFresh = true };
        Assert.Equal(PlacementDecision.Local, MicroModelPlacementPolicy.Decide(ctx).Decision);
    }

    [Fact]
    public void Fallback_ServerDown_NoLocal_IsUnavailable()
    {
        var r = MicroModelPlacementPolicy.Decide(Base() with { ServerReachable = false });
        Assert.Equal(PlacementDecision.Unavailable, r.Decision);
        Assert.Equal(UnavailableReason.RuntimeUnavailable, r.Reason);
    }

    [Fact]
    public void HardDeadline_RoomyBudget_LocalUnusable_IsPlacementImpossible_NotServer()
    {
        // the budget covers the server's p95, but a hard deadline is never served remotely
        var r = MicroModelPlacementPolicy.Decide(Base() with { Budget = new(500, true), ServerReachable = true });
        Assert.Equal(PlacementDecision.Unavailable, r.Decision);
        Assert.Equal(UnavailableReason.PlacementImpossible, r.Reason);
        Assert.Equal(PlacementDecision.Local, MicroModelPlacementPolicy.Decide(LocalUsable() with { Budget = new(500, true) }).Decision);
        Assert.Equal(PlacementDecision.Server, MicroModelPlacementPolicy.Decide(Base() with { Budget = new(500, false) }).Decision);
    }

    [Fact]
    public void Rule1_FiresBeforeRule2()
    {
        var r = MicroModelPlacementPolicy.Decide(Base() with { FeaturesAreProcessLocalOnly = true, Budget = new(1, true) });
        Assert.Equal(UnavailableReason.PlacementImpossible, r.Reason);
    }
}

internal static class Descriptors
{
    public static MicroModelDescriptor Gate(string key, int version = 1, string schemaHash = "abc123", string? sha = null,
        int maxStalenessHours = 168, MicroModelRuntime runtime = MicroModelRuntime.AdaptiveMlp, int input = 4) => new(
        ModelKey: key,
        Version: version,
        Runtime: runtime,
        FeatureSchemaId: "passobservation.v3",
        FeatureSchemaHash: schemaHash,
        InputDimension: input,
        OutputDimension: 1,
        OutputKind: MicroModelOutputKind.BinaryGate,
        ArtifactUri: sha is null ? null : $"artifact://test/{sha}",
        ArtifactSha256: sha,
        ArtifactBytes: 10,
        MaxStalenessHours: maxStalenessHours,
        DecisionThreshold: 0.5);
}
