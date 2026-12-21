namespace Amql.MicroModel;

// Ported from Ariadne.MicroModel (Claude-ResponsiveMicroAI.md §5).

/// <summary>
/// What the caller needs, not what has been spent: declared per call and read by
/// <see cref="MicroModelPlacementPolicy"/>. A robot's control loop passes e.g. (10, true), a
/// game frame (16, true), an assistant's side-decision (50, false).
/// </summary>
/// <param name="MaxLatencyMs">Longest acceptable time to a prediction.</param>
/// <param name="HardDeadline">A late answer is worthless rather than slow (the frame is gone). Never served remotely by fallback.</param>
public readonly record struct LatencyBudget(int MaxLatencyMs, bool HardDeadline);

/// <summary>Where a prediction runs.</summary>
public enum PlacementDecision
{
    Local,
    Server,
    Unavailable,
}

/// <summary>A placement decision and, when unavailable, why.</summary>
public readonly record struct PlacementResult(PlacementDecision Decision, UnavailableReason Reason)
{
    public static PlacementResult Local => new(PlacementDecision.Local, UnavailableReason.None);
    public static PlacementResult Server => new(PlacementDecision.Server, UnavailableReason.None);

    public static PlacementResult Unavailable(UnavailableReason reason)
    {
        if (reason == UnavailableReason.None)
        {
            throw new ArgumentOutOfRangeException(nameof(reason),
                "An unavailable placement must state why; None means 'not unavailable'.");
        }
        return new(PlacementDecision.Unavailable, reason);
    }
}

/// <summary>The facts the policy needs.</summary>
/// <param name="FeaturesAreProcessLocalOnly">The features exist only in this process (sensor readings, pixels, input state).</param>
/// <param name="NetworkRoundTripP95Ms">Measured, not configured (the client's rolling round-trip estimate).</param>
public readonly record struct PlacementContext(
    LatencyBudget Budget,
    bool FeaturesAreProcessLocalOnly,
    int NetworkRoundTripP95Ms,
    int ServerPredictP95Ms,
    bool LocalArtifactPresent,
    bool LocalSchemaMatched,
    bool LocalModelFresh,
    bool LocalRuntimeAvailable,
    bool ServerReachable);

/// <summary>
/// Decides local or server placement for one prediction. Pure and synchronous.
/// </summary>
/// <remarks>
/// <list type="number">
///   <item>Features obtainable only in this process → <b>Local, mandatory</b>.</item>
///   <item>Budget below network round trip + server predict → <b>Local, required</b>.</item>
///   <item>A hard deadline → <b>Local, required</b>: the server's p95 says nothing about this call's tail,
///   and a late answer to a hard deadline is worthless.</item>
///   <item>A local copy is present, schema-matched, fresh and runnable → <b>Local, preferred</b>.</item>
///   <item>Otherwise → <b>Server</b>.</item>
/// </list>
/// <para><b>No silent fallback across the latency boundary:</b> when rule 1, 2 or 3 chose Local and the
/// local model is not usable, the answer is <c>Unavailable(PlacementImpossible)</c>, never the server.
/// A 200 ms answer to a 16 ms question is wrong, not slow. The reverse fallback (Server chosen, server
/// unreachable, a fresh schema-matched local copy exists) is allowed: only centralisation is lost.</para>
/// </remarks>
public static class MicroModelPlacementPolicy
{
    public static PlacementResult Decide(PlacementContext ctx)
    {
        bool localUsable = ctx.LocalArtifactPresent && ctx.LocalSchemaMatched && ctx.LocalModelFresh && ctx.LocalRuntimeAvailable;
        bool localFallback = ctx.LocalArtifactPresent && ctx.LocalSchemaMatched && ctx.LocalModelFresh;

        if (ctx.FeaturesAreProcessLocalOnly)
        {
            return localUsable ? PlacementResult.Local : PlacementResult.Unavailable(UnavailableReason.PlacementImpossible);
        }
        if (ctx.Budget.MaxLatencyMs < ctx.NetworkRoundTripP95Ms + ctx.ServerPredictP95Ms)
        {
            return localUsable ? PlacementResult.Local : PlacementResult.Unavailable(UnavailableReason.PlacementImpossible);
        }
        if (ctx.Budget.HardDeadline)
        {
            return localUsable ? PlacementResult.Local : PlacementResult.Unavailable(UnavailableReason.PlacementImpossible);
        }
        if (localUsable)
        {
            return PlacementResult.Local;
        }
        if (ctx.ServerReachable)
        {
            return PlacementResult.Server;
        }
        if (localFallback)
        {
            return PlacementResult.Local;
        }
        return PlacementResult.Unavailable(UnavailableReason.RuntimeUnavailable);
    }
}
