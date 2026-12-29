using Amql.Train;

namespace Amql.Tests;

/// <summary>
/// The loop adapter's bridge operations (<see cref="LoopOps"/>) through this class's harness: each backward against
/// central differences of its forward on the managed backend, and CUDA against the managed backend. A residual of 2
/// streams × 4; gate tables of 3 slots. An input the operation treats as a constant (the anchor; what an RMS is
/// matched to) is frozen here: its gradient is checked against torch in <see cref="LoopTrainingTests"/>.
/// </summary>
public partial class TrainAutogradTests
{
    private const int LoopGroup = 4, LoopWidth = 8, LoopSlots = 3;

    private static LoopGateWeights GateOf(Var[] v, int at) => new(v[at], v[at + 1], v[at + 2]);

    private static (int, int)[] GateShapes() => [(1, LoopWidth), (LoopSlots, LoopWidth), (LoopSlots, LoopWidth)];

    private static IEnumerable<Case> LoopCases()
    {
        yield return new Case("loop-gate", GateShapes(), (t, v) => LoopOps.Gate(t, v[0], v[1], v[2], 2, 1));
        yield return new Case("loop-gate-base", [(1, LoopWidth)], (t, v) => LoopOps.Gate(t, v[0], null, null, 0, 0));
        yield return new Case("loop-group-norm", [(3, LoopWidth), (1, LoopWidth)], (t, v) => LoopOps.GroupRmsNorm(t, v[0], v[1], LoopGroup, 1e-6));
        yield return new Case("loop-rms-match", [(3, LoopWidth), (3, LoopWidth)], (t, v) => LoopOps.RmsMatch(t, v[0], v[1].Value, LoopGroup, 1e-6),
            Frozen: [1]);
        yield return new Case("loop-low-rank", [(3, LoopWidth), (2, LoopWidth), (LoopWidth, 2)], (t, v) => LoopOps.LowRank(t, v[0], v[1], v[2]));
        // anchor, previous, previous norm, anchor norm, down [3, 16], up [8, 3], carry (3), inject (3)
        yield return new Case("loop-entry",
            [(3, LoopWidth), (3, LoopWidth), (1, LoopWidth), (1, LoopWidth), (3, 2 * LoopWidth), (LoopWidth, 3), .. GateShapes(), .. GateShapes()],
            (t, v) => LoopOps.Entry(t, v[0], v[1], new LoopEntryWeights(v[2], v[3], v[4], v[5], GateOf(v, 6), GateOf(v, 9)), 1, 2, LoopGroup, 1e-6),
            Frozen: [0]);
        // x, previous, norm, down [2, 8], up [8, 2], gain (3), scale (3)
        yield return new Case("loop-mixer",
            [(3, LoopWidth), (3, LoopWidth), (1, LoopWidth), (2, LoopWidth), (LoopWidth, 2), .. GateShapes(), .. GateShapes()],
            (t, v) => LoopOps.Mix(t, v[0], v[1], new LoopMixerWeights(v[2], v[3], v[4], GateOf(v, 5), GateOf(v, 8)), 0, 1, LoopGroup, 1e-6),
            Frozen: [0]);
    }

    public static IEnumerable<object[]> LoopNames() => LoopCases().Select(c => new object[] { c.Name });

    [Theory]
    [MemberData(nameof(LoopNames))]
    public void Loop_Backward_Matches_Finite_Differences(string name) => GradCheck(LoopCases().Single(c => c.Name == name), samples: 8);

    [Theory]
    [MemberData(nameof(LoopNames))]
    public void Loop_Cuda_Matches_Cpu(string name) => SameOnGpu(LoopCases().Single(c => c.Name == name));
}
