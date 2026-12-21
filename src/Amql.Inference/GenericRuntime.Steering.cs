namespace Amql.Inference;

/// <summary>
/// The residual steering seam of the managed runtime (docs/persona-vectors.md, sections 4 B and F): after a visit's
/// residual join, the ops <see cref="Steering"/> names for that visit, on the layer-major path
/// (<see cref="RunLayerInternal"/>, a plain stack whose visits are its layers) and on the row-exact path (a looped
/// or block-residual plan, visit by visit). The device engine runs the same ops (<see cref="GpuEngine.Steering"/>).
/// </summary>
public sealed partial class GenericRuntime
{
    private ResidualSteering? _steering;
    private ResidualOp[][] _steerByTap = [];
    private float[]?[][] _steerScaled = [];

    /// <summary>The residual ops to apply after visits; null (the default) applies none and costs one null check a
    /// visit. Refused for a plan it does not fit (<see cref="ResidualSteering.Refusal"/>).</summary>
    public ResidualSteering? Steering
    {
        get => _steering;
        set
        {
            if (value is not null && value.Refusal(_plan) is { } why)
            {
                throw new UnsupportedOperatorException($"residual steering: {why}");
            }
            _steering = value;
            if (value is null)
            {
                _steerByTap = [];
                _steerScaled = [];
                return;
            }
            _steerByTap = value.ByTap(_plan.Schedule.Count);
            _steerScaled = _steerByTap.Select(ops => ops.Select(o => o is ResidualAddend a ? a.Scaled() : null).ToArray()).ToArray();
        }
    }

    /// <summary>The first position of the response: ops marked <see cref="ResidualOp.ResponseOnly"/> change rows at
    /// this position and after it, and leave the rows before it (the prompt) alone. 0, the default, is every row.
    /// Kept across <see cref="ResetSession"/>: it is the caller's to set for each sequence.</summary>
    public int ResponseStart { get; set; }

    /// <summary>The steering of <paramref name="tap"/> on the rows of <paramref name="x"/>, row r at absolute position
    /// <paramref name="positions"/>[r].</summary>
    private void SteerRows(Tensor2D x, int tap, int[] positions)
    {
        if (_steering is null || tap >= _steerByTap.Length)
        {
            return;
        }
        var ops = _steerByTap[tap];
        for (int i = 0; i < ops.Length; i++)
        {
            for (int r = 0; r < x.Rows; r++)
            {
                if (!ops[i].ResponseOnly || positions[r] >= ResponseStart)
                {
                    ResidualSteering.ApplyRow(x.Data.AsSpan(r * x.Cols, x.Cols), ops[i], _steerScaled[tap][i]);
                }
            }
        }
    }

    /// <summary>The steering of <paramref name="tap"/> on one row at <paramref name="position"/> (the row-exact path).</summary>
    private void SteerRow(float[] h, int tap, int position)
    {
        if (_steering is null || tap >= _steerByTap.Length)
        {
            return;
        }
        var ops = _steerByTap[tap];
        for (int i = 0; i < ops.Length; i++)
        {
            if (!ops[i].ResponseOnly || position >= ResponseStart)
            {
                ResidualSteering.ApplyRow(h, ops[i], _steerScaled[tap][i]);
            }
        }
    }
}
