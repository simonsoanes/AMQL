using Amql.Inference;

namespace Amql.Train;

/// <summary>
/// What a forward pass does to the residual at its taps (docs/persona-vectors.md, sections 3 and 4): tap t is the
/// output of visit t in schedule order (on a plain stack, of layer t), as <c>ProbeFile.Taps</c> numbers them past the
/// embeddings and as the runtimes' residual steering applies after a visit. At each tap, in this order: the loss
/// <see cref="Read"/> is read from the residual as it arrives (nothing of this tap's offset in it), then
/// <see cref="Offsets"/>[t] is added. Null everywhere is a forward as before.
/// </summary>
public sealed class TapHooks
{
    public TapHooks(int taps)
    {
        Offsets = new Tensor?[taps];
    }

    /// <summary>[1, hidden] a tap, or null: a constant added to the residual after the tap (no gradient).</summary>
    public Tensor?[] Offsets { get; }

    /// <summary>[rows, 1] of 0 and 1: the rows the offsets act on (null: every row).</summary>
    public Tensor? RowMask { get; set; }

    /// <summary>
    /// The loss read at a tap: given the tap, the residual [rows, hidden] and the pass's tape, the gradient of the
    /// loss on that residual (a tensor of the tape's, or the caller's; read at once), or null when this tap has no
    /// loss or the pass does not run backward. Called once at each tap in order.
    /// </summary>
    public Func<int, Tensor, Tape, Tensor?>? Read { get; set; }

    /// <summary>A tap at which the pass stops (-1: none): nothing above it, the final norm and the head are not run.
    /// The pass's output is then that tap's residual.</summary>
    public int StopAfter { get; set; } = -1;

    internal int Taps => Offsets.Length;
}

public sealed partial class TrainableModel
{
    /// <summary>The tap hooks of the passes now running (set around a pass; null: none). See <see cref="TapHooks"/>.</summary>
    public TapHooks? Hooks { get; set; }

    /// <summary>Taps the residual has (one a visit; the embeddings are not one here).</summary>
    public int TapCount => _plan.Schedule.Count;

    /// <summary>Why tap hooks cannot run on this model, or null.</summary>
    public string? HooksRefusal() =>
        _plan.ResidualStreams > 1 || _plan.FinalMixer is not null ? "a multi-stream gated residual has no single residual row at a tap"
        : _shard is not null ? "tensor parallel (--tp): the taps are not built across nodes"
        : Stream is not null ? "streamed training (--stream): the taps are not built under the tiered store"
        : null;

    private bool _stoppedAtTap;

    /// <summary>The hooks at tap <paramref name="tap"/>: the loss read, then the offset added.</summary>
    private Var AtTap(Tape tape, Var x, int tap)
    {
        var h = Hooks;
        if (h is null)
        {
            return x;
        }
        if (h.Read is { } read && read(tap, x.Value, tape) is { } side)
        {
            x = Ops.Tap(tape, x, side);
            _sideGradients++;
        }
        if (tap < h.Offsets.Length && h.Offsets[tap] is { } offset)
        {
            x = Ops.AddRow(tape, x, offset, h.RowMask);
        }
        if (h.StopAfter == tap)
        {
            _stoppedAtTap = true;
        }
        return x;
    }

    /// <summary>
    /// One pass with <paramref name="hooks"/> at the taps. With <see cref="TapHooks.StopAfter"/> set the pass stops at
    /// that tap and runs no head: its loss is what the hooks read, and (with <paramref name="backward"/>) their
    /// gradients go down the stack from there. Otherwise it is <see cref="Step"/> with the hooks: cross-entropy over
    /// the batch's targets at <paramref name="rowWeight"/> (0 without targets) and the hooks' losses beside it.
    /// Returns the cross-entropy part (the hooks keep their own).
    /// </summary>
    public double StepWith(TokenBatch batch, TapHooks hooks, float rowWeight, bool backward)
    {
        if (HooksRefusal() is { } why)
        {
            throw new NotSupportedException($"persona taps: {why}");
        }
        if (hooks.Taps != TapCount)
        {
            throw new ArgumentException($"hooks for {hooks.Taps} taps on a model of {TapCount}");
        }
        Hooks = hooks;
        _stoppedAtTap = false;
        _sideGradients = 0;
        int stopAfter = hooks.StopAfter;
        try
        {
            if (hooks.StopAfter < 0)
            {
                if (batch.TargetCount > 0)
                {
                    return Step(batch, rowWeight, backward);
                }
                // No targets: the stack for the hooks alone, then backward from the top with nothing added there.
                hooks.StopAfter = TapCount - 1;
            }
            using var tape = new Tape(_b) { Recording = backward };
            var top = Hidden(tape, batch);
            if (!_stoppedAtTap)
            {
                throw new InvalidOperationException($"the pass did not reach tap {hooks.StopAfter}");
            }
            if (backward && top.RequiresGrad && _sideGradients > 0)
            {
                // Only the taps' own gradients: nothing comes from above the top.
                tape.Backward(top, rootGrad: tape.ScratchZeros(top.Rows, top.Cols));
            }
            return 0;
        }
        finally
        {
            hooks.StopAfter = stopAfter;
            Hooks = null;
            _stoppedAtTap = false;
        }
    }

    /// <summary>Taps that gave a gradient in this pass (so a pass that stops at a tap needs a backward).</summary>
    private int _sideGradients;
}
