namespace Amql.Train;

/// <summary>
/// A value in the computation and, once the backward pass reaches it, its
/// gradient. A parameter's gradient is persistent (it collects over the
/// micro-batches of a step); every other gradient lives only as long as the
/// tape that made it.
/// </summary>
public sealed class Var
{
    internal Var(Tensor value, bool requiresGrad, Tensor? persistentGrad = null)
    {
        Value = value;
        RequiresGrad = requiresGrad;
        Grad = persistentGrad;
        IsParameter = persistentGrad is not null;
    }

    public Tensor Value { get; internal set; }
    public Tensor? Grad { get; internal set; }
    public bool RequiresGrad { get; }
    public bool IsParameter { get; }
    public int Rows => Value.Rows;
    public int Cols => Value.Cols;

    /// <summary>A constant: a value no gradient is wanted for.</summary>
    public static Var Constant(Tensor value) => new(value, false);

    /// <summary>A weight held natively as NVFP4 codes: <see cref="Value"/> then has its shape but no storage, and only
    /// the products that decode it (<see cref="Ops.Linear"/>, <see cref="Ops.LinearSlice"/>, <see cref="Ops.MatMul"/>)
    /// may read it; its gradient collects in the units of <see cref="Native"/>, not in <see cref="Grad"/>.</summary>
    public Nvfp4Native? Native { get; internal init; }

    /// <summary>A natively held NVFP4 weight as a variable of <paramref name="rows"/> × <paramref name="cols"/>.</summary>
    internal static Var OfNative(IBackend backend, Nvfp4Native native, int rows, int cols, bool requiresGrad) =>
        new(new Tensor(backend, rows, cols, null, IntPtr.Zero) { IsView = true }, requiresGrad) { Native = native };
}

/// <summary>
/// Reverse-mode automatic differentiation over one forward pass. Each operation
/// records its backward as it runs; <see cref="Backward"/> replays them newest
/// first. When an operation's backward has run, nothing later can need its
/// output or what it saved, so both are released at once: peak memory is the
/// forward's activations, not twice them.
/// </summary>
public sealed class Tape : IDisposable
{
    private readonly List<Entry> _entries = new();
    private readonly List<Tensor> _owned = new();

    private sealed class Entry
    {
        public required Var Output;
        public required Action Backward;
        public required Tensor[] Saved;
    }

    public Tape(IBackend backend)
    {
        Backend = backend;
    }

    public IBackend Backend { get; }

    /// <summary>False runs the forward only: nothing is recorded or saved.</summary>
    public bool Recording { get; init; } = true;

    /// <summary>A fresh tensor the tape frees when it is disposed.</summary>
    public Tensor Scratch(int rows, int cols)
    {
        var t = Backend.Alloc(rows, cols);
        _owned.Add(t);
        return t;
    }

    public Tensor ScratchZeros(int rows, int cols)
    {
        var t = Backend.Zeros(rows, cols);
        _owned.Add(t);
        return t;
    }

    private readonly List<IDisposable> _others = new();

    /// <summary>Something the backward pass still reads (token ids), freed with the tape.</summary>
    public T Own<T>(T item) where T : IDisposable
    {
        _others.Add(item);
        return item;
    }

    /// <summary>The output of an operation; its tensor belongs to the tape.</summary>
    internal Var Output(Tensor value, bool requiresGrad)
    {
        _owned.Add(value);
        return Adopt(new Var(value, requiresGrad && Recording));
    }

    /// <summary>An input with a gradient wanted for it; the tape owns its tensor.</summary>
    public Var Leaf(Tensor value, bool requiresGrad = true)
    {
        _owned.Add(value);
        return Adopt(new Var(value, requiresGrad));
    }

    /// <summary>An input over a tensor someone else owns (a recomputed segment's input).</summary>
    public Var Input(Tensor value, bool requiresGrad) => Adopt(new Var(value, requiresGrad));

    /// <summary>The tape a recomputed segment runs inside: a value made out there gets its
    /// gradient from there, so it outlives this tape.</summary>
    public Tape? Parent { get; init; }

    private readonly HashSet<Var> _mine = new(ReferenceEqualityComparer.Instance);

    internal Var Adopt(Var v)
    {
        _mine.Add(v);
        return v;
    }

    // Finish a value before any consumer sees it, including on the non-recording
    // first pass of a checkpoint. Rounding has the identity backward.
    internal void StoreActivation(Tensor value)
    {
        if (Backend is CudaBackend gpu)
        {
            gpu.EndOperation();
            if (gpu.Bf16) gpu.Pack(value);
        }
    }

    /// <summary>Records <paramref name="backward"/> for <paramref name="output"/>;
    /// <paramref name="saved"/> are freed as soon as it has run.</summary>
    internal void Record(Var output, Action backward, params Tensor[] saved)
    {
        if (Backend is CudaBackend gpu) gpu.EndOperation();
        if (!Recording || !output.RequiresGrad)
        {
            return;
        }
        _entries.Add(new Entry { Output = output, Backward = backward, Saved = saved });
    }

    /// <summary>The tensor a gradient for <paramref name="v"/> is added into (zeros on first use).</summary>
    internal Tensor GradOf(Var v)
    {
        if (v.Grad is null)
        {
            if (Parent is not null && !_mine.Contains(v))
            {
                return Parent.GradOf(v);
            }
            var g = Backend.Zeros(v.Value.Rows, v.Value.Cols);
            _owned.Add(g);
            v.Grad = g;
        }
        return v.Grad;
    }

    public static bool Wants(Var v) => v.RequiresGrad;

    /// <summary>Back-propagates from <paramref name="root"/>, whose gradient is
    /// <paramref name="seed"/> everywhere (or <paramref name="rootGrad"/> when given).</summary>
    public void Backward(Var root, float seed = 1f, Tensor? rootGrad = null)
    {
        if (!Recording)
        {
            throw new InvalidOperationException("a tape that did not record cannot run backward");
        }
        var g = GradOf(root);
        if (rootGrad is not null)
        {
            Backend.Axpby(1f, rootGrad, 1f, g);
        }
        else
        {
            Backend.Fill(g, seed);
        }
        RunBackward(root);
    }

    /// <summary>Back-propagates from the gradients already collected on this tape's values (by tapes whose
    /// <see cref="Parent"/> it is), with no root of its own: a shared prefix computed once, its gradient gathered
    /// from several later segments, then run back once.</summary>
    public void BackwardFromGrads()
    {
        if (!Recording)
        {
            throw new InvalidOperationException("a tape that did not record cannot run backward");
        }
        RunBackward(null);
    }

    private void RunBackward(Var? root)
    {
        for (int i = _entries.Count - 1; i >= 0; i--)
        {
            var entry = _entries[i];
            if (entry.Output.Grad is not null)
            {
                entry.Backward();
                if (Backend is CudaBackend gpu) gpu.EndOperation();
            }
            // Nothing recorded earlier reads this output's gradient or what this op saved.
            if (!entry.Output.IsParameter)
            {
                Free(entry.Output.Grad);
                entry.Output.Grad = null;
                // Its value too: every reader of it has already run its backward.
                if (!entry.Output.Value.IsView && !ReferenceEquals(entry.Output, root))
                {
                    Free(entry.Output.Value);
                }
            }
            foreach (var t in entry.Saved)
            {
                Free(t);
            }
        }
        _entries.Clear();
    }

    private void Free(Tensor? t)
    {
        if (t is null || t.Disposed)
        {
            return;
        }
        t.Dispose();
    }

    public void Dispose()
    {
        if (Backend is CudaBackend gpu) gpu.EndOperation();
        foreach (var t in _owned)
        {
            if (!t.Disposed)
            {
                t.Dispose();
            }
        }
        _owned.Clear();
        foreach (var entry in _entries)
        {
            foreach (var t in entry.Saved) Free(t);
        }
        _entries.Clear();
        foreach (var o in _others)
        {
            o.Dispose();
        }
        _others.Clear();
    }
}
