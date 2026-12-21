namespace Amql.Train;

/// <summary>
/// A native NVFP4 weight across nodes (tensor parallelism), read and written as the f32 arrays the training links
/// carry. <c>value</c> and <c>master</c> are the weight decoded (a native weight has no master: writing it encodes the
/// values to the nearest code under the weight's own scales, which gives back the codes the values were decoded
/// from); <c>grad</c> its units' gradients one after another (a unit without one reads as zeros, and is left without
/// one when written zeros); <c>m</c>, <c>v</c> and <c>residual</c> its units' packed state, the bytes carried as the
/// bits of floats (never computed on), a unit without moments read as zeros.
/// </summary>
internal static class NativeWire
{
    private static long StateFloats(Parameter p, Nvfp4Unit u, string what, Nvfp4Residual residual) => what switch
    {
        "m" or "v" => Nvfp4Codec.PackedFloats(p.MomentFormat, u.Elements),
        "residual" => u.Residual is null ? 0 : (Nvfp4Unit.ResidualBytes(residual, u.Elements) + 3) / 4,
        _ => u.Elements,
    };

    /// <summary>How many floats <paramref name="what"/> of the weight is.</summary>
    public static long Length(Parameter p, string what, Nvfp4Residual residual) => p.Native!.Units.Sum(u => StateFloats(p, u, what, residual));

    public static float[] Read(IBackend b, Parameter p, string what, Nvfp4Residual residual)
    {
        var native = p.Native!;
        var all = new float[Length(p, what, residual)];
        long at = 0;
        foreach (var u in native.Units)
        {
            long n = StateFloats(p, u, what, residual);
            Tensor? source = what switch
            {
                "value" or "master" => null,
                "grad" => u.Grad,
                "m" => u.M,
                "v" => u.V,
                "residual" => u.Residual,
                _ => throw new InvalidDataException($"'{what}' of the native NVFP4 weight '{p.Key}'"),
            };
            if (what is "value" or "master")
            {
                using var y = u.Decode(b, 0, u.Rows);
                y.ToArray().CopyTo(all, at);
            }
            else if (source is not null)
            {
                source.ToArray().AsSpan(0, (int)n).CopyTo(all.AsSpan((int)at, (int)n));
            }
            at += n;
        }
        return all;
    }

    public static void Write(IBackend b, Parameter p, string what, float[] values, Nvfp4Residual residual)
    {
        var native = p.Native!;
        if (values.LongLength != Length(p, what, residual))
        {
            throw new InvalidDataException($"{values.LongLength} values for '{what}' of '{p.Key}', which holds {Length(p, what, residual)}");
        }
        long at = 0;
        foreach (var u in native.Units)
        {
            long n = StateFloats(p, u, what, residual);
            var part = values.AsSpan((int)at, (int)n);
            at += n;
            switch (what)
            {
                case "master" or "value":
                {
                    using var w = b.Alloc(u.Rows, u.Cols);
                    b.Upload(w, part);
                    using var stats = b.Zeros(1, 4);
                    // Nearest, with no residual: values decoded from codes encode back to them.
                    b.Nvfp4Encode(w, u.Codes, u.Scales, u.Global, 0, null, Nvfp4Residual.None, Nvfp4Rounding.Nearest, 0, 0, stats);
                    break;
                }
                case "grad":
                    // The summed gradient of a replicated weight (TrainCluster.ReduceReplicated): kept even when all zero,
                    // so the unit steps (moment and weight decay) as one node steps a unit its backward reached. A unit no
                    // node's backward reached comes back as zeros too and steps here, where one node would not step it.
                    b.Upload(u.GradTensor(b), part);
                    break;
                case "m" or "v":
                {
                    bool none = !part.ContainsAnyExcept(0f);
                    var t = what == "m" ? u.M : u.V;
                    if (t is null && !none)
                    {
                        t = b.Zeros(1, checked((int)n));
                        if (what == "m") u.M = t; else u.V = t;
                    }
                    if (t is not null)
                    {
                        b.Upload(t, part);
                    }
                    break;
                }
                case "residual":
                    if (u.Residual is { } r)
                    {
                        b.Upload(r, part);
                    }
                    break;
                default:
                    throw new InvalidDataException($"'{what}' of the native NVFP4 weight '{p.Key}'");
            }
        }
    }
}
