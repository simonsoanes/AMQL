using Amql.MicroModel.Hosting;

namespace Amql.Server;

/// <summary>
/// Routes that work on a transformer container (training, optimising, folding, exploring tensors, cluster plans,
/// store updates and reverts, the 4-bit copies) refuse a micromodel container up front, by kind, before they read
/// anything in it: a micromodel's weights, versions and training are its own (<c>/amql/micromodels/{id}</c>).
/// </summary>
internal static class MicromodelGuard
{
    /// <summary><paramref name="dir"/> when it is not a micromodel container; otherwise 400 <c>model_is_micromodel</c>.</summary>
    public static string NotMicromodel(this string dir, string? what = null) =>
        MicroModelContainer.Is(dir)
            ? throw new ApiException(400,
                $"'{what ?? Path.GetFileName(dir.TrimEnd('/', '\\'))}' is a micromodel: this route is for other models; a micromodel is used, trained and versioned through /amql/micromodels (docs/micromodels.md)",
                code: "model_is_micromodel", param: "model")
            : dir;
}
