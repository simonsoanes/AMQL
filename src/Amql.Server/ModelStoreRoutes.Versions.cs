using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

// ── a container's versions: putting models on another one, keeping old ones, going back (docs/server.md,
//    "Updating a container in place" and "Keeping an old version") ──

internal static partial class ModelStoreRoutes
{
    /// <summary>The store's file of retained versions: <c>{"name@n": "until"}</c> (version 1 is the plain name).
    /// Beside <c>.incoming</c>, so it is not a container and survives a restart.</summary>
    public const string RetainedFile = ".retained.json";

    private static readonly object RetainedLock = new();

    private sealed record Applied(JsonArray Swapped, JsonArray Reloaded, JsonArray Effective, JsonArray States, double HeldMs);

    /// <summary>
    /// Puts the models served from a container on the files in <paramref name="final"/> with the settings
    /// <paramref name="next"/> gives each: a weight swap in place where only weights differ and the adapter lists
    /// change at most by LoRAs leaving, else a reload. Each model's effective weights are compared first.
    /// <para>
    /// The guarantee is <b>per model</b>, and the ordering makes the common failure all-or-nothing: a reload can be
    /// rolled back but an in-place swap cannot, so the models that need a reload go <b>first</b> (together, atomic;
    /// a failure puts every one's old settings back with its old files and calls <paramref name="giveBack"/>, nothing
    /// having been swapped), and the in-place swaps go <b>last</b>. A swap that fails leaves that model on its old
    /// weights and tries a reload of it alone; if that too fails the model is reported <c>failed</c> (still on its old
    /// files) while the models already swapped stay <c>changed</c>. <see cref="Applied.States"/> says, per model,
    /// <c>changed</c> / <c>reverted</c> / <c>failed</c>, so a partial result is truthful rather than a bare error.
    /// </para>
    /// </summary>
    private static async Task<Applied> ApplyAsync(HttpContext ctx, ModelRegistry registry, string name, string final,
        List<ServedModel> users, Func<ServedModel, ConfiguredModel> next, Func<Task> giveBack, bool reloadOnly = false)
    {
        var swapped = new JsonArray();
        var reloaded = new JsonArray();
        var effective = new JsonArray();
        var states = new JsonArray();
        void State(ServedModel u, string state, string? detail = null)
        {
            var o = new JsonObject { ["model"] = u.Id, ["state"] = state };
            if (detail is not null)
            {
                o["detail"] = detail;
            }
            states.Add(o);
        }
        foreach (var u in users)
        {
            effective.Add(await Task.Run(() => Effective(registry, u, final, next(u)), ctx.RequestAborted));
        }

        // Classify every model before changing any: reloads (rollback-able) first, in-place swaps last.
        var reload = new List<ServedModel>();
        var pending = new List<ServedModel>();   // not loaded: only their settings change, once the reloads have succeeded
        var hot = new List<(ServedModel U, ConfiguredModel Target, List<string> Drop)>();
        foreach (var u in users)
        {
            ModelState state;
            lock (u.Sync)
            {
                state = u.State;
            }
            if (state != ModelState.Loaded)
            {
                if (state is ModelState.Loading or ModelState.Waiting or ModelState.Unloading)
                {
                    reload.Add(u);
                }
                else
                {
                    pending.Add(u);
                }
                continue;
            }
            var target = next(u);
            // reloadOnly: a drafter's promotion and its rollback, whose tensors the in-place swap has not been tried on.
            string? notHot = reloadOnly ? "a drafter change is put in by a reload"
                : !OnlyWeightsDiffer(u.Spec.Path, final) ? "more than the weights changed" : u.Host?.WeightSwapRefusal;
            List<string>? dropLoras = null;
            if (notHot is null && (dropLoras = LorasLeaving(u.Host!, u.Spec, target, final)) is null)
            {
                notHot = "its adapters change in a way a swap does not make (Entail adapters, or LoRAs added)";
            }
            if (notHot is null)
            {
                hot.Add((u, target, dropLoras!));
            }
            else
            {
                ServerApp.Log($"store: {u.Id}: reloading on '{final}' ({notHot})");
                reload.Add(u);
            }
        }

        double heldMs = 0;
        // Reloads first, together: a failure rolls every one back and (nothing swapped yet) gives the files back.
        if (reload.Count > 0)
        {
            var before = reload.ToDictionary(u => u, u => u.Spec);
            var after = reload.ToDictionary(u => u, u => next(u));
            try
            {
                var outage = await registry.UpdateFilesAsync(reload,
                    () =>
                    {
                        foreach (var u in reload)
                        {
                            registry.Rewrite(u, after[u]);
                        }
                        return Task.CompletedTask;
                    },
                    () =>
                    {
                        foreach (var u in reload)
                        {
                            registry.Rewrite(u, before[u]);
                        }
                        return Task.CompletedTask;
                    },
                    ctx.RequestAborted);
                heldMs = Math.Max(heldMs, outage.TotalMilliseconds);
                foreach (var u in reload)
                {
                    reloaded.Add(u.Id);
                    State(u, "changed", "reloaded");
                }
            }
            catch (ApiException) when (swapped.Count == 0)
            {
                foreach (var u in reload)
                {
                    State(u, "reverted");
                }
                await giveBack();
                throw;
            }
        }

        // The reloads succeeded (or there were none): the models that are not loaded only need their settings moved.
        foreach (var u in pending)
        {
            registry.Rewrite(u, next(u));
            State(u, "changed", "not loaded; its settings now name the new files");
        }

        // In-place swaps last: a failure leaves the old weights serving; try a reload of this model alone, else it failed.
        foreach (var (u, target, dropLoras) in hot)
        {
            try
            {
                using var lease = await registry.AcquireAsync(u, ctx.RequestAborted);
                string path = registry.ResolvePath(target);
                var swap = await Task.Run(() => lease.Host.SwapWeights(path, dropLoras));
                registry.Rewrite(u, target);
                heldMs = Math.Max(heldMs, swap.Held.TotalMilliseconds);
                swapped.Add(new JsonObject
                {
                    ["model"] = u.Id,
                    ["mode"] = swap.Mode,
                    ["built_ms"] = Math.Round(swap.Built.TotalMilliseconds),
                    ["held_ms"] = Math.Round(swap.Held.TotalMilliseconds, 1),
                    ["not_staged"] = swap.NotStaged,
                });
                State(u, "changed", $"swapped in place ({swap.Mode})");
                ServerApp.Log($"store: {u.Id}: weights of '{name}' swapped in place ({swap.Mode}; built in {swap.Built.TotalSeconds:0.0} s, " +
                              $"device held {swap.Held.TotalMilliseconds:0.0} ms{(swap.NotStaged is { } ns ? $"; {ns}" : "")})");
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                var before = u.Spec;
                try
                {
                    var outage = await registry.UpdateFilesAsync(new List<ServedModel> { u },
                        () => { registry.Rewrite(u, target); return Task.CompletedTask; },
                        () => { registry.Rewrite(u, before); return Task.CompletedTask; },
                        ctx.RequestAborted);
                    heldMs = Math.Max(heldMs, outage.TotalMilliseconds);
                    reloaded.Add(u.Id);
                    State(u, "changed", $"reloaded after the swap failed ({e.Message})");
                    ServerApp.Log($"store: {u.Id}: reloaded on '{final}' after the swap failed ({e.Message})");
                }
                catch (Exception again) when (again is not OperationCanceledException)
                {
                    State(u, "failed", $"swap: {e.Message}; reload: {again.Message}");
                    ServerApp.Log($"store: {u.Id}: left on its old files — swap failed ({e.Message}) and reload failed ({again.Message})");
                }
            }
        }
        return new Applied(swapped, reloaded, effective, states, heldMs);
    }

    /// <summary>The names of the LoRAs a weight swap drops to reach <paramref name="target"/>, or null when the change
    /// is not one a swap makes: the Entail adapters must stay as they are and the LoRAs only lose some.</summary>
    private static List<string>? LorasLeaving(ModelHost host, ConfiguredModel spec, ConfiguredModel target, string final)
    {
        static string Full(string p) => Path.GetFullPath(p).TrimEnd('/', '\\');
        if (target.Adapters is null)
        {
            if (spec.Adapters is not null ||
                !Amql.Entail.ShippedAdapters.List(final).Select(TextGenerator.LiveAdapterName).SequenceEqual(host.AdapterNames))
            {
                return null;
            }
        }
        else if (spec.Adapters is null || !target.Adapters.Select(Full).SequenceEqual(spec.Adapters.Select(Full), StringComparer.OrdinalIgnoreCase))
        {
            return null;
        }
        var now = host.Loras;
        var kept = (target.Loras ?? []).ToList();
        var leaving = new List<string>();
        int k = 0;
        foreach (var l in now)
        {
            if (k < kept.Count && string.Equals(Full(kept[k].Path), Full(l.Dir), StringComparison.OrdinalIgnoreCase) && kept[k].Weight == l.Weight)
            {
                k++;
            }
            else
            {
                leaving.Add(l.Name);
            }
        }
        return k == kept.Count ? leaving : null;
    }

    // ── keeping a version ──

    private static void MapVersions(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        app.MapPost("/amql/containers/{name}/versions/{n:int}/retain", async (HttpContext ctx, string name, int n) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            string store = Store(settings);
            CheckName(name);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            var body = doc!.RootElement;
            if (!body.TryGetProperty("until", out var u) || u.ValueKind != JsonValueKind.String ||
                !DateTimeOffset.TryParse(u.GetString(), CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var until))
            {
                throw new ApiException(400, "'until' is the time the version is kept until (ISO 8601, e.g. \"2026-12-31T00:00:00Z\")", param: "until");
            }
            if (until <= DateTimeOffset.UtcNow)
            {
                throw new ApiException(400, $"'until' ({until:O}) has passed", param: "until");
            }
            var gate = Locks.GetOrAdd(name, _ => new SemaphoreSlim(1, 1));
            await gate.WaitAsync(ctx.RequestAborted);
            try
            {
                string dir = VersionDir(store, name, n);
                SetRetained(store, Path.GetFileName(dir), until.ToUniversalTime());
                ServerApp.Log($"store: {Path.GetFileName(dir)} kept until {until.ToUniversalTime():O}");
                return Results.Json(VersionJson(registry, store, dir, n), Json);
            }
            finally
            {
                gate.Release();
            }
        });

        app.MapDelete("/amql/containers/{name}/versions/{n:int}/retain", async (HttpContext ctx, string name, int n) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            string store = Store(settings);
            CheckName(name);
            var gate = Locks.GetOrAdd(name, _ => new SemaphoreSlim(1, 1));
            await gate.WaitAsync(ctx.RequestAborted);
            try
            {
                string dir = VersionDir(store, name, n);
                SetRetained(store, Path.GetFileName(dir), null);
                var answer = VersionJson(registry, store, dir, n);
                // No longer kept: it goes now unless it is the newest or a model is served from it.
                Sweep(registry, store, name, keep: CurrentDir(store, name));
                answer["deleted"] = !Directory.Exists(dir);
                return Results.Json(answer, Json);
            }
            finally
            {
                gate.Release();
            }
        });
    }

    /// <summary>A version's folder, which must hold a container (404 otherwise).</summary>
    private static string VersionDir(string store, string name, int n)
    {
        var dir = Versions(store, name).Where(v => v.Version == n).Select(v => v.Dir).FirstOrDefault();
        return dir is not null && File.Exists(Path.Combine(dir, "index.json")) ? dir
            : throw new ApiException(404, $"the store holds no version {n} of '{name}'", code: "version_not_found", param: "n");
    }

    private static JsonObject VersionJson(ModelRegistry registry, string store, string dir, int n) => new()
    {
        ["version"] = n,
        ["path"] = dir,
        ["retained_until"] = RetainedUntil(store, Path.GetFileName(dir)) is { } until ? until.ToString("O", CultureInfo.InvariantCulture) : null,
        ["models"] = new JsonArray(ModelsUsing(registry, dir).Select(m => (JsonNode?)m).ToArray()),
    };

    /// <summary>Every version of a container, oldest first, as the listing gives them.</summary>
    private static JsonArray VersionsJson(ModelRegistry registry, string store, string name) =>
        new(Versions(store, name).Where(v => File.Exists(Path.Combine(v.Dir, "index.json")))
            .Select(v => (JsonNode?)VersionJson(registry, store, v.Dir, v.Version)).ToArray());

    private static Dictionary<string, DateTimeOffset> ReadRetained(string store)
    {
        string path = Path.Combine(store, RetainedFile);
        try
        {
            return File.Exists(path)
                ? JsonSerializer.Deserialize<Dictionary<string, DateTimeOffset>>(File.ReadAllText(path)) is { } d
                    ? new Dictionary<string, DateTimeOffset>(d, StringComparer.OrdinalIgnoreCase) : new(StringComparer.OrdinalIgnoreCase)
                : new(StringComparer.OrdinalIgnoreCase);
        }
        catch (JsonException)
        {
            return new(StringComparer.OrdinalIgnoreCase);
        }
    }

    /// <summary>When a version folder is kept until, or null when it is not kept (or that time has passed).</summary>
    private static DateTimeOffset? RetainedUntil(string store, string folder)
    {
        lock (RetainedLock)
        {
            return ReadRetained(store).TryGetValue(folder, out var until) && until > DateTimeOffset.UtcNow ? until : null;
        }
    }

    /// <summary>Keeps a version folder until a time, or (null) no longer; entries whose time has passed, or whose
    /// folder is gone, are dropped as the file is written.</summary>
    private static void SetRetained(string store, string folder, DateTimeOffset? until)
    {
        lock (RetainedLock)
        {
            var all = ReadRetained(store);
            if (until is { } u)
            {
                all[folder] = u;
            }
            else
            {
                all.Remove(folder);
            }
            var now = DateTimeOffset.UtcNow;
            var keep = all.Where(e => e.Value > now && Directory.Exists(Path.Combine(store, e.Key))).ToDictionary(e => e.Key, e => e.Value);
            string path = Path.Combine(store, RetainedFile);
            File.WriteAllText(path + ".tmp", JsonSerializer.Serialize(keep));
            File.Move(path + ".tmp", path, overwrite: true);
        }
    }

    /// <summary>Whether a sweep leaves a version: kept until a time not yet passed, or holding an Entail adapter a
    /// model's settings name (a copy carried in that version). Live adapters do not keep one: a sweep leaves them.</summary>
    private static bool Spared(ModelRegistry registry, string store, string dir)
    {
        if (RetainedUntil(store, Path.GetFileName(dir)) is not null)
        {
            return true;
        }
        string root = Path.GetFullPath(dir).TrimEnd('/', '\\') + Path.DirectorySeparatorChar;
        string live = root + Amql.Vindex3.ContainerState.ModelAdaptersFolder + Path.DirectorySeparatorChar;
        return registry.Models.Any(m => (m.Spec.Adapters ?? []).Concat((m.Spec.Loras ?? []).Select(l => l.Path)).Select(Path.GetFullPath)
            .Any(a => a.StartsWith(root, StringComparison.OrdinalIgnoreCase) && !a.StartsWith(live, StringComparison.OrdinalIgnoreCase)));
    }

    // ── going back to a version ──

    /// <summary>
    /// <c>POST /amql/containers/{name}/commit {"update": true, "revert_to": n, "drop_adapters"?, "adapters"?}</c>: the
    /// models served from the container go onto version <paramref name="revertTo"/>, by the same steps as an update.
    /// Without <c>adapters</c> each keeps its adapters less those dropped, an Entail adapter carried in another version
    /// of the container taken from version n (it must carry one of that name, else it must be dropped). With
    /// <c>adapters</c> (names, in order) that is each model's whole list after the revert.
    /// </summary>
    private static async Task<IResult> RevertAsync(HttpContext ctx, ModelRegistry registry, string store, string name, bool update,
        JsonElement revertTo, List<string> drop, JsonElement body, bool reloadOnly = false)
    {
        if (!update || revertTo.ValueKind != JsonValueKind.Number || !revertTo.TryGetInt32(out int n))
        {
            throw new ApiException(400, "'revert_to' is a version number, sent with \"update\": true", param: "revert_to");
        }
        List<string>? names = null;
        if (body.TryGetProperty("adapters", out var list) && list.ValueKind != JsonValueKind.Null)
        {
            if (list.ValueKind != JsonValueKind.Array || list.EnumerateArray().Any(a => a.ValueKind != JsonValueKind.String))
            {
                throw new ApiException(400, "'adapters' lists, in order, the names of the adapters the models run after the revert", param: "adapters");
            }
            names = list.EnumerateArray().Select(a => a.GetString()!).ToList();
            if (drop.Count > 0)
            {
                throw new ApiException(400, "give either 'adapters' (the whole list) or 'drop_adapters', not both", param: "adapters");
            }
        }
        var gate = Locks.GetOrAdd(name, _ => new SemaphoreSlim(1, 1));
        await gate.WaitAsync(ctx.RequestAborted);
        try
        {
            string final = VersionDir(store, name, n);
            var users = UsersOf(registry, store, name);
            if (users.Count == 0)
            {
                throw new ApiException(409, $"no model is served from '{name}': there is nothing to revert", code: "container_not_served", param: "name");
            }
            if (drop.Count > 0 && CheckDrop(registry, users, drop) is { } refusal)
            {
                throw new ApiException(400, refusal, param: "drop_adapters");
            }
            // Every model's settings after the revert, worked out (and refused) before anything moves.
            var targets = users.ToDictionary(u => u, u => Reverted(u, store, name, final, drop, names));
            var applied = await ApplyAsync(ctx, registry, name, final, users, u => targets[u], () => Task.CompletedTask, reloadOnly);
            ServerApp.Log($"store: {string.Join(", ", users.Select(u => u.Id))} reverted to {final}");
            Sweep(registry, store, name, keep: final);
            var (bytes, count) = Measure(final);
            return Results.Json(new JsonObject
            {
                ["name"] = name,
                ["path"] = final,
                ["version"] = n,
                ["bytes"] = bytes,
                ["files"] = count,
                ["swapped"] = applied.Swapped,
                ["reloaded"] = applied.Reloaded,
                ["outage_ms"] = Math.Round(applied.HeldMs, 1),
                ["dropped_adapters"] = new JsonArray(drop.Select(d => (JsonNode?)d).ToArray()),
                ["effective_weights"] = applied.Effective,
                ["effective_weights_unchanged"] = EffectiveUnchanged(applied.Effective),
                ["model_states"] = applied.States,   // per model: changed / reverted / failed (the guarantee is per model)
            }, Json, statusCode: 200);
        }
        finally
        {
            gate.Release();
        }
    }

    /// <summary>A model's settings on version <paramref name="final"/> after a revert; 400 when an adapter cannot be
    /// found. An Entail adapter is taken from version n when it carries one of that name, else kept where it is (a copy
    /// another version carries keeps that version from being swept while a model's settings name it).</summary>
    private static ConfiguredModel Reverted(ServedModel model, string store, string name, string final, List<string> drop, List<string>? names)
    {
        ConfiguredModel spec;
        ModelHost? host;
        lock (model.Sync)
        {
            spec = model.Spec;
            host = model.State == ModelState.Loaded ? model.Host : null;
        }
        var carried = Amql.Entail.ShippedAdapters.List(final).ToDictionary(d => Path.GetFileName(d), StringComparer.Ordinal);
        if (names is null)
        {
            var adapters = spec.Adapters?.Where(d => !drop.Contains(TextGenerator.LiveAdapterName(d)))
                .Select(d => carried.TryGetValue(TextGenerator.LiveAdapterName(d), out var own) ? own : d).ToList();
            var loras = spec.Loras?.Where(l => !drop.Contains(TextGenerator.LiveAdapterName(l.Path))).ToList();
            return spec with { Path = final, Adapters = adapters, Loras = loras };
        }

        // The whole list, by name, each found in turn: a LoRA the model runs now (at its weight); an Entail adapter
        // version n carries; one the model runs now; one another version carries, newest first; a LoRA folded into a
        // version (its "folded" record's path, at its weight), when that folder is still there.
        var runningLoras = host is not null ? host.Loras.Select(l => new LoraSpec(l.Dir, l.Weight)).ToList() : (spec.Loras ?? []).ToList();
        var runningEntail = host is not null ? host.AdapterDirs.ToList() : (spec.Adapters ?? Amql.Entail.ShippedAdapters.List(spec.Path)).ToList();
        var others = Versions(store, name).Select(v => v.Dir).Reverse().ToList();
        var entail = new List<string>();
        var loraList = new List<LoraSpec>();
        foreach (var n in names)
        {
            if (runningLoras.FirstOrDefault(l => TextGenerator.LiveAdapterName(l.Path) == n) is { } lora)
            {
                loraList.Add(lora);
            }
            else if (carried.TryGetValue(n, out var own))
            {
                entail.Add(own);
            }
            else if (runningEntail.FirstOrDefault(d => TextGenerator.LiveAdapterName(d) == n) is { } dir)
            {
                entail.Add(dir);
            }
            else if (others.SelectMany(Amql.Entail.ShippedAdapters.List).FirstOrDefault(d => Path.GetFileName(d) == n) is { } elsewhere)
            {
                entail.Add(elsewhere);
            }
            else if (others.SelectMany(FoldedLoras).FirstOrDefault(l => l.Name == n && Directory.Exists(l.Spec.Path)) is { Spec: not null } folded)
            {
                loraList.Add(folded.Spec);
            }
            else
            {
                throw new ApiException(400, $"{model.Id}: '{n}' is not an adapter it runs, one a version of '{name}' carries, nor a LoRA folded " +
                    "into one whose folder is still there", code: "adapter_not_found", param: "adapters");
            }
        }
        return spec with { Path = final, Adapters = entail, ExactAdapters = true, Loras = loraList };
    }

    /// <summary>The LoRAs a version's index records as folded into it, with the folder and weight they were folded from.</summary>
    private static IEnumerable<(string Name, LoraSpec Spec)> FoldedLoras(string dir)
    {
        JsonNode? index;
        try
        {
            index = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, "index.json")));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            yield break;
        }
        foreach (var fold in (index?[Amql.Merge.ContainerFold.RecordKey] as JsonArray) ?? [])
        {
            foreach (var l in (fold?["loras"] as JsonArray) ?? [])
            {
                if (l?["name"]?.GetValue<string>() is { } n && l["path"]?.GetValue<string>() is { } path)
                {
                    yield return (n, new LoraSpec(path, l["weight"]?.GetValue<double>() ?? 1.0));
                }
            }
        }
    }
}
