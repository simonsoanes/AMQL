using System.IO;

namespace Amql.Gui.Services;

/// <summary>
/// Renaming a model's container, which moves its folder to a new name beside it,
/// for both the window and the text UI. <see cref="Prepare"/> checks the new name
/// and says what else the move touches; the caller shows that and asks;
/// <see cref="Rename"/> moves the folder and points the settings that named the
/// old path (the added-models list, the server's list and its adapters, the Train
/// page's form) at the new one. Nothing is copied: the folder is moved in place.
/// </summary>
public static class ModelRename
{
    public sealed record Plan(
        string Path,
        string Name,
        string NewPath,
        string NewName,
        /// <summary>Why it must not be renamed (now, or to that name); null when it may.</summary>
        string? Blocker,
        IReadOnlyList<string> Warnings);

    /// <summary>Checks renaming the container at <paramref name="path"/> to <paramref name="newName"/> in the same folder.</summary>
    public static Plan Prepare(string path, string newName, AppSettings settings)
    {
        string full = System.IO.Path.GetFullPath(path).TrimEnd('\\', '/');
        string name = System.IO.Path.GetFileName(full);
        string parent = System.IO.Path.GetDirectoryName(full) ?? full;
        newName = newName.Trim();
        string newFull = newName.Length == 0 ? full : System.IO.Path.Combine(parent, newName);

        string? blocker = NameProblem(newName, name);
        if (blocker is null && !Directory.Exists(full))
        {
            blocker = "The folder no longer exists.";
        }
        else if (blocker is null && !File.Exists(System.IO.Path.Combine(full, "index.json")))
        {
            blocker = "That folder is not a container (it has no index.json), so AMQL Studio will not rename it.";
        }
        else if (blocker is null && System.IO.Path.GetPathRoot(full) is { } root && string.Equals(root.TrimEnd('\\', '/'), full, StringComparison.OrdinalIgnoreCase))
        {
            blocker = "That is the root of a drive.";
        }
        else if (blocker is null && settings.ModelFolders.Any(f => ModelDeletion.Same(f, full)))
        {
            blocker = "That folder is one of the folders AMQL Studio searches; rename it outside AMQL Studio and add it again.";
        }
        else if (blocker is null && !CaseOnly(name, newName) && (Directory.Exists(newFull) || File.Exists(newFull)))
        {
            blocker = $"{newFull} already exists.";
        }
        else if (blocker is null && ModelDeletion.LoadedByServer(full, settings))
        {
            blocker = "The server is running with this model loaded. Stop the server first.";
        }

        var warnings = new List<string> { $"The folder {full} becomes {newFull}. Nothing is copied." };
        var served = settings.Server.Models.FirstOrDefault(m => ModelDeletion.Same(m.Path, full));
        if (served is not null && string.IsNullOrWhiteSpace(served.Id))
        {
            warnings.Add($"The server names it by its folder, so requests must ask for {newName} instead of {name} " +
                         "(or give it a name of its own in its options before renaming).");
        }
        else if (served is not null)
        {
            warnings.Add($"The server keeps naming it {served.Id.Trim()}.");
        }
        if (ModelDeletion.IsNetworkPath(full))
        {
            warnings.Add("It is on a network share: other machines that load it from there will need the new path.");
        }
        if (ServerController.Instance.State == ServerState.External)
        {
            warnings.Add("A server AMQL Studio did not start is running; make sure it is not using this model.");
        }
        warnings.Add("Scripts, remote servers and training runs that name the old path are not changed.");
        return new Plan(full, name, newFull, newName, blocker, warnings);
    }

    /// <summary>Why <paramref name="newName"/> cannot be a container's new folder name; null when it can.</summary>
    public static string? NameProblem(string newName, string oldName)
    {
        if (newName.Length == 0)
        {
            return "Type a new name.";
        }
        if (string.Equals(newName, oldName, StringComparison.Ordinal))
        {
            return "That is its name already.";
        }
        if (newName is "." or ".." || newName.IndexOfAny(System.IO.Path.GetInvalidFileNameChars()) >= 0 || newName.IndexOfAny(['/', '\\', ':']) >= 0)
        {
            return "A name cannot hold / \\ : * ? \" < > | or be . or ..";
        }
        if (newName.EndsWith('.') || newName.EndsWith(' '))
        {
            return "A name cannot end with a dot or a space.";
        }
        return null;
    }

    /// <summary>Moves the folder, then points the settings at the new path.</summary>
    public static void Rename(Plan plan, AppSettings settings)
    {
        if (plan.Blocker is not null)
        {
            throw new InvalidOperationException(plan.Blocker);
        }
        if (CaseOnly(plan.Name, plan.NewName))
        {
            // Windows treats the two names as one folder: go through a name of its own.
            string step = plan.Path + ".rename-" + Guid.NewGuid().ToString("N")[..8];
            Directory.Move(plan.Path, step);
            Directory.Move(step, plan.NewPath);
        }
        else
        {
            Directory.Move(plan.Path, plan.NewPath);
        }
        Repoint(plan.Path, plan.NewPath, settings);
        settings.Save();
    }

    /// <summary>Rewrites every setting that names <paramref name="from"/>, or a path inside it, to the same place under <paramref name="to"/>.</summary>
    public static void Repoint(string from, string to, AppSettings settings)
    {
        string oldId = System.IO.Path.GetFileName(from.TrimEnd('\\', '/'));
        for (int i = 0; i < settings.ExtraModels.Count; i++)
        {
            settings.ExtraModels[i] = Moved(settings.ExtraModels[i], from, to);
        }
        foreach (var m in settings.Server.Models)
        {
            bool folderNamed = string.IsNullOrWhiteSpace(m.Id) && ModelDeletion.Same(m.Path, from);
            m.Path = Moved(m.Path, from, to);
            for (int i = 0; i < m.Adapters.Count; i++)
            {
                m.Adapters[i] = Moved(m.Adapters[i], from, to);
            }
            if (folderNamed && string.Equals(settings.Playground.Model, oldId, StringComparison.Ordinal))
            {
                settings.Playground.Model = m.EffectiveId;
            }
        }
        var form = settings.Training.Form;
        form.Container = Moved(form.Container, from, to);
        form.DataFiles = form.DataFiles.Select(d => Moved(d, from, to)).ToList();
        form.EvalFile = Moved(form.EvalFile, from, to);
        form.RunDirectory = Moved(form.RunDirectory, from, to);
    }

    /// <summary><paramref name="path"/> with <paramref name="from"/> (or a parent of it equal to it) replaced by <paramref name="to"/>; unchanged when it is not there.</summary>
    public static string Moved(string path, string from, string to)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return path;
        }
        try
        {
            string full = System.IO.Path.GetFullPath(path).TrimEnd('\\', '/');
            string f = System.IO.Path.GetFullPath(from).TrimEnd('\\', '/');
            if (string.Equals(full, f, StringComparison.OrdinalIgnoreCase))
            {
                return to;
            }
            if (full.Length > f.Length && full.StartsWith(f, StringComparison.OrdinalIgnoreCase) && full[f.Length] is '\\' or '/')
            {
                return to.TrimEnd('\\', '/') + full[f.Length..];
            }
        }
        catch (Exception e) when (e is ArgumentException or NotSupportedException or PathTooLongException)
        {
        }
        return path;
    }

    private static bool CaseOnly(string a, string b) =>
        OperatingSystem.IsWindows() && !string.Equals(a, b, StringComparison.Ordinal) && string.Equals(a, b, StringComparison.OrdinalIgnoreCase);
}
