using System.Text.Json.Nodes;
using Amql.Server;

namespace Amql.Tests;

/// <summary>Backups into a folder and provisioning from one (docs/provisioning.md): copied by size and date only,
/// nothing deleted, a manifest a provisioned start reads back as a --config file.</summary>
public sealed class ProvisioningTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private string At(params string[] parts) => Path.Combine([_dir.Path, .. parts]);

    private static void Write(string path, string text, DateTime modified)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, text);
        File.SetLastWriteTimeUtc(path, modified);
    }

    [Fact]
    public async Task Backup_Then_Provision_Copies_By_Date_And_Keeps_Extra_Files()
    {
        var old = new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
        Write(At("src", "m1", "index.json"), "{}", old);
        Write(At("src", "m1", "segments", "a.bin"), "AAAA", old);
        Write(At("src", "m1", "kv-cache", "page.bin"), "host state", old);
        var spec = new ConfiguredModel("m1", At("src", "m1"), null, new ModelDefaults(Think: true));

        var first = Provisioning.Backup([(spec, true)], ["--kv-format", "nvfp4"], At("bk"));
        Assert.Equal(2, first.Files);            // kv-cache left out
        Assert.Equal(2, first.Copied);
        Write(At("bk", "stray.txt"), "kept", old);

        // Unchanged: nothing copied. A newer source file: copied again, the backup's extra file left alone.
        Assert.Equal(0, Provisioning.Backup([(spec, true)], [], At("bk")).Copied);
        Write(At("src", "m1", "segments", "a.bin"), "BBBB", old.AddDays(1));
        var again = Provisioning.Backup([(spec, true)], ["--kv-format", "nvfp4"], At("bk"));
        Assert.Equal(1, again.Copied);
        Assert.Equal("BBBB", File.ReadAllText(At("bk", "m1", "segments", "a.bin")));
        Assert.True(File.Exists(At("bk", "stray.txt")));

        var got = await Provisioning.ProvisionAsync(At("bk"), null, At("node"), _ => { });
        Assert.Equal(["--kv-format", "nvfp4"], got.ServerArgs);
        Assert.Empty(got.NotWanted);
        Provisioning.Backup([(spec, false)], [], At("bk"));
        Assert.Equal(["m1"], (await Provisioning.ProvisionAsync(At("bk"), null, At("node"), _ => { })).NotWanted);
        var models = ServerConfig.Read(got.ConfigFile);
        Assert.Equal("m1", Assert.Single(models).Id);
        Assert.Equal(Path.GetFullPath(At("node", "m1")), models[0].Path);
        Assert.True(models[0].Defaults.Think);
        Assert.Equal("BBBB", File.ReadAllText(At("node", "m1", "segments", "a.bin")));
        Assert.Equal(old.AddDays(1), File.GetLastWriteTimeUtc(At("node", "m1", "segments", "a.bin")));
    }

    [Fact]
    public async Task A_Manifest_Path_Outside_Its_Folder_Is_Refused()
    {
        Directory.CreateDirectory(At("bk"));
        File.WriteAllText(At("bk", Provisioning.ManifestName), new JsonObject
        {
            ["version"] = 1,
            ["models"] = new JsonArray(),
            ["files"] = new JsonArray(new JsonObject { ["path"] = "../escape.bin", ["size"] = 1, ["modified"] = "2026-01-01T00:00:00Z" }),
        }.ToJsonString());
        await Assert.ThrowsAsync<InvalidDataException>(() => Provisioning.ProvisionAsync(At("bk"), null, At("node"), _ => { }));
    }

    [Fact]
    public void Portable_Args_Leave_Out_Host_Paths_And_Secrets()
    {
        Assert.Equal(["--think", "--kv-format", "nvfp4"],
            Provisioning.PortableArgs(["--model", "x", "--think", "--api-key", "s", "--kv-format", "nvfp4", "--state", "f"]));
    }
}
