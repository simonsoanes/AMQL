using System.Security.Cryptography;
using System.Text;
using Amql.MicroModel;

namespace Amql.MicroModel.Tests;

// Ported from Ariadne.Onnx.Tests (ContentAddressedArtifactCacheTests, MicroModelProviderTests).

internal sealed class TempDir : IDisposable
{
    public TempDir() => Directory.CreateDirectory(Path);

    public string Path { get; } = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "amql-micromodel-tests", Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try
        {
            Directory.Delete(Path, recursive: true);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }
}

public class ContentAddressedArtifactCacheTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    [Fact]
    public void Admit_CorrectSha_WritesContentAddressedFile_AndReadsBack()
    {
        var cache = new ContentAddressedArtifactCache(_dir.Path);
        var payload = Encoding.UTF8.GetBytes("weights-v1");
        string sha = ContentAddressedArtifactCache.ComputeSha256Hex(payload);
        Assert.True(cache.Admit("reflex.form_fill", sha, payload));
        Assert.EndsWith($"reflex.form_fill{Path.DirectorySeparatorChar}{sha}.bin", cache.ArtifactPath("reflex.form_fill", sha));
        Assert.Equal(CacheEntryStatus.Hit, cache.TryRead("reflex.form_fill", sha, out var bytes));
        Assert.Equal(payload, bytes);
    }

    [Fact]
    public void Admit_ShaMismatch_RejectsAndKeepsNothing()
    {
        var cache = new ContentAddressedArtifactCache(_dir.Path);
        string wrong = ContentAddressedArtifactCache.ComputeSha256Hex(Encoding.UTF8.GetBytes("something-else"));
        Assert.False(cache.Admit("m", wrong, Encoding.UTF8.GetBytes("weights-v1")));
        Assert.Equal(CacheEntryStatus.Miss, cache.TryRead("m", wrong, out _));
    }

    [Fact]
    public void Read_TamperedFile_IsDeleted_AndReportedAsChecksumMismatch()
    {
        var cache = new ContentAddressedArtifactCache(_dir.Path);
        var payload = Encoding.UTF8.GetBytes("weights-v1");
        string sha = ContentAddressedArtifactCache.ComputeSha256Hex(payload);
        cache.Admit("m", sha, payload);
        File.WriteAllText(cache.ArtifactPath("m", sha), "tampered");
        Assert.Equal(CacheEntryStatus.ChecksumMismatch, cache.TryRead("m", sha, out _));
        Assert.False(File.Exists(cache.ArtifactPath("m", sha)));
    }

    [Fact]
    public void Admit_UpdatesManifest()
    {
        var cache = new ContentAddressedArtifactCache(_dir.Path);
        var payload = Encoding.UTF8.GetBytes("weights-v2");
        string sha = ContentAddressedArtifactCache.ComputeSha256Hex(payload);
        cache.Admit("m.key", sha, payload);
        var manifest = cache.ReadManifest("m.key");
        Assert.NotNull(manifest);
        Assert.Equal("m.key", manifest.ModelKey);
        Assert.Equal(sha, manifest.Sha256);
        Assert.Equal(payload.Length, manifest.Bytes);
    }

    [Fact]
    public void ReadManifest_Absent_IsNull() => Assert.Null(new ContentAddressedArtifactCache(_dir.Path).ReadManifest("never-registered"));

    [Fact]
    public void ModelKey_CannotEscapeCacheRoot()
    {
        var cache = new ContentAddressedArtifactCache(_dir.Path);
        var payload = new byte[] { 1, 2, 3 };
        string sha = ContentAddressedArtifactCache.ComputeSha256Hex(payload);
        Assert.True(cache.Admit("../../etc/passwd", sha, payload));
        Assert.StartsWith(Path.GetFullPath(_dir.Path), Path.GetFullPath(cache.ArtifactPath("../../etc/passwd", sha)));
    }

    [Fact]
    public void Sha256_IsCaseInsensitive()
    {
        var payload = new byte[] { 9, 9 };
        string upper = Convert.ToHexString(SHA256.HashData(payload));
        var cache = new ContentAddressedArtifactCache(_dir.Path);
        Assert.True(cache.Admit("m", upper, payload));
        Assert.Equal(CacheEntryStatus.Hit, cache.TryRead("m", upper, out _));
    }
}

public class MicroModelProviderTests : IDisposable
{
    private readonly TempDir _dir = new();
    private readonly ContentAddressedArtifactCache _cache;
    private readonly StubMaterializer _materializer = new();
    private DateTime _now = new(2026, 8, 23, 12, 0, 0, DateTimeKind.Utc);

    public MicroModelProviderTests() => _cache = new ContentAddressedArtifactCache(_dir.Path);

    public void Dispose() => _dir.Dispose();

    private MicroModelProvider NewProvider() => new(_cache, _materializer, () => _now);

    [Fact]
    public void Unregistered_IsUnavailable_ArtifactNotFound()
    {
        var h = NewProvider().TryGet("unknown");
        Assert.NotNull(h);
        Assert.False(h.IsResolved);
        Assert.Equal(UnavailableReason.ArtifactNotFound, h.Reason);
    }

    [Fact]
    public void Inline_Resolves_AndCachesTheHandle()
    {
        var p = NewProvider();
        p.Register(Descriptors.Gate("test.model"));
        var first = p.TryGet("test.model");
        var second = p.TryGet("test.model");
        Assert.True(first!.IsResolved);
        Assert.Equal(1, _materializer.Calls);
        Assert.Same(first, second);
    }

    [Fact]
    public void ArtifactBacked_ReadsFromTheCache()
    {
        var payload = Encoding.UTF8.GetBytes("weights");
        string sha = ContentAddressedArtifactCache.ComputeSha256Hex(payload);
        _cache.Admit("test.model", sha, payload);
        var p = NewProvider();
        p.Register(Descriptors.Gate("test.model", sha: sha));
        Assert.True(p.TryGet("test.model")!.IsResolved);
        Assert.Equal(payload, _materializer.LastArtifactBytes);
    }

    [Fact]
    public void ArtifactMissing_IsUnavailable_ArtifactNotFound()
    {
        var p = NewProvider();
        p.Register(Descriptors.Gate("test.model", sha: new string('0', 64)));
        Assert.Equal(UnavailableReason.ArtifactNotFound, p.TryGet("test.model")!.Reason);
    }

    [Fact]
    public void ArtifactTampered_IsUnavailable_ChecksumFail()
    {
        var payload = Encoding.UTF8.GetBytes("weights");
        string sha = ContentAddressedArtifactCache.ComputeSha256Hex(payload);
        _cache.Admit("test.model", sha, payload);
        File.WriteAllText(_cache.ArtifactPath("test.model", sha), "tampered");
        var p = NewProvider();
        p.Register(Descriptors.Gate("test.model", sha: sha));
        Assert.Equal(UnavailableReason.ArtifactChecksumFail, p.TryGet("test.model")!.Reason);
    }

    [Fact]
    public void MaterializerThrows_IsUnavailable_LoaderError()
    {
        _materializer.FailNext = true;
        var p = NewProvider();
        p.Register(Descriptors.Gate("test.model"));
        Assert.Equal(UnavailableReason.LoaderError, p.TryGet("test.model")!.Reason);
    }

    [Fact]
    public void VersionMismatch_IsUnavailable()
    {
        var p = NewProvider();
        p.Register(Descriptors.Gate("test.model", version: 3));
        Assert.Equal(UnavailableReason.ArtifactNotFound, p.TryGet("test.model", version: 2)!.Reason);
    }

    [Fact]
    public void Stale_BeyondTheBound_IsUnavailable_Stale()
    {
        var p = NewProvider();
        p.Register(Descriptors.Gate("test.model", maxStalenessHours: 24));
        _now = _now.AddHours(25);
        Assert.Equal(UnavailableReason.Stale, p.TryGet("test.model")!.Reason);
    }

    [Fact]
    public void Register_ResetsStaleness_AndSwapsTheHandle()
    {
        var p = NewProvider();
        p.Register(Descriptors.Gate("test.model", maxStalenessHours: 24));
        var first = p.TryGet("test.model");
        _now = _now.AddHours(30);
        p.Register(Descriptors.Gate("test.model", version: 2, maxStalenessHours: 24));
        var second = p.TryGet("test.model");
        Assert.True(second!.IsResolved);
        Assert.NotSame(first, second);
        Assert.Equal(2, second.Model!.Descriptor.Version);
    }

    [Fact]
    public void EnsureLatest_RebuildsTheHandle()
    {
        var p = NewProvider();
        p.Register(Descriptors.Gate("test.model"));
        var first = p.TryGet("test.model");
        Assert.True(p.EnsureLatest("test.model"));
        var second = p.TryGet("test.model");
        Assert.True(second!.IsResolved);
        Assert.NotSame(first, second);
        Assert.Equal(2, _materializer.Calls);
        Assert.False(p.EnsureLatest("unknown"));
    }

    [Fact]
    public void Acquire_SchemaMismatch_IsUnavailable_NeverAdapted()
    {
        var p = NewProvider();
        p.Register(Descriptors.Gate("test.model", schemaHash: "abc123"));
        Assert.Equal(UnavailableReason.SchemaMismatch, p.Acquire("test.model", "deadbeef").Reason);
        Assert.True(p.Acquire("test.model", "abc123").IsResolved);
        Assert.Equal(0 + 1, _materializer.Calls);
    }

    private sealed class StubMaterializer : IMicroModelMaterializer
    {
        public int Calls { get; private set; }
        public byte[]? LastArtifactBytes { get; private set; }
        public bool FailNext { get; set; }

        public IMicroModel Materialize(MicroModelDescriptor descriptor, byte[]? artifactBytes)
        {
            if (FailNext)
            {
                FailNext = false;
                throw new InvalidOperationException("simulated load failure");
            }
            Calls++;
            LastArtifactBytes = artifactBytes;
            return new StubModel(descriptor);
        }
    }

    private sealed class StubModel(MicroModelDescriptor descriptor) : IMicroModel
    {
        public MicroModelDescriptor Descriptor { get; } = descriptor;
        public MicroModelPrediction Predict(ReadOnlySpan<float> features) => new(0.5f, null, false, 0.5f, 0);
    }
}
