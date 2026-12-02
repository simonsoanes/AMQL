using System.Security.Cryptography;
using System.Text.Json;

namespace Amql.Vindex3;

/// <summary>One integrity check result for one representation.</summary>
public sealed record IntegrityCheck(
    string Representation,
    bool Ok,
    string? Detail);

/// <summary>The full result of re-verifying a container's byte
/// equivalence (G4-style): every representation's payload hash and whole
/// segment hash are recomputed from disk and compared against the index.</summary>
public sealed record IntegrityReport(bool Ok, List<IntegrityCheck> Checks);

/// <summary>
/// An opened VINDEX3 container: <c>index.json</c> (root authority) plus,
/// when recorded, <c>system_graph.json</c> (semantic IR). Opening is
/// schema-gated and fails closed — an unreadable schema, a dangling
/// reference or a missing file is a typed error, never a guess.
///
/// The container is a stateless view (index + graph + root path): payload
/// segments are owned by <see cref="OperandStore"/> instances, each
/// mapping its own files so disposal of one store never affects another.
/// </summary>
public sealed class Vindex3Container : IDisposable
{
    public Vindex3Container(string root, Vindex3Index index, SystemGraph? graph)
    {
        Root = root;
        Index = index;
        Graph = graph;
    }

    public string Root { get; }
    public Vindex3Index Index { get; }
    public SystemGraph? Graph { get; }

    /// <summary>What a context extension changed as this container opened
    /// (empty without one).</summary>
    public IReadOnlyList<string> ContextNotes { get; private init; } = Array.Empty<string>();

    /// <param name="context">Runs the model at another context length than its
    /// own (see <see cref="ContextExtension"/>); null is
    /// <see cref="ContextExtension.Requested"/>, usually none. Only the graph in
    /// memory changes.</param>
    public static Vindex3Container Open(string root, ContextExtension? context = null)
    {
        context = ReferenceEquals(context, ContextExtension.AsTrained) ? null : context ?? ContextExtension.Requested;
        IReadOnlyList<string> contextNotes = Array.Empty<string>();
        var indexPath = Path.Combine(root, "index.json");
        if (!File.Exists(indexPath))
        {
            throw new ContainerException($"container '{root}' has no index.json");
        }

        Vindex3Index index;
        try
        {
            index = JsonSerializer.Deserialize<Vindex3Index>(File.ReadAllBytes(indexPath), ViJson.Options)
                    ?? throw new ContainerException($"container '{root}': index.json is empty");
        }
        catch (JsonException e)
        {
            throw new ContainerException($"container '{root}': malformed index.json: {e.Message}", e);
        }

        if (index.Version is < Vindex3Index.MinReadableSchema or > Vindex3Index.CurrentSchema)
        {
            throw new ContainerException(
                $"container '{root}': index schema {index.Version} is not readable " +
                $"(expected {Vindex3Index.MinReadableSchema}..{Vindex3Index.CurrentSchema})");
        }

        SystemGraph? graph = null;
        if (index.SystemGraph is { } graphPath)
        {
            var graphFile = Path.Combine(root, graphPath);
            if (!File.Exists(graphFile))
            {
                throw new ContainerException(
                    $"container '{root}': index references system graph '{graphPath}' but the file is missing");
            }
            try
            {
                var bytes = File.ReadAllBytes(graphFile);
                if (context is not null && System.Text.Json.Nodes.JsonNode.Parse(bytes) is System.Text.Json.Nodes.JsonObject tree)
                {
                    contextNotes = context.Apply(tree);
                    bytes = System.Text.Encoding.UTF8.GetBytes(tree.ToJsonString());
                }
                graph = JsonSerializer.Deserialize<SystemGraph>(bytes, ViJson.Options)
                        ?? throw new ContainerException($"container '{root}': {graphPath} is empty");
            }
            catch (JsonException e)
            {
                throw new ContainerException($"container '{root}': malformed {graphPath}: {e.Message}", e);
            }

            if (graph.Schema < 6 || graph.Schema > SystemGraph.CurrentSchema)
            {
                throw new ContainerException(
                    $"container '{root}': system graph schema {graph.Schema} is not supported " +
                    $"(expected 6..{SystemGraph.CurrentSchema})");
            }
        }

        var container = new Vindex3Container(root, index, graph) { ContextNotes = contextNotes };
        container.ValidateStructure();
        return container;
    }

    /// <summary>Coherence validation: every recorded reference resolves —
    /// index representations name known objects (when a graph exists),
    /// graph components/objects/edges resolve to each other, and every
    /// representation entry's segment file exists on disk.</summary>
    private void ValidateStructure()
    {
        if (Graph is null)
        {
            return; // no graph recorded: representation refs cannot be checked
        }

        var objectIds = new HashSet<string>(Graph.Objects.Select(o => o.Id), StringComparer.Ordinal);
        var componentIds = new HashSet<string>(Graph.Components.Select(c => c.Id), StringComparer.Ordinal);

        foreach (var (representationId, entry) in Index.Representations)
        {
            if (!objectIds.Contains(entry.Object))
            {
                throw new ContainerException(
                    $"representation '{representationId}' names object '{entry.Object}' which the system graph does not contain");
            }
            var segmentFile = Path.Combine(Root, entry.Segment);
            if (!File.Exists(segmentFile))
            {
                throw new ContainerException(
                    $"representation '{representationId}' points at '{entry.Segment}' but the file is missing");
            }
        }

        foreach (var obj in Graph.Objects)
        {
            if (!componentIds.Contains(obj.Component))
            {
                throw new ContainerException(
                    $"object '{obj.Id}' names component '{obj.Component}' which does not exist");
            }
        }

        foreach (var edge in Graph.Edges)
        {
            if (!componentIds.Contains(edge.ProducerComponent))
            {
                throw new ContainerException(
                    $"edge producer '{edge.ProducerComponent}' does not exist");
            }
            if (!componentIds.Contains(edge.ConsumerComponent))
            {
                throw new ContainerException(
                    $"edge consumer '{edge.ConsumerComponent}' does not exist");
            }
            if (!objectIds.Contains(edge.ConsumerObject))
            {
                throw new ContainerException(
                    $"edge consumer object '{edge.ConsumerObject}' does not exist");
            }
        }
    }

    /// <summary>The canonical representation id of an object: its first
    /// declared representation's encoding (<c>{object}@{encoding}</c>).</summary>
    public string CanonicalRepresentationId(string objectId)
    {
        var graph = Graph ?? throw new ContainerException("container records no system graph");
        var obj = graph.Object(objectId);
        if (obj.Representations.Count == 0)
        {
            throw new ContainerException($"object '{objectId}' declares no representations");
        }
        return $"{objectId}@{obj.Representations[0].Encoding}";
    }

    /// <summary>Re-verifies byte equivalence from disk alone: payload and
    /// whole-segment SHA-256s recomputed and compared against
    /// <c>index.representations</c>. A drifted checkpoint (source ≠
    /// recorded) and a corrupted container (encoded ≠ recorded) both fail
    /// here, though with different details.</summary>
    public IntegrityReport VerifyIntegrity()
    {
        var checks = new List<IntegrityCheck>();
        bool ok = true;
        var lengthBytes = new byte[8];

        foreach (var (representationId, entry) in Index.Representations)
        {
            var segmentFile = Path.Combine(Root, entry.Segment);
            if (!File.Exists(segmentFile))
            {
                checks.Add(new IntegrityCheck(representationId, false, "segment file missing"));
                ok = false;
                continue;
            }

            try
            {
                // A segment can exceed the 2 GiB single-array ceiling
                // (Qwen3.8-27B's decoder stack is 48 GB), so the hashes are
                // computed over streams, never over a whole-file buffer.
                using (var stream = File.OpenRead(segmentFile))
                {
                    int read = stream.ReadAtLeast(lengthBytes, lengthBytes.Length);
                    if (read != lengthBytes.Length)
                    {
                        checks.Add(new IntegrityCheck(representationId, false, "segment file truncated (header)"));
                        ok = false;
                        continue;
                    }

                    // Re-derive payload bounds from the segment header,
                    // exactly what the writer produced.
                    long headerLength = BitConverter.ToInt64(lengthBytes);
                    long payloadStart = checked(8 + headerLength);

                    string whole;
                    string payload;
                    using (var wholeStream = File.OpenRead(segmentFile))
                    {
                        whole = Convert.ToHexStringLower(SHA256.HashData(wholeStream));
                    }
                    using (var payloadStream = File.OpenRead(segmentFile))
                    {
                        payloadStream.Position = payloadStart;
                        payload = Convert.ToHexStringLower(SHA256.HashData(payloadStream));
                    }

                    bool wholeOk = whole == entry.SegmentSha256;
                    bool payloadOk = payload == entry.PayloadSha256;
                    if (!wholeOk || !payloadOk)
                    {
                        ok = false;
                        string wholeDetail = wholeOk ? "✓" : $"✗ (actual {whole})";
                        string payloadDetail = payloadOk ? "✓" : $"✗ (actual {payload})";
                        checks.Add(new IntegrityCheck(
                            representationId,
                            false,
                            $"segment_sha256 {wholeDetail} | payload_sha256 {payloadDetail}"));
                    }
                    else
                    {
                        checks.Add(new IntegrityCheck(representationId, true, null));
                    }
                }
            }
            catch (IOException e)
            {
                checks.Add(new IntegrityCheck(representationId, false, $"unreadable: {e.Message}"));
                ok = false;
            }
        }

        return new IntegrityReport(ok, checks);
    }

    /// <summary>Opens the operand store for this container: object id →
    /// representation → segment → tensor resolution, with segments opened
    /// lazily and cached. The returned store is independent of this
    /// container and must be disposed by the caller.</summary>
    public OperandStore CreateOperandStore() => new(this);

    /// <summary>Opens a segment file at a container-relative path. Every
    /// caller receives its own mapping (the store caches per-store);
    /// disposal is the caller's.
    /// </summary>
    internal SegmentFile OpenSegment(string relativePath) =>
        SegmentFile.Open(System.IO.Path.Combine(Root, relativePath));

    /// <summary>Bytes the whole container would take widened to f32, from
    /// the segment headers alone: what a resident f32 session would hold.</summary>
    public long WidenedF32Bytes()
    {
        long total = 0;
        foreach (var entry in Index.Representations.Values)
        {
            using var segment = OpenSegment(entry.Segment);
            foreach (var tensor in segment.Header.Tensors)
            {
                long elements = 1;
                foreach (var dim in tensor.Shape)
                {
                    elements = checked(elements * dim);
                }
                total = checked(total + elements * 4);
            }
        }
        return total;
    }

    public void Dispose()
    {
        // Stateless view: there is nothing to release. Operand stores own
        // and dispose their own segment mappings.
    }
}