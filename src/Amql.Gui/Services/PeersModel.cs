namespace Amql.Gui.Services;

/// <summary>
/// A server's peers for a page (docs/server.md, "Peers"), shared by the Server page, a remote server's page and the
/// terminal view: the list is read from the node (<c>GET /amql/peers</c>) and nothing is kept on this computer. Add and
/// Remove change a draft only; <see cref="SaveAsync"/> sends it (<c>PUT</c>), and the page then shows what the node
/// answers, never the draft. <see cref="ResetAsync"/> asks the node to go back to its start settings' list. No UI.
/// </summary>
public sealed class PeersModel
{
    private readonly Func<ServerClient?> _client;
    private readonly List<string> _draft = new();
    private bool _busy;
    private bool _edited;

    /// <param name="client">The server to ask; null while it does not run.</param>
    public PeersModel(Func<ServerClient?> client) => _client = client;

    /// <summary>Raised after every change of what the page shows.</summary>
    public event Action? Changed;

    /// <summary>The list as the node last reported it; null before the first answer or when it did not answer.</summary>
    public ServerPeers? Node { get; private set; }

    /// <summary>Why the list cannot be shown: no answer, an older build without the route, or the node's refusal.</summary>
    public string? Error { get; private set; }

    /// <summary>The outcome of the last Save or Reset, for a line under the list.</summary>
    public string? Message { get; private set; }

    public bool MessageIsError { get; private set; }

    public bool Busy => _busy;

    /// <summary>The list being edited: the node's until Add or Remove changes it.</summary>
    public IReadOnlyList<string> Draft => _draft;

    /// <summary>The draft differs from the node's list.</summary>
    public bool Dirty => _edited && (Node is not { } n || !_draft.SequenceEqual(n.Peers.Select(p => p.Url), StringComparer.OrdinalIgnoreCase));

    /// <summary>The node lets its list be changed (it keeps a state file).</summary>
    public bool CanChange => Node is { CanChange: true };

    /// <summary>The draft's rows with what the node said of each: a peer the node does not hold yet has no status.</summary>
    public IReadOnlyList<(string Url, PeerStatus? Status)> Rows =>
        _draft.Select(u => (u, Node?.Peers.FirstOrDefault(p => string.Equals(p.Url, u, StringComparison.OrdinalIgnoreCase)))).ToList();

    /// <summary>One line on where the node's list comes from and what Reset returns to.</summary>
    public string Summary
    {
        get
        {
            if (Node is not { } n)
            {
                return Error ?? "Reading the server's peers…";
            }
            string text = n.Peers.Count == 0
                ? $"No peers ({PeersJson.SourceText(n.Source)})."
                : $"{n.Peers.Count} peer{(n.Peers.Count == 1 ? "" : "s")}, {PeersJson.SourceText(n.Source)}.";
            if (n.Source == "state")
            {
                text += n.Start.Count == 0
                    ? " Reset returns to none (its start settings give none)."
                    : $" Reset returns to its start settings' {string.Join(", ", n.Start)} ({PeersJson.SourceText(n.StartSource)}).";
            }
            if (!n.CanChange)
            {
                text += " " + (n.Reason ?? "This server cannot change its peers at run time.");
            }
            return text;
        }
    }

    /// <summary>Reads the node's list; the draft follows it unless it has unsaved changes.</summary>
    public async Task RefreshAsync(bool probe = true, CancellationToken cancel = default)
    {
        if (_client() is not { } client)
        {
            Node = null;
            Error = "The server is not running.";
            _draft.Clear();
            Changed?.Invoke();
            return;
        }
        var r = await client.GetPeersAsync(probe, cancel);
        Take(r, keepDraft: true);
    }

    /// <summary>Adds an address to the draft: http:// is added when no scheme is given. The problem, or null.</summary>
    public string? Add(string text)
    {
        if (RemoteServer.NormalizeUrl(text, out string? problem) is not { } url)
        {
            return problem;
        }
        if (_draft.Contains(url, StringComparer.OrdinalIgnoreCase))
        {
            return $"{url} is already on the list.";
        }
        if (Node is { } n && _draft.Count >= n.Max)
        {
            return $"A server takes at most {n.Max} peers.";
        }
        _draft.Add(url);
        _edited = true;
        Message = null;
        Changed?.Invoke();
        return null;
    }

    public void Remove(string url)
    {
        if (_draft.RemoveAll(u => string.Equals(u, url, StringComparison.OrdinalIgnoreCase)) > 0)
        {
            _edited = true;
            Message = null;
            Changed?.Invoke();
        }
    }

    /// <summary>Throws away the draft's changes: the node's list again.</summary>
    public void Revert()
    {
        _draft.Clear();
        _draft.AddRange(Node?.Peers.Select(p => p.Url) ?? []);
        _edited = false;
        Message = null;
        Changed?.Invoke();
    }

    /// <summary>Sends the draft (<c>PUT /amql/peers</c>), then shows the node's answer. True when the node took it.</summary>
    public async Task<bool> SaveAsync(CancellationToken cancel = default)
    {
        if (_client() is not { } client || _busy)
        {
            return false;
        }
        _busy = true;
        Changed?.Invoke();
        try
        {
            var r = await client.PutPeersAsync(_draft.ToList(), cancel);
            if (!r.Ok)
            {
                Say(r.RouteMissing ? "This server's build predates changing peers from here: update it first." : r.Error!, error: true);
                return false;
            }
            Say("Saved by the server.", error: false);
            // Read again rather than trust the draft: what the page shows is what the node holds.
            var again = await client.GetPeersAsync(probe: true, cancel);
            Take(again.Ok ? again : r, keepDraft: false);
            return true;
        }
        finally
        {
            _busy = false;
            Changed?.Invoke();
        }
    }

    /// <summary><c>DELETE /amql/peers</c>: the node goes back to its start settings' list.</summary>
    public async Task<bool> ResetAsync(CancellationToken cancel = default)
    {
        if (_client() is not { } client || _busy)
        {
            return false;
        }
        _busy = true;
        Changed?.Invoke();
        try
        {
            var r = await client.ResetPeersAsync(cancel);
            if (!r.Ok)
            {
                Say(r.Error!, error: true);
                return false;
            }
            Say("The server went back to its start settings' peers.", error: false);
            Take(r, keepDraft: false);
            return true;
        }
        finally
        {
            _busy = false;
            Changed?.Invoke();
        }
    }

    private void Say(string message, bool error)
    {
        Message = message;
        MessageIsError = error;
    }

    private void Take(ApiResult<ServerPeers> r, bool keepDraft)
    {
        bool keep = keepDraft && _edited;
        if (!r.Ok)
        {
            Error = r.RouteMissing ? "This server's build predates peers set from here: update it to see and change them."
                : r.Status == 0 ? $"No answer: {r.Error}" : r.Error;
            Node = null;
            if (!keep)
            {
                _draft.Clear();
            }
            Changed?.Invoke();
            return;
        }
        Node = r.Value;
        Error = null;
        if (!keep)
        {
            _draft.Clear();
            _draft.AddRange(Node!.Peers.Select(p => p.Url));
            _edited = false;
        }
        Changed?.Invoke();
    }

    /// <summary>A peer's state in a few words: reachable with its build and models, or why not.</summary>
    public static string StatusText(PeerStatus? s) => s switch
    {
        null => "not saved yet",
        { Reachable: true } => string.Join(" · ", new[]
        {
            "reachable",
            s.Build ?? "",
            s.Models.Count == 0 ? "no models" : string.Join(", ", s.Models),
        }.Where(x => x.Length > 0)),
        { Reachable: false } => "unreachable" + (s.Error is { } e ? ": " + e : ""),
        _ => "not probed",
    };
}
