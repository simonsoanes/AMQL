using System.Collections.ObjectModel;
using Amql.Gui.Services;
using Terminal.Gui.Input;
using Terminal.Gui.ViewBase;
using Terminal.Gui.Views;

namespace Amql.Gui.Tui;

// The Peers tab, the terminal twin of the desktop Server page's Peers card (docs/server.md, "Peers"): the list as
// the running server reports it, with each peer's reachability and build; a add, Del remove, Save sends the list to
// the server (which keeps it in its state file) and reads it back. Nothing is kept on this computer. The logic is
// PeersModel's, shared with the desktop pages.
internal sealed partial class ServerPageTui
{
    private readonly PeersModel _peers = new(() => ServerController.Instance.IsRunning ? ServerClient.ForRunningServer() : null);
    private readonly Label _peersSummary = new() { X = 0, Y = 0, Width = Dim.Fill(), Height = 3 };
    private readonly ListView _peerList = new() { X = 0, Y = 4, Width = Dim.Fill(), Height = Dim.Fill(3) };
    private readonly ObservableCollection<string> _peerRows = new();
    private readonly List<string?> _peerUrls = new();
    private readonly Label _peersMessage = new() { X = 0, Y = Pos.AnchorEnd(2), Width = Dim.Fill() };

    private View BuildPeersTab()
    {
        var tab = new View { Title = "_Peers", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _peerList.SetSource(_peerRows);
        TuiKit.OnLetter(_peerList, 'a', AddPeer);
        _peerList.KeyDown += (_, key) =>
        {
            if (key == Key.Delete)
            {
                key.Handled = true;
                RemovePeer();
            }
        };
        tab.Add(_peersSummary,
            new Label { Text = "Peers as the server holds them (a add · Del remove · Save sends the list to the server)", X = 0, Y = 3, Width = Dim.Fill() },
            _peerList, _peersMessage);
        var buttons = new View { X = 0, Y = Pos.AnchorEnd(1), Width = Dim.Fill(), Height = 1 };
        var add = TuiKit.Button("Add", AddPeer, 0, 0);
        var save = TuiKit.Button("Save", () => TuiKit.GuardAsync(() => _peers.SaveAsync()), Pos.Right(add) + 1, 0);
        var revert = TuiKit.Button("Revert", _peers.Revert, Pos.Right(save) + 1, 0);
        var reset = TuiKit.Button("Use start settings", ResetPeers, Pos.Right(revert) + 3, 0);
        var refresh = TuiKit.Button("Refresh", () => TuiKit.GuardAsync(() => _peers.RefreshAsync()), Pos.Right(reset) + 3, 0);
        buttons.Add(add, save, revert, reset, refresh);
        tab.Add(buttons);
        _peers.Changed += RenderPeers;
        ServerController.Instance.PropertyChanged += (_, e) =>
        {
            if (e.PropertyName == nameof(ServerController.State))
            {
                TuiKit.GuardAsync(() => _peers.RefreshAsync());
            }
        };
        RenderPeers();
        TuiKit.GuardAsync(() => _peers.RefreshAsync());
        return tab;
    }

    private void RenderPeers()
    {
        _peersSummary.Text = _peers.Summary;
        int? keep = _peerList.SelectedItem;
        _peerRows.Clear();
        _peerUrls.Clear();
        foreach (var (url, status) in _peers.Rows)
        {
            string mark = status?.Reachable switch { true => "●", false => "✖", _ => "○" };
            _peerRows.Add($"{mark} {url,-36} {PeersModel.StatusText(status)}");
            _peerUrls.Add(url);
        }
        if (_peerRows.Count == 0)
        {
            _peerRows.Add(_peers.Node is null ? "  –" : "  None. Add a peer's base URL, such as http://10.0.0.3:8010.");
            _peerUrls.Add(null);
        }
        if (keep is { } k)
        {
            _peerList.SelectedItem = Math.Min(k, _peerRows.Count - 1);
        }
        _peersMessage.Text = _peers.Busy ? "Asking the server…"
            : _peers.Message ?? (_peers.Dirty ? "Changed here, not saved: Save sends the list to the server, Revert throws the changes away." : "");
    }

    private void AddPeer()
    {
        if (!_peers.CanChange)
        {
            TuiKit.Say(_peers.Node?.Reason ?? _peers.Error ?? "The server's peers cannot be changed now.");
            return;
        }
        if (TuiKit.Ask("Add a peer", "Base URL", "http://", help: "Another amql-server, such as http://10.0.0.3:8010. Save sends the list to the server.") is not { } text)
        {
            return;
        }
        if (_peers.Add(text) is { } problem)
        {
            TuiKit.Say(problem);
        }
    }

    private void RemovePeer()
    {
        if (_peerList.SelectedItem is { } i && i >= 0 && i < _peerUrls.Count && _peerUrls[i] is { } url && _peers.CanChange)
        {
            _peers.Remove(url);
        }
    }

    private void ResetPeers()
    {
        if (_peers.Node is not { Source: "state" } n)
        {
            TuiKit.Say("The server already uses its start settings' peers.");
            return;
        }
        string to = n.Start.Count == 0 ? "no peers" : string.Join(", ", n.Start);
        if (TuiKit.Confirm("Peers", $"Forget the peers saved on the server and use its start settings' list ({to}) again?", "_Reset", "_Cancel"))
        {
            TuiKit.GuardAsync(() => _peers.ResetAsync());
        }
    }
}
