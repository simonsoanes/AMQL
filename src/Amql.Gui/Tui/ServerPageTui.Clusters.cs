// TextView is marked obsolete in favour of a separate editor package; it is still the text area Terminal.Gui ships.
#pragma warning disable CS0618
using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Globalization;
using Amql.Gui.Services;
using Terminal.Gui.Input;
using Terminal.Gui.ViewBase;
using Terminal.Gui.Views;

namespace Amql.Gui.Tui;

// The Clusters tab (docs/tensor-parallel.md, "The GUI"), the terminal twin of the desktop page's Clusters
// card: the other servers and their probe, the models that run across servers with their state and
// actions, this server's part (This server…), and Run across servers from the Models tab ('c').
// The logic is ClusterModel's, shared with the desktop page.
internal sealed partial class ServerPageTui
{
    private readonly ClusterModel _cluster = Clusters.Current;
    private readonly Label _clusterState = new() { X = 0, Y = 0, Width = Dim.Fill(), Height = 2 };
    private readonly ListView _serverList = new() { X = 0, Y = 3, Width = Dim.Fill(), Height = 5 };
    private readonly ObservableCollection<string> _serverRows = new();
    private readonly Label _probeNote = new() { X = 0, Y = 8, Width = Dim.Fill() };
    private readonly ListView _distributedList = new() { X = 0, Y = 11, Width = Dim.Fill(), Height = Dim.Fill(3) };
    private readonly ObservableCollection<string> _distributedRows = new();
    private readonly List<string?> _distributedIds = new();
    private readonly Label _clusterAction = new() { X = 0, Y = Pos.AnchorEnd(2), Width = Dim.Fill() };
    private object? _clusterTimer;
    private bool _wasRunning;

    private View BuildClustersTab()
    {
        var tab = new View { Title = "_Clusters", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _serverList.SetSource(_serverRows);
        _distributedList.SetSource(_distributedRows);
        TuiKit.OnLetter(_serverList, 'a', AddClusterServer);
        _serverList.Accepting += (_, e) =>
        {
            e.Handled = true;
            EditClusterServer();
        };
        _serverList.KeyDown += (_, key) =>
        {
            if (key == Key.Delete)
            {
                key.Handled = true;
                RemoveClusterServer();
            }
        };
        _distributedList.Accepting += (_, e) =>
        {
            e.Handled = true;
            DistributedActions();
        };
        tab.Add(_clusterState,
            new Label { Text = "Other servers (Enter edit · a add · Del remove)", X = 0, Y = 2, Width = Dim.Fill() },
            _serverList, _probeNote,
            new Label { Text = "Models across servers (Enter for its actions)", X = 0, Y = 10, Width = Dim.Fill() },
            _distributedList, _clusterAction);

        var buttons = new View { X = 0, Y = Pos.AnchorEnd(1), Width = Dim.Fill(), Height = 1 };
        var add = TuiKit.Button("Add server", AddClusterServer, 0, 0);
        var probe = TuiKit.Button("Probe", () => TuiKit.GuardAsync(() => _cluster.ProbeAsync()), Pos.Right(add) + 1, 0);
        var retry = TuiKit.Button("Retry now", () => RunDistributedAction(_cluster.RetryAsync), Pos.Right(probe) + 3, 0);
        var local = TuiKit.Button("Run locally", () => RunDistributedAction(_cluster.RunLocallyAsync,
            "It is unloaded now (its shards released on every server) and loads on this server alone at its next request."), Pos.Right(retry) + 1, 0);
        var unload = TuiKit.Button("Unload", () => RunDistributedAction(_cluster.UnloadAsync), Pos.Right(local) + 1, 0);
        var self = TuiKit.Button("This server…", EditThisServer, Pos.Right(unload) + 3, 0);
        buttons.Add(add, probe, retry, local, unload, self);
        tab.Add(buttons);

        _cluster.Changed += RenderClusters;
        ServerController.Instance.PropertyChanged += OnServerChangedForClusters;
        RenderClusters();
        return tab;
    }

    private void OnServerChangedForClusters(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName == nameof(ServerController.State))
        {
            UpdateClusterPolling(shown: _clusterTimer is not null || _shown);
        }
    }

    private bool _shown;

    /// <summary>Polls once a second (the Monitor's rate) while the page shows and a server answers; a server just come up is probed once.</summary>
    private void UpdateClusterPolling(bool shown)
    {
        _shown = shown;
        bool running = ServerController.Instance.IsRunning;
        if (shown && running)
        {
            _clusterTimer ??= TuiKit.App.AddTimeout(TimeSpan.FromSeconds(1), () =>
            {
                TuiKit.GuardAsync(() => _cluster.RefreshAsync());
                return true;
            });
            TuiKit.GuardAsync(() => _cluster.RefreshAsync());
            if (!_wasRunning)
            {
                TuiKit.GuardAsync(() => _cluster.ProbeAsync());
            }
        }
        else
        {
            StopClusterPolling();
            if (!running)
            {
                TuiKit.GuardAsync(() => _cluster.RefreshAsync());
            }
        }
        _wasRunning = running;
    }

    private void StopClusterPolling()
    {
        if (_clusterTimer is not null)
        {
            TuiKit.App.RemoveTimeout(_clusterTimer);
            _clusterTimer = null;
        }
    }

    private void RenderClusters()
    {
        bool running = ServerController.Instance.IsRunning;
        var info = _cluster.Info;
        _clusterState.Text = (_cluster.Unavailable ?? _cluster.RefreshError ?? (info is null
            ? "Reading the server's clusters…"
            : (info.Listening is { } l ? $"This server accepts cluster joins on {l}" : "This server accepts no cluster joins")
              + (info.Keys.Count == 0 ? " · no cluster key set" : $" · keys: {string.Join(", ", info.Keys)}")
              + (info.Memberships.Count == 0 ? "" : "\nHolds shares for others: " + string.Join("; ", info.Memberships.Select(m =>
                  $"{m.Model} for {m.Coordinator ?? "another server"}" + (m.BytesHeld is { } b ? " " + ClusterModel.Share(b, m.Capacity) : ""))))));

        int? keepServer = _serverList.SelectedItem;
        _serverRows.Clear();
        var servers = _cluster.Settings.Servers;
        if (servers.Count == 0)
        {
            _serverRows.Add("  No other servers yet: Add server, by the address it accepts cluster joins on (its --cluster-listen).");
        }
        int width = Math.Clamp(servers.Select(s => s.Label.Length).DefaultIfEmpty(8).Max() + 1, 8, 28);
        foreach (var s in servers)
        {
            var p = _cluster.Summarize(s.Address);
            string mark = p.Good switch { true => "●", false => "✖", _ => "○" };
            _serverRows.Add($"{mark} {TuiKit.Shorten(s.Label, width).PadRight(width)} {s.Address,-22} " +
                            string.Join(" · ", new[] { p.Status, p.Build, p.Device, p.Free }.Where(x => x.Length > 0)));
        }
        if (keepServer is { } k && _serverRows.Count > 0)
        {
            _serverList.SelectedItem = Math.Min(k, _serverRows.Count - 1);
        }
        _probeNote.Text = _cluster.ProbeUnsupported is { } none
            ? none + ": reachability, build and memory cannot be shown; running across servers still works."
            : _cluster.ProbeError is { } error ? "Probe: " + error
            : !running && !_cluster.ProbeFromHere && servers.Count > 0 ? "The probe runs from that server: start it to see the others' state."
            : _cluster.Probing ? "Asking the servers…" : "";

        int? keepModel = _distributedList.SelectedItem;
        _distributedRows.Clear();
        _distributedIds.Clear();
        var now = DateTimeOffset.Now;
        foreach (var m in _cluster.Distributed)
        {
            string mark = ClusterModel.Tone(m.Cluster!.State) switch { "good" => "●", "warn" => "◐", "bad" => "✖", _ => "○" };
            _distributedRows.Add($"{mark} {m.Id}  {ClusterModel.StateText(m, now)}");
            _distributedIds.Add(m.Id);
            foreach (var n in m.Cluster.Nodes)
            {
                _distributedRows.Add("    " + _cluster.NodeText(n));
                _distributedIds.Add(m.Id);
            }
        }
        if (_distributedRows.Count == 0)
        {
            _distributedRows.Add(_cluster.Unavailable is null
                ? "  None. On the Models tab, pick a chat model and press c (Across) to run it across servers."
                : "  None shown: " + _cluster.Unavailable);
            _distributedIds.Add(null);
        }
        if (keepModel is { } km)
        {
            _distributedList.SelectedItem = Math.Min(km, _distributedRows.Count - 1);
        }
    }

    private string? SelectedDistributed =>
        _distributedList.SelectedItem is { } i && i >= 0 && i < _distributedIds.Count ? _distributedIds[i] : null;

    private void RunDistributedAction(Func<string, CancellationToken, Task<ActionOutcome>> action, string? confirm = null)
    {
        if (SelectedDistributed is not { } id)
        {
            TuiKit.Say("Pick a model in the list of models across servers.");
            return;
        }
        if (confirm is not null && !TuiKit.Confirm("Run locally", $"Run {id} on this server alone again?\n\n{confirm}", "_Run locally", "_Cancel"))
        {
            return;
        }
        TuiKit.GuardAsync(async () =>
        {
            _clusterAction.Text = $"{id}: working…";
            var outcome = await action(id, CancellationToken.None);
            _clusterAction.Text = outcome.Message;
            if (!outcome.Ok)
            {
                TuiKit.Error(id, outcome.Message);
            }
        });
    }

    private void DistributedActions()
    {
        if (SelectedDistributed is null)
        {
            return;
        }
        switch (TuiKit.Choose(SelectedDistributed, new[] { "Retry now", "Run locally again (remove the distribution)", "Unload" }))
        {
            case 0: RunDistributedAction(_cluster.RetryAsync); break;
            case 1: RunDistributedAction(_cluster.RunLocallyAsync, "It is unloaded now (its shards released on every server) and loads on this server alone at its next request."); break;
            case 2: RunDistributedAction(_cluster.UnloadAsync); break;
        }
    }

    // ── other servers ───────────────────────────────────────────────────────

    private int? SelectedServerIndex =>
        _serverList.SelectedItem is { } i && i >= 0 && i < _cluster.Settings.Servers.Count ? i : null;

    private void AddClusterServer() => EditServer(null);

    private void EditClusterServer()
    {
        if (SelectedServerIndex is { } i)
        {
            EditServer(i);
        }
    }

    private void EditServer(int? index)
    {
        var current = index is { } at ? _cluster.Settings.Servers[at] : new ClusterServer();
        if (TuiKit.Ask(index is null ? "Add a server" : "Edit server", "Name (for people; optional)", current.Name) is not { } name)
        {
            return;
        }
        string address = current.Address;
        while (true)
        {
            if (TuiKit.Ask(index is null ? "Add a server" : "Edit server", "Cluster address (host:port)", address,
                    help: "Where that server accepts cluster joins: its --cluster-listen, such as 10.0.0.2:7100.") is not { } typed)
            {
                return;
            }
            if (TuiKit.Ask(index is null ? "Add a server" : "Edit server", "Its cluster key", "", secret: true,
                    help: current.HasOwnKey
                        ? "Its own key is saved: leave empty to keep it, or type a new one. Type a single - to use this server's key."
                        : "Leave empty when it holds this server's cluster key; otherwise type the key it holds.") is not { } key)
            {
                return;
            }
            bool useThisServers = key == "-";
            if (_cluster.SaveServer(index, name, typed, useThisServers ? null : key, useThisServers) is { } problem)
            {
                TuiKit.Error("Other servers", problem);
                address = typed;
                continue;
            }
            break;
        }
        TuiKit.GuardAsync(() => _cluster.ProbeAsync());
    }

    private void RemoveClusterServer()
    {
        if (SelectedServerIndex is { } i
            && TuiKit.Confirm("Other servers", $"Take {_cluster.Settings.Servers[i].Label} off the list?\n\nModels already set to run across it keep their distribution.", "_Remove", "_Cancel"))
        {
            _cluster.RemoveServer(i);
        }
    }

    // ── this server ─────────────────────────────────────────────────────────

    private void EditThisServer()
    {
        var c = _cluster.Settings;
        var fields = new List<Field>
        {
            new HeaderField("This server in clusters",
                "Accepting joins, the listen address and the capacity take effect when the server starts. The key is set on a running server at once."),
            new BoolField("Accept cluster joins", () => c.AcceptJoins, v => c.AcceptJoins = v,
                "--cluster-listen: other servers can run models with a share on this one. With it on, the server may start with no models of its own."),
            new TextValueField("Listen address", () => c.ListenAddress, v => c.ListenAddress = v.Trim(), "The IP address the node endpoint listens on: 0.0.0.0 for every interface.")
            {
                IsEnabled = () => c.AcceptJoins,
                Validate = s => ClusterModel.ValidateListen(s, c.ListenPort),
            },
            new TextValueField("Listen port", () => c.ListenPort.ToString(CultureInfo.InvariantCulture),
                v => c.ListenPort = int.Parse(v, CultureInfo.InvariantCulture), "The port other servers join on. Open it in the firewall for them.")
            {
                IsEnabled = () => c.AcceptJoins,
                Validate = s => int.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out var p) && p is > 0 and < 65536 ? null : "Enter a port from 1 to 65535.",
            },
            new TextValueField("Capacity (GB)", () => Num(c.CapacityGb), v => c.CapacityGb = Double(v) is > 0 and var gb ? gb : null,
                "--cluster-capacity: what this server gives a cluster that does not say.")
                { Placeholder = "free GPU memory less a reserve", Validate = TextValueField.OptionalNumber },
            new InfoField("Cluster key", () => c.HasKey
                ? (OperatingSystem.IsWindows() ? "set (kept with Windows DPAPI for your account)" : "set (kept in a file only you can read)")
                : "not set: this server can neither run a model across servers nor accept joins"),
            new ActionField("Set the key…", () =>
            {
                if (TuiKit.Ask("Cluster key", "The shared secret every server of the cluster holds", "", secret: true,
                        help: "Never shown, logged or written to the settings in clear.") is { Length: > 0 } key)
                {
                    TuiKit.GuardAsync(async () => Report(await _cluster.SetKeyAsync(key)));
                }
            }),
            new ActionField("Remove the key", () =>
            {
                if (TuiKit.Confirm("Cluster key", "Remove the cluster key?\n\nThis server then accepts no joins and cannot run a model across servers.", "_Remove", "_Cancel"))
                {
                    TuiKit.GuardAsync(async () => Report(await _cluster.ClearKeyAsync()));
                }
            }) { IsEnabled = () => c.HasKey || _cluster.Info?.Keys.Count > 0 },
        };
        var dialog = new Dialog { Title = "This server in clusters", Width = Dim.Percent(85), Height = Dim.Percent(70) };
        var list = new FieldList(3);
        list.SetFields(fields);
        list.Changed += _ => Changed();
        dialog.Add(list);
        dialog.AddButton(new Button { ShadowStyle = ShadowStyles.None, Text = "_Close" });
        list.FocusList();
        TuiKit.App.Run(dialog);
        dialog.Dispose();
        Changed();
        RenderClusters();
    }

    private void Report(ActionOutcome outcome)
    {
        _clusterAction.Text = outcome.Message;
        TuiKit.Say(outcome.Message);
        if (!outcome.Ok)
        {
            TuiKit.Error("Clusters", outcome.Message);
        }
    }

    // ── a model across servers ──────────────────────────────────────────────

    private void RunSelectedAcrossServers()
    {
        if (SelectedModel is not { } m)
        {
            return;
        }
        if (m.Kind != ModelKind.Chat)
        {
            TuiKit.Info("Run across servers", "Only chat models run across servers.");
            return;
        }
        if (!ServerController.Instance.IsRunning)
        {
            TuiKit.Info("Run across servers", ClusterModel.NotRunning + "\n\nA model across servers is set on the running server, which then coordinates it.");
            return;
        }
        if (_cluster.Unavailable is { } why)
        {
            TuiKit.Info("Run across servers", why);
            return;
        }
        if (_cluster.Settings.Servers.Count == 0)
        {
            TuiKit.Info("Run across servers", "No other servers are saved yet: add them on the Clusters tab (Add server).");
            return;
        }
        var run = Clusters.NewRun(m);
        var dialog = new Dialog { Title = $"Run {run.Model} across servers", Width = Dim.Percent(90), Height = Dim.Percent(85) };
        dialog.Add(new Label
        {
            Text = "Space ticks a server · c its capacity. Empty capacities and context: each server gives its free GPU memory, the plan covers the model's context.",
            X = 0, Y = 0, Width = Dim.Fill(), Height = 2,
        });
        var rows = new ObservableCollection<string>();
        var servers = _cluster.Settings.Servers;
        var list = new ListView { X = 0, Y = 2, Width = Dim.Fill(), Height = Math.Min(servers.Count, 8) };
        list.SetSource(rows);
        var options = new Label { X = 0, Y = Pos.Bottom(list), Width = Dim.Fill() };
        var preview = new TextView { X = 0, Y = Pos.Bottom(options) + 1, Width = Dim.Fill(), Height = Dim.Fill(1), ReadOnly = true, WordWrap = true };
        var status = new Label { X = 0, Y = Pos.AnchorEnd(1), Width = Dim.Fill() };
        int version = 0;
        bool busy = false;

        void Rows()
        {
            int? keep = list.SelectedItem;
            rows.Clear();
            foreach (var s in servers)
            {
                var p = _cluster.Summarize(s.Address);
                bool on = run.Nodes.Contains(s.Address, StringComparer.OrdinalIgnoreCase);
                string capacity = run.Capacities.TryGetValue(s.Address, out var cap) && cap.Trim().Length > 0 ? $" · gives {cap.Trim()}" : "";
                rows.Add($"[{(on ? "x" : " ")}] {s.Label} ({s.Address}){capacity} · " +
                         string.Join(" · ", new[] { p.Status, p.Build, p.Device, p.Free }.Where(x => x.Length > 0)));
            }
            if (keep is { } k && rows.Count > 0)
            {
                list.SelectedItem = Math.Min(k, rows.Count - 1);
            }
            options.Text = (run.ThisServer
                               ? $"This server gives: {(run.CoordinatorCapacity.Trim().Length > 0 ? run.CoordinatorCapacity.Trim() : "its default")} · "
                               : "This server: coordinates only (the layers go to the ticked servers) · ") +
                           $"context: {(run.Context.Trim().Length > 0 ? run.Context.Trim() : "the model's own")}";
        }

        async Task PreviewAsync()
        {
            if (run.Nodes.Count == 0)
            {
                preview.Text = "Tick at least one server to see the plan.";
                status.Text = "";
                return;
            }
            int mine = ++version;
            status.Text = "Asking the server for the plan…";
            var p = await _cluster.PreviewAsync(run);
            if (mine != version)
            {
                return;
            }
            var text = new System.Text.StringBuilder();
            foreach (var n in p.Nodes)
            {
                string name = n.Address.Length == 0 || n.Label == n.Address ? n.Label : $"{n.Label} ({n.Address})";
                text.AppendLine($"{(n.Problem is null ? "●" : "✖")} {name}{(n.Share.Length > 0 ? ": " + n.Share : "")}");
                if (n.Problem is { } problem)
                {
                    text.AppendLine("    " + problem);
                }
            }
            if (p.Divisions.Length > 0)
            {
                text.AppendLine().AppendLine(p.Divisions);
            }
            if ((p.Note ?? (p.HasProblems ? "Applied as it is, the model waits for the servers marked ✖ and forms when they are ready." : null)) is { } note)
            {
                text.AppendLine().AppendLine(note);
            }
            if (p.PlanText is { Length: > 0 } planText)
            {
                text.AppendLine().AppendLine(planText);
            }
            preview.Text = text.ToString();
            status.Text = p.Error ?? "";
            Rows();
        }

        void Ticked()
        {
            Rows();
            TuiKit.GuardAsync(PreviewAsync);
        }

        list.KeyDown += (_, key) =>
        {
            if (list.SelectedItem is not { } i || i < 0 || i >= servers.Count)
            {
                return;
            }
            string address = servers[i].Address;
            if (key == Key.Space)
            {
                key.Handled = true;
                run.Tick(address, !run.Nodes.Contains(address, StringComparer.OrdinalIgnoreCase));
                Ticked();
            }
            else if (key == Key.C)
            {
                key.Handled = true;
                while (TuiKit.Ask("Capacity", $"What {servers[i].Label} gives the model (GB, or 12GiB; empty: its default)",
                           run.Capacities.GetValueOrDefault(address, "")) is { } typed)
                {
                    if (ClusterModel.ValidateCapacity(typed) is { } problem)
                    {
                        TuiKit.Error("Capacity", problem);
                        continue;
                    }
                    run.Capacities[address] = typed;
                    Ticked();
                    break;
                }
            }
        };
        dialog.Add(list, options, preview, status);

        var own = new Button { ShadowStyle = ShadowStyles.None, Text = "_This server…" };
        own.Accepting += (_, e) =>
        {
            e.Handled = true;
            while (TuiKit.Ask("This server's capacity", "What this server gives the model (GB, or 12GiB; empty: its default; 0: coordinate only, the layers on the ticked servers)",
                       run.ThisServer ? run.CoordinatorCapacity : "0") is { } typed)
            {
                run.ThisServer = typed.Trim() != "0";
                if (!run.ThisServer)
                {
                    Ticked();
                    break;
                }
                if (ClusterModel.ValidateCapacity(typed) is { } problem)
                {
                    TuiKit.Error("Capacity", problem);
                    continue;
                }
                run.CoordinatorCapacity = typed;
                Ticked();
                break;
            }
        };
        var context = new Button { ShadowStyle = ShadowStyles.None, Text = "Conte_xt…" };
        context.Accepting += (_, e) =>
        {
            e.Handled = true;
            while (TuiKit.Ask("Context", "Tokens to plan the KV cache for (32768, 32K, 1M; empty: the model's own)", run.Context) is { } typed)
            {
                if (ClusterModel.ValidateContext(typed) is { } problem)
                {
                    TuiKit.Error("Context", problem);
                    continue;
                }
                run.Context = typed;
                Ticked();
                break;
            }
        };
        var apply = new Button { ShadowStyle = ShadowStyles.None, Text = "_Apply" };
        apply.Accepting += (_, e) =>
        {
            e.Handled = true;
            if (busy)
            {
                return;
            }
            if (_cluster.Validate(run) is { } invalid)
            {
                TuiKit.Error("Run across servers", invalid);
                return;
            }
            busy = true;
            version++;
            status.Text = "Applying: forming the cluster and loading every share. This can take minutes.";
            TuiKit.GuardAsync(async () =>
            {
                try
                {
                    var outcome = await _cluster.ApplyAsync(run);
                    status.Text = outcome.Message;
                    _clusterAction.Text = outcome.Message;
                    if (!outcome.Ok)
                    {
                        TuiKit.Error("Run across servers", outcome.Message);
                    }
                }
                finally
                {
                    busy = false;
                }
            });
        };
        dialog.AddButton(own);
        dialog.AddButton(context);
        dialog.AddButton(apply);
        dialog.AddButton(new Button { ShadowStyle = ShadowStyles.None, Text = "_Close" });
        Rows();
        preview.Text = "Tick at least one server to see the plan.";
        TuiKit.GuardAsync(async () =>
        {
            await _cluster.ProbeAsync();
            Rows();
        });
        list.SetFocus();
        TuiKit.App.Run(dialog);
        dialog.Dispose();
        TuiKit.GuardAsync(() => _cluster.RefreshAsync());
    }
}
