using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using Amql.Gui.Services;

namespace Amql.Gui.Windows;

/// <summary>
/// A live view of the server: what is generating now, how fast, what each
/// model has done, and the last requests — read from the server's
/// /amql/status once a second (and the GPU from nvidia-smi every two), so it
/// shows the state rather than a log to scroll through. For a remote server
/// the same view comes over its API, and its machine (CPU, memory, every GPU)
/// from its /amql/system, since nvidia-smi cannot be run there from here.
/// </summary>
public partial class ServerMonitorWindow : Window
{
    private readonly DispatcherTimer _timer = new() { Interval = TimeSpan.FromSeconds(1) };
    private readonly ObservableCollection<ModelRow> _modelRows = new();
    private bool _polling;
    private int _tick;
    private long? _lastTokens, _lastPromptTokens;
    private DateTime _lastSampleAt;
    private double? _lastCpuSeconds;
    private bool _haveGpu = true;
    private GpuSample? _gpu;
    private long? _serverVram;
    private readonly RemoteServer? _remote;
    private HostSystem? _host;
    private int _processors = Environment.ProcessorCount;

    /// <summary>The monitor of a server on another machine.</summary>
    public ServerMonitorWindow(RemoteServer remote)
        : this()
    {
        _remote = remote;
        Title = $"{remote.Label} — Server Monitor — AMQL Studio";
        HostTile.Visibility = Visibility.Visible;
        _lastTokens = _lastPromptTokens = null;
    }

    public ServerMonitorWindow()
    {
        InitializeComponent();
        ModelsGrid.ItemsSource = _modelRows;
        WheelScrolling.Attach(PageScroll);
        SpeedChart.FormatValue = v => $"{v:0.#} tok/s";
        PromptChart.FormatValue = v => $"{v:N0} tok/s";
        LoadChart.FormatValue = v => $"{v:0}%";
        LoadChart.LineBrush = new SolidColorBrush(Color.FromRgb(0x8B, 0x5C, 0xF6));
        _timer.Tick += async (_, _) => await PollAsync();
        Loaded += async (_, _) =>
        {
            _timer.Start();
            await PollAsync();
        };
        HostTile.Visibility = Visibility.Collapsed;
        Closed += (_, _) =>
        {
            _timer.Stop();
            ServerController.Instance.PropertyChanged -= OnServerChanged;
        };
        ServerController.Instance.PropertyChanged += OnServerChanged;
    }

    private void OnTopmost(object sender, RoutedEventArgs e) => Topmost = TopmostCheck.IsChecked == true;

    private void OnServerChanged(object? sender, PropertyChangedEventArgs e)
    {
        if (_remote is null && e.PropertyName == nameof(ServerController.State) && !ServerController.Instance.IsRunning)
        {
            _lastTokens = _lastPromptTokens = null;
            _lastCpuSeconds = null;
        }
    }

    private Brush Res(string key) => (Brush)FindResource(key);

    private async Task PollAsync()
    {
        if (_polling || PauseCheck.IsChecked == true)
        {
            return;
        }
        _polling = true;
        try
        {
            if (_remote is not null)
            {
                await PollRemoteAsync(_remote);
                return;
            }
            var server = ServerController.Instance;
            if (_haveGpu && _tick++ % 2 == 0)
            {
                _gpu = await SystemInfo.SampleGpuAsync();
                _haveGpu = _gpu is not null;
                if (server.ProcessId is { } pid)
                {
                    _serverVram = await SystemInfo.GpuMemoryOfProcessAsync(pid);
                }
            }
            ShowGpu();

            ServerStatus? status = server.IsRunning ? await ServerClient.ForRunningServer().GetStatusAsync() : null;
            ShowState(server, status);
            if (status is not null)
            {
                Show(status);
            }
        }
        finally
        {
            _polling = false;
        }
    }

    private async Task PollRemoteAsync(RemoteServer remote)
    {
        var client = remote.Client;
        var status = await client.GetStatusAsync();
        if (_tick++ % 2 == 0)
        {
            var system = await client.GetSystemAsync();
            _host = system.Ok ? system.Value : null;
            if (_host is { Processors: > 0 } h)
            {
                _processors = h.Processors;
            }
            ShowHost(system);
        }
        StateDot.Fill = Res(status is not null ? "GoodBrush" : "BadBrush");
        if (status is null)
        {
            StateText.Text = $"{remote.Label} — no answer";
            SubText.Text = $"{remote.Settings.Url} does not answer /amql/status: it may be down, the key may be wrong, or its build may be older.";
            ActiveValue.Text = SpeedValue.Text = PromptSpeedValue.Text = RequestsValue.Text = MemoryValue.Text = "–";
            ActiveSub.Text = SpeedSub.Text = PromptSpeedSub.Text = RequestsSub.Text = MemorySub.Text = "";
            _lastTokens = _lastPromptTokens = null;
            _lastCpuSeconds = null;
            return;
        }
        StateText.Text = $"{remote.Label} · {status.Models.Count} model{(status.Models.Count == 1 ? "" : "s")}";
        SubText.Text = $"{remote.Settings.Url}/v1 · up {Format.Duration(TimeSpan.FromSeconds(status.UptimeSeconds))} · " +
                       $"process {status.Process.Pid} · {(status.Process.Gpu ? "GPU" : "CPU only")}" +
                       (_host is { } host ? $" · {host.Host}" : "");
        Show(status);
    }

    /// <summary>A remote machine's CPU, memory and GPUs (every one, the first in the GPU tile and chart).</summary>
    private void ShowHost(ApiResult<HostSystem> result)
    {
        if (!result.Ok)
        {
            HostValue.Text = "–";
            HostSub.Text = result.RouteMissing ? "The server's build does not report its machine" : result.Error ?? "";
            _haveGpu = false;
            ShowGpu();
            return;
        }
        var h = result.Value!;
        HostValue.Text = h.CpuPercent is { } cpu ? $"{cpu:0}%" : "–";
        HostSub.Text = (h.MemoryTotalBytes is { } total && h.MemoryAvailableBytes is { } free
                           ? $"memory {Format.Bytes(total - free)} of {Format.Bytes(total)}"
                           : "") + $" · {h.Host}";
        var first = h.Gpus.FirstOrDefault();
        _haveGpu = first is not null;
        _gpu = first is null ? null : new GpuSample(first.Name, first.TotalBytes ?? 0, first.UsedBytes ?? 0, first.UtilisationPercent ?? 0, first.TemperatureC, first.Unified);
        _serverVram = h.ProcessGpuBytes;
        ShowGpu();
        if (h.Gpus.Count > 1)
        {
            GpuSub.Text = string.Join(Environment.NewLine, h.Gpus.Select(Pages.RemoteServerPage.GpuLine));
        }
        if (!_haveGpu && h.CpuPercent is { } c)
        {
            LoadChart.Add(c);
            SecondChartTitle.Text = "Host CPU use (%), last 5 minutes";
        }
    }

    private void ShowState(ServerController server, ServerStatus? status)
    {
        StateDot.Fill = Res(server.State switch
        {
            ServerState.Running or ServerState.External when status is not null => "GoodBrush",
            ServerState.Running or ServerState.External or ServerState.Starting or ServerState.Stopping => "WarnBrush",
            ServerState.Failed => "BadBrush",
            _ => "IdleBrush",
        });
        if (status is null)
        {
            StateText.Text = server.IsRunning ? "Running — no status" : server.Detail;
            SubText.Text = server.IsRunning
                ? "The server does not answer /amql/status. It may be an older build: rebuild amql-server to see its activity here."
                : server.State == ServerState.Starting
                    ? $"{server.ModelsLoaded} of {server.ModelsTotal} models loaded"
                    : "Start the server from the Server page to see what it is doing.";
            if (!server.IsRunning)
            {
                ActiveValue.Text = SpeedValue.Text = PromptSpeedValue.Text = RequestsValue.Text = MemoryValue.Text = "–";
                ActiveSub.Text = SpeedSub.Text = PromptSpeedSub.Text = RequestsSub.Text = MemorySub.Text = "";
            }
            return;
        }
        StateText.Text = $"Running · {status.Models.Count} model{(status.Models.Count == 1 ? "" : "s")}";
        SubText.Text = $"{server.BaseUrl}/v1 · up {Format.Duration(TimeSpan.FromSeconds(status.UptimeSeconds))} · " +
                       $"process {status.Process.Pid} · {(status.Process.Gpu ? "GPU" : "CPU only")}";
    }

    // Keep DataGrid containers and selection intact across one-second polls.
    private void ShowModels(IReadOnlyList<ModelStatus> models)
    {
        var rows = _modelRows.ToDictionary(row => row.Id);
        for (int i = 0; i < models.Count; i++)
        {
            var model = models[i];
            if (!rows.TryGetValue(model.Id, out var row))
            {
                row = new ModelRow(model.Id);
                row.Update(model, Res);
                _modelRows.Insert(i, row);
                continue;
            }
            if (!ReferenceEquals(_modelRows[i], row))
            {
                _modelRows.Move(_modelRows.IndexOf(row), i);
            }
            row.Update(model, Res);
        }
        while (_modelRows.Count > models.Count)
        {
            _modelRows.RemoveAt(_modelRows.Count - 1);
        }
    }

    private sealed class ModelRow(string id) : INotifyPropertyChanged
    {
        public string Id { get; } = id;
        public string? Serves { get; private set => Set(ref field, value); }
        public string? State { get; private set => Set(ref field, value); }
        public Brush? StateBrush { get; private set => Set(ref field, value); }
        public string? Requests { get; private set => Set(ref field, value); }
        public string? TokensIn { get; private set => Set(ref field, value); }
        public string? TokensOut { get; private set => Set(ref field, value); }
        public string? CacheHits { get; private set => Set(ref field, value); }
        public string? CachedPerRequest { get; private set => Set(ref field, value); }
        public string? Decode { get; private set => Set(ref field, value); }
        public string? Prefill { get; private set => Set(ref field, value); }
        public string? LastUsed { get; private set => Set(ref field, value); }

        public event PropertyChangedEventHandler? PropertyChanged;

        private void Set<T>(ref T current, T value, [System.Runtime.CompilerServices.CallerMemberName] string? name = null)
        {
            if (EqualityComparer<T>.Default.Equals(current, value)) return;
            current = value;
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
        }

        public void Update(ModelStatus m, Func<string, Brush> resolve)
        {
            Serves = string.Join(", ", m.Capabilities) + (m.Adapters.Count > 0 ? $" + {string.Join(", ", m.Adapters)}" : "");
            State = m.Active > 0 ? $"Busy ({m.Active})" : "Idle";
            StateBrush = resolve(m.Active > 0 ? "WarnBrush" : "GoodBrush");
            Requests = m.Requests.ToString("N0") + (m.Errors > 0 ? $" ({m.Errors} failed)" : "");
            TokensIn = m.PromptTokens.ToString("N0");
            TokensOut = m.CompletionTokens.ToString("N0");
            CacheHits = m.CacheRequests == 0 ? "–" : $"{m.CacheTokenRate:P0} of tokens · {m.CacheHits:N0}/{m.CacheRequests:N0}";
            CachedPerRequest = m.CacheRequests == 0 ? "–" : $"{(double)m.CachedTokens / m.CacheRequests:N0}";
            Decode = m.MeanDecodeTps is { } t ? $"{t:0.#} tok/s" : "–";
            Prefill = m.MeanPrefillTps is { } p ? $"{p:N0} tok/s" : "–";
            LastUsed = m.LastUsed is { } u ? Ago(u) : "never";
        }
    }

    private void Show(ServerStatus s)
    {
        var now = DateTime.Now;

        // Throughput: tokens produced since the last sample, counting replies still streaming.
        long tokens = s.Models.Sum(m => m.CompletionTokens) + s.Active.Sum(a => (long)a.CompletionTokens);
        double rate = 0;
        if (_lastTokens is { } before && (now - _lastSampleAt).TotalSeconds > 0.2)
        {
            rate = Math.Max(0, (tokens - before) / (now - _lastSampleAt).TotalSeconds);
            SpeedChart.Add(rate);
        }
        double? promptRate = null;
        if (_lastPromptTokens is { } readBefore && s.Totals.PromptTokensRead is { } read && (now - _lastSampleAt).TotalSeconds > 0.2)
        {
            promptRate = Math.Max(0, (read - readBefore) / (now - _lastSampleAt).TotalSeconds);
            PromptChart.Add(promptRate.Value);
        }
        double cpuPercent = 0;
        if (_lastCpuSeconds is { } cpuBefore && (now - _lastSampleAt).TotalSeconds > 0.2)
        {
            cpuPercent = Math.Clamp((s.Process.CpuSeconds - cpuBefore) / (now - _lastSampleAt).TotalSeconds / _processors * 100, 0, 100);
            if (!_haveGpu && _remote is null)
            {
                LoadChart.Add(cpuPercent);
            }
        }
        _lastTokens = tokens;
        _lastPromptTokens = s.Totals.PromptTokensRead;
        _lastCpuSeconds = s.Process.CpuSeconds;
        _lastSampleAt = now;

        // Tiles
        int generating = s.Active.Count;
        ActiveValue.Text = generating.ToString();
        ActiveSub.Text = generating == 0 ? "idle" : string.Join(", ", s.Active.GroupBy(a => a.Model ?? "?").Select(g => $"{g.Key} ×{g.Count()}"));
        SpeedValue.Text = $"{rate:0} tok/s";
        SpeedSub.Text = $"{s.Totals.CompletionTokensLastMinute / 60.0:0.#} tok/s over the last minute";
        PromptSpeedValue.Text = promptRate is { } pr ? $"{pr:N0} tok/s" : "–";
        PromptSpeedSub.Text = s.Totals.PromptSpeedNote();
        RequestsValue.Text = s.Totals.Requests.ToString("N0");
        RequestsSub.Text = $"{s.Totals.RequestsLastMinute} in the last minute" + (s.Totals.Failures > 0 ? $" · {s.Totals.Failures} failed" : "");
        MemoryValue.Text = Format.Bytes(s.Process.WorkingSetBytes);
        MemorySub.Text = $"{Format.Bytes(s.Process.PrivateBytes)} committed" + (_haveGpu ? "" : $" · CPU {cpuPercent:0}%");
        ShowCache(s);

        ShowModels(s.Models);

        // In flight
        NoActiveText.Visibility = generating == 0 ? Visibility.Visible : Visibility.Collapsed;
        ActiveList.ItemsSource = s.Active.Select(a => new
        {
            Model = a.Model ?? "(routing)",
            Endpoint = a.Path,
            Progress = a.Progress(),
        }).ToList();

        // Recent
        RecentGrid.ItemsSource = s.Recent.Select(r => new
        {
            Time = r.Started.ToLocalTime().ToString("HH:mm:ss"),
            Model = r.Model ?? "–",
            Endpoint = $"{r.Method} {r.Path}",
            StatusText = r.Status is { } code ? (code < 400 ? $"{code} {r.FinishReason}".Trim() : $"{code} error") : "…",
            StatusBrush = Res(r.Status is >= 500 ? "BadBrush" : r.Status is >= 400 ? "WarnBrush" : "GoodBrush"),
            PromptTokens = r.PromptTokens > 0 ? r.PromptTokens.ToString("N0") : "",
            CachedTokens = r.CachedTokens is { } cached
                ? cached.ToString("N0") + (r.PromptTokens > 0 ? $" ({(double)cached / r.PromptTokens:P0})" : "")
                : "",
            CompletionTokens = r.CompletionTokens > 0 ? r.CompletionTokens.ToString("N0") : "",
            Ttft = r.TtftSeconds is { } t ? $"{t:0.00} s" : "",
            Decode = r.DecodeTps is { } d ? $"{d:0.#} tok/s" : "",
            Prefill = r.PrefillTps is { } p ? $"{p:N0} tok/s" : "",
            Duration = Format.Duration(TimeSpan.FromSeconds(r.Seconds)),
        }).ToList();
    }

    /// <summary>Prefix reuse across every model: the share of prompt tokens found in the KV cache, the share of
    /// requests that found any, and the mean cached tokens a request.</summary>
    private void ShowCache(ServerStatus s)
    {
        long requests = s.Models.Sum(m => m.CacheRequests);
        if (requests == 0)
        {
            CacheValue.Text = "–";
            CacheSub.Text = s.Models.Any(m => m.Requests > 0) ? "not reported by this server" : "no prompts yet";
            return;
        }
        long cached = s.Models.Sum(m => m.CachedTokens), prompt = s.Models.Sum(m => m.CachePromptTokens), hits = s.Models.Sum(m => m.CacheHits);
        CacheValue.Text = prompt > 0 ? $"{(double)cached / prompt:P0}" : "–";
        CacheSub.Text = $"of prompt tokens · {hits:N0} of {requests:N0} requests hit · {(double)cached / requests:N0} cached/request";
    }

    private void ShowGpu()
    {
        if (!_haveGpu || _gpu is null)
        {
            GpuValue.Text = "None";
            GpuSub.Text = _remote is null ? "No NVIDIA GPU (or nvidia-smi) found" : "No NVIDIA GPU (or nvidia-smi) on the server's machine";
            SecondChartTitle.Text = "Server CPU use (%), last 5 minutes";
            return;
        }
        GpuValue.Text = $"{_gpu.UtilisationPercent}%";
        GpuSub.Text = $"{Format.Bytes(_gpu.UsedBytes)} of {Format.Bytes(_gpu.TotalBytes)}" +
                      (_serverVram is { } v ? $" ({Format.Bytes(v)} the server's)" : "") +
                      (_gpu.TemperatureC is { } c ? $" · {c}°C" : "");
        if (_tick % 2 == 1)
        {
            LoadChart.Add(_gpu.UtilisationPercent);
        }
    }

    // ── Explore model ───────────────────────────────────────────────────

    /// <summary>A right-click picks the row under the pointer first, so the menu acts on the model clicked.</summary>
    private void OnModelRightButtonDown(object sender, System.Windows.Input.MouseButtonEventArgs e)
    {
        if (e.OriginalSource is DependencyObject source &&
            ItemsControl.ContainerFromElement(ModelsGrid, source) is DataGridRow row)
        {
            ModelsGrid.SelectedItem = row.Item;
        }
    }

    private void OnModelDoubleClick(object sender, System.Windows.Input.MouseButtonEventArgs e)
    {
        if (e.OriginalSource is DependencyObject source && ItemsControl.ContainerFromElement(ModelsGrid, source) is DataGridRow)
        {
            Explore();
        }
    }

    private void OnExploreModel(object sender, RoutedEventArgs e) => Explore();

    private void OnModelSettings(object sender, RoutedEventArgs e)
    {
        if (ModelsGrid.SelectedItem is ModelRow { Id: var id })
        {
            new Dialogs.ModelSettingsWindow(new Explorer.ServerModelSource(_remote?.Client ?? ServerClient.ForRunningServer(),
                _remote?.Label ?? "this machine's server", id)) { Owner = this }.Show();
        }
    }

    /// <summary>Opens the selected model in the main window's Explorer, described by this server.</summary>
    private void Explore()
    {
        if (ModelsGrid.SelectedItem is not ModelRow { Id: var id }
            || Application.Current.MainWindow is not MainWindow main)
        {
            return;
        }
        var client = _remote?.Client ?? ServerClient.ForRunningServer();
        string label = _remote?.Label ?? "this machine's server";
        var page = (Pages.ExplorerPage)main.Navigate("explorer");
        if (main.WindowState == WindowState.Minimized)
        {
            main.WindowState = WindowState.Normal;
        }
        main.Activate();
        _ = page.Open(new Explorer.ServerModelSource(client, label, id));
    }

    private static string Ago(DateTime utc)
    {
        var span = DateTime.UtcNow - utc.ToUniversalTime();
        return span.TotalSeconds < 5 ? "just now" : Format.Duration(span) + " ago";
    }
}
