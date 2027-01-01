using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using Amql.Gui.Services;
using Microsoft.Win32;

namespace Amql.Gui.Explorer;

public partial class ContainerExplorer : UserControl
{
    private readonly ContainerExplorerModel _model = new();
    private ExplorerNode? _rightClickedNode;
    private bool _busy;

    public ContainerExplorer()
    {
        InitializeComponent();
        DataContext = _model;
        BuildContextMenu();
        _model.PropertyChanged += (_, e) =>
        {
            if (e.PropertyName == nameof(ContainerExplorerModel.Source))
            {
                ShowSource();
            }
        };
    }

    public ContainerExplorerModel Model => _model;

    public event Action<string, string>? TensorSelected;

    /// <summary>Raised with the open source when the user asks to
    /// run and display inference. The explorer only asks: the main window owns
    /// the CLI settings the run needs.</summary>
    public event Action<ExplorerSource>? RunInferenceRequested;

    // ── context menu ────────────────────────────────────────────────────

    private ContextMenu _contextMenu = null!;
    private MenuItem _viewExpertsItem = null!;
    private MenuItem _viewTensorsItem = null!;
    private MenuItem _viewTokenizerItem = null!;
    private MenuItem _viewConnectionsItem = null!;
    private MenuItem _runInferenceItem = null!;
    private MenuItem _viewLayerTensorsItem = null!;
    private Separator _adapterSep = null!;
    private MenuItem _addEntailItem = null!;
    private MenuItem _addLoraItem = null!;
    private MenuItem _switchAdapterItem = null!;
    private MenuItem _removeAdapterItem = null!;
    private Separator _sepItem = null!;
    private MenuItem _toLinearItem = null!;
    private MenuItem _toFullItem = null!;

    private void BuildContextMenu()
    {
        _contextMenu = new ContextMenu();
        _runInferenceItem = new MenuItem { Header = "▶ Run and Display Inference…", FontWeight = FontWeights.Bold };
        _runInferenceItem.Click += OnRunInference;
        _contextMenu.Items.Add(_runInferenceItem);

        _viewExpertsItem = new MenuItem { Header = "🧭 Show on the Expert Map…" };
        _viewExpertsItem.Click += (_, _) => ShowExpertMap(_rightClickedNode);
        _contextMenu.Items.Add(_viewExpertsItem);

        _viewTensorsItem = new MenuItem { Header = "View Tensor Values" };
        _viewTensorsItem.Click += OnViewTensors;
        _contextMenu.Items.Add(_viewTensorsItem);

        _viewLayerTensorsItem = new MenuItem { Header = "View Layer Tensors" };
        _viewLayerTensorsItem.Click += OnViewLayerTensors;
        _contextMenu.Items.Add(_viewLayerTensorsItem);

        _viewTokenizerItem = new MenuItem { Header = "View Tokenizer" };
        _viewTokenizerItem.Click += OnViewTokenizer;
        _contextMenu.Items.Add(_viewTokenizerItem);

        _viewConnectionsItem = new MenuItem { Header = "View Token Connections" };
        _viewConnectionsItem.Click += OnViewConnections;
        _contextMenu.Items.Add(_viewConnectionsItem);

        _adapterSep = new Separator();
        _contextMenu.Items.Add(_adapterSep);

        _addEntailItem = new MenuItem { Header = "🧩 Add Entail adapter…" };
        _addEntailItem.Click += async (_, _) => await AddAdapterAsync("entail");
        _contextMenu.Items.Add(_addEntailItem);

        _addLoraItem = new MenuItem { Header = "🧩 Add LoRA adapter…" };
        _addLoraItem.Click += async (_, _) => await AddAdapterAsync("lora");
        _contextMenu.Items.Add(_addLoraItem);

        _switchAdapterItem = new MenuItem();
        _switchAdapterItem.Click += async (_, _) => await SwitchAdapterAsync(_rightClickedNode);
        _contextMenu.Items.Add(_switchAdapterItem);

        _removeAdapterItem = new MenuItem();
        _removeAdapterItem.Click += async (_, _) => await RemoveAdapterAsync(_rightClickedNode);
        _contextMenu.Items.Add(_removeAdapterItem);

        _sepItem = new Separator();
        _contextMenu.Items.Add(_sepItem);

        _toLinearItem = new MenuItem { Header = "Change to linear_attention" };
        _toLinearItem.Click += OnChangeToLinear;
        _contextMenu.Items.Add(_toLinearItem);

        _toFullItem = new MenuItem { Header = "Change to full_attention" };
        _toFullItem.Click += OnChangeToFull;
        _contextMenu.Items.Add(_toFullItem);
    }

    private static Visibility Shown(bool show) => show ? Visibility.Visible : Visibility.Collapsed;

    private void OnNodeRightClick(object sender, MouseButtonEventArgs e)
    {
        if (e.OriginalSource is not FrameworkElement fe) return;
        if (fe.DataContext is not ExplorerNode node) return;

        _rightClickedNode = node;

        bool isObject = node.Kind == NodeKind.Object;
        bool isTensor = node.Kind == NodeKind.Property && node.Id.Contains('/');
        bool isLayer = node.Kind == NodeKind.Layer;
        bool isAdapterArea = node.Kind is NodeKind.Adapters or NodeKind.AdapterGroup or NodeKind.Adapter;
        bool canChange = _model.Source is { AdapterChangeRefusal: null };

        _viewExpertsItem.Visibility = Shown(node.Kind is NodeKind.Experts or NodeKind.ExpertConcept && _model.HasExperts);
        _viewTensorsItem.Visibility = Shown(isObject || isTensor);
        _viewLayerTensorsItem.Visibility = Shown(isLayer);
        _runInferenceItem.Visibility = Shown(_model.CanRun);
        _viewTokenizerItem.Visibility = Shown(_model.IsLocal);
        _viewConnectionsItem.Visibility = Shown(_model.IsLoaded && !isAdapterArea);
        _adapterSep.Visibility = Shown(isAdapterArea);
        _addEntailItem.Visibility = Shown(isAdapterArea && canChange);
        _addLoraItem.Visibility = Shown(isAdapterArea && canChange && _model.Source!.TakesLora);
        _removeAdapterItem.Visibility = Shown(node.Kind == NodeKind.Adapter && node.CanRemove && canChange);
        _switchAdapterItem.Visibility = Shown(node.CanSwitch && _model.Source is { Switches: true });
        _switchAdapterItem.Header = node.IsOn ? "Switch it off" : "Switch it on";
        _removeAdapterItem.Header = $"Remove adapter '{node.Id}'…";
        _sepItem.Visibility = Shown(isLayer && _model.IsLocal);
        _toLinearItem.Visibility = Shown(isLayer && _model.IsLocal);
        _toFullItem.Visibility = Shown(isLayer && _model.IsLocal);

        if (_contextMenu.Items.OfType<Control>().Any(i => i.Visibility == Visibility.Visible))
        {
            _contextMenu.IsOpen = true;
        }
        e.Handled = true;
    }

    // ── status ──────────────────────────────────────────────────────────

    private void Say(string text, bool bad = false)
    {
        StatusText.Text = text;
        StatusText.Foreground = bad ? (Brush)(TryFindResource("BadBrush") ?? Brushes.IndianRed) : (Brush)(TryFindResource("TextFillColorSecondaryBrush") ?? Brushes.Gray);
        StatusText.Visibility = text.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    private void ShowSource()
    {
        PathText.Text = _model.Source?.Title ?? "No container loaded";
        bool canChange = _model.Source is { AdapterChangeRefusal: null };
        AddAdapterButton.IsEnabled = canChange;
        AddAdapterButton.ToolTip = _model.Source is null ? "Open a container first"
            : _model.Source.AdapterChangeRefusal ?? (_model.Source.TakesLora
                ? "Add an Entail adapter or a LoRA to the running model (it is kept in the model's settings)"
                : "Copy an Entail adapter into the container, to run whenever it is served");
    }

    /// <summary>Runs one step that reads or changes the source, saying what it is doing and what went wrong.</summary>
    private async Task<bool> RunAsync(string doing, Func<Task> step)
    {
        if (_busy)
        {
            return false;
        }
        _busy = true;
        Cursor = Cursors.Wait;
        Say(doing);
        try
        {
            await step();
            return true;
        }
        catch (Exception ex)
        {
            Say(ex.Message, bad: true);
            return false;
        }
        finally
        {
            _busy = false;
            Cursor = null;
        }
    }

    // ── context menu handlers ───────────────────────────────────────────

    private async void OnViewTensors(object sender, RoutedEventArgs e)
    {
        if (_rightClickedNode is not { } node) return;
        if (node.Kind == NodeKind.Property && node.Id.Split('/', 2) is [var obj, var tensor])
        {
            TensorSelected?.Invoke(obj, tensor);
        }
        else if (node.Kind == NodeKind.Object)
        {
            await ExpandTensorsAsync(node);
            if (FirstTensor(node)?.Id.Split('/', 2) is [var o, var t])
            {
                TensorSelected?.Invoke(o, t);
            }
        }
    }

    private static ExplorerNode? FirstTensor(ExplorerNode node)
    {
        foreach (var c in node.Children)
        {
            if (c.Kind == NodeKind.Property && c.Id.Contains('/'))
            {
                return c;
            }
            if (c.Id.Contains('#') && FirstTensor(c) is { } inner)
            {
                return inner;
            }
        }
        return null;
    }

    private async void OnViewLayerTensors(object sender, RoutedEventArgs e)
    {
        if (_rightClickedNode is not { Kind: NodeKind.Layer } node) return;
        if (!node.Id.StartsWith("layer.", StringComparison.Ordinal) || !int.TryParse(node.Id["layer.".Length..], out int layerIdx))
        {
            return;
        }
        var stack = (_model.Description?["objects"] as JsonArray ?? []).OfType<JsonObject>()
            .FirstOrDefault(o => o["kind"]?.GetValue<string>() is "DecoderStack" or "EncoderStack");
        if (stack?["id"]?.GetValue<string>() is not { } stackId) return;

        await RunAsync($"Listing the tensors of layer {layerIdx}…", async () =>
        {
            string prefix = $"{layerIdx}.";
            var names = (await _model.ListTensorsAsync(stackId)).Where(t => t.Name.StartsWith(prefix, StringComparison.Ordinal)).ToList();
            if (names.Count == 0)
            {
                Say($"No tensors found for layer {layerIdx} in the segment.");
                return;
            }
            if (!node.Children.Any(c => c.Id.Contains('/') || c.Id.Contains('#')))
            {
                foreach (var child in TensorNodes(stackId, names.Select(t => (Tail: t.Name[prefix.Length..], Entry: t)).ToList(), prefix))
                {
                    node.Children.Add(child);
                }
            }
            node.IsExpanded = true;
            Say($"Layer {layerIdx}: {names.Count} tensors. Click one to see its values.");
        });
    }

    private void OnViewTokenizer(object sender, RoutedEventArgs e)
    {
        if (_model.Source?.LocalPath is not { } local) return;
        var tokenizerPath = Path.Combine(local, "tokenizer.json");
        if (!File.Exists(tokenizerPath))
        {
            MessageBox.Show("This container has no tokenizer.json.", "Tokenizer", MessageBoxButton.OK,
                MessageBoxImage.Information);
            return;
        }
        try
        {
            var json = File.ReadAllText(tokenizerPath);
            var doc = JsonDocument.Parse(json);
            var vocab = doc.RootElement.TryGetProperty("model", out var model) &&
                        model.TryGetProperty("vocab", out var v)
                ? v : doc.RootElement;

            var sb = new System.Text.StringBuilder();
            sb.AppendLine("Tokenizer (vocabulary)");
            sb.AppendLine("=====================");
            if (vocab.ValueKind == JsonValueKind.Object)
            {
                foreach (var prop in vocab.EnumerateObject().Take(200))
                {
                    sb.AppendLine($"{prop.Name}: {prop.Value}");
                }
                if (vocab.EnumerateObject().Count() > 200)
                {
                    sb.AppendLine($"... ({vocab.EnumerateObject().Count() - 200} more entries)");
                }
            }
            var dialog = new TensorViewDialog("tokenizer.json", sb.ToString());
            dialog.Owner = Window.GetWindow(this);
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Failed to read tokenizer: {ex.Message}", "Tokenizer",
                MessageBoxButton.OK, MessageBoxImage.Warning);
        }
    }

    private void OnViewConnections(object sender, RoutedEventArgs e)
    {
        if (_model.Description is not { } d) return;
        var component = (d["components"] as JsonArray ?? []).OfType<JsonObject>()
            .FirstOrDefault(c => c["role"]?.GetValue<string>() == "PrimaryText");

        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"Hidden-State Edges (component: {component?["id"]})");
        sb.AppendLine("============================================");
        sb.AppendLine();

        var edges = (d["edges"] as JsonArray ?? []).OfType<JsonObject>().ToList();
        foreach (var edge in edges)
        {
            sb.AppendLine($"Producer: {edge["producer"]}");
            sb.AppendLine($"  Layers: [{string.Join(", ", (edge["producer_layers"] as JsonArray ?? []).Select(x => x?.ToString()))}]");
            sb.AppendLine($"  Block size: {edge["block_size"]?.ToString() ?? "none"}");
            sb.AppendLine($"  → {edge["consumer"]}.{edge["consumer_object"]}");
            sb.AppendLine();
        }
        if (edges.Count == 0)
        {
            sb.AppendLine("(no hidden-state edges in this container)");
        }

        var dialog = new TensorViewDialog("Token Connections", sb.ToString());
        dialog.Owner = Window.GetWindow(this);
    }

    private void OnChangeToLinear(object sender, RoutedEventArgs e)
    {
        if (_rightClickedNode?.Kind != NodeKind.Layer) return;
        MessageBox.Show(
            "Converting a layer from full_attention to linear_attention requires " +
            "re-encoding the container with a linear-attention checkpoint (e.g., Qwen3-Next). " +
            "This operation is available via 'amql-cli encode' with a linear-attention model.\n\n" +
            "For containers already encoded with linear_attention, the layer type is detected " +
            "automatically from the source checkpoint's layer_types table.",
            "Layer Type Conversion",
            MessageBoxButton.OK, MessageBoxImage.Information);
    }

    private void OnChangeToFull(object sender, RoutedEventArgs e)
    {
        if (_rightClickedNode?.Kind != NodeKind.Layer) return;
        MessageBox.Show(
            "Converting a layer from linear_attention to full_attention requires " +
            "re-encoding the container with a full-attention checkpoint. " +
            "This operation is available via 'amql-cli encode' with a standard Qwen3.5 model.\n\n" +
            "For containers already encoded with full_attention, the layer type is detected " +
            "automatically from the source checkpoint's layer_types table.",
            "Layer Type Conversion",
            MessageBoxButton.OK, MessageBoxImage.Information);
    }

    private void OnRunInference(object sender, RoutedEventArgs e)
    {
        if (_model is { CanRun: true, Source: { } source })
        {
            RunInferenceRequested?.Invoke(source);
        }
    }

    // ── adapters ────────────────────────────────────────────────────────

    private void OnModelSettings(object sender, RoutedEventArgs e)
    {
        if (_model.Source is { } source)
        {
            new Dialogs.ModelSettingsWindow(source) { Owner = Window.GetWindow(this) }.Show();
        }
    }

    private void OnExpertMap(object sender, RoutedEventArgs e) => ShowExpertMap(null);

    private void ShowExpertMap(ExplorerNode? node)
    {
        if (_model is { Source: { } source, Experts: { } experts })
        {
            new ExpertMapWindow(source, experts, node is { Kind: NodeKind.ExpertConcept } ? node.Id : null) { Owner = Window.GetWindow(this) }.Show();
        }
    }

    private async void OnAddAdapter(object sender, RoutedEventArgs e) => await AddAdapterAsync(null);

    private async Task AddAdapterAsync(string? kind)
    {
        if (_model.Source is not { AdapterChangeRefusal: null } source) return;
        var dialog = new AddAdapterDialog(source, kind) { Owner = Window.GetWindow(this) };
        if (dialog.ShowDialog() != true) return;
        string done = "";
        if (await RunAsync($"Adding '{dialog.AdapterName}'…", async () =>
            {
                done = await source.AddAdapterAsync(dialog.AdapterName, dialog.Folder, dialog.Kind, dialog.Weight);
                await _model.RefreshAsync();
            }))
        {
            Say(done);
        }
    }

    private async void OnSwitchAdapter(object sender, RoutedEventArgs e)
    {
        if (sender is not CheckBox { DataContext: ExplorerNode node } box) return;
        await SwitchAdapterAsync(node);
        // The tree is drawn again from what the server now runs; a change refused or not confirmed leaves this node, so its tick goes back.
        box.SetCurrentValue(System.Windows.Controls.Primitives.ToggleButton.IsCheckedProperty, node.IsOn);
    }

    private async Task SwitchAdapterAsync(ExplorerNode? node)
    {
        if (_busy || node?.Switch is not { } adapter || _model.Source is not { Switches: true } source) return;
        if (MessageBox.Show(Window.GetWindow(this), ExplorerSource.SwitchQuestion(source, node), node.IsOn ? "Switch adapter off" : "Switch adapter on",
                MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes)
        {
            return;
        }
        string done = "";
        if (await RunAsync($"Switching {node.Label} {(node.IsOn ? "off" : "on")}…", async () =>
            {
                done = await source.SwitchAdapterAsync(adapter, !node.IsOn);
                await _model.RefreshAsync();
            }))
        {
            Say(done);
        }
    }

    private async Task RemoveAdapterAsync(ExplorerNode? node)
    {
        if (node is not { Kind: NodeKind.Adapter, CanRemove: true } || _model.Source is not { AdapterChangeRefusal: null } source) return;
        string what = source.LocalPath is not null
            ? $"Take the adapter '{node.Id}' out of this container?\n\nIts folder in the container (adapters/{node.Id}) is deleted; this cannot be undone."
            : $"Take the {node.AdapterKind} adapter '{node.Id}' away from {source.Title}?\n\n" + (node.IsOn ? "The model stops running it now, and its settings drop it, so a restart does not bring it back. " : "") +
              "The server deletes its copy of one that was sent to it. To stop running it and keep it, switch it off instead.";
        if (MessageBox.Show(Window.GetWindow(this), what, "Remove adapter", MessageBoxButton.YesNo, MessageBoxImage.Question) != MessageBoxResult.Yes)
        {
            return;
        }
        string done = "";
        if (await RunAsync($"Removing '{node.Id}'…", async () =>
            {
                done = await source.RemoveAdapterAsync(node.Id, node.AdapterKind);
                await _model.RefreshAsync();
            }))
        {
            Say(done);
        }
    }

    // ── open / close ────────────────────────────────────────────────────

    private async void OnOpenContainer(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog
        {
            Title = "Open VINDEX3 Container Directory",
        };
        if (dlg.ShowDialog() != true) return;
        await OpenAsync(new LocalContainerSource(dlg.FolderName));
    }

    private async void OnOpenFromServer(object sender, RoutedEventArgs e)
    {
        var picker = new ServerModelPicker { Owner = Window.GetWindow(this) };
        if (picker.ShowDialog() == true && picker.Chosen is { } source)
        {
            await OpenAsync(source);
        }
    }

    /// <summary>Opens a container without asking (from the Server page's model list, say).</summary>
    public async void Open(string containerPath) => await OpenAsync(new LocalContainerSource(containerPath));

    /// <summary>Opens a container from a source: a folder here, or a model or store container of a server.</summary>
    public async Task<bool> OpenAsync(ExplorerSource source)
    {
        bool opened = await RunAsync($"Reading {source.Title}…", async () =>
        {
            await _model.LoadAsync(source);
            Say("");
        });
        // A source that could not be read leaves the one shown before, and says so under its title.
        PathText.Text = _model.Source?.Title ?? "No container loaded";
        return opened;
    }

    private async void OnRefresh(object sender, RoutedEventArgs e)
    {
        if (await RunAsync("Reading it again…", () => _model.RefreshAsync()))
        {
            Say("");
        }
    }

    private void OnCloseContainer(object sender, RoutedEventArgs e)
    {
        _model.Unload();
        Say("");
    }

    // ── node selection (lazy-loaded tensor viewer) ──────────────────────

    private async Task ExpandTensorsAsync(ExplorerNode node)
    {
        if (!_model.IsLoaded || node.Children.Any(c => c.Id.Contains('/') || c.Id.Contains('#')))
        {
            return;
        }
        await RunAsync($"Listing the tensors of {node.Id}…", async () =>
        {
            var tensors = await _model.ListTensorsAsync(node.Id);
            foreach (var child in TensorNodes(node.Id, tensors.Select(t => (Tail: t.Name, Entry: t)).ToList(), ""))
            {
                node.Children.Add(child);
            }
            Say(tensors.Count == 0 ? $"{node.Id} lists no tensors." : "");
        });
    }

    /// <summary>Most tensors a branch lists before it is split into groups.</summary>
    private const int GroupAbove = 200;

    /// <summary>An object's tensors as tree nodes. A long list (a decoder stack of a mixture of experts holds tens of
    /// thousands) is split by its names' numbered parts: "3.*" for a layer, then "3.mlp.experts.17.*" for an expert.</summary>
    private static IEnumerable<ExplorerNode> TensorNodes(string objectId, List<(string Tail, TensorEntry Entry)> items, string prefix)
    {
        if (items.Count > GroupAbove)
        {
            var groups = items.GroupBy(i => GroupKey(i.Tail)).ToList();
            if (groups.Count > 1)
            {
                // Numbered groups in numeric order (2 before 10), the rest by name.
                foreach (var g in groups.OrderBy(g => g.Key.Split('.')[^1] is var last && int.TryParse(last, out int n) ? n : int.MaxValue)
                             .ThenBy(g => g.Key, StringComparer.Ordinal))
                {
                    var members = g.Select(i => (i.Tail.Length > g.Key.Length ? i.Tail[(g.Key.Length + 1)..] : i.Tail, i.Entry)).ToList();
                    var group = new ExplorerNode($"{prefix}{g.Key}.*  ({members.Count:N0} tensors)", NodeKind.Property, $"{objectId}#{prefix}{g.Key}");
                    foreach (var child in TensorNodes(objectId, members, prefix + g.Key + "."))
                    {
                        group.Children.Add(child);
                    }
                    yield return group;
                }
                yield break;
            }
        }
        foreach (var (_, t) in items)
        {
            yield return new ExplorerNode($"Tensor: {t.Label}", NodeKind.Property, objectId + "/" + t.Name);
        }
    }

    /// <summary>A name's segments up to its first numbered one ("mlp.experts.17" of "mlp.experts.17.down_proj.weight");
    /// a name with none groups by its first segment.</summary>
    private static string GroupKey(string name)
    {
        var parts = name.Split('.');
        for (int i = 0; i < parts.Length - 1; i++)
        {
            if (parts[i].Length > 0 && parts[i].All(char.IsAsciiDigit))
            {
                return string.Join('.', parts[..(i + 1)]);
            }
        }
        return parts.Length > 1 ? parts[0] : name;
    }

    private async void OnNodeSelected(object sender, RoutedPropertyChangedEventArgs<object> e)
    {
        if (e.NewValue is not ExplorerNode node) return;

        if (node.Kind == NodeKind.Object)
        {
            // Lazy-load: drill into tensor names for this object only when clicked
            await ExpandTensorsAsync(node);
        }
        else if (node.Kind == NodeKind.Property && node.Id.Split('/', 2) is [var obj, var tensor])
        {
            // A tensor node — notify parent to show grid
            TensorSelected?.Invoke(obj, tensor);
        }
    }
}

/// <summary>Minimal text viewer dialog for tokenizer and connections.</summary>
public class TensorViewDialog : Window
{
    public TensorViewDialog(string title, string content)
    {
        Title = title;
        Width = 700;
        Height = 500;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        WindowStyle = WindowStyle.ToolWindow;

        var textBox = new TextBox
        {
            Text = content,
            IsReadOnly = true,
            FontFamily = new System.Windows.Media.FontFamily("Cascadia Mono, Consolas"),
            FontSize = 12,
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
            TextWrapping = TextWrapping.NoWrap,
        };

        var dock = new DockPanel();
        var header = new Border
        {
            Padding = new Thickness(8),
            Child = new TextBlock { Text = title, FontWeight = FontWeights.Bold },
        };
        DockPanel.SetDock(header, Dock.Top);
        dock.Children.Add(header);
        dock.Children.Add(textBox);
        Content = dock;

        ShowDialog();
    }
}
