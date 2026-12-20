using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Amql.Gui.Services;
using Amql.Gui.Tokenizing;
using Microsoft.Win32;
using Tb = Amql.Hf.TokenizerBuild;

namespace Amql.Gui.Pages;

/// <summary>
/// The System tokens editor on the Tokenizer page. Its groups, purposes, default texts and
/// meanings are read from the generator's own library (<see cref="Tb.SystemTokens"/>); the
/// command line carries only the difference to the defaults (<see cref="TokenizerSystemTokens.Arguments"/>).
/// </summary>
public partial class TokenizerPage
{
    private string? _systemTokensKey;
    private TextBlock? _systemTokensProblems;

    /// <summary>Rebuilds the editor when its shape changed (mode, model, file, which tokens); otherwise only its checks.</summary>
    private void RefreshSystemTokens()
    {
        var f = Form;
        bool adjust = f.Mode == TokenizerMode.Adjust;
        string key = string.Join("|", adjust, adjust ? f.Container : "", f.SystemTokensFile,
            string.Join(",", (adjust ? f.AddedSystemTokens : f.SystemTokens).Select(t => t.Purpose ?? "+")));
        if (key != _systemTokensKey)
        {
            _systemTokensKey = key;
            BuildSystemTokens();
        }
        if (_systemTokensProblems is { } problems)
        {
            var said = TokenizerSystemTokens.Problems(f);
            problems.Text = string.Join(Environment.NewLine, said);
            problems.Visibility = said.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
        }
    }

    private void SystemTokensChanged()
    {
        if (_loading)
        {
            return;
        }
        UpdateDerived();
        AppSettings.Current.Save();
    }

    private void BuildSystemTokens()
    {
        var panel = SystemTokensPanel;
        panel.Children.Clear();
        var f = Form;
        panel.Children.Add(Help(TokenizerSystemTokens.Guarantee + " They are the tokens a chat template and the model's configs are written from."));
        if (f.Mode == TokenizerMode.Adjust)
        {
            BuildAdjustSystemTokens(panel, f);
        }
        else
        {
            BuildNewSystemTokens(panel, f);
        }
        _systemTokensProblems = new TextBlock { TextWrapping = TextWrapping.Wrap, Foreground = (Brush)FindResource("BadBrush"), Margin = new Thickness(0, 4, 0, 0) };
        panel.Children.Add(_systemTokensProblems);
        panel.Children.Add(new Border { Height = 8 });
    }

    private void BuildNewSystemTokens(StackPanel panel, TokenizerSettings f)
    {
        // From a file: it replaces the list (and the group switches), shown as it is.
        var fileRow = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 4, 0, 4) };
        var load = new Button { Content = "Load from file…", Padding = new Thickness(10, 2, 10, 2), ToolTip = "--system-tokens: a JSON list of {purpose, text} that replaces the defaults" };
        load.Click += (_, _) =>
        {
            var dlg = new OpenFileDialog { Title = "System tokens", Filter = "System tokens (*.json)|*.json|All files|*.*" };
            if (dlg.ShowDialog() == true)
            {
                f.SystemTokensFile = dlg.FileName;
                SystemTokensChanged();
            }
        };
        fileRow.Children.Add(load);
        if (f.SystemTokensFile.Length > 0)
        {
            var clear = new Button { Content = "Use the editor again", Padding = new Thickness(10, 2, 10, 2), Margin = new Thickness(6, 0, 0, 0) };
            clear.Click += (_, _) =>
            {
                f.SystemTokensFile = "";
                SystemTokensChanged();
            };
            fileRow.Children.Add(clear);
            fileRow.Children.Add(new TextBlock { Text = f.SystemTokensFile, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(10, 0, 0, 0), TextTrimming = TextTrimming.CharacterEllipsis });
        }
        else
        {
            var reset = new Button { Content = "Defaults", Padding = new Thickness(10, 2, 10, 2), Margin = new Thickness(6, 0, 0, 0), ToolTip = "Back to the generator's defaults" };
            reset.Click += (_, _) =>
            {
                f.SystemTokens = TokenizerSystemTokens.Defaults();
                SystemTokensChanged();
            };
            fileRow.Children.Add(reset);
        }
        panel.Children.Add(fileRow);

        if (f.SystemTokensFile.Length > 0)
        {
            try
            {
                foreach (var t in Tb.SystemTokens.Load(f.SystemTokensFile))
                {
                    panel.Children.Add(TokenRow(TokenizerSystemToken.From(t), editable: false, null));
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or System.Text.Json.JsonException or Amql.Hf.TokenizerException or InvalidOperationException)
            {
                // said by the checks below
            }
            panel.Children.Add(Help("From the file, as it is: the switches and the editor do not combine with a file."));
            return;
        }

        // Group switches.
        var groups = new WrapPanel { Margin = new Thickness(0, 2, 0, 4) };
        foreach (string group in TokenizerSystemTokens.Groups)
        {
            bool core = group == Tb.SystemTokens.Core;
            var check = new CheckBox
            {
                Content = group, IsChecked = TokenizerSystemTokens.IsOn(f.SystemTokens, group), IsEnabled = !core, Margin = new Thickness(0, 0, 16, 0),
                ToolTip = core ? "Always on: end of text cannot be left out" : string.Join(", ", TokenizerSystemTokens.PurposesOf(group).Select(p => p.Name)),
            };
            check.Click += (_, _) =>
            {
                f.SystemTokens = TokenizerSystemTokens.SetGroup(f.SystemTokens, group, check.IsChecked == true);
                SystemTokensChanged();
            };
            groups.Children.Add(check);
        }
        panel.Children.Add(groups);

        foreach (var token in f.SystemTokens)
        {
            panel.Children.Add(TokenRow(token, editable: true, () =>
            {
                f.SystemTokens.Remove(token);
                SystemTokensChanged();
            }));
        }
        var add = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 4, 0, 0) };
        var addButton = new Button { Content = "Add system token", Padding = new Thickness(10, 2, 10, 2), ToolTip = "--system-token <text>: a token of your own, with no purpose" };
        addButton.Click += (_, _) =>
        {
            f.SystemTokens.Add(new TokenizerSystemToken { Text = FreeText(f.SystemTokens) });
            SystemTokensChanged();
        };
        add.Children.Add(addButton);
        var missing = TokenizerSystemTokens.Purposes.Where(p => f.SystemTokens.All(t => t.Purpose != p.Name)).ToList();
        if (missing.Count > 0)
        {
            var pick = new ComboBox { MinWidth = 180, Margin = new Thickness(12, 0, 0, 0), ToolTip = "A purpose that is not in the list, at its default text" };
            pick.Items.Add(new ComboBoxItem { Content = "Add a purpose…", IsEnabled = false });
            foreach (var p in missing)
            {
                pick.Items.Add(new ComboBoxItem { Content = $"{p.Name} ({p.Group})", Tag = p, ToolTip = p.Meaning });
            }
            pick.SelectedIndex = 0;
            pick.SelectionChanged += (_, _) =>
            {
                if ((pick.SelectedItem as ComboBoxItem)?.Tag is Tb.SystemTokenPurpose p)
                {
                    f.SystemTokens = TokenizerSystemTokens.Set(f.SystemTokens, p.Name, p.DefaultText);
                    Dispatcher.BeginInvoke(SystemTokensChanged);
                }
            };
            add.Children.Add(pick);
        }
        panel.Children.Add(add);
    }

    private void BuildAdjustSystemTokens(StackPanel panel, TokenizerSettings f)
    {
        var existing = f.Container.Length > 0 ? TokenizerSystemTokens.FromModel(f.Container) : null;
        if (f.Container.Length == 0)
        {
            panel.Children.Add(Help("Choose the trained model above to see its system tokens."));
        }
        else if (existing is null)
        {
            panel.Children.Add(Help("This model's tokenizer was not generated here (it has no tokenizer_spec.json), so its system tokens are not known and none can be added."));
        }
        else
        {
            foreach (var t in existing)
            {
                panel.Children.Add(TokenRow(t, editable: false, null));
            }
            if (TokenizerSystemTokens.SlotsOf(f.Container) is { } slots)
            {
                panel.Children.Add(Help($"{Math.Max(0, slots.Reserved - slots.UserTokens)} reserved slot(s) free: each system token added takes one, so no id moves."));
            }
        }
        foreach (var token in f.AddedSystemTokens)
        {
            panel.Children.Add(TokenRow(token, editable: true, () =>
            {
                f.AddedSystemTokens.Remove(token);
                SystemTokensChanged();
            }));
        }
        if (existing is not null)
        {
            var add = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 4, 0, 0) };
            var addButton = new Button { Content = "Add system token", Padding = new Thickness(10, 2, 10, 2) };
            addButton.Click += (_, _) =>
            {
                f.AddedSystemTokens.Add(new TokenizerSystemToken { Text = FreeText(existing.Concat(f.AddedSystemTokens).ToList()) });
                SystemTokensChanged();
            };
            add.Children.Add(addButton);
            var missing = TokenizerSystemTokens.Purposes.Where(p => existing.Concat(f.AddedSystemTokens).All(t => t.Purpose != p.Name)).ToList();
            if (missing.Count > 0)
            {
                var pick = new ComboBox { MinWidth = 180, Margin = new Thickness(12, 0, 0, 0) };
                pick.Items.Add(new ComboBoxItem { Content = "Add a purpose…", IsEnabled = false });
                foreach (var p in missing)
                {
                    pick.Items.Add(new ComboBoxItem { Content = $"{p.Name} ({p.Group})", Tag = p, ToolTip = p.Meaning });
                }
                pick.SelectedIndex = 0;
                pick.SelectionChanged += (_, _) =>
                {
                    if ((pick.SelectedItem as ComboBoxItem)?.Tag is Tb.SystemTokenPurpose p)
                    {
                        f.AddedSystemTokens.Add(new TokenizerSystemToken { Purpose = p.Name, Text = p.DefaultText });
                        Dispatcher.BeginInvoke(SystemTokensChanged);
                    }
                };
                add.Children.Add(pick);
            }
            panel.Children.Add(add);
        }
        panel.Children.Add(Help("Removing or renaming a system token of a trained model is not offered: the model has learned what each one means. Tokens can be added."));
    }

    /// <summary>A row: the purpose (or custom), the text, what it means, and Remove.</summary>
    private FrameworkElement TokenRow(TokenizerSystemToken token, bool editable, Action? remove)
    {
        var known = TokenizerSystemTokens.Known(token.Purpose);
        var row = new DockPanel { Margin = new Thickness(0, 1, 0, 1) };
        var purpose = new TextBlock
        {
            Text = token.Purpose ?? "custom", Width = 130, VerticalAlignment = VerticalAlignment.Center, FontFamily = (FontFamily)FindResource("MonoFont"),
            Foreground = token.Purpose is null ? (Brush)FindResource("IdleBrush") : SystemColors.ControlTextBrush,
        };
        DockPanel.SetDock(purpose, Dock.Left);
        row.Children.Add(purpose);
        if (remove is not null)
        {
            bool required = token.Purpose == Tb.SystemTokens.EndOfText;
            var button = new Button
            {
                Content = "Remove", Padding = new Thickness(8, 0, 8, 0), Margin = new Thickness(6, 0, 0, 0), IsEnabled = !required,
                ToolTip = required ? "End of text is always there" : token.Purpose is { } p ? $"--no-system-token {p}" : null,
            };
            button.Click += (_, _) => remove();
            DockPanel.SetDock(button, Dock.Right);
            row.Children.Add(button);
        }
        FrameworkElement text;
        if (editable)
        {
            var box = new TextBox { Text = TokenizerSystemTokens.Escape(token.Text), Width = 220, FontFamily = (FontFamily)FindResource("MonoFont"), VerticalAlignment = VerticalAlignment.Center };
            box.TextChanged += (_, _) =>
            {
                token.Text = Tb.TokenizerSpec.Unescape(box.Text);
                SystemTokensChanged();
            };
            text = box;
        }
        else
        {
            text = new TextBlock { Text = TokenizerSystemTokens.Escape(token.Text), Width = 220, FontFamily = (FontFamily)FindResource("MonoFont"), VerticalAlignment = VerticalAlignment.Center };
        }
        DockPanel.SetDock(text, Dock.Left);
        row.Children.Add(text);
        row.Children.Add(new TextBlock
        {
            Text = known?.Meaning ?? "Your own: one token, with no purpose the configs know.",
            TextWrapping = TextWrapping.Wrap, Margin = new Thickness(10, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center,
            Foreground = (Brush)FindResource("IdleBrush"), FontSize = 11.5,
        });
        return row;
    }

    private TextBlock Help(string text) =>
        new() { Text = text, Style = (Style)FindResource("HelpText"), Margin = new Thickness(0, 0, 0, 4) };

    /// <summary>A text for a new custom token not already in the list.</summary>
    private static string FreeText(IReadOnlyList<TokenizerSystemToken> tokens)
    {
        for (int i = 0; ; i++)
        {
            string text = $"<|custom_{i}|>";
            if (tokens.All(t => t.Text != text))
            {
                return text;
            }
        }
    }
}
