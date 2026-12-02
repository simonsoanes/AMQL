using System.Windows;
using Amql.Gui.Services;

namespace Amql.Gui.Dialogs;

/// <summary>Adds or edits one of the other servers a model can run across: its name and cluster address.</summary>
public partial class ClusterServerDialog : Window
{
    private readonly ClusterModel _cluster;
    private readonly int? _index;

    public ClusterServerDialog(ClusterModel cluster, int? index)
    {
        _cluster = cluster;
        _index = index;
        InitializeComponent();
        if (index is { } i && i < cluster.Settings.Servers.Count)
        {
            Title = "Edit server";
            NameBox.Text = cluster.Settings.Servers[i].Name;
            AddressBox.Text = cluster.Settings.Servers[i].Address;
        }
        else
        {
            Title = "Add a server";
        }
        Loaded += (_, _) => (index is null ? NameBox : AddressBox).Focus();
    }

    private void OnSave(object sender, RoutedEventArgs e)
    {
        if (_cluster.SaveServer(_index, NameBox.Text, AddressBox.Text) is { } problem)
        {
            MessageBox.Show(this, problem, Title, MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }
        DialogResult = true;
    }
}
