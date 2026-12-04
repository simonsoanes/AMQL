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
            if (cluster.Settings.Servers[i].HasOwnKey)
            {
                _hadOwnKey = true;
                OwnKeyCheck.IsChecked = true;
                KeyNote.Text = "Its own key is saved: leave the box empty to keep it, or type a new one to replace it.";
            }
        }
        else
        {
            Title = "Add a server";
        }
        Loaded += (_, _) => (index is null ? NameBox : AddressBox).Focus();
    }

    private bool _hadOwnKey;

    private void OnOwnKeyChanged(object sender, RoutedEventArgs e) => KeyBox.IsEnabled = OwnKeyCheck.IsChecked == true;

    private void OnSave(object sender, RoutedEventArgs e)
    {
        bool own = OwnKeyCheck.IsChecked == true;
        if (own && !_hadOwnKey && KeyBox.Password.Length == 0)
        {
            MessageBox.Show(this, "Enter the cluster key that server holds, or untick the box to use this server's key.", Title,
                MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }
        if (_cluster.SaveServer(_index, NameBox.Text, AddressBox.Text, own ? KeyBox.Password : null, useThisServersKey: !own) is { } problem)
        {
            MessageBox.Show(this, problem, Title, MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }
        DialogResult = true;
    }
}
