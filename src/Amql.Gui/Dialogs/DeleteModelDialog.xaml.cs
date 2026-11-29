using System.Windows;
using System.Windows.Controls;
using Amql.Gui.Services;

namespace Amql.Gui.Dialogs;

/// <summary>
/// Asks before a model is deleted from disk: what goes, where it goes, and what
/// else it touches. A delete that cannot be undone (a network share) needs the
/// model's name typed; one that must not happen now (the server has it loaded)
/// cannot be confirmed at all.
/// </summary>
public partial class DeleteModelDialog : Window
{
    private readonly ModelDeletion.Plan _plan;

    public DeleteModelDialog(ModelDeletion.Plan plan)
    {
        InitializeComponent();
        _plan = plan;
        TitleText.Text = $"Delete {plan.Name}?";
        WarningList.ItemsSource = plan.Warnings;
        DeleteText.Text = plan.Permanent ? "Delete for good" : "Move to Recycle Bin";
        if (plan.Blocker is not null)
        {
            BlockerText.Text = plan.Blocker;
            BlockerText.Visibility = Visibility.Visible;
            return;
        }
        if (plan.Permanent)
        {
            ConfirmLabel.Text = $"Type the model's name, {plan.Name}, to delete it for good:";
            ConfirmPanel.Visibility = Visibility.Visible;
            Loaded += (_, _) => ConfirmBox.Focus();
        }
        else
        {
            DeleteButton.IsEnabled = true;
        }
    }

    private void OnConfirmChanged(object sender, TextChangedEventArgs e) =>
        DeleteButton.IsEnabled = _plan.Blocker is null && string.Equals(ConfirmBox.Text.Trim(), _plan.Name, StringComparison.Ordinal);

    private void OnDelete(object sender, RoutedEventArgs e)
    {
        DialogResult = true;
    }
}
