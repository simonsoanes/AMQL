namespace Amql.Server;

// A reply reads the last step's logits (and its hidden state, with a memory) in place, from the engine's host buffers,
// when it chooses its next token at the start of the next iteration. Device work of another owner between the two (a
// bake's guest turn, BatchScheduler.Guest.cs) would write those buffers first, so before it runs the reply copies them.

internal sealed partial class GenerationRun
{
    private bool _detached;   // the rows read since the last step are copies

    /// <summary>
    /// Copies the rows this reply reads in place from the engine's host buffers (the step's logits, the contrast's
    /// row, the hidden state), so device work of another owner before its next token leaves its choice as it was.
    /// Once per step: the next <see cref="Fed"/> reads in place again.
    /// </summary>
    public void Detach()
    {
        if (_detached || Result is not null)
        {
            return;
        }
        if (_logits is { } logits)
        {
            var copy = logits().ToArray();
            _logits = () => copy;
        }
        if (_without is { } without)
        {
            var copy = without().ToArray();
            _without = () => copy;
        }
        if (_firstHidden is null && _hidden is { } hidden && WantsHidden)
        {
            _firstHidden = hidden().ToArray();
        }
        _detached = true;
    }
}
