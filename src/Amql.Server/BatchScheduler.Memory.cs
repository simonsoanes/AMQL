namespace Amql.Server;

// The hidden state a reply with a memory reads (GenerationRun.Memory.cs): the engine keeps each
// row's final-normed state after a pass once such a reply is admitted (off until then, and then
// on for good: it costs a norm over the batch's rows and a small copy a step), the prompt's last
// state is copied right after its prefill, and each step's is read in place by the reply's row.
internal sealed partial class BatchScheduler
{
    private bool _hiddenRefused;

    private void KeepHiddenFor(Job job)
    {
        if (!job.Run.WantsHidden || _engine.KeepHidden || _hiddenRefused)
        {
            return;
        }
        try
        {
            Device(() =>
            {
                _engine.KeepHidden = true;
                return 0;
            });
            _log?.Invoke("memory: the engine keeps each row's hidden state after a pass from now on");
        }
        catch (InvalidOperationException e)
        {
            _hiddenRefused = true;
            _log?.Invoke($"memory: the hidden state cannot be kept ({e.Message}); memory packs look nothing up on this model");
        }
    }

    /// <summary>The prompt's last hidden state, copied: the next prefill (another prompt, a
    /// contrast's second one) overwrites it.</summary>
    private float[]? FirstHidden(Job job) =>
        job.Run.WantsHidden && _engine.KeepHidden ? Device(() => _engine.HostPrefillHidden() is { Length: > 0 } row ? row.ToArray() : null) : null;

    private void HiddenFor(Job job, float[]? first)
    {
        if (job.Run.WantsHidden && _engine.KeepHidden)
        {
            job.Run.UseHidden(first, () => _engine.HostHidden(job.Row));
        }
    }
}
