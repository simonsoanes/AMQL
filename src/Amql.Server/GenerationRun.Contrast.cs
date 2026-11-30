using Amql.Inference;

namespace Amql.Server;

// Contrastive context decoding in a reply's step: the logits with the context and the logits of the
// second sequence (the prompt without it, fed the same reply) are combined first, and everything
// after (the n-gram and copy priors, the grammar of a call, the adapters, the sampler) reads the
// combined row as it would the model's. See ContrastPrompt and ContextContrast.
internal sealed partial class GenerationRun
{
    private LogitsRow? _without;
    private float[]? _contrasted;
    private bool _contrastNow;

    /// <summary>Steps contrasted, steps where it changed the top token, and steps where a call's
    /// grammar allowed nothing it left plausible (the model's own logits chose then).</summary>
    public int ContrastSteps, ContrastChanged, ContrastFallbacks;

    /// <summary>The reply's contrast, if it has one.</summary>
    public ContrastPlan? Contrast => _p.Contrast;

    /// <summary>Every token of the reply so far, forced ones included: what the second sequence is fed.</summary>
    public IReadOnlyList<int> Generated => _generated;

    /// <summary>Whether the next step is contrasted: the reply has a contrast, is not over, and is in
    /// its answer (or the contrast covers its thinking too).</summary>
    public bool WantsContrast => _p.Contrast is { } c && !_contrastDropped && Result is null && (c.InThinking || !_p.Thinking || _thinkClosed);

    private bool _contrastDropped;

    /// <summary>The second sequence could not run: the reply goes on plain.</summary>
    public void DropContrast() => _contrastDropped = true;

    /// <summary>The second sequence's logits after the same tokens as <see cref="Fed"/>'s (call after it).</summary>
    public void FedWithout(LogitsRow without) => _without = without;

    /// <summary>The logits a step starts from: the model's, or contrasted.</summary>
    private ReadOnlySpan<float> Base() => _contrastNow ? _contrasted : _logits();

    private void ContrastStep()
    {
        _contrastNow = false;
        if (_without is not { } without || _p.Contrast is not { } plan || _forced.Count > 0 || !WantsContrast)
        {
            return;
        }
        var with = _logits();
        _contrasted ??= new float[with.Length];
        var step = ContextContrast.Combine(with, without(), plan.Alpha, plan.Plausibility, _contrasted);
        if (step.Plausible == 0)
        {
            return;
        }
        _contrastNow = true;
        ContrastSteps++;
        if (step.Changed)
        {
            ContrastChanged++;
        }
    }
}
