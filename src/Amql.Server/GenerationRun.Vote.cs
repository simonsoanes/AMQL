namespace Amql.Server;

// Fork and vote, the reply's side: it pauses where its reasoning closes, gives the scheduler what a
// branch needs (the tokens so far, the logits for the first answer token), goes on as answer 0 with
// its answer held back, and ends with whichever answer the vote chose. See AnswerVote.
internal sealed partial class GenerationRun
{
    private enum VoteState { Unknown, Off, Wanted, Paused, Voting }

    private VoteState _voteState;
    private string? _voteNote;   // why a requested vote did not run
    private bool _muted;         // the answer is generated but not sent until the vote is in

    /// <summary>The vote asked for, if any.</summary>
    public VoteSettings? Vote => _p.Vote;

    /// <summary>The reply has reached the close of its reasoning and waits to be forked
    /// (<see cref="Next"/> returned null without a result).</summary>
    public bool AtFork => _voteState == VoteState.Paused && Result is null;

    /// <summary>The reply's text at the fork: everything up to and including the reasoning's close.</summary>
    public string ForkText { get; private set; } = string.Empty;

    /// <summary>Tokens generated at the fork.</summary>
    public int ForkAt { get; private set; }

    /// <summary>The logits after the last token before the fork (each answer's first token is drawn from them).</summary>
    public float[] ForkLogits { get; private set; } = [];

    /// <summary>Tokens generated so far (the reasoning, at the fork).</summary>
    public IReadOnlyList<int> Generated => _generated;

    /// <summary>Tokens an answer may take after the fork.</summary>
    public int AnswerRoom => _budget - _generated.Count;

    /// <summary>A requested vote will not run, and why (the reply answers once).</summary>
    public void DeclineVote(string why)
    {
        if (_p.Vote is not null && _voteState is VoteState.Unknown or VoteState.Wanted or VoteState.Paused)
        {
            _voteState = VoteState.Off;
            _voteNote = why;
        }
    }

    /// <summary>After the fork: answer 0 goes on, its answer held until the vote is in
    /// (<paramref name="voting"/>), or sent as it comes when the vote did not run.</summary>
    public void Resume(bool voting, string? why = null)
    {
        if (voting)
        {
            _voteState = VoteState.Voting;
            _muted = true;
        }
        else
        {
            _voteState = VoteState.Off;
            _voteNote = why;
        }
    }

    /// <summary>The reply ends as the vote chose: the reasoning already sent, then the chosen answer.</summary>
    public void Conclude(GenerationResult result)
    {
        // What the client has is what was sent at the fork; a stop string in the held answer moved
        // _emitted on without sending anything.
        _emitted = _sentAtFork;
        _muted = false;
        Result = result;
        Emit(result.Text);
    }

    private string _sentAtFork = string.Empty;

    /// <summary>An answer of this reply's vote: the same prompt and reasoning, then its own draws,
    /// at the vote's temperature, from a seed of its own. It is a reply that does not think.</summary>
    public GenerationRun Branch(int index)
    {
        var vote = _p.Vote ?? throw new InvalidOperationException("the reply has no vote");
        var p = _p with
        {
            Thinking = false, ThinkOpened = false, ThinkingBudget = 0, Forced = null, Vote = null, Images = null,
            Temperature = vote.Temperature,
            TopP = _p.TopP < 1f ? _p.TopP : VoteSettings.TopP,
            TopK = _p.TopK > 0 ? _p.TopK : VoteSettings.TopK,
            Seed = unchecked(_p.Seed + 7919 * index),
            MaxTokens = AnswerRoom,
            // The rules that read the reply's text see all of it, as answer 0's do.
            Prefill = (_p.Prefill ?? "") + ForkText,
        };
        return new GenerationRun(_g, [.. Prompt, .. _generated], p, null, _cancel, null);
    }

    /// <summary>The report of a vote that was asked for and did not run.</summary>
    private VoteReport? VoteNotRun() =>
        _p.Vote is not null && _voteState == VoteState.Off ? new VoteReport(1, 1, 0, 0, null, 0, _voteNote) : null;

    /// <summary>Whether the reply stops here for its answers to be forked: its reasoning has just closed
    /// (the close token run, and whatever a thinking budget forced after it).</summary>
    private bool PauseForVote()
    {
        if (_voteState == VoteState.Unknown)
        {
            _voteState = VoteState.Wanted;
            string? why = _p.Vote is null ? "" :
                !_p.Thinking ? "the reply does not reason" :
                _p.Json is not null ? "structured output" :
                _p.Forced is not null ? "a call is forced (tool_choice)" :
                _p.Tools is { Count: > 0 } ? "the request offers tools: an answer may be a call, and calls are not voted on" :
                _logprobsTopK is not null ? "logprobs were asked for" :
                _g.ThinkClose is null ? "the template's thinking close is not one token" :
                null;
            if (why is not null)
            {
                _voteState = VoteState.Off;
                _voteNote = why.Length == 0 ? null : why;
            }
        }
        if (_voteState != VoteState.Wanted || !_thinkClosed || _forced.Count > 0)
        {
            return false;
        }
        int closeAt = _g.ThinkClose is { } close ? _generated.LastIndexOf(close) : -1;
        if (closeAt < 0)
        {
            DeclineVote("the reply chose not to reason");
            return false;
        }
        // A close of several tokens (its first is ThinkClose) is whole once the text shows it.
        if (!Text().TrimEnd().EndsWith("</think>", StringComparison.Ordinal))
        {
            if (_generated.Count - closeAt > 16)
            {
                DeclineVote("the reasoning's close was not written whole");
            }
            return false;
        }
        if (AnswerRoom < 1)
        {
            DeclineVote("no tokens left for an answer");
            return false;
        }
        _voteState = VoteState.Paused;
        ForkText = Text();
        ForkAt = _generated.Count;
        Emit(ForkText);
        _sentAtFork = _emitted;
        // The step that gave these logits is overwritten by the next; the answers start from a copy.
        var row = _logits().ToArray();
        ForkLogits = row;
        _logits = () => row;
        return true;
    }
}
