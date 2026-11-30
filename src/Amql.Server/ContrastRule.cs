namespace Amql.Server;

/// <summary>
/// Which steps of a reply contrastive context decoding may change. The contrast sharpens a reply
/// towards what its context says; whether to act (open a call) and how a call is written (its tool,
/// its parameter names, its markup) are not things the context says, and contrasting them can talk
/// the model out of a call it would make ("open the file" answered with invented contents instead
/// of the read). So those steps are decided on the model's own logits, and only free text and the
/// values inside a call's arguments are contrasted.
/// <para>
/// Whether a call opens at a step is not known before its token is chosen, so the model's own first
/// choice stands for it: where that token would begin a call's opening (or end the message before a
/// call, for a template that names the call first), or the opening is already under way, the step is
/// the model's. Inside a call, a step is contrasted only when the call is in a value and the model's
/// own first choice keeps it there; the token that closes a value is the call's structure.
/// </para>
/// </summary>
public static class ContrastRule
{
    /// <param name="call">The call being written, or null outside one.</param>
    /// <param name="callMayOpen">Outside a call: whether one may open at this point of the reply.</param>
    /// <param name="callOpen">The text that opens a call.</param>
    /// <param name="openMatch">How much of <paramref name="callOpen"/> the reply's text already ends with.</param>
    /// <param name="ownTop">The text of the model's own first choice (its logits before the contrast).</param>
    /// <param name="ownTopEndsMessageForCall">The model's own first choice is the token that ends the message before a call.</param>
    public static bool Contrasts(ICallConstraint? call, bool callMayOpen, string callOpen, int openMatch, string ownTop, bool ownTopEndsMessageForCall)
    {
        if (call is not null)
        {
            return call.InValue && call.InValueAfter(ownTop);
        }
        if (!callMayOpen)
        {
            return true;
        }
        return openMatch == 0 && !ownTopEndsMessageForCall && !BeginsCall(callOpen, ownTop);
    }

    /// <summary>Whether <paramref name="piece"/>, written where no part of a call's opening stands yet,
    /// writes the opening whole or ends partway into it.</summary>
    public static bool BeginsCall(string callOpen, string piece)
    {
        if (callOpen.Length == 0)
        {
            return false;
        }
        int match = 0;
        foreach (char c in piece)
        {
            match = c == callOpen[match] ? match + 1 : c == callOpen[0] ? 1 : 0;
            if (match == callOpen.Length)
            {
                return true;
            }
        }
        return match > 0;
    }
}
