using System.Text.Json;
using Amql.Cli;

namespace Amql.Server;

// A reply that looks unreliable, generated again at a higher reasoning effort (Escalation.cs; docs/server.md,
// "Effort escalation"): what the chat and Responses routes share.
public static partial class ServerApp
{
    /// <summary>What a request asks for, checked before anything is generated: an effort the model's template refuses
    /// is a 400 now, not a failure after the first reply was written. Null when it asks for nothing, and for
    /// structured output, whose replies do not reason at any effort.</summary>
    private static Escalation? EscalationOf(ModelHost model, JsonElement body, JsonFormat? format)
    {
        if (Escalation.Parse(body) is not { } escalation || format is not null)
        {
            return null;
        }
        try
        {
            // One short message: the effort is what is being tried, not the conversation.
            model.Generator!.Template.Apply([new ChatMessage("user", "x")], Reasons(escalation.To) && model.Generator.Thinks, null,
                TemplateVariables(body, escalation.To, escalated: true));
        }
        catch (ChatTemplateException e)
        {
            throw new ApiException(400, $"'amql.escalate' names an effort this model does not take: {e.Message}", param: "amql.escalate");
        }
        return escalation;
    }

    /// <summary>Whether a reply at this effort thinks.</summary>
    private static bool Reasons(string effort) => effort is not ("none" or "minimal" or "off");

    /// <summary>The template's variables: the request's effort and its <c>chat_template_kwargs</c>. An escalated turn
    /// has the effort escalated to, whatever the request said for its first reply.</summary>
    private static Dictionary<string, JsonElement> TemplateVariables(JsonElement body, string? effort, bool escalated)
    {
        var variables = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        if (effort is not null && body.TryGetProperty("reasoning_effort", out var asked) && asked.ValueKind == JsonValueKind.String)
        {
            variables["reasoning_effort"] = asked;
        }
        if (body.TryGetProperty("chat_template_kwargs", out var kw) && kw.ValueKind == JsonValueKind.Object)
        {
            foreach (var v in kw.EnumerateObject().Where(v => v.Name is not ("enable_thinking" or "thinking_budget")))
            {
                variables[v.Name] = v.Value;
            }
        }
        if (escalated)
        {
            variables["reasoning_effort"] = JsonSerializer.SerializeToElement(effort);
        }
        return variables;
    }

    /// <summary>The logprobs to generate the first reply with: the client's, else top-1 where the reply's entropy is
    /// asked about. Not beside a vote, which does not run with logprobs: the vote is the better judge.</summary>
    private static int? FirstLogprobs(Escalation? escalation, ChatTurn turn, int? asked) =>
        asked ?? (escalation is { Unconfident: true } && turn.Params.Vote is null ? 1 : null);

    /// <summary>The turn that generates an unreliable reply again, and why; null when the reply stands: no signal fired,
    /// it made a call, the client has gone, or the higher effort would change nothing or cannot be run. The caller
    /// disposes the turn's adapters.</summary>
    private static (ChatTurn Turn, string Because)? Escalated(HttpContext ctx, ModelHost model, JsonElement body, ServerSettings settings,
        List<ChatMessage> messages, List<JsonElement>? tools, int maxTokens, Escalation? escalation, ChatTurn turn, GenerationResult result, ReplyParser reply)
    {
        if (escalation is null || reply.ToolCalls.Count > 0 || ctx.RequestAborted.IsCancellationRequested || escalation.Reason(result) is not { } because)
        {
            return null;
        }
        ChatTurn higher;
        try
        {
            higher = Turn(model, body, settings, messages, tools, maxTokens, escalation.To, null, ctx.Request.Headers["X-Session-Affinity"].ToString(),
                KvSession.Of(ctx.Request.Headers), SelfUrl(ctx), escalated: true);
        }
        catch (ApiException e)
        {
            Log($"{model.Id}: {because}, but the reply stands: {e.Message}");
            return null;
        }
        // The same prompt is the same effort (or a template that reads none); a prompt that fills the context has no room for a reply.
        if (higher.Prompt.AsSpan().SequenceEqual(turn.Prompt) || higher.Prompt.Length >= model.Generator!.ContextLength)
        {
            higher.Adapters?.Dispose();
            return null;
        }
        Log($"{model.Id}: {because}: generated again at effort '{escalation.To}'");
        return (higher, because);
    }
}
