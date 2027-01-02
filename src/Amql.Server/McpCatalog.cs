using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Server;

/// <summary>
/// One operation of the HTTP API as an MCP tool: which route it is, and what a client is told about it.
/// <para>Arguments are written <c>name[@wire][!][:type] description</c>: <c>!</c> marks a required one, <c>@wire</c>
/// the route's own name for it when that would clash, and the type is string (when left out), int, number, bool,
/// array, strings, object, any, or the values allowed (<c>a|b|c</c>).</para>
/// </summary>
internal sealed record McpOperation(string Group, string Method, string Route, string Name, string Description)
{
    public string[] Query { get; init; } = [];

    /// <summary>The fields of a JSON body (argument <c>body</c>); null when the route takes none. Fields not listed
    /// are passed on as they are, so the route's own checks decide.</summary>
    public string[]? Body { get; init; }

    public bool BodyRequired { get; init; }

    /// <summary>The fields of a multipart form (argument <c>form</c>), sent with <c>files</c>.</summary>
    public string[]? Form { get; init; }

    /// <summary>The content type of a body of bytes (<c>content</c> or <c>content_base64</c>); null when it takes none.</summary>
    public string? Raw { get; init; }

    /// <summary>The route answers ranges: <c>offset</c> and <c>length</c> ask for a piece.</summary>
    public bool Ranged { get; init; }

    /// <summary>The route can stream its answer: a tool call has one answer, so it is asked not to.</summary>
    public bool Streams { get; init; }

    /// <summary>Changes nothing on the server. GET routes are; others say so.</summary>
    public bool ReadOnly { get; init; } = Method == "GET";

    /// <summary>Takes something away, or replaces or interrupts what is running. DELETE routes are; others say so.</summary>
    public bool Destructive { get; init; } = Method == "DELETE";

    /// <summary>A route the catalogue does not describe: its query is passed on as given.</summary>
    public bool Undescribed { get; init; }
}

/// <summary>What the MCP endpoint says about each route of the server. A route that is not here still gets a tool
/// (<see cref="Undescribed"/>); McpServerTests fails until it is described.</summary>
internal static partial class McpCatalog
{
    private static readonly string[] TraceFields =
    [
        "prompt!:string The prompt", "steps:int Tokens to generate, 1 to 4096 (8), or -1 to run until an end token", "temperature:number 0 for greedy (0)",
        "chat:bool Wrap the prompt in the model's chat template", "logit_lens:bool What each layer would have said",
        "attention:bool Each head's last attention row", "max_ram_gb:number Memory for the weights read (10)",
    ];

    public static readonly IReadOnlyDictionary<string, string> Groups = new Dictionary<string, string>
    {
        ["inference"] = "chat, responses, embeddings, decisions, classification, transcription, speech, images",
        ["models"] = "the models served: list, add, load, unload, settings, prompt prefixes",
        ["adapters"] = "a model's adapters, its dynamic adapters, and adapter build runs",
        ["containers"] = "the model store: list, upload, commit, fold, versions, explore",
        ["training"] = "training runs, validation runs, optimise runs, persona runs, trained weights",
        ["micromodels"] = "micromodels: create, train, predict, observe, versions",
        ["voices"] = "the voices speech uses",
        ["cluster"] = "distributed models, cluster keys and memberships",
        ["compute"] = "exact arithmetic and logic: an expression evaluated or tested by the server, with no model",
        ["system"] = "health, status, host, version, update, peers, backup",
        ["internal"] = "what one server asks of another (prompt state and versions sent by a peer)",
        ["other"] = "routes with no description yet",
    };

    /// <summary>Routes that are WebSockets or never end, which a tool call cannot be. What they do is there another way:
    /// transcribe, chat and speak; micromodel_predict and micromodel_observe; get_status.</summary>
    public static readonly IReadOnlySet<string> Sockets = new HashSet<string> { "/v1/realtime", "/amql/micromodels/stream", "/amql/status/stream" };

    private const string ModelField = "model The model's id (list_models); may be left out when one model serves this";
    private const string PeersNone = "peers:none 'none' changes this server only, not its peers";
    private const string When = "when:idle 'idle' waits for a moment between replies";
    private const string Within = "within_s:number With when=idle: seconds to wait for that moment";
    private const string HfToken = "hfToken A Hugging Face token for this request";
    private const string RunArguments = "arguments:strings Command-line options, each option and value its own string";

    private static readonly string[] Distribution =
    [
        "nodes!:array The other nodes: \"host:port\", or {\"address\", \"capacity\"}",
        "capacity:any What this host gives the model: bytes, or text such as \"12GiB\"",
        "context:int Tokens of KV cache to plan for",
        "key_name One of this host's cluster keys",
        "key The distribution's own shared secret (instead of key_name)",
    ];

    private static readonly string[] Decision =
    [
        ModelField,
        "state!:any What is decided on: text, an object or an array",
        "questions!:object Question ids to {\"type\": \"choice|score|noul\", \"instructions\", \"criteria\"}: criteria is option names to descriptions (choice), a list of levels (score), or true/false (noul)",
    ];

    public static readonly IReadOnlyList<McpOperation> All =
    [
        // ── inference ──
        new("inference", "POST", "/v1/chat/completions", "chat_completion", "Answer a conversation with a chat model (OpenAI chat completions).")
        {
            BodyRequired = true, ReadOnly = true, Streams = true,
            Body =
            [
                ModelField,
                "messages!:array The conversation: [{\"role\": \"system|user|assistant|tool\", \"content\": …}]",
                "max_tokens:int The most tokens to write",
                "temperature:number 0 is greedy",
                "top_p:number Nucleus sampling", "top_k:int 0 is off", "seed:int Repeats a sampled reply",
                "stop:any Up to 4 strings that end the reply",
                "tools:array Functions the model may call", "tool_choice:any auto, none, required, or one function",
                "response_format:object Structured output: {\"type\": \"json_schema\", …}",
                "reasoning_effort Thinking: none or minimal turns it off",
                "chat_template_kwargs:object Passed to the model's template, e.g. {\"enable_thinking\": true}",
                "logprobs:bool Give each token's logprob", "top_logprobs:int 1 to 20",
                "vote:any Fork the answer K times after the reasoning and return the majority",
                "amql:object The server's extensions, e.g. {\"escalate\": \"high\"}: an unreliable reply is generated again at that reasoning effort",
            ],
        },
        new("inference", "POST", "/v1/responses", "create_response", "Answer with a chat model (OpenAI Responses API); previous_response_id goes on from an earlier one.")
        {
            BodyRequired = true, ReadOnly = true, Streams = true,
            Body =
            [
                ModelField, "input!:any Text, or a list of input items", "instructions The system message",
                "previous_response_id Go on from this response", "max_output_tokens:int The most tokens to write",
                "temperature:number 0 is greedy", "top_p:number Nucleus sampling",
                "reasoning:object {\"effort\": \"none|minimal|low|medium|high\"}",
                "tools:array Functions the model may call", "tool_choice:any auto, none, required, or one function",
                "text:object Structured output: {\"format\": …}", "store:bool Keep it for previous_response_id",
            ],
        },
        new("inference", "POST", "/v1/embeddings", "create_embeddings", "Embed text with an embedding model.")
        {
            BodyRequired = true, ReadOnly = true,
            Body = [ModelField, "input!:any A string, a list of strings, or token ids", "encoding_format:float|base64 How vectors are written", "dimensions:int Must be the model's own size"],
        },
        new("inference", "POST", "/v1/classify", "classify", "Classify text with a sequence classifier.")
        {
            BodyRequired = true, ReadOnly = true,
            Body = [ModelField, "input!:any Text, {\"text\"}, {\"premise\", \"hypothesis\"}, or a list of those objects", "format:json|labels|csv|jsonl How the answer is written"],
        },
        new("inference", "POST", "/v1/decisions", "decide", "Answer questions with a decision model (TypeSafe's API).") { BodyRequired = true, ReadOnly = true, Body = Decision },
        new("inference", "POST", "/v1/systemone", "decide_systemone", "The same as decide, on OpenJEV's path.") { BodyRequired = true, ReadOnly = true, Body = Decision },
        new("inference", "POST", "/api/v1/decisions", "decide_enveloped", "The same as decide, answered as jevai.org does: {code, message, data}.") { BodyRequired = true, ReadOnly = true, Body = Decision },
        new("inference", "POST", "/v1/audio/transcriptions", "transcribe", "Transcribe a recording. Send it in files as 'file'.")
        {
            ReadOnly = true, Streams = true,
            Form = [ModelField, "language The language spoken", "prompt Words to expect", "response_format:json|text|verbose_json How the answer is written"],
        },
        new("inference", "POST", "/v1/audio/speech", "speak", "Say text aloud; answers with the audio.")
        {
            BodyRequired = true, ReadOnly = true, Streams = true,
            Body =
            [
                ModelField, "input!:string What to say", "voice A voice (list_voices); the default voice when left out",
                "response_format:wav|mp3|flac|opus|pcm The audio's format (wav)", "speed:number 0.25 to 4",
                "language A language the model knows", "seed:int Repeats a reading",
            ],
        },
        new("inference", "POST", "/v1/images/generations", "generate_image", "Make an image from a prompt; answers with the image.")
        {
            BodyRequired = true, ReadOnly = true,
            Body = [ModelField, "prompt!:string What to draw", "size Width x height, e.g. 1024x1024", "seed:int Repeats an image"],
        },

        // ── models ──
        new("models", "GET", "/v1/models", "list_models", "List the models served: capabilities, state, context, defaults."),
        new("models", "GET", "/v1/models/{id}", "get_model", "One model: capabilities, state, context, adapters, defaults."),
        new("models", "PUT", "/v1/models/{id}", "put_model", "Add a model to the server, or replace its settings (a loaded one is unloaded first).")
        {
            BodyRequired = true, Destructive = true,
            Body =
            [
                "path!:string The container's folder on the server", "load:bool Load it now",
                "adapters:strings Entail adapter folders", "loras:array LoRA folders, or {\"path\", \"weight\"}",
                "think:bool Think unless a request says otherwise", "thinking_budget:int Thinking tokens; 0 is no limit",
                "max_tokens:int Default reply length", "temperature:number Default temperature", "top_p:number Default top_p", "top_k:int Default top_k",
                "format:nvfp4|mxfp4|fp16 The weights' format on the GPU", "max_context:any A context length other than the model's own",
                "rope_extend How the context is extended (with max_context)", "kv_dir A folder for paged-out prompt state",
                "idle_minutes:number Unload after this long without a request", "ngram_packs:strings N-gram packs to use",
                "dynamic_adapters:off|record|on|auto Dynamic adapters", "cluster:object A distribution, as put_model_cluster takes",
            ],
        },
        new("models", "DELETE", "/v1/models/{id}", "delete_model", "Take a model off the server, after its requests in flight. Its container stays on disk."),
        new("models", "POST", "/v1/models/{id}/load", "load_model", "Load a model and wait until it serves."),
        new("models", "POST", "/v1/models/{id}/unload", "unload_model", "Unload a model after its requests in flight; the next request loads it again.")
            { Destructive = true, Body = ["if_idle:bool Refuse instead when requests are in flight"] },
        new("models", "GET", "/v1/models/{id}/settings", "get_model_settings", "The settings a model carries in its container, with what each means and its value."),
        new("models", "PUT", "/v1/models/{id}/settings", "put_model_settings", "Change settings a model carries in its container.")
            { BodyRequired = true, Query = [PeersNone], Body = ["settings!:object Setting names and values; null unsets one", "reload:bool Load the model again when a setting needs it"] },
        new("models", "GET", "/amql/prefixes", "list_prefixes", "The frequent prompt prefixes each model keeps on disk."),
        new("models", "DELETE", "/amql/prefixes", "clear_prefixes", "Delete every frequent prompt prefix kept on disk."),
        new("models", "GET", "/v1/models/{id}/experts", "list_model_experts", "The concepts, groups and aliases a request to a mixture-of-experts model may name to lean its router towards their experts."),
        new("models", "GET", "/amql/models/{id}/explore", "explore_model", "What a model's container holds: architecture, objects, adapters, what is running."),
        new("models", "GET", "/amql/models/{id}/explore/tensors", "explore_model_tensors", "The tensors of one object of a model's container.") { Query = ["object!:string An object explore_model lists"] },
        new("models", "GET", "/amql/models/{id}/explore/tensor", "explore_model_tensor", "One tensor of a model's container: statistics and a corner of its values.")
            { Query = ["object!:string An object explore_model lists", "tensor@name!:string The tensor's name", "rows:int Rows to show", "cols:int Columns to show"] },
        new("models", "GET", "/amql/models/{id}/explore/experts", "explore_model_experts", "What the experts of a mixture-of-experts model are for, from its expert map: a concept's value for every expert, one expert's value for every concept, or the concept each expert is most for.")
            { Query = ["concept:string A concept, alias or group explore_model lists under experts", "layer:int One expert's layer, with expert", "expert:int Its number in the layer"] },

        new("models", "POST", "/amql/models/{id}/trace", "trace_model", "Run a prompt through a model's container on the CPU and record what every operator did at each step (norms, times, top tokens). The served model is not used; its adapters are not applied.")
            { BodyRequired = true, ReadOnly = true, Streams = true, Body = TraceFields },

        // ── adapters ──
        new("adapters", "GET", "/v1/models/{id}/adapters", "list_adapters", "The Entail and LoRA adapters a model runs, and those it has and does not run (inactive)."),
        new("adapters", "PUT", "/v1/models/{id}/adapters/{name}", "put_adapter", "Add an adapter to a model while it serves, or replace one: name a folder in body, or send a zip of it in content_base64.")
        {
            Raw = "application/zip", Destructive = true,
            Query = ["kind:entail|lora With a zip: its kind, when it is not clear", "weight:number With a zip: a LoRA's weight", When, Within, PeersNone],
            Body = ["path A folder on the server", "store A folder of the model store", "kind:entail|lora Its kind, when it is not clear", "weight:number A LoRA's weight"],
        },
        new("adapters", "DELETE", "/v1/models/{id}/adapters/{name}", "delete_adapter", "Take an adapter off a model while it serves.")
            { Query = ["kind:entail|lora Which, when both kinds have the name", When, Within, PeersNone] },
        new("adapters", "PUT", "/v1/models/{id}/adapters/{name}/enabled", "switch_adapter", "Switch an adapter of a model off (its files and weight are kept) or on again. list_adapters gives those that are off as inactive.")
            { BodyRequired = true, Query = ["kind:entail|lora Which, when both kinds have the name", When, Within, PeersNone], Body = ["enabled!:bool On or off"] },
        new("adapters", "GET", "/v1/models/{id}/virtual-tokens", "list_virtual_tokens", "The prompt- and prefix-tuning adapters a model holds (baked into its container or added), its default, and whether it runs them (only served one request at a time)."),
        new("adapters", "PUT", "/v1/models/{id}/virtual-tokens/{name}", "put_virtual_tokens", "Give a loaded model a prompt- or prefix-tuning adapter (amql-prompt-v1 / amql-prefix-v1) from a folder on the server; requests pick it with amql.virtual_tokens.")
            { BodyRequired = true, Body = ["path!:string The adapter's folder on the server"] },
        new("adapters", "DELETE", "/v1/models/{id}/virtual-tokens/{name}", "delete_virtual_tokens", "Take a prompt- or prefix-tuning adapter given over the API off a model."),
        new("adapters", "POST", "/v1/models/{id}/adapters/sync", "sync_adapters", "Make every peer's model of the same container run exactly this model's adapters.") { Destructive = true },
        new("adapters", "GET", "/v1/models/{id}/dynamic-adapters", "get_dynamic_adapters", "A model's dynamic adapters: mode, prefixes, versions, counts."),
        new("adapters", "POST", "/v1/models/{id}/dynamic-adapters/refresh", "refresh_dynamic_adapters", "Read the registry again and serve what it says."),
        new("adapters", "POST", "/v1/models/{id}/dynamic-adapters/bake", "bake_dynamic_adapter", "Train a dynamic adapter for a prompt prefix. Follow it with get_dynamic_bake.")
        {
            Query = [PeersNone],
            Body =
            [
                "prefix The prefix's hash, or \"all\"", "system The system prompt (with tools), instead of prefix",
                "messages:array Messages beginning with the system prompt, instead of system", "tools:array The tools a request sends",
                "wait:bool Answer when it has ended", "activate:bool Serve it when it passes", "dry_run:bool Train nothing", "force:bool Keep it even if its gate fails",
                "steps:int Training steps", "rank:int LoRA rank", "alpha:number LoRA alpha", "lr:number Learning rate", "layers:array Layers to train",
                "batch:int Examples a step", "min_seen:int Times a tool was seen", "holdout:number Fraction held out", "min_pass:number The gate", "early_stop:bool Stop early",
            ],
        },
        new("adapters", "GET", "/v1/models/{id}/dynamic-adapters/bake", "get_dynamic_bake", "The running or last bake: state, progress, log.") { Query = ["since:int Log lines from this one on (else the last 40)"] },
        new("adapters", "DELETE", "/v1/models/{id}/dynamic-adapters/bake", "cancel_dynamic_bake", "Cancel the running bake."),
        new("adapters", "POST", "/v1/models/{id}/dynamic-adapters/{prefix}/activate", "activate_dynamic_adapter", "Serve a kept version of a dynamic adapter.")
            { Query = [PeersNone], Body = ["version A version (vNNNN); the newest ready one when left out"] },
        new("adapters", "POST", "/v1/models/{id}/dynamic-adapters/sync", "sync_dynamic_adapters", "Make every peer's model of the same container carry this model's finished versions."),
        new("adapters", "DELETE", "/v1/models/{id}/dynamic-adapters/{prefix}", "delete_dynamic_adapter", "Stop serving a prefix's dynamic adapter; purge removes everything of it.")
            { Query = ["candidates:bool Delete its recorded candidates too", "purge:bool Remove every version, candidate and record, here and on the peers", PeersNone] },
        new("internal", "PUT", "/v1/models/{id}/dynamic-adapters/{prefix}/versions/{version}", "receive_dynamic_version", "Take a finished dynamic adapter version, a zip of its folder, as a peer sends it.")
            { Raw = "application/zip", Query = ["state:ready|active Whether to serve it", "container The container it was baked on"] },

        new("adapters", "GET", "/amql/adapter-runs", "list_adapter_runs", "List the adapter build runs."),
        new("adapters", "PUT", "/amql/adapter-runs/{name}/input/{file}", "put_adapter_run_input", "Send an input file of an adapter run (its program, data, cases…).") { Raw = "application/octet-stream" },
        new("adapters", "POST", "/amql/adapter-runs/{name}", "start_adapter_run", "Build an Entail adapter, train a LoRA, or run a self-train routine (teach the model when to use its Entail programs: several seeds, chosen on dev, gated on a sealed test) over what a model runs now.")
        {
            BodyRequired = true,
            Body =
            [
                "kind!:entail|lora|self-train What to build", "over!:string The served model it is built over",
                "program entail: the input file with the program", "constants:object entail: names and values set in it",
                "cases entail: input file of cases to answer", "silence entail: input file it should stay silent on",
                "chat:bool entail: render prompts with the chat template", "think:bool Whether prompts are rendered thinking", "max_tokens:int entail: tokens a case",
                "data lora: input file, or an hf:// dataset", "eval lora: held-out file or dataset", "anchors lora: replies to keep",
                "hot:bool lora: train on the serving model", "arguments:strings lora/self-train: lora-train options, e.g. [\"--steps\", \"200\"]",
                "programs:strings self-train: input files of Entail programs (default: the model's own adapters that have an interface)",
                "interfaces:strings self-train: their interface files", "seeds:array self-train: one candidate each (default [1234, 2, 3])",
                "train_count:int self-train: training requests (300)", "gate:object self-train: {min_gain, max_class_drop, no_more_false_executions, min_class_rate, dev_class_rate}",
                "rounds:array self-train: recipes (lists of lora-train options) tried in turn while no candidate clears the floor on dev",
                "load:any self-train: true: a candidate that passes becomes the model's router (beside the weights, picks the Entail program per request)", HfToken,
            ],
        },
        new("adapters", "GET", "/amql/adapter-runs/{name}", "get_adapter_run", "An adapter run's state."),
        new("adapters", "GET", "/v1/models/{id}/router", "get_entail_router", "Whether a model routes its Entail adapters by a self-train router, and its classes."),
        new("adapters", "DELETE", "/v1/models/{id}/router", "remove_entail_router", "Stop routing: every Entail adapter runs on every reply again."),
        new("adapters", "GET", "/amql/adapter-runs/{name}/log", "get_adapter_run_log", "An adapter run's log.") { Query = ["from:int Byte to read from"] },
        new("adapters", "GET", "/amql/adapter-runs/{name}/output", "get_adapter_run_output", "An adapter run's console lines.") { Query = ["from:int Line to read from"] },
        new("adapters", "POST", "/amql/adapter-runs/{name}/stop", "stop_adapter_run", "Stop an adapter run.") { Destructive = true },
        new("adapters", "GET", "/amql/adapter-runs/{name}/files", "list_adapter_run_files", "An adapter run's result files."),
        new("adapters", "GET", "/amql/adapter-runs/{name}/files/{**path}", "get_adapter_run_file", "Read a result file of an adapter run.") { Ranged = true },
        new("adapters", "DELETE", "/amql/adapter-runs/{name}", "delete_adapter_run", "Delete an adapter run and its files."),

        new("adapters", "GET", "/amql/author-runs", "list_author_runs", "List the authoring runs (a contract made into a qualified Entail program)."),
        new("adapters", "POST", "/amql/author-runs/{name}", "start_author_run", "Author an Entail program from a contract: a served model proposes each operation's rule and the plan, the server verifies every one on every tuple, searches when the plans fail, and qualifies the program. A POST to an existing run resumes it.")
        {
            BodyRequired = true,
            Body =
            [
                "contract:object The contract (docs/entail-authoring.md): id, inputs, output, goal, checker, operations, limits; not given when resuming",
                "over:string The served model to ask", "responses:any Recorded replies instead of a model: JSONL text or an array of {kind, target, expression}",
                "search:off|on-failure|only Bounded search over the verified operations (on-failure)", "catalogue:all|typed Which verified operations the planner is shown (all)",
                "seed:int Recorded and sent with each request", "max_tokens:int A reply's limit (512)",
                "qualify_adapter:bool Also qualify as a sparse adapter on the model's tokenizer (true when 'over' has one)", "keep_text:bool Keep prompts and replies in the record (true)",
            ],
        },
        new("adapters", "GET", "/amql/author-runs/{name}", "get_author_run", "An authoring run's state, manifest and latest lines."),
        new("adapters", "GET", "/amql/author-runs/{name}/attempts", "get_author_run_attempts", "An authoring run's attempts: each proposal, where it came from, and what the checks found.") { Query = ["from:int Attempt to read from"] },
        new("adapters", "GET", "/amql/author-runs/{name}/program", "get_author_run_program", "The qualified Entail program of an authoring run."),
        new("adapters", "POST", "/amql/author-runs/{name}/stop", "stop_author_run", "Stop an authoring run; a POST to it later resumes from its record.") { Destructive = true },
        new("adapters", "POST", "/amql/author-runs/{name}/export", "export_author_run", "Re-verify a qualified run and export its program (and adapter) to a new folder of the run's. Loads and registers nothing."),
        new("adapters", "DELETE", "/amql/author-runs/{name}", "delete_author_run", "Delete an authoring run and its files.") { Destructive = true },

        // ── compute ──
        new("compute", "POST", "/amql/expressions/evaluate", "evaluate_expression",
            "Compute an exact result instead of working it out in your head: arithmetic, counting, comparing, any whole-number or true/false logic (no dates, no fractions). " +
            "Write one Python-style expression; the server parses and evaluates it exactly (64-bit integers; an overflow or a division by zero is reported, never wrapped). " +
            "Operators: + - * // % (// rounds down), == != < <= > >=, and or not, min(…) max(…) abs(x), int(flag) bool(n), `x if cond else y`. Ints and bools do not mix: use int(flag) to count. " +
            "Example: {\"expression\": \"(price * qty) // 100 if qty >= 10 else price * qty\", \"inputs\": {\"price\": 1250, \"qty\": 12}} answers {\"ok\": true, \"type\": \"int\", \"value\": 150, …}. " +
            "\"ok\": false carries an error with a message and a position: correct the expression and call again.")
        {
            BodyRequired = true, ReadOnly = true,
            Body =
            [
                "expression!:string One expression, alone: no assignment, no code fence",
                "inputs:object The names the expression uses and their values: whole numbers, true or false, e.g. {\"a\": 7, \"late\": false}",
                "definitions:array Named expressions this one may call, each able to call those before it: [{\"name\": \"clamp\", \"inputs\": [{\"name\": \"x\", \"type\": \"int\"}], \"expression\": \"max(0, min(9, x))\"}]",
            ],
        },
        new("compute", "POST", "/amql/expressions/check", "check_expression",
            "Test a rule you wrote before relying on it: the server evaluates your expression on the cases you give, and on EVERY combination of the inputs when their ranges are small (up to 100,000 combinations), " +
            "and answers passed, or the first inputs on which it is wrong with what it gave and what was expected. Same expression language as evaluate_expression. " +
            "Example: {\"expression\": \"max(0, min(9, a + b - c))\", \"inputs\": [{\"name\": \"a\", \"type\": \"int\", \"min\": 0, \"max\": 9}, {\"name\": \"b\", \"type\": \"int\", \"min\": 0, \"max\": 9}, {\"name\": \"c\", \"type\": \"int\", \"min\": 0, \"max\": 9}], " +
            "\"cases\": [{\"inputs\": {\"a\": 2, \"b\": 3, \"c\": 9}, \"expected\": 0}], \"exhaustive\": true} answers {\"passed\": true, \"exhaustive\": {\"tuples\": 1000, \"min\": 0, \"max\": 9, …}}. " +
            "It tests the expression against what you say is expected: it cannot tell whether your cases are right.")
        {
            BodyRequired = true, ReadOnly = true,
            Body =
            [
                "expression!:string One expression, alone: no assignment, no code fence",
                "inputs:array Each input: {\"name\", \"type\": \"int\" or \"bool\", \"min\", \"max\"}; min and max are needed on every int for all combinations to be tried",
                "output:int|bool The type the result must have",
                "cases:array Examples: [{\"inputs\": {\"a\": 1, \"b\": 2}, \"expected\": 3}]",
                "exhaustive:bool Try every combination of the inputs: reports any that cannot be evaluated, and the range of results (min and max, or how often true)",
                "equals:string A second, plainer expression over the same inputs that the first must equal on every combination; \"True\" asks that a condition always holds",
                "table:array Instead of equals: the expected value for every combination in order, the last input changing fastest",
                "definitions:array Named expressions this one may call, each with its own inputs and, if wanted, cases that are checked first: [{\"name\", \"inputs\", \"expression\", \"cases\"}]",
            ],
        },

        // ── containers ──
        new("containers", "GET", "/amql/containers", "list_containers", "The model store: its containers, their versions, and uploads in progress."),
        new("containers", "POST", "/amql/containers/{name}/upload", "begin_container_upload", "Begin sending a container to the store, or resume the same upload.")
            { BodyRequired = true, Body = ["files!:array Every file: [{\"path\", \"bytes\"}]", "replace:bool Replace one of that name", "update:bool A new version of the container the store holds"] },
        new("containers", "GET", "/amql/containers/{name}/upload", "get_container_upload", "How much of an upload has arrived, file by file."),
        new("containers", "PUT", "/amql/containers/{name}/files", "put_container_file", "Send a piece of a file of an upload.")
            { Raw = "application/octet-stream", Query = ["path!:string The file's path in the container", "offset:int The byte this piece starts at", "patch:bool Write over the seeded copy, cutting nothing"] },
        new("containers", "POST", "/amql/containers/{name}/files/base", "seed_container_file", "Begin an update's file from the store's current copy; answers its block hashes.") { Query = ["path!:string The file's path in the container"] },
        new("containers", "POST", "/amql/containers/{name}/commit", "commit_container", "Check an upload and move it into the store. As an update, models serving the container change to it; revert_to goes back to a version.")
        {
            BodyRequired = true, Destructive = true,
            Body =
            [
                "files:array Every file: [{\"path\", \"sha256\"}] (not with revert_to)", "replace:bool Replace one of that name", "update:bool A new version of the container the store holds",
                "drop_adapters:strings Adapters that leave the models in the same step", "revert_to:int With update: the version to go back to", "adapters:strings With revert_to: each model's adapters afterwards",
            ],
        },
        new("containers", "DELETE", "/amql/containers/{name}/upload", "delete_container_upload", "Drop an upload in progress."),
        new("containers", "DELETE", "/amql/containers/{name}", "delete_container", "Delete a container and all its versions from the disk. Refused while a model is served from it."),
        new("containers", "POST", "/amql/containers/{name}/fold", "fold_adapters", "Write a container with some of a model's adapters folded in: staged as an update to commit, or as a new container.")
            { BodyRequired = true, Body = ["model!:string The served model", "adapters:strings The adapters to fold", "trained:bool Fold the weights it was trained to in the server too", "as A new container's name"] },
        new("containers", "GET", "/amql/containers/{name}/experts", "list_added_experts", "List the experts added to a store container (name, index, the concept and source experts they were copied from)."),
        new("containers", "POST", "/amql/containers/{name}/experts", "add_expert", "Write a store container with a new named expert in every routed layer, copied from a concept's strongest experts (or sent as an expert adapter zip): staged as an update to commit, or as a new container.")
            { Body = ["name:string The new expert's name, a concept of the expert map once added", "from:string The concept whose strongest expert in each layer is copied", "from_experts:strings Source experts as layer:expert, in place of the concept's", "as A new container's name"] },
        new("containers", "POST", "/amql/containers/{name}/versions/{n:int}/retain", "retain_container_version", "Keep an old version of a container until a time.")
            { BodyRequired = true, Body = ["until!:string ISO 8601 time"] },
        new("containers", "DELETE", "/amql/containers/{name}/versions/{n:int}/retain", "release_container_version", "Keep an old version no longer; it is deleted unless it is the newest or served."),
        new("containers", "GET", "/amql/containers/{name}/settings", "get_container_settings", "The settings a container in the store carries."),
        new("containers", "PUT", "/amql/containers/{name}/settings", "put_container_settings", "Change settings a container in the store carries.")
            { BodyRequired = true, Body = ["settings!:object Setting names and values; null unsets one"] },
        new("containers", "GET", "/amql/containers/{name}/explore", "explore_container", "What a container in the store holds: architecture, objects, adapters."),
        new("containers", "GET", "/amql/containers/{name}/explore/tensors", "explore_container_tensors", "The tensors of one object of a container.") { Query = ["object!:string An object explore_container lists"] },
        new("containers", "GET", "/amql/containers/{name}/explore/tensor", "explore_container_tensor", "One tensor of a container: statistics and a corner of its values.")
            { Query = ["object!:string An object explore_container lists", "tensor@name!:string The tensor's name", "rows:int Rows to show", "cols:int Columns to show"] },
        new("containers", "GET", "/amql/containers/{name}/explore/experts", "explore_container_experts", "What the experts of a mixture-of-experts container are for, from its expert map: a concept's value for every expert, one expert's value for every concept, or the concept each expert is most for.")
            { Query = ["concept:string A concept, alias or group explore_container lists under experts", "layer:int One expert's layer, with expert", "expert:int Its number in the layer"] },

        new("containers", "POST", "/amql/containers/{name}/trace", "trace_container", "Run a prompt through a container of the store on the CPU and record what every operator did at each step.")
            { BodyRequired = true, ReadOnly = true, Streams = true, Body = TraceFields },

        // ── training ──
        new("training", "GET", "/amql/training", "list_training_runs", "Whether this server trains, and its runs."),
        new("training", "GET", "/amql/training/runs/{name}", "get_training_run", "A training run's state, step and losses."),
        new("training", "PUT", "/amql/training/runs/{name}/data/{which}", "put_training_data", "Send a training (data), held-out (eval) or validation (validate) file. Do this before start_training_run.")
            { Raw = "application/octet-stream", Query = ["ext The file's kind: jsonl (default), txt or parquet; for validate also jsonl.gz, json, ndjson, csv, csv.gz, tsv or tsv.gz", "index:int Which training or validation file, from 0"] },
        new("training", "PUT", "/amql/training/runs/{name}/dataset/{which}", "put_training_dataset", "Train (data), measure (eval) or validate (validate) on a Hugging Face dataset, in place of a file.")
            { BodyRequired = true, Query = ["index:int Which training or validation file, from 0"], Body = ["dataset!:string hf://datasets/owner/name[@rev][/files][?config=…&split=…]", HfToken] },
        new("training", "PUT", "/amql/training/runs/{name}/persona/{**path}", "put_training_persona_file", "Send a file of the persona spec a run trains with.") { Raw = "application/octet-stream" },
        new("training", "POST", "/amql/training/runs/{name}", "start_training_run", "Start a training run on data sent before: over a container of the store, or over a loaded model.")
        {
            BodyRequired = true,
            Body =
            [
                "container A container in the model store", "over A loaded model to train in place, instead of container", RunArguments + ": amql-cli train's, e.g. [\"--steps\", \"200\"]",
                "tp:object Spread the model over nodes", "dp:object Spread the data over nodes", "persona:bool Train with the persona files sent",
                "apply:memory|none over: whether the result goes into the served weights", "reload:bool over: allow a reload to put the result in", "promotion:latest|best|validated over: which weights go in", "min_eval_gain:number over, with validated: the gain it needs", HfToken,
            ],
        },
        new("training", "POST", "/amql/training/runs/{name}/resume", "resume_training_run", "Go on with a run from its last checkpoint.")
            { Body = ["container Its container, when the run does not say", RunArguments, "tp:object As when it was started", "dp:object As when it was started", "apply:memory|none over: whether the result goes into the served weights", "reload:bool over: allow a reload to put the result in", HfToken] },
        new("training", "POST", "/amql/training/runs/{name}/bake", "bake_training_run", "Put a run's weights into the model store: staged as an update to commit, or as a new container.")
            { Body = ["as A new container's name", "best:bool The best checkpoint, not the last", "container The container, when the run does not say"] },
        new("training", "POST", "/amql/training/runs/{name}/pause", "pause_training_run", "Pause a run at its next step, saving a checkpoint."),
        new("training", "POST", "/amql/training/runs/{name}/stop", "stop_training_run", "Stop a run at once, saving nothing.") { Destructive = true },
        new("training", "GET", "/amql/training/runs/{name}/log", "get_training_log", "A run's training log (JSON lines).") { Query = ["from:int Byte to read from"] },
        new("training", "GET", "/amql/training/runs/{name}/output", "get_training_output", "A run's console lines.") { Query = ["from:int Line to read from"] },
        new("training", "GET", "/amql/training/runs/{name}/files", "list_training_files", "A run's result files."),
        new("training", "GET", "/amql/training/runs/{name}/files/{**path}", "get_training_file", "Read a result file of a run.") { Ranged = true },
        new("training", "DELETE", "/amql/training/runs/{name}", "delete_training_run", "Delete a run, its checkpoints and its files."),
        // ── drafter runs (docs/block-drafter-generation.md section 7) ──
        new("training", "GET", "/amql/drafter-runs", "list_drafter_runs", "The block drafter runs: each one's state, tokens seen and last held-out score."),
        new("training", "POST", "/amql/drafter-runs/{name}", "start_drafter_run", "Train a block drafter for a loaded model from sequences it makes on the engine it serves from, between its requests. Nothing served changes until a promotion.")
        {
            BodyRequired = true,
            Body =
            [
                "model!:string The loaded model", "data:strings hf://datasets/owner/name or files in the training folder (default: the Tulu 3 mixture)",
                "skip_sources:strings Records whose source holds one of these are left out", "held_out:string A file of prompts, a line each (default: the data's first user turns)",
                "start:mtp|plain|current What the drafter starts from (mtp)", "layers:int Drafter layers (3)", "window:int Context window (2048)", "selector_rank:int A path selector of this rank (0: none)",
                "tokens:number Tokens to make (5000000)", "anchor_share:number Share of positions kept as anchors (0.25)", "greedy_share:number Share of the model's own replies (0.25)",
                "lr:number Learning rate (3e-4)", "warmup:int Warm-up steps (200)", "constant_lr:bool Hold the rate after warm-up",
                "accumulate:int Pieces of anchors a step, one optimiser step over them (1)", "beta1:number AdamW beta1 (0.9)", "beta2:number AdamW beta2 (0.95)", "decay:number Row weights' decay (7)", "own_targets:bool A text's targets its own tokens", "optimizer:string rowan (the default) or adamw", "rowan_trust:number Rowan's per-row trust cap, 0 for none (0.01)",
                "temperature:number The model's replies sampled at it (0: greedy)", "all_rows:bool Train every row of a text's anchor, no agreement mask",
                "weighting:decay|dpace|dpace-cumulative|dpace-continuation Row weights", "token_loss:ce|kl|tv|lk|lk-alpha|renyi Row loss",
                "selector_weight:number The selector's share of the loss (1)", "selector_warmup:number Share of the run before it starts (0.0005)",
                "selector_ramp:number Share of the run it ramps over (0.0005)", "selector_stop_gradient:bool Keep its loss to its own tensors",
                "anchors:int Anchors a step (default: what fits, at most 512)", "max_positions:int Longest sequence (4096)", "max_tokens:int Longest greedy reply (768)", "held:int Held-out prompts (32)",
                "eval_every:number Tokens between held-out scores (250000)", "save_every:int Steps between saves (1000)", "train_memory_gb:number The trainer's device share (8)",
                "resume_after_restart:bool Carry on after a server restart (false)", HfToken,
            ],
        },
        new("training", "GET", "/amql/drafter-runs/{name}", "get_drafter_run", "A drafter run's state, held-out curve (drafts kept a block, per-row and given the row before), speeds, memory, measure and promotion."),
        new("training", "GET", "/amql/drafter-runs/{name}/log", "get_drafter_run_log", "A drafter run's log.") { Query = ["from:int Byte to read from"] },
        new("training", "GET", "/amql/drafter-runs/{name}/output", "get_drafter_run_output", "A drafter run's (or its measure's) console lines.") { Query = ["from:int Line to read from"] },
        new("training", "POST", "/amql/drafter-runs/{name}/pause", "pause_drafter_run", "Pause a drafter run at its next step, saving its state."),
        new("training", "POST", "/amql/drafter-runs/{name}/resume", "resume_drafter_run", "Go on with a paused, stopped or interrupted drafter run from its last save.") { Body = [HfToken] },
        new("training", "POST", "/amql/drafter-runs/{name}/stop", "stop_drafter_run", "Stop a drafter run (or its measure) at once, saving nothing more.") { Destructive = true },
        new("training", "POST", "/amql/drafter-runs/{name}/measure", "measure_drafter_run", "Run the gate on a drafter run's saved state: engine-against-trainer agreement, a lossless bench, speed against the drafter in service or plain decode."),
        new("training", "POST", "/amql/drafter-runs/{name}/promote", "promote_drafter_run", "Serve a drafter run's drafter: refused unless its last measure passed. Makes a new version of the model's container (the one before kept) on this node only.") { Destructive = true },
        new("training", "DELETE", "/amql/drafter-runs/{name}", "delete_drafter_run", "Delete a drafter run and its folder (its container is links: the served files stay)."),
        new("training", "POST", "/amql/models/{id}/drafter/rollback", "rollback_drafter", "Put a model back on the container version a drafter promotion replaced.") { Destructive = true },
        new("training", "GET", "/amql/pipelines", "list_pipelines", "The training pipelines this server orchestrates, and where each stands."),
        new("training", "GET", "/amql/pipelines/{name}", "get_pipeline", "Where a pipeline's stages stand."),
        new("training", "PUT", "/amql/pipelines/{name}", "run_pipeline", "Run training stages one after another from this server: each started, followed, baked and committed before the next.")
            { Body = ["steps!:array Each {id, title?, url, key?, run, kind?: training|drafter, start, result: update|new|none (drafter: promote|none), container?, as?, best?}: a training run's data already sent to its server; a drafter step's start is its drafter-run request, and it promotes only with result promote once the gate passes"] },
        new("training", "POST", "/amql/pipelines/{name}/pause", "pause_pipeline", "End a pipeline after the stage that is going."),
        new("training", "POST", "/amql/pipelines/{name}/stop", "stop_pipeline", "Stop a pipeline and the run that is going.") { Destructive = true },
        new("training", "DELETE", "/amql/pipelines/{name}", "delete_pipeline", "Forget a pipeline that is not going."),
        new("training", "PUT", "/amql/training/runs/{name}/validate-rules", "put_training_validate_rules", "Send the classify rules for a training run's validation files, before its start. The body is the rules.") { BodyRequired = true, Body = [] },
        new("training", "DELETE", "/amql/training/runs/{name}/validate-rules", "delete_training_validate_rules", "Take back the classify rules sent for a run's validation files, before its start."),
        new("training", "DELETE", "/amql/training/runs/{name}/data/validate", "delete_training_validate_data", "Take back a validation file or dataset sent for a run, before its start.") { Query = ["index:int Which one, from 0"] },
        new("training", "GET", "/amql/validation-runs", "list_validation_runs", "List the validation runs."),
        new("training", "PUT", "/amql/validation-runs/{name}/data", "put_validation_run_data", "Send a file to score. Do this before start_validation_run.")
            { Raw = "application/octet-stream", Query = ["ext The file's kind: jsonl (default), jsonl.gz, json, ndjson, parquet, csv, csv.gz, tsv, tsv.gz or txt", "index:int Its place in the report, from 0 with no gaps"] },
        new("training", "PUT", "/amql/validation-runs/{name}/dataset", "put_validation_run_dataset", "Score a Hugging Face dataset, in place of a file.")
            { BodyRequired = true, Query = ["index:int Its place in the report, from 0 with no gaps"], Body = ["dataset!:string hf://datasets/owner/name[@rev][/files][?config=…&split=…]", HfToken] },
        new("training", "PUT", "/amql/validation-runs/{name}/rules", "put_validation_run_rules", "Send the classify rules for a validation run's rows. The body is the rules.") { BodyRequired = true, Body = [] },
        new("training", "DELETE", "/amql/validation-runs/{name}/data", "delete_validation_run_data", "Take back a file or dataset sent, before the start.") { Query = ["index:int Which one, from 0"] },
        new("training", "DELETE", "/amql/validation-runs/{name}/rules", "delete_validation_run_rules", "Take back the classify rules sent, before the start."),
        new("training", "POST", "/amql/validation-runs/{name}", "start_validation_run", "Score a container, or a training run's weights, on the files sent before.")
        {
            BodyRequired = true,
            Body =
            [
                "container A container of the store; may be left out with run", "run A training run whose weights to score",
                "weights With run: latest (default), best or a checkpoint's name", "baseline Another validation run to compare with",
                "arguments:strings Options of amql-cli validate, such as --class-field, --limit, --batch, --fail-above",
                "classifyServer The server that classifies, one of the --judge-hosts", "classifyKey Its key", HfToken,
            ],
        },
        new("training", "GET", "/amql/validation-runs/{name}", "get_validation_run", "A validation run's state and how many rows it has scored."),
        new("training", "GET", "/amql/validation-runs/{name}/log", "get_validation_run_log", "A validation run's log (JSON lines).") { Query = ["from:int Byte to read from"] },
        new("training", "GET", "/amql/validation-runs/{name}/output", "get_validation_run_output", "A validation run's console lines.") { Query = ["from:int Line to read from"] },
        new("training", "POST", "/amql/validation-runs/{name}/stop", "stop_validation_run", "Stop a validation run after the batch in hand; it reports the rows it scored.") { Destructive = true, Query = ["force:bool End it now, with no report"] },
        new("training", "GET", "/amql/validation-runs/{name}/files", "list_validation_run_files", "A validation run's result files."),
        new("training", "GET", "/amql/validation-runs/{name}/files/{**path}", "get_validation_run_file", "Read a result file of a validation run, such as report.json or rows.jsonl.") { Ranged = true },
        new("training", "DELETE", "/amql/validation-runs/{name}", "delete_validation_run", "Delete a validation run that is not going, and its files."),
        new("training", "GET", "/amql/models/{id}/trained", "get_trained_weights", "The weights a model was trained to in the server and serves unsaved."),
        new("training", "DELETE", "/amql/models/{id}/trained", "discard_trained_weights", "Take unsaved trained weights out of a model.") { Query = ["reload:bool Allow a reload where one is needed"] },
        new("training", "POST", "/amql/models/{id}/trained/rollback", "rollback_trained_weights", "Exchange a model's unsaved trained weights with the generation before them, which may be the untrained base.") { Query = ["reload:bool Allow a reload where one is needed"] },
        new("training", "POST", "/amql/optimise", "start_optimise", "Search for a smaller or faster form of a container against a suite of cases. Follow it as a training run.")
        {
            BodyRequired = true,
            Body =
            [
                "container!:string A container in the model store", "suite:object The cases and settings (or fromRun)", "fromRun Go on from this run's report (or suite)",
                "judge A container that judges replies, or \"self\"", "decision A decision container that judges, instead of judge", "export:bool Write the result as a container", "calibration Text a convert suite trains on",
            ],
        },
        new("training", "GET", "/amql/optimise/{name}/report", "get_optimise_report", "The report of a finished optimise run."),
        new("training", "GET", "/amql/persona-runs", "list_persona_runs", "List the persona runs."),
        new("training", "PUT", "/amql/persona-runs/{name}/input/{**path}", "put_persona_run_input", "Send an input file of a persona run: the spec and what it names, or flag's data.jsonl.") { Raw = "application/octet-stream" },
        new("training", "PUT", "/amql/persona-runs/{name}/dataset", "put_persona_run_dataset", "Give a persona flag run a Hugging Face dataset as its data.")
            { BodyRequired = true, Body = ["dataset!:string hf://datasets/owner/name[@rev][/files][?config=…&split=…]", HfToken] },
        new("training", "POST", "/amql/persona-runs/{name}", "start_persona_run", "Profile, measure, bake or flag with a persona.")
        {
            BodyRequired = true,
            Body = ["command!:profile|measure|bake|flag What to do", "container!:string A container in the model store", RunArguments, "judge A judge server: <server>[:model]", "judgeKey The judge server's API key", HfToken],
        },
        new("training", "GET", "/amql/persona-runs/{name}", "get_persona_run", "A persona run's state."),
        new("training", "GET", "/amql/persona-runs/{name}/output", "get_persona_run_output", "A persona run's console lines.") { Query = ["from:int Line to read from"] },
        new("training", "POST", "/amql/persona-runs/{name}/stop", "stop_persona_run", "Stop a persona run.") { Destructive = true },
        new("training", "GET", "/amql/persona-runs/{name}/files", "list_persona_run_files", "A persona run's result files."),
        new("training", "GET", "/amql/persona-runs/{name}/files/{**path}", "get_persona_run_file", "Read a result file of a persona run.") { Ranged = true },
        new("training", "DELETE", "/amql/persona-runs/{name}", "delete_persona_run", "Delete a persona run and its files."),

        // ── micromodels ──
        new("micromodels", "GET", "/amql/micromodels", "list_micromodels", "List the micromodels."),
        new("micromodels", "POST", "/amql/micromodels", "create_micromodel", "Create an empty live micromodel.")
        {
            BodyRequired = true, Query = [PeersNone],
            Body =
            [
                "key!:string Its name, e.g. game.npc.dodge", "features!:strings Input names", "outputs:strings Output names", "kind:binary_gate|scores|continuous What it answers",
                "hidden:array Hidden layer widths", "hidden_activation e.g. relu", "output_activation e.g. sigmoid", "device:auto|cpu|gpu Where it runs",
                "decision_threshold:number binary_gate: 0 to 1", "max_staleness_hours:number How long a client may use a cached version", "learning:object Optimiser, rate, batch, replay and growth settings",
            ],
        },
        new("micromodels", "POST", "/amql/micromodels/sync", "sync_micromodels", "Send every micromodel's versions to the peers."),
        new("micromodels", "GET", "/amql/micromodels/manifest", "get_micromodel_manifest", "The promoted versions, for clients' caches."),
        new("micromodels", "GET", "/amql/micromodels/{key}", "get_micromodel", "One micromodel: spec, live state, versions."),
        new("micromodels", "DELETE", "/amql/micromodels/{key}", "delete_micromodel", "Delete a micromodel and its container.") { Query = [PeersNone] },
        new("micromodels", "GET", "/amql/micromodels/{key}/versions", "list_micromodel_versions", "A micromodel's versions and which is promoted."),
        new("micromodels", "POST", "/amql/micromodels/{key}/snapshot", "snapshot_micromodel", "Freeze the live weights as the next version.") { Query = [PeersNone], Body = ["promote:bool Promote it too"] },
        new("micromodels", "POST", "/amql/micromodels/{key}/sync", "sync_micromodel", "Send a micromodel's versions to the peers."),
        new("micromodels", "POST", "/amql/micromodels/{key}/promote", "promote_micromodel", "Make a version the promoted one.") { BodyRequired = true, Query = [PeersNone], Body = ["version!:int The version"] },
        new("micromodels", "POST", "/amql/micromodels/{key}/rollback", "rollback_micromodel", "Give the live model a version's weights; it goes on learning from there.") { BodyRequired = true, Destructive = true, Query = [PeersNone], Body = ["version!:int The version"] },
        new("micromodels", "POST", "/amql/micromodels/{key}/checkpoint", "checkpoint_micromodel", "Write the live weights into the container now."),
        new("micromodels", "POST", "/amql/micromodels/{key}/train", "train_micromodel", "Run training ticks on the data observed.") { Body = ["ticks:int 1 to 10000 (1)"] },
        new("micromodels", "POST", "/amql/micromodels/{key}/predict", "micromodel_predict", "Predict with a micromodel.")
            { BodyRequired = true, ReadOnly = true, Body = ["features!:array One row of numbers an input", "version:any live, promoted, or a number", "schema_hash Refuse if the model's inputs are others"] },
        new("micromodels", "POST", "/amql/micromodels/{key}/observe", "micromodel_observe", "Give a live micromodel examples to learn from.")
            { BodyRequired = true, Body = ["features!:array One row of numbers an example", "targets!:array One row of numbers an example", "weights:array One an example", "rewards:array One an example, instead of weights", "schema_hash Refuse if the model's inputs are others"] },
        new("micromodels", "GET", "/amql/micromodels/{key}/versions/{version:int}/artifact", "get_micromodel_artifact", "A version's artifact, as bytes."),
        new("internal", "PUT", "/amql/micromodels/{key}/versions/{version:int}", "receive_micromodel_version", "Take a version's artifact under its number, as a peer sends it.")
            { Raw = "application/octet-stream", Query = ["promote:bool Promote it", "steps:int Steps it had trained", "created When it was made"] },

        // ── voices ──
        new("voices", "GET", "/v1/audio/voices", "list_voices", "The voices speak can use."),
        new("voices", "POST", "/amql/voices", "add_voice", "Add a voice from a recording of one speaker (files: 'file', WAV, FLAC, MP3 or Opus), or replace one.")
        {
            Destructive = true,
            Form = ["name!:string The voice's name", "transcript What the recording says", "aliases Other names, comma separated", "speed:number 0.25 to 4", "attribution Whose voice it is", "license Its licence", "source Where it is from"],
        },
        new("voices", "POST", "/amql/voices/train", "train_voice", "Make and measure a voice from longer recordings (files: one or more 'file', and 'pace_file' for pace=match).")
        {
            Destructive = true,
            Form =
            [
                "name!:string The voice's name", "aliases Other names, comma separated", "language The language spoken", "pace own, match, model, or words a minute",
                "reference_seconds:number 3 to 120 (18)", "held_out:int Pieces kept to measure with (6)", "sentences Lines to say when measuring", ModelField, "transcriber The transcription model, or none",
                "attribution Whose voice it is", "license Its licence", "source Where it is from",
            ],
        },
        new("voices", "PATCH", "/amql/voices/{name}", "update_voice", "Change a voice's speed or credit.")
            { BodyRequired = true, Body = ["speed:number 0.25 to 4", "attribution Whose voice it is", "license Its licence", "source Where it is from"] },
        new("voices", "DELETE", "/amql/voices/{name}", "delete_voice", "Delete a voice."),

        // ── cluster ──
        new("cluster", "GET", "/v1/cluster", "get_cluster", "This host's cluster side: its node endpoint, key names, distributed models and memberships."),
        new("cluster", "POST", "/v1/cluster/plan", "plan_container_cluster", "How a container would be spread over nodes, changing nothing.") { BodyRequired = true, ReadOnly = true, Body = ["container!:string The container's folder on the server", .. Distribution] },
        new("cluster", "POST", "/v1/cluster/probe", "probe_cluster_nodes", "What other nodes are, without joining them.")
            { BodyRequired = true, ReadOnly = true, Body = ["nodes!:strings Nodes as host:port", "key_name One of this host's cluster keys", "key A shared secret (instead of key_name)", "container A model id, or a container's folder on the server", "model A model id"] },
        new("cluster", "DELETE", "/v1/cluster/memberships/{id}", "leave_cluster", "Leave a cluster this host holds a shard of; that cluster ends."),
        new("cluster", "PUT", "/v1/cluster/key", "set_cluster_key", "Set a cluster key of this host. Only from the server's own machine.") { BodyRequired = true, Destructive = true, Body = ["key!:string The shared secret", "name The key's name (default)"] },
        new("cluster", "DELETE", "/v1/cluster/key", "clear_cluster_key", "Forget a cluster key, or all of them. Only from the server's own machine.") { Query = ["name The key's name; every key when left out"] },
        new("cluster", "GET", "/v1/models/{id}/cluster", "get_model_cluster", "How a model is spread over nodes, and its shard plan."),
        new("cluster", "PUT", "/v1/models/{id}/cluster", "put_model_cluster", "Spread a model over nodes (a loaded one is unloaded first).") { BodyRequired = true, Destructive = true, Body = [.. Distribution, "load:bool Load it now"] },
        new("cluster", "DELETE", "/v1/models/{id}/cluster", "delete_model_cluster", "Spread a model over nodes no longer: it is unloaded and next loads on this host."),
        new("cluster", "POST", "/v1/models/{id}/cluster/plan", "plan_model_cluster", "How a model would be spread over nodes, changing nothing; its own distribution when body is left out.") { ReadOnly = true, Body = Distribution },
        new("cluster", "POST", "/v1/models/{id}/cluster/retry", "retry_model_cluster", "Try now to form a waiting model's cluster."),

        // ── system ──
        new("system", "GET", "/health", "get_health", "Whether the server is up, its build, and its models' ids."),
        new("system", "GET", "/amql/status", "get_status", "What the server is doing: requests in flight and recent, totals and speed per model.")
            { Query = ["client_request_id:string Only the requests sent with this id in X-Request-Id (or X-Correlation-Id, X-Client-Request-Id)"] },
        new("system", "GET", "/amql/nodes", "get_nodes", "This server and its peers side by side: load, speed, memory, models, and the last hour by minute.") { Query = ["peers:bool false leaves the peers out"] },
        new("system", "GET", "/amql/system", "get_system", "The machine: CPU, memory, GPUs, disk."),
        new("system", "GET", "/amql/version", "get_version", "This build, and whether it can update itself."),
        new("system", "POST", "/amql/update/check", "check_update", "Fetch the branch the server updates from and compare it with this build.") { Body = ["repo The checkout on the server", "ref The branch"] },
        new("system", "GET", "/amql/update", "get_update", "The current or last self-update: phase, progress, log."),
        new("system", "POST", "/amql/update", "start_update", "Rebuild the server from its repository and swap to the new build, on this server and its peers.")
        {
            Destructive = true,
            Body = ["mode:full|prep|replace full does everything; prep only builds; replace swaps to a stage", "ref The branch or commit", "repo The checkout on the server", "nodes:array The other servers (the peers)", "drain_minutes:number How long requests in flight may take (10)", "stage replace: the built folder", "dotnet The dotnet command"],
        },
        new("system", "GET", "/amql/peers", "get_peers", "The server's peers, and whether each answers.") { Query = ["probe:bool false asks none of them"] },
        new("system", "PUT", "/amql/peers", "put_peers", "Replace the list of peers and save it.") { BodyRequired = true, Destructive = true, Query = ["probe:bool false asks none of them"], Body = ["peers!:strings Base URLs, e.g. http://10.0.0.3:8010"] },
        new("system", "DELETE", "/amql/peers", "reset_peers", "Forget the saved list of peers; the one the server was started with applies.") { Query = ["probe:bool false asks none of them"] },
        new("system", "POST", "/amql/backup", "start_backup", "Copy every model and the server's settings into a folder on the server.") { BodyRequired = true, Body = ["to!:string The folder on the server"] },
        new("system", "GET", "/amql/backup", "get_backup", "The running or last backup."),
        new("system", "GET", "/amql/provision/{**path}", "get_provision_file", "Read a file of the backup folder this server provisions others from.") { Ranged = true },

        // ── what peers ask ──
        new("internal", "POST", "/amql/kv/find", "kv_find", "How much of a prompt's state this server holds. The body is token ids, 4 bytes each, little-endian.") { Raw = "application/octet-stream", ReadOnly = true, Query = [KvKey, KvExtended] },
        new("internal", "POST", "/amql/kv/passed", "kv_passed", "Tell this server a conversation has gone on elsewhere. The body is token ids, 4 bytes each.") { Raw = "application/octet-stream", Query = [KvKey, KvExtended, KvSession, "newest Its newest marks: mark:seconds, comma separated"] },
        new("internal", "POST", "/amql/kv/state", "kv_state", "A prompt's state, as bytes. The body is token ids, 4 bytes each.") { Raw = "application/octet-stream", ReadOnly = true, Query = [KvKey, KvExtended, KvSession, "from:int From this position", "layout:int The layout the asker holds"] },
        new("internal", "GET", "/amql/kv/split", "kv_split_check", "Whether this server would read part of a prompt for a peer now (204, or 503).") { Query = KvSplit },
        new("internal", "POST", "/amql/kv/split", "kv_split", "Read a prompt's lower layers for a peer. The body is a count, that many token ids, and their state.") { Raw = "application/octet-stream", Query = KvSplit },
        new("internal", "POST", "/amql/kv/reply", "kv_reply", "Whether this server would write a peer's reply now: it fetches the conversation, keeps a place and answers a ticket, or 503. The body is token ids, 4 bytes each.") { Raw = "application/octet-stream", Query = [KvKey, KvExtended, "model!:string The model's id", "mark!:int Tokens of it the asker keeps", "below!:int Only with fewer replies here than this"] },
        new("internal", "POST", "/amql/kv/hold", "kv_hold", "Give this server a prompt's state to hold. The body is a count, that many token ids, and their state.") { Raw = "application/octet-stream", Query = [KvKey, KvExtended, KvSession, "age:number Seconds since it was used"] },
    ];

    private const string KvKey = "key!:string The model's peer key";
    private const string KvExtended = "extended:int 1 for a prompt past the trained context";
    private const string KvSession = "session The conversation's hash";

    private static string[] KvSplit =>
    [
        KvKey, "layer!:int The layer it is split at", "from!:int First position", "end!:int End position", "chunk!:int Tokens a chunk",
        "exact!:int Exact positions", "f16!:int 1 for FP16", "planned!:int Planned positions", "four!:int The 4-bit setting, or -1",
    ];

    private static readonly Dictionary<string, string> PathWords = new()
    {
        ["containers/name"] = "The container's name in the store (list_containers)",
        ["voices/name"] = "The voice's name (list_voices)",
        ["adapters/name"] = "The adapter's name",
        ["runs/name"] = "The run's name: letters, digits, '.', '_' and '-'",
        ["memberships/id"] = "The membership's id (get_cluster)",
        ["optimise/name"] = "The run's name",
        ["id"] = "The model's id (list_models)",
        ["key"] = "The micromodel's key (list_micromodels)",
        ["prefix"] = "The prefix's hash (get_dynamic_adapters)",
        ["version"] = "The version",
        ["n"] = "The version's number",
        ["which"] = "'data' to train on, or 'eval' to measure on",
        ["file"] = "The file's name",
        ["path"] = "The file's path",
    };

    /// <summary>A route that is not in the catalogue, as a tool named after it.</summary>
    public static McpOperation Undescribed(string method, string route)
    {
        string name = NotName().Replace($"{method}_{route}".ToLowerInvariant(), "_").Trim('_');
        bool sends = method is not ("GET" or "DELETE");
        return new("other", method, route, name.Length > 64 ? name[..64] : name, $"{method} {route} (no description yet).")
        {
            Undescribed = true,
            Body = sends ? [] : null,
            Raw = sends ? "application/octet-stream" : null,
        };
    }

    [GeneratedRegex("[^a-z0-9]+")]
    private static partial Regex NotName();

    [GeneratedRegex(@"\{(?<all>\*\*)?(?<name>\w+)(?::(?<type>\w+))?\}")]
    public static partial Regex RouteValue();

    [GeneratedRegex(@"^(?<name>\w+)(?:@(?<wire>\w+))?(?<must>!)?(?::(?<type>[\w|-]+))? (?<about>.+)$", RegexOptions.Singleline)]
    private static partial Regex Written();

    /// <summary>One argument, read from how the catalogue writes it.</summary>
    public readonly record struct Argument(string Name, string Wire, bool Required, string Type, string About)
    {
        public static Argument Parse(string text) => Written().Match(text) is { Success: true } m
            ? new(m.Groups["name"].Value, m.Groups["wire"].Success ? m.Groups["wire"].Value : m.Groups["name"].Value, m.Groups["must"].Success,
                m.Groups["type"].Success ? m.Groups["type"].Value : "string", m.Groups["about"].Value)
            : throw new FormatException($"not an argument: '{text}'");

        public JsonObject Schema()
        {
            var o = Type switch
            {
                "string" or "number" or "object" => new JsonObject { ["type"] = Type },
                "int" => new JsonObject { ["type"] = "integer" },
                "bool" => new JsonObject { ["type"] = "boolean" },
                "array" => new JsonObject { ["type"] = "array", ["items"] = new JsonObject() },
                "strings" => new JsonObject { ["type"] = "array", ["items"] = new JsonObject { ["type"] = "string" } },
                "any" => new JsonObject(),
                _ => new JsonObject { ["type"] = "string", ["enum"] = new JsonArray(Type.Split('|').Select(v => (JsonNode?)v).ToArray()) },
            };
            o["description"] = About;
            return o;
        }
    }

    /// <summary>A route's values, as arguments: each is required, except a trailing path a route can do without.</summary>
    public static IEnumerable<Argument> PathArguments(McpOperation op)
    {
        string before = "";
        int at = 0;
        foreach (Match m in RouteValue().Matches(op.Route))
        {
            before = op.Route[at..m.Index].Trim('/').Split('/')[^1];
            at = m.Index + m.Length;
            string name = m.Groups["name"].Value;
            string owner = before.EndsWith("-runs", StringComparison.Ordinal) ? "runs" : before;
            string about = PathWords.GetValueOrDefault($"{owner}/{name}") ?? PathWords.GetValueOrDefault(name) ?? $"The route's {name}";
            bool optional = op.Route == "/amql/provision/{**path}";
            yield return new(name, name, !optional, m.Groups["type"].Value == "int" ? "int" : "string", optional ? about + "; the manifest when left out" : about);
        }
    }

    /// <summary>The tool's input schema.</summary>
    public static JsonElement Schema(McpOperation op)
    {
        var properties = new JsonObject();
        var required = new JsonArray();
        void Add(Argument a)
        {
            properties.Add(a.Name, a.Schema());   // throws on a name given twice
            if (a.Required)
            {
                required.Add(a.Name);
            }
        }
        foreach (var a in PathArguments(op).Concat(op.Query.Select(Argument.Parse)))
        {
            Add(a);
        }
        if (op.Undescribed)
        {
            Add(new("query", "query", false, "object", "The route's query parameters"));
        }
        if (op.Body is { } body)
        {
            properties["body"] = Fields(body, "The request's JSON body");
            if (op.BodyRequired)
            {
                required.Add("body");
            }
        }
        if (op.Form is { } form)
        {
            var fields = Fields(form, "The form's fields");
            properties["form"] = fields;
            if (fields.ContainsKey("required"))
            {
                required.Add("form");
            }
            properties["files"] = new JsonObject
            {
                ["type"] = "array",
                ["description"] = "The form's files",
                ["items"] = new JsonObject
                {
                    ["type"] = "object",
                    ["properties"] = new JsonObject
                    {
                        ["field"] = new JsonObject { ["type"] = "string", ["description"] = "The form field ('file' when left out)" },
                        ["filename"] = new JsonObject { ["type"] = "string" },
                        ["content_base64"] = new JsonObject { ["type"] = "string", ["description"] = "The file's bytes, base64" },
                    },
                    ["required"] = new JsonArray("content_base64"),
                },
            };
            required.Add("files");
        }
        if (op.Raw is { } type)
        {
            if (type != "application/zip")
            {
                Add(new("content", "content", false, "string", "What to send, as text (or content_base64)"));
            }
            Add(new("content_base64", "content_base64", false, "string", $"What to send, base64{(type == "application/zip" ? ": a zip" : "")}"));
        }
        if (op.Ranged)
        {
            Add(new("offset", "offset", false, "int", "Read from this byte"));
            Add(new("length", "length", false, "int", "Read this many bytes"));
        }
        var schema = new JsonObject { ["type"] = "object", ["properties"] = properties, ["additionalProperties"] = false };
        if (required.Count > 0)
        {
            schema["required"] = required;
        }
        return JsonSerializer.SerializeToElement(schema);
    }

    private static JsonObject Fields(string[] fields, string about)
    {
        var parsed = fields.Select(Argument.Parse).ToList();
        var o = new JsonObject
        {
            ["type"] = "object",
            ["description"] = about,
            ["properties"] = new JsonObject(parsed.Select(a => KeyValuePair.Create(a.Name, (JsonNode?)a.Schema()))),
        };
        if (parsed.Any(a => a.Required))
        {
            o["required"] = new JsonArray(parsed.Where(a => a.Required).Select(a => (JsonNode?)a.Name).ToArray());
        }
        return o;
    }
}
