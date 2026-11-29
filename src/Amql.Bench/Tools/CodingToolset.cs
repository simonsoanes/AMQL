using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Bench.Tools;

/// <summary>What a tool call returned: the text the model gets, and whether it did what was asked.</summary>
public sealed record ToolResult(string Content, bool Ok);

/// <summary>
/// The coding agent's toolset, after Ariadne's: anchored <c>read_file</c> /
/// <c>edit_file</c>, <c>create_file</c>, directory and search tools,
/// <c>run_build</c>, test suites and results, a terminal, a task list and
/// <c>report_completion</c> with its evidence gate. Every tool works on a
/// <see cref="VirtualFileSystem"/>; builds and tests compile and run in memory
/// (<see cref="Sandbox.CSharpSandbox"/>); the terminal is a small virtual
/// shell over the same files. Nothing reaches the real machine.
/// </summary>
public sealed partial class CodingToolset
{
    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull,
    };

    private readonly VirtualFileSystem _original;
    private readonly string _suiteName;
    private int _writes;

    public VirtualFileSystem Files { get; }

    /// <summary>The working directory, relative to the root ("" is the root).</summary>
    public string Cwd { get; private set; } = "";

    /// <summary>The accepted <c>report_completion</c>, once there is one; the episode ends there.</summary>
    public JsonObject? Completion { get; private set; }

    public bool Finished => Completion is not null;

    /// <summary>Per-test limits for builds and test runs started by the model.</summary>
    public Sandbox.CSharpSandbox.Limits Limits { get; init; } = new();

    public CodingToolset(VirtualFileSystem workspace, string suiteName)
    {
        Files = workspace;
        _original = workspace.Clone();
        _suiteName = suiteName;
    }

    /// <summary>The tools in OpenAI <c>tools</c> form.</summary>
    public JsonArray Definitions() => new(Specs.Select(s => (JsonNode)new JsonObject
    {
        ["type"] = "function",
        ["function"] = new JsonObject
        {
            ["name"] = s.Name,
            ["description"] = s.Description,
            ["parameters"] = JsonNode.Parse(s.Parameters),
        },
    }).ToArray());

    public IEnumerable<string> ToolNames => Specs.Select(s => s.Name);

    /// <summary>Runs one call. Arguments are as the model sent them: strings, or JSON text for arrays, objects, numbers and booleans.</summary>
    public ToolResult Invoke(string name, IReadOnlyDictionary<string, string> arguments, string callId)
    {
        var a = new Args(arguments);
        try
        {
            return name switch
            {
                "read_file" => ReadFile(a),
                "edit_file" => EditFile(a),
                "create_file" => CreateFile(a),
                "create_directory" => CreateDirectory(a),
                "list_directory" => ListDirectory(a),
                "glob" => Glob(a),
                "search_files" => SearchFiles(a),
                "search_file_content" => SearchFileContent(a),
                "get_current_directory" => Ok(new JsonObject { ["success"] = true, ["path"] = Files.Display(Cwd) }),
                "change_directory" => ChangeDirectory(a),
                "run_build" => RunBuild(a, callId),
                "list_test_suites" => ListTestSuites(),
                "run_tests" => RunTests(a, callId),
                "get_test_results" => GetTestResults(a),
                "run_terminal" => RunTerminal(a, callId),
                "update_task_list" => UpdateTaskList(a),
                "report_completion" => ReportCompletion(a),
                _ => Error($"No tool named '{name}'. Available tools: {string.Join(", ", ToolNames)}."),
            };
        }
        catch (ArgumentException e)
        {
            return Error(e.Message);
        }
    }

    // ---- results --------------------------------------------------------------------------

    private static ToolResult Ok(JsonObject result) => new(result.ToJsonString(Json), true);

    private static ToolResult Error(string message, JsonObject? extra = null)
    {
        var result = new JsonObject { ["error"] = message };
        if (extra is not null)
        {
            foreach (var (k, v) in extra.ToList())
            {
                extra.Remove(k);
                result[k] = v;
            }
        }
        return new ToolResult(result.ToJsonString(Json), false);
    }

    /// <summary>Ariadne's ToolOutcome envelope, used by the build, test and process tools.</summary>
    private static ToolResult Outcome(bool success, JsonNode? data, string? message, int? count = null, string? code = null, string? errorMessage = null)
    {
        var result = new JsonObject { ["success"] = success };
        if (!success)
        {
            result["error"] = new JsonObject { ["code"] = code ?? "failed", ["message"] = errorMessage ?? message ?? "failed", ["retryable"] = false };
        }
        if (data is not null) result["data"] = data;
        if (message is not null) result["message"] = message;
        if (count is not null) result["count"] = count;
        return new ToolResult(result.ToJsonString(Json), success);
    }

    // ---- paths ----------------------------------------------------------------------------

    private static readonly string[] PathNames = ["path", "file_path", "filepath", "file_name", "filename", "file", "target_path"];

    private string RequirePath(Args a, out string shown)
    {
        string? given = a.Str(PathNames);
        if (string.IsNullOrWhiteSpace(given))
        {
            throw new ArgumentException("Required parameter 'path' was not provided.");
        }
        shown = given;
        return Files.Resolve(given, Cwd)
               ?? throw new ArgumentException($"Access denied: {given} is outside the working directory ({Files.Root}).");
    }

    private string? OptionalPath(Args a, out string shown)
    {
        string? given = a.Str(PathNames);
        shown = string.IsNullOrWhiteSpace(given) ? "." : given;
        if (string.IsNullOrWhiteSpace(given))
        {
            return Cwd;
        }
        return Files.Resolve(given, Cwd)
               ?? throw new ArgumentException($"Access denied: {given} is outside the working directory ({Files.Root}).");
    }

    /// <summary>A path as the model should see it: relative to the working directory.</summary>
    private string Show(string relative)
    {
        if (Cwd.Length == 0)
        {
            return relative.Length == 0 ? "." : relative;
        }
        if (relative == Cwd)
        {
            return ".";
        }
        return relative.StartsWith(Cwd + "/", StringComparison.Ordinal) ? relative[(Cwd.Length + 1)..] : Files.Display(relative);
    }

    private void Wrote() => _writes++;

    private ToolResult ChangeDirectory(Args a)
    {
        string? given = a.Str(PathNames);
        if (string.IsNullOrWhiteSpace(given))
        {
            throw new ArgumentException("Required parameter 'path' was not provided.");
        }
        string? target = given.Trim() == "~" ? "" : Files.Resolve(given, Cwd);
        if (target is null)
        {
            return Error($"Access denied to directory: {given}. The working directory must stay within {Files.Root}.");
        }
        if (!Files.DirectoryExists(target))
        {
            return Error($"Directory does not exist: {given}");
        }
        Cwd = target;
        return Ok(new JsonObject { ["success"] = true, ["path"] = Files.Display(Cwd), ["message"] = $"Working directory is now {Files.Display(Cwd)}" });
    }

    /// <summary>Arguments as the model sent them.</summary>
    private sealed class Args(IReadOnlyDictionary<string, string> values)
    {
        public bool Has(string name) => values.ContainsKey(name);

        public string? Str(params string[] names)
        {
            foreach (string n in names)
            {
                if (values.TryGetValue(n, out string? v) && v != "null")
                {
                    return v;
                }
            }
            return null;
        }

        public int? Int(string name)
        {
            string? v = Str(name)?.Trim().Trim('"');
            if (v is null || v.Length == 0) return null;
            return int.TryParse(v, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out int i)
                ? i
                : double.TryParse(v, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double d)
                    ? (int)d
                    : throw new ArgumentException($"'{name}' must be an integer, not '{v}'.");
        }

        public bool Bool(string name, bool fallback = false, params string[] synonyms)
        {
            string? v = Str([name, .. synonyms])?.Trim().Trim('"').ToLowerInvariant();
            return v switch
            {
                null or "" => fallback,
                "true" or "1" or "yes" => true,
                "false" or "0" or "no" => false,
                _ => throw new ArgumentException($"'{name}' must be true or false, not '{v}'."),
            };
        }

        /// <summary>A value as JSON: arrays and objects arrive as JSON text, and a JSON string holding JSON is unwrapped once.</summary>
        public JsonNode? Node(string name)
        {
            string? v = Str(name);
            if (v is null) return null;
            try
            {
                var node = JsonNode.Parse(v);
                if (node is JsonValue s && s.TryGetValue<string>(out string? inner) && inner.TrimStart() is ['[' or '{', ..])
                {
                    node = JsonNode.Parse(inner);
                }
                return node;
            }
            catch (JsonException)
            {
                return JsonValue.Create(v);
            }
        }

        public IReadOnlyDictionary<string, string> All => values;
    }
}
