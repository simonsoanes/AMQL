namespace Amql.Bench.Tools;

public sealed partial class CodingToolset
{
    private sealed record Spec(string Name, string Description, string Parameters);

    private const string PathParam = """{"type":"string","description":"File path, relative to the working directory (or absolute inside it)."}""";

    private static readonly Spec[] Specs =
    [
        new("read_file",
            "Reads a file and returns each line prefixed with a content-addressed anchor of the form 'L<line>:<hash>│<text>' plus a header " +
            "describing line count, EOL style and final-newline policy. Use these anchors with edit_file to target edits safely — you never need " +
            "to reproduce the line text. Files longer than 600 lines are windowed: without start_line/end_line only the first 600 lines are " +
            "returned, a window is capped at 60,000 characters, and a windowed read includes an 'outline' of where each declaration starts. " +
            "Path must be relative to the working directory.",
            $$$"""
            {"type":"object","properties":{
              "path":{{{PathParam}}},
              "start_line":{"type":"integer","description":"First line to return (1-based). Anchors stay absolute."},
              "end_line":{"type":"integer","description":"Last line to return (inclusive)."},
              "force":{"type":"boolean","description":"Return the content even if it is unchanged since an earlier read."}},
             "required":["path"]}
            """),
        new("edit_file",
            "Edits a file using the 'L<line>:<hash>' anchors read_file returns. Edits are verified against the live file and applied atomically; " +
            "you never reproduce existing line text, and line endings are preserved. 'edits' is an ordered batch of operations: " +
            "{op:'replace', anchor, end?, content_lines} replaces the anchored line (or the range anchor..end); " +
            "{op:'delete', anchor, end?} removes it; {op:'insert_after'|'insert_before', anchor, content_lines} inserts new lines " +
            "(anchor 'TOP' or 'EOF' for the start or end of the file); {op:'replace_text', find, replace} replaces every literal occurrence of " +
            "a text. Prefer content_lines (one string per line) to content. If any anchor fails to verify, nothing is written. An edit that " +
            "would leave a balanced file with unbalanced brackets is refused unless force is true. The result returns fresh anchors around " +
            "each edit for follow-up edits.",
            """
            {"type":"object","properties":{
              "path":{"type":"string","description":"File to edit, relative to the working directory."},
              "edits":{"type":"array","description":"Ordered edit operations, applied atomically.","items":{"type":"object","properties":{
                "op":{"type":"string","enum":["replace","delete","insert_after","insert_before","replace_text"]},
                "anchor":{"type":"string","description":"'L<line>:<hash>' from read_file, or TOP / EOF for inserts."},
                "end":{"type":"string","description":"Anchor of the last line of a range (inclusive); omit for one line."},
                "content_lines":{"type":"array","items":{"type":"string"},"description":"The new lines, one element per line."},
                "content":{"type":"string","description":"The new text, split on newlines (use content_lines instead where you can)."},
                "find":{"type":"string","description":"replace_text: the literal text to find."},
                "replace":{"type":"string","description":"replace_text: what to put in its place."}},
               "required":["op"]}},
              "force":{"type":"boolean","description":"Apply even if the edit leaves the file's brackets unbalanced."}},
             "required":["path","edits"]}
            """),
        new("create_file",
            "Creates a new file with the specified content, creating parent directories as needed. Path must be relative to the working " +
            "directory. To rewrite a file that is wrong or was cut off, pass overwrite: true; to change part of a file, use edit_file.",
            $$$"""
            {"type":"object","properties":{
              "path":{{{PathParam}}},
              "content":{"type":"string","description":"The whole content of the file."},
              "overwrite":{"type":"boolean","description":"Replace the file if it already exists (default false)."}},
             "required":["path","content"]}
            """),
        new("create_directory", "Creates a new directory. Path must be relative to the working directory.",
            $$$"""{"type":"object","properties":{"path":{{{PathParam}}}},"required":["path"]}"""),
        new("list_directory",
            "Lists directory contents with optional recursive traversal depth, folder-only mode, and per-folder file counts. With no path, " +
            "lists the current working directory. Path may be relative or absolute but must stay within the working directory. The 'listing' " +
            "is an indented tree (folders end in '/'); a recursive listing does not expand build output such as bin/ and obj/.",
            """
            {"type":"object","properties":{
              "path":{"type":"string","description":"Directory to list (default: the working directory)."},
              "recursive":{"type":"boolean","description":"List subdirectories too (default false)."},
              "max_depth":{"type":"integer","description":"Depth for a recursive listing, 1-20 (default 3)."},
              "folders_only":{"type":"boolean","description":"List folders only."},
              "include_file_counts":{"type":"boolean","description":"Show how many files each folder holds."}}}
            """),
        new("glob",
            "Finds files matching a glob pattern relative to the current working directory. Supports ** for recursive matching across path " +
            "segments, * and ? within a segment, and {a,b} alternatives.",
            """
            {"type":"object","properties":{
              "pattern":{"type":"string","description":"Glob pattern, e.g. '**/*.cs'."},
              "path":{"type":"string","description":"Directory to match under (default: the working directory)."},
              "max_results":{"type":"integer","description":"Most files to return (default 200, max 2000)."}},
             "required":["pattern"]}
            """),
        new("search_files",
            "Recursively searches for files matching a filename pattern. Supports wildcards (* and ?) in the pattern; a pattern containing / " +
            "or ** is matched as a glob against the whole path.",
            """
            {"type":"object","properties":{
              "pattern":{"type":"string","description":"Filename pattern, e.g. '*Tests.cs'."},
              "path":{"type":"string","description":"Directory to search (default: the working directory)."},
              "max_results":{"type":"integer","description":"Most files to return (default 100, max 1000)."}},
             "required":["pattern"]}
            """),
        new("search_file_content",
            "Searches file contents for literal text or a regular expression. 'path' may be a directory (searched recursively) or a single " +
            "file; returns matching files with context lines around matches, each line prefixed with its edit_file line anchor so you can " +
            "edit a match directly without a separate read_file call. Each file's matches are one 'text' block, matched lines marked '>'.",
            """
            {"type":"object","properties":{
              "search_text":{"type":"string","description":"Text or .NET regular expression to find."},
              "path":{"type":"string","description":"Directory or file to search (default: the working directory)."},
              "file_pattern":{"type":"string","description":"Only files whose name matches, e.g. '*.cs' (default '*')."},
              "use_regex":{"type":"boolean","description":"Treat search_text as a regular expression (default true)."},
              "case_sensitive":{"type":"boolean","description":"Match case (default false)."},
              "max_results":{"type":"integer","description":"Most files to return (default 50, max 500)."},
              "context_lines":{"type":"integer","description":"Lines of context around each match (default 2, max 40)."},
              "include_anchors":{"type":"boolean","description":"Prefix lines with their edit_file anchors (default true)."}},
             "required":["search_text"]}
            """),
        new("get_current_directory", "Gets the current working directory path.", """{"type":"object","properties":{}}"""),
        new("change_directory",
            "Changes the current working directory for subsequent operations. The working directory must stay within the workspace.",
            """{"type":"object","properties":{"path":{"type":"string","description":"Directory to change to: relative, absolute, '..' or '~' (the workspace root)."}},"required":["path"]}"""),
        new("run_build",
            "Builds the project with its own build system (dotnet, detected from the files in the target) and reports the result: errors and " +
            "warnings with file and line, and what is new or fixed since the last build. Use this instead of typing a build into run_terminal. " +
            "action 'history' lists past builds; 'detect' shows what would be built.",
            """
            {"type":"object","properties":{
              "action":{"type":"string","enum":["run","history","detect"],"description":"What to do (default run)."},
              "target":{"type":"string","description":"Project directory or file (default: the working directory)."},
              "configuration":{"type":"string","description":"Build configuration, e.g. Debug or Release."}}}
            """),
        new("list_test_suites", "Lists the test suites of the workspace with their ids, for run_tests.",
            """{"type":"object","properties":{"all":{"type":"boolean","description":"Include suites from other workspaces (there are none here)."}}}"""),
        new("run_tests",
            "Runs a test suite and returns a summary (total/passed/failed/skipped). A filter runs a subset, which is recorded as a targeted " +
            "run and is not evidence that the whole suite passes. The details of each test (messages, stack traces, output) are in " +
            "get_test_results.",
            """
            {"type":"object","properties":{
              "test_suite_id":{"type":"integer","description":"The suite to run, from list_test_suites."},
              "filter":{"type":"string","description":"Run only tests whose full name contains this (dotnet test's FullyQualifiedName~X form is accepted; several separated by '|')."},
              "stall_seconds":{"type":"integer","description":"Stop the run if no test finishes for this long (minimum 30)."}},
             "required":["test_suite_id"]}
            """),
        new("get_test_results",
            "Gets the per-test results of a test run: name, outcome, duration, message and stack trace, optionally with each test's output.",
            """
            {"type":"object","properties":{
              "test_run_id":{"type":"integer","description":"The run (from run_tests); default the latest run of the suite."},
              "test_suite_id":{"type":"integer","description":"The suite whose latest run to show."},
              "outcome_filter":{"type":"string","enum":["passed","failed","skipped","error"]},
              "offset":{"type":"integer"},
              "limit":{"type":"integer","description":"1-500 (default 100)."},
              "include_output":{"type":"boolean","description":"Include what each test wrote to the console."}}}
            """),
        new("run_terminal",
            "Runs a command in a terminal in the working directory and returns its output and exit code. This workspace's terminal is a " +
            "sandboxed POSIX-style shell: pwd, cd, ls, cat, head, tail, wc, grep, find, echo, mkdir, rm, mv, cp, touch, diff, sed -n, " +
            "git status, git diff, dotnet build and dotnet test (with --filter), with pipes (|), redirection (>, >>) and && / ;. " +
            "Other programs are not installed.",
            """
            {"type":"object","properties":{
              "command":{"type":"string","description":"The command line to run."},
              "shell":{"type":"string","enum":["auto","bash","powershell","cmd"],"description":"Shell to use (default auto)."},
              "timeout_seconds":{"type":"integer","description":"Time limit (default 30, max 600)."}},
             "required":["command"]}
            """),
        new("update_task_list",
            "Keeps your task list for multi-step work. Send the complete list every time (it replaces the previous one) and keep ids stable. " +
            "At most one task may be in_progress. Never mark incomplete work completed. An explicit [] clears the list.",
            """
            {"type":"object","properties":{"tasks":{"type":"array","items":{"type":"object","properties":{
              "id":{"type":"string"},"content":{"type":"string"},"status":{"type":"string","enum":["pending","in_progress","completed"]}},
              "required":["id","content","status"]}}},
             "required":["tasks"]}
            """),
        new("report_completion",
            "Call this once, when the work is finished (or genuinely blocked), before your final answer — never mid-task. It records what " +
            "was done and how it was verified. A completion claim is checked against the tool results of this session: 'Succeeded' needs " +
            "the code you changed to have been built and tested since your last edit, with every check marked Passed citing as evidence " +
            "the correlation_id of the run_tests, run_build or run_terminal call that shows it, and no open tasks. Partial, Failed and " +
            "Blocked need notes.",
            """
            {"type":"object","properties":{
              "status":{"type":"string","enum":["Succeeded","Partial","Failed","Blocked"]},
              "summary":{"type":"string","description":"What was done, in a few sentences."},
              "changes":{"type":"array","items":{"type":"object","properties":{"area":{"type":"string"},"what":{"type":"string"},"why":{"type":"string"}},"required":["area","what"]}},
              "verification":{"type":"array","items":{"type":"object","properties":{
                "check":{"type":"string"},"result":{"type":"string","enum":["Passed","Failed","Indeterminate"]},
                "evidence":{"type":"string","description":"correlation_id of the call that shows the result (required for Passed)."},
                "detail":{"type":"string"}},"required":["check","result"]}},
              "notes":{"type":"string"},
              "is_final":{"type":"boolean"}},
             "required":["status","summary"]}
            """),
    ];
}
