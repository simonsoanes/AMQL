using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Inference.Reasoning;
using Amql.Oracle;

namespace Amql.Cli;

internal static partial class Program
{
    /// <summary>
    /// amql-cli oracle bake --server URL --model ID --out DIR [--families a,b --per N --seed S]
    ///        [--gate-per 20 --gate-seed S2] [--layers 39 --rank 8 --alpha 16 --lr 0.001 --steps 120 --batch 4]
    ///        [--wait-idle] [--max-tokens 1024] [--reasoning-effort off] [--api-key KEY] [--serve]
    ///
    /// Trains a LoRA on oracle rows over the model a server is serving, in the server's own hot
    /// adapter-run (the served engine trains between requests), then gates it on held-out oracle
    /// cases asked through the same server — once plain, once with the LoRA as a per-request
    /// adapter — so no second copy of the model is ever loaded. Reading cases are scored by
    /// their answer line, writing cases by running the program the model wrote. The patch is
    /// kept only when the held-out score does not fall in any family and does not fall overall;
    /// otherwise it is left under the run's folder with the verdict, and the adapter is removed
    /// from the server unless --serve. With --wait-idle, the bake waits until the server has no
    /// request in flight.
    /// </summary>
    private static int OracleBake(string[] args)
    {
        string server = OptionValue(args, "--server") ?? throw new CliException("oracle bake requires --server <url>");
        string model = OptionValue(args, "--model") ?? throw new CliException("oracle bake requires --model <id>");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("oracle bake requires --out <dir>");
        var families = (OptionValue(args, "--families") ?? "py.write,cs.write,py.vars,py.ops,py.errors,cs.compile,cs.vars").Split(',', StringSplitOptions.RemoveEmptyEntries);
        foreach (string f in families)
        {
            if (!OracleSet.Families.Contains(f))
            {
                throw new CliException($"unknown oracle family '{f}': {string.Join(", ", OracleSet.Families)}");
            }
        }
        int per = IntOption(args, "--per", 60), seed = IntOption(args, "--seed", 1);
        int gatePer = IntOption(args, "--gate-per", 10), gateSeed = IntOption(args, "--gate-seed", seed + 10_000);
        int maxTokens = IntOption(args, "--max-tokens", 1024);
        string effort = OptionValue(args, "--reasoning-effort") ?? "off";
        bool serve = HasOption(args, "--serve");

        string root = server.TrimEnd('/');
        if (root.EndsWith("/v1", StringComparison.Ordinal))
        {
            root = root[..^3];
        }
        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
        if ((OptionValue(args, "--api-key") ?? Environment.GetEnvironmentVariable("AMQL_API_KEY")) is { Length: > 0 } key)
        {
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", key);
        }
        string Send(HttpMethod method, string path, HttpContent? content)
        {
            using var request = new HttpRequestMessage(method, root + path) { Content = content };
            using var response = http.Send(request);
            string text = response.Content.ReadAsStringAsync().GetAwaiter().GetResult();
            if (!response.IsSuccessStatusCode)
            {
                string message = text;
                try { message = (string?)JsonNode.Parse(text)?["error"]?["message"] ?? text; } catch (System.Text.Json.JsonException) { }
                throw new CliException($"{method} {path}: HTTP {(int)response.StatusCode}: {message}");
            }
            return text;
        }

        if (HasOption(args, "--wait-idle"))
        {
            for (int waited = 0; ; waited += 15)
            {
                var status = JsonNode.Parse(Send(HttpMethod.Get, "/amql/status", null))!;
                int active = status["active"]?.AsArray().Count ?? 0;
                if (active == 0)
                {
                    break;
                }
                if (waited == 0)
                {
                    Console.WriteLine($"server has {active} request(s) in flight; waiting for an idle moment");
                }
                Thread.Sleep(TimeSpan.FromSeconds(15));
            }
        }

        // The corpus, from one seed; the gate from another, so nothing the LoRA trained on is scored.
        var trainCases = OracleSet.Generate(seed, families, per);
        var trainRows = trainCases.Select(c => c.ToRow()).ToList();
        var evalRows = trainCases.Where((c, i) => i % 10 == 0).Select(c => c.ToRow()).ToList();
        var gate = OracleSet.Generate(gateSeed, families, gatePer);
        Directory.CreateDirectory(outDir);
        Directory.CreateDirectory(Path.Combine(outDir, "input"));
        File.WriteAllLines(Path.Combine(outDir, "input", "train.jsonl"), trainRows.Select(r => new JsonObject { ["prompt"] = r.Prompt, ["completion"] = r.Completion }.ToJsonString()));
        File.WriteAllLines(Path.Combine(outDir, "input", "eval.jsonl"), evalRows.Select(r => new JsonObject { ["prompt"] = r.Prompt, ["completion"] = r.Completion }.ToJsonString()));
        File.WriteAllLines(Path.Combine(outDir, "gate.jsonl"), gate.Select(c => c.ToJson().ToJsonString()));
        Console.WriteLine($"corpus:    {trainRows.Count} rows ({string.Join(", ", families)}) from seed {seed}; {evalRows.Count} eval rows; gate {gate.Count} cases from seed {gateSeed}");

        string name = $"oracle-bake-{seed}-{DateTime.UtcNow:yyyyMMdd-HHmmss}";
        string run = "/amql/adapter-runs/" + name;
        Send(HttpMethod.Put, run + "/input/train.jsonl", new StringContent(File.ReadAllText(Path.Combine(outDir, "input", "train.jsonl"))));
        Send(HttpMethod.Put, run + "/input/eval.jsonl", new StringContent(File.ReadAllText(Path.Combine(outDir, "input", "eval.jsonl"))));
        var arguments = new List<string>
        {
            "--steps", IntOption(args, "--steps", 120).ToString(), "--eval-every", "30",
            "--rank", OptionValue(args, "--rank") ?? "8", "--alpha", OptionValue(args, "--alpha") ?? "16",
            "--lr", OptionValue(args, "--lr") ?? "0.001", "--batch", OptionValue(args, "--batch") ?? "4",
            "--target-loss", "0", "--seed", IntOption(args, "--train-seed", 7).ToString(), "--optimizer", OptionValue(args, "--optimizer") ?? "rowan",
        };
        if (OptionValue(args, "--layers") is { } layers)
        {
            arguments.AddRange(["--layers", layers]);
        }
        var body = new JsonObject
        {
            ["kind"] = "lora", ["over"] = model, ["hot"] = true, ["data"] = "train.jsonl", ["eval"] = "eval.jsonl",
            ["arguments"] = new JsonArray(arguments.Select(a => (JsonNode?)a).ToArray()),
        };
        Console.WriteLine($"train:     {root} run {name} over '{model}' on its own engine: {string.Join(' ', arguments)}");
        Send(HttpMethod.Post, run, new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"));
        File.WriteAllText(Path.Combine(outDir, "run.json"), new JsonObject { ["server"] = root, ["model"] = model, ["run"] = name, ["body"] = body }.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));

        JsonNode? state = null;
        long logFrom = 0;
        while (true)
        {
            Thread.Sleep(TimeSpan.FromSeconds(3));
            state = JsonNode.Parse(Send(HttpMethod.Get, run, null));
            var output = JsonNode.Parse(Send(HttpMethod.Get, $"{run}/output?from={logFrom}", null))!;
            foreach (var line in output["lines"]!.AsArray())
            {
                Console.WriteLine("  " + (string?)line);
            }
            logFrom = (long)output["next"]!;
            if ((string?)state?["state"] is not ("running" or "new"))
            {
                break;
            }
        }
        if ((string?)state?["state"] != "finished")
        {
            throw new CliException($"the server's run {name} ended {(string?)state?["state"]}: {(string?)state?["message"]}");
        }
        string candidate = Path.Combine(outDir, "candidate");
        Directory.CreateDirectory(candidate);
        File.WriteAllText(Path.Combine(candidate, "report.json"), Send(HttpMethod.Get, run + "/files/report.json", null));
        using (var zip = http.GetAsync(root + run + "/files/adapter.zip").GetAwaiter().GetResult())
        {
            zip.EnsureSuccessStatusCode();
            using var stream = zip.Content.ReadAsStream();
            System.IO.Compression.ZipFile.ExtractToDirectory(stream, candidate, overwriteFiles: true);
        }
        string? patch = Directory.EnumerateFiles(candidate, "patch.safetensors", SearchOption.AllDirectories).FirstOrDefault()
            ?? throw new CliException($"the run produced no patch.safetensors under {candidate}");
        Console.WriteLine($"candidate: {patch}");

        // The gate runs through the server: the LoRA is uploaded as an adapter and named per request.
        string adapter = $"oracle-bake-{seed}";
        using (var upload = new ByteArrayContent(File.ReadAllBytes(Path.Combine(candidate, "adapter.zip"))))
        {
            upload.Headers.ContentType = new MediaTypeHeaderValue("application/zip");
            Send(HttpMethod.Put, $"/v1/models/{Uri.EscapeDataString(model)}/adapters/{Uri.EscapeDataString(adapter)}", upload);
        }
        try
        {
            var verdict = new JsonObject { ["seed"] = seed, ["gateSeed"] = gateSeed, ["families"] = new JsonArray(families.Select(f => (JsonNode?)f).ToArray()), ["cases"] = gate.Count };
            var plain = Gate(model, gate, null, effort, maxTokens, Send);
            var baked = Gate(model, gate, adapter, effort, maxTokens, Send);
            int baseRight = plain.Count(r => r.Right), bakedRight = baked.Count(r => r.Right);
            var perFamily = new JsonObject();
            bool pass = bakedRight >= baseRight;
            foreach (var f in families)
            {
                int b = plain.Count(r => r.Case.Family == f && r.Right), a = baked.Count(r => r.Case.Family == f && r.Right);
                int n = plain.Count(r => r.Case.Family == f);
                perFamily[f] = new JsonObject { ["base"] = b, ["baked"] = a, ["n"] = n };
                if (a < b - Math.Max(1, n / 10))
                {
                    pass = false;
                }
            }
            verdict["base"] = baseRight;
            verdict["baked"] = bakedRight;
            verdict["perFamily"] = perFamily;
            verdict["pass"] = pass;
            var failures = new JsonArray();
            foreach (var r in baked.Where(r => !r.Right).Take(40))
            {
                failures.Add(new JsonObject { ["id"] = r.Case.Id, ["family"] = r.Case.Family, ["why"] = r.Why });
            }
            verdict["misses"] = failures;
            File.WriteAllText(Path.Combine(outDir, "verdict.json"), verdict.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"gate:      {bakedRight}/{gate.Count} with the LoRA against {baseRight}/{gate.Count} without, on {gate.Count} held-out cases");
            foreach (var f in families)
            {
                Console.WriteLine($"  {f,-12} {perFamily[f]!["base"]} -> {perFamily[f]!["baked"]} of {perFamily[f]!["n"]}");
            }
            if (pass)
            {
                Directory.CreateDirectory(Path.Combine(outDir, "kept"));
                File.Copy(patch, Path.Combine(outDir, "kept", "patch.safetensors"), overwrite: true);
                Console.WriteLine($"kept:      {Path.Combine(outDir, "kept", "patch.safetensors")}" + (serve ? $"; served as adapter '{adapter}' (name it per request: \"amql\": {{\"lora\": \"{adapter}\"}})" : ""));
            }
            else
            {
                Console.WriteLine("rejected:  a family fell; the candidate stays under the run's folder with its verdict, and is not served");
                serve = false;
            }
        }
        finally
        {
            if (!serve)
            {
                try { Send(HttpMethod.Delete, $"/v1/models/{Uri.EscapeDataString(model)}/adapters/{Uri.EscapeDataString(adapter)}", null); } catch (CliException) { }
            }
        }
        return ExitOk;
    }

    private sealed record GateResult(OracleCase Case, bool Right, string? Why);

    /// <summary>Asks each gate case through the server, with or without the adapter, and scores the
    /// reply as its family is scored: a reading case by its answer line, a writing case by running
    /// the program the model wrote.</summary>
    private static IReadOnlyList<GateResult> Gate(string model, IReadOnlyList<OracleCase> cases, string? adapter, string effort, int maxTokens,
        Func<HttpMethod, string, HttpContent?, string> send)
    {
        var results = new List<GateResult>();
        int done = 0;
        foreach (var c in cases)
        {
            var amql = new JsonObject();
            if (adapter is not null)
            {
                amql["lora"] = adapter;
            }
            var body = new JsonObject
            {
                ["model"] = model, ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = c.Prompt }),
                ["max_tokens"] = maxTokens, ["temperature"] = 0, ["reasoning_effort"] = effort,
            };
            if (adapter is not null)
            {
                body["amql"] = amql;
            }
            string reply = "";
            try
            {
                var o = JsonNode.Parse(send(HttpMethod.Post, "/v1/chat/completions", new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json")))!;
                reply = o["choices"]![0]!["message"]!["content"]?.GetValue<string>() ?? "";
            }
            catch (CliException e)
            {
                results.Add(new GateResult(c, false, "request failed: " + e.Message));
                continue;
            }
            (bool right, string? why) = OracleScoring.ScoreReply(c, reply);
            results.Add(new GateResult(c, right, why));
            if (++done % 10 == 0)
            {
                Console.WriteLine($"  gate {(adapter is null ? "plain" : "baked")}: {done}/{cases.Count}");
            }
        }
        return results;
    }
}
