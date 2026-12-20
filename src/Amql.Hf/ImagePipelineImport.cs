using System.Text.Json;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Hf;

internal static class ImagePipelineImport
{
    private static JsonElement Read(string root, string file) =>
        JsonSerializer.Deserialize<JsonElement>(File.ReadAllBytes(Path.Combine(root, file)));

    public static bool Matches(string root)
    {
        if (!File.Exists(Path.Combine(root, "model_index.json"))) return false;
        var manifest = Read(root, "model_index.json");
        return manifest.TryGetProperty("transformer", out _) && manifest.TryGetProperty("vae", out _)
            && manifest.TryGetProperty("text_encoder", out _) && manifest.TryGetProperty("scheduler", out _);
    }

    public static EncodeReport Encode(string root, string output, string model, ArchMapper.EncodeOptions? options)
    {
        var pipeline = new ImagePipeline(Read(root, "model_index.json"), Read(root, "scheduler/scheduler_config.json"),
            Read(root, "text_encoder/config.json"), Read(root, "transformer/config.json"), Read(root, "vae/config.json"));
        var graph = new SystemGraph { Schema = SystemGraph.CurrentSchema, Image = pipeline,
            Components = [], Objects = [], Edges = [] };
        var reps = new List<RepresentationSpec>();
        using var text = HfInventory.Open(Path.Combine(root, "text_encoder"));
        using var flow = HfInventory.Open(Path.Combine(root, "transformer"));
        using var codec = HfInventory.Open(Path.Combine(root, "vae"));

        static int Dim(JsonElement config, string key) => config.TryGetProperty(key, out var x) ? x.GetInt32() : 0;
        void Add(string folder, string id, ComponentRole role, ObjectKind kind, HfInventory inventory, JsonElement config)
        {
            var tensors = ArchMapper.BindStem(inventory, "");
            if (tensors.Count == 0) throw new ModelConfigException($"No weights in {folder}");
            string encoding = tensors[0].Dtype.Label();
            string component = id.Split('.')[0];
            int width = Dim(config, "hidden_size");
            if (width == 0) width = checked(Dim(config, "num_attention_heads") * Dim(config, "attention_head_dim"));
            int layers = Dim(config, "num_layers");
            graph.Components.Add(new Component { Id = component, Role = role, SourceArtifact = folder,
                NumLayers = layers == 0 ? Dim(config, "num_hidden_layers") : layers, HiddenSize = width });
            graph.Objects.Add(new LogicalObject { Id = id, Component = component, Kind = kind,
                SourceBindings = [new() { Artifact = folder, TensorPrefix = "", Tensors = tensors.Count,
                    Bytes = tensors.Sum(t => t.SourceLength) }],
                Representations = [new() { Encoding = encoding, Fidelity = Fidelity.Canonical }] });
            reps.Add(new RepresentationSpec { ObjectId = id, Encoding = encoding, Tensors = tensors });
        }

        Add("text_encoder", ImagePipeline.Text, ComponentRole.TextConditioner, ObjectKind.EncoderStack, text,
            pipeline.Conditioner.TryGetProperty("text_config", out var nested) ? nested : pipeline.Conditioner);
        Add("transformer", ImagePipeline.Flow, ComponentRole.ImageDenoiser, ObjectKind.Denoiser, flow, pipeline.Denoiser);
        Add("vae", ImagePipeline.Codec, ComponentRole.ImageAutoencoder, ObjectKind.Autoencoder, codec, pipeline.Autoencoder);
        // Judge the structure once, by role; a pipeline without conventions still imports
        // (its configs and weights are kept) and is refused when it is loaded to generate.
        try
        {
            var shapes = reps.ToDictionary(r => r.ObjectId, r => r.Tensors.ToDictionary(t => t.Name, t => t.Shape));
            IReadOnlyCollection<string> Names(string id) => shapes[id].Keys;
            var plan = ImagePlanner.Judge(pipeline, Names, options?.ImageRoles, options?.ImageConventions);
            ImagePlanner.Validate(pipeline, plan, Names, (id, key) => shapes[id].GetValueOrDefault(key));
            graph = new SystemGraph { Schema = graph.Schema, Components = graph.Components, Objects = graph.Objects,
                Edges = graph.Edges, Image = pipeline with { Plan = plan } };
        }
        catch (UnsupportedImagePlanException e)
        {
            Console.Error.WriteLine($"warning: {model} imports without an image plan: {e.Message}");
        }
        var denoiser = graph.Component("image");
        var result = ContainerEncoder.Encode(output, new ContainerSpec
        {
            Model = model, Family = pipeline.Manifest.GetProperty("_class_name").GetString() ?? "diffusion",
            HiddenSize = denoiser.HiddenSize, NumLayers = denoiser.NumLayers, SystemGraph = graph, Representations = reps,
        });
        var assets = new List<string>();
        foreach (string dir in new[] { "processor", "tokenizer" })
        {
            string folder = Path.Combine(root, dir);
            if (!Directory.Exists(folder)) continue;
            foreach (string path in Directory.EnumerateFiles(folder))
            {
                if (Path.GetExtension(path) is not (".json" or ".txt" or ".jinja" or ".model")) continue;
                string file = Path.GetFileName(path);
                if (assets.Contains(file)) continue;
                File.Copy(path, Path.Combine(output, file));
                assets.Add(file);
            }
        }
        return new EncodeReport(model, output, reps[1].Encoding, result.Segments.Values.Sum(s => s.PayloadBytes),
            reps.Sum(r => r.Tensors.Count), assets.Contains("tokenizer.json"), assets, result.Segments);
    }
}
