# AMQL Documentation

Deeper technical reference for the VIndex3 model container format and AMQL's architecture.

## Contents

- [VIndex3 Container Format](vindex3-overview.md) — The VINDEX3 specification: directory structure, `index.json` schema, `system_graph.json` semantic IR, segment file binary format, integrity model, and encoding support.
- [GPU Inference Performance](gpu-performance.md) — The device-resident engine: what it covers (dense, MoE, looped, Qwen4), speeds for every model AMQL serves on an RTX 5090, prefill and decode against llama.cpp, and the graph, GEMV, expert, sparse-attention and speculation techniques behind it.
- [The GPU governor](gpu-governor.md) — How speech, replies and training share one GPU: what the governor knows, the conditions it tells apart, and how batch work is paced by them.
- [NVFP4 MoE performance](nvfp4-moe-perf.md) — Qwen4-35B-A3B's prompt and decode work on one GPU: fused FP4 expert GEMMs, shared prompt passes, the dense FP4 cache and the n-gram table's placement.
- [Qwen4 speed plan](qwen4-speed-plan.md) — where a prompt chunk's time goes from 3K to 64K, seven changes ranked by what they save, and what the five built ones gave (+20% at 8K, +32% at 32K).
- [Batched speculative decoding](batched-speculation.md) — MTP drafts for replies running together, verified as one pass, and the precision cap that keeps it lossless.
- [AMD GPUs (HIP / ROCm)](hip.md) — The same GPU backend built for RDNA GPUs, and choosing which GPU a run uses.
- [Qwen4 on the device engine and across nodes](qwen4-device-tp.md) — The multi-stream gated residual, final mixer, shared expert and hashed n-gram embedding on the GPU and under tensor parallelism; where the 38 GiB n-gram table lives.
- [Inkling 2 looped](inkling-2.md) — Inkling-2-Mini: experts kept as stored (NVFP4, MXFP8), its loop of 12 layers run three times, the GPU path and 1M context.
- [Kaja-Ink](kaja-ink.md) and [Kaja-gem](kaja-gem.md) — Inkling 2 Mini and Gemma 4 26B with Entail adapters carried inside the container, and their results ([model cards](model-cards/)).
- [Tensor parallelism](tensor-parallel.md) — One model across several GPUs and machines: the shard planner, what divides how, the wire protocol, server clusters and distributed training.
- [Amql.Cluster](cluster.md) — The transport under clusters: RDMA (verbs, NetworkDirect), TCP, unbuffered NVMe and GPU DMA, loading straight to the device, and what runs on it.
- [Updating a running cluster](cluster-update.md) — `POST /amql/update`: build, drain and replace each node in turn without dropping a spread model.
- [The KV cache](kv-cache.md) — How big prompt state is and how far it compresses, the NVFP4 KV format and what it costs, and which rows a conversation's later questions actually read.
- [Running a model past its trained context](context-extension.md) — `--max-context`: what it does to a model, the 8K to 1M measurements on Qwen 3.5 4B, what it costs in memory and time, and how to choose a method for another model.
- [Long contexts without training](long-context-editing.md) — Finding what to edit when a model reads a long context but cannot answer from it: finer measures, found-or-read, precision restored a group at a time, and the attention edit that took Gemma 4 26B from 14 to 38 of 48 facts at 256K.
- [Gemma 4 26B A4B](gemma-4.md) — A 26B mixture of experts from a 14 GB container on one GPU with its whole 256K context: its drafter, images and tool calls in 24 GB, how it compares with Qwen 3.5 4B, what its 4 bits cost, and the routed experts and window-bounded caches behind it.
- [Teaching a model from itself](distillation.md) — `amql-cli distil`: a teacher made of the model plus some messages, closed-form fits of the attention output projections on the GPU, looped layers, staged fits, `bake-patch`, and what the teacher's context gets copied along with the fact.
- [Agentic coding benchmark](swe-bench.md) — `amql-cli swe-bench`: C# tasks in an in-memory workspace, the coding toolset the model gets, in-memory compilation and tests, and how tasks are checked.
- [Decision tracing for harness improvement](harness-decision-tracing.md) — Finding what in an agent's harness caused one bad action: the odds at the deciding token, removing and replacing one input at a time, and a worked example (re-reading a file after editing it).
- [CPU Inference Performance](cpu-performance.md) — Single-request prefill and decode speed against llama.cpp, how to measure it with `amql-cli bench`, and the kernel, threading and memory changes behind it, all bit-identical to the code they replaced.
- [Property-driven Model Support](property-driven-models.md) — How AMQL imports, runs and exports a model family it has no code for: tensor roles, config facts, the conventions table, the `hf` / `gguf` / `onnx` export formats, the 33-model zoo that measures it (MoE and length-dependent rope included), and the limits.
- [Bootstrapping an unseen architecture](bootstrap.md) — `amql-cli bootstrap`: the Python that defines a new model family read as text (never run), a closed questionnaire answered by a served model with no tools, the architecture definition import applies, why the source is treated as untrusted, and how the reader is measured.
- [Training](training.md) — `amql-cli train`: full-parameter training with autograd in C# and CUDA (no Python), the operators covered, AdamW and the schedule, layer recomputation, checkpoints taken only between steps, pausing and resuming exactly, and the weight patch it produces.
- [An Entail program as the model's teacher](entail-oracle.md) — `entail oracle` and `distil oracle`: a program's decisions recorded in the model's own reasoning traces and fitted into its weights in closed form, with the look-alike rows held.
- [System Architecture](architecture.md) — Layered design, component responsibilities, data flow diagrams, execution surface, and key design decisions.
- [Embedding Models — nomic-embed-text-v1.5](embedding-models-nomic-embed-text.md) — Ingesting encoder/embedding checkpoints into VIndex3, exporting an embedding model from any container, and the `embed` CLI command (task prefixes, Matryoshka truncation, mean pooling).
- [Server — amql-server](server.md) — Serving containers over HTTP: TypeSafe `/v1/decisions`, OpenAI `/v1/embeddings`, `/v1/chat/completions` and `/v1/responses`, capability detection, routing, streaming, refusals, and how each was verified.
- [Docker image](docker.md) — Running the published server image, its API key, adding a model to an image of your own, and downloading models on first start.
- [Manager — amql-manager](manager.md) — Running an install headless: models on demand behind one endpoint, CLI commands as jobs, Ariadne.Router's ModelHost API, the service and verified updates from GitHub releases.
- [AMQL Studio](amql-studio.md) — The desktop app: choosing and serving models with memory limits, the live server monitor, the chat playground and API tester, every CLI command as a form, and the container explorer.
- [N-gram packs](ngram-packs.md) — A domain's next-token statistics blended into the logits (kNN-LM style): building, serving, choosing per request, and why a .NET pack did not raise build success for a 0.8B model (n-grams do not know types).
- [Memory packs](memory-packs.md) — Knowledge added with no training: the model's own hidden states over a corpus and what came next, looked up by its state as it decodes (kNN-LM): the pack format, the int8 cell index and its timing, how λ is set, `KeepHidden` in the engine, serving, and what is still to be measured on a model.
- [Depth and conditioning ops](depth-ops.md) — Stacks that loop their layers or mix their residual over depth: the ops, the visit schedule, and loop depth (a fixed count of passes, a per-token exit, and how to measure either)
- [Entail for reasoning](entail-reasoning.md) — Programs that run beside a model while it reasons: stop-circling, checkpoints, the thinking budget, and the reasoning bench
- [Decision Models — Tev1, KnowLine and readout models](decision-models-tev1.md) — Decision models that answer from one read of the prompt: `decision.json`, two-way attention with a readout head, and the accuracy and speed of four of them.
- [Decision Models — Von](decision-models-von.md) — Importing, exporting and running the Von option-marker decision model (ModernBERT backbone + `option_marker.pt` scoring head): the PyTorch checkpoint reader/writer, the in-process encoder, `amql-cli decide` for TypeSafe `/v1/decisions` requests, and how each was verified against the real weights.
- [Classifier Models — Jev sequence-classification](classifier-models-jev.md) — Ingesting classifier/sequence-classification checkpoints (Qwen3_5ForSequenceClassification, openjev-style) into VIndex3, the `score` head + label table + last-non-pad pooling contract, and the `classify` / inspect / export paths.

## Quick Reference

| Document | For |
|----------|-----|
| [vindex3-overview.md](vindex3-overview.md) | Understanding the container format, segment layout, schema versions, and encoding (FP32/BF16/Q4_0/FP4) |
| [architecture.md](architecture.md) | How AMQL's components fit together, the planner, and the model-agnostic inference model |
| [embedding-models-nomic-embed-text.md](embedding-models-nomic-embed-text.md) | Embedding-model support: the nomic-embed-text-v1.5 contract, schema additions (encoder stack, bidirectional attention, pooling), the `embed` command, and the two export tiers |
| [decision-models-tev1.md](decision-models-tev1.md) | Generative and readout decision models: the prompt layouts, the single read, confidence/score/noul, limits, measurements |
| [decision-models-von.md](decision-models-von.md) | Von / ModernBERT: the checkpoint layout, `encoder` and `option_marker` surface facts, `TorchCheckpoint`, and what is (not) served |
| [classifier-models-jev.md](classifier-models-jev.md) | Classifier-model support: the Jev/openjev `score`-head contract, `ClassifierSurface` and last-non-pad pooling schema additions, the `classify` command, and classifier create/inspect/export |
