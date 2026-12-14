# Audio tower — training speech understanding into Qwen4 (design, 2026-12-14)

**Status:** design for review. Drafted canvas-first in the Ariadne workspace ("Qwen4 Audio Tower — Design"); this is the AMQL-layer copy, branch `audio-tower-design`.
**Question:** how to train or merge audio support into Qwen4 (Qwen4-35B-A3B, the AMQL-served lineage), the way it already carries a vision tower.

---

## 1. The answer in one paragraph

You cannot *merge* audio into Qwen4 — a weight merge (SLERP/TIES) composes existing weights in a shared space, and no audio understanding exists anywhere in Qwen4's text weights to merge with. What you *can* do — and what Qwen themselves did to build Qwen3-Omni from Qwen2.5-VL and Qwen-Audio — is **transplant an audio tower and train the seams**: take a proven audio encoder (Qwen3-Omni's AuT, ~0.6B, Apache-2.0, trained on 20M hours), attach it to Qwen4 through a small projector, and train the projector (and optionally the encoder's top layers) on ASR pairs with the LLM frozen. AMQL's container format already has the right seam for this — the `Perception` component with `PerceptionTower` / `PerceptionAdapter` / `FeatureProjector` objects — and its training stack (`amql-cli train`, `--freeze`/`--train-only`, NVFP4-aware training) is exactly the tool for the alignment stages. The work is: (a) generalise the vision-tower path to a second modality, (b) add an audio data kind to training, (c) accept `input_audio` in the server API instead of the current 400.

---

## 2. Grounding — what exists today (checked against the repos, 2026-12-14)

### AMQL serving (docs/server.md, src/Amql.Inference)
- A chat model whose container carries a **vision tower this build runs** (Gemma 4's) reads images: `images: true` in `/v1/models`; `image_url` / `input_image` content parts in user messages and tool results. **Audio content parts are refused (400)** — server.md: "Refused … legacy `functions`, `n > 1`, audio and other content parts".
- The tower's weights live in **host memory**, copied to the GPU a layer at a time when an image arrives: 0.9 s first picture, **0.15 s a picture** after (gemma-4.md). The vision tower **does not run across nodes** in distributed mode (`distributed.not_supported`).
- `VisionPlan.cs` turns an image into patches + a token count; the tower's config is read from the container it carries.

### AMQL container format (docs/export-qwen3.8-flash-next.md §2.4)
- `system_graph.json` already declares components **`PrimaryText`, `Perception`, `Drafter`** and logical objects **`Embedding`, `DecoderStack`, `FinalNorm`, `OutputHead`, `PerceptionTower`, `PerceptionAdapter`, `FeatureProjector`, `ExpertBank`**, with source bindings back to HF tensor names.
- Export materialises the tower under `model.visual.*` with a `vision_config` (`Qwen4NextLayout.cs`: `model_type = "qwen4_exp_vision"`, `hidden_size`, `num_hidden_layers`, `transform`); presence of a Perception component with representations switches the architecture to `ConditionalGenerationArchitecture`.
- So the *shape* of a second perception tower is already in the format — it is vision-specific in naming and in the runtime, not in the container model.

### AMQL training (docs/training.md, docs/remote-training.md)
- `amql-cli train`: C# + CUDA reverse-mode autograd (Tape/Backward), no Python, no PyTorch. Trains any family the `ComponentOpPlan` covers — including **gated short convolution (LFM)**, **sliding-window softmax attention**, norms, MoE routing, depth loops.
- Weight selection: `--freeze <regex>` / `--train-only <regex>` on `objectId/tensorName` keys; freezing the embedding saves most of the optimiser memory.
- **NVFP4-aware training**: NVFP4 weights train against their own codes with f32 masters (straight-through estimator); BF16 and NVFP4 can be baked in place, MXFP4/FP8/F32 cannot. Qwen4-35B-A3B is served as an **NVFP4 GPTQ container** (qwen4-device-tp.md: 38.1 GiB BF16 table on an RTX 5090) — so in-place bake of trained text weights is possible, patch-only is the safe route.
- Data today is **text-only**: JSONL `{"prompt","completion"}` / `{"text"}` / plain text. `train check` names operators a model has that training does not cover (masked diffusion, clamped GLU, packed NVFP4/MXFP8 stacks, gated ReLU, unresolved position policy, token-dependent residual conv taps).
- Remote training (`/amql/training`): Studio drives `amql-cli train` on a remote amql-server, one run at a time, always `--patch-only`, then **bake** stages the weights into a store container (update-in-place via commit, or a new container `as`). Tensor-parallel across nodes (`--tp`, `--tp-local`).
- Memory: full-parameter AdamW f32 = **16 bytes/parameter**; activations with recomputation are one layer's at a time.

### Ariadne side (Ariadne repo: docs/design-voice-latency-c12.md, docs/speech-model-hosting.md)
- Today's voice path is a cascade: wyoming-faster-whisper ASR → agent → Piper TTS. The speech-model swap was **parked 2026-09-11**.
- design-voice-latency-c12.md sketches **Layer B — realtime omni front-end**: a `RealtimeOmniAdapter` sending user audio straight to an omni model, transcript still captured as a side output. An audio tower on Qwen4 is what makes Layer B real with the *main* model instead of a separate omni endpoint.

### Reference architectures (web research, 2026-12-14)
- **Qwen3-Omni-30B-A3B** (Apache-2.0): Thinker–Talker MoE; **AuT audio encoder ~0.6B trained from scratch on 20M hours** (80% zh/en ASR, 10% other-language ASR, 10% audio understanding); ~543M SigLIP2-initialised vision encoder; TMRoPE time-aligned RoPE; 128-bin log-mel at 16 kHz; up to ~40 min audio; first-packet latency ~234 ms (audio).
- **Encoder geometry** (Qwen3-ASR reference implementations): chunked Conv2d stem → sinusoidal positions → windowed transformer → LayerNorm + **2-layer adapter to the LM hidden size**; audio-placeholder fusion at the embedding step.
- **Qwen3-Omni training curriculum**: S1 encoder alignment (encoders trained, **LLM frozen**), S2 general training (~2T tokens: 0.57T text / 0.77T audio / 0.82T images), S3 long context (8K→32K); post-training SFT + distillation + GSPO.
- **Jina "Bootstrapping Audio Embeddings"**: the *module-combination* trick — take an audio encoder from one model and an LLM from another, init an omni shell with matching dims, copy weights. Proven across families (Qwen3-Omni encoder + Qwen2.5 LLM). Caveat: cross-modal transfer works on full models, **not on pruned ones**.

---

## 3. Options considered

| Option | What it is | Verdict |
|---|---|---|
| **A. Transplant + align (recommended)** | AuT encoder (frozen or partly frozen) + trained projector into Qwen4's Perception seam; alignment training on ASR pairs | **Recommended.** Proven pattern (Qwen built Omni this way; Jina proved cross-family combination). Cheapest: the 20M-hour encoder comes free under Apache-2.0; we train ~0.6B + a projector, not 35B. |
| B. Train an audio encoder from scratch | AuT-style pretraining | Rejected. 20M hours of audio and a large cluster; AMQL's stack is text-op-centric today; no payoff over A. |
| C. Weight merge of an omni model into Qwen4 | SLERP/TIES/DARE between Qwen3-Omni and Qwen4 | Rejected for the *encoder*: audio understanding does not exist in Qwen4's weights, there is nothing to merge. Merging the omni *LLM* into Qwen4 would degrade the text model (different pretraining corpora, different architecture facts). Merge remains useful *later* — e.g. folding the aligned adapter into a served revision — but it is not the integration path. |
| D. Keep the cascade, swap ASR | wyoming-faster-whisper → better ASR under the existing pipeline | Orthogonal, already parked (speech-model-hosting). Does not give the agent *listening* (prosody, paralinguistics, audio QA); A does. |

---

## 4. Recommended design — transplant + align

### 4.1 Architecture

```
waveform (16 kHz mono)
  → log-mel frontend (128 bins, C# — same DSP as whisper feature extractors)
  → AudioTower (AuT, ~0.6B, frozen by default)
       chunked Conv2d stem → sinusoidal positions → windowed transformer → LayerNorm
  → AudioAdapter / FeatureProjector (2-layer MLP → Qwen4 hidden size, TRAINED)
  → fusion at the embedding step: audio placeholder tokens in the sequence
       (TMRoPE-style time-aligned positions if audio+video interleaving is ever needed;
        plain positions suffice for audio-only)
  → Qwen4 decoder stack (frozen in stage A) → text out
```

- Container: a **second Perception component** (`modality: "audio"`) beside the existing vision one, or the same component generalised with a modality field. `system_graph.json` gains `AudioTower` / `AudioAdapter` objects with source bindings to the AuT checkpoint's tensor names.
- Export/layout: a `Qwen4NextLayout`-style module emits `audio_config` (mirroring `vision_config`: `model_type = "qwen4_exp_audio"`, `hidden_size`, `num_hidden_layers`, `transform`, mel geometry) and materialises the tower under `model.audio_tower.*` in the HF-tier export.
- Runtime: a `GpuEngine.Audio.cs` mirroring `GpuEngine.Vision.cs` — tower weights in host memory, copied layer-at-a-time on first audio, then per-request; `AudioPlan.cs` mirroring `VisionPlan.cs` (mel frames → encoder tokens → token count). Token budget: verify AuT's tokens/s on the real checkpoint (128-bin log-mel suggests roughly ~12.5 tokens/s); cap per request as images are capped (280 tokens today) — e.g. 750 tokens ≈ 60 s, chunk longer audio.
- Server API: replace the audio 400 with `{"type":"input_audio","input_audio":{"data":"data:audio/wav;base64,…"}}` in user messages (OpenAI shape), `data:` URLs only, the server fetches nothing on a client's behalf — same policy as images. `audio: true` in `/v1/models` when the container carries a running audio tower.
- Limits carried over from the vision path initially: GPU engine required; audio requests not batched (image requests are not either — server.md); no audio across TP nodes at first (the vision tower has the same limitation). Adapter interaction needs a decision: gemma-4.md says images need "no Entail adapters" while server.md says "images and adapters run together" — reconcile the two before audio ships, and start with whatever the vision path actually enforces today.

### 4.2 Training plan (stages mirror Qwen3-Omni's S1→S2, scaled down)

**Stage A — projector alignment (the only mandatory stage).**
- Freeze: everything — LLM, AuT encoder. Train: `AudioAdapter` / `FeatureProjector` only (`--train-only` on those keys).
- Data: ASR pairs — audio file + transcript. New training data kind required (see 4.3).
- Why it works: the encoder is already aligned to *speech* by its 20M-hour pretraining; the projector only has to learn Qwen4's embedding space. Jina's result: starting from a pretrained multimodal model drastically reduces the data needed. Expect order 10⁴–10⁵ utterances, not 10⁹ tokens.
- Memory: frozen LLM ⇒ no weight gradients or AdamW moments for 35B; backprop still runs *through* the frozen stack to reach the projector (the Tape handles this — gradients reach inputs of frozen ops). Activations with recomputation are one layer's at a time. The NVFP4 text weights need no masters unless trained.

**Stage B — encoder top-layer tuning (optional, per-domain).**
- `--train-only` on the encoder's last N layers + the adapter; encoder stem and lower layers stay frozen; LLM stays frozen.
- Use case: domain adaptation (telephony, noisy far-field, Ariadne's own voice channel) or a second language pair.

**Stage C — joint light touch (optional, last).**
- Unfreeze the last few LLM layers *or* run the existing LoRA/Entail path beside the aligned tower; small LR, heavy eval gating. This is where Qwen4's "personality" meets listening — do it only after A/B measure clean.

**Gates (existing AMQL discipline):**
- `train check` logits-vs-runtime agreement on text+audio prompts before any bake (today it covers text ops; extend it to the audio path).
- Held-out WER on an ASR eval set per stage; `best/` weights kept by the existing `--eval` machinery.
- Bake: remote runs are `--patch-only` by design; `POST …/bake` stages into a store container, commit puts it in place — the audio tower ships as a **new container version** (`as` a name, or update), never mutating a served model under it.

### 4.3 The one genuinely new piece: audio data in training

Today `amql-cli train` reads text JSONL. Two ways to feed audio:

1. **Cached-features mode (recommended first):** precompute mel spectrograms (and, for stage A, the frozen encoder's output features) offline into a binary store; the training run reads `(feature tensor, transcript tokens)` pairs. The tape trains the projector on features — no conv/attention ops for the encoder needed in the training graph at all. Smallest change, fits the existing data pipeline shape.
2. **In-graph mode (later, for stages B/C):** extend the data kind to carry raw mel + waveform so the encoder runs inside the training graph. Needs new differentiable ops in `ComponentOpPlan`: plain (ungated) Conv1d/Conv2d stem, windowed/block attention over feature frames, sinusoidal position bake. The existing operator table covers gated short conv and sliding-window attention, so this is extension, not invention — but it is real work and should follow a measured stage-A win.

Data sources: LibriSpeech / GigaSpeech / Common Voice / VoxPopuli for ASR alignment; AudioSet-style captions if audio *understanding* (not just transcription) is wanted. Licence check per source; AuT itself is Apache-2.0 via Qwen3-Omni.

### 4.4 Serving & integration path

- **Phase 1:** an `amql-cli` encode/import path that builds the audio container from (Qwen4 NVFP4 container + AuT checkpoint + trained adapter) — the container format already carries Perception components, so this is a mapper, not a format change.
- **Phase 2:** server accepts `input_audio`; `audio: true` in `/v1/models`; GPU-engine-only, audio requests not batched (as image requests are not), no-TP-nodes caveats surfaced in metadata.
- **Phase 3 (Ariadne):** wire the voice channel to the audio tower — retire the ASR hop for the main agent (transcript still emitted as a side output for turn-taking machinery, per design-voice-latency-c12 Layer B). Piper TTS stays; an audio *output* tower (Talker/codec) is explicitly out of scope here.
- **Phase 4 (stretch):** streaming/chunked audio input for realtime (AuT is built for real-time caching), TMRoPE only if video+audio interleaving is ever added.

---

## 5. Risks and open questions

| # | Risk / question | Mitigation / next step |
|---|---|---|
| 1 | AuT licence & weight availability | Apache-2.0 via Qwen3-Omni open weights — confirm the encoder tensors extract cleanly (Jina shows the omni shell + weight-copy pattern works). |
| 2 | Token rate & context budget | Measure AuT's tokens/s on the real checkpoint; set the per-request cap from the prompt-chunk budget (images: ≤280 tokens because 1,120 would not fit a prompt chunk). |
| 3 | Frozen-LLM backprop memory on a 5090 + 35B NVFP4 | Stage A trains only the projector; if activations still do not fit, fall back to cached-encoder-features mode (train projector on features alone, verify end-to-end separately). |
| 4 | `train check` does not cover audio ops yet | Extend it with the audio path before the first bake; until then, stage A in cached-features mode keeps the graph to linear/norm ops that *are* covered. |
| 5 | NVFP4 bake | Text weights stay frozen in A/B ⇒ no bake question. Stage C (if ever) uses NVFP4-aware training + patch, or a new container version via bake. |
| 6 | Pruned/merged Qwen4 variants | Jina: cross-modal transfer fails on pruned models — do the transplant on the **full** Qwen4 container, not a pruned or merged descendant. |
| 7 | Streaming latency target | design-voice-latency-c12 Layer B wants realtime; AuT's ~234 ms first-packet (Qwen3-Omni) is the reference; AMQL's per-request tower copy (0.15 s steady-state for vision) needs measuring for audio chunks. |

---

## 6. Suggested next steps

1. **Spike (small):** extract AuT from the Qwen3-Omni checkpoint; build a minimal container (Qwen4 text stack + AudioTower + untrained projector); run one audio request through the runtime with a random projector to prove the fusion path end-to-end (garbage output expected — the point is the plumbing).
2. **Stage A run:** cached-features training data kind + `--train-only` projector run on a LibriSpeech subset; `train check` extension; WER gate.
3. **Server API:** `input_audio` content part + `audio: true` flag.
4. **Ariadne wiring:** RealtimeOmniAdapter → audio-tower Qwen4 on dgx-cluster; keep the cascade as fallback behind a flag.