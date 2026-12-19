# Voice: speech recognition and synthesis in AMQL

Status: design, 2026-12-19. Nothing here is built yet. Each milestone below says what "done" means.

## Goal

AMQL serves speech recognition (ASR) and speech synthesis (TTS) on the GPU as ordinary models: encoded into a container, loaded on first request, released when idle, sharing memory with the text models. This replaces the faster-whisper and Piper containers on the DGX cluster. The Ariadne speech server stays as the session tier (VAD, endpointing, barge-in, speaker clustering, AVSP) and reaches AMQL over OpenAI-compatible audio endpoints.

The voice does not change: the primary voice remains cori (Piper name `en_GB-cori-medium`). The model underneath it does.

## Decisions

| Question | Decision | Why |
|---|---|---|
| ASR model | Qwen3-ASR, 0.6B by default, 1.7B as an option (Apache-2.0) | Its decoder is a plain Qwen3 language model, which AMQL already runs. The only new part is the audio encoder. Top-tier English accuracy. The same encoder family feeds Qwen3-Omni. |
| TTS model | Qwen3-TTS-12Hz Base, 0.6B by default (Apache-2.0) | A language model over codec tokens, a small depth module for the residual codebooks, and a causal convolutional decoder. No diffusion, no flow matching, no phonemiser (so no GPL espeak-ng). First packet around 100 ms in the authors' figures. |
| Keeping the cori voice | Stage 1: clone from cori reference recordings. Stage 2, only if stage 1 is not close enough: single-speaker fine-tune on the cori source data | The source data is public and CC BY 4.0 (OpenSLR 109, Hi-Fi TTS reader 92, 27 hours). |
| Piper VITS port | Not done | It would need espeak-ng and several ops used by nothing else. The Piper container stays up until the new voice passes a listening test, then goes. |
| Unified model | Qwen3-Omni later, not now | Its audio encoder, talker, depth module and codec decoder are the same parts as the two models above, so this work carries over. The graph roles below are chosen so it fits without a redesign. |
| Protocol | OpenAI-compatible audio endpoints, plus a realtime WebSocket | Standard clients work. |
| Wyoming | Not in AMQL. A bridge in Ariadne.SpeechServer listens on the Wyoming ports and calls the OpenAI endpoints | AMQL stays free of a protocol only legacy clients need. |
| Ariadne ASR service | Kept as the session tier; its Whisper and Piper adapters are replaced by OpenAI clients | VAD, endpointing, barge-in and diarisation live there and its clients (SIP, Discord, Matrix, Teams, satellites) depend on AVSP. |

## What the surveys found

AMQL has no audio code. The server refuses audio content parts (`ServerApp.cs:820`). There is no WAV reader, resampler or mel code, and no WebSocket anywhere (streaming is SSE). Missing in both the CPU runtime and CUDA: a general conv1d (stride, padding, dilation, groups), transposed conv1d, GroupNorm, sinusoidal and learned absolute positions in the generic graph, an audio front end, and sampling from a normal distribution. Cross-attention is also missing but neither chosen model needs it.

Vision is the nearest precedent for audio input (`VisionPlan.cs`, `GpuEngine.Vision.cs`, `ArchMapper.cs:399-470`), but it is written as two hand-coded tower forms with fixed tensor names. Do not copy that shape. Audio is done in the graph with generic ops, per the standing rule: no model-family names in kernels, paths, environment variables or code branches.

Embeddings and decisions are the precedent for a non-chat endpoint: a `Capability` flag, an engine slot on `ModelHost`, a route in `ServerApp` (`ModelHost.cs:15-23`, `:239-441`).

With CUDA, all non-batching models share one global `DeviceGate` (`ModelHost.cs:49`). Speech must not wait behind a long chat generation, so this needs attention (see Resource use).

## Model structure in the container

Three new things in the graph, each described by properties, none by family name.

1. **Audio front end** (a perception transform, modality `audio`). Properties: sample rate, window length and type, hop, FFT size, mel bin count and scale, log and normalisation rule. Executed on the GPU; a CPU reference exists for tests. Verify every property against the reference implementation's feature extractor with goldens; do not assume Whisper's values.
2. **Audio encoder** (a `PerceptionTower` with a generic op plan). Conv downsampling, then a bidirectional or windowed transformer (the existing `AttentionOp` with `Causal=false` and a window), then a projector into the language model's embedding space. Audio spans enter the prompt as placeholder ids replaced by encoder output, the same mechanism images use.
3. **Speech generation** (new role, for TTS and later the Omni talker):
   - a language model whose input embedding at each frame is the sum of a text track and the codec tracks, and whose output is codebook 0;
   - a depth module that predicts the remaining codebooks of a frame from the model's hidden state;
   - a codec decoder: codebook lookup and sum, then causal conv1d and transposed conv1d stages to PCM. It keeps per-stream state so it can decode frame by frame;
   - for cloning, whatever the reference path needs (speaker encoder and, if the model uses in-context codes, the codec encoder).

New generic ops, each on CPU and CUDA with a gradient-free forward only: general conv1d, transposed conv1d, GroupNorm if the checkpoints use it, the activations the codec decoder uses, sinusoidal and learned absolute positions, the mel front end. Read the actual checkpoints and reference source before fixing this list; the above is from papers and a survey, not from the weights.

Import: `amql-cli encode <repo>` must produce the container from the published safetensors through the property-driven path (`docs/property-driven-models.md`, `family-conventions.json`). Extend the conventions; do not add a family branch.

### What the ASR weights hold (as built)

Read from `Qwen/Qwen3-ASR-0.6B`'s safetensors and the reference source; where this differs from the plan above, the weights won.

- **The downsampling is conv2d, not conv1d.** `conv2d1..3` are 3×3, stride 2, padding 1, 480 channels, over (mel bins × frames), each followed by exact (erf) GELU. The 128 mel bins become 16 after three halvings, so `conv_out` maps 480×16 = 7680 to the model width (896), with no bias.
- **Chunks.** The features are cut into chunks of 100 frames (twice `n_window`); each chunk goes through the convolutions alone and gives 13 rows. Sinusoidal positions (timescale 10000) restart in every chunk. Only the rows the clip actually covers are kept (the post-conv length of the heard frames, `(L − 1) / 2 + 1` three times).
- **Encoder.** 18 pre-norm layers (LayerNorm with bias, attention with biased q/k/v/out, fc1 → GELU → fc2), 14 heads of 64. Attention is bidirectional inside windows of `n_window_infer / 100 × 13` = 104 rows and blind across them. Then `ln_post` and a two-layer projector (896 → 896, GELU, → 1024) into the text model.
- **Decoder.** A plain Qwen3 text model (28 layers, width 1024, tied head). Its multimodal rope degenerates to ordinary rope for this model, because audio rows take positions in sequence like text.
- **Prompt.** The chat template (in `chat_template.json`) puts `<|audio_start|><|audio_pad|><|audio_end|>` in the user turn; the pad is replaced by the clip's rows. The reply is `language English<asr_text>…`. A language is forced by writing `language {Name}<asr_text>` after the generation prompt.
- **Front end.** Whisper-like log-mel: 16 kHz, n_fft 400, periodic Hann, hop 160, 128 Slaney mel bins 0–8000 Hz, power 2, centred with reflection, last frame dropped, log10 floored at 1e-10, clamped to 8 below the maximum, then (x + 4) / 4. A clip shorter than 0.5 s is zero-padded to 0.5 s and the padding counts as heard.

So the graph holds a small op program for the tower (`chunk_frames`, `conv2d`, `flatten_chunks`, `linear`, `positions`, `keep_heard`, `layer_norm`, `attention` with a window, `save`/`add`, `repeat`), written by the importer from the tensor shapes and the conventions entry for the audio config's `model_type`; the CPU runtime (`TowerCpu`) and CUDA (`GpuEngine.Audio.cs`, `amql_audio.cu`) both execute that program. Conv2d runs as an NHWC im2col plus the engine's ordinary linear.

Setup note: the published repository has no `tokenizer.json`, only `vocab.json` and `merges.txt`. Generate one once with `AutoTokenizer.from_pretrained(dir).save_pretrained(dir)` (transformers as a setup tool only) before `amql-cli encode`.

## Server

New capabilities `Transcription` and `Speech`, chosen from container facts like the existing ones.

**`POST /v1/audio/transcriptions`** (multipart). Fields: `file`, `model`, `language`, `prompt`, `response_format` (`json`, `text`, `verbose_json`), `stream`. With `stream` it sends SSE `transcript.text.delta` and `transcript.text.done`. Input decoding in-house: WAV (PCM 8/16/24/32-bit and float, any rate, any channel count, downmixed) and FLAC first; MP3 and Ogg Opus after. Resampling to the model's rate with a proper band-limited resampler, not linear interpolation.

**`POST /v1/audio/speech`** (JSON). Fields: `model`, `input`, `voice`, `response_format` (`pcm`, `wav`, `flac` first; `opus` and `mp3` after), `speed`, `stream_format` (`audio` for chunked bytes, `sse` for `speech.audio.delta` / `speech.audio.done`). Audio is sent as it is generated; the first chunk must not wait for the whole clip.

**`GET /v1/realtime`** (WebSocket), OpenAI Realtime event names.
- First: `transcription` sessions (`input_audio_buffer.append/commit/clear`, `conversation.item.input_audio_transcription.delta/.completed`), with `turn_detection: null` (the client commits; this is what Ariadne's session tier will do) and a simple `server_vad`.
- Then: `realtime` sessions that compose ASR, a chat model and TTS inside the server, with `response.output_audio.delta`, `response.cancel` for barge-in, and text streamed into TTS sentence by sentence as the chat model produces it. A unified model later serves the same session type directly.

**Partial transcripts** without re-decoding everything: the encoder runs in windows, so earlier windows' outputs are stable and cached; the decoder prompt up to the last stable window reuses its KV prefix. A partial then costs one new window and a short decode.

**Voices.** A voice is a named entry in a voice store beside the model store: reference audio, its transcript, and derived data (speaker embedding, reference codes) cached per model. Later a voice may also name a fine-tuned adapter. Endpoints: `GET /v1/audio/voices`, `POST /amql/voices` (upload), `DELETE /amql/voices/{name}`. Aliases are supported so `en_GB-cori-medium` resolves to cori and existing callers need no change. An unknown voice is an error, never a silent fallback to another voice.

Also needed: `app.UseWebSockets()`, the new paths in `SelfUpdate.IsInferencePath` and the manager's `Forwarded` list, `/v1/models` reporting the new capabilities, and Studio playground entries (record or pick a file to transcribe; type text and play it).

## Resource use

- Speech models are ordinary registry models: loaded by the first request that names them, released after an idle period, reloaded on demand. Find out how the DGX nodes run today (server alone or under the manager) and make idle release work in that arrangement. A model may be marked to stay warm; the default voice model should, since a cold load would be heard as a delay.
- Memory follows the existing rules: honour `--gpu-memory`, free unified memory properly on release, and encode weights in the same low-bit formats the text models use where quality allows. Measure before choosing; a 0.6B model may not need it.
- Latency while a chat model is generating: a speech request must be able to interleave with a running decode at step boundaries instead of waiting for the whole generation behind `DeviceGate`. Measure the wait first, then fix it in the least invasive way.
- Several streams at once: the encoder, the codec decoder and the depth module batch across streams where the engine already supports batching. Not required for the first milestone.

## Milestones

Each is committed on `main` when its tests pass. Goldens come from the reference Python implementations on tiny random models (CPU torch, fixtures under `tests/Amql.Tests/fixtures/`), plus one check against the real checkpoint.

1. **Audio in.** WAV and FLAC readers, resampler, mel front end on CPU and CUDA. Done: features match the reference extractor within float tolerance.
2. **ASR model.** New ops, encoder plan, import, audio spans into the prompt. Done: tiny-model goldens match; the real 0.6B checkpoint gives the same tokens as the reference on a set of clips; word error rate on a fixed English set is recorded.
3. **ASR serving.** `/v1/audio/transcriptions` with streaming, on-demand load and idle release, Studio entry. Done: server tests pass; latency for a 5-second utterance is recorded on the 5090.
4. **TTS model.** Dual-track model, depth module, codec decoder with streaming state, cloning path, import. Done: tiny-model goldens match; with a fixed seed the real checkpoint produces the same codes as the reference; decoded audio matches within tolerance.
5. **TTS serving and voices.** `/v1/audio/speech` with chunked streaming, the voice store, the cori voice from reference recordings. Done: time to first audio is recorded; a round trip (synthesise, then transcribe with milestone 3) has a low word error rate; speaker similarity to real cori recordings is recorded; sample files are written for a listening test.
6. **Realtime.** The WebSocket, transcription sessions first, then composed speech-to-speech sessions with barge-in. Audio content parts in chat completions are accepted for models that have an audio tower.
7. **Later, each on its own go-ahead:** cori fine-tune if cloning is not close enough; Qwen3-Omni; batching across streams; MP3 and Opus.

Cutover on the cluster happens only when Simon says so: point the Ariadne Router's `asr` and `tts` host rows at AMQL, listen to it for a while, then remove the faster-whisper and Piper services from the compose file.

## Ariadne side (separate repository)

In `Ariadne.SpeechServer`:
- OpenAI-compatible ASR and TTS backends beside the Wyoming ones, chosen by config, so sessions and the `/v1/audio/*` routes can use AMQL. TTS should stream through instead of buffering the clip.
- A Wyoming front end: listeners on the ASR and TTS ports that answer `describe`, `transcribe` and `synthesize` (including the streaming events) by calling the OpenAI endpoints. This serves the clients that still speak raw `wyoming://` (console satellites, the Matrix bot, the Router's Wyoming fallback).

Faults found in the survey, not part of this work unless asked: enrolled voiceprints are never loaded into sessions (`OnlineSpeakerClusterer.LoadEnrolled` has no caller); 8 kHz AVSP streams are passed to VAD as 16 kHz (`AvspConnectionHandler.cs:259-271`); two replicas behind one port break session resume; `--role` is ignored.

## Rules for whoever builds this

- No model-family names in code, kernels, paths or environment variables. Structure goes in the graph.
- transformers and the reference packages are for goldens only, never a dependency.
- One model load on the GPU at a time, with `--gpu-memory` capped. Low priority and limited cores for CPU work. Stop GPU work if Simon says he is gaming.
- Work on `main`, commit finished pieces, do not push, do not deploy to the DGX nodes.
- Report measurements as measured. A milestone with a failing check is not done.

## Measurements (as measured)

### Speech recognition, Qwen3-ASR-0.6B (milestone 2), RTX 5090, 2026-12-19

Set: the 73 clips of `hf-internal-testing/librispeech_asr_dummy` (LibriSpeech clean, 481 s, 1,150 words), kept at `D:\Models\Voice\eval\librispeech-dummy`. Reference: transformers 5.24.1's `Qwen3ASRForConditionalGeneration` on the CPU in f32 with the checkpoint's weights, greedy, 256 tokens at most (`scripts/voice/asr_reference.py`). AMQL: `amql-cli transcribe <container> <folder> --reference <ref.json>`, BF16 weights, one model on the GPU, `--gpu-memory 6`.

| Check | Result |
|---|---|
| Tokens said, against the reference | 73 of 73 clips identical, token for token |
| Word error rate (lower case, punctuation dropped, Mr./Mrs./Dr. spoken out) | 47 / 1,150 = 4.09% (the reference's text is the same, so the same) |
| 5-second utterance (15 clips of 4.5–5.5 s) | 71–84 ms end to end: encoder 27–43 ms, prompt 9–12 ms, first transcript token at 37–52 ms |
| Whole set | 481 s of audio in 7.6 s (64× real time), clip by clip |

The tiny-model goldens (`fixtures/audio-lm-tiny`, from the reference classes on random weights) match on the CPU (encoder rows within 2e-3, logits with audio rows within 5e-3) and on CUDA (projected rows within 1% relative, logits after the prompt within 1%); the log-mel features match the reference extractor within 2e-4 on both.

Since the tokens are identical, every word error is the model's own, not AMQL's; most are proper names in the story clips. The encoder is the larger share of the latency and is not tuned yet: one attention call per 104-row window and positions added from the host.

### Transcription endpoint (milestone 3), RTX 5090, 2026-12-19

`amql-server --model asr=<container> --gpu-memory 6`, requests from Python on the same machine, after one warm-up request.

| Check | Result |
|---|---|
| Same transcript as `amql-cli transcribe` | 73 of 73 clips |
| 5-second utterance (15 clips of 4.5–5.5 s), whole response | 75–111 ms |
| Same, `stream=true`: first `transcript.text.delta` | 48–84 ms |
| Unload, then a request | 1.8 GiB of device memory freed; the next request loads it again (1.3 s, of which the transcription 76 ms) |

As built, and where it adds to the shapes above:
- A container whose audio encoder's facts say how a reply holds its transcript is served as a speech recogniser: capability `transcription` in `/v1/models`, no chat surface (its chat template has no place for the user's text). It runs on the CUDA engine only.
- `json` answers `{"text", "usage": {"type": "duration", "seconds"}}`; `verbose_json` adds `task`, `language` (lower case), `duration` and one segment for the whole clip; `text` is the bare transcript. `temperature` other than 0 is refused (transcripts are said greedily). Clips up to 20 minutes are taken. An unknown `language` is a 400 naming it.
- Idle release on a server without the manager: a model entry's `"idle_minutes"` (in `--config` or `PUT /v1/models/{id}`) unloads it after that long without a request; the next request loads it again. Under the manager its existing `idle_minutes` and `start_on_demand` do the same, and `/v1/audio/transcriptions` and `/v1/audio/speech` are now forwarded (multipart bodies keep their content type).
- `/v1/audio/` and `/v1/realtime` count as inference paths for the self-update drain.
- Studio: the playground has a Speech tab that transcribes a WAV or FLAC file with the selected model, the text streaming in. Recording from a microphone is not there yet.
