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

### What the TTS weights hold (as built)

Read from `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (and its `speech_tokenizer` folder) and the `qwen-tts` 0.1.1 source; where this differs from the plan above, the weights won.

- **Main decoder (the "talker").** A Qwen3-shaped decoder: 28 layers, width 1024, 16 query and 8 KV heads of 128, q/k RMSNorm before rope, SwiGLU, rope θ 1e6. Its declared multimodal rope (sections 24/20/20, interleaved) degenerates to ordinary rope because all three position streams are equal for speech. Its embedding (`codec_embedding`, 3072 rows) holds codebook 0's 2048 codes and the control ids above them; its head (`codec_head`) says codebook 0. Imported through the ordinary text path from a view of the checkpoint that shows it under plain decoder names.
- **Text track.** A separate text embedding (151,936 × 2048) and a two-layer projection (fc1, SiLU, fc2, with biases) into width 1024. Every input row is a text-track row plus a codec-track row.
- **Depth module (the "code predictor").** A second, 5-layer decoder of the same shape, imported the same way as a component of role `Depth`. For each frame it restarts at position 0 on two rows (the main decoder's final-normed state and codebook 0's row), then says codebooks 1–15, one per step, each with its own table and head (`codec_embedding.{k}`, `lm_head.{k}`, stored as `depth.code_tables` / `depth.code_heads`).
- **Next input row** = codebook 0's row + the sum of codebooks 1–15's rows from the depth tables + the next text-track row (the words after the first, then the text end, then the text pad).
- **Prompt.** Text `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`: its first 3 tokens are text-only rows, its last 5 are dropped. A codec prefix (`nothink, think_bos, think_eos, SPEAKER, pad, bos`, or with a language `think, think_bos, LANG, think_eos, SPEAKER, pad, bos`) is paired with text pads, then the text start, then the first word. The conventions entry names the config keys; the importer resolves them to ids in the container's facts.
- **Sampling** (reference defaults): codebook 0 with repetition penalty 1.05 over codes said, the end code held back for the first 2 frames and all control ids but the end suppressed, temperature 0.9, top-k 50; codebooks 1–15 temperature 0.9, top-k 50. Greedy decoding on the real model does not end (it loops); use sampling.
- **Cloning.** The checkpoint's default reference mode feeds the reference clip's codec codes in-context, which needs the codec *encoder*. Built first: x-vector-only cloning, where a speaker embedding from the speaker encoder stands in the prefix. The codec encoder is not built.
- **Speaker encoder.** ECAPA-TDNN (no BatchNorm) over a 24 kHz log-mel: n_fft 1024, hop 256, 128 Slaney bins 0–12 kHz, reflect pad 384, uncentred, ln with floor 1e-5. Out: 1024 values.
- **Codec decoder.** Residual VQ lookup (`embedding_sum / max(cluster_usage, eps)`, 16 codebooks), causal pre-conv, an 8-layer causal transformer with a 72-row window, layer scale and rope θ 1e4, transposed-conv upsampling with ConvNeXt blocks, then SnakeBeta decoder blocks at rates 8, 5, 4, 3: 1920 samples a frame at 24 kHz (12.5 frames a second). The reference decodes in chunks of 300 frames with 25 frames of left context.

Both signal modules are op programs in the graph (`conv1d`, `conv_transpose1d`, `chained_split_conv1d`, `snake_beta`, `codebook_sum`, `pool_stats`, causal windowed `attention` with rope, and the rest; see `AudioGraph.cs`), written by `SpeechModulesImport` from templates in the conventions entries `qwen3_tts` (`speaker_encoder`) and `qwen3_tts_tokenizer_12hz` (`codec_decoder`), with every width checked against the tensors. The two decoders run on the CPU runtime and on CUDA (`CpuRowDecoder`, `GpuRowDecoder`: rows go in as given vectors, like image rows). The speaker encoder and codec decoder run on the CPU runtime (`TowerCpu`) and on CUDA (`GpuEngine.Audio.cs`, `amql_speech.cu`), one executor for any tower program, in exact f32 (TF32/BF16 products cost the codec tens of dB).

Streaming: the server decodes frames in groups (the first 3 frames, then 12) with 72 frames of left context, the codec transformer's attention window. With that context the streamed audio equals one whole decode (122 dB); with the reference's own 25 frames it is only 24 dB from it, which is audible at the joins.

Setup note: as for the ASR model, generate `tokenizer.json` once with `AutoTokenizer.from_pretrained(dir).save_pretrained(dir)` before `amql-cli encode`.

### What the Omni weights hold (as built)

Read from `Qwen/Qwen3-Omni-30B-A3B-Instruct` (Apache-2.0) and transformers 5.24.1's `qwen3_omni_moe` source. One checkpoint holds three modules under `thinker.*`, `talker.*` and `code2wav.*`, with a root config that wraps `thinker_config`, `talker_config` and `code2wav_config`.

**Reused unchanged:**
- *The audio encoder.* The same algorithm and op program as the ASR model's tower (conv2d downsampling in 100-frame chunks, windowed bidirectional encoder, projector), wider (1280, 32 layers, 20 heads, into 2048); the same log-mel front end, 13 rows a second. Its conventions entry is the ASR one without the half-second minimum. The reference preprocessor silently cuts a clip at 30 s; AMQL does not.
- *The thinker* is an ordinary routed-expert text model (48 layers, width 2048, 128 experts, top 8, no shared expert, untied head) imported through the text path. Its multimodal rope degenerates to ordinary rope for text and audio, as audio rows take positions in sequence (checked against the reference's own position ids).
- *The depth module* has the TTS model's shape (5 layers, 16 groups of 2048) and is imported the same way, with the TTS model's sampling rule.
- *The speech generator's prompt and frame rows* (`SpeechPlan.PromptRows`, `FrameRow`, `SpeechGenerator`): the reply's 9 rows are the TTS prompt's rule exactly (role header as text rows; the codec prefix `nothink, think_bos, think_eos, SPEAKER, pad, bos` under text pads, the text start and the first word; the other words ride on the frames said).
- *The codec decoder's* transformer, upsampling and SnakeBeta decoder blocks (same shapes, 1920 samples a frame at 24 kHz).

**New:**
- *Import beside a text model.* The importer finds the text model in the root's sub-config that hears or sees (more than one holds a `text_config`), and its tensors under that module's name (`thinker.model`). The talker's conventions entry (`qwen3_omni_moe.speech_generation`, `beside_text: true`) imports the talker as a component of its own (`talker`, role `SpeechDecoder`) beside the text model's `target`, plus the depth module, the text-track projection and the context projection; the facts say which component decodes.
- *The talker* is itself a routed-expert decoder (20 layers, width 1024, 128 experts top 6 plus a shared expert behind a sigmoid gate). Its input for a user's turn is the thinker's word embeddings through `text_projection`, except at audio, image and video rows, where it is the thinker's residual entering layer 24 (`accept_hidden_layer`) through `hidden_projection`. System turns and earlier replies are not read. A voice is a preset id (`chelsie`, `ethan`, `aiden`) in the speaker slot: there is no speaker encoder.
- *The thinker's state part way up.* `GpuEngine.PrefillResidualSink` hands each prefill chunk's residual entering a layer to the server, which keeps the rows the talker reads (`ResidualCapture`). Managed code only; the prompt is read whole for it.
- *The codec decoder's code table* is one `[32768, 1024]` table indexed `code + 2048 × group` and averaged over the 16 groups (new op `code_embedding`), and its transposed convolutions trim `kernel − stride` from both ends (`trim_start`), so T frames give `1920 T − 555` samples, as the reference's do; the last frame's tail is less than a frame.
- *The model's own voice in the server* (`ReplySpeaker`, capability `spoken_replies`) and audio parts in chat (capability `audio_input`); see Server.

Goldens: tiny random models built with the reference classes (`make_omni_lm_tiny.py`, `make_omni_code2wav_tiny.py`, `make_omni_talker_tiny.py`), saved in the published layout. The talker golden checks the thinker's state at a clip's rows, the talker's prompt as the reference's generate builds it, and teacher-forced logits of the talker and the depth module.

## Server

New capabilities `Transcription` and `Speech`, chosen from container facts like the existing ones.

**`POST /v1/audio/transcriptions`** (multipart). Fields: `file`, `model`, `language`, `prompt`, `response_format` (`json`, `text`, `verbose_json`), `stream`. With `stream` it sends SSE `transcript.text.delta` and `transcript.text.done`. Input decoding in-house: WAV (PCM 8/16/24/32-bit and float, any rate, any channel count, downmixed), FLAC and MP3 (MPEG-1, 2 and 2.5 Layer III, CBR or VBR, ID3/APE tags skipped, LAME gapless trimming); Ogg Opus after. Voice uploads (`POST /amql/voices`) take the same formats. Resampling to the model's rate with a proper band-limited resampler, not linear interpolation.

**`POST /v1/audio/speech`** (JSON). Fields: `model`, `input`, `voice`, `response_format` (`pcm`, `wav`, `flac`, `mp3`: `audio/mpeg`, constant bitrate, 64 kbit/s mono at the speech model's 24 kHz, frames sent as they are made after an Info frame; `opus`: `audio/ogg`, Ogg Opus, CELT at 32 kbit/s, a page every 100 ms), `speed`, `stream_format` (`audio` for chunked bytes, `sse` for `speech.audio.delta` / `speech.audio.done`). Audio is sent as it is generated; the first chunk must not wait for the whole clip.

If you omit `voice`, AMQL uses the voice named or aliased `default`, or the sole installed voice. Otherwise, choose a voice from `GET /v1/audio/voices`. An explicit unknown voice still returns `voice_not_found`.

**`GET /v1/realtime`** (WebSocket), OpenAI Realtime event names.
- First: `transcription` sessions (`input_audio_buffer.append/commit/clear`, `conversation.item.input_audio_transcription.delta/.completed`), with `turn_detection: null` (the client commits; this is what Ariadne's session tier will do) and a simple `server_vad`.
- Then: `realtime` sessions that compose ASR, a chat model and TTS inside the server, with `response.output_audio.delta`, `response.cancel` for barge-in, and text streamed into TTS sentence by sentence as the chat model produces it. A unified model later serves the same session type directly.

As built (milestone 6), where it adds to or differs from the above:
- **Session type and models.** `?intent=transcription`, or a `?model=` that serves transcription, opens a `transcription` session; otherwise `?model=` names the chat model of a `realtime` session. A name that cannot serve is refused before the upgrade, as an ordinary JSON error (400/404). The three models of a realtime session: `session.model` (chat), `session.audio.input.transcription.model` (ASR), and `session.audio.output.model` (TTS, an AMQL field; flat `speech_model` in the beta shape). Each may be left out when exactly one loaded model serves that use. The voice is `session.audio.output.voice` (or the beta's flat `voice`), a name or alias in the voice store; an unknown voice is an `error` event (`voice_not_found`) and the update is not applied. A spoken reply with no voice set fails (`response.done` status `failed`, plus an `error`).
- **Events.** GA names throughout; the beta's `transcription_session.update` (answered with `transcription_session.updated` in the beta shape), `input_audio_format`, `input_audio_transcription`, flat `turn_detection`, `modalities` and `max_response_output_tokens` are accepted too. Client events: `session.update`, `transcription_session.update`, `input_audio_buffer.append/commit/clear`, `conversation.item.create` (text messages only), `response.create`, `response.cancel`. Anything else is an `error` (`unknown_event`). Server events: `session.created/updated`, `input_audio_buffer.committed/cleared/speech_started/speech_stopped`, `conversation.item.added/done`, `conversation.item.input_audio_transcription.delta/completed/failed`, `response.created`, `response.output_item.added/done`, `response.content_part.added/done`, `response.output_audio_transcript.delta/done`, `response.output_audio.delta/done` (or `response.output_text.delta/done` with `output_modalities: ["text"]`), `response.done`, `error`.
- **Audio.** In: 16-bit mono PCM, 24 kHz by default (`pcm16`, `{"type": "audio/pcm", "rate": 24000}`); other rates from 8 to 48 kHz are taken as an AMQL extension. It is resampled to the recogniser's rate with `Resampler`. Out: 16-bit mono PCM at 24 kHz only. A commit needs at least 100 ms (`input_audio_buffer_commit_empty`); the buffer holds at most 20 minutes.
- **Turns.** With `turn_detection: null` the client commits and then sends `response.create` for a reply, as OpenAI's API works (a commit alone transcribes). With `server_vad` (the default, as OpenAI's) speech is found by energy: 20 ms frames, level = RMS in dBFS mapped from −80 dB (0) to 0 dB (1), so threshold 0.5 is −40 dBFS; speech starts after 60 ms of voiced frames and stops after `silence_duration_ms` of unvoiced ones. `audio_start_ms` includes `prefix_padding_ms`; the turn is committed, transcribed and (with `create_response`, default true) answered. With `interrupt_response` (default true), speech starting during a reply cancels it (`status_details.reason` `turn_detected`); `response.cancel` gives `client_cancelled`. `semantic_vad` is refused.
- **Replies.** The chat model runs without thinking (a spoken reply would wait in silence through it), on the conversation's items as messages, the session's `instructions` as the system message. Its text is cut into sentences as it comes (`. ! ? ;` before white space, a line break, or a comma or space past 200 characters; markdown marks dropped) and each sentence is spoken as soon as it is complete; its `response.output_audio_transcript.delta` is sent when it starts to be spoken. A cancelled reply ends at once: generation stops at its next token, audio not yet sent is dropped, and the speech model stops at its next frame on its own time. The reply's item keeps the text that was spoken. `response.done.usage` carries `amql_first_text_ms` and `amql_first_audio_ms` (from the reply's start); token counts are not reported.
- **Each use leases its model** (loading it if needed) for that use only, and takes the model's gate as requests do, so a session does not keep a model loaded between turns.
- **Draining.** `/v1/realtime` counts as an inference path; a server draining for an update closes idle sessions with 1001 (going away) so the drain can finish.
- **Manager.** `/v1/realtime` is forwarded: the socket is joined to one on the instance serving `?model=` (started on demand), messages passed both ways unchanged; an instance key opens it for that instance's model. One instance serves a session, so a realtime session needs its three models on that instance's server.
- **Browsers** cannot set `Authorization` on a WebSocket; OpenAI's `openai-insecure-api-key.` subprotocol is not taken, so a server with `--api-key` is reachable only from clients that can send the header.

**Audio content parts in chat** (`{"type": "input_audio", "input_audio": {"data": base64, "format": "wav"}}`, WAV, FLAC or MP3) are heard by a chat model with an audio encoder on its chat path (an omni model: capability `audio_input` in `/v1/models`). The clip is encoded once and its rows placed in the prompt where the template's audio placeholder stands, as image rows are; a request with audio runs alone (not batched with others) and its prompt is not kept as a reusable prefix past the clip. A recent clip is cached by its bytes, so a conversation about one clip encodes it once. Any other model refuses audio parts with a 400 (`audio_not_supported`), naming the model and why (no audio encoder, or a recogniser that serves transcription only).

**The model's own voice** (an omni model's talker: capability `spoken_replies`). It is used in `realtime` sessions; chat completions do not return audio (no `modalities: ["audio"]`). A realtime session whose chat model hears takes the user's committed audio itself, as an audio part, rather than transcribing it; it is transcribed as well only when the session names a recogniser (`session.audio.input.transcription.model`). A reply is said by the chat model itself when the session names no speech model (`session.audio.output.model`) and its voice is unset or one of the model's own (the model's load notes name them; Qwen3-Omni has `chelsie`, `ethan`, `aiden`; unset takes the first). Any other voice, `cori` among them, goes to the session's speech model as before, so an omni model can hear the user and reply through the standalone speech model in the cori voice. The model's own voice speaks once the reply is written (its transcript deltas go as it is written), not sentence by sentence; the prompt is read whole for it, keeping the thinker's state where the talker reads it (`ResidualCapture`), so no prefix is reused.

**Partial transcripts** without re-decoding everything: the encoder runs in windows, so earlier windows' outputs are stable and cached; the decoder prompt up to the last stable window reuses its KV prefix. A partial then costs one new window and a short decode.

**Voices.** A voice is a named entry in a voice store beside the model store: reference audio, its transcript, and derived data (speaker embedding, reference codes) cached per model. Later a voice may also name a fine-tuned adapter. Endpoints: `GET /v1/audio/voices`, `POST /amql/voices` (upload), `DELETE /amql/voices/{name}`. Aliases are supported so `en_GB-cori-medium` resolves to cori and existing callers need no change. An unknown voice is an error, never a silent fallback to another voice.

Also needed: `app.UseWebSockets()`, the new paths in `SelfUpdate.IsInferencePath` and the manager's `Forwarded` list, `/v1/models` reporting the new capabilities, and Studio playground entries (record or pick a file to transcribe; type text and play it).

## Training a voice

A voice cloned from recordings of one speaker, with its pace set and the clone checked, all inside AMQL (no Python). The server does the work, because it holds the speech model, the transcription model and the voice store; the voice is kept on the server that trained it, ready for `/v1/audio/speech` by its name or aliases. It is the method used by hand for Ariadne's voices (below), built in.

**`POST /amql/voices/train`** (multipart; `ServerApp.VoiceTrain.cs`, measures in `VoiceTraining.cs`):
- `file` (repeat it): the speaker's recordings, WAV, FLAC, MP3, Ogg Opus, or a zip of them (taken in name order). A recording over 15 s is cut in the middle of its pauses (0.3 s or longer) into pieces of at most 12 s. Every piece is trimmed to a tenth of a second around its speech (a 20 ms frame is speech within 35 dB of the loudest and above −70 dBFS) and faded over 10 ms.
- `name`; optional `aliases`, `attribution`, `license`, `source` as for `POST /amql/voices`. A voice of that name is replaced; an alias held by another voice is refused (409) before anything runs.
- `language` (one the speech model knows; else it follows the text). `reference_seconds` (default 18): the first pieces are joined 0.3 s apart until this long, set to an RMS of 0.1, and become the reference. `held_out` (default 6): the next pieces are kept back to measure the clone against.
- `pace`: `own` (the speaker's pace in the held-out pieces), `match` (the pace of the `pace_file` recordings, for a voice that stands in for another, such as a Piper voice; the default when there are any), `model` (speed 1), or words a minute.
- `sentences`: lines for the clone to say in the checks; else what the held-out pieces (or, matching, the recordings to match) say, as the transcription model hears them.
- `model`, `transcriber` (`none`: no transcription; then `sentences` and a `pace` of `model` or words a minute are needed).

What it does:
1. Builds the reference and stores the voice.
2. Transcribes the held-out pieces, and any recordings to match.
3. Has the clone say the lines the target pace was measured on, twice (two seeds) at speed 1, and sets the voice's speed to target ÷ clone, clamped to 0.5 to 2. Pace is units a minute of speech span (first speech frame to last, pauses included), a unit being a word, or a character for Chinese and Japanese. The clone must say the same lines as the target: words a minute depend on the words (German compounds are said fewer to the minute), and measuring on other lines set Thorsten's speed to 1.47 where 1.22 is right.
4. Says the check lines twice at that speed. The time-stretch scales pace by the speed, so when these are the lines the target was measured on they give a second measure of the clone's pace at speed 1; the speed is set again from both measures (four seeds), and if that moves it by more than 2% the lines are said again at the new speed (`speed_first` in the report keeps the first). Two seeds alone set Thorsten's speed to 1.30 on dgx-01 (pace 230 for 214) where the RTX 5090 set 1.22 (216). Then it transcribes the check lines (error rate over units) and compares speaker rows. Likeness is the mean cosine to each held-out piece: for the real pieces, each against the others; for the clone, each seed's lines joined; and for the recordings matched.
5. Keeps `training/report.json`, `real.wav` (the held-out pieces), `clone.wav` (seed one) and `match.wav` in the voice's folder.

The reply is server-sent events: `progress` (`message`), then `done` (`voice`, `report`) or `error`. A drain for an update waits for a run, as it does for other inference.

**`amql-cli train voice <recordings: files, folders, zips> --name N [--server URL]`**, with `--alias`, `--attribution`, `--license`, `--source`, `--language`, `--pace`, `--pace-recordings`, `--sentences <file>`, `--reference-seconds`, `--held-out`, `--model`, `--transcriber`, `--report out.json`. It sends the run to the server (`--server`, else `$AMQL_SERVER`, else `http://127.0.0.1:8000`; `--api-key` or `$AMQL_API_KEY`) and prints its progress and report.

**Studio:** Train page, *What to train: A voice, from recordings of a speaker*. Run on this computer's server (the Server page's) or a remote server; recordings (files or a folder), name, aliases, language, pace (own, match other recordings, speed 1, or words a minute), lines to test with, credits, and under Advanced the reference length, pieces held back and the two models.

Measured on the RTX 5090, 2026-12-20, `tts-0.6b` and `asr-0.6b` loaded (Thorsten-Voice, 14 clips, 75 s):

| Run | Speed | Pace after (target) | Words misheard | Likeness: real / clone / matched | Time |
|---|---|---|---|---|---|
| Matching Piper's `de_DE-thorsten-medium` (10 sentences) | 1.22 | 216 (214) | 1.5% | 0.992 / 0.988 / 0.985 | 22 s |
| The speaker's own pace (a zip of the clips) | 1.03 | (146) | 3.7% | 0.992 / 0.989 | |
| One 78 s recording of all the clips, speed 1 | 1.00 | | 2.0% | 0.993 / 0.989 | |

The run by hand (Python, below) set 1.18 for the same match: its clone at speed 1 read 181 a minute, this one 175 (other seeds, and the Piper lines as the recogniser heard them rather than as written). The long recording was cut into 10 pieces.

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
   *Changed when built:* torch's sampler cannot be reproduced, so "the same codes with a fixed seed" is checked as greedy goldens on the tiny model and, on the real checkpoint, teacher-forced: the reference's sampled frames are run through AMQL and every head's top code is compared with the reference's.
5. **TTS serving and voices.** `/v1/audio/speech` with chunked streaming, the voice store, the cori voice from reference recordings. Done: time to first audio is recorded; a round trip (synthesise, then transcribe with milestone 3) has a low word error rate; speaker similarity to real cori recordings is recorded; sample files are written for a listening test.
6. **Realtime.** The WebSocket, transcription sessions first, then composed speech-to-speech sessions with barge-in. Audio content parts in chat completions are accepted for models that have an audio tower.
7. **Later, each on its own go-ahead:** cori fine-tune if cloning is not close enough; Qwen3-Omni; batching across streams; MP3 and Opus.
   *Decided 2026-12-19:* Simon accepted the cloned cori voice ("perfectly adequate"), so the cori fine-tune of the standalone speech model is dropped. MP3, Qwen3-Omni and Opus (as AMQL's own code, no third-party library) are approved. The standalone recogniser and speech model with `cori` stay the speech stages for any chat model, including Qwen4 for the large Ariadne; the Omni talker keeps its preset voices for now. Giving the Omni talker the cori voice is later work: AMQL must be able to do that fine-tune itself (`amql-cli train`, no Python), and readiness is to be shown without running it. Batching across streams is still not approved.

Cutover on the cluster happens only when Simon says so: point the Ariadne Router's `asr` and `tts` host rows at AMQL, listen to it for a while, then remove the faster-whisper and Piper services from the compose file.

## Giving the Omni talker the cori voice (assessment, 2026-12-19)

Not started; this is what it would take. **Measured** means read from the checkpoint or run here; everything else is an estimate.

**What a voice is in the talker.** One 1024-wide row of the talker's codec embedding, placed in the speaker slot of the reply's prefix (ids 2301–2303 are chelsie, ethan, aiden). There is no speaker encoder, so a voice cannot be cloned from a recording the way the standalone speech model does it.

**The reference method.** Qwen publishes no talker fine-tune for Qwen3-Omni and says nothing of adding voices. The nearest recipe is Qwen3-TTS's single-speaker fine-tune (`finetuning/sft_12hz.py` in the Qwen3-TTS repository): the whole talker and code predictor are trained with AdamW (lr 2e-5, weight decay 0.01, bf16, batch 2 × 4 accumulation, 3 epochs, gradient clip 1.0), loss = codebook-0 cross-entropy + 0.3 × the code predictor's cross-entropy over codebooks 1–15; target codes come from the Qwen3-TTS tokenizer's encoder; the new speaker's row is the speaker encoder's output for the reference clip, copied into the table after training, never trained itself. Data is JSONL of audio, transcript and one reference clip. No amount of data is given.

**Parameters (measured, from the checkpoint).** Talker 3.32 B in all: routed experts 3.02 B, code predictor 142 M, attention and norms 94 M, shared expert 47 M, text and hidden projections 6.3 M each, codec embedding and head 3.1 M each, routers 2.6 M. Active per frame: about 0.28 B in the talker plus the code predictor's 142 M run for 15 steps.

**The hard part: target codes in Omni's code space.** Training needs the codes the talker should have said for each recording. Omni ships no codec encoder, and its codec decoder is not the TTS tokenizer's (one averaged table of 32,768 rows where the TTS decoder sums 16 residual codebooks; the rest of the decoder has the same shapes). **Measured (2026-12-19): they do not share a code space.** 12 s of real cori (War of the Worlds) was encoded by the Qwen3-TTS tokenizer (12 Hz, 16 codebooks) and decoded two ways (reference code, CPU). Its own decoder gives the audio back (correlation 0.89, level within 3%; the recogniser's transcript is word for word the original's). Omni's code2wav, given the same codes, gives unrelated sound: correlation −0.01, 2.7 times the level, and the recogniser hears nothing. So the TTS encoder cannot make training targets for the talker. The options are training a codec encoder against Omni's decoder (a project of its own: an encoder of the TTS tokenizer's size, trained with the decoder frozen, on many hours of speech), or finding codes for each recording by optimisation through the decoder (slow, and unproven for a decoder that averages 16 lookups). This is what makes giving the talker cori weeks of work rather than days.

**Choices, cheapest first.**
1. *Learn the speaker row only* (1,024 values; talker, code predictor and thinker frozen). Smallest risk to the talker's other voices and to the thinker; may not reach cori's timbre from one row. The talker still runs forward and backward through all 20 layers for the gradient of one row.
2. *A LoRA on the talker's attention and shared expert, plus the row* (a few million values). AMQL's adapter trainer already trains LoRA on routed-expert models (the Qwen4 dynamic adapters).
3. *Full fine-tune as Qwen3-TTS does.* AdamW state for 3.3 B parameters is about 53 GB in f32 (weights, gradients, two moments): it does not fit the 5090; on a DGX node's 128 GB of unified memory it fits beside nothing else.

**Data.** OpenSLR 109 (Hi-Fi TTS) reader 92 (cori), about 27 h, CC BY 4.0, plus the LibriVox recordings in `D:\Models\Voice`. Each example needs a user turn for the talker to read; a plain request to say the text ("Read this aloud: …") with the thinker's embeddings is the simplest, and keeps the thinker out of the gradient.

**Cost (estimate).** 27 h is about 1.2 M frames. A pass is roughly 6 × active parameters × rows: about 2e15 for the talker and 1.6e16 for the code predictor per epoch, so minutes per epoch at the 5090's rate and, allowing for an unoptimised trainer, about an hour; on a GB10 node several times that. Option 1 or 2 fits the 5090 with the talker's experts in 4 bits (the talker in BF16 is 6.6 GB).

**Risks.** The code-space question above decides whether this is days or weeks. Training the talker on one speaker may pull its other voices and its prosody; a row-only first attempt limits that. The reference's own recipe trains in bf16 without an f32 master copy, so its learning rate is not a guide for AMQL's f32 trainer. Success has to be judged by ear and by speaker similarity against real cori recordings, as milestone 5 did.

**What AMQL needs to do it itself (no Python).** Gradients through the talker with rows as input (not token ids) and through the code predictor; the speaker row (or a LoRA) as the trained parameter; a dataset reader for audio + transcript that makes target codes with a codec encoder; the loss above. Status of each is recorded under Measurements as it is built.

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

### Speech generation, Qwen3-TTS-12Hz-0.6B-Base (milestone 4), RTX 5090, 2026-12-19

- **Tiny model** (`fixtures/make_tts_lm_tiny.py`, the reference classes): prompt rows, first logits and all 23 greedy frames match, with and without a forced language, on the CPU runtime and on CUDA. Speaker encoder and codec decoder (`fixtures/make_tts_modules_tiny.py`): mel within 1e-3, embedding within 2e-3, PCM within 5e-6, whole and chunked.
- **Real checkpoint, teacher-forced** (`scripts/voice/tts_reference.py`: 4 sentences sampled by the reference, 197 frames, 3,156 heads; `amql-cli speak <container> --reference reference.json`, BF16 weights on CUDA): top code agrees on 3,141 of 3,156 heads (99.52%), and on 1,372 of 1,372 (100%) where the reference's top two logits are at least 0.5 apart. The 15 misses are near-ties.
- **Speaker encoder, real checkpoint**: cosine 1.0000000 with the reference in f32 (max difference 1.9e-6), 0.9999983 with the reference run in bf16.
- **Codec decoder, real checkpoint**: 40 frames of the reference encoder's codes decode to within 4.4e-6 of the reference (SNR 115.7 dB).
- **End to end** (`amql-cli speak --voice <clip> --out x.wav`): "The quick brown fox jumps over the lazy dog." gives 38 frames (3.0 s) in 1.08 s on CUDA (2.8× real time, first frame 235 ms, with depth heads on the host); the codec decode on the CPU took 2.6 s. The milestone-2 recogniser reads it back word for word.


### Speech endpoint and the cori voice (milestone 5), RTX 5090, 2026-12-19

- **Cori voice.** Simon confirmed `D:\Models\Voice` as the source: the reference is 20 s of Cori Samuel's LibriVox reading of *Beyond Good and Evil* (chapter 1, from 60 s), decoded from the MP3 and resampled to 24 kHz. Stored as voice `cori` with aliases `en_GB-cori-medium` and `en_GB-cori-high`. The Piper checkpoints and kokoro samples beside them are model output and were not used.
- **Time to first audio** (`/v1/audio/speech`, `response_format: pcm`, "Please remind me to call the dentist tomorrow morning at nine.", 3.9 s of speech, measured at the client): 108–124 ms warm over 4 runs (server's own count 81–93 ms); 230 ms on the first request for a voice, which also computes its speaker embedding. The whole utterance takes 0.88–0.95 s: 4.3× real time, so playback as it arrives has no gaps.
- **Codec and speaker encoder on CUDA** (real checkpoint vs the reference): codec max difference 1.3e-6 (117.4 dB) for 40 frames; 3 s of audio in 16 ms; a streamed group in 12–15 ms. Speaker embedding cosine 1.0000000 (max difference 2.4e-6), 6 ms for 3 s.
- **Round trip** (`amql-cli speak --text-file … --voice cori-reference --out-dir`, then `amql-cli transcribe` on the folder): 20 sentences, 71 s of speech, word error rate 2/192 = 1.04%. Both errors are numbers the recogniser wrote as digits ("Platform 9 in 20 minutes"), so no word was lost.
- **Speaker similarity** (cosine of the checkpoint's own speaker encoder, `amql-cli speak --similarity`): synthetic cori against six held-out real cori clips (*War of the Worlds* chapters 3 and 7, *Beyond Good and Evil* chapter 5): 0.985–0.987. On the same scale real cori against real cori is 0.992–0.998 (across the two books, which also shows they are one reader) and a different speaker (LibriSpeech 1272) is 0.93. Caveat: cloning conditions on this same encoder, so it flatters the clone; an independent speaker-verification model would be a fairer judge.
- **Listening test**: `D:\Models\Voice\samples\cori-roundtrip\00.wav`–`19.wav` (the 20 sentences in `D:\Models\Voice\eval\tts-roundtrip.txt`), with `real-cori-voice-reference.wav` and `real-cori-war-of-the-worlds.wav` beside them. Simon has listened and is happy with the quality.

### MP3 (in-house, no library), 2026-12-19

`Mp3Decoder`, `Mp3Encoder` and `Mp3Tables` in `src/Amql.Inference/Audio`. The reference is mpg123 through libsndfile 1.2.2 (soundfile in `D:\Models\Voice\venv-tts`), which also wrote the LAME files; `tests/Amql.Tests/fixtures/make_mp3_fixtures.py` makes the fixtures (359 KB).

- **Decoder against mpg123**: 16 fixtures (MPEG-1 32/44.1/48, MPEG-2 16/22.05/24, MPEG-2.5 8/11.025 kHz; mono, joint mid/side, plain and intensity stereo; short and mixed blocks; CBR and VBR with Xing; CRC; ID3v2 + APEv2 + ID3v1) all within 0.505 of a 16-bit step of mpg123's output, which is rounding only (as floats, 126–131 dB). LAME never writes intensity stereo, mixed blocks or CRCs: those fixtures are LAME frames with their mode bits changed, or frames from the script's own bitstream writer, decoded by both. A real file (LibriVox, 6 min, MPEG-2 22.05 kHz mono 64 kbit/s with ID3v2 and an Info frame) matches at 129.0 dB and decodes in 0.7 s.
- **Where it differs from mpg123, on purpose**: intensity stereo in the top short band when that band holds right-channel lines (mpg123 applies it anyway; the standard and FFmpeg do not), and the illegal intensity position in MPEG-2 (the standard's largest value; mpg123 uses 7 as in MPEG-1). The fixtures keep clear of both. Free-format streams are not read. Damaged stretches are skipped by finding the next two frames that agree; a frame whose reservoir is lost plays as silence.
- **Encoder** (mono, long blocks only, CBR; quality against the input after our decoder; mpg123 decodes every stream the same within 126.8–133.8 dB, and both trim the delay exactly from the Info frame):

| Input | Bitrate | SNR |
|---|---|---|
| 1 kHz tone at 0.5, 24 / 22.05 / 16 kHz | 64 kbit/s | 58.7 / 60.7 / 64.1 dB |
| 1 kHz tone, 44.1 / 48 / 32 kHz | 128 / 128 / 96 kbit/s | 70.1 / 70.7 / 66.9 dB |
| 1 kHz tone, 8 / 12 kHz | 32 kbit/s | 55.6 / 53.5 dB |
| speech (`cori-roundtrip\00.wav`, 24 kHz, 3.0 s) | 32 / 64 / 128 kbit/s | 14.6 / 30.8 / 48.2 dB |

- **Round trip through the recogniser** (`amql-cli transcribe containers\asr-0.6b`, `--gpu-memory 4`): `00.wav` from the WAV, our 64 kbit/s MP3 and our 32 kbit/s MP3 all give "The birch canoe slid on the smooth planks."; 30 s of the LibriVox MP3 is transcribed word for word.
- **Speed** (one core): encoding 6 min at 22.05 kHz, 64 kbit/s, takes 2.5 s (141× real time); a 3 s clip about 0.1 s including start-up.
- **Streaming**: the Info frame goes first; each frame follows once the next one's data no longer reaches back into it (usually one frame, 24 ms at 24 kHz). The encoder delay is 1,057 samples (filterbank 481 + MDCT 576). A streamed reply has no length in its Info frame, so players (mpg123 too) play it whole: 44 ms of lead-in and the last frame's tail. `Mp3Encoder.Encode` (a whole clip) writes the length and padding, so it is trimmed exactly.
- **Speech endpoint** (`/v1/audio/speech`, `response_format: mp3`, voice `cori`, "Please remind me to call the dentist tomorrow morning at nine.", RTX 5090): `audio/mpeg` in 7 chunks, the first at 150–167 ms at the client (the server's first audio at 125–129 ms), 32 KB for 3.9 s of speech; mpg123 reads it, and the recogniser transcribes it word for word.
- **Not done**: short blocks in the encoder (a sharp attack may pre-echo; speech at 64 kbit/s was not affected in the round trip), stereo encoding, a listening test, and MP3 in chat `input_audio` parts.

### Opus (in-house, no library), 2026-12-19

`src/Amql.Inference/Audio/Opus`: the range coder, SILK (`Silk*`), CELT (`Celt*`), the Opus packet layer (`OpusDecoder`), `OggOpusReader` and `OggOpusWriter`, ported from the RFC 6716 reference (its appendix holds the source) with the RFC 8251 fixes. Test vectors (not in the repo) in `D:\Models\Voice\opus-testvectors\rfc8251\opus_newvectors`; the RFC texts and the extracted reference in `D:\Models\Voice\opus-rfc`.

- **Decoder against the RFC 8251 vectors** (`OpusDecoderTests`, skipped when the folder is absent): all 12 decode with every packet's final range equal to the encoder's (25,000 packets: SILK NB/MB/WB, CELT at every bandwidth and frame size 2.5–20 ms, hybrid, 40/60 ms SILK, mono/stereo switches, redundancy frames, mode transitions), and all pass `opus_compare` (re-implemented from the RFC in `OpusCompare`) at 48 kHz: stereo against `testvectorNN.dec` with quality 99.2–100 %, mono against `testvectorNNm.dec` (phase inversion off) 96.2–99.8 %. SILK is bit-exact (vectors 02–04 match sample for sample); CELT is float and within 1 LSB.
- **Ogg Opus reading**: `AudioFile.Read` sniffs `OggS` + `OpusHead`, so `/v1/audio/transcriptions` and voice uploads take `.opus`/`.ogg`. Pre-skip, output gain, the end trim from the last granule, streams that start past zero, page CRCs and mapping families 0 and 1 (multistream with self-delimited packets) are handled; family 1 has no fixture of its own. Three libopus files made through libsndfile (`fixtures/opus`, 140 KB, `make_opus_fixtures.py`) match libsndfile's decode at 74.5 dB (speech, CELT) and 84–88 dB (stereo); the 16 kHz SILK one at 17.5 dB only because libsndfile decodes it at 16 kHz and ours goes through 48 kHz (the vectors show the SILK path itself bit-exact). Output is 48 kHz.
- **Packet loss**: concealment as in the reference (SILK PLC and CNG; CELT pitch then noise concealment), checked for robustness (a quarter of the packets dropped: no bursts, nothing non-finite), not against a reference.
- **Encoder**: CELT only, constant bitrate, 20 ms frames (2.5–10 ms also work), mono in the writer (the CELT encoder also does stereo); transient detection with short blocks, two-pass coarse energy, tf and spreading analysis, dynalloc and allocation trim as in the reference; no pitch pre-filter, no VBR, no SILK. Codec delay 120 samples at 48 kHz. The writer upsamples 8/12/16/24 kHz input to 48 kHz (Kaiser-windowed sinc, 46 samples of delay at 48 kHz for 24 kHz input; pre-skip 166), signals the bandwidth the input carries (24 kHz input is coded as super-wideband, 12 kHz), and sets pre-skip and the final granule so a file decodes to exactly the input's length, in time.
- **Encoder quality**: every frame decodes to the encoder's final range (our decoder). `real-cori-voice-reference.wav` (24 kHz, 20 s): 32 kbit/s (34.6 with Ogg) gives 15.7 dB SNR, 16.0 dB segmental; 64 kbit/s gives 23.3 / 23.4 dB. libopus (libsndfile 1.2.2) decodes the same files to the same SNR, the same length and lag 0. The recogniser gives the same transcript for the 32 kbit/s file as for the original (one comma differs). Encoding takes 0.2 s for 20 s on one core.
- **Speech endpoint** (`response_format: opus`, voice `cori`, "Please remind me to call the dentist tomorrow morning at nine.", RTX 5090): `audio/ogg` in 7 chunks, the first at 148 ms at the client, 17 KB for 3.9 s; libopus reads it and the recogniser transcribes it word for word. Speech models must speak at an Opus rate (8, 12, 16, 24 or 48 kHz).
- **Not done**: SILK and hybrid encoding (speech below ~24 kbit/s would want them), VBR, the pitch pre-filter, FEC/LBRR decoding (`lostFlag` 2 is ported but not exposed), Opus in chat `input_audio` parts and realtime sessions, and a listening test.

### Realtime (milestone 6), RTX 5090, 2026-12-19

`amql-server --model asr=<asr-0.6b> --model tts=<tts-0.6b> --model chat=<qwen3.5-0.8b container> --voice-store <voices> --gpu-memory 8 --no-prefix-reuse`, started at low CPU priority, `AMQL_GPU=on`; client in Python on the same machine. The question was made with `/v1/audio/speech` ("What is the capital of France? Answer in one short sentence.", 4.1 s, voice `libri-1272`) and sent as 24 kHz PCM.

| Check | Result |
|---|---|
| Transcription session, commit to `…transcription.completed` | 67–98 ms (3 runs), transcript word for word |
| Realtime session, commit to transcript | 64–75 ms |
| Commit to first `response.output_audio.delta` | 1,335–1,374 ms (3 runs); of which the chat model's first text 13–49 ms after the reply starts, first audio 1,267–1,298 ms after it |
| `/v1/audio/speech` alone, first audio for the same reply sentence | 1,194–1,244 ms: the speech model's own time to first audio is nearly all of the realtime latency |
| Reply heard back | "Paris is the capital of France." (the reply's audio transcribed by the ASR model, word for word) |
| `response.cancel` to `response.done` | 2 ms; no audio after it |
| `server_vad` on the question with silence around it | one turn (`audio_start_ms` 260, `audio_end_ms` 4,920), answered unasked |
| Barge-in (the question sent again in real time over the reply) | `speech_started` and `response.done` (`turn_detected`) together, 1.09 s into the second clip (its first second is too quiet for the threshold) |

The speech model made audio slower than real time in this run (2.0–5.0 s of audio in 5.7–15 s, the same through `/v1/audio/speech`), so a client playing it as it comes would hear gaps; the codec decoder runs on the CPU, at low priority here. After a cancel the speech model finishes its current frame and flushes its codec (about 1 s) while holding the device gate, which on CUDA is shared with the recogniser; the next turn's transcript waited for it once (2.4 s from commit to first audio instead of 1.3 s).


### On the DGX nodes (GB10), 2026-12-19

Deployed at 50ff710 on dgx-01 and dgx-02 (Simon's go-ahead): `asr-0.6b` and `tts-0.6b` loaded beside Qwen4-35B-A3B on each node, the cori voice (with the `en_GB-cori-medium` and `en_GB-cori-high` aliases) in each node's voice store (`/models/.voices`, since the model store is at the top of the drive).
- Speech in cori, "Please remind me to call the dentist tomorrow morning at nine." (wav): first byte 0.26 s (dgx-01) and 0.29 s (dgx-02), whole 4–5 s clip in 1.7 s and 2.0 s. The recogniser on the same node gives the sentence back word for word, in 0.16 s.
- Realtime session on dgx-01 with Qwen4 as the chat model, `asr-0.6b` and `tts-0.6b` with cori (client commits; the question "What is the capital of France, and what river runs through it?" spoken in cori at 24 kHz): heard in 0.17 s, first reply text 222 ms and first reply audio 533 ms from the reply's start, 0.71 s from the commit at the client (through an SSH tunnel). Reply: "The capital of France is Paris, and the Seine River runs through it." (5.0 s of audio; transcribed back word for word).
- Speed after 4c8484d (code heads on the device, the depth sequence reset in place, top-k by selection), deployed at 929000e: a 15.5–16.6 s weather paragraph in cori takes 4.8–5.3 s on either node (3.2x real time, about 25 ms a frame), against 6.1–7.0 s (about 33 ms a frame, 2.4x) at 50ff710; first audio 0.12–0.20 s either way. On the 5090, 10.4 s of speech: 2.31 s -> 1.70 s. What is left per frame is mostly the 14 one-row feeds of the depth decoder through the uncaptured prompt path (about 7.5 ms on the 5090); a captured row step is the next gain.

### Pace, speed and time per sentence (2026-12-19)

Measured on ten conversational sentences (5 to 21 words), voice cori, words per minute over the speech from first to last sound, and the same with pauses of 150 ms or more left out ("articulation"):

| | wpm | articulation wpm | Notes |
|---|---|---|---|
| `tts-0.6b`, cori clone, speed 1 | 186-190 | 198-204 | the recogniser reads every sentence back |
| Piper `en_GB-cori-medium` (length scale 1) | 244 | 263 | the recogniser misreads 4 of 10 ("Seoul's" for "sales") |
| real cori, 8 audiobook clips (different text) | 140 | 183 | 24% of the time is pauses |

So the clone speaks at about the real speaker's rate and about 24% slower than the Piper voice. `speed` (0.25 to 4) runs the samples through a pitch-keeping time-stretch (WSOLA, 30 ms frames); measured: 190 wpm at 1.0, 197 at 1.05, 211 at 1.1, 219 at 1.15, 224 at 1.2, 242 at 1.3, and the recogniser reads every word at each. **The reference clip barely sets the pace.** Cloning here is from a speaker embedding alone, so the reference's pace reaches the model only through that embedding. Her own reading runs from 116 to 189 wpm over 22 windows of 15 s from both audiobooks; clones from the three briskest windows (184-189 wpm), the slowest (116) and the current reference give 186-203 wpm on the ten sentences (two seeds each), with the same similarity to her real recordings (0.991-0.994, the speaker encoder's cosine against 8 clips). The briskest gains about 6%; the pace is the model's own. **Matching Piper:** speed 1.28 gives 246 wpm (articulation 258) against Piper's 244 (263), and the recogniser reads all 20 sentences back exactly. Samples, the same five sentences: `D:\Models\Voice\samples\cori-pace-piper.wav`, `cori-pace-old-speed-1.0.wav`, `cori-pace-new-speed-1.28.wav`.

A voice carries its own default (`voice.json` `speed`; `PATCH /amql/voices/{name}` with `{"speed": 1.15}`), used when a request or a realtime session names none (`session.audio.output.speed` is taken too).

Time per sentence, `/v1/audio/speech` wav at the client, RTX 5090, warm (before: 929000e; after: f95dd9c, with each frame's one-row feeds as a captured step):

| Sentence | before | after |
|---|---|---|
| 5 words (1.7-2.2 s of speech) | 0.33-0.39 s | 0.18-0.24 s |
| 10-11 words (3.4-4.2 s) | 0.54-0.58 s | 0.36-0.41 s |
| 20-21 words (5.8-7.8 s) | 1.08-1.19 s | 0.62-0.84 s |

First audio 40-70 ms after. Piper takes 42-112 ms for the same sentences on the CPU. The CLI: 10.7 s of speech in 0.96 s (11x real time), from 1.70 s.

**Beside a chat model.** On dgx-01 (at 929000e) the ten sentences took 13.3 s alone (3.4x real time), 14.0 s while Qwen4 decoded (3.3x), and 38.6 s while Qwen4 read 56K-token prompts (1.2x; 2.5-5 s a sentence). The speech model waited for the process-wide device gate, which the chat scheduler gives up between 4096-token prompt slices and took straight back. From 346ed1e speech and transcription wait as urgent: the scheduler stands aside while one waits, and for 5 s after reads prompts a chunk at a time. On the 5090 with Qwen3.5-4B reading 44K-token prompts: 4.2x before, 5.6x after (idle 5.2-6.1x in the same runs). While a sentence is said the chat model does not step (the gate is held for the sentence); not changed.

On a model with routed experts a chunk is 4096 rows on a large device, so the urgent reading above still read 4096 rows a turn on the nodes (dgx-01 at 85dbde8: 1.6-2.6 s before each sentence while Qwen4 read 56K-token prompts). From 5649297 an urgent turn reads at most 1024 rows; only while speech or a transcript waits and for 5 s after, full slices otherwise. Measured on the 5090 with Gemma 4 26B-A4B NVFP4 at `AMQL_PROMPT_CHUNK=4096`, a 49K-token prompt, speech sent back to back: first audio median 523 ms (p90 812, max 1589) before, 184 ms (p90 241, max 672) after; the prompt alone reads at 7,913 tok/s before and 7,838 after (the same); beside the speech 3,483 tok/s before and 1,463 after, while three times as many sentences were said in the same reads (154 against 46).
On dgx-01 at e4209dd, Qwen4 and a 63K-token prompt, speech back to back: first audio median 666 ms (p90 923, max 2,776; idle 87 ms), against 1.6-2.6 s before each sentence at 85dbde8 (from the server's log, not the same measure); the prompt alone reads at 1,515 tok/s (42 s) and beside the speech at 378 tok/s (130-231 s). The read beside speech at 85dbde8 was not measured on the node.
From 0167c64 speech goes first: while it waits, and for 5 s after, a turn is about 0.15 s of the prompt, its rows from the rate the last slice read at (256 at least). dgx-01, the same test: first audio median 304 ms, p90 331, max 515 (1024 rows: 666/923/2,776); the prompt alone 1,503 tok/s, beside back-to-back speech 160 tok/s (391-395 s for 63K tokens, against 130-231 s with 1024 rows). The 5090 (Gemma, 4096-row chunks, 49K tokens): 189/265/567 ms, beside speech 766 tok/s. Back-to-back speech is the worst case.
From 8271b15 the short turns last while speech or a transcript waits, while it holds the device, and 0.3 s after it gives it back (not 5 s after it took it). 5090: first audio median 187 ms, p90 203, max 221; beside back-to-back speech 1,711 tok/s; a 49K prompt with one three-sentence reply said during it 8.0 s against 5.9 alone. dgx-01 (63K tokens): first audio median 309 ms, p90 332, max 375; beside back-to-back speech 142 tok/s (the sentences follow each other within 0.3 s, so this is unchanged); one three-sentence reply (21 s of speech) during the read 51-54 s against 42-45 s alone. One read alone took 75 s, probably other traffic on the live node.

### Ariadne's other voices (2026-12-20)

Each is cloned from a genuine recording of the speaker named in the Piper voice's model card (rhasspy/piper-voices), registered under Ariadne's key with the Piper name as an alias, and given a default speed that matches Piper's pace on the ten-sentence set. Licence and attribution are kept with the voice (`attribution`, `license`, `source` in `voice.json`, from 268a2f1; until that is deployed, a `CREDIT.txt` beside the voice on the nodes). Similarity is the speaker encoder's mean cosine against held-out real clips of the speaker; "real" is held-out against held-out. WER is the recogniser's round trip over 20 sentences at the default speed (the misses are digits written as figures, "9:00" for "nine").

| Voice | Alias (as Ariadne sends it) | Recording | Licence, attribution | Speed | Pace: Piper / clone | Similarity: real / clone / Piper | WER |
|---|---|---|---|---|---|---|---|
| `jenny` | `en_GB-jenny_dioco-medium` | Jenny TTS dataset, repo sample clips 20-25 (the full archive's link is dead) | own licence: commercial use allowed; the voice must be called "Jenny", "Jenny (Dioco)" where practical | 1.03 | 210 / 209 wpm | 0.993 / 0.983 / 0.967 | 0.0% |
| `alba` | `en_GB-alba-medium` | Alba speech corpus (CSTR, Edinburgh), plain style | CC BY 4.0; her moral and personality rights are not licensed, no use derogatory to her | 1.09 | 227 / 226 | 0.988 / 0.985 / 0.973 | 0.8% |
| `northern-english` | `en_GB-northern_english_male-medium` | OpenSLR 83 northern English male, speaker nom_00610 | CC BY-SA 4.0 (adaptations shared on must carry it) | 1.27 | 258 / 259 | 0.988 / 0.987 / 0.979 | 0.4% |
| `joe-us` | `en_US-joe-medium` | OHF-Voice / Nabu Casa voice datasets, en_US joe (Chat) | CC0 (citation asked) | 1.21 | 238 / 238 | 0.978 / 0.978 / 0.978 | 0.0% |
| `thorsten` | `de_DE-thorsten-medium` | Thorsten-Voice dataset 2022.10 (Zenodo 7265581) | CC0 (Thorsten Müller) | 1.18 | 214 / 213 | 0.992 / 0.989 / 0.978 | 0.5% (Piper 0.0%) |
| `siwis` | `fr_FR-siwis-medium` | SIWIS French Speech Synthesis Database, part 1 | CC BY 4.0 (Honnet, Lazaridis, Garner, Yamagishi) | 1.10 | 207 / 207 | 0.990 / 0.989 / 0.978 | 1.4% (Piper 0.9%) |

Piper's northern English male is a single-speaker model trained on the OpenSLR 83 northern male set, which has 14 speakers; its voice is closest to nom_00610 (0.977, the 14 range 0.959-0.977), so that speaker is the reference: a real person near Piper's voice, not the same voice. French needs no `language` in the request: the ten French sentences come back right without one. Samples (Piper, real, clone): `D:\Models\Voice\samples\<voice>-piper.wav`, `-real.wav`, `-clone.wav`.

**Languages.** The speech model's talker knows ten languages (`codec_language_id`): Chinese, English, German, Italian, Portuguese, Spanish, Japanese, Korean, French, Russian; the recogniser names 30, Hindi among them. Asked for `language: "Hindi"` the speech model refuses with a 400 that names the languages it knows (a 500 until 2026-12-20). Without a language it still says Devanagari text: three sentences in Jenny's voice came back nearly right from the recogniser ("क्रुपिया" for "कृपया"), so Hindi is spoken but not supported, and how natural it sounds is not measured. No Hindi voice is registered: Piper's Hindi voices come from CC BY-NC-SA (pratham, priyamvada) or IIT Madras IndicTTS (rohan; its licence did not download) recordings, and AI4Bharat's CC BY 4.0 corpora (Rasa, IndicVoices-R) are gated behind accepting terms on Hugging Face. Mandarin and Japanese need no new infrastructure: five sentences each in Jenny's voice, no language named, came back with 0% (Mandarin) and 1.1% (Japanese, "大学" for "大阪") character error; a native voice for each needs a licensed native speaker's recording.

