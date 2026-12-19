"""Builds tests/Amql.Tests/fixtures/omni-talker-tiny: a tiny, randomly initialised omni model with
its talker (a thinker with an audio encoder; a talker that speaks the thinker's words, with a
depth module for each frame's other codes; a codec decoder), saved in the published layout and
config shape (thinker.*, talker.*, code2wav.*; a root config wrapping thinker_config,
talker_config and code2wav_config), plus golden.json: what the reference computes.

The golden follows the reference generate (Qwen3OmniMoeForConditionalGeneration.generate):
- the thinker reads a prompt with a system turn and a user turn holding text and a clip
  (fixtures/log-mel/uneven.pcm16), and says 6 tokens greedily;
- the talker's prompt is built as the reference builds it (the user turn's text rows through
  text_projection, its audio rows as the thinker's hidden state after layer accept_hidden_layer
  through hidden_projection, then the reply's 9 rows: role header, codec control ids with a
  speaker's row, bos), and its trailing text rows;
- then, teacher-forced on 5 frames of random codes, the talker's code-0 logits after the prompt and
  after each frame, and the depth module's logits for codes 1.. of each frame.

Regenerate with (CPU torch and transformers >= 5.24; nothing else):
    python make_omni_talker_tiny.py
"""
import json, os
import numpy as np
import torch
from safetensors.torch import save_file
from transformers import WhisperFeatureExtractor
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeConfig
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeForConditionalGeneration

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "omni-talker-tiny")
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(1222)

VOCAB = 400
IM_START, IM_END, USER, ASSISTANT, SYSTEM = 300, 301, 302, 303, 304
TTS_PAD, TTS_BOS, TTS_EOS = 305, 306, 307
AUDIO, AUDIO_START, AUDIO_END, IMAGE, VIDEO = 390, 391, 392, 393, 394
NEWLINE = 10
CODES, GROUPS = 32, 4
TALKER_VOCAB = 64
PAD, BOS, EOS, NOTHINK, THINK_BOS, THINK_EOS = 40, 41, 42, 43, 44, 45
SPEAKERS = {"anna": 50, "ben": 51}
ACCEPT = 1

audio_config = dict(model_type="qwen3_omni_moe_audio_encoder", d_model=32, encoder_attention_heads=2, encoder_ffn_dim=64,
                    encoder_layers=2, num_hidden_layers=2, num_mel_bins=128, downsample_hidden_size=8, output_dim=64,
                    max_source_positions=1500, n_window=50, n_window_infer=200, conv_chunksize=500,
                    activation_function="gelu", scale_embedding=False)
rope = {"interleaved": True, "mrope_interleaved": True, "mrope_section": [2, 3, 3], "rope_type": "default", "type": "default"}
text_config = dict(model_type="qwen3_omni_moe_text", hidden_size=64, intermediate_size=96, moe_intermediate_size=24,
                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=VOCAB,
                   num_experts=6, num_experts_per_tok=2, norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[],
                   shared_expert_intermediate_size=0, rms_norm_eps=1e-6, rope_theta=1000000, max_position_embeddings=4096,
                   tie_word_embeddings=False, hidden_act="silu", attention_bias=False, use_qk_norm=True, rope_scaling=rope)
thinker_config = dict(model_type="qwen3_omni_moe_thinker", audio_config=audio_config, text_config=text_config,
                      audio_token_id=AUDIO, audio_start_token_id=AUDIO_START, image_token_id=IMAGE, video_token_id=VIDEO,
                      user_token_id=USER, position_id_per_seconds=13, vision_start_token_id=395)
talker_text = dict(hidden_size=32, intermediate_size=48, moe_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4,
                   num_key_value_heads=2, head_dim=8, vocab_size=TALKER_VOCAB, num_experts=6, num_experts_per_tok=2,
                   norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[], shared_expert_intermediate_size=24,
                   rms_norm_eps=1e-6, rope_theta=1000000, max_position_embeddings=4096, hidden_act="silu",
                   attention_bias=False, rope_scaling=rope, sliding_window=None, use_sliding_window=False)
code_predictor = dict(hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=8, vocab_size=CODES, num_code_groups=GROUPS, rms_norm_eps=1e-6, rope_theta=1000000,
                      max_position_embeddings=4096, hidden_act="silu", attention_bias=False, use_sliding_window=False,
                      max_window_layers=2, layer_types=["full_attention", "full_attention"])
talker_config = dict(model_type="qwen3_omni_moe_talker", text_config=talker_text, code_predictor_config=code_predictor,
                     thinker_hidden_size=64, num_code_groups=GROUPS, accept_hidden_layer=ACCEPT,
                     codec_pad_id=PAD, codec_bos_id=BOS, codec_eos_token_id=EOS, codec_nothink_id=NOTHINK,
                     codec_think_bos_id=THINK_BOS, codec_think_eos_id=THINK_EOS, speaker_id=SPEAKERS,
                     audio_token_id=AUDIO, image_token_id=IMAGE, video_token_id=VIDEO, audio_start_token_id=AUDIO_START,
                     audio_end_token_id=AUDIO_END, vision_start_token_id=395, position_id_per_seconds=13,
                     seconds_per_chunk=2, spatial_merge_size=2)
code2wav_config = dict(codebook_size=CODES, num_quantizers=GROUPS, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                       num_attention_heads=2, num_key_value_heads=2, sliding_window=5, rope_theta=10000, rms_norm_eps=1e-5,
                       hidden_act="silu", attention_bias=False, attention_dropout=0.0, layer_scale_initial_scale=0.01,
                       max_position_embeddings=8000, decoder_dim=32, upsample_rates=[2, 3], upsampling_ratios=[2, 2])
root = dict(thinker_config=thinker_config, talker_config=talker_config, code2wav_config=code2wav_config,
            enable_audio_output=True, im_start_token_id=IM_START, im_end_token_id=IM_END, user_token_id=USER,
            assistant_token_id=ASSISTANT, system_token_id=SYSTEM, tts_pad_token_id=TTS_PAD, tts_bos_token_id=TTS_BOS,
            tts_eos_token_id=TTS_EOS)
config = Qwen3OmniMoeConfig(**root)
for c in (config, config.thinker_config, config.thinker_config.audio_config, config.thinker_config.text_config,
          config.talker_config, config.talker_config.text_config, config.talker_config.code_predictor_config, config.code2wav_config):
    c._attn_implementation = "eager"
model = Qwen3OmniMoeForConditionalGeneration(config).eval()
with torch.no_grad():  # random init leaves norms at one and biases at zero; move them, and spread the routers
    for name, p in model.named_parameters():
        if name.endswith("bias") or "norm" in name or "scale" in name or name.endswith("gamma"):
            p.add_(0.1 * torch.randn_like(p))
        if ".experts." in name or name.endswith("mlp.gate.weight") or "shared_expert" in name:
            p.normal_(0, 0.2)
    for p in model.parameters():  # the goldens use the bf16 values the checkpoint stores
        p.copy_(p.to(torch.bfloat16).to(torch.float32))

# ── the thinker: prompt with a clip, 6 tokens greedily ───────────────────
pcm = np.fromfile(os.path.join(HERE, "log-mel", "uneven.pcm16"), dtype="<i2").astype(np.float32) / 32768.0
fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, n_fft=400)
feats = fe(pcm, sampling_rate=16000, return_attention_mask=True, return_tensors="pt", padding="longest", truncation=False)
features, mask = feats["input_features"], feats["attention_mask"]
with torch.no_grad():
    rows = model.thinker.get_audio_features(features, feature_attention_mask=mask, return_dict=True).last_hidden_state.shape[0]
template = [IM_START, SYSTEM, NEWLINE, 20, 21, 22, IM_END, NEWLINE,
            IM_START, USER, NEWLINE, 30, 31, AUDIO_START, AUDIO, AUDIO_END, 32, IM_END, NEWLINE,
            IM_START, ASSISTANT, NEWLINE]
prompt = []
for t in template:
    prompt.extend([AUDIO] * rows if t == AUDIO else [t])
ids = torch.tensor([prompt])
with torch.no_grad():
    out = model.thinker.generate(input_ids=ids, input_features=features, feature_attention_mask=mask, max_new_tokens=6,
                                 do_sample=False, eos_token_id=IM_END, output_hidden_states=True, return_dict_in_generate=True)
sequences = out.sequences
generated = sequences[0, len(prompt):].tolist()
thinker_embed = torch.cat([h[0] for h in out.hidden_states], dim=1)
thinker_hidden = torch.cat([h[ACCEPT] for h in out.hidden_states], dim=1)

# ── the talker's prompt, as the reference builds it ──────────────────────
multimodal = (sequences == AUDIO) | (sequences == IMAGE) | (sequences == VIDEO)
n = len(prompt)
positions = torch.arange(n).unsqueeze(0)
starts = torch.where(ids == IM_START, positions, positions.new_full((), -1))
previous = torch.cummax(starts, dim=-1).values.clamp_min(0)
roles = ids.gather(1, (previous + 1).clamp_max(n - 1))
user_mask = roles == USER
with torch.no_grad():
    full_user = model._get_talker_user_parts(0, n, multimodal, thinker_hidden, thinker_embed)
    user_rows = full_user[user_mask].unsqueeze(0)
    special = torch.tensor([[TTS_BOS, TTS_EOS, TTS_PAD]])
    tts_bos, tts_eos, tts_pad = model.talker.text_projection(model.thinker.get_input_embeddings()(special)).chunk(3, dim=1)
    assistant_start = n - 3
    speaker = SPEAKERS["ben"]
    assistant_rows, _, trailing = model._get_talker_assistant_parts(assistant_start, sequences.shape[-1], speaker,
                                                                    thinker_embed, tts_pad, tts_bos, tts_eos)
    talker_prompt = torch.cat((user_rows, assistant_rows), dim=1)

# ── teacher-forced: the talker and the depth module on 5 frames of random codes ──
frames = 5
codes = torch.randint(0, CODES, (frames, GROUPS))
talker, predictor = model.talker, model.talker.code_predictor
main_logits, depth_logits = [], []
with torch.no_grad():
    seq = talker_prompt
    for f in range(frames + 1):
        o = talker.model(inputs_embeds=seq, position_ids=torch.arange(seq.shape[1]).view(1, 1, -1).expand(3, 1, -1))
        hidden = o.last_hidden_state[:, -1:]
        main_logits.append(talker.codec_head(hidden)[0, 0])
        if f == frames:
            break
        frame = codes[f]
        rows_in = [hidden, talker.get_input_embeddings()(frame[:1].view(1, 1))]
        for k in range(1, GROUPS - 1):
            rows_in.append(predictor.get_input_embeddings()[k - 1](frame[k:k + 1].view(1, 1)))
        p = predictor.model(inputs_embeds=torch.cat(rows_in, dim=1)).last_hidden_state
        for k in range(GROUPS - 1):
            depth_logits.append(predictor.lm_head[k](p[0, k + 1]))
        row = talker.get_input_embeddings()(frame[:1].view(1, 1))
        for k in range(1, GROUPS):
            row = row + predictor.get_input_embeddings()[k - 1](frame[k:k + 1].view(1, 1))
        row = row + (trailing[:, f:f + 1] if f < trailing.shape[1] else tts_pad)
        seq = torch.cat((seq, row), dim=1)

# ── the checkpoint, in the published layout ─────────────────────────────
state = {}
for k, v in model.state_dict().items():
    if "positional_embedding" in k or k.startswith("thinker.model.visual.") or k.endswith("code_offset"):
        continue
    v = v.detach().to(torch.bfloat16)
    if k.startswith("thinker.model.audio_tower."):
        k = "thinker.audio_tower." + k[len("thinker.model.audio_tower."):]
    elif k.startswith("thinker.model.language_model."):
        k = "thinker.model." + k[len("thinker.model.language_model."):]
    if k.endswith("mlp.experts.gate_up_proj"):
        stem, inter = k[: -len("gate_up_proj")], v.shape[1] // 2
        for e in range(v.shape[0]):
            state[f"{stem}{e}.gate_proj.weight"] = v[e, :inter].contiguous()
            state[f"{stem}{e}.up_proj.weight"] = v[e, inter:].contiguous()
        continue
    if k.endswith("mlp.experts.down_proj"):
        stem = k[: -len("down_proj")]
        for e in range(v.shape[0]):
            state[f"{stem}{e}.down_proj.weight"] = v[e].contiguous()
        continue
    state[k] = v.contiguous()
save_file(state, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})

written = dict(root, architectures=["Qwen3OmniMoeForConditionalGeneration"], model_type="qwen3_omni_moe")
written["thinker_config"] = dict(thinker_config, audio_end_token_id=AUDIO_END, dtype="bfloat16")
written["code2wav_config"] = dict(code2wav_config, model_type="")
written["talker_config"] = dict(talker_config, code_predictor_config=dict(code_predictor, model_type="qwen3_omni_moe_talker_code_predictor"))
json.dump(written, open(os.path.join(OUT, "config.json"), "w"), indent=1)
json.dump({"dither": 0.0, "feature_extractor_type": "WhisperFeatureExtractor", "feature_size": 128, "hop_length": 160,
           "n_fft": 400, "padding_side": "right", "padding_value": 0.0, "return_attention_mask": True,
           "sampling_rate": 16000}, open(os.path.join(OUT, "preprocessor_config.json"), "w"), indent=1)
r = lambda t: [round(float(x), 6) for x in t.reshape(-1)]
json.dump({"clip": "log-mel/uneven.pcm16", "rows": rows, "template": template, "ids": prompt, "generated": generated,
           "speaker": "ben", "user_rows": int(user_rows.shape[1]), "talker_prompt": r(talker_prompt[0]),
           "trailing": r(trailing[0]), "trailing_rows": int(trailing.shape[1]),
           "hidden_layer": r(thinker_hidden[0, :n][multimodal[0, :n]]),
           "codes": [int(c) for c in codes.reshape(-1)], "main_logits": [r(x) for x in main_logits],
           "depth_logits": [r(x) for x in depth_logits]},
          open(os.path.join(OUT, "golden.json"), "w"))
print("rows", rows, "prompt", len(prompt), "generated", generated, "talker prompt", talker_prompt.shape[1],
      "trailing", trailing.shape[1], "tensors", len(state))
