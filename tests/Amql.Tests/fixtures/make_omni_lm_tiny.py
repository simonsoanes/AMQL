"""Builds tests/Amql.Tests/fixtures/omni-lm-tiny: a tiny, randomly initialised
omni thinker (an audio encoder whose output takes the place of placeholder
tokens in a mixture-of-experts decoder's prompt), saved in the layout and config
shape the published Qwen3-Omni checkpoints use (thinker.audio_tower.*,
thinker.model.*, thinker.lm_head, a root config wrapping thinker_config, which
wraps audio_config and text_config), plus golden.json: what the reference
implementation computes for one clip.

The clip is fixtures/log-mel/uneven.pcm16 (3.2 s). The attention window is set
to 200 frames (26 encoder rows), so the clip's 42 rows fall in two windows.

Regenerate with (CPU torch and transformers >= 5.24; nothing else):
    python make_omni_lm_tiny.py
"""
import json, os
import numpy as np
import torch
from safetensors.torch import save_file
from transformers import Qwen3OmniMoeThinkerConfig, Qwen3OmniMoeThinkerForConditionalGeneration
from transformers import WhisperFeatureExtractor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "omni-lm-tiny")
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(1220)

VOCAB, AUDIO, START, END = 400, 390, 391, 392
audio_config = dict(model_type="qwen3_omni_moe_audio_encoder", d_model=32, encoder_attention_heads=2, encoder_ffn_dim=64,
                    encoder_layers=2, num_hidden_layers=2, num_mel_bins=128, downsample_hidden_size=8, output_dim=64,
                    max_source_positions=1500, n_window=50, n_window_infer=200, conv_chunksize=500,
                    activation_function="gelu", scale_embedding=False)
text_config = dict(model_type="qwen3_omni_moe_text", hidden_size=64, intermediate_size=96, moe_intermediate_size=24,
                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=VOCAB,
                   num_experts=6, num_experts_per_tok=2, norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[],
                   shared_expert_intermediate_size=0, rms_norm_eps=1e-6, rope_theta=1000000, max_position_embeddings=4096,
                   tie_word_embeddings=False, hidden_act="silu", attention_bias=False, use_qk_norm=True,
                   rope_scaling={"interleaved": True, "mrope_interleaved": True, "mrope_section": [2, 3, 3],
                                 "rope_type": "default", "type": "default"})
config = Qwen3OmniMoeThinkerConfig(audio_config=audio_config, text_config=text_config, audio_token_id=AUDIO,
                                   audio_start_token_id=START)
config._attn_implementation = "eager"
config.audio_config._attn_implementation = "eager"
config.text_config._attn_implementation = "eager"
model = Qwen3OmniMoeThinkerForConditionalGeneration(config).eval()
with torch.no_grad():  # random init leaves norms at one and biases at zero; move them
    for name, p in model.named_parameters():
        if name.endswith("bias") or "norm" in name:
            p.add_(0.1 * torch.randn_like(p))
        if "experts" in name or "gate" in name:
            p.normal_(0, 0.2)  # spread the router so different rows choose different experts
    for p in model.parameters():  # the goldens use the bf16 values the checkpoint stores
        p.copy_(p.to(torch.bfloat16).to(torch.float32))

# ── reference outputs ────────────────────────────────────────────────────
pcm = np.fromfile(os.path.join(HERE, "log-mel", "uneven.pcm16"), dtype="<i2").astype(np.float32) / 32768.0
fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, n_fft=400)
feats = fe(pcm, sampling_rate=16000, return_attention_mask=True, return_tensors="pt", padding="longest", truncation=False)
features, mask = feats["input_features"], feats["attention_mask"]
valid = int(mask.sum())

with torch.no_grad():
    audio = model.get_audio_features(features, feature_attention_mask=mask, return_dict=True)
    projected = audio.last_hidden_state if audio.pooler_output is None else audio.pooler_output
rows = projected.shape[0]

prompt = [5, 17, 3, START] + [AUDIO] * rows + [END, 9, 12]
ids = torch.tensor([prompt])
with torch.no_grad():
    logits = model(input_ids=ids, input_features=features, feature_attention_mask=mask).logits[0]
    generated = []
    seq = ids
    for _ in range(8):
        out = model(input_ids=seq, input_features=features, feature_attention_mask=mask).logits[0, -1]
        nxt = int(out.argmax())
        generated.append(nxt)
        seq = torch.cat([seq, torch.tensor([[nxt]])], dim=1)

# ── the checkpoint, in the published layout ─────────────────────────────
# transformers keeps the experts fused (gate_up_proj [E, 2I, H], down_proj
# [E, H, I]) under model.language_model; the published checkpoint stores one
# gate/up/down per expert under thinker.model and the tower at thinker.audio_tower.
state = {}
for k, v in model.state_dict().items():
    if "positional_embedding" in k or k.startswith("model.visual."):
        continue  # a buffer, and the vision tower this fixture leaves out
    v = v.detach().to(torch.bfloat16)
    if k.startswith("model.audio_tower."):
        k = "thinker.audio_tower." + k[len("model.audio_tower."):]
    elif k.startswith("model.language_model."):
        k = "thinker.model." + k[len("model.language_model."):]
    elif k.startswith("lm_head."):
        k = "thinker." + k
    else:
        raise SystemExit("unplaced tensor " + k)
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

json.dump({"architectures": ["Qwen3OmniMoeForConditionalGeneration"], "model_type": "qwen3_omni_moe",
           "enable_audio_output": False,
           "thinker_config": {"model_type": "qwen3_omni_moe_thinker", "audio_config": audio_config,
                              "text_config": text_config, "audio_token_id": AUDIO, "audio_start_token_id": START,
                              "audio_end_token_id": END, "dtype": "bfloat16"}},
          open(os.path.join(OUT, "config.json"), "w"), indent=1)
json.dump({"dither": 0.0, "feature_extractor_type": "WhisperFeatureExtractor", "feature_size": 128, "hop_length": 160,
           "n_fft": 400, "padding_side": "right", "padding_value": 0.0, "return_attention_mask": True,
           "sampling_rate": 16000}, open(os.path.join(OUT, "preprocessor_config.json"), "w"), indent=1)

r = lambda t: [round(float(x), 6) for x in t.reshape(-1)]
json.dump({"clip": "log-mel/uneven.pcm16", "valid_frames": valid, "rows": rows, "projected": r(projected),
           "ids": prompt, "logits": [r(row) for row in logits], "generated": generated,
           "state_names": sorted(state)[:5]},
          open(os.path.join(OUT, "golden.json"), "w"))
print("rows", rows, "generated", generated, "tensors", len(state))
print(sorted(set(__import__("re").sub(r"\.\d+\.", ".N.", k) for k in state)))
