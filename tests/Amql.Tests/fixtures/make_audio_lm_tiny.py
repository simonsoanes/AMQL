"""Builds tests/Amql.Tests/fixtures/audio-lm-tiny: a tiny, randomly initialised
speech-recognition checkpoint (an audio encoder whose output takes the place of
placeholder tokens in a Qwen3 decoder's prompt), saved in the layout and config
shape the published Qwen3-ASR checkpoints use (thinker.audio_tower.*,
thinker.model.*, a thinker_config wrapping audio_config and text_config), plus
golden.json: what the reference implementation computes for one clip.

The clip is fixtures/log-mel/uneven.pcm16 (3.2 s, 322 heard frames: three
whole 100-frame chunks and one of 22). The attention window is set to 200
frames (26 encoder rows), so the clip's 42 rows fall in two windows.

Regenerate with (CPU torch and transformers >= 5.24; nothing else):
    python make_audio_lm_tiny.py
"""
import json, os
import numpy as np
import torch
from safetensors.torch import save_file
from transformers import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import Qwen3ASRFeatureExtractor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "audio-lm-tiny")
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(1219)

VOCAB, AUDIO, START, END = 400, 390, 391, 392
audio_config = dict(model_type="qwen3_asr_audio_encoder", d_model=32, encoder_attention_heads=2, encoder_ffn_dim=64,
                    encoder_layers=2, num_hidden_layers=2, num_mel_bins=128, downsample_hidden_size=8, output_dim=64,
                    max_source_positions=1500, n_window=50, n_window_infer=200, conv_chunksize=500,
                    activation_function="gelu", scale_embedding=False)
text_config = dict(model_type="qwen3", hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                   num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=VOCAB, rms_norm_eps=1e-6,
                   rope_theta=1000000, max_position_embeddings=4096, tie_word_embeddings=True, hidden_act="silu",
                   attention_bias=False,
                   rope_scaling={"interleaved": True, "mrope_interleaved": True, "mrope_section": [2, 3, 3],
                                 "rope_type": "default", "type": "default"})
hf_audio = {k: v for k, v in audio_config.items() if k not in ("max_source_positions", "num_hidden_layers", "conv_chunksize")}
hf_audio.update(model_type="qwen3_asr_encoder", max_position_embeddings=13)
config = Qwen3ASRConfig(audio_config=hf_audio, text_config=text_config, audio_token_id=AUDIO)
config._attn_implementation = "eager"
config.audio_config._attn_implementation = "eager"
config.text_config._attn_implementation = "eager"
model = Qwen3ASRForConditionalGeneration(config).eval()
with torch.no_grad():  # random init leaves norms at one and biases at zero; move them
    for name, p in model.named_parameters():
        if name.endswith("bias") or "norm" in name:
            p.add_(0.1 * torch.randn_like(p))
    for p in model.parameters():  # the goldens use the bf16 values the checkpoint stores
        p.copy_(p.to(torch.bfloat16).to(torch.float32))

# ── reference outputs ────────────────────────────────────────────────────
pcm = np.fromfile(os.path.join(HERE, "log-mel", "uneven.pcm16"), dtype="<i2").astype(np.float32) / 32768.0
fe = Qwen3ASRFeatureExtractor()
feats = fe(pcm, sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
features, mask = feats["input_features"], feats["attention_mask"]
valid = int(mask.sum())
keep = ((valid + 99) // 100) * 100
features, mask = features[:, :, :keep], mask[:, :keep]

captured = {}
tower = model.model.audio_tower
tower.layers[0].register_forward_pre_hook(lambda m, a: captured.__setitem__("layer_input", a[0].detach().clone()))
with torch.no_grad():
    audio = model.model.get_audio_features(features, mask, return_dict=True)
    encoded, projected = audio.last_hidden_state, audio.pooler_output
rows = projected.shape[0]

prompt = [5, 17, 3, START] + [AUDIO] * rows + [END, 9, 12]
ids = torch.tensor([prompt])
with torch.no_grad():
    logits = model(input_ids=ids, input_features=features, input_features_mask=mask).logits[0]
    generated = []
    seq = ids
    for _ in range(8):
        out = model(input_ids=seq, input_features=features, input_features_mask=mask).logits[0, -1]
        nxt = int(out.argmax())
        generated.append(nxt)
        seq = torch.cat([seq, torch.tensor([[nxt]])], dim=1)

# ── the checkpoint, in the published layout ─────────────────────────────
state = {}
for k, v in model.state_dict().items():
    if k.startswith("model.audio_tower."):
        k = "thinker.audio_tower." + k[len("model.audio_tower."):]
    elif k.startswith("model.multi_modal_projector.linear_1."):
        k = "thinker.audio_tower.proj1." + k.rsplit(".", 1)[1]
    elif k.startswith("model.multi_modal_projector.linear_2."):
        k = "thinker.audio_tower.proj2." + k.rsplit(".", 1)[1]
    elif k.startswith("model.language_model."):
        k = "thinker.model." + k[len("model.language_model."):]
    elif k.startswith("lm_head."):
        k = "thinker.lm_head." + k[len("lm_head."):]
    else:
        raise SystemExit("unplaced tensor " + k)
    if "positional_embedding" in k:
        continue  # a buffer, not stored in the published checkpoint
    state[k] = v.detach().to(torch.bfloat16).contiguous()
save_file(state, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})

json.dump({"architectures": ["Qwen3ASRForConditionalGeneration"], "model_type": "qwen3_asr",
           "thinker_config": {"model_type": "qwen3_asr", "architectures": ["Qwen3ASRForConditionalGeneration"],
                              "audio_config": audio_config, "text_config": text_config,
                              "audio_token_id": AUDIO, "audio_start_token_id": START, "audio_end_token_id": END,
                              "dtype": "bfloat16"}},
          open(os.path.join(OUT, "config.json"), "w"), indent=1)
json.dump({"chunk_length": 30, "dither": 0.0, "feature_extractor_type": "WhisperFeatureExtractor",
           "feature_size": 128, "hop_length": 160, "n_fft": 400, "n_samples": 480000, "nb_max_frames": 3000,
           "padding_side": "right", "padding_value": 0.0, "processor_class": "Qwen3ASRProcessor",
           "return_attention_mask": True}, open(os.path.join(OUT, "preprocessor_config.json"), "w"), indent=1)

r = lambda t: [round(float(x), 6) for x in t.reshape(-1)]
json.dump({"clip": "log-mel/uneven.pcm16", "valid_frames": valid, "frames": keep, "rows": rows,
           "layer_input": r(captured["layer_input"]), "encoded": r(encoded), "projected": r(projected),
           "ids": prompt, "logits": [r(row) for row in logits], "generated": generated},
          open(os.path.join(OUT, "golden.json"), "w"))
print("rows", rows, "generated", generated)
