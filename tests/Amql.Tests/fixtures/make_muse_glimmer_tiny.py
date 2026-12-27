"""A tiny random-weight model of the Muse Glimmer 1.5 architecture, with its logits.

Reference only: Transformers (5.24.1 or later, which has `muse_glimmer`) builds the
model and gives the logits AMQL's import and runtimes are tested against. Run with a
Python that has torch and transformers:

    python make_muse_glimmer_tiny.py

Writes muse-glimmer-tiny/{config.json, model.safetensors, golden.json}.
"""
import json
import os

import torch
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "muse-glimmer-tiny")
IDS = [1, 7, 42, 3, 99, 17, 5, 64, 23, 11, 2, 88, 31, 9, 120, 54]

text = dict(
    vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    max_position_embeddings=512, sliding_window=5,
    layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
    layer_rope_theta=[500000.0, 500000.0, 500000.0, 0],
    rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
    rms_norm_eps=1e-5, post_norm_eps=1e-8, qk_scale_factor=3.87,
    output_multiplier=0.35, final_logit_softcapping=20.0,
    hidden_activation="silu", tie_word_embeddings=False,
    bos_token_id=1, eos_token_id=2, pad_token_id=0,
)
vision = dict(
    hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
    patch_size=2, pos_emb_height=4, pos_emb_width=4, max_position_embeddings=16,
)
config = MuseGlimmerConfig(
    text_config=text, vision_config=vision, image_token_id=127, video_token_id=126,
    projector_hidden_size=40, out_hidden_size=48,
)
config._attn_implementation = "eager"
torch.manual_seed(1234)
model = MuseGlimmerForConditionalGeneration(config).eval().float()
with torch.no_grad():
    for name, p in model.named_parameters():
        p.copy_(0.2 * torch.randn_like(p))
        # A plain-weight norm (the final norm, the tower's LayerNorms) sits near one;
        # the layers' norms are (1 + w), so their random weights already do.
        if p.dim() == 1 and name.endswith(".weight") and "language_model.layers." not in name:
            p.add_(1.0)
    logits = model(input_ids=torch.tensor([IDS])).logits[0]

os.makedirs(OUT, exist_ok=True)
model.save_pretrained(OUT, safe_serialization=True)
with open(os.path.join(OUT, "golden.json"), "w") as f:
    json.dump({"ids": IDS, "logits": [[float(v) for v in row] for row in logits]}, f)
print("wrote", OUT, tuple(logits.shape), "max |logit|", float(logits.abs().max()))
