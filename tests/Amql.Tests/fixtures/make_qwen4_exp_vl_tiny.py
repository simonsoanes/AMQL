"""Builds tests/Amql.Tests/fixtures/arch-zoo/qwen4_exp-vl-tiny: a tiny, randomly
initialised Qwen4 with its vision tower (transformers `qwen4_exp`), two pictures
and the golden logits transformers gives for a prompt holding both.

Sized so that what images add changes the answer:
  - multi-axis rotary positions: 8 rotary pairs over time, row and column
    (mrope_section [3, 3, 2], interleaved), and images that are not square, so
    a row and a column position differ and the text after each image counts on
    from the larger side, not from the rows the image took;
  - the image rows' ids: the n-gram embedding (layer 2) hashes the image token
    at every image row;
  - the gated residual's four streams, each starting from the image's rows;
  - the tower itself: patch linear, a learned 4 x 4 position grid resampled to
    each picture, axial rotary, the merger.
The indexer's budget covers the whole prompt (its selection over images is not
held to transformers here). The text geometry is qwen4_exp-gdn-tiny's, which
the device engine runs.

Regenerate with (needs torch, Pillow and a transformers that has qwen4_exp):
    python make_qwen4_exp_vl_tiny.py
"""
import json, os, shutil
import numpy as np
import torch
from PIL import Image
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "arch-zoo", "qwen4_exp-vl-tiny")
IMAGE, START, END = 125, 124, 126
# Text, image A, text, image B, text; each image a single mark the processor widens.
IDS = [1, 7, 42, START, IMAGE, END, 3, 99, 17, 5, START, IMAGE, END, 64, 23, 11, 2, 88, 45, 6]

text = dict(
    vocab_size=128, hidden_size=64, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    max_position_embeddings=256, tie_word_embeddings=False,
    bos_token_id=1, eos_token_id=2, pad_token_id=0,
    layer_types=["linear_attention", "linear_attention", "full_attention", "full_attention"],
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                     "mrope_section": [3, 3, 2], "mrope_interleaved": True},
    partial_rotary_factor=0.5,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
    linear_conv_kernel_dim=4, output_gate_type="sigmoid",
    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
    norm_topk_prob=True,
    hc_count=4, hc_lowrank=16,
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=64, indexer_compress_ratio=2,
    ple_layer_ids=[2], ple_embed_dim=32, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2,
    ngram_vocab_size_base=50, make_ngram_vocab_size_divisible_by=16, split_ngram_parts=4, seed=1234,
    mtp_num_hidden_layers=0,
)
vision = dict(
    depth=2, hidden_size=32, num_heads=2, intermediate_size=64, hidden_act="gelu_pytorch_tanh",
    patch_size=16, temporal_patch_size=2, spatial_merge_size=2, in_channels=3,
    num_position_embeddings=16, out_hidden_size=64, deepstack_visual_indexes=[],
    rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
)
cfg = Qwen4ExpConfig(text_config=text, vision_config=vision, image_token_id=IMAGE, video_token_id=127,
                     vision_start_token_id=START, vision_end_token_id=END, tie_word_embeddings=False)

torch.manual_seed(1234)
model = Qwen4ExpForConditionalGeneration(cfg).float().eval()
model.config._attn_implementation = "eager"
with torch.no_grad():
    for name, p in model.named_parameters():
        p.copy_(0.2 * torch.randn_like(p))

shutil.rmtree(OUT, ignore_errors=True)
model.save_pretrained(OUT, safe_serialization=True)

# 96 x 64 (a 6 x 4 patch grid, 3 x 2 tokens) and 64 x 128 (4 x 8, 2 x 4 tokens).
rng = np.random.default_rng(7)
pictures = []
for i, (w, h) in enumerate([(96, 64), (64, 128)]):
    a = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    img = Image.fromarray(a)
    img.save(os.path.join(OUT, f"picture{i}.png"))
    pictures.append(img)
pre = {"size": {"shortest_edge": 1024, "longest_edge": 1048576}, "patch_size": 16, "temporal_patch_size": 2,
       "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
       "image_processor_type": "Qwen2VLImageProcessor"}
json.dump(pre, open(os.path.join(OUT, "preprocessor_config.json"), "w"), indent=1)
proc = Qwen2VLImageProcessorPil(size=pre["size"], patch_size=16, temporal_patch_size=2, merge_size=2,
                                image_mean=pre["image_mean"], image_std=pre["image_std"])
px = proc(images=pictures, return_tensors="pt")
grid = px["image_grid_thw"]
tokens = [int(g[1] * g[2]) // 4 for g in grid]

ids, k = [], 0
for t in IDS:
    if t == IMAGE:
        ids += [IMAGE] * tokens[k]
        k += 1
    else:
        ids.append(t)
input_ids = torch.tensor([ids])
with torch.no_grad():
    out = model(input_ids=input_ids, pixel_values=px["pixel_values"].float(), image_grid_thw=grid,
                mm_token_type_ids=(input_ids == IMAGE).int())
    logits = out.logits[0].float()
    positions, delta = model.model.get_rope_index(input_ids, (input_ids == IMAGE).int(), image_grid_thw=grid)
json.dump({"ids": ids, "grid_thw": grid.tolist(), "image_tokens": tokens,
           "positions": positions[:, 0].tolist(), "delta": int(delta[0, 0]),
           "logits": [[round(v, 6) for v in row] for row in logits.tolist()]},
          open(os.path.join(OUT, "golden.json"), "w"))
for junk in ("generation_config.json",):
    path = os.path.join(OUT, junk)
    if os.path.exists(path):
        os.remove(path)
print("wrote", OUT, "grid", grid.tolist(), "tokens", tokens, "delta", int(delta[0, 0]))
