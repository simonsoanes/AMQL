"""Builds tests/Amql.Tests/fixtures/arch-zoo/qwen4_exp-gdn-tiny: the same tiny
Qwen4 as make_qwen4_exp_tiny.py, at a Gated DeltaNet geometry the device
engine's kernels run (key heads 64 wide, value heads 64 wide; the tiny fixture's
16-wide heads are the managed path's alone). Everything Qwen4 adds is still
exercised: the gated residual, QSA, PLE with an eos inside the sequence, the
sigmoid GDN gate, routed experts and a gated shared expert.

Regenerate with (needs torch and a transformers that has qwen4_exp):
    python make_qwen4_exp_gdn_tiny.py
"""
import json, os, shutil
import torch
from transformers import AutoConfig, AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "arch-zoo", "qwen4_exp-gdn-tiny")
IDS = [1, 7, 42, 3, 99, 17, 5, 64, 23, 11, 2, 88, 45, 6, 120, 33, 8, 77, 2, 19]

cfg = AutoConfig.for_model(
    "qwen4_exp_text",
    vocab_size=128, hidden_size=64, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    max_position_embeddings=256, tie_word_embeddings=False,
    bos_token_id=1, eos_token_id=2, pad_token_id=0,
    layer_types=["linear_attention", "linear_attention", "full_attention", "full_attention"],
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [1, 1, 0], "mrope_interleaved": True},
    partial_rotary_factor=0.25,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
    linear_conv_kernel_dim=4, output_gate_type="sigmoid",
    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
    norm_topk_prob=True,
    hc_count=4, hc_lowrank=16,
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4, indexer_compress_ratio=2,
    ple_layer_ids=[2], ple_embed_dim=32, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2,
    ngram_vocab_size_base=50, make_ngram_vocab_size_divisible_by=16, split_ngram_parts=4, seed=1234,
    mtp_num_hidden_layers=0,
)

torch.manual_seed(1234)
model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32, attn_implementation="eager").eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        p.copy_(0.2 * torch.randn_like(p))

shutil.rmtree(OUT, ignore_errors=True)
model.save_pretrained(OUT, safe_serialization=True)
with torch.no_grad():
    logits = model(torch.tensor([IDS])).logits[0].float()
json.dump({"ids": IDS, "logits": [[round(v, 6) for v in row] for row in logits.tolist()]},
          open(os.path.join(OUT, "golden.json"), "w"))
for junk in ("generation_config.json",):
    path = os.path.join(OUT, junk)
    if os.path.exists(path):
        os.remove(path)
print("wrote", OUT, "layer types", model.config.layer_types)
