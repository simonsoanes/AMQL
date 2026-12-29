"""Builds tests/Amql.Tests/fixtures/loop-adapter-tiny: a six-layer Qwen4 of the
qwen4_exp-gdn-tiny geometry (4 residual streams), a loop adapter's checkpoint over its layers
2 to 4 in the published layout (looped-qwen4-exp-v1: a safetensors file and a
JSON), and golden logits of every row at 1, 2, 3 and 5 passes.

The model is transformers' own; the loop is written here from the published
mathematics (docs/loop-adapters.md), as layers run again without a cache. The
adapter's per-pass gates past the trained slots are random like the rest, so a
runtime that does not clamp to them differs.

Regenerate with (needs torch and a transformers that has qwen4_exp):
    python make_loop_adapter_tiny.py
"""
import hashlib, json, os, shutil
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "loop-adapter-tiny")
IDS = [1, 7, 42, 3, 99, 17, 5, 64, 23, 11, 2, 88, 45, 6, 120, 33, 8, 77, 2, 19]
START, END, MIXERS, STREAMS, HIDDEN, RANK = 2, 5, [3, 4], 4, 64, 8
MAX_PASSES, TRAINED, EPS = 8, 3, 1e-6
W = STREAMS * HIDDEN

cfg = AutoConfig.for_model(
    "qwen4_exp_text",
    vocab_size=128, hidden_size=HIDDEN, num_hidden_layers=6,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    max_position_embeddings=256, tie_word_embeddings=False,
    bos_token_id=1, eos_token_id=2, pad_token_id=0,
    layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"],
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [1, 1, 0], "mrope_interleaved": True},
    partial_rotary_factor=0.25,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
    linear_conv_kernel_dim=4, output_gate_type="sigmoid",
    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
    norm_topk_prob=True,
    hc_count=STREAMS, hc_lowrank=16,
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4, indexer_compress_ratio=2,
    ple_layer_ids=[1], ple_embed_dim=32, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2,
    ngram_vocab_size_base=50, make_ngram_vocab_size_divisible_by=16, split_ngram_parts=4, seed=1234,
    mtp_num_hidden_layers=0,
)
torch.manual_seed(1234)
model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32, attn_implementation="eager").eval()
with torch.no_grad():
    for p in model.parameters():
        p.copy_(0.2 * torch.randn_like(p))
shutil.rmtree(OUT, ignore_errors=True)
model.save_pretrained(os.path.join(OUT, "model"), safe_serialization=True)
junk = os.path.join(OUT, "model", "generation_config.json")
if os.path.exists(junk):
    os.remove(junk)

# ── the adapter ──
g = torch.Generator().manual_seed(77)
def r(scale, *shape):
    return scale * torch.randn(*shape, generator=g)
E = MAX_PASSES - 1
t = {}
def gates(base, by_pass, by_rem):
    t[base] = r(0.5, STREAMS, HIDDEN)
    t[by_pass] = r(0.3, E, STREAMS, HIDDEN)
    t[by_rem] = r(0.3, E, STREAMS, HIDDEN)
t["workspace_entry.entry_a"] = r(0.05, RANK, 2 * W)
t["workspace_entry.entry_b"] = r(0.3, W, RANK)
t["workspace_entry.norm_a.weight"] = r(0.2, STREAMS, HIDDEN)
t["workspace_entry.norm_s.weight"] = r(0.2, STREAMS, HIDDEN)
gates("workspace_entry.g_state_base", "workspace_entry.g_state_pass", "workspace_entry.g_state_rem")
gates("workspace_entry.g_mix_base", "workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem")
for l in MIXERS:
    k = f"cross_pass_mixers.{l}."
    t[k + "mix_a"] = r(0.05, RANK, W)
    t[k + "mix_b"] = r(0.3, W, RANK)
    t[k + "norm.weight"] = r(0.2, STREAMS, HIDDEN)
    gates(k + "gamma", k + "gamma_pass", k + "gamma_rem")
    gates(k + "delta_kappa", k + "dkappa_pass", k + "dkappa_rem")
path = os.path.join(OUT, "ckpt.safetensors")
save_file(t, path, metadata={"format": "looped-qwen4-exp-v1"})
json.dump({"format": "looped-qwen4-exp-v1", "version": 1, "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
           "loop_config": {"core_start": START, "core_end": END, "num_passes": 3, "max_passes": MAX_PASSES,
                           "max_trained_passes": TRAINED, "hc_count": STREAMS, "hidden_size": HIDDEN, "entry_rank": RANK,
                           "mixer_rank": RANK, "mixer_layers": MIXERS, "lora_rank": 0, "coda_lora_rank": 0, "gate_lora_rank": 0,
                           "coda_gate_lora_rank": 0, "per_pass_conditioning": True, "s_hat_mode": "rms_match",
                           "mixer_source": "core_exit", "loop_cd_omega": 0.0, "delta_rms_match": True}},
          open(os.path.join(OUT, "ckpt.json"), "w"), indent=2)

# ── the loop ──
def rms(x):
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + EPS)
def match(x, ref):
    return x * (rms(ref) / rms(x))
def norm(x, w):
    return x / rms(x) * (1 + w)
def streams(x):
    return x.reshape(*x.shape[:-1], STREAMS, HIDDEN)
def low_rank(x, down, up):
    return streams(x @ down.T @ up.T)
def gate(base, by_pass, by_rem, p, total):
    cap = max(0, min(E - 1, TRAINED - 2))
    a, b = min(max(p - 1, 0), cap), min(max(total - 1 - p, 0), cap)
    return torch.tanh(t[base] + t[by_pass][a] + t[by_rem][b])
def entry(anchor, prev, p, total):
    k = "workspace_entry."
    a, ns, na = streams(anchor), norm(streams(prev), t[k + "norm_s.weight"]), norm(streams(anchor), t[k + "norm_a.weight"])
    delta = low_rank(torch.cat([ns.flatten(-2), na.flatten(-2)], -1), t[k + "entry_a"], t[k + "entry_b"])
    gs = gate(k + "g_state_base", k + "g_state_pass", k + "g_state_rem", p, total)
    gm = gate(k + "g_mix_base", k + "g_mix_pass", k + "g_mix_rem", p, total)
    return (a + gs * (match(ns, a) - a) + gm * match(delta, a)).flatten(-2)
def mix(x, prev, l, p, total):
    k = f"cross_pass_mixers.{l}."
    delta = low_rank(norm(streams(prev), t[k + "norm.weight"]).flatten(-2), t[k + "mix_a"], t[k + "mix_b"])
    gain = gate(k + "gamma", k + "gamma_pass", k + "gamma_rem", p, total)
    scale = gate(k + "delta_kappa", k + "dkappa_pass", k + "dkappa_rem", p, total)
    xs = streams(x)
    return (xs + scale * xs + gain * match(delta, xs)).flatten(-2)

class Core(nn.Module):
    """The looped layers as one."""
    def __init__(self, layers, total):
        super().__init__()
        self.layers, self.total = nn.ModuleList(layers), total
    def forward(self, x, **kw):
        anchor = x
        for l in self.layers:
            x = l(x, **kw)
        for p in range(1, self.total):
            prev = x
            x = entry(anchor, prev, p, self.total)
            for i, l in enumerate(self.layers):
                if START + i in MIXERS:
                    x = mix(x, prev, START + i, p, self.total)
                x = l(x, **kw)
        return x

ids = torch.tensor([IDS])
golden = {"ids": IDS, "logits": {}}
with torch.no_grad():
    plain = model(ids, use_cache=False).logits[0].float()
    text = model.model
    layers = list(text.layers)
    for total in (1, 2, 3, 5):
        text.layers = nn.ModuleList(layers[:START] + [Core(layers[START:END], total)] + layers[END:])
        logits = model(ids, use_cache=False).logits[0].float()
        assert total > 1 or torch.equal(logits, plain)
        golden["logits"][str(total)] = [[round(v, 6) for v in row] for row in logits.tolist()]
        print(total, "passes: furthest from the model alone", (logits - plain).abs().max().item())
json.dump(golden, open(os.path.join(OUT, "golden.json"), "w"))
print("wrote", OUT)
