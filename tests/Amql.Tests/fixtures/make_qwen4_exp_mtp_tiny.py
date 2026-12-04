"""Builds tests/Amql.Tests/fixtures/arch-zoo/qwen4_exp-mtp-tiny: a tiny, randomly
initialised Qwen4 (transformers `qwen4_exp`) with a multi-stream MTP drafter in
the checkpoint's `mtp.*` layout, and the drafter's golden logits.

transformers loads the model but ignores `mtp.*`, so the drafter is assembled
here from transformers' own modules, wired as SGLang's `qwen4_exp_mtp.py` and
vLLM's `qwen4_exp/nvidia/mtp.py` do:
  e        = fc_embedding(norm_e(embed(token)))
  stream_i = fc_hidden(norm_h(H)_i) + e      (H: the model's four streams before
                                              its final mixer, normed over all 4h)
  then one full-attention decoder layer (indexer, experts, shared expert, its
  own gated residuals), then a gated residual without combine (the drafter's
  mixer) into the model's lm_head. The layer's output streams are the next
  draft's H.

Row p of the drafter pairs the model's streams at p with the token at p + 1, at
position p. The golden for a prefix of n tokens followed by token t: draft 1 is
the drafter's last row over (H_0, ids_1) .. (H_{n-1}, t); draft 2 appends
(its output streams, argmax of draft 1).

Regenerate with (needs torch and a transformers that has qwen4_exp):
    python make_qwen4_exp_mtp_tiny.py
"""
import copy, json, os, shutil
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM
from transformers.models.qwen4_exp import modeling_qwen4_exp as M

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "arch-zoo", "qwen4_exp-mtp-tiny")
IDS = [1, 7, 42, 3, 99, 17, 5, 64, 23, 11, 9, 88, 45, 6, 120, 33, 8, 77, 4, 19]
PREFIXES = [4, 9, 15]

cfg = AutoConfig.for_model(
    "qwen4_exp_text",
    vocab_size=128, hidden_size=64, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    max_position_embeddings=256, tie_word_embeddings=False,
    bos_token_id=1, eos_token_id=2, pad_token_id=0,
    layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [1, 1, 0], "mrope_interleaved": True},
    partial_rotary_factor=0.25,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=32,
    linear_conv_kernel_dim=4, output_gate_type="sigmoid",
    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
    norm_topk_prob=True,
    hc_count=4, hc_lowrank=16,
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=4, indexer_compress_ratio=2,
    ple_layer_ids=[], seed=1234,
    mtp_num_hidden_layers=1,
)
H, S = cfg.hidden_size, cfg.hc_count

torch.manual_seed(1234)
model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32, attn_implementation="eager").eval()

# The drafter: a one-layer text model whose layer and final mixer are the drafter's.
mcfg = copy.deepcopy(cfg)
mcfg.num_hidden_layers = 1
mcfg.layer_types = ["full_attention"]
mcfg.mtp_num_hidden_layers = 0
drafter = AutoModel.from_config(mcfg, torch_dtype=torch.float32, attn_implementation="eager").eval()
pre_e = M.Qwen4ExpTextRMSNorm(H, eps=cfg.rms_norm_eps)
pre_h = M.Qwen4ExpTextRMSNorm(S * H, eps=cfg.rms_norm_eps)
fc_e = torch.nn.Linear(H, H, bias=False)
fc_h = torch.nn.Linear(H, H, bias=False)

with torch.no_grad():
    for module in (model, drafter, pre_e, pre_h, fc_e, fc_h):
        for _, p in module.named_parameters():
            # Non-trivial weights everywhere, including the zero-initialised (1+w) norms.
            p.copy_(0.2 * torch.randn_like(p))

shutil.rmtree(OUT, ignore_errors=True)
model.save_pretrained(OUT, safe_serialization=True)
for junk in ("generation_config.json",):
    path = os.path.join(OUT, junk)
    if os.path.exists(path):
        os.remove(path)

# The checkpoint's mtp.* tensors beside the model's.
mtp = {
    "mtp.fc_embedding.weight": fc_e.weight,
    "mtp.fc_hidden.weight": fc_h.weight,
    "mtp.pre_fc_norm_embedding.weight": pre_e.weight,
    "mtp.pre_fc_norm_hidden.weight": pre_h.weight,
}
for name, t in drafter.state_dict().items():
    if name.startswith("layers.0.") or name.startswith("hyper_connection_mixer."):
        mtp["mtp." + name] = t
shard = os.path.join(OUT, "model.safetensors")
tensors = load_file(shard)
tensors.update({k: v.detach().contiguous().clone() for k, v in mtp.items()})
save_file(tensors, shard, metadata={"format": "pt"})

# The model's streams before its final mixer, for every position.
captured = {}
model.model.hyper_connection_mixer.register_forward_pre_hook(lambda m, args: captured.__setitem__("streams", args[0]))
with torch.no_grad():
    logits = model(torch.tensor([IDS])).logits[0].float()
streams = captured["streams"][0]   # [len(IDS), S*H]

# The drafter over its rows: the fused streams stand in for the repeated embeddings.
fused_in = {}
drafter.layers[0].register_forward_pre_hook(lambda m, args: (fused_in["x"],) + tuple(args[1:]))
drafter.hyper_connection_mixer.register_forward_pre_hook(lambda m, args: fused_in.__setitem__("out", args[0]))
embed = model.model.embed_tokens


def drafter_rows(hidden, tokens):
    """hidden [n, S*H], tokens [n]: the drafter's logits [n, vocab] and output streams [n, S*H]."""
    with torch.no_grad():
        e = fc_e(pre_e(embed(tokens)))
        x = fc_h(pre_h(hidden).view(-1, S, H)) + e.unsqueeze(1)
        fused_in["x"] = x.reshape(1, -1, S * H)
        n = hidden.shape[0]
        out = drafter(inputs_embeds=torch.zeros(1, n, H), use_cache=False).last_hidden_state[0]
        return model.lm_head(out).float(), fused_in["out"][0]


drafts = []
with torch.no_grad():
    for n in PREFIXES:
        ids = torch.tensor(IDS)
        hidden = streams[:n]
        tokens = ids[1:n + 1]   # ids_1 .. ids_{n-1}, then the token chosen after the prefix
        l1, out1 = drafter_rows(hidden, tokens)
        first = int(l1[-1].argmax())
        l2, _ = drafter_rows(torch.cat([hidden, out1[-1:]]), torch.cat([tokens, torch.tensor([first])]))
        top2 = torch.topk(l1[-1], 2).values
        drafts.append({
            "prefix": n, "token": IDS[n],
            "draft1": [round(v, 6) for v in l1[-1].tolist()],
            "draft2": [round(v, 6) for v in l2[-1].tolist()],
            "argmax1": first, "argmax2": int(l2[-1].argmax()),
            "margin1": round(float(top2[0] - top2[1]), 6),
        })

json.dump({"ids": IDS, "logits": [[round(v, 6) for v in row] for row in logits.tolist()], "drafts": drafts},
          open(os.path.join(OUT, "golden.json"), "w"))
print("wrote", OUT, "with", len(mtp), "mtp tensors; margins", [d["margin1"] for d in drafts])
