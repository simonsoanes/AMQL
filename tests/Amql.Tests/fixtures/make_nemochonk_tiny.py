"""A tiny random model in the layout of Mistral's NemoChonk previews (params.json +
consolidated.safetensors), with reference logits.

There is no transformers class for this architecture, and the reference
implementation (the vLLM fork the model card names) runs on CUDA only. The
forward pass below is therefore written by hand from that source, in float64
NumPy, and is the reference the C# is held to. It is independent of the C# (no
shared code, different language and precision) but it is NOT the vendor's code
running: a misreading of the vendor source would be in both. What it pins is
that AMQL's import and operators compute exactly this arithmetic.

Run:  python -I make_nemochonk_tiny.py   (needs numpy only)
Writes nemochonk-tiny/{params.json, consolidated.safetensors, golden.json}.
"""
import json
import os
import struct

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nemochonk-tiny")
rng = np.random.default_rng(20261227)

H, VOCAB, STREAMS = 64, 96, 3
PATTERN = "M-M*EME*M-"          # blocks: M-, M, *E, ME, *, M-
N_HEADS, HEAD_DIM, KV_HEADS = 4, 16, 1
IX_HEADS, IX_DIM, IX_TOPK, IX_EPS = 2, 8, 6, 1e-6
G_HEADS, G_K, G_V, G_STEPS, G_CONV = 4, 8, 8, 3, 4
DENSE, CLAMP = 128, 16.0
EXPERTS, TOPK, ROUTE_SCALE, E_WIDTH, E_LATENT, SHARED = 8, 3, 3.16, 64, 32, 64
EPS, MAX_FORGET = 1e-5, 0.1
IDS = [3, 17, 42, 8, 91, 17, 5, 60, 33, 2, 77, 14, 42, 9, 58, 21]

params = {
    "dim": H, "n_layers": len(PATTERN), "head_dim": HEAD_DIM, "hidden_dim": DENSE, "n_heads": N_HEADS,
    "n_kv_heads": KV_HEADS, "rope_theta": 10000.0, "norm_eps": EPS, "vocab_size": VOCAB, "tied_embeddings": False,
    "max_position_embeddings": 4096, "nope": "nope", "ssmax_scaling": False, "lerope": False, "yarn": None,
    "hybrid_layer_pattern": PATTERN, "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": CLAMP, "unemb_logits_in_fp32": True,
    "dsa": {"topk": IX_TOPK, "n_heads": IX_HEADS, "head_dim": IX_DIM, "rope_head_dim": 0, "match_nope": True,
            "norm_eps": IX_EPS, "sharing": ",".join("full" if c == "*" else "off" for c in PATTERN),
            "fp8_indexer": True, "fp8_kv_cache": True},
    "moe": {"num_experts": EXPERTS, "num_experts_per_tok": TOPK, "routed_scale": ROUTE_SCALE,
            "expert_hidden_dim": E_WIDTH, "num_shared_experts": 1, "expert_latent_dim": E_LATENT,
            "expert_latent_rms_norm": True, "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": True, "router_bias_space": "score",
            "first_k_dense_replace": 0},
    "gdp": {"n_qk_heads": G_HEADS, "n_v_heads": G_HEADS, "qk_head_dim": G_K, "v_head_dim": G_V,
            "conv_kernel_size": G_CONV, "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": G_STEPS},
    "residual": {"wide_residual": {"num_residuals": STREAMS, "wide_embedding": False, "write_init_scale": 0.01,
                                   "retention": {"init": 0.999, "max_forget": MAX_FORGET}}},
    "quantization": {"qformat_weight": "fp8_e4m3", "qscheme_weight": "BLOCK", "block_size_out": 1, "block_size_in": 32,
                     "use_ue8m0_for_qscales": True},
    "converted": {"PackMxfp4RoutedExperts": True},
}

# ── tensors as the checkpoint stores them ────────────────────────────────────
stored = {}   # name -> (dtype, shape, bytes)
value = {}    # name -> float64 array the model computes with


def bf16(x):
    """float32 -> bfloat16 bits, round to nearest even; returns (uint16 bits, float32 values)."""
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)
    return r, (r.astype(np.uint32) << 16).view(np.float32)


def put(name, x, dtype="F32"):
    x = np.asarray(x, np.float32)
    if dtype == "BF16":
        bits, back = bf16(x)
        stored[name] = ("BF16", list(x.shape), bits.tobytes())
        value[name] = back.astype(np.float64).reshape(x.shape)
    else:
        stored[name] = ("F32", list(x.shape), x.tobytes())
        value[name] = x.astype(np.float64)


def e4m3_round(x):
    """Round to the FP8 E4M3 grid (nearest, ties to even), clamped to +-448."""
    x = np.clip(np.asarray(x, np.float64), -448.0, 448.0)
    a = np.abs(x)
    e = np.floor(np.log2(np.maximum(a, 1e-300)))
    e = np.maximum(e, -6.0)                     # below 2^-6 the grid is subnormal: step 2^-9
    step = 2.0 ** (e - 3.0)
    return np.sign(x) * np.rint(a / step) * step


def put_scaled(name, x):
    """A weight with block scales: BF16 values plus F32 power-of-two scales, one per 32 columns.
    The model computes with the weight rounded to E4M3 in units of its block scale."""
    assert name.endswith(".weight") and x.shape[1] % 32 == 0
    put(name, x, "BF16")
    w = value[name]
    blocks = w.reshape(w.shape[0], -1, 32)
    peak = np.abs(blocks).max(axis=2)
    scale = 2.0 ** np.ceil(np.log2(peak / 448.0))
    sname = name[: -len(".weight")] + ".qscale_weight"
    stored[sname] = ("F32", list(scale.shape), scale.astype(np.float32).tobytes())
    value[name] = (e4m3_round(blocks / scale[:, :, None]) * scale[:, :, None]).reshape(w.shape)


FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def put_mxfp4(name, rows, cols):
    """Packed MXFP4: two E2M1 codes to a byte (even element in the low nibble), an E8M0 exponent per 32."""
    codes = rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)
    exps = rng.integers(127 - 5, 127 - 2, size=(rows, cols // 32), dtype=np.uint8)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    stored[name] = ("U8", [rows, cols // 2], packed.tobytes())
    stored[name + "_scale"] = ("U8", [rows, cols // 32], exps.tobytes())
    mag = FP4[codes & 7] * np.where(codes & 8, -1.0, 1.0)
    value[name] = mag * np.repeat(2.0 ** (exps.astype(np.float64) - 127.0), 32, axis=1)


def w(*shape, std=0.25):
    return rng.normal(0.0, std, size=shape)


def norm_w(n):
    return 1.0 + rng.normal(0.0, 0.1, size=n)


def connection(prefix):
    put(prefix + ".reader.read_logit", rng.normal(0.0, 1.0, STREAMS), "BF16")
    put(prefix + ".writer.write_logit", rng.normal(-1.0, 1.0, STREAMS), "BF16")
    put(prefix + ".writer.discount.retention_logit", rng.normal(1.0, 1.5, STREAMS), "BF16")


blocks = []   # (mixer index, kind, ffn kind, tensor prefix of the ffn)
i = 0
while i < len(PATTERN):
    c = PATTERN[i]
    assert c in "M*"
    nxt = PATTERN[i + 1] if i + 1 < len(PATTERN) else ""
    ffn = nxt if nxt in "-E" else ""
    # megatron naming: a dense FFN is under its own sublayer index, experts under their mixer's.
    blocks.append((i, c, ffn, f"layers.{i + 1}" if ffn == "-" else f"layers.{i}"))
    i += 2 if ffn else 1

put("tok_embeddings.weight", w(VOCAB, H, std=0.5), "BF16")
put("output.weight", w(VOCAB, H, std=0.2), "BF16")
put("norm.weight", norm_w(H), "BF16")
put("wide_residual_readout.read_logit", rng.normal(0.0, 1.0, STREAMS), "BF16")
QD, KD, VD, OD = G_HEADS * G_K, G_HEADS * G_STEPS * G_K, G_HEADS * G_STEPS * G_V, G_HEADS * G_V
for (m, kind, ffn, fp) in blocks:
    p = f"layers.{m}"
    a = p + ".attention"
    put(p + ".attention_norm.weight", norm_w(H), "BF16")
    connection(p + ".attention_connection")
    if kind == "M":
        put(a + ".wq.weight", w(QD, H), "BF16")
        put(a + ".wk.weight", w(KD, H), "BF16")
        put(a + ".wv.weight", w(VD, H), "BF16")
        put(a + ".wo_gate.weight", w(OD, H), "BF16")
        put(a + ".wo.weight", w(H, OD), "BF16")
        put(a + ".w_decay.weight", w(G_HEADS, H), "BF16")
        put(a + ".w_beta.weight", w(G_HEADS * G_STEPS, H), "BF16")
        put(a + ".q_conv1d.weight", w(QD, G_CONV, std=0.5), "BF16")
        put(a + ".k_conv1d.weight", w(KD, G_CONV, std=0.5), "BF16")
        put(a + ".v_conv1d.weight", w(VD, G_CONV, std=0.5), "BF16")
        put(a + ".decay.A_log", rng.normal(-1.0, 0.5, G_HEADS), "BF16")
        put(a + ".decay.dt_bias", rng.normal(0.0, 0.5, G_HEADS), "BF16")
        put(a + ".o_norm.weight", norm_w(OD), "BF16")
    else:
        put_scaled(a + ".wq.weight", w(N_HEADS * HEAD_DIM, H))
        put_scaled(a + ".wk.weight", w(KV_HEADS * HEAD_DIM, H))
        put_scaled(a + ".wv.weight", w(KV_HEADS * HEAD_DIM, H))
        put_scaled(a + ".wo.weight", w(H, N_HEADS * HEAD_DIM))
        put_scaled(a + ".indexer.wq_b.weight", w(IX_HEADS * IX_DIM, H))
        put(a + ".indexer.wk.weight", w(IX_DIM, H), "BF16")
        put(a + ".indexer.weights_proj.weight", w(IX_HEADS, H), "BF16")
        put(a + ".indexer.k_norm.weight", norm_w(IX_DIM), "BF16")
        put(a + ".indexer.k_norm.bias", rng.normal(0.0, 0.1, IX_DIM), "BF16")
        put(a + ".indexer.q_input_norm.weight", norm_w(H), "BF16")
        put(a + ".indexer.q_input_norm.bias", rng.normal(0.0, 0.1, H), "BF16")
    if not ffn:
        continue
    put(fp + ".ffn_norm.weight", norm_w(H), "BF16")
    connection(fp + ".ffn_connection")
    if ffn == "-":
        put_scaled(fp + ".ffn.ffn.w1.weight", w(DENSE, H, std=0.2))
        put_scaled(fp + ".ffn.ffn.w2.weight", w(H, DENSE, std=0.2))
    else:
        put(fp + ".gate.weight", w(EXPERTS, H), "BF16")
        put(fp + ".router_biases", rng.normal(0.0, 0.2, EXPERTS))
        put(fp + ".routed_expert_down_proj.weight", w(E_LATENT, H), "BF16")
        put(fp + ".routed_expert_norm.weight", norm_w(E_LATENT), "BF16")
        put(fp + ".routed_expert_up_proj.weight", w(H, E_LATENT), "BF16")
        put_scaled(fp + ".shared_experts.w1.weight", w(SHARED, H, std=0.2))
        put_scaled(fp + ".shared_experts.w2.weight", w(H, SHARED, std=0.2))
        put(fp + ".shortcut_moe_pre_norm.weight", norm_w(H), "BF16")
        put(fp + ".shortcut_moe_reader.read_logit", rng.normal(0.0, 1.0, STREAMS), "BF16")
        for e in range(EXPERTS):
            put_mxfp4(f"{fp}.experts.{e}.w1.weight", E_WIDTH, E_LATENT)
            put_mxfp4(f"{fp}.experts.{e}.w2.weight", E_LATENT, E_WIDTH)

# ── the reference forward pass (float64) ─────────────────────────────────────
V = value


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sig(x)


def rms(x, weight, eps=EPS):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def layer_norm(x, weight, bias, eps):
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * weight + bias


def act(x):
    return np.maximum(CLAMP * np.tanh(x / CLAMP), 0.0) ** 2


def read(X, logit, norm_weight):
    return rms(np.einsum("s,tsh->th", sig(V[logit]), X), V[norm_weight])


def write(X, out, prefix):
    keep = 1.0 - MAX_FORGET * sig(-V[prefix + ".writer.discount.retention_logit"])
    gain = 2.0 * sig(V[prefix + ".writer.write_logit"])
    return X * keep[None, :, None] + out[:, None, :] * gain[None, :, None]


def delta_mixer(h, a):
    T = h.shape[0]
    proj = h @ np.concatenate([V[a + ".wq.weight"], V[a + ".wk.weight"], V[a + ".wv.weight"]]).T
    conv = np.concatenate([V[a + ".q_conv1d.weight"], V[a + ".k_conv1d.weight"], V[a + ".v_conv1d.weight"]])
    padded = np.concatenate([np.zeros((G_CONV - 1, proj.shape[1])), proj])
    mixed = np.zeros_like(proj)
    for t in range(T):
        mixed[t] = silu(np.einsum("jc,cj->c", padded[t:t + G_CONV], conv))   # causal: taps end at t
    q = mixed[:, :QD].reshape(T, G_HEADS, G_K)
    k = mixed[:, QD:QD + KD].reshape(T, G_HEADS, G_STEPS, G_K)
    v = mixed[:, QD + KD:].reshape(T, G_HEADS, G_STEPS, G_V)
    gate = h @ V[a + ".wo_gate.weight"].T
    x = h @ V[a + ".w_decay.weight"].T + V[a + ".decay.dt_bias"]
    g = -np.exp(V[a + ".decay.A_log"]) * np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))
    beta = sig(h @ V[a + ".w_beta.weight"].T).reshape(T, G_HEADS, G_STEPS)
    S = np.zeros((G_HEADS, G_V, G_K))
    o = np.zeros((T, G_HEADS, G_V))
    for t in range(T):
        for hd in range(G_HEADS):
            for j in range(G_STEPS):
                if j == 0:
                    S[hd] *= np.exp(g[t, hd])
                kn = k[t, hd, j] / np.sqrt(np.sum(k[t, hd, j] ** 2) + 1e-6)
                err = (v[t, hd, j] - S[hd] @ kn) * beta[t, hd, j]
                S[hd] += np.outer(err, kn)
            qn = q[t, hd] / np.sqrt(np.sum(q[t, hd] ** 2) + 1e-6) * G_K ** -0.5
            o[t, hd] = S[hd] @ qn
    y = o * silu(gate.reshape(T, G_HEADS, G_V))
    y = y / np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + EPS)
    return (y.reshape(T, OD) * V[a + ".o_norm.weight"]) @ V[a + ".wo.weight"].T


SELECTED = {}


def topk_attention(h, a, block):
    T = h.shape[0]
    q = (h @ V[a + ".wq.weight"].T).reshape(T, N_HEADS, HEAD_DIM)
    k = h @ V[a + ".wk.weight"].T
    v = h @ V[a + ".wv.weight"].T
    ix = a + ".indexer"
    qi = (layer_norm(h, V[ix + ".q_input_norm.weight"], V[ix + ".q_input_norm.bias"], IX_EPS) @ V[ix + ".wq_b.weight"].T)
    qi = qi.reshape(T, IX_HEADS, IX_DIM)
    ki = layer_norm(h @ V[ix + ".wk.weight"].T, V[ix + ".k_norm.weight"], V[ix + ".k_norm.bias"], IX_EPS)
    wts = h @ V[ix + ".weights_proj.weight"].T * IX_DIM ** -0.5 * IX_HEADS ** -0.5
    out = np.zeros((T, N_HEADS, HEAD_DIM))
    for t in range(T):
        keep = np.arange(t + 1)
        if t + 1 > IX_TOPK:
            score = np.einsum("h,hs->s", wts[t], np.maximum(qi[t] @ ki[:t + 1].T, 0.0))
            keep = np.sort(np.argsort(-score, kind="stable")[:IX_TOPK])
        SELECTED.setdefault(block, []).append(keep.tolist())
        for hd in range(N_HEADS):
            s = (k[keep] @ q[t, hd]) * HEAD_DIM ** -0.5
            p = np.exp(s - s.max())
            out[t, hd] = (p / p.sum()) @ v[keep]
    return out.reshape(T, N_HEADS * HEAD_DIM) @ V[a + ".wo.weight"].T


ROUTED = {}


def experts(hf, shortcut, fp, block):
    score = sig(shortcut @ V[fp + ".gate.weight"].T)
    z = shortcut @ V[fp + ".routed_expert_down_proj.weight"].T
    mixed = np.zeros((hf.shape[0], E_LATENT))
    for t in range(hf.shape[0]):
        chosen = np.argsort(-(score[t] + V[fp + ".router_biases"]), kind="stable")[:TOPK]
        ROUTED.setdefault(block, []).append(sorted(chosen.tolist()))
        weight = score[t, chosen] / score[t, chosen].sum() * ROUTE_SCALE
        for e, we in zip(chosen, weight):
            mixed[t] += we * (V[f"{fp}.experts.{e}.w2.weight"] @ act(V[f"{fp}.experts.{e}.w1.weight"] @ z[t]))
    routed = rms(mixed, V[fp + ".routed_expert_norm.weight"]) @ V[fp + ".routed_expert_up_proj.weight"].T
    return routed + act(hf @ V[fp + ".shared_experts.w1.weight"].T) @ V[fp + ".shared_experts.w2.weight"].T


def forward(ids):
    X = np.repeat(V["tok_embeddings.weight"][ids][:, None, :], STREAMS, axis=1)
    for b, (m, kind, ffn, fp) in enumerate(blocks):
        p = f"layers.{m}"
        # The experts' read is of the streams as the block receives them.
        shortcut = read(X, fp + ".shortcut_moe_reader.read_logit", fp + ".shortcut_moe_pre_norm.weight") if ffn == "E" else None
        h = read(X, p + ".attention_connection.reader.read_logit", p + ".attention_norm.weight")
        out = delta_mixer(h, p + ".attention") if kind == "M" else topk_attention(h, p + ".attention", b)
        X = write(X, out, p + ".attention_connection")
        if not ffn:
            continue
        hf = read(X, fp + ".ffn_connection.reader.read_logit", fp + ".ffn_norm.weight")
        if ffn == "-":
            out = act(hf @ V[fp + ".ffn.ffn.w1.weight"].T) @ V[fp + ".ffn.ffn.w2.weight"].T
        else:
            out = experts(hf, shortcut, fp, b)
        X = write(X, out, fp + ".ffn_connection")
    final = read(X, "wide_residual_readout.read_logit", "norm.weight")
    return final @ V["output.weight"].T


logits = forward(np.array(IDS))
assert np.isfinite(logits).all()
print("logit range", float(logits.min()), float(logits.max()), "mean |logit|", float(np.abs(logits).mean()))

# ── write ────────────────────────────────────────────────────────────────────
os.makedirs(OUT, exist_ok=True)
header, offset, payload = {}, 0, []
for name in sorted(stored):
    dtype, shape, data = stored[name]
    header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
    offset += len(data)
    payload.append(data)
head = json.dumps(header, separators=(",", ":")).encode()
head += b" " * (-len(head) % 8)
with open(os.path.join(OUT, "consolidated.safetensors"), "wb") as fh:
    fh.write(struct.pack("<Q", len(head)))
    fh.write(head)
    for data in payload:
        fh.write(data)
with open(os.path.join(OUT, "params.json"), "w", newline="\n") as fh:
    json.dump(params, fh, indent=2)
    fh.write("\n")
with open(os.path.join(OUT, "golden.json"), "w", newline="\n") as fh:
    json.dump({
        "ids": IDS,
        "logits": [[round(float(x), 6) for x in row] for row in logits],
        "selected_tokens": {str(b): rows for b, rows in SELECTED.items()},
        "routed_experts": {str(b): rows for b, rows in ROUTED.items()},
    }, fh)
    fh.write("\n")
print("wrote", OUT, "tensors", len(stored), "bytes", offset)
