"""Builds tests/Amql.Tests/fixtures/deepseek-v41-tiny: a tiny, random model in the
checkpoint layout of deepseek-ai/DeepSeek-V4.1-Flash-1214 (tensor names, dtypes,
scale companions and packing as read from that repository's index and safetensors
headers), with the logits the released code gives for it.

  config.json        the released config's keys, tiny values
  tokenizer.json     a small byte-level BPE (the n-gram tables hash token
                     classes made from the tokenizer)
  model.safetensors  BF16 / F32 plain tensors, F8_E4M3 weights with F8_E8M0
                     scales per 32x32 block, routed experts as I8 (two E2M1
                     elements a byte) with an F8_E8M0 scale per 32 of a row,
                     the n-gram tables F8_E4M3 with a scale per 32 of a row
  golden.json        ids, every position's logits, the token classes, the hash
                     multipliers and primes, the hashed rows, the memory entries
                     each selecting layer chose and the experts each layer routed

How the golden is made. The released inference/model.py and inference/engram.py
(MIT) are RUN, on the CPU, from a copy of that repository given on the command
line. What is not theirs:

  * inference/kernel.py needs tilelang and a CUDA device. Its six kernels
    (act_quant, fp4_act_quant, fp8_gemm, fp4_gemm, sparse_attn,
    hc_split_sinkhorn) are replaced by the plain torch functions below, each
    transcribed from the kernel of the same name. Casts to FP8 and FP4 round to
    nearest, ties to the even code, as CUDA's own conversions do (cuda_fp8.h,
    cuda_fp4.h: cudaRoundNearest).
  * everything runs in float32. The released code runs activations in BF16; the
    parameters it declares BF16 are widened, which changes no value. A second
    run in BF16 is made only to print how far that moves the logits.
  * image_processor and vision are empty stand-ins: no image is given.
  * torch.nn.functional.embedding has no CPU kernel for 8-bit floats: the n-gram
    table's rows are picked as bytes.
  * convert.py is not run: this loads one shard under the names it would write
    (wo_a widened, the experts' bytes viewed as packed E2M1).

torch.topk leaves the choice between equal scores open. The run stops if a score
tie straddles any top-k boundary, so the golden depends on no such choice.

Every weight is random. Regenerate with (needs numpy, torch, sympy, tokenizers):
    python make_deepseek_v41_tiny.py <copy of the released repository>
"""
import json, math, os, struct, sys, types
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "deepseek-v41-tiny")
f32 = np.float32

# ── the tiny configuration (keys as released) ──────────────────────────────
TEXT = dict(
    model_type="deepseek_v41_text", hidden_size=64, moe_intermediate_size=64, num_hidden_layers=6,
    num_attention_heads=4, num_key_value_heads=1, head_dim=32, qk_rope_head_dim=8, q_lora_rank=32,
    o_lora_rank=32, o_groups=2, hidden_act="silu", swiglu_limit=1.5, rms_norm_eps=1e-20,
    tie_word_embeddings=False, max_position_embeddings=4096, rope_theta=10000,
    rope_scaling=dict(rope_type="yarn", factor=4, beta_fast=32, beta_slow=1, original_max_position_embeddings=16),
    n_routed_experts=8, n_shared_experts=1, num_experts_per_tok=2, scoring_func="sqrtsoftplus",
    topk_method="noaux_tc", norm_topk_prob=True, routed_scaling_factor=1.5, sliding_window=4,
    compress_ratios=[0, 2, 2, 1, 1, 1, 0], compress_rope_theta=160000,
    kv_source_layer_ids=[1, 3], index_source_layer_ids=[1, 3, 5],
    index_n_heads=8, index_head_dim=32, index_topk=3,
    candidate_source_layer_id=3, candidate_topk_blocks=2, candidate_block_size=2,
    hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
    engram_layer_ids=[1, 4], engram_max_ngram_size=3, engram_vocab_size=50, engram_n_heads=2,
    engram_head_dim=32, engram_pad_token_id=2,
    num_nextn_predict_layers=1, dspark_block_size=2, dspark_noise_token_id=3, dspark_target_layer_ids=[5],
    dspark_markov_rank=8, dspark_n_routed_experts=2, dspark_num_experts_per_tok=1,
)
C = TEXT
H, I, L = C["hidden_size"], C["moe_intermediate_size"], C["num_hidden_layers"]
HEADS, D, RD = C["num_attention_heads"], C["head_dim"], C["qk_rope_head_dim"]
QR, OR, G = C["q_lora_rank"], C["o_lora_rank"], C["o_groups"]
S, E, TOPK, WIN = C["hc_mult"], C["n_routed_experts"], C["num_experts_per_tok"], C["sliding_window"]
RATIO = C["compress_ratios"]
KV_SRC, IDX_SRC = C["kv_source_layer_ids"], C["index_source_layer_ids"]
HI, DK = C["index_n_heads"], C["index_head_dim"]
NG_LAYERS, NG_HEADS, NG_DIM = C["engram_layer_ids"], C["engram_n_heads"], C["engram_head_dim"]
NG_COLS = (C["engram_max_ngram_size"] - 1) * NG_HEADS

rng = np.random.default_rng(20261227)

# ── codecs ─────────────────────────────────────────────────────────────────
def _e4m3_table():
    t = np.zeros(256, dtype=np.float64)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        v = m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        if e == 15 and m == 7:
            v = float("nan")
        t[b] = -v if b & 0x80 else v
    return t
E4M3 = _e4m3_table()
E4M3_POS = E4M3[:127]            # codes 0..126, ascending
FP4_POS = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float64)

def e4m3_encode(x):
    """Nearest E4M3 code, ties to even, saturating at 448."""
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), 448.0)
    hi = np.clip(np.searchsorted(E4M3_POS, a, side="left"), 0, 126)
    lo = np.clip(hi - 1, 0, 126)
    dlo, dhi = a - E4M3_POS[lo], E4M3_POS[hi] - a
    code = np.where(dhi < dlo, hi, np.where(dhi > dlo, lo, np.where(hi % 2 == 0, hi, lo)))
    return (code | np.where(np.signbit(x), 0x80, 0)).astype(np.uint8)

def fp4_encode(x):
    """Nearest E2M1 code, ties to even."""
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), 6.0)
    hi = np.clip(np.searchsorted(FP4_POS, a, side="left"), 0, 7)
    lo = np.clip(hi - 1, 0, 7)
    dlo, dhi = a - FP4_POS[lo], FP4_POS[hi] - a
    code = np.where(dhi < dlo, hi, np.where(dhi > dlo, lo, np.where(hi % 2 == 0, hi, lo)))
    return (code | np.where(np.signbit(x), 8, 0)).astype(np.uint8)

def pow2_ceil(v):
    """2^ceil(log2 v) for float32 v > 0, from the bits as the released kernel takes it."""
    bits = np.asarray(v, dtype=f32).view(np.uint32).astype(np.int64)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0)
    return np.ldexp(1.0, e).astype(f32)

def bf16(x):
    """float32 rounded to BF16 (nearest even), as bytes."""
    u = np.asarray(x, dtype=f32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()

# ── tensors: the stored bytes ───────────────────────────────────────────────
TENSORS = {}   # name -> (dtype, shape, bytes)

def put_bf16(name, x):
    TENSORS[name] = ("BF16", list(x.shape), bf16(x))

def put_f32(name, x):
    x = np.asarray(x, dtype=f32)
    TENSORS[name] = ("F32", list(x.shape), x.tobytes())

def put_fp8(name, x):
    """E4M3 weight with one power-of-two scale per 32x32 block (name.replace('weight','scale'))."""
    o, i = x.shape
    bo, bi = (o + 31) // 32, (i + 31) // 32
    scale = np.zeros((bo, bi), dtype=f32)
    for a in range(bo):
        for c in range(bi):
            blk = x[a * 32:(a + 1) * 32, c * 32:(c + 1) * 32]
            scale[a, c] = pow2_ceil(max(float(np.abs(blk).max()), 1e-12) / 448.0)
    full = np.repeat(np.repeat(scale, 32, 0), 32, 1)[:o, :i]
    codes = e4m3_encode(x / full)
    sbytes = (np.log2(scale).round().astype(np.int64) + 127).astype(np.uint8)
    TENSORS[name] = ("F8_E4M3", [o, i], codes.tobytes())
    TENSORS[name[:-len("weight")] + "scale"] = ("F8_E8M0", [bo, bi], sbytes.tobytes())

def put_fp8_rows(name, x):
    """E4M3 table with one power-of-two scale per 32 of a row (the n-gram tables)."""
    o, i = x.shape
    b = x.reshape(o, i // 32, 32)
    scale = pow2_ceil(np.maximum(np.abs(b).max(-1), 1e-12) / 448.0)
    codes = e4m3_encode(b / scale[..., None]).reshape(o, i)
    TENSORS[name] = ("F8_E4M3", [o, i], codes.tobytes())
    TENSORS[name[:-len("weight")] + "scale"] = ("F8_E8M0", [o, i // 32],
                                                (np.log2(scale).round().astype(np.int64) + 127).astype(np.uint8).tobytes())

def put_fp4(name, x):
    """E2M1 weight, two elements a byte (low nibble first), stored I8 [out, in/2], scale per 32 of a row."""
    o, i = x.shape
    b = x.reshape(o, i // 32, 32)
    scale = pow2_ceil(np.maximum(np.abs(b).max(-1), 1e-12) / 6.0)
    codes = fp4_encode(b / scale[..., None]).reshape(o, i)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    TENSORS[name] = ("I8", [o, i // 2], packed.tobytes())
    TENSORS[name[:-len("weight")] + "scale"] = ("F8_E8M0", [o, i // 32],
                                                (np.log2(scale).round().astype(np.int64) + 127).astype(np.uint8).tobytes())

def rand(o, i, gain=1.0):
    return (rng.standard_normal((o, i)) * gain / math.sqrt(i)).astype(f32)

def ones_ish(n):
    return (1.0 + 0.2 * rng.standard_normal(n)).astype(f32)

# ── the tokenizer and the token classes ────────────────────────────────────
def build_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, AddedToken
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    corpus = ["The the THE Then then", " The  the\tTHE", "caf\u00e9 CAF\u00c9 cafe Cafe", "na\u00efve naive NAIVE",
              "\ufb01ne fine FINE", "one two three one two three", " a  b\n\nc ", "\u00c5ngstr\u00f6m angstrom",
              "x1 x2 X1 X2 ten TEN Ten"] * 4
    trainer = trainers.BpeTrainer(vocab_size=256 + 3 + 60, special_tokens=["<bos>", "<eos>", "<pad>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(corpus, trainer)
    tok.add_special_tokens([AddedToken("<image>", special=True)])
    return tok

# ── weights ────────────────────────────────────────────────────────────────
def build(vocab, table_rows):
    put_bf16("embed.weight", rng.standard_normal((vocab, H)).astype(f32) * 0.7)
    put_bf16("head.weight", rand(vocab, H, 2.0))
    put_bf16("norm.weight", ones_ish(H))
    mix = (2 + S) * S
    for l in range(L):
        p = f"layers.{l}."
        put_f32(p + "attn.attn_sink", rng.standard_normal(HEADS) * 0.5)
        put_bf16(p + "attn.q_norm.weight", ones_ish(QR))
        put_bf16(p + "attn.kv_norm.weight", ones_ish(D))
        put_fp8(p + "attn.wq_a.weight", rand(QR, H, 1.5))
        put_fp8(p + "attn.wq_b.weight", rand(HEADS * D, QR, 2.0))
        put_fp8(p + "attn.wkv.weight", rand(D, H, 1.5))
        put_fp8(p + "attn.wo_a.weight", rand(G * OR, HEADS * D // G, 1.5))
        put_fp8(p + "attn.wo_b.weight", rand(H, G * OR, 1.5))
        put_bf16(p + "attn_norm.weight", ones_ish(H))
        put_bf16(p + "ffn_norm.weight", ones_ish(H))
        for site in ("attn", "ffn"):
            put_f32(p + f"hc_{site}_fn", rand(mix, S * H, 3.0))
            put_f32(p + f"hc_{site}_base", rng.standard_normal(mix) * 0.5)
            put_f32(p + f"hc_{site}_scale", 1.0 + 0.3 * rng.standard_normal(3))
        put_bf16(p + "ffn.gate.weight", rand(E, H, 2.0))
        put_f32(p + "ffn.gate.bias", rng.standard_normal(E) * 0.3)
        put_f32(p + "ffn.gate.bias_vl", rng.standard_normal(E) * 0.3)
        for e in range(E):
            put_fp4(p + f"ffn.experts.{e}.w1.weight", rand(I, H, 3.0))
            put_fp4(p + f"ffn.experts.{e}.w3.weight", rand(I, H, 3.0))
            put_fp4(p + f"ffn.experts.{e}.w2.weight", rand(H, I, 1.5))
        put_fp8(p + "ffn.shared_experts.w1.weight", rand(I, H, 3.0))
        put_fp8(p + "ffn.shared_experts.w3.weight", rand(I, H, 3.0))
        put_fp8(p + "ffn.shared_experts.w2.weight", rand(H, I, 1.5))
        if l in KV_SRC:
            put_bf16(p + "attn.compressor.norm.weight", ones_ish(D))
            put_bf16(p + "attn.compressor.wkv.weight", rand(D, H, 1.5))
            if RATIO[l] > 1:
                put_bf16(p + "attn.compressor.wgate.weight", rand(D, H, 3.0))
            put_bf16(p + "attn.indexer.k_norm.weight", ones_ish(DK))
            put_bf16(p + "attn.indexer.wk.weight", rand(DK, D, 1.5))
        if l in IDX_SRC:
            put_bf16(p + "attn.indexer.weights_proj.weight", rand(HI, H, 2.0))
            put_fp8(p + "attn.indexer.wq_b.weight", rand(HI * DK, QR, 2.0))
        if l in NG_LAYERS:
            rows = table_rows[NG_LAYERS.index(l)]
            put_fp8_rows(p + "engram.embed.weight", rng.standard_normal((rows, NG_DIM)).astype(f32))
            put_bf16(p + "engram.q_weight", ones_ish((S, H)))
            put_bf16(p + "engram.k_weight", ones_ish((S, H)))
            put_fp8(p + "engram.wkv.weight", rand(H * (S + 1), NG_COLS * NG_DIM, 2.0))
    # Tensors of the parts this fixture's reference does not run (the image tower, the draft
    # blocks): a few names so the import's handling of them is exercised.
    put_bf16("vision.norm.weight", ones_ish(16))
    put_bf16("image_newline", rng.standard_normal(H).astype(f32))
    put_bf16("mtp.0.main_norm.weight", ones_ish(H))

# ── the released code, with its kernels in plain torch ─────────────────────
FP8_VALUES = torch.tensor(E4M3, dtype=torch.float32)
FP4_VALUES = torch.tensor(np.concatenate([FP4_POS, -FP4_POS]), dtype=torch.float32)

def to_fp8(x):
    return torch.from_numpy(e4m3_encode(x.float().numpy()))

def to_fp4(x):
    return torch.from_numpy(fp4_encode(x.float().numpy()))

def fast_round_scale(amax, inverse):
    return torch.from_numpy(pow2_ceil((amax * f32(inverse)).numpy()))

def e8m0(s):
    return (torch.log2(s).round().int() + 127).to(torch.uint8).view(torch.float8_e8m0fnu)

def e8m0_value(s):
    return torch.exp2(s.view(torch.uint8).float() - 127)

def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    assert scale_fmt is not None and x.size(-1) % block_size == 0
    b = x.float().unflatten(-1, (-1, block_size))
    s = fast_round_scale(b.abs().amax(-1).clamp_min(1e-4), 1 / 448.0)
    code = to_fp8((b / s.unsqueeze(-1)).clamp(-448, 448))
    if inplace:
        x.copy_((FP8_VALUES[code.long()] * s.unsqueeze(-1)).flatten(-2))
        return x
    return code.flatten(-2).view(torch.float8_e4m3fn), e8m0(s)

def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    assert inplace and x.size(-1) % block_size == 0
    b = x.float().unflatten(-1, (-1, block_size))
    amax = b.abs().amax(-1)
    if scale_dtype == torch.float8_e4m3fn:
        s = FP8_VALUES[to_fp8(amax.clamp_min(6 * 2.0 ** -9) / 6.0).long()]
    else:
        s = fast_round_scale(amax.clamp_min(6 * 2.0 ** -126), 1 / 6.0)
    code = to_fp4((b / s.unsqueeze(-1)).clamp(-6, 6))
    x.copy_((FP4_VALUES[code.long()] * s.unsqueeze(-1)).flatten(-2))
    return x

def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    rows, cols = b.shape
    x = FP8_VALUES[a.view(torch.uint8).long()] * e8m0_value(a_s).repeat_interleave(block_size, -1)
    scale = e8m0_value(b_s).repeat_interleave(block_size, 0)[:rows].repeat_interleave(block_size, 1)
    w = FP8_VALUES[b.view(torch.uint8).long()] * scale
    return (x @ w.T).to(torch.get_default_dtype())

def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    x = FP8_VALUES[a.view(torch.uint8).long()] * e8m0_value(a_s).repeat_interleave(act_block_size, -1)
    raw = b.view(torch.uint8)
    codes = torch.stack([raw & 15, raw >> 4], -1).flatten(-2)      # low nibble first
    w = FP4_VALUES[codes.long()] * e8m0_value(b_s).repeat_interleave(32, -1)
    return (x @ w.T).to(torch.get_default_dtype())

def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    b, m, h, d = q.shape
    listed = topk_idxs != -1
    rows = kv[torch.arange(b)[:, None, None], topk_idxs.clamp_min(0).long()].float() * listed.unsqueeze(-1)
    s = torch.einsum("bmhd,bmkd->bmhk", q.float(), rows) * softmax_scale
    s = s.masked_fill(~listed.unsqueeze(2), -torch.inf)
    top = s.amax(-1, keepdim=True).clamp_min(-1e30)
    p = torch.exp(s - top)
    total = p.sum(-1, keepdim=True) + torch.exp(attn_sink.view(1, 1, h, 1) - top)
    return (torch.einsum("bmhk,bmkd->bmhd", p.to(q.dtype).float(), rows) / total).to(q.dtype)

def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    n = hc_mult
    pre = torch.sigmoid(mixes[..., :n] * hc_scale[0] + hc_base[:n]) + eps
    post = 2 * torch.sigmoid(mixes[..., n:2 * n] * hc_scale[1] + hc_base[n:2 * n])
    comb = (mixes[..., 2 * n:] * hc_scale[2] + hc_base[2 * n:]).unflatten(-1, (n, n))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb

def released(repo):
    """The released model module, importing the functions above as its kernels."""
    kernel = types.ModuleType("kernel")
    for f in (act_quant, fp4_act_quant, fp4_gemm, fp8_gemm, hc_split_sinkhorn, sparse_attn):
        setattr(kernel, f.__name__, f)
    images = types.ModuleType("image_processor")
    images.IMAGE, images.IMAGE_START, images.IMAGE_END, images.IMAGE_NEW_LINE = range(4)
    vision = types.ModuleType("vision")
    vision.Aligner = vision.ViT = None
    sys.modules.update(kernel=kernel, image_processor=images, vision=vision)
    sys.path.append(os.path.join(repo, "inference"))
    import model
    plain = model.F.embedding
    def embedding(ids, w):
        return plain(ids, w) if w.dtype.itemsize > 1 else w.view(torch.uint8)[ids].view(w.dtype)
    model.F = types.SimpleNamespace(**{k: getattr(model.F, k) for k in ("linear", "softplus", "silu", "pad")}, embedding=embedding)
    return model

class CheckedTopK:
    """torch.Tensor.topk, refusing a tie across the boundary."""
    def __enter__(self):
        self.plain = plain = torch.Tensor.topk
        def topk(x, k, dim=-1, **kw):
            if k < x.size(dim):
                s = x.sort(dim=dim, descending=True).values
                a, b = s.select(dim, k - 1), s.select(dim, k)
                if ((a == b) & (a > -torch.inf)).any():
                    raise SystemExit("a tie straddles a top-k boundary: choose another seed")
            return plain(x, k, dim=dim, **kw)
        torch.Tensor.topk = topk
    def __exit__(self, *_):
        torch.Tensor.topk = self.plain

def load(model, text, tok, dtype):
    torch.set_default_dtype(dtype)
    args = model.ModelArgs(
        max_batch_size=1, max_seq_len=64, temperature=0, vocab_size=text["vocab_size"], dim=H, moe_inter_dim=I, n_layers=L,
        n_mtp_layers=0, n_heads=HEADS, n_routed_experts=E, n_activated_experts=C["num_experts_per_tok"],
        route_scale=C["routed_scaling_factor"], swiglu_limit=C["swiglu_limit"], q_lora_rank=QR, head_dim=D, rope_head_dim=RD,
        norm_eps=C["rms_norm_eps"], o_groups=G, o_lora_rank=OR, window_size=C["sliding_window"],
        compress_ratios=tuple(RATIO), kv_source_layers=tuple(KV_SRC), index_source_layers=tuple(IDX_SRC),
        compress_rope_theta=C["compress_rope_theta"], rope_theta=C["rope_theta"],
        original_seq_len=C["rope_scaling"]["original_max_position_embeddings"], rope_factor=C["rope_scaling"]["factor"],
        beta_fast=C["rope_scaling"]["beta_fast"], beta_slow=C["rope_scaling"]["beta_slow"],
        index_n_heads=HI, index_head_dim=DK, index_topk=C["index_topk"],
        candidate_source_layer=C["candidate_source_layer_id"], candidate_topk_blocks=C["candidate_topk_blocks"],
        candidate_block_size=C["candidate_block_size"], hc_mult=S, hc_sinkhorn_iters=C["hc_sinkhorn_iters"], hc_eps=C["hc_eps"],
        engram_layer_ids=tuple(NG_LAYERS), engram_num_embeddings=tuple(text["engram_num_embeddings"]),
        engram_max_ngram_size=C["engram_max_ngram_size"], engram_vocab_size=C["engram_vocab_size"], engram_n_heads=NG_HEADS,
        engram_head_dim=NG_DIM, engram_pad_id=C["engram_pad_token_id"],
        engram_compressed_vocab_size=text["engram_compressed_vocab_size"])
    net = model.Transformer(args, tok)
    kinds = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu,
             "I8": torch.uint8}
    def stored(name):
        kind, shape, data = TENSORS[name]
        return torch.frombuffer(bytearray(data), dtype=kinds[kind]).view(shape)
    unread = {n for n in TENSORS if n.startswith("layers.") and not n.endswith("bias_vl")} | {"embed.weight", "head.weight", "norm.weight"}
    for name, p in net.named_parameters():
        t = stored(name)
        unread.discard(name)
        if name.endswith("wo_a.weight"):       # convert.py widens it
            scale = name[:-len("weight")] + "scale"
            unread.discard(scale)
            t = FP8_VALUES[t.view(torch.uint8).long()] * e8m0_value(stored(scale)).repeat_interleave(32, 0).repeat_interleave(32, 1)
        if p.dtype.is_floating_point and p.dtype.itemsize > 1:
            # BF16 parameters widen with the run; those the released code keeps in float32 stay so.
            p.data = t.to(torch.float32 if p.dtype == torch.float32 else dtype)
        else:
            assert t.shape == p.shape, (name, t.shape, p.shape)
            p.data = t if t.dtype == p.dtype else t.view(p.dtype)
    for m in net.modules():                    # the products reach the scale through the weight
        if isinstance(m, model.Linear) and m.scale is not None:
            m.weight.scale = m.scale
    assert not unread, sorted(unread)
    return net

def run(model, net, ids, first):
    """Every position's logits: `first` ids as a prompt, the rest one at a time. And what was chosen."""
    chosen, routed = {}, {}
    index, gate = model.Indexer.forward, model.Gate.forward
    names = {id(m): n.split(".")[1] for n, m in net.named_modules() if n.count(".") > 0}
    def indexer(self, x, qr, latent, start, offset):
        out = index(self, x, qr, latent, start, offset)
        for i, row in enumerate(out[0]):
            chosen.setdefault(names[id(self)], {})[start + i] = [int(v) - offset for v in row if v >= 0]
        return out
    def router(self, x, mask=None):
        w, i = gate(self, x, mask)
        routed.setdefault(names[id(self)], []).extend(sorted(int(v) for v in row) for row in i)
        return w, i
    head = net.head.forward
    net.head.forward = lambda x: head(x, full_logits=True)[0]
    model.Indexer.forward, model.Gate.forward = indexer, router
    model.sample = lambda logits, t: None
    with CheckedTopK():
        rows = [net(torch.tensor([ids[:first]]), 0)[1]]
        rows += [net(torch.tensor([[ids[t]]]), t)[1] for t in range(first, len(ids))]
    model.Indexer.forward, model.Gate.forward = index, gate
    lists = {l: [rows_.get(t, []) for t in range(len(ids))] for l, rows_ in chosen.items()}
    return torch.cat(rows).float(), lists, routed

# ── writing ────────────────────────────────────────────────────────────────
def write_safetensors(path):
    header, offset, blobs = {}, 0, []
    for name in sorted(TENSORS):
        dtype, shape, data = TENSORS[name]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
        blobs.append(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for b in blobs:
            f.write(b)

def main():
    model = released(sys.argv[1])
    import engram
    os.makedirs(OUT, exist_ok=True)
    tok = build_tokenizer()
    tok.save(os.path.join(OUT, "tokenizer.json"))
    vocab = tok.get_vocab_size(with_added_tokens=True)
    class Tokenizer:                           # what engram.py reads of a transformers tokenizer
        backend_tokenizer = tok
        __len__ = lambda self: vocab
    classes, n_classes = engram.build_compressed_token_map(Tokenizer())
    text = dict(TEXT, vocab_size=vocab, engram_compressed_vocab_size=n_classes, engram_num_embeddings=[0] * len(NG_LAYERS))
    layout = engram.EngramLayout.from_args(types.SimpleNamespace(**text))
    table_rows = [sum(q for per in layer for q in per) for layer in layout.primes]
    text["engram_num_embeddings"] = table_rows
    build(vocab, table_rows)
    config = {
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "dtype": "bfloat16",
        "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2, "image_token_id": vocab - 1,
        "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [32, 32],
                                "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
        "text_config": text,
        "vision_config": {"model_type": "deepseek_v41_vision", "num_hidden_layers": 1, "hidden_size": 16,
                          "num_attention_heads": 2, "intermediate_size": 32, "patch_size": 14, "rope_theta": 10000,
                          "downsample_ratio": 3, "max_image_tokens": 16, "min_pixels": 196, "max_wh_ratio": None},
    }
    with open(os.path.join(OUT, "config.json"), "w", newline="\n") as f:
        json.dump(config, f, indent=2)
    write_safetensors(os.path.join(OUT, "model.safetensors"))

    text_ids = tok.encode("The the THE caf\u00e9 cafe one two three one two three then Then x1 X1 fine").ids
    ids = ([0] + text_ids + [int(t) for t in rng.integers(3, vocab - 1, size=40)])[:40]
    net = load(model, text, Tokenizer(), torch.float32)
    logits, selected, routed = run(model, net, ids, len(ids))
    assert torch.isfinite(logits).all()
    hashed = net.engram_hash(torch.tensor([ids]), 0)[0]                    # [T, layers, columns]
    multipliers = net.engram_hash.multipliers

    # The released code against itself: a prompt then single tokens, and its own BF16 activations.
    largest = float(logits.abs().max())
    stepped, sel2, _ = run(model, load(model, text, Tokenizer(), torch.float32), ids, 17)
    assert sel2 == selected
    half, _, _ = run(model, load(model, text, Tokenizer(), torch.bfloat16), ids, len(ids))
    torch.set_default_dtype(torch.float32)
    print(f"vocab {vocab}, classes {n_classes}, table rows {table_rows}, {len(TENSORS)} tensors, largest logit {largest:.3f}")
    print(f"prompt of 17 then steps: worst difference {float((stepped - logits).abs().max()):.3g}")
    print(f"BF16 activations: worst difference {float((half - logits).abs().max()):.3g}, "
          f"same best token at {int((half.argmax(-1) == logits.argmax(-1)).sum())} of {len(ids)}")
    golden = {
        "ids": ids, "logits": logits.tolist(), "token_classes": classes, "class_count": n_classes,
        "hash_multipliers": multipliers.tolist(), "hash_moduli": layout.primes,
        "hashed_rows": hashed.transpose(0, 1).tolist(), "selected": selected, "routed": routed,
    }
    with open(os.path.join(OUT, "golden.json"), "w", newline="\n") as f:
        json.dump(golden, f)

if __name__ == "__main__":
    main()
