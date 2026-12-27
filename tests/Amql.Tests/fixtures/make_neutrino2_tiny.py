"""Builds tests/Amql.Tests/fixtures/neutrino2-tiny: a tiny, random model in the
two weight files FermionResearch/Neutrino-2 ships, with the logits transformers
gives for the tensors those files decode to.

  server.weights     FERMV510: the compressed tensors (trellis-coded experts,
                     4- and 5-bit attention, a tiered vocabulary, 8-bit and plain
                     side tensors). Laid out like neutrino-2-server.weights.
  rotations.weights  FV51MAC1 header with the model's config, and only the
                     rotation tensors (sg.*, Q.*) of neutrino-2-mac.weights.
  golden.json        ids, and the logits of transformers' Inkling2Loop model
                     loaded with the decoded tensors.

The layout follows the manifests of the released files (read from their headers)
and the description of the server format in danslo/neutrino2-vulkan (FORMAT.md,
MIT), whose converter was checked against Fermion's own loader. Nothing here was
checked against the released weights themselves: this fixture proves that
AMQL's importer and this script read one written format the same way, and that
the result runs as the looped architecture. The decoder below is written
separately from the C# one (vectorised, from the description).

Every byte is random: the codes are not a compression of anything.

Regenerate with (needs numpy, torch, transformers>=5.24 with inkling2_loop):
    python make_neutrino2_tiny.py
"""
import hashlib, json, os, struct, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "neutrino2-tiny")
IDS = [1, 7, 42, 3, 99, 17, 5, 64, 23, 11, 2, 88]

H, I, LAYERS, EXPERTS, TOPK = 576, 576, 6, 3, 2
HEADS, KV_HEADS, HEAD_DIM, D_REL, REL_EXTENT = 6, 2, 32, 4, 4
RANK, KERNEL, BLOCK, LOOP = 64, 4, 2, (2, 4, 3)
FULL = [1, 3, 5]                    # the last layer of each residual block attends over everything
NV, VB_START, PADDED = 136, 128, 144
TILE, STEPS = 576, 144

rng = np.random.default_rng(20261227)

# ---------------------------------------------------------------- the reference decoder

NF = {
    # Lloyd-Max levels of a unit normal. The 4-bit row is the table the third-party converter
    # prints for the draft head; the 3- and 5-bit rows are the same construction, computed.
    3: [0.24509417894440064, 0.7560052812063653, 1.343909278505665, 2.1519457045376438],
    4: [0.12839500606060028, 0.38804829120635986, 0.6567590832710266, 0.9423404932022095,
        1.2562311887741089, 1.6180464029312134, 2.069017171859741, 2.7325894832611084],
    5: [0.06588965977015918, 0.198051829667454, 0.3313783057568562, 0.4666995229722124, 0.6049336240038292,
        0.747135703681195, 0.8945651173808488, 1.048783319914924, 1.2118043806003818, 1.3863403395773182,
        1.576228078602637, 1.7872332176936603, 2.0287283993860195, 2.3177394041856276, 2.691119577368097,
        3.260732493393991],
}
NF = {b: np.concatenate([-np.array(v[::-1]), np.array(v)]).astype(np.float32) for b, v in NF.items()}


def codebook(lut):
    """[65536, 4]: the four weights each 16-bit trellis state selects."""
    m = np.arange(65536, dtype=np.uint32)
    m ^= m >> 8
    m = m * 0x88B5 & 0xFFFF
    m ^= m >> 7
    m = m * 0xDB2D & 0xFFFF
    m ^= m >> 9
    x = lut[m & 1023].astype(np.float32)
    x = np.take_along_axis(x, ((np.arange(4) + (m >> 14)[:, None]) & 3).astype(np.int64), 1)
    return np.where((m[:, None] >> (10 + np.arange(4))) & 1, -x, x) / np.float32(36.0)


def trellis_states(tiles, rate):
    nbits = STEPS * rate
    off = (np.arange(STEPS) * rate + rate - 16) % nbits
    b, sh = off >> 3, off & 7
    nb = tiles.shape[1]
    x = (tiles[:, b].astype(np.uint32) << 16) | (tiles[:, (b + 1) % nb].astype(np.uint32) << 8) | tiles[:, (b + 2) % nb]
    return (x >> (8 - sh).astype(np.uint32)) & 0xFFFF


def unpack_bits(buf, count, bits):
    x = np.unpackbits(buf, bitorder="little", count=count * bits).reshape(-1, bits)
    return (x << np.arange(bits, dtype=np.uint8)).sum(1, dtype=np.uint8)


def sylvester(n):
    h = np.ones((1, 1), np.float64)
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(n)).astype(np.float32)


def unrotate(x, s, q):
    """x @ R.T for R = diag(s) @ kron(Q.T, H)."""
    h = sylvester(x.shape[1] // len(q))
    y = np.einsum("nib,ij->njb", x.reshape(len(x), len(q), len(h)), q, optimize=True)
    return (y @ h).reshape(x.shape) * s


# ---------------------------------------------------------------- the files


class Server:
    def __init__(self):
        self.entries, self.data = [], []

    def array(self, scope, name, x, dtype):
        x = np.ascontiguousarray(x, dtype)
        self._add([scope, name, "array", dtype, list(x.shape)], x.tobytes())
        return x

    def const(self, scope, name, dtype, value):
        self.entries.append([[scope, name, "const", dtype, value], 0, None])

    def blob(self, scope, name, kind, meta, raw):
        self._add([scope, name, kind, meta], raw)

    def _add(self, meta, raw):
        self.entries.append([meta, len(raw), hashlib.sha256(raw).hexdigest()])
        self.data.append(raw)

    def write(self, path):
        body = b"".join(self.data)
        header_bytes = 0
        while True:     # the manifest states its own padded length
            man = {"format": "fermion_v51_wire_v1", "total_bytes": header_bytes + len(body), "header_bytes": header_bytes,
                   "mg_mode": "q8_g64", "rt_mode": "q8_g64", "entries": self.entries}
            comp = zlib.compress(json.dumps(man).encode())
            need = (44 + len(comp) + 255) // 256 * 256 + 256
            if need == header_bytes:
                break
            header_bytes = need
        head = b"FERMV510" + struct.pack("<I", len(comp)) + hashlib.sha256(comp).digest() + comp
        with open(path, "wb") as f:
            f.write(head + bytes(header_bytes - len(head)) + body)


def f16(shape, lo=0.02, hi=0.08):
    return rng.uniform(lo, hi, shape).astype(np.float16)


def bf16(x):
    """Round to BF16: the bits written, and the value they hold."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return u, (u.astype(np.uint32) << 16).view(np.float32)


def main():
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    os.makedirs(OUT, exist_ok=True)
    w, sd = Server(), {}                # sd: transformers' state dict of the decoded tensors

    # Rotations: signs and a small orthogonal matrix per layer and input.
    rot, rot_entries = {}, []

    def rotation(key, n, qn):
        s = rng.choice(np.array([-1.0, 1.0], np.float32), n)
        q = np.linalg.qr(rng.standard_normal((qn, qn)))[0].astype(np.float32)
        rot[key] = (s, q)
        scope, name = key.rsplit(".", 1) if "." in key else (key, None)
        rot_entries.append((f"{scope}.sg.{name}" if name else f"{key}.sg", s))
        rot_entries.append((f"{scope}.Q.{name}" if name else f"{key}.Q", q))

    for l in range(LAYERS):
        rotation(f"L{l:02d}.attn_in", H, 9)
        rotation(f"L{l:02d}.o_in", HEADS * HEAD_DIM, 3)
        rotation(f"L{l:02d}.gu", H, 9)
        rotation(f"L{l:02d}.dn", I, 9)
    rotation("embed", H, 9)
    rotation("head", H, 9)

    exp_lut = rng.integers(-127, 128, (1024, 4)).astype(np.int8)
    vocab_lut = rng.integers(-127, 128, (1024, 4)).astype(np.int8)
    book, vbook = codebook(exp_lut), codebook(vocab_lut)

    # Experts: tiles grouped by rate, then expert, then row-major. Every rate from 4 to 8 occurs.
    for l in range(LAYERS):
        scope, layer = f"L{l:02d}", {}
        for k, (side, rows, cols) in enumerate((("dn", H, I), ("gu", 2 * I, H))):
            rates = np.array([4, 4 + (l + 3 * k) % 5, 4], np.int8)
            alpha = w.array(scope, f"{side}::alpha", f16((EXPERTS, rows)), "<f2")
            w.const(scope, f"{side}::cb_kind", "<U10", "hyb_l16_tb")
            w.const(scope, f"{side}::kind", "<U14", "v51_hyb_l16_tb")
            per = rows * cols // TILE
            x = np.empty((EXPERTS, rows, cols), np.float32)
            for r in sorted(set(rates.tolist())):
                es = np.flatnonzero(rates == r)
                tiles = w.array(scope, f"{side}::p_r{r}", rng.integers(0, 256, (len(es) * per, 18 * r)), "|u1")
                for i, e in enumerate(es):
                    v = book[trellis_states(tiles[i * per:(i + 1) * per], r)].reshape(rows, cols)
                    x[e] = unrotate(v * alpha[e].astype(np.float32)[:, None], *rot[f"{scope}.{side}"])
            w.array(scope, f"{side}::rates", rates, "|i1")
            w.const(scope, f"{side}::rot_mode", "<U3", "r51")
            w.const(scope, f"{side}::shape", "<i8", [EXPERTS, rows, cols])
            layer[side] = x
        sd[f"model.layers.{l}.mlp.experts.gate_up_proj"] = layer["gu"]
        sd[f"model.layers.{l}.mlp.experts.down_proj"] = layer["dn"]

    # Attention: codes of 4 or 5 bits, least significant bit first, a scale per group of columns.
    q_rows, kv_rows = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    for l in range(LAYERS):
        wide = LOOP[0] <= l < LOOP[1]
        for name, rows, cols, key in (("self_attn.q_proj.linear", q_rows, H, "attn_in"), ("self_attn.k_proj.linear", kv_rows, H, "attn_in"),
                                      ("self_attn.v_proj.linear", kv_rows, H, "attn_in"), ("self_attn.o_proj.linear", H, q_rows, "o_in"),
                                      ("self_attn.o_proj.gate_proj", q_rows, H, "attn_in"),
                                      ("self_attn.relative_position_bias.linear", HEADS * D_REL, H, "attn_in")):
            scope = f"L{l}.{name}"
            bits = 5 if wide and name[10] in "kv" else 4
            group = 32 if bits == 5 else 64
            w.const(scope, "bits", "<i4", bits)
            w.const(scope, "gsize", "<i4", group)
            w.const(scope, "kind", "<U6", "v51_nf")
            q = w.array(scope, "q", rng.integers(0, 256, rows * cols * bits // 8), "|u1")
            w.const(scope, "quant_kind", "<U2", "nf")
            w.const(scope, "rot_mode", "<U3", "r51")
            sc = w.array(scope, "sc", f16((rows, cols // group)), "<f2")
            w.const(scope, "shape", "<i8", [rows, cols])
            x = NF[bits][unpack_bits(q, rows * cols, bits).reshape(rows, cols)] * np.repeat(sc.astype(np.float32), group, axis=1)
            x = unrotate(x, *rot[f"L{l:02d}.{key}"])
            if wide and name in ("self_attn.q_proj.linear", "self_attn.o_proj.linear"):     # a low-rank correction, outside the rotation
                a = w.array(scope, "eora_A", rng.uniform(-0.05, 0.05, (rows, 8)), "<f2")
                b = w.array(scope, "eora_B", rng.uniform(-0.05, 0.05, (8, cols)), "<f2")
                x = x + a.astype(np.float32) @ b.astype(np.float32)
            sd[f"model.layers.{l}.{name}.weight"] = x

    # The vocabulary tables: a 2-bit tier per token, 4-bit rows, 3-bit rows, trellis rows, plain rows.
    for name, n4, n3, rate in (("embed", 32, 32, 7), ("head", 48, 16, 8)):
        nt, per = VB_START - n4 - n3, H // TILE
        meta = {"NV": NV, "C": H, "vb_start": VB_START, "n_q4": n4, "n_q3": n3, "n_tail": nt, "tail_r": rate, "q4_g": 64,
                "q3_g": 64, "cb_kind": "hyb_l16_tb", "quant_kind": "nf", "rot_mode": "r51"}
        tier = rng.permutation(np.repeat(np.array([0, 1, 2], np.uint8), [n4, n3, nt]))
        parts = [np.packbits(np.unpackbits(tier[:, None], axis=1, bitorder="little")[:, :2].ravel(), bitorder="little")]
        out = np.zeros((NV, H), np.float32)
        for code, n, bits in ((0, n4, 4), (1, n3, 3)):
            q = rng.integers(0, 256, n * H * bits // 8).astype(np.uint8)
            sc = f16((n, H // 64))
            parts += [q, sc.view(np.uint8).ravel()]
            x = NF[bits][unpack_bits(q, n * H, bits).reshape(n, H)] * np.repeat(sc.astype(np.float32), 64, axis=1)
            out[np.flatnonzero(tier == code)] = unrotate(x, *rot[name])
        tiles = rng.integers(0, 256, (nt * per, 18 * rate)).astype(np.uint8)
        alpha = f16(nt)
        parts += [tiles.ravel(), alpha.view(np.uint8)]
        x = vbook[trellis_states(tiles, rate)].reshape(nt, H) * alpha.astype(np.float32)[:, None]
        out[np.flatnonzero(tier == 2)] = unrotate(x, *rot[name])
        bits_, out[VB_START:] = bf16(0.2 * rng.standard_normal((NV - VB_START, H)))
        parts.append(bits_.view(np.uint8).ravel())
        w.blob(name, "vocab_v51", "vocab", meta, b"".join(p.tobytes() for p in parts))
        if name == "embed":             # the checkpoint's embedding has the padded rows, the head does not
            sd["model.embed_tokens.weight"] = np.concatenate([out, np.zeros((PADDED - NV, H), np.float32)])
        else:
            sd["lm_head.weight"] = out

    # Side tensors: as stored (BF16 or F32), or 8 bits with a scale per 64 values.
    def native(name, shape, dtype, norm=False):
        x = (0.2 * rng.standard_normal(shape) + (1.0 if norm else 0.0)).astype(np.float32)
        if dtype == "torch.bfloat16":
            raw, x = bf16(x)
        else:
            raw = x
        w.blob("side", name, "side_v51", {"mode": "native", "dtype": dtype, "shape": list(shape)}, raw.tobytes())
        sd["model." + name] = x

    def q8(name, rows, cols, orig):
        q = rng.integers(0, 255, rows * cols).astype(np.uint8)
        sc = rng.uniform(0.0005, 0.003, rows * cols // 64).astype(np.float16)
        meta = {"mode": "q8_g64", "bits": 8, "gsize": 64, "shape": [rows, cols], "orig_dtype": orig, "q_len": rows * cols,
                "sc_shape": [rows * cols // 64]}
        w.blob("side", name, "side_v51", meta, q.tobytes() + sc.tobytes())
        sd["model." + name] = ((q.astype(np.float32) - 127) * np.repeat(sc.astype(np.float32), 64)).reshape(rows, cols)

    native("embed_tokens.embed_norm.weight", (H,), "torch.bfloat16", norm=True)
    native("final_input.query", (H,), "torch.float32")
    for l in range(LAYERS):
        p, full, loop = f"layers.{l}.", l in FULL, LOOP[0] <= l < LOOP[1]
        if full:
            for x in "qkv":
                native(p + f"{x}_input_layernorm.weight", (H,), "torch.bfloat16", norm=True)
        else:
            native(p + "input_layernorm.weight", (H,), "torch.bfloat16", norm=True)
        q8(p + "mlp.gate.weight", EXPERTS, H, "torch.float32")
        native(p + "mlp_input.query", (H,), "torch.float32")
        if l > 0:
            native(p + "attention_input.query", (3, H) if full else (H,), "torch.float32")
        native(p + "post_attention_convolution.conv1d.weight", (H, 1, KERNEL), "torch.float32")
        native(p + "post_attention_layernorm.weight", (H,), "torch.bfloat16", norm=True)
        native(p + "post_mlp_convolution.conv1d.weight", (H, 1, KERNEL), "torch.float32")
        for x in "kv":
            if full:
                native(p + f"self_attn.{x}_proj.sconv.static_weight", (KERNEL, kv_rows), "torch.bfloat16")
                native(p + f"self_attn.{x}_proj.sconv.weight_proj.weight", (KERNEL * 2, H), "torch.bfloat16")
            else:
                native(p + f"self_attn.{x}_proj.sconv.conv1d.weight", (kv_rows, 1, KERNEL), "torch.float32")
        native(p + "self_attn.q_proj.norm.scale", (HEADS, HEAD_DIM), "torch.bfloat16", norm=True)
        native(p + "self_attn.relative_position_bias.norm.scale", (HEADS, D_REL), "torch.bfloat16", norm=True)
        native(p + "self_attn.relative_position_bias.proj", (D_REL, REL_EXTENT), "torch.bfloat16")
        native(p + "self_attn.sink_proj.weight", (HEADS, H), "torch.bfloat16")
        if loop:
            for x in ("q", "k", "v", "mlp"):
                q8(p + f"{x}_message_gate.down_proj.weight", RANK, 2 * H, "torch.bfloat16")
                q8(p + f"{x}_message_gate.forget_gate_proj.weight", H, RANK, "torch.float32")
                q8(p + f"{x}_message_gate.message_gate_proj.weight", H, RANK, "torch.float32")
    native("message_input.query", (LOOP[1] - LOOP[0], 4, H), "torch.float32")
    native("norm.weight", (H,), "torch.bfloat16", norm=True)
    bias = w.array("bias", "e_score_correction_bias", 0.2 * rng.standard_normal((LAYERS, EXPERTS)), "<f4")
    for l in range(LAYERS):
        sd[f"model.layers.{l}.mlp.gate.e_score_correction_bias"] = bias[l]
    w.array("lut", "exp_lut_i8", exp_lut, "|i1")
    w.array("lut", "vocab_lut_i8", vocab_lut, "|i1")
    w.write(os.path.join(OUT, "server.weights"))

    # The rotation file: the released file's header, with the config in the checkpoint's own spelling.
    text = {
        "model_type": "inkling2_loop_text", "hidden_size": H, "num_hidden_layers": LAYERS, "vocab_size": PADDED,
        "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM, "d_rel": D_REL, "rel_extent": REL_EXTENT,
        "q_bias": False, "o_bias": False, "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-06,
        "use_value_norm_no_gamma": True, "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0,
        "local_layer_ids": [l for l in range(LAYERS) if l not in FULL], "sconv_kernel_size": KERNEL, "unpadded_vocab_size": NV,
        "final_logit_softcapping": 30.0, "swa_head_dim": HEAD_DIM, "swa_num_attention_heads": HEADS,
        "swa_num_key_value_heads": KV_HEADS, "sliding_window_size": 4, "n_layers_per_attn_res_block": BLOCK,
        "attn_res_normalize_values": True, "n_routed_experts": EXPERTS, "num_experts_per_tok": TOPK, "n_shared_experts": 0,
        "intermediate_size": I, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0, "use_gate_bias": True,
        "loop_config": {"core_start": LOOP[0], "core_end": LOOP[1], "num_passes": LOOP[2], "gate_rank": RANK, "is_varloop": False},
    }
    config = {"dtype": "bfloat16", "architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop",
              "eos_token_id": 2, "text_config": text,
              "vision_config": {"model_type": "inkling2_vision"}, "mtp_config": {"hidden_size": H},
              "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}
    entries, pos, base = [], 0, 16384
    for name, x in rot_entries:
        entries.append({"name": name, "offset": base + pos, "nbytes": x.nbytes, "dtype": "<f4", "shape": list(x.shape)})
        pos += x.nbytes
    header = json.dumps({"format": "fermion_v51_mac_v1", "source_fv51": "tiny", "config": config, "entries": entries}).encode()
    assert 16 + len(header) <= base
    with open(os.path.join(OUT, "rotations.weights"), "wb") as f:
        f.write(b"FV51MAC1" + struct.pack("<Q", len(header)) + header)
        f.write(bytes(base - 16 - len(header)))
        for _, x in rot_entries:
            f.write(x.tobytes())

    # transformers runs the decoded tensors.
    cfg = AutoConfig.for_model(
        "inkling2_loop_text", vocab_size=PADDED, unpadded_vocab_size=NV, hidden_size=H, moe_intermediate_size=I,
        num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM,
        swa_num_attention_heads=HEADS, swa_num_key_value_heads=KV_HEADS, swa_head_dim=HEAD_DIM, sliding_window_size=4,
        d_rel=D_REL, rel_extent=REL_EXTENT, log_scaling_n_floor=4, n_layers_per_attn_res_block=BLOCK, n_routed_experts=EXPERTS,
        num_experts_per_tok=TOPK, loop_layer_index_start=LOOP[0], loop_layer_index_end=LOOP[1], loop_num_passes=LOOP[2],
        loop_gate_rank=RANK, layer_types=["hybrid" if l in FULL else "hybrid_sliding" for l in range(LAYERS)],
        max_position_embeddings=256, tie_word_embeddings=False, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32, attn_implementation="eager").eval()
    own = model.state_dict()
    missing, extra = sorted(set(own) - set(sd)), sorted(set(sd) - set(own))
    if missing or extra:
        raise SystemExit(f"names differ from transformers': missing {missing[:8]} ({len(missing)}), unknown {extra[:8]} ({len(extra)})")
    for k, v in sd.items():
        if tuple(own[k].shape) != v.shape:
            raise SystemExit(f"{k}: decoded {v.shape}, transformers has {tuple(own[k].shape)}")
    model.load_state_dict({k: torch.tensor(np.ascontiguousarray(v, np.float32)) for k, v in sd.items()}, strict=True)
    with torch.no_grad():
        logits = model(torch.tensor([IDS])).logits[0].float()
    if not torch.isfinite(logits).all():
        raise SystemExit("the logits are not finite")
    with open(os.path.join(OUT, "golden.json"), "w") as f:
        json.dump({"ids": IDS, "logits": [[round(float(v), 6) for v in row] for row in logits]}, f)
    # A few decoded values, so a decoder can be checked tensor by tensor without transformers' names.
    probe = {k: [float(x) for x in np.asarray(v, np.float32).ravel()[[0, 1, v.size // 2, v.size - 1]]]
             for k, v in sd.items() if ".layers.3." in k or "layers" not in k}
    with open(os.path.join(OUT, "decoded-probe.json"), "w") as f:
        json.dump(probe, f, indent=0)
    print(f"wrote {OUT}: logits {tuple(logits.shape)}, |max| {float(logits.abs().max()):.3f}, "
          f"server.weights {os.path.getsize(os.path.join(OUT, 'server.weights'))} bytes")


if __name__ == "__main__":
    main()
