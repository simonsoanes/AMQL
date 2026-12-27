"""Builds tests/Amql.Tests/fixtures/arch-zoo/dory2: a tiny, randomly initialised
Dory 2.0 checkpoint (model_type dory2) with golden logits.

transformers has no dory2 model; the reference implementation is the vLLM model
the model card names (vllm/model_executor/models/dory2.py and
vllm/model_executor/layers/gated_delta_product.py on the branch
dory2-rebase-20261103 of github.com/fladhak/vllm), which needs a GPU, Linux and
triton. The forward pass below is therefore a plain float64 torch
re-implementation written from that source, one token at a time:

  layer            x + gate * mixer(modulate(rmsnorm(x)))
  modulate         y = (1 + gamma(c)) * n + beta(c);  y += up(adapter_gate(c) * down(y))
  gate             1 + gate_head(c)           (recurrent and output blocks only)
  mlp              down(relu(up(x))**2)
  full_attention   grouped-query attention, causal, no positional embedding
  linear_attention gated delta product: m delta-rule writes per token
  loop             state = h; per loop t: x_in = state + h; re-entry (t > 0):
                   (1 + entry_gamma(c)) * rmsnorm(x_in) + entry_beta(c) + input_mix(c) * h;
                   new = state + sigmoid(P x_in + b) * softplus(alpha) * (out - state);
                   state += ((t == 0) + exit_gate(c)) * (new - state)
  c(t, K)          MLP over sinusoidal features of (t + 1) / K and min(K, Kmax) / Kmax

golden.json holds ids, logits (the config's loop count) and logits_by_loops
(one entry per other loop count, for --loop-iterations).

Regenerate with (needs torch and safetensors):
    python make_dory2_tiny.py
"""
import json, math, os
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "arch-zoo", "dory2")
IDS = [1, 7, 42, 3, 99, 17, 5, 64, 23, 11, 2, 88]

CONFIG = dict(
    architectures=["Dory2ForCausalLM"], model_type="dory2", vocab_size=128, hidden_size=64,
    num_hidden_layers=8,
    layer_types=["linear_attention", "mlp", "linear_attention", "full_attention", "mlp", "linear_attention",
                 "full_attention", "mlp"],
    n_input_layers=2, n_recurrent_layers=4, n_output_layers=2, n_recurrent_loops=3,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=96, hidden_act="relu2",
    linear_num_value_heads=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_key_head_dim=8,
    linear_conv_kernel_dim=4, linear_num_householder=3,
    loop_conditioning_hidden_size=16, loop_conditioning_max_loops=4, loop_adapter_rank=8, loop_input_mixing=True,
    rms_norm_eps=1e-5, max_position_embeddings=256, tie_word_embeddings=False,
    bos_token_id=1, eos_token_id=2, pad_token_id=0,
)


def make_weights(c, gen):
    d, cond, rank = c["hidden_size"], c["loop_conditioning_hidden_size"], c["loop_adapter_rank"]
    m, HV, V = c["linear_num_householder"], c["linear_num_value_heads"], c["linear_value_head_dim"]
    H, K = c["linear_num_key_heads"], c["linear_key_head_dim"]
    vd, kd = HV * V, H * K
    w = {}

    def r(*shape, scale=0.2):
        return torch.randn(*shape, generator=gen) * scale

    def norm(n):
        return 1.0 + r(n)

    w["model.embed_tokens.weight"] = r(c["vocab_size"], d, scale=1.0)
    w["lm_head.weight"] = r(c["vocab_size"], d)
    w["model.norm_f.weight"] = norm(d)
    for i, kind in enumerate(c["layer_types"]):
        p = f"model.layers.{i}."
        w[p + "norm.weight"] = norm(d)
        if kind == "linear_attention":
            w[p + "mixer.z_proj.weight"] = r(vd, d)
            w[p + "mixer.v_proj.weight"] = r(m * vd, d)
            w[p + "mixer.k_proj.weight"] = r(m * kd, d)
            w[p + "mixer.q_proj.weight"] = r(kd, d)
            w[p + "mixer.b_proj.weight"] = r(m * HV, d)
            w[p + "mixer.a_proj.weight"] = r(HV, d)
            w[p + "mixer.conv1d.weight"] = r(m * vd + (m + 1) * kd, 1, c["linear_conv_kernel_dim"], scale=0.5)
            w[p + "mixer.A_log"] = r(HV, scale=0.5)
            w[p + "mixer.dt_bias"] = r(HV, scale=0.5)
            w[p + "mixer.norm.weight"] = norm(vd)
            w[p + "mixer.out_proj.weight"] = r(d, vd)
        elif kind == "full_attention":
            qd, kvd = c["num_attention_heads"] * c["head_dim"], c["num_key_value_heads"] * c["head_dim"]
            w[p + "mixer.q_proj.weight"] = r(qd, d)
            w[p + "mixer.k_proj.weight"] = r(kvd, d)
            w[p + "mixer.v_proj.weight"] = r(kvd, d)
            w[p + "mixer.o_proj.weight"] = r(d, qd)
        else:
            w[p + "mixer.up_proj.weight"] = r(c["intermediate_size"], d)
            w[p + "mixer.down_proj.weight"] = r(d, c["intermediate_size"])
        if i >= c["n_input_layers"]:
            q = p + "loop_conditioning."
            for head in ("gamma_head", "beta_head", "gate_head"):
                w[q + head + ".weight"] = r(d, cond)
                w[q + head + ".bias"] = r(d)
            w[q + "up_proj.weight"] = r(d, rank)
            w[q + "down_proj.weight"] = r(rank, d)
            w[q + "adapter_gate.weight"] = r(rank, cond)
            w[q + "adapter_gate.bias"] = r(rank)
    w["model.loop_conditioner.mlp.0.weight"] = r(cond, 2 * cond)
    w["model.loop_conditioner.mlp.0.bias"] = r(cond)
    w["model.loop_conditioner.mlp.2.weight"] = r(cond, cond)
    w["model.loop_conditioner.mlp.2.bias"] = r(cond)
    w["model.loop_seam.entry_norm.weight"] = norm(d)
    for head in ("entry_gamma", "entry_beta", "exit_gate", "input_mix"):
        w[f"model.loop_seam.{head}.weight"] = r(d, cond)
        w[f"model.loop_seam.{head}.bias"] = r(d)
    w["model.state_update.proj.weight"] = r(d, d)
    w["model.state_update.proj.bias"] = r(d)
    w["model.state_update.base_alpha_raw"] = r(d, scale=0.5)
    return {k: v.float().contiguous() for k, v in w.items()}


def rms_norm(x, weight, eps):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * weight


def sinusoidal(value, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(100.0) * torch.arange(half, dtype=torch.float64) / half)
    args = value * freqs * 100.0
    return torch.cat([torch.cos(args), torch.sin(args)])


class Model:
    def __init__(self, c, weights):
        self.c = c
        self.w = {k: v.double() for k, v in weights.items()}
        self.caches = {}

    def lin(self, name, x):
        y = self.w[name + ".weight"] @ x
        return y + self.w[name + ".bias"] if name + ".bias" in self.w else y

    def conditioner(self, progress, budget):
        cond = self.c["loop_conditioning_hidden_size"]
        x = torch.cat([sinusoidal(progress, cond), sinusoidal(budget, cond)])
        return self.lin("model.loop_conditioner.mlp.2", F.silu(self.lin("model.loop_conditioner.mlp.0", x)))

    def mlp(self, p, x):
        return self.w[p + "down_proj.weight"] @ F.relu(self.w[p + "up_proj.weight"] @ x).square()

    def attention(self, p, x, cache):
        c = self.c
        heads, kv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        q = (self.w[p + "q_proj.weight"] @ x).view(heads, hd)
        cache.setdefault("k", []).append((self.w[p + "k_proj.weight"] @ x).view(kv, hd))
        cache.setdefault("v", []).append((self.w[p + "v_proj.weight"] @ x).view(kv, hd))
        keys = torch.stack(cache["k"]).repeat_interleave(heads // kv, dim=1)      # [T, heads, hd]
        values = torch.stack(cache["v"]).repeat_interleave(heads // kv, dim=1)
        scores = torch.einsum("hd,thd->ht", q, keys) / math.sqrt(hd)
        out = torch.einsum("ht,thd->hd", torch.softmax(scores, dim=-1), values)
        return self.w[p + "o_proj.weight"] @ out.reshape(-1)

    def delta(self, p, x, cache):
        c = self.c
        m, HV, V = c["linear_num_householder"], c["linear_num_value_heads"], c["linear_value_head_dim"]
        H, K, kernel = c["linear_num_key_heads"], c["linear_key_head_dim"], c["linear_conv_kernel_dim"]
        vd, kd = HV * V, H * K
        z = self.w[p + "z_proj.weight"] @ x
        stream = torch.cat([self.w[p + "v_proj.weight"] @ x, self.w[p + "k_proj.weight"] @ x, self.w[p + "q_proj.weight"] @ x])
        b = self.w[p + "b_proj.weight"] @ x
        a = self.w[p + "a_proj.weight"] @ x
        # causal depthwise conv, the last tap on the current token, then SiLU
        hist = cache.setdefault("conv", torch.zeros(stream.shape[0], kernel - 1, dtype=torch.float64))
        window = torch.cat([hist, stream[:, None]], dim=1)
        cache["conv"] = window[:, 1:]
        conv = F.silu((window * self.w[p + "conv1d.weight"][:, 0, :]).sum(-1))
        values = conv[: m * vd].view(m, HV, V)
        keys = conv[m * vd: m * vd + m * kd].view(m, H, K).repeat_interleave(HV // H, dim=1)
        query = conv[m * vd + m * kd:].view(H, K).repeat_interleave(HV // H, dim=0)
        keys = keys / torch.sqrt((keys * keys).sum(-1, keepdim=True) + 1e-6)
        query = query / torch.sqrt((query * query).sum(-1, keepdim=True) + 1e-6) * K ** -0.5
        beta = torch.sigmoid(b).view(m, HV)
        g = -self.w[p + "A_log"].exp() * F.softplus(a + self.w[p + "dt_bias"])
        h = cache.get("state", torch.zeros(HV, V, K, dtype=torch.float64))
        h = h * torch.exp(g)[:, None, None]
        for s in range(m):
            k = keys[s]
            v = (values[s] - (h * k[:, None, :]).sum(-1)) * beta[s][:, None]
            h = h + v[:, :, None] * k[:, None, :]
        cache["state"] = h
        out = (h * query[:, None, :]).sum(-1).reshape(-1)
        group = vd // H
        y = (out * F.silu(z)).view(-1, group)
        y = y / torch.sqrt((y * y).mean(-1, keepdim=True) + c["rms_norm_eps"])
        return self.w[p + "out_proj.weight"] @ (y.reshape(-1) * self.w[p + "norm.weight"])

    def layer(self, i, x, cache_index, cond):
        p = f"model.layers.{i}."
        kind = self.c["layer_types"][i]
        y = rms_norm(x, self.w[p + "norm.weight"], self.c["rms_norm_eps"])
        if cond is not None:
            q = p + "loop_conditioning."
            y = (1 + self.lin(q + "gamma_head", cond)) * y + self.lin(q + "beta_head", cond)
            y = y + self.w[q + "up_proj.weight"] @ (self.lin(q + "adapter_gate", cond) * (self.w[q + "down_proj.weight"] @ y))
        cache = self.caches.setdefault((i, cache_index), {})
        if kind == "mlp":
            out = self.mlp(p + "mixer.", y)
        elif kind == "full_attention":
            out = self.attention(p + "mixer.", y, cache)
        else:
            out = self.delta(p + "mixer.", y, cache)
        if cond is not None:
            out = out * (1 + self.lin(p + "loop_conditioning.gate_head", cond))
        return x + out

    def step(self, token, loops):
        c = self.c
        n_in, n_rec = c["n_input_layers"], c["n_recurrent_layers"]
        kmax = c["loop_conditioning_max_loops"]
        budget = min(loops, kmax) / kmax
        x = self.w["model.embed_tokens.weight"][token]
        for i in range(n_in):
            x = self.layer(i, x, 0, None)
        h = x
        state = h
        for t in range(loops):
            cond = self.conditioner((t + 1) / loops, budget)
            loop_input = state + h
            x = loop_input
            if t > 0:
                x = (1 + self.lin("model.loop_seam.entry_gamma", cond)) * rms_norm(
                    loop_input, self.w["model.loop_seam.entry_norm.weight"], c["rms_norm_eps"]
                ) + self.lin("model.loop_seam.entry_beta", cond)
                x = x + self.lin("model.loop_seam.input_mix", cond) * h
            for i in range(n_in, n_in + n_rec):
                x = self.layer(i, x, t, cond)
            beta = torch.sigmoid(self.lin("model.state_update.proj", loop_input)) * F.softplus(
                self.w["model.state_update.base_alpha_raw"])
            new = state + beta * (x - state)
            exit_gate = (1.0 if t == 0 else 0.0) + self.lin("model.loop_seam.exit_gate", cond)
            state = state + exit_gate * (new - state)
        cond = self.conditioner(1.0, budget)
        x = state
        for i in range(n_in + n_rec, c["num_hidden_layers"]):
            x = self.layer(i, x, 0, cond)
        return self.w["lm_head.weight"] @ rms_norm(x, self.w["model.norm_f.weight"], c["rms_norm_eps"])


def run(c, weights, loops):
    model = Model(c, weights)
    return [model.step(t, loops).tolist() for t in IDS]


def main():
    gen = torch.Generator().manual_seed(20261227)
    weights = make_weights(CONFIG, gen)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "config.json"), "w") as f:
        json.dump(CONFIG, f, indent=2)
    save_file(weights, os.path.join(OUT, "model.safetensors"))
    golden = {
        "ids": IDS,
        "logits": run(CONFIG, weights, CONFIG["n_recurrent_loops"]),
        "logits_by_loops": {str(k): run(CONFIG, weights, k) for k in (1, 2, 4)},
    }
    with open(os.path.join(OUT, "golden.json"), "w") as f:
        json.dump(golden, f)
    print("dory2: wrote", OUT, "max |logit|", max(abs(v) for row in golden["logits"] for v in row))


if __name__ == "__main__":
    main()
