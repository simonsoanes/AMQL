"""Writes fixtures/loop_bridge_golden.json: torch autograd (float64, CPU) values and gradients of a loop adapter's
bridge pieces and loss, written here from their definitions in docs/loop-adapter-training.md, independently of the
C# (src/Amql.Train/Loop). LoopTrainingTests compares LoopOps and LoopLoss against it on both backends.

Each case: inputs (float32-representable values), the output y, and the gradient of sum(y * R) on every input that
takes one, R[i] = sin(0.7 i + 0.3) over y flattened row-major. The loss case: the loss parts and the gradient of the
total on the hidden rows. Regenerate: python make_loop_bridge_golden.py."""
import json, math, os
import torch

torch.manual_seed(11)
F64 = torch.float64
EPS = 1e-6


def draw(*shape, scale=1.0):
    # float32-representable values, held in float64
    return (torch.randn(*shape) * scale).float().double()


def upstream(y):
    n = y.numel()
    return torch.tensor([math.sin(0.7 * i + 0.3) for i in range(n)], dtype=F64).reshape(y.shape)


def flat(t):
    return t.detach().reshape(-1).tolist()


def group_rms(x, group):
    xs = x.reshape(*x.shape[:-1], -1, group)
    return torch.sqrt((xs * xs).mean(-1, keepdim=True) + EPS)


def group_norm(x, w, group):
    xs = x.reshape(*x.shape[:-1], -1, group)
    return (xs / torch.sqrt((xs * xs).mean(-1, keepdim=True) + EPS)).reshape(x.shape) * w


def rms_match(src, ref, group):
    # the reference's RMS a constant (detached), as the reference trainer has it
    s = src.reshape(*src.shape[:-1], -1, group)
    r = ref.detach().reshape(*ref.shape[:-1], -1, group)
    out = s / torch.sqrt((s * s).mean(-1, keepdim=True) + EPS) * torch.sqrt((r * r).mean(-1, keepdim=True) + EPS)
    return out.reshape(src.shape)


def gate(base, by_pass, by_left, p, left):
    return torch.tanh(base + by_pass[p] + by_left[left])


def leaf(t):
    return t.clone().requires_grad_(True)


cases = {}
streams, hidden, rows, slots, er, mr = 2, 4, 3, 3, 3, 2
width = streams * hidden

# ── gate ──
gb, gp, gl = leaf(draw(1, width, scale=0.5)), leaf(draw(slots, width, scale=0.5)), leaf(draw(slots, width, scale=0.5))
y = gate(gb, gp, gl, 2, 1)
(y * upstream(y)).sum().backward()
cases["gate"] = {"pass": 2, "left": 1, "inputs": {"base": flat(gb), "by_pass": flat(gp), "by_left": flat(gl)},
                 "y": flat(y), "grads": {"base": flat(gb.grad), "by_pass": flat(gp.grad), "by_left": flat(gl.grad)}}

# ── grouped norm and rms match ──
x, w = leaf(draw(rows, width)), leaf(draw(1, width))
y = group_norm(x, w, hidden)
(y * upstream(y)).sum().backward()
cases["group_norm"] = {"inputs": {"x": flat(x), "w": flat(w)}, "y": flat(y), "grads": {"x": flat(x.grad), "w": flat(w.grad)}}

src, ref = leaf(draw(rows, width)), draw(rows, width, scale=3.0)
y = rms_match(src, ref, hidden)
(y * upstream(y)).sum().backward()
cases["rms_match"] = {"inputs": {"src": flat(src), "ref": flat(ref)}, "y": flat(y), "grads": {"src": flat(src.grad)}}


# ── entry ──
def gate_set(prefix):
    return {prefix + ".base": leaf(draw(1, width, scale=0.4)), prefix + ".by_pass": leaf(draw(slots, width, scale=0.4)),
            prefix + ".by_left": leaf(draw(slots, width, scale=0.4))}


ew = {"entry.previous_norm": leaf(1 + draw(1, width, scale=0.2)), "entry.anchor_norm": leaf(1 + draw(1, width, scale=0.2)),
      "entry.down": leaf(draw(er, 2 * width, scale=0.3)), "entry.up": leaf(draw(width, er, scale=0.5))}
ew.update(gate_set("entry.carry"))
ew.update(gate_set("entry.inject"))
anchor, previous = draw(rows, width, scale=2.0), leaf(draw(rows, width))
p, left = 1, 2
ns = group_norm(previous, ew["entry.previous_norm"], hidden)
na = group_norm(anchor, ew["entry.anchor_norm"], hidden)
delta = torch.cat([ns, na], -1) @ ew["entry.down"].T @ ew["entry.up"].T
carry = gate(ew["entry.carry.base"], ew["entry.carry.by_pass"], ew["entry.carry.by_left"], p, left)
inject = gate(ew["entry.inject.base"], ew["entry.inject.by_pass"], ew["entry.inject.by_left"], p, left)
y = anchor + carry * (rms_match(ns, anchor, hidden) - anchor) + inject * rms_match(delta, anchor, hidden)
(y * upstream(y)).sum().backward()
cases["entry"] = {"pass": p, "left": left, "inputs": {"anchor": flat(anchor), "previous": flat(previous), **{k: flat(v) for k, v in ew.items()}},
                  "y": flat(y), "grads": {"previous": flat(previous.grad), **{k: flat(v.grad) for k, v in ew.items()}}}

# ── mixer ──
mw = {"mixer.norm": leaf(1 + draw(1, width, scale=0.2)), "mixer.down": leaf(draw(mr, width, scale=0.3)),
      "mixer.up": leaf(draw(width, mr, scale=0.5))}
mw.update(gate_set("mixer.gain"))
mw.update(gate_set("mixer.scale"))
x, previous = leaf(draw(rows, width, scale=1.5)), leaf(draw(rows, width))
p, left = 0, 1
delta = group_norm(previous, mw["mixer.norm"], hidden) @ mw["mixer.down"].T @ mw["mixer.up"].T
gain = gate(mw["mixer.gain.base"], mw["mixer.gain.by_pass"], mw["mixer.gain.by_left"], p, left)
scale = gate(mw["mixer.scale.base"], mw["mixer.scale.by_pass"], mw["mixer.scale.by_left"], p, left)
y = x + scale * x + gain * rms_match(delta, x, hidden)
(y * upstream(y)).sum().backward()
cases["mixer"] = {"pass": p, "left": left, "inputs": {"x": flat(x), "previous": flat(previous), **{k: flat(v) for k, v in mw.items()}},
                  "y": flat(y), "grads": {"x": flat(x.grad), "previous": flat(previous.grad), **{k: flat(v.grad) for k, v in mw.items()}}}

# ── loss ──
n, d, vocab, topk = 6, 5, 23, 4
stop_tokens = [3, 9]
lam_kl, lam_stop, gamma = 0.2, 0.15, 0.5
hs = leaf(draw(n, d))
head = draw(vocab, d, scale=0.8)
ht = draw(n, d)
targets = [5, -1, 0, 17, 3, 22]
ce_mask = [1.0, 0.0, 1.0, 0.5, 1.0, 1.0]
kl_mask = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
stop_mask = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0]
logp_s = torch.log_softmax(hs @ head.T, -1)
logp_t = torch.log_softmax(ht @ head.T, -1)
p_s, p_t = logp_s.exp(), logp_t.exp()
ce_w, kl_w, st_w = [], [], []
ce_sum = kl_sum = st_sum = torch.zeros((), dtype=F64)
for i in range(n):
    nll1 = float(-logp_t[i, targets[i]]) if targets[i] >= 0 else 0.0
    cw = ce_mask[i] * (1 + gamma * math.tanh(nll1 / 2)) if targets[i] >= 0 else 0.0
    ce_w.append(cw)
    kl_w.append(kl_mask[i])
    st_w.append(stop_mask[i])
    if cw > 0:
        ce_sum = ce_sum - cw * logp_s[i, targets[i]]
    top_lp, top = torch.topk(logp_t[i], topk)
    pt = top_lp.exp()
    rest_t = max(0.0, 1 - float(pt.sum()))
    rest_s = torch.clamp(1 - p_s[i, top].sum(), min=1e-6)
    kl = (pt * (top_lp - logp_s[i, top])).sum()
    if rest_t > 1e-12:
        kl = kl + rest_t * (math.log(rest_t) - torch.log(rest_s))
    kl_sum = kl_sum + kl_mask[i] * kl
    q = min(max(float(p_t[i, stop_tokens].sum()), 1e-7), 1 - 1e-7)
    ps_stop = torch.clamp(p_s[i, stop_tokens].sum(), 1e-7, 1 - 1e-7)
    h = q * (math.log(q) - torch.log(ps_stop)) + (1 - q) * (math.log(1 - q) - torch.log1p(-ps_stop))
    st_sum = st_sum + stop_mask[i] * h
ce = ce_sum / max(1.0, sum(ce_w))
kl = kl_sum / max(1.0, sum(kl_w))
st = st_sum / max(1.0, sum(st_w))
total = ce + lam_kl * kl + lam_stop * st
total.backward()
cases["loss"] = {"n": n, "d": d, "vocab": vocab, "top_k": topk, "stop_tokens": stop_tokens, "kl_weight": lam_kl, "stop_weight": lam_stop,
                 "focal_gamma": gamma, "hidden": flat(hs), "head": flat(head), "teacher_hidden": flat(ht), "targets": targets,
                 "ce_mask": ce_mask, "kl_mask": kl_mask, "stop_mask": stop_mask,
                 "total": float(total), "ce": float(ce), "kl": float(kl), "stop": float(st), "grad_hidden": flat(hs.grad)}

json.dump({"streams": streams, "hidden": hidden, "rows": rows, "slots": slots, "entry_rank": er, "mixer_rank": mr, "eps": EPS,
           "cases": cases}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "loop_bridge_golden.json"), "w"))
print("wrote loop_bridge_golden.json")
