# Optimiser benchmark — the AMQL family on one GPU, one protocol

2026-12-25, RTX 5090 (31 GiB), Qwen3.5-0.8B, `amql-cli` built from `main` @ `7afc5e3f`
(Release, with the CUDA training kernels of the same build). One protocol, five optimisers,
run back to back on an otherwise idle GPU; every number below is from the runs' own
`train.log.jsonl`, not estimated.

## Protocol

The published screening's settings ("the Sven protocol"), so these runs are comparable with
`docs/rowan.md` and the CHANGELOG table:

```
amql-cli train containers/qwen3.5-0.8b --device cuda --gpu-memory 26 --threads 4
  --patch-only --freeze embedding
  --data bin/sven-compare/data/train.txt --eval bin/sven-compare/data/eval.txt
  --steps 60 --warmup 5 --batch 2 --accumulate 4 --seq-len 512 --eval-every 20
  --seed 1234 --optimizer <adamw|rowan|sven|soap-muon|sgd> [--lr ... --min-lr ...]
```

- 498,113,344 of 752,393,024 weights trained (319 tensors, embedding frozen); 787 training
  windows (4096 tokens a step), 110 held-out sequences; cosine schedule; seed 1234; f32 with
  layer recomputation; `--gpu-memory 26` (the cap never binds — no run needed the host).
- Rates: **AdamW and Rowan at `--lr 1e-5 --min-lr 1e-6`** (the drop-in comparison the published
  table used). **Sven, SOAP-Muon and SGD at their own defaults** — Sven 0.1 (min-lr 0.01, no
  clipping, one condition per micro-batch), SOAP-Muon the trainer's 1e-5 with its own betas
  0.95/0.98, SGD the trainer's 1e-5. Each run logs the lr it actually used; the table below
  reports it.
- Harness: `bin/optimiser-bench/run-bench.ps1` (the five runs, one after another) and
  `bin/optimiser-bench/parse-bench.py` (metrics from the logs). Raw runs, checkpoints and
  patches stay in `bin/optimiser-bench/<name>/`; nothing here is committed.

## What each run cost and what it learned

| | AdamW | Rowan | Sven | SOAP-Muon | SGD |
|---|---:|---:|---:|---:|---:|
| lr used (first → last) | 2e-6 → 1e-6 | 2e-6 → 1e-6 | 0.02 → 0.01 | 2e-6 → 1e-6 | 2e-6 → 1e-6 |
| Median step | **1.082 s** | **1.084 s** | 1.231 s | 1.568 s | **1.078 s** |
| First step | 1.088 s | 1.084 s | 1.255 s | 5.066 s | 1.082 s |
| Throughput | 3,787 tok/s | 3,777 tok/s | 3,326 tok/s | 2,612 tok/s | 3,800 tok/s |
| Trainer peak (memory log) | 9,006 MiB | **7,111 MiB** | 12,806 MiB | 10,468 MiB | **5,205 MiB** |
| Device used (peak) | 11,534 MiB | 9,638 MiB | 15,334 MiB | 13,136 MiB | 7,734 MiB |
| Held-out @ 0 / 20 / 40 / 60 | 3.746 / 3.097 / 2.999 / **2.9674** | 3.746 / 3.104 / 3.003 / **2.9652** | 3.746 / 3.310 / 3.217 / 3.1860 | 3.746 / 3.069 / 2.956 / **2.9118** | 3.746 / 3.744 / 3.742 / 3.7415 |
| Training loss @ 60 | 3.0110 | 3.0063 | 3.2265 | 2.9665 | 3.7132 |
| Optimiser state on disk | 3.98 GB | **2.00 GB** | none | 5.17 GB | none |
| Checkpoint write | 5.5 s | 4.4 s | 1.3 s | 5.1 s | 1.3 s |
| Wall time (60 steps) | 98.4 s | 98.3 s | 104.7 s | 135.9 s | 95.3 s |

Every run finished (`finished`, exit 0), the held-out loss starts at the same 3.7460 for all
five (same seed, same data order), and the weight patch is 1.99 GB (319 tensors) in every run —
the patch carries the trained weights, not the optimiser state.

## Training loss along the way

Training loss at the sampled steps (held-out in the row below):

| Step | AdamW | Rowan | Sven | SOAP-Muon | SGD |
|---|---:|---:|---:|---:|---:|
| 1 | 3.6872 | 3.6872 | 3.6872 | 3.6872 | 3.6872 |
| 5 | 3.4138 | 3.4413 | 3.4955 | 3.5294 | 3.7578 |
| 10 | 3.2039 | 3.1970 | 3.4161 | 3.2398 | 3.6437 |
| 20 | 3.0352 | 3.0192 | 3.2187 | 3.0047 | 3.6518 |
| 30 | 3.2734 | 3.2721 | 3.4937 | 3.2580 | 3.9053 |
| 40 | 3.0481 | 3.0549 | 3.2769 | 2.9929 | 3.7544 |
| 50 | 2.9138 | 2.9167 | 3.1770 | 2.8257 | 3.6533 |
| 60 | 3.0110 | 3.0063 | 3.2265 | 2.9665 | 3.7132 |

Held-out (110 sequences, every 20 steps):

| Step | AdamW | Rowan | Sven | SOAP-Muon | SGD |
|---|---:|---:|---:|---:|---:|
| 0 | 3.7460 | 3.7460 | 3.7460 | 3.7460 | 3.7460 |
| 20 | 3.0973 | 3.1042 | 3.3098 | 3.0689 | 3.7436 |
| 40 | 2.9985 | 3.0025 | 3.2166 | 2.9559 | 3.7420 |
| 60 | 2.9674 | 2.9652 | 3.1860 | **2.9118** | 3.7415 |

## What the numbers say

**Rowan is the drop-in win it claims to be.** At 1e-5 it matches AdamW's held-out loss
(2.9652 vs 2.9674 — a hair better, within one seed's noise) at the same step time (1.084 vs
1.082 s), with **half the optimiser state on disk (2.00 GB vs 3.98 GB)** and **1.9 GiB less
device memory** (9,638 vs 11,534 MiB). It steps 186 matrix weights with one row-wise moment
each plus AdamW on the other 133. This reproduces the published screening's conclusion
(2.966 vs 2.969, 2.00 vs 3.98 GB) on a fresh build; the small differences are day-to-day
(build, GPU state), not protocol.

**SOAP-Muon learns best here, and costs the most.** Held-out 2.9118 — 0.055 better than
AdamW at the same lr — but 1.568 s a step (45% slower), a 5.07 s first step (basis building
and Newton-Schulz warm-up), the largest state (5.17 GB: AdamW's moments plus 1.43 GiB of SOAP
bases, refreshed every 10 steps at ~0.58 s a refresh), and the longest wall time (135.9 s).
It is the "spend compute and disk for quality" option; whether 0.055 nats is worth 45% slower
steps depends on the run.

**Sven is the memory-hungry one at this batch shape.** Its state is (2 + B)·4 bytes a parameter
with B = `--accumulate` = 4, so 24 bytes against AdamW's 16: trainer peak 12,806 MiB, device
15,334 MiB — the most of the five. Steps are 14% slower (1.231 s) and the held-out loss is
well behind (3.186 vs 2.967). It keeps no optimiser file at all (checkpoint writes in 1.3 s),
which is its one advantage here. At its own rate 0.1 it does not catch up within 60 steps;
the archived screening (`bin/sven-compare/sven-0.1`) agrees — 3.18596 held-out, reproduced to
the fourth decimal by this run.

**SGD at the trainer's default 1e-5 does not learn.** Held-out moves 3.7460 → 3.7415 in 60
steps and the training loss oscillates around 3.7; the rate is orders of magnitude below what
plain SGD needs on this model. An exploratory run at 1e-3 (`bin/optimiser-bench/sgd-1e-3`,
same protocol) does learn — held-out 3.7460 → 3.5771 (20) → 3.5135 (40) → 3.4995 (60), at
1.07 s a step and the same 5,205 MiB — but a hundred times the rate still leaves it far
behind the adaptive optimisers at 1e-5 within 60 steps. It is nevertheless the cheapest run:
no state, 5,205 MiB trainer peak, 1.078 s a step — the floor every other optimiser is
measured against.

**Reproducibility.** The AdamW run reproduces the archived 2026-12-20 `adamw-1e-5` screening
run exactly at step 60 (held-out 2.9674, training loss 3.0110 — identical to four decimals),
and the Sven run reproduces `sven-0.1` (3.1860 vs 3.18596). Same seed, same data, same
protocol; the trainer is deterministic run-to-run here.

## Caveats

- One seed, 60 steps, one corpus (the frozen Sven files), embedding frozen, f32 with
  recomputation. This screens the family; it does not rank it for any one workload.
- The published screening's "21.4 / 22.7 GB GPU peak" were device-wide figures from runs whose
  artefacts are no longer on disk, measured while other workloads held memory; today's
  device-wide peaks are 9.6 / 11.5 GiB with ~2.6 GiB held by desktop apps. The invariant is
  the delta (Rowan ~1.9 GiB under AdamW) and the state files, which match to the byte
  (2.00 vs 3.98 GB).
- Sven's step records carry its conditioned update norm in `gradNorm` (max 0.362), not the raw
  gradient norm the others report (~8–21); the two are not directly comparable.
- SOAP-Muon's first step (5.07 s) is basis construction; steady state is 1.568 s.