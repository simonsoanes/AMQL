# Neutrino 2 (Fermion's compressed Inkling-2-Mini)

`FermionResearch/Neutrino-2` on Hugging Face (not gated; `config.json` says
`model_type: neutrino2`, `library_name: fermion`). Its card and `NOTICE` say what
it is: `thinkingmachines/Inkling-2-Mini` ([inkling-2.md](inkling-2.md)) with the
weights "modified, compressed and re-encoded" into Fermion's own files: 26.4 B
parameters in 4.8 GB, the experts at about 1.34 bits a weight. The architecture
is unchanged: 24 layers of 2304, 128 experts (top 8, width 1152), layers 6-17
run three times, vocabulary 200,058 (201,024 padded), context 131,072, text only.

So nothing in the runtimes is new or this model's. The work is one import,
`src/Amql.Hf/Neutrino2Import.cs`, which unpacks Fermion's files into an ordinary
looped checkpoint (safetensors under `model.llm.`, the base model's config).
`encode` then reads that directory like Inkling-2-Mini's own, and both runtimes
run the plan they already run.

**Status: prepared, not run.** No weight of the real model has been downloaded
or decoded. The import is tested on a tiny random model written in the same
layout by our own script. What that does and does not show is under
[Verified and unverified](#verified-and-unverified); read it before relying on
any of this.

## Licence

Fermion Community License 1.1 (`LICENSE.md` in the repository; `license: other`),
over an Apache-2.0 base. Read it before use; in outline:

- Free for personal use, research and education, and for organisations under
  US$1M of yearly revenue and of funding (with registration). Larger
  organisations need a commercial licence; they may evaluate for 30 days.
- A derivative, which includes "weights extracted into another format", stays
  under the licence and must carry it and the notice "Powered by Neutrino,
  Fermion Research". An unpacked checkpoint and a container made from it are
  such derivatives: `unpack-weights` copies `LICENSE.md` and `NOTICE` beside
  them; do not publish either without reading the terms.
- §4.1: the model, its outputs and its activations may not be used to train,
  distil or improve a language model that is not itself a derivative.
- Fermion's SDK and runtime are proprietary and are not used here.

## The files

| file | magic | size | what is read |
|------|-------|------|--------------|
| `neutrino-2-server.weights` | `FERMV510` | 4,795,427,584 | every tensor |
| `neutrino-2-mac.weights` | `FV51MAC1` | 4,841,920,896 | the header's config and the rotation tensors (`*.sg.*`, `*.Q.*`; a few MB) |
| `tokenizer.json`, `chat_template.jinja`, `LICENSE.md`, `NOTICE` | | | copied |

Both weight files are needed. The server file stores each matrix rotated
(`W R`, with `R = diag(s) (Qᵀ ⊗ H)`: signs, a small orthogonal factor and a
normalised Hadamard matrix) and does not hold `s` or `Q`: Fermion's runtime
makes them from a seed with code that is not published. The Apple file is a
second encoding of the same quantised model (`source_fv51` in its header) and
lists them as plain tensors, with the base model's full config.

Server file: magic, a `u32` length, the SHA-256 and zlib stream of a JSON
manifest, then 2,203 entries back to back, each with its own SHA-256:

- **Experts** (`L00`..`L23`, `gu::` and `dn::`): trellis-coded. A tile is 576
  weights in `18 × rate` bytes (rate 4 to 8 bits a step, per expert): a circular
  bit string of 144 overlapping 16-bit states, each scrambled into an index of a
  1,024-entry table of four signed bytes with a rotation and four sign flips.
  One F16 scale a row. `gu` holds the gate rows then the up rows; the checkpoint
  interleaves them (`w13_weight`).
- **Attention matrices** (`L<n>.self_attn.*`): 4-bit codes (5-bit for K and V in
  the looped layers) with an F16 scale per 128 (64) columns, the levels being
  the Lloyd-Max levels of a unit normal; some have a rank-32 correction added
  after the rotation is taken off.
- **Vocabulary tables** (`embed`, `head`): a 2-bit tier per token: 4-bit rows,
  3-bit rows, trellis rows, and plain BF16 rows for the last 58 tokens. Rows
  past the unpadded vocabulary are written as zeros, as the base checkpoint's
  adapter expects the padded size.
- **Small tensors** (`side`): norms, queries, convolutions and gates, plain
  (BF16, F32) or at 8 bits with a scale per 64, under transformers' names, which
  the import maps back to the checkpoint's.

## Import

```
amql-cli unpack-weights D:\Models\Neutrino-2\neutrino-2-server.weights ^
    --rotations D:\Models\Neutrino-2\neutrino-2-mac.weights --out D:\Models\Neutrino-2-unpacked
amql-cli encode D:\Models\Neutrino-2-unpacked --out <container> --no-vision
```

- `unpack-weights` checks every entry against the manifest's hash
  (`--no-verify` skips that), refuses any entry, kind or shape it does not know,
  and writes one safetensors file per layer plus `model-base.safetensors` and
  `config.json` (the Apple header's, less `vision_config`, `mtp_config` and
  `quantization_config`, which describe parts these files do not hold).
- `--dtype bf16|f16|f32` is the dtype of decoded matrices (default BF16, the
  base model's own). **The unpacked checkpoint is dense: about 52 GB at BF16.**
  The 4.8 GB form does not survive the import (see gaps).
- `--compare <Inkling-2-Mini dir> [--compare-layers 0,6]` prints the cosine
  between each unpacked attention matrix and the base model's (those are plain
  BF16 in the base checkpoint) and fails when they do not resemble each other.
  This is the first thing to run on the real files: see below.
- `--transpose-q` reads the small orthogonal factor the other way round, for
  the case the comparison shows the documented reading is wrong.

## Verified and unverified

Tested on the CPU only (`Neutrino2ImportTests`, 15 tests; fixture
`tests/Amql.Tests/fixtures/neutrino2-tiny`, made by `make_neutrino2_tiny.py`):

- A tiny random model (6 layers of 576, 3 experts, loop of layers 2-3 run three
  times) written in the server layout with every tensor kind above (all five
  rates, 4- and 5-bit attention with corrections, all four vocabulary tiers,
  both small-tensor forms) unpacks, encodes and gives the logits transformers
  5.24.1 (`inkling2_loop`) gives for the tensors the script's own decoder
  produced: within 2e-3 at F32. The GPU test (`Neutrino2GpuTests`, one sequence)
  is written but has NEVER been run: nothing here is verified on the GPU.
- transformers loaded the script's tensors strictly, so the manifest's
  small-tensor and attention names (taken from the real manifest) are that
  architecture's state-dict names, and the name mapping is complete for it.
- The real server manifest and Apple header (the first 64-128 KB of each file)
  parse, their checksums and sizes agree, and the fixture mimics their entries.
- The published 4-bit levels equal the computed 16-level Lloyd-Max levels to
  3e-8.

Not verified; each could make a real import wrong:

1. **The format description.** Tile decoding, the scramble, the code packing
   and the tier layout follow a third party's description
   (danslo/neutrino2-vulkan, `FORMAT.md`), whose author reports a match with
   Fermion's loader. Our script and our importer were both written from it, so
   their agreement shows consistency, not correctness.
2. **The rotations.** That the Apple file's `sg`/`Q` tensors are the ones the
   server file's matrices were rotated with (same quantised source and bit
   widths; not shown), and which way `Q` is applied.
3. **The 3- and 5-bit levels**, computed as Lloyd-Max levels by analogy with
   the 4-bit ones.
4. Nothing was decoded from real bytes; no speed, memory or quality figure
   exists.

`--compare` against Inkling-2-Mini settles 1 to 3 for the attention matrices
(cosine near 1, not near 0) without running the model; the experts and tables
are then checked by running it (plain prompts, the base model's tests with
`AMQL_TEST_CONTAINER`).

## First run (not planned)

Work on this model was stopped on 2026-12-27 after the import was written; the
download was not permitted and the steps below are untried.

1. Download from `FermionResearch/Neutrino-2`: both `.weights` files,
   `tokenizer.json`, `chat_template.jinja`, `LICENSE.md`, `NOTICE` (9.7 GB).
2. `unpack-weights … --compare D:\Models\Inkling-2-Mini --compare-layers 0,6,23`
   (needs ~52 GB of disk; `--threads` limits its cores).
3. `encode … --no-vision`, then `amql-cli generate` with a plain prompt on the
   CPU and on the GPU, then the server with a `--gpu-memory` limit.
4. Chat template: check that `chat_template.jinja` renders under AMQL's Jinja
   and that the call forms are found by probing (`reasoning_effort` and
   `enable_thinking` are template variables). Not yet tried.

## What AMQL cannot do with it yet

- **Run it at its compressed size.** The runtimes have no op for trellis-coded
  weights or weights under a stored rotation, on the CPU or the GPU, so the
  model runs dense: BF16 needs about 52 GB, more than a 24 or 32 GB card.
  Re-quantising the unpacked experts with the existing encodings
  (`encode --dtype FP4`) is the route to a card-sized container; it is a second
  lossy step on top of Fermion's and is unmeasured. A generic
  "codebook-coded weights under an orthogonal input transform" op would keep
  the 4.8 GB; it is not started.
- **Batched decode on the GPU.** A looped stack runs by visit, one sequence at
  a time (`GpuEngine.BatchRefusal`), as Inkling-2-Mini does. See
  [depth-ops.md](depth-ops.md).
- **The draft head** (`FermionResearch/Neutrino-2-Draft`, format `FERMSPC1`),
  Fermion's KV format, and images (the repository has no vision tower).
- **Training**: untouched.
