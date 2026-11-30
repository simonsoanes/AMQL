# Memory packs: a corpus remembered by the model's own state

A memory pack is knowledge added to a model with no training. The model reads a corpus once, and for every
position the pack keeps the model's own state there (the final-normed hidden state its head reads) and the token
that came next. As the model decodes, its current state looks up the nearest stored states, and the tokens that
followed them are mixed into its next-token distribution (kNN-LM, Khandelwal et al. 2020). Where the model is
somewhere the corpus has been (the same API, the same product, the same fact), the memory says what came next
there; where it is not, the memory is silent. Swapping the pack swaps the knowledge, and no weight changes.

It is the hidden-state form of [n-gram packs](ngram-packs.md). An n-gram keys on the last few tokens, so it knows
exact phrases and nothing else, and it cannot tell which `x.` it is looking at; a state keys on everything the
model has made of the text so far, including what type `x` is.

**Status in one line: built, unit-tested and timed on the CPU; nothing has been measured on a model yet.** The
commands to do that are under [Validating on a model](#validating-on-a-model). Whether a pack helps a given model
on a given corpus is what `memory eval` says, and until it has said so, treat this as a mechanism, not a result.

## Building and inspecting a pack

```bash
# a code base's sources: every .cs file is a document
amql-cli memory build <container> --text src --ext .cs --out mylib.mem --name mylib
# question and answer pairs, JSON lines {"question": ..., "answer": ...}: only the answers are stored
amql-cli memory build <container> --chat --text faq.jsonl --out faq.mem
amql-cli memory info mylib.mem
amql-cli memory eval <container> --pack mylib.mem --text held-out/ --ext .cs --lambda 0.1,0.25,0.5
```

`memory build` runs each document through the GPU engine in windows of `--window` tokens (1024) that overlap by
`--overlap` (128): a later window starts with that much context and stores only the positions after it, so every
stored state saw at least 128 tokens. Documents are read in a shuffled order (`--seed`) because the projection is
fitted on the first `--fit` states (16,384) and should see more than the first file. Before it starts it checks on
the device that the two ways the engine brings a hidden state to the host agree (below). With `--chat`, a line's
question is rendered with the container's chat template as a served request would be (`--think` for a thinking
prompt), then the answer and the end of the turn follow, and only the positions that predict the answer's tokens
are stored: the answer is remembered with its question in view.

## The pack

| What | How | Why |
|---|---|---|
| Key | the state minus the corpus mean, projected onto its top 64 principal directions (`--dim`, a multiple of 16) | below |
| Quantisation | int8, one scale for every dimension (the 99.99th percentile of \|z\| maps to 127) | int8 distance is then plain L2 in units of scale²: no per-dimension weights in the kernel |
| Index | k-means cells, about √count of them, fitted on up to 64 keys a cell; entries stored cell by cell | a lookup scans a few cells, not the pack |
| Next token | the corpus's token stream (a −1 after each document) and, per entry, its position in it | the entry's next token is `corpus[position]`, and what followed is the corpus from there (drafts) |
| Model | width, vocabulary and a hash of the final norm's weights | a pack built on one model is refused on another, including a fine-tune whose final norm moved |

One file, memory-mapped, so nothing is read until it is looked up: `AMQLMEM1`, a JSON header, then 64-byte
aligned sections (mean, projection, centroids, cell starts, keys, positions, corpus). At 64 dimensions an entry
takes 72 bytes (64 of key, 4 of position, 4 of corpus token): a million entries is 69 MB. A pack holds up to about
30 million entries at 64 dimensions (a section is indexed by a 32-bit length).

**PCA rather than a random projection.** A model's final states are far from isotropic: the shared mean and a
handful of very large dimensions carry most of the norm and say little about which state is which. A seeded random
projection to 64 dimensions keeps L2 distances only to within about 1/√64 of the whole norm, which those directions
dominate. Centring and keeping the directions that vary most across the corpus spends every dimension on what tells
states apart. Only the subspace matters (distances do not change under a rotation within it), so it is found by
randomised subspace iteration on the fitted sample, six passes of Xᵀ(XB) and an orthonormalisation, with no
eigendecomposition: seconds on the CPU for a 4096-wide model.

## The lookup

The query state goes through the projection (64 dot products of the model's width), the cells' int8 centroids are
ranked, the `--probes` nearest (8) are scanned with an int8 squared-distance kernel (AVX2: sign-extend 16 bytes to
int16, subtract, `pmaddwd`; Vector128 elsewhere, which is NEON on arm64), and the `k` nearest (32) are kept, ties to
the lower entry. Deterministic, allocation-free after the first call on a thread, and safe from several threads.

`amql-cli memory bench` (a synthetic pack, no model; one thread, as the server looks up; AVX2; this machine with
`AMQL_CORES=4` for the build, an optimised build):

| Entries | Width | Cells scanned | Median | p90 | Of which projecting | Recall at 32 |
|---|---|---|---|---|---|---|
| 1,000,000 | 2560 | 8 of 1000 (~8,000 entries) | 75 µs | 85 µs | 10 µs | 100% (4096 small clusters) |
| 1,000,000 | 2560 | 8 of 1000 | 59 µs | 66 µs | 10 µs | 83.5% (64 large clusters, split across cells) |
| 1,000,000 | 2560 | 32 of 1000 | 143 µs | 170 µs | 10 µs | 100% (64 large clusters) |
| 1,000,000 | 4096 | 16 of 1000 | 133 µs | 231 µs | 26 µs | 100% |

Indexing a million entries took 1.5 s on 4 cores. Synthetic clusters are not a model's states: real recall at 8
probes is to be measured (`memory eval` prints the time per lookup; raise `--probes` if a pack's neighbours look
thin). A Debug build is several times slower (the projection alone is ~500 µs there).

## The mix

`MemoryPrior`: p = (1 − λ)·p_model + λ·p_memory, where p_memory weights each neighbour's next token by
w = exp(−(r − r₁)/T) for a neighbour at distance r and the nearest at r₁. Distances are measured in the pack's
*typical* distance, the median distance from a corpus state to its nearest other one (measured at build time), so
"near" means as near as the corpus is to itself, whatever the model's width; neighbours from several packs are
merged by that measure.

**λ is set per step by how near the nearest is:** the full cap (`--memory-lambda`, 0.25) at or within 1 typical
distance (`Near`), nothing at or beyond 3 (`--memory-far`), linear between. Text the memory knows nothing about is
far from every stored state, and is left alone. **A sure model skips the lookup:** where the model's own top token
already has 0.9 of the probability (`--memory-model-confident`), nothing is looked up, which is most steps.

It is applied in logit space like the n-gram blend: only the memory's tokens move, to
log(exp(logit) + λ/(1 − λ)·p·Z), which leaves every other token's odds as they were. It comes after the n-gram and
copy priors and before the grammar of a tool call or a structured reply, so a constraint still has the last word:
the memory can reweigh the tokens a grammar allows and never choose one it forbids. Forced text is written as it is.

## The hidden state during decode

The engine already has the final-normed state on the device for its drafter, and it copies the logits to pinned
host memory at the end of each captured decode graph. `GpuEngine.KeepHidden` adds, inside the head block of the
same graph, one norm of the rows the head reads (at most 8: a batch step's sequences or a verify's rows) into a
small device buffer and an async copy of it to pinned host memory beside the logits copy. `HostHidden(row)` reads
it as `HostLogits(row)` reads the logits. A prefill's last row goes to a buffer of its own
(`HostPrefillHidden()`), as its logits do, so admitting a prompt does not overwrite the rows running replies have
yet to read. Off by default; the server turns it on, for good, when it first admits a reply that names a memory
pack (changing it drops the captured graphs once). It is a general facility: a probe can read the same rows.
`PrefillHidden(seq, tokens)` gives every position's state of a prefill (the build reads with it). Not on the visit
path (a looped model): there, a request that names a pack gets a 400 saying why.

## Serving

```bash
amql-server ... --memory-pack mylib.mem [--memory-pack faq.mem] [--memory-lambda 0.25] \
    [--memory-model-confident 0.9] [--memory-k 32] [--memory-probes 8] [--memory-far 3]
```

Packs are off for every request unless it names them: `"memory_packs": ["mylib"]` (`[]` or nothing for none), and
`"memory_lambda"` sets the cap for that request (0 to 0.95). A pack built on another model, or a model the GPU
engine does not batch, is refused with a 400. The startup log says what each pack holds and which loaded models it
serves; each reply that used one logs a line such as
`memory: mylib: 41 of 318 steps looked up (277 sure), 12 mixed, mean l 0.061, 3 drafts of 14 tokens`.

**Drafts.** When the reply speculates (it runs alone with a drafter, or drafts from its own context), the step's
neighbours are a source of drafts too: once a token is chosen, the nearest neighbour within the far distance whose
next token was the same one, and what followed it in the corpus, up to 7 tokens or the document's end. Verification
keeps the reply exactly what plain steps would give; a wrong draft costs a row. It is used only when the context
has no suffix match, and only on steps where a lookup happened (a sure step looks nothing up, so drafts nothing).

In AMQL Studio, the server page has a "Memory packs" box (one file per line) beside the n-gram packs, and the
`memory` commands are forms under "9b. Memory Packs".

## Validating on a model

Nothing here has run on a GPU. In order:

```bash
# 1. a pack from a code base the model has not seen, holding some files out
amql-cli memory build <container> --text <repo>/src --ext .cs --out repo.mem --name repo
#    expect: "check: the kept row and the prefilled row differ by at most ~1e-5"; a few MB a 10k tokens
# 2. held-out files of the same code base (not in the pack), and files of an unrelated one
amql-cli memory eval <container> --pack repo.mem --text <repo>/tests --ext .cs --lambda 0.1,0.25,0.5
amql-cli memory eval <container> --pack repo.mem --text <other repo> --ext .cs --lambda 0.1,0.25,0.5
#    expect on the same code base: lower loss and higher top-1 with the memory, mostly at the "near" positions
#    (identifiers, signatures); on the unrelated one: near enough to speak rarely, and loss no worse.
#    If the unrelated loss rises, lower --far; if the near share is tiny, raise it.
# 3. the server
amql-server --model <container> --memory-pack repo.mem
curl .../v1/chat/completions -d '{"model": ..., "memory_packs": ["repo"], "messages": [...]}'
#    expect the log line per reply, and the same reply with "memory_lambda": 0 as without the field.
```

What must be checked on the device, since it was written without one:

- `memory build`'s own check passes: `HostPrefillHidden` (the head block's norm and copy) equals the last row of
  `PrefillHidden` (a separate norm and download).
- A captured decode step with `KeepHidden` on: `HostHidden(i)` for a batch of 2 to 8 equals each sequence's state as
  a prefill of the same tokens gives it, and the logits are unchanged by turning it on (the norm writes into its own
  buffer; the fused-norm head path still reads `_x`).
- The same after a `Verify` of several rows with a drafter on (MTP or projector), and after `Accept` of fewer rows.
- Turning `KeepHidden` on after graphs were captured recaptures them (it drops the graphs and passes).
- The server: a reply with `memory_packs` beside one without, in one batch, both correct; a long prompt admitted
  while a memory reply runs (its prefill must not disturb the running reply's rows); speculation with memory drafts.
- Timing: the step time with `KeepHidden` on, against off (one norm over at most 8 rows and a copy of 8 × width
  floats should not show).

What was not verified: anything on a model or a GPU; recall on real states (only synthetic clusters); whether a
pack helps; the `--chat` rendering against a real chat template; the visit path (refused by design).
