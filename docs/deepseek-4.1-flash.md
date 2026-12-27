# DeepSeek 4.1 Flash

`deepseek-ai/DeepSeek-V4.1-Flash-1214` (MIT, not gated, 510.3 GB in 48 shards). **The real checkpoint
has not been downloaded, encoded or run.** Its config, tokenizer file, vendor source and the headers of
all 48 shards were read; everything that computes was checked on a tiny random-weight model of the same
structure (`tests/Amql.Tests/fixtures/deepseek-v41-tiny`).

## What it is

40 layers, hidden 5120, vocabulary 129,280, context 1,048,576.

- **Residual**: four parallel streams. At every sub-block a projection of the streams gives what to read,
  how to write, and a 4 x 4 mix made doubly stochastic by 20 Sinkhorn rounds.
- **Attention**: one key/value latent of 512 a token, read by all 64 heads. A token sees the last 128
  tokens and at most 512 entries of a compressed memory. Four layers make memories (2, 8 and 14 pool pairs
  of tokens, 20 keeps every token), eight layers choose the entries, the rest reuse a choice.
- **Experts**: 384 a layer, 6 a token, 2304 wide, beside one shared expert; a clamped SwiGLU.
- **N-grams**: at layers 1 and 14 the last 2, 3 and 4 tokens are hashed into tables of 384 million rows
  of 256 (101.5 GB each).
- **Precision**: FP8 weights, MXFP4 experts, and activations rounded to FP8 before every product with such
  a weight. The window is kept on an FP8 grid, the memories and their keys on FP4 grids.

## How the import describes it

`src/Amql.Hf/DeepseekV41.cs` and `NgramTokenClasses.cs` know the family; nothing after them does. The
container states `stream_mix`, `window_memory`, `activation_quant`, the routing and gate policies, and
options on the existing n-gram embedding. Weights keep their stored form (FP8 as MXFP8, experts as MXFP4).
A config value or tensor the import does not model is refused by name.

## Where it runs

| | |
|---|---|
| The walk over the layers, one for both | `WindowMemoryForward.cs` |
| CPU | `GenericRuntime.WindowMemory.cs` |
| Device engine | `GpuEngine.WindowMemory.cs` over `native/amql_cuda/amql_window_memory.cu` and existing kernels |

On the device the n-gram rows are hashed and read from the container by the host and uploaded, so the
tables take no device or pinned memory. Steps are not captured as graphs. Products whose input is not
already on the FP8 grid keep f32 inputs.

## Verified (tiny model only, RTX 5090)

- **Reference**: the golden is the vendor's released `model.py` and `engram.py`, run on the CPU in f32 with
  six of its compiled kernels transcribed to plain PyTorch (`fixtures/make_deepseek_v41_tiny.py` says which).
  Those six are a reading of the vendor's code, not the code.
- CPU and device against it: the same memory entries and the same experts at every layer and position;
  logits within 0.007, which is also how far the vendor's code is from itself between one pass and steps.
- Device against CPU: prompts of 150 tokens in one chunk, in chunks of 7 and a token at a time, within 7e-6.
  Two of the four prompts reach a value exactly halfway between two FP8 values, which the two paths round
  apart; their logits differ from there on. Every operation of those two passes was therefore also run on
  both from identical inputs: roundings, selections and routing are equal, the rest within 2e-6.
- Batches of 6 sequences equal to the lone steps, to the bit; two marks and rewinds; reset; experts on the
  device, in host memory and read from the container, with equal logits.
- The n-gram token classes made from the real `tokenizer.json` equal the vendor's for all 129,280 ids, and
  the import maps every tensor of the 48 real headers.

## Not verified, or not supported

- **The real model**: quality, speed, memory and long context are unknown. The kernels have not run at
  its sizes, except the selection (32 heads of 128, 512 of 40,000 entries).
- **Refused by the device engine, by name**: more than 8 streams, 2048 experts or 128 a token; expert
  widths not in blocks of 32; an n-gram convolution on this residual; steering, taps and calibration.
  As for every plan run by visits: forks, verifies and drafts, marks saved outside the device, profiles.
- **Tensor parallelism** over several GPUs or nodes: refused.
- **AMD (HIP)**: the new kernels are not in that build.
- **Not done**: the vision tower and the 3 draft layers (left out at encode); a check of the tokenizer and
  of the chat format (the vendor's `encoding/encoding.py` is the authority, its Jinja template only a
  reference); thinking; tool calls; any drafter.

## Memory

**Estimates from tensor sizes and buffer shapes. Nothing here was measured.**

| Part | Size |
|---|---|
| Weights that must be on the device (all but experts and tables, with embedding and head) | about 10 GB |
| Experts | 288.8 GB: 7.2 GB a layer, 18.8 MB an expert |
| N-gram tables | 203 GB, read from the container a row at a time |
| Staging, when some experts are off the device | 7.2 GB |
| Prompt scratch | under 1 MB a row: about 1 GB at 1024 rows, 3 to 4 GB at 4096 |
| A sequence | 40 MB, and 6.4 KB a token: 0.8 GB at 128K, 6.7 GB at 1M, up to twice that after growing |

No single GPU holds the experts, so some of them live in pinned host memory, and past that in the
container ([Expert stacks that do not fit](gpu-performance.md#expert-stacks-that-do-not-fit)). The engine
keeps an eighth of the device free for scratch and sequences.

| GPU | Layers' experts on the device | Host memory pinned | Experts copied a token |
|---|---|---|---|
| 96 GB | about 9 of 40 | about 224 GB | 3.5 GB |
| 141 GB | about 14 | about 188 GB | 2.9 GB |
| 180 GB | about 19 | about 152 GB | 2.4 GB |
| any, `AMQL_EXPERTS=disk` | none | 64 MB | 4.5 GB, from the page cache or the drive |

At 50 GB/s over PCIe 5.0 x16 the copies alone cost 48 to 70 ms a token, so expect no more than about 14 to
20 tokens a second on one sequence. A prompt chunk copies each host layer whole (about 0.15 s a layer), so
long chunks matter: `AMQL_PROMPT_CHUNK=4096`.

**A machine to rent**: one NVIDIA GPU of 96 GB or more, 384 GB of RAM (256 GB works with part of the
experts read from the container), and 1.1 TB of fast NVMe: 510 GB for the checkpoint, 502 GB for the
container. The checkpoint can go once the container verifies.

## First run on a real machine (untried)

1. Build. On Linux `native/amql_cuda/build-cuda.sh` targets the installed GPU. The kernels were built and
   tested for `sm_120a` only; on another architecture run the tests first:
   `dotnet test tests/Amql.Tests --filter "FullyQualifiedName~WindowMemory"`.
2. Download and encode. Both leave-out options are needed: the encode refuses the tensors otherwise.

   ```
   hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/ds41
   amql-cli encode /data/ds41 --out /data/ds41-amql --no-vision --no-mtp
   amql-cli verify /data/ds41-amql
   ```
3. A first token from raw ids, before any chat text. Take the ids from the vendor's `encoding.py` and
   tokenizer. Read the engine's report of where the experts went.

   ```
   AMQL_PROMPT_CHUNK=4096 amql-cli generate /data/ds41-amql --tokens <ids> --steps 16
   ```
4. Judge it: plain English prompts should continue sensibly at temperature 0. Fluent text that ignores
   the prompt points at the memory or the n-grams; noise points at weights or rounding. For numbers, compare
   logits for the same ids with the vendor's code, which needs a machine that holds the whole model.
5. Then a prompt over 128 tokens (the memories start to matter), one over 16,384 (the candidate blocks
   start to leave entries out), and a long one while watching device memory.

If it runs out of device memory, raise `AMQL_GPU_RESERVE_GB`; if out of host memory, `AMQL_EXPERTS=disk`.
