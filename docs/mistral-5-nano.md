# Mistral 5 Nano

`mistralai/NemoChonk-Nano-95B-A7B-Preview` (not gated, 63.3 GB, Mistral-native `params.json`).
Prepared from its public config, tensor names and vendor source only: **the real checkpoint has not
been downloaded, imported or run.** Everything below was checked on a tiny random-weight model of the
same structure (`tests/Amql.Tests/fixtures/nemochonk-tiny`), whose reference logits come from a NumPy
reading of the vendor source, not from vendor code.

## What it is

95B parameters, about 7B active. Hidden 3072, vocabulary 262144, context 1,048,576. The residual is
three parallel streams with learned scalar gates on every read and write. Two kinds of mixer:

- linear attention by the delta rule, 24 heads (key 128, value 64), three writes per token and a
  causal convolution of 4;
- softmax attention without positions, 16 query heads of 256 over one key/value head, in which an
  indexer (4 heads of 128) picks the 2048 keys each token attends to.

FFNs are ungated with a clamped squared ReLU. The expert layers route each token to 10 of 512 experts
(4096 wide, working in a latent width of 768) beside one shared expert. Experts ship as MXFP4.

## How the import describes it

Nothing after the import knows the family. `MistralParamsImport.cs` reads `params.json`; the
container states a multi-stream residual with static gates, linear attention with `delta_steps` and
`gate_before_norm`, a token indexer, the clamped activation and latent-width ungated experts.

## Where it runs

| | |
|---|---|
| CPU | `GenericRuntime.StreamResidual.cs` |
| Device engine | the visit path: `GpuEngine.StreamResidual.cs` over `native/amql_cuda/amql_streams.cu` and existing kernels |

On the device a sequence holds, per layer, either keys, values and indexer keys by position, or the
convolution history and delta-rule state. Rows of an indexed layer are always f32, whatever cache
format is asked for. Weights are held as stored for MXFP4 experts.

## Verified (tiny model only)

- CPU: logits within 2e-3 of the reference, a token at a time equal to the whole prompt
  (`StreamResidualStackTests`).
- Device engine against the CPU path (`StreamResidualGpuTests`, RTX 5090): every position of prompts
  of 5 to 700 tokens and the steps after them; the worst difference seen is 1.5e-5 of the largest
  logit (the test allows 2e-4). Prompts against single steps: 3.4e-5.
- Experts in host memory, read from the container, or divided over device, host and container give
  the all-on-device logits to the bit (`LatentExpertPlacementGpuTests`: prompts of 1 to 700 tokens,
  steps, a batch of four, rewinds; 818 rows in each of 12 placements).
- To the bit: a replayed step graph and its direct launches; four sequences stepped together and each
  alone; a rewind to either of two marks; a reset; a sequence whose rows grow while it steps.

## Not verified, or not supported

- **The real checkpoint**: not imported, not run. Its quality, speed, memory and long-context
  behaviour are unknown.
- **Memory and speed at full size**: see the estimate below; nothing of it was measured. The choice of
  place on a unified-memory machine (device, else container) was not run either.
- **Written but not exercised on the device**: softmax layers without an indexer under this
  residual, and latent experts stored as BF16 or f32 (the tiny model has neither).
- **Refused by the device engine, by name**: more than 512 experts or top 32, gated experts at hidden
  width, positions, windows, biases or Q/K norms in the attention, a convolution over 16 taps. A
  sequence past 16.7M positions fails when it gets there.
- **Tensor parallelism, speculative decoding, residual steering**: refused or off for this residual.
- **AMD (HIP)**: the new kernels are not in that build.
- **Not done**: the tokenizer (tekken), the chat template, thinking and tool calls, the vision tower,
  the MTP drafter. Text generation needs the tokenizer first.

## Where the experts go

The expert stacks (one `up` and one `down` a layer) are placed last, each on the device while it fits
beside a reserve, then in pinned host memory while the host keeps its own reserve (the larger of 8 GiB
and an eighth of its memory), then left in the container and read through its memory map. The rules,
options and status fields are the ordinary experts'
([Expert stacks that do not fit](gpu-performance.md#expert-stacks-that-do-not-fit)).

**Estimate for the real model, not a measurement.** It assumes 26 expert layers (45 GB over 1.71 GB a
layer) and an RTX 5090 with 30 GiB free beside a 128 GB host. An expert is 3.34 MB (two matrices of
4096 x 768 at 4 bits and a scale byte per 32), a layer's two stacks 1.71 GB, all of them 44.5 GB.

| | Device | Host (pinned) | Container |
|---|---|---|---|
| Everything on the device | about 63 GB: does not fit | | |
| Device and host | about 27 GB: at most 18.8 GB of dense weights, 1.7 GB of staging, 6.8 GB of experts (8 stacks of 52) | about 37.6 GB | |
| The same with 47 GB of the host free | the same | about 33 GB | about 5 GB |
| `AMQL_EXPERTS=disk` | about 20.5 GB | 64 MB buffer | 44.5 GB |

The device figures leave out the 4 GiB reserve, which caches and scratch use. A token picks 10 experts
in each layer: 869 MB for 26 layers if none is on the device, about 735 MB with 8 stacks there. At
50 GB/s over PCIe 5.0 x16 that is 15 to 17 ms a token for the copies alone, so under about 65 tokens a
second whatever the rest costs. From a 7 GB/s drive with nothing in the page cache it is about 120 ms a
token. A prompt chunk of 52 tokens or more copies a host stack whole (1.71 GB a layer, about 0.9 s for
the model), so long chunks matter.

## First run, later (untried)

The download is 63.3 GB, so check the disk first.

```
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir D:\models\mistral-5-nano
amql-cli encode D:\models\mistral-5-nano --out D:\containers\mistral-5-nano --no-vision
```

Then compare logits for a fixed list of token ids with the vendor implementation, which needs a machine
with at least 128 GB of memory; the device engine should load it on a 32 GB card with its experts in host
memory. `generate` and the server need the tokenizer and chat template above.
