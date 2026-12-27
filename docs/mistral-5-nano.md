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
- To the bit: a replayed step graph and its direct launches; four sequences stepped together and each
  alone; a rewind to either of two marks; a reset; a sequence whose rows grow while it steps.

## Not verified, or not supported

- **The real checkpoint**: not imported, not run. Its quality, speed, memory and long-context
  behaviour are unknown.
- **Memory**: the expert rows alone are about 45 GB as stored. The visit path keeps every weight on
  the device (it has no host expert offload), so the model does not fit a 32 GB card. A 128 GB
  unified-memory machine should hold it; not tried.
- **Written but not exercised on the device**: softmax layers without an indexer under this
  residual, and latent experts stored as BF16 or f32 (the tiny model has neither).
- **Refused by the device engine, by name**: more than 512 experts or top 32, gated experts at hidden
  width, positions, windows, biases or Q/K norms in the attention, a convolution over 16 taps. A
  sequence past 16.7M positions fails when it gets there.
- **Tensor parallelism, speculative decoding, residual steering**: refused or off for this residual.
- **AMD (HIP)**: the new kernels are not in that build.
- **Not done**: the tokenizer (tekken), the chat template, thinking and tool calls, the vision tower,
  the MTP drafter. Text generation needs the tokenizer first.

## First run, later (untried)

The download is 63.3 GB, so check the disk first.

```
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir D:\models\mistral-5-nano
amql-cli encode D:\models\mistral-5-nano --out D:\containers\mistral-5-nano --no-vision
```

Then compare logits for a fixed list of token ids with the vendor implementation, on a machine with
at least 128 GB of memory. `generate` and the server need the tokenizer and chat template above.
