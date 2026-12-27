# NVIDIA Dory 2 (`model_type: dory2`)

Checkpoint: `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (4.1 B parameters, text only, 262,144 context).
The import (`src/Amql.Hf/Dory2.cs`) is the only code that knows the family. It writes a graph of generic parts:

- **Single-branch layers** (`BranchLayers`): each layer is one pre-norm and one branch (softmax attention without positions, a delta-steps mixer, or a squared-ReLU FFN).
- **Delta-steps mixer** (`delta_steps`): several delta-rule writes per token on a decayed state, one read, a gated group norm (`DeltaStepsKernel`, device form in `native/amql_cuda/amql_streams.cu`).
- **State loop with pass conditioning** (`StateLoopSurface`): a run of layers repeated on a carried state; each pass conditions the norms, a low-rank adapter and the branch gates. `--loop-iterations N` sets the passes (1 to the checkpoint's maximum).

Both engines run it: the CPU row path (`GenericRuntime.Branches.cs`) and the device engine's visit path (`GpuEngine.Branches.cs`, `native/amql_cuda/amql_branch.cu`).

```
amql-cli encode D:\Models\NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --out D:\Models\AMQL\dory2-4b-bf16
amql-cli --gpu-memory 14 --loop-iterations 2 generate D:\Models\AMQL\dory2-4b-bf16 --prompt "..." --chat --steps 64
```

Verified: tiny random model against a float64 re-implementation of the vLLM reference source (1 to 4 passes); device engine against the CPU path (prompt in chunks, steps, reset); the real checkpoint gives the same greedy tokens on both engines.

Not verified or not done: logits against NVIDIA's own executed code (the reference needs Linux, a GPU and triton); the NVFP4 checkpoint; the `last_loop` cache mode (refused at import); a loop count per request; loop-draft speculative decoding; thinking and tool calls through the server; training (refused).
