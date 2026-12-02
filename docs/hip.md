# AMD GPUs (HIP / ROCm)

The GPU backend in `native/amql_cuda` builds for AMD GPUs with HIP as well as for NVIDIA GPUs
with CUDA. Both builds use the same sources and the same C ABI, and each has its own library:

| GPU | Windows | Linux | Built by |
|-----|---------|-------|----------|
| NVIDIA | `amql_cuda.dll` | `libamql_cuda.so` | `build-cuda.cmd` / `build-cuda.sh` |
| AMD | `amql_hip.dll` | `libamql_hip.so` | `build-hip.cmd` / `build-hip.sh` |

A machine can have both. AMQL loads only the library for the GPU it runs on, when it first needs
it (see [Choosing the GPU](#choosing-the-gpu)), so an AMD machine never loads the CUDA runtime
and the other way round. `amql_gpu_backend()` returns `"cuda"` or `"hip"`.

## Building

### Windows

Install:

- the **AMD HIP SDK for Windows**, which provides hipcc, hipBLAS, hipSOLVER and rocBLAS and sets
  `HIP_PATH`
- **Visual Studio's "Desktop development with C++" workload**, for MSVC and a Windows SDK.
  HIP's clang uses the MSVC headers and libraries on Windows.

Then run:

```
native\amql_cuda\build-hip.cmd
```

The script reads the GPU's architecture from `amdgpu-arch` or `hipInfo`. Set `HIP_ARCH` to
override it, for example `gfx1030` or `gfx1030;gfx1100`; with several AMD GPUs (an APU and a
Radeon) it builds for all of them. Files and architectures compile in parallel, up to 8 at once
(`AMQL_HIP_JOBS` sets the number); building for the one GPU you use (`HIP_ARCH=gfx1032`) halves
the work on such a laptop. The script then copies `amql_hip.dll` into
`bin\win-x64\Release`. The HIP runtime is not copied: when AMQL picks an AMD GPU it finds the
HIP SDK through `HIP_PATH` (which the SDK's installer sets), or else the newest
`C:\Program Files\AMD\ROCm\<version>`, and loads hipBLAS and hipSOLVER from its `bin` folder.

The build only runs when its prerequisites are present. If the HIP SDK (with hipBLAS and
hipSOLVER), MSVC, the Windows SDK or an AMD GPU to target is missing, the script names the
missing piece, builds nothing and exits 0. A machine without them builds the rest of AMQL as
before, and the managed side runs on the CPU, or on CUDA where that is built. Set
`AMQL_HIP_REQUIRED=1` to make a missing prerequisite fail the build, as CI would want. To build
without an AMD GPU in the machine, set `HIP_ARCH`.

The script calls the SDK's `clang.exe` directly, because `hipcc.exe` drops the quotes from paths
under `C:\Program Files`. It also works around two mismatches between MSVC 14.5x and the clang 21
in HIP SDK 7.2:
- the STL's demand for a newer clang (`_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`)
- `<cmath>`'s `constexpr` classifiers, which collide with the SDK's device declarations
  (`-fno-cuda-host-device-constexpr`)

### Choosing the GPU

`amql-cli gpus` lists every GPU AMQL can use, with its id, and marks the one it picks:

```
> amql-cli gpus
amd:0  AMD Radeon(TM) Graphics (gfx1035, 0.5 GiB, integrated)
amd:1  AMD Radeon RX 6800S (gfx1032, 8 GiB, dedicated)  ← default
```

Without a choice AMQL picks an NVIDIA GPU if there is one, else an AMD GPU, else the CPU. Among
GPUs of the same maker it prefers a dedicated GPU to an integrated one, then the one with the most
memory. The AMD library is not loaded at all when an NVIDIA GPU is found.

To pick another GPU:

| Where | How |
|-------|-----|
| amql-cli, amql-server | `--gpu-device amd:0` (or `nvidia`, `amd`, `nvidia:1`, …) |
| the environment | `AMQL_GPU_DEVICE=amd:0` |
| AMQL Studio | the server page's GPU list beside "Use the GPU", and the Tools page's Device list |

`nvidia` and `amd` mean that maker's preferred GPU. A GPU that is asked for and cannot be used
(not there, or its library is not built) stops the run with the reason, instead of falling back to
the CPU. `--cpu` still runs on the CPU. `amql-cli gpus --json` gives the same list to scripts;
Studio reads it, so it never loads a GPU runtime itself.

`HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` still hide GPUs from their runtimes, and the ids
then count only the GPUs left visible.

### Checking a build

`gpu_smoke.cpp` loads the built library and compares several exports against CPU references:
- the f32 GEMM
- NVFP4 products for one row and for a prompt's rows
- RMSNorm
- the f64 Cholesky solve

To build and run it:

```
clang++ -O2 -std=c++17 gpu_smoke.cpp -o bin\gpu_smoke.exe
cd bin && gpu_smoke amql_hip.dll 1
```

The arguments are the library (by default `amql_cuda`, else `amql_hip`, beside the program) and
the GPU's ordinal within that library (default 0). It lists that library's GPUs first. On Windows
put the HIP SDK's `bin` folder on `PATH` first, since the test does not look for the runtime as
AMQL does.

### Linux

```
ROCM_PATH=/opt/rocm native/amql_cuda/build-hip.sh
```

It writes `bin/libamql_hip.so`, which finds ROCm's libraries through its rpath, and
`scripts/publish-linux.sh` copies it beside `amql-server` with `libamql_cuda.so`.

It skips in the same way when ROCm, hipBLAS, hipSOLVER or a target GPU is missing.
`AMQL_HIP_REQUIRED=1` makes that an error here too.

## Which GPUs

The kernels assume a 32-lane warp: they use `threadIdx.x & 31`, shuffle offsets up to 16, and
32-bit ballots. On AMD that means wave32, so the backend targets **RDNA**: gfx10xx (RX 6000),
gfx11xx (RX 7000) and gfx12xx (RX 9000). A wave64 target such as CDNA or Instinct (gfx9xx) is
refused at compile time.

The GPU also needs hipBLAS and rocBLAS kernels for its architecture. The HIP SDK for Windows
ships those for only some GPUs; check AMD's support table for your architecture.

## What differs from the CUDA build

`amql_gpu.h` is the only place that knows the platform. Under CUDA it includes the CUDA headers.
Under HIP it maps:

| CUDA | HIP build |
|------|-----------|
| CUDA runtime, graphs, events, streams | HIP runtime equivalents |
| cuBLAS (`GemmEx`, batched, `Sgemm`, …) | hipBLAS (`HIPBLAS_V2` types) |
| cuSOLVER Dn (`potrf`, `potrs`) | hipSOLVER's Dn compatibility API |
| TF32 compute and math modes | exact FP32 (no TF32 on these GPUs) |
| `cuda_fp8.h` / `cuda_fp4.h` conversions | software E4M3 and E2M1, rounding to nearest even with satfinite, like the intrinsics |
| `__shfl_*_sync`, `__ballot_sync` | HIP's `__shfl_*` and `__ballot` (no mask) |
| programmatic dependent launch (`cudaLaunchKernelEx`, `griddepcontrol`) | an ordinary `<<<>>>` launch; `pdl_*` are no-ops |
| `prefetch.global.L2` | no-op |
| `cp.async` | a plain 16-byte copy (every wait is then satisfied) |
| `mma.sync.m16n8k16` (tiled attention, `amql_depth.cu`) | the same fragment layout, computed with shuffles and FMAs |
| cuBLASLt NVFP4 GEMM | unavailable: `nvfp4_tensor_core_gemm` returns "fall back" and NVFP4 products take the FP16 tile path |

Two differences in behaviour:

- **Unified memory.** The CUDA build treats an integrated GPU as one that reads host memory
  directly, as on Grace-Hopper and GB10, and skips its copies. An AMD APU on Windows cannot do
  that, so the HIP build counts a device as unified only when it reports pageable memory access
  (`hipDeviceAttributePageableMemoryAccess`).
- **Solver kernels.** rocSOLVER in HIP SDK 7.2 for Windows has no kernels for some GPUs, among
  them gfx1032 (RX 6600–6800S) and gfx1035 (Radeon 680M). Its calls then launch nothing but still
  report success. The HIP build checks that each `potrf`/`potrs` call launched, so the Cholesky
  and GPTQ exports return an error and their callers fall back, rather than reading their inputs
  back as answers.

Kernels whose dynamic shared memory is larger than the GPU's LDS (64 KiB per workgroup on RDNA)
fail to launch. They return an error the way they do on an NVIDIA GPU with less shared memory,
and the caller falls back.
