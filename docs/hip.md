# AMD GPUs (HIP / ROCm)

The GPU backend in `native/amql_cuda` builds for AMD GPUs with HIP as well as for NVIDIA GPUs
with CUDA. Both builds use the same sources and produce the same library, `amql_cuda.dll` or
`libamql_cuda.so`, with the same C ABI. The managed side (`CudaShim`, `GpuEngine`,
`CudaBackend`) loads whichever one is there and needs no changes. A checkout builds one or the
other. To see which one is loaded, call `amql_gpu_backend()`: it returns `"cuda"` or `"hip"`.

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
override it, for example `gfx1030` or `gfx1030;gfx1100`. The script then copies `amql_cuda.dll`
into `bin\win-x64\Release`, with the HIP runtime libraries and rocBLAS's kernel library folder,
because the SDK's `bin` folder is not on `PATH`.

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

The engine uses device 0, as it does under CUDA. On a laptop with an APU and a discrete Radeon,
HIP usually lists the integrated GPU first. `hipInfo` shows the order. To run on the discrete
GPU, hide the other one before starting AMQL:

```
set HIP_VISIBLE_DEVICES=1
```

### Checking a build

`gpu_smoke.cpp` loads the built library and compares several exports against CPU references:
- the f32 GEMM
- NVFP4 products for one row and for a prompt's rows
- RMSNorm
- the f64 Cholesky solve

To build and run it:

```
clang++ -O2 -std=c++17 gpu_smoke.cpp -o bin\gpu_smoke.exe
cd bin && gpu_smoke
```

### Linux

```
ROCM_PATH=/opt/rocm native/amql_cuda/build-hip.sh
```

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
