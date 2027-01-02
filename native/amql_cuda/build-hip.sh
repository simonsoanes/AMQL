#!/usr/bin/env bash
# build-hip.sh — build the optional GPU backend for AMD GPUs with HIP (ROCm, Linux).
# Requires: ROCm (hipcc, hipBLAS, hipSOLVER) and a host C++ toolchain.
# Produces: native/amql_cuda/bin/libamql_hip.so — the AMD library, with the same
# exports as the NVIDIA one (libamql_cuda.so, build-cuda.sh); AMQL loads the one
# for the GPU it runs on (docs/hip.md).
#
# The build is conditional on its prerequisites: when ROCm, hipBLAS, hipSOLVER
# or an AMD GPU to target is missing, it says which and exits 0 without
# building. Exit code 1 on a compile failure, or on a missing prerequisite
# when AMQL_HIP_REQUIRED=1.
#
# The kernels assume 32-lane warps: wave32 GPUs only (RDNA, gfx10xx and later).
#
# Environment overrides:
#   ROCM_PATH         — the ROCm install (default: /opt/rocm)
#   HIP_ARCH          — offload target(s), e.g. gfx1100 or "gfx1030 gfx1100"
#                       (default: the installed GPU's, from amdgpu-arch / rocminfo;
#                       set it to build on a machine without an AMD GPU)
#   AMQL_HIP_REQUIRED — 1: a missing prerequisite fails the build
#   CLI_OUT           — optional deployment directory (one or more, space-separated)

set -euo pipefail
cd "$(dirname "$0")"

skip() {
    echo "[amql-hip] $1" >&2
    if [ "${AMQL_HIP_REQUIRED:-0}" = "1" ]; then
        echo "[amql-hip] AMQL_HIP_REQUIRED=1: failing." >&2
        exit 1
    fi
    echo "[amql-hip] skipped: the HIP backend was not built."
    exit 0
}

ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
HIPCC="$ROCM_PATH/bin/hipcc"
[ -x "$HIPCC" ] || skip "hipcc not found at $HIPCC: install ROCm, or set ROCM_PATH."
for h in hip/hip_runtime.h hipblas/hipblas.h hipsolver/hipsolver.h; do
    [ -f "$ROCM_PATH/include/$h" ] || skip "$ROCM_PATH/include/$h not found: hipBLAS and hipSOLVER are needed."
done

if [ -z "${HIP_ARCH:-}" ]; then
    # Every AMD GPU in the machine (an APU and a Radeon each get their code).
    HIP_ARCH="$("$ROCM_PATH/bin/amdgpu-arch" 2>/dev/null | sort -u | paste -sd';' - || true)"
    if [ -z "$HIP_ARCH" ]; then
        HIP_ARCH="$(rocminfo 2>/dev/null | grep -o -m1 'gfx[0-9a-f]*' || true)"
    fi
fi
[ -n "$HIP_ARCH" ] || skip "no AMD GPU detected to build for: set HIP_ARCH, e.g. gfx1100."
offload=()
for a in ${HIP_ARCH//;/ }; do offload+=("--offload-arch=$a"); done
# Files and architectures compile in parallel: up to 8 at once; AMQL_HIP_JOBS overrides.
jobs="${AMQL_HIP_JOBS:-$(nproc 2>/dev/null || echo 4)}"
if [ -z "${AMQL_HIP_JOBS:-}" ] && [ "$jobs" -gt 8 ]; then jobs=8; fi
echo "[amql-hip] target: $HIP_ARCH, $jobs jobs at once (set HIP_ARCH to one GPU to build faster)"

mkdir -p bin
# Prebuilt binary first (binary-cache.sh; AMQL_CACHE=0 always builds).
if ROCM_PATH="$ROCM_PATH" ./binary-cache.sh fetch hip "$HIP_ARCH"; then
    fetched=1
else
    fetched=0
fi
if [ "$fetched" = 0 ]; then
"$HIPCC" "${offload[@]}" -O3 -std=c++17 -DAMQL_HIP=1 -x hip -fPIC -parallel-jobs="$jobs" \
    -Wno-unused-result -Wno-ignored-attributes -Wno-unused-value \
    -shared -o bin/libamql_hip.so \
    amql_cuda.cu amql_engine.cu amql_moe.cu amql_vision.cu amql_audio.cu amql_speech.cu amql_graph.cu amql_depth.cu amql_train.cu amql_sparse.cu amql_hyper.cu amql_memory.cu amql_block_draft.cu amql_lora_train.cu amql_gdn.cu amql_ffn.cu amql_teacher.cu \
    -L"$ROCM_PATH/lib" -lhipblas -lhipsolver -lamdhip64 -Wl,-rpath,"$ROCM_PATH/lib"

echo "[amql-hip] built bin/libamql_hip.so (HIP, $HIP_ARCH)"
ROCM_PATH="$ROCM_PATH" ./binary-cache.sh upload hip "$HIP_ARCH" || true
fi

for out in ${CLI_OUT:-}; do
    if [ -d "$out" ]; then
        cp bin/libamql_hip.so "$out/"
        echo "[amql-hip] staged libamql_hip.so into $out"
    fi
done
