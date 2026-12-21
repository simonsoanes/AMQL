#!/usr/bin/env bash
# build-micro.sh - build the micromodel GPU library (libamql_micro.so), apart from amql_cuda.
# Requires: CUDA Toolkit (nvcc), GCC.
# Produces: native/amql_micro/bin/libamql_micro.so (CUDA runtime linked statically; no cuBLAS, no amql_cuda)
# One small source: a build takes seconds per architecture, so there is no binary cache.
#
# Environment overrides (as build-cuda.sh):
#   CUDA_ROOT  - the CUDA Toolkit (default: /usr/local/cuda)
#   CUDA_ARCH  - one SM architecture, e.g. sm_121 (default: a fat binary for sm_75 ... sm_121 plus PTX)
#   AMQL_MICRO_NATIVE=1 - build for this machine's GPU only (nvidia-smi), unless CUDA_ARCH is set
#   CLI_OUT    - deployment directories (space-separated): the library is copied there

set -euo pipefail
cd "$(dirname "$0")"

CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda}"
for candidate in "$CUDA_ROOT" /usr/local/cuda-13 /opt/nvidia/hpc_sdk/Linux_aarch64/*/cuda; do
    if [ -x "$candidate/bin/nvcc" ]; then CUDA_ROOT="$candidate"; break; fi
done
if [ ! -x "$CUDA_ROOT/bin/nvcc" ]; then
    echo "[amql-micro] nvcc not found: set CUDA_ROOT." >&2
    exit 1
fi

if [ -z "${CUDA_ARCH:-}" ] && [ "${AMQL_MICRO_NATIVE:-0}" = 1 ]; then
    # This machine's GPU only (a node building for itself, e.g. the server's self-update):
    # compute_cap is "12.1" on GB10 (DGX Spark), "12.0" on RTX 50-series.
    cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' .' || true)"
    if [[ "$cap" =~ ^[0-9]+$ ]]; then CUDA_ARCH="sm_${cap}"; fi
fi
if [ -n "${CUDA_ARCH:-}" ]; then
    gencode=(-arch="$CUDA_ARCH")
else
    # A fat binary of every architecture in the list this toolkit can build (CUDA 13 builds sm_75 and up
    # only; CUDA 12 before 12.8 lacks sm_100/120/121), plus PTX
    # of the newest for GPUs after it.
    known="$("$CUDA_ROOT/bin/nvcc" --list-gpu-arch 2>/dev/null | tr -d '\r' || true)"
    gencode=()
    newest=""
    for sm in 75 80 86 89 90 100 120 121; do
        if [ -z "$known" ] || grep -qx "compute_$sm" <<<"$known"; then
            gencode+=(-gencode "arch=compute_$sm,code=sm_$sm")
            newest="$sm"
        fi
    done
    if [ -z "$newest" ]; then
        echo "[amql-micro] this nvcc builds none of sm_75 ... sm_121: set CUDA_ARCH." >&2
        exit 1
    fi
    gencode+=(-gencode "arch=compute_$newest,code=compute_$newest")
fi

mkdir -p bin
echo "[amql-micro] nvcc: $("$CUDA_ROOT/bin/nvcc" --version | grep -i release || true) ($(uname -m))"
echo "[amql-micro] compiling amql_micro.cu (${gencode[*]}) ..."
"$CUDA_ROOT/bin/nvcc" "${gencode[@]}" -O3 -std=c++17 -Xcompiler -fPIC --shared -o bin/libamql_micro.so amql_micro.cu --cudart static
echo "[amql-micro] built bin/libamql_micro.so"

for out in ${CLI_OUT:-}; do
    if [ -d "$out" ]; then
        cp bin/libamql_micro.so "$out/"
        echo "[amql-micro] staged libamql_micro.so into $out"
    fi
done
