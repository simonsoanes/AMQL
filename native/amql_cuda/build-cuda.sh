#!/usr/bin/env bash
# build-cuda.sh — build the optional amql_cuda native backend (Linux).
# Requires: CUDA Toolkit (nvcc), GCC toolchain.
# Produces: native/amql_cuda/bin/libamql_cuda.so (the engine)
# Exit code 0 on success, 1 on any failure.
#
# Environment overrides:
#   CUDA_ROOT  — path to the CUDA Toolkit (default: /usr/local/cuda)
#   CUDA_ARCH  — target SM architecture (default: the installed GPU's, from
#                nvidia-smi — sm_121 on a DGX Spark's GB10 — else sm_120)
#   CLI_OUT    — optional deployment directory (one or more, space-separated):
#                the libraries are copied there, e.g. the folder
#                scripts/publish-linux.sh writes
#
#   AMQL_NATIVE_JOBS  — files compiled at once (default 2)
#   AMQL_NVCC_THREADS — nvcc --threads per file (default 2): a file's device passes run
#                side by side; the same output, faster, one more core busy; 1 turns it off.
#                ptxas also splits its optimisation over 2 threads
#                (-Xptxas --split-compile=2: identical SASS)
#   AMQL_NATIVE_LEAN_MB — with less memory than this available (MB, default 32000; 0: never)
#                the build is a low-memory one: --threads 1 and no ptxas split-compile
#                (the same code; amql_engine.cu then peaks at about 10 GB rather than
#                over 20 GB, sm_121a on arm64), and one file at a time under a quarter
#                of it. Either way a compile killed for memory is tried again that way,
#                alone, after the other files.
#   AMQL_NATIVE_CLEAN — 1: clean build (same as "build-cuda.sh clean"): drop the cached
#                objects, skip the prebuilt library and compile every file
#
# Usage: build-cuda.sh [clean]
#
# A prebuilt engine is fetched from / shared to the binary cache (binary-cache.sh)
# before compiling: AMQL_CACHE_SOURCE (fetch root) and AMQL_CACHE_DEST (upload root),
# e.g. both a folder on the cluster's shared mount. AMQL_CACHE=0 always builds.

set -euo pipefail
cd "$(dirname "$0")"

# ── CUDA Toolkit detection ───────────────────────────────────────────
CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda}"
# Also check common DGX Spark / NVIDIA SDK Manager paths.
for candidate in "$CUDA_ROOT" /usr/local/cuda-13 /opt/nvidia/hpc_sdk/Linux_aarch64/*/cuda; do
    if [ -x "$candidate/bin/nvcc" ]; then
        CUDA_ROOT="$candidate"
        break
    fi
done
if [ ! -x "$CUDA_ROOT/bin/nvcc" ]; then
    echo "[amql-cuda] nvcc not found — set CUDA_ROOT to the CUDA Toolkit install." >&2
    exit 1
fi

# ── Architecture ─────────────────────────────────────────────────────
if [ -z "${CUDA_ARCH:-}" ]; then
    # compute_cap is "12.1" on GB10 (DGX Spark), "12.0" on RTX 50-series.
    cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' .' || true)"
    if [[ "$cap" =~ ^[0-9]+$ ]]; then
        CUDA_ARCH="sm_${cap}"
    else
        CUDA_ARCH="sm_120"
    fi
fi
# sm_120 and sm_121 build as their architecture-specific targets (sm_120a, sm_121a):
# the FP4 tensor-core products of amql_moe.cu (W4A4 experts) need them. Set
# AMQL_ARCH_GENERIC=1 to keep the portable target.
case "$CUDA_ARCH" in sm_120|sm_121) [ "${AMQL_ARCH_GENERIC:-0}" = 1 ] || CUDA_ARCH="${CUDA_ARCH}a" ;; esac
echo "[amql-cuda] target: $CUDA_ARCH ($(uname -m))"

# ── Build ────────────────────────────────────────────────────────────
mkdir -p bin

# The library's sources (keep in step with binary-cache.sh / binary-cache.ps1).
AMQL_CUDA_SOURCES="amql_cuda.cu amql_engine.cu amql_moe.cu amql_vision.cu amql_audio.cu amql_speech.cu amql_graph.cu amql_depth.cu amql_train.cu amql_sparse.cu amql_hyper.cu amql_memory.cu amql_block_draft.cu amql_lora_train.cu amql_gdn.cu amql_streams.cu amql_branch.cu amql_window_memory.cu amql_ffn.cu amql_passes.cu amql_block_attention.cu amql_teacher.cu"

# Prebuilt binary first (binary-cache.sh; AMQL_CACHE=0 always builds). A clean build
# ("build-cuda.sh clean" or AMQL_NATIVE_CLEAN=1) compiles every file from source.
case "${1:-}" in clean|--clean) export AMQL_NATIVE_CLEAN=1 ;; esac
if [ "${AMQL_NATIVE_CLEAN:-0}" = 1 ]; then
    fetched=0
elif CUDA_ROOT="$CUDA_ROOT" ./binary-cache.sh fetch cuda "$CUDA_ARCH"; then
    fetched=1
else
    fetched=0
fi

if [ "$fetched" = 0 ]; then
echo "[amql-cuda] nvcc: $("$CUDA_ROOT/bin/nvcc" --version | grep -i release || true)"
echo "[amql-cuda] compiling -arch=$CUDA_ARCH (amql_engine.cu takes several minutes) ..."

# Each file compiles to its own object in obj/amql_cuda/<arch>/ and is reused while its
# source, the headers it includes, the flags and the toolchain are unchanged
# (build-objects.sh); changed files compile AMQL_NATIVE_JOBS at once (default 2), then
# all objects link into the library. The build is whole-program (no -rdc): every .cu is
# its own translation unit, so the device code is the same as one nvcc invocation.
CUDA_ARGS="-arch=$CUDA_ARCH -O3 -std=c++17 -Xcompiler -fPIC"
lean_mb="${AMQL_NATIVE_LEAN_MB:-32000}"
AMQL_NVCC_THREADS="${AMQL_NVCC_THREADS:-2}"
case "$AMQL_NVCC_THREADS" in
    ""|*[!0-9]*) echo "[amql-cuda] AMQL_NVCC_THREADS must be a number, not \"$AMQL_NVCC_THREADS\"" >&2; exit 1 ;;
esac
bash ./build-objects.sh --tag amql-cuda \
    --compiler "$CUDA_ROOT/bin/nvcc" \
    --sources "$AMQL_CUDA_SOURCES" \
    --compile-args "$CUDA_ARGS -Xptxas --split-compile=2" \
    --unkeyed-args "--threads $AMQL_NVCC_THREADS" \
    --lean-compile-args "$CUDA_ARGS" --lean-unkeyed-args "--threads 1" --lean-below-mb "$lean_mb" \
    --link-args "$CUDA_ARGS --shared" \
    --libs "-lcublasLt -lcublas -lcusolver -lcudart" \
    --output bin/libamql_cuda.so --objdir "obj/amql_cuda/$CUDA_ARCH" \
    --cache-backend cuda --cache-arch "$CUDA_ARCH" \
    || { echo "[amql-cuda] nvcc build FAILED for -arch=$CUDA_ARCH." >&2; exit 1; }

echo "[amql-cuda] built bin/libamql_cuda.so"
CUDA_ROOT="$CUDA_ROOT" ./binary-cache.sh upload cuda "$CUDA_ARCH" || true
fi

# ── Stage next to the CLI / server ───────────────────────────────────
for out in ${CLI_OUT:-}; do
    if [ -d "$out" ]; then
        cp bin/libamql_*.so "$out/"
        echo "[amql-cuda] staged $(cd bin && echo libamql_*.so) into $out"
    fi
done