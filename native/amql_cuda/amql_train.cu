// amql_train.cu — the training kernels: every forward the trainer runs and its
// exact backward, in f32, on the device.
//
// The managed CpuBackend (src/Amql.Train/Backend/CpuBackend.cs) is the
// reference: each kernel here computes what its namesake there computes, and
// the tests compare the two. Every backward kernel ADDS into its gradient
// outputs. Entry points are flat C (amqt_*), return 0 on success and a negative
// CUDA status otherwise.
//
// Everything here runs on one stream of the trainer's own (TrainStream): every
// kernel, cuBLAS and cuSOLVER call, copy and memset, in order, so a call's
// results are ordered before the next call's reads. It is non-blocking, so it
// neither waits for nor holds up the legacy default stream, and of the lowest
// priority the device has, so the GPU schedules the engine's waiting blocks
// first (docs/gpu-governor.md). Waiting for it (amqt_sync) is waiting for all the
// trainer has queued, and for nothing else. What the legacy stream ordered for
// free is explicit: a copy to or from the host waits for the stream (as
// cudaMemcpy did, before and after), and a free waits for it first. The engine's
// weights the trainer borrows (GpuEngine.Frozen.cs) are written before they are
// lent, with the host waiting, and the loan ends after amqt_sync: those waits
// order the two, with no event between their streams.

#include "amql_gpu.h"
#include <cstdint>
#include <cmath>
#include <mutex>

#if defined(_WIN32) || defined(_MSC_VER)
  #define AMQT_EXPORT extern "C" __declspec(dllexport)
#else
  #define AMQT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

typedef long long i64;

static cublasHandle_t gBlas = nullptr;
static int gTf32 = 0;
static cudaStream_t gTrain = nullptr;

// The trainer's stream (see the top of the file); made by amqt_init, before any work.
cudaStream_t TrainStream() { return gTrain; }

static int Status() {
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : -(int)e;
}

static int Blocks(i64 n, int threads = 256) {
    i64 b = (n + threads - 1) / threads;
    return (int)(b > 1048576 ? 1048576 : (b < 1 ? 1 : b));
}

#define GRID_STRIDE(i, n) for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (i64)gridDim.x * blockDim.x)

// ── device helpers ───────────────────────────────────────────────────────

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }

__device__ __forceinline__ float act_f(int kind, float x) {
    switch (kind) {
        case 1: return x * sigm(x);
        case 2: return 0.5f * x * (1.f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        case 3: return x > 0.f ? x : 0.f;
        case 4: return sigm(x);
        default: return x;
    }
}

__device__ __forceinline__ float act_d(int kind, float x) {
    switch (kind) {
        case 1: { float s = sigm(x); return s * (1.f + x * (1.f - s)); }
        case 2: {
            const float c = 0.7978845608f;
            float t = tanhf(c * (x + 0.044715f * x * x * x));
            return 0.5f * (1.f + t) + 0.5f * x * (1.f - t * t) * c * (1.f + 3.f * 0.044715f * x * x);
        }
        case 3: return x > 0.f ? 1.f : 0.f;
        case 4: { float s = sigm(x); return s * (1.f - s); }
        default: return 1.f;
    }
}

// Block-wide sum of one double per thread (blockDim a multiple of 32, ≤ 1024).
__device__ double block_sum(double v) {
    __shared__ double warpSums[32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) warpSums[warp] = v;
    __syncthreads();
    int warps = (blockDim.x + 31) >> 5;
    v = threadIdx.x < warps ? warpSums[threadIdx.x] : 0.0;
    if (warp == 0) for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    __shared__ double total;
    if (threadIdx.x == 0) total = v;
    __syncthreads();
    return total;
}

__device__ float block_max(float v) {
    __shared__ float warpMax[32];
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) warpMax[warp] = v;
    __syncthreads();
    int warps = (blockDim.x + 31) >> 5;
    v = threadIdx.x < warps ? warpMax[threadIdx.x] : -INFINITY;
    if (warp == 0) for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
    __shared__ float total;
    if (threadIdx.x == 0) total = v;
    __syncthreads();
    return total;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// ── storage ──────────────────────────────────────────────────────────────

static std::mutex gInit;

AMQT_EXPORT int amqt_init() { AMQL_BIND_DEVICE();
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return -1;
    std::lock_guard<std::mutex> lock(gInit);
    if (!gTrain) {
        // "least" is the lowest priority (the larger number); greatest the highest.
        int least = 0, greatest = 0;
        if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess) return -3;
        if (cudaStreamCreateWithPriority(&gTrain, cudaStreamNonBlocking, least) != cudaSuccess) { gTrain = nullptr; return -3; }
    }
    // The handle's stream is set once, when it is made: a later backend's init does not touch a handle another
    // thread may be using.
    if (!gBlas) {
        if (cublasCreate(&gBlas) != CUBLAS_STATUS_SUCCESS) { gBlas = nullptr; return -2; }
        if (cublasSetStream(gBlas, gTrain) != CUBLAS_STATUS_SUCCESS) { cublasDestroy(gBlas); gBlas = nullptr; return -2; }
    }
    cublasSetMathMode(gBlas, gTf32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
    return 0;
}

// The stream's priority as made, and the device's range, for the tests.
AMQT_EXPORT int amqt_stream_priority(int* priority, int* least, int* greatest) { AMQL_BIND_DEVICE();
    if (!gTrain) return -1;
    if (cudaStreamGetPriority(gTrain, priority) != cudaSuccess) return -2;
    return cudaDeviceGetStreamPriorityRange(least, greatest) == cudaSuccess ? 0 : -3;
}

AMQT_EXPORT int amqt_set_tf32(int on) { AMQL_BIND_DEVICE();
    gTf32 = on;
    if (gBlas) cublasSetMathMode(gBlas, on ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
    return 0;
}

AMQT_EXPORT int amqt_malloc(void** p, i64 bytes) { AMQL_BIND_DEVICE();
    cudaError_t e = cudaMalloc(p, (size_t)(bytes > 0 ? bytes : 4));
    return e == cudaSuccess ? 0 : -(int)e;
}

// A free waits for the stream first: no queued kernel of the trainer's reads freed memory, whatever
// cudaFree itself waits for. It frees even when the wait fails (a kernel faulted): the memory is
// handed back, and the failure reported.
AMQT_EXPORT int amqt_free(void* p) { AMQL_BIND_DEVICE();
    bool waited = cudaStreamSynchronize(gTrain) == cudaSuccess;
    bool freed = cudaFree(p) == cudaSuccess;
    return waited && freed ? 0 : -1;
}

// Host copies are ordered on the stream and waited for, as cudaMemcpy on the legacy stream did: an
// upload's host memory may be reused, and a download's read, once the call returns.
AMQT_EXPORT int amqt_upload(void* dst, const void* src, i64 bytes) { AMQL_BIND_DEVICE();
    if (cudaMemcpyAsync(dst, src, (size_t)bytes, cudaMemcpyHostToDevice, gTrain) != cudaSuccess) return -1;
    return cudaStreamSynchronize(gTrain) == cudaSuccess ? 0 : -1;
}

AMQT_EXPORT int amqt_download(void* dst, const void* src, i64 bytes) { AMQL_BIND_DEVICE();
    if (cudaMemcpyAsync(dst, src, (size_t)bytes, cudaMemcpyDeviceToHost, gTrain) != cudaSuccess) return -1;
    return cudaStreamSynchronize(gTrain) == cudaSuccess ? 0 : -1;
}

// Device to device: ordered on the stream, not waited for (cudaMemcpy did not wait for these either).
AMQT_EXPORT int amqt_copy(void* dst, const void* src, i64 bytes) { AMQL_BIND_DEVICE();
    return cudaMemcpyAsync(dst, src, (size_t)bytes, cudaMemcpyDeviceToDevice, gTrain) == cudaSuccess ? 0 : -1;
}

// Waits for the trainer's stream, which is every kernel and copy of this file. Not
// cudaDeviceSynchronize: that is refused (status 900) while any stream of the context is being
// captured, and invalidates the capture (901), so a trainer in a serving process broke the
// engine's recorded passes and failed its own step. A wait for one stream is allowed beside a
// capture of another.
AMQT_EXPORT int amqt_sync() { AMQL_BIND_DEVICE();
    cudaError_t e = cudaStreamSynchronize(gTrain);
    return e == cudaSuccess ? 0 : -(int)e;
}

AMQT_EXPORT int amqt_mem_info(i64* freeBytes, i64* totalBytes) { AMQL_BIND_DEVICE();
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) return -1;
    *freeBytes = (i64)f; *totalBytes = (i64)t;
    return 0;
}

// ── elementwise ──────────────────────────────────────────────────────────

__global__ void k_fill(float* p, i64 n, float v) { GRID_STRIDE(i, n) p[i] = v; }

AMQT_EXPORT int amqt_fill(float* p, i64 n, float v) { AMQL_BIND_DEVICE();
    k_fill<<<Blocks(n), 256, 0, TrainStream()>>>(p, n, v);
    return Status();
}

__global__ void k_axpby(i64 n, float a, const float* x, float b, float* y) {
    GRID_STRIDE(i, n) y[i] = a * x[i] + (b == 0.f ? 0.f : b * y[i]);
}

AMQT_EXPORT int amqt_axpby(i64 n, float a, const float* x, float b, float* y) { AMQL_BIND_DEVICE();
    k_axpby<<<Blocks(n), 256, 0, TrainStream()>>>(n, a, x, b, y);
    return Status();
}

__global__ void k_mul(i64 n, const float* x, const float* z, float* y, int acc) {
    GRID_STRIDE(i, n) y[i] = acc ? y[i] + x[i] * z[i] : x[i] * z[i];
}

AMQT_EXPORT int amqt_mul(i64 n, const float* x, const float* z, float* y, int acc) { AMQL_BIND_DEVICE();
    k_mul<<<Blocks(n), 256, 0, TrainStream()>>>(n, x, z, y, acc);
    return Status();
}

__global__ void k_act(int kind, i64 n, const float* x, float* y) { GRID_STRIDE(i, n) y[i] = act_f(kind, x[i]); }
__global__ void k_act_bwd(int kind, i64 n, const float* x, const float* dy, float* dx) { GRID_STRIDE(i, n) dx[i] += dy[i] * act_d(kind, x[i]); }

AMQT_EXPORT int amqt_act(int kind, i64 n, const float* x, float* y) { AMQL_BIND_DEVICE(); k_act<<<Blocks(n), 256, 0, TrainStream()>>>(kind, n, x, y); return Status(); }
AMQT_EXPORT int amqt_act_bwd(int kind, i64 n, const float* x, const float* dy, float* dx) { AMQL_BIND_DEVICE(); k_act_bwd<<<Blocks(n), 256, 0, TrainStream()>>>(kind, n, x, dy, dx); return Status(); }

__global__ void k_glu(int kind, i64 n, const float* g, const float* u, float* y) { GRID_STRIDE(i, n) y[i] = act_f(kind, g[i]) * u[i]; }
__global__ void k_glu_bwd(int kind, i64 n, const float* g, const float* u, const float* dy, float* dg, float* du) {
    GRID_STRIDE(i, n) {
        dg[i] += dy[i] * u[i] * act_d(kind, g[i]);
        du[i] += dy[i] * act_f(kind, g[i]);
    }
}

AMQT_EXPORT int amqt_glu(int kind, i64 n, const float* g, const float* u, float* y) { AMQL_BIND_DEVICE(); k_glu<<<Blocks(n), 256, 0, TrainStream()>>>(kind, n, g, u, y); return Status(); }
AMQT_EXPORT int amqt_glu_bwd(int kind, i64 n, const float* g, const float* u, const float* dy, float* dg, float* du) { AMQL_BIND_DEVICE();
    k_glu_bwd<<<Blocks(n), 256, 0, TrainStream()>>>(kind, n, g, u, dy, dg, du);
    return Status();
}

__global__ void k_softcap(i64 n, float cap, const float* x, float* y) { GRID_STRIDE(i, n) y[i] = cap * tanhf(x[i] / cap); }
__global__ void k_softcap_bwd(i64 n, float cap, const float* y, const float* dy, float* dx) {
    GRID_STRIDE(i, n) { float t = y[i] / cap; dx[i] += dy[i] * (1.f - t * t); }
}

AMQT_EXPORT int amqt_softcap(i64 n, float cap, const float* x, float* y) { AMQL_BIND_DEVICE(); k_softcap<<<Blocks(n), 256, 0, TrainStream()>>>(n, cap, x, y); return Status(); }
AMQT_EXPORT int amqt_softcap_bwd(i64 n, float cap, const float* y, const float* dy, float* dx) { AMQL_BIND_DEVICE(); k_softcap_bwd<<<Blocks(n), 256, 0, TrainStream()>>>(n, cap, y, dy, dx); return Status(); }

// ── rows and columns ─────────────────────────────────────────────────────

__global__ void k_add_row_vector(i64 rows, int cols, float* y, const float* v) {
    GRID_STRIDE(i, rows * cols) y[i] += v[i % cols];
}

AMQT_EXPORT int amqt_add_row_vector(i64 rows, int cols, float* y, const float* v) { AMQL_BIND_DEVICE();
    k_add_row_vector<<<Blocks(rows * cols), 256, 0, TrainStream()>>>(rows, cols, y, v);
    return Status();
}

// One block per column chunk of 32 columns × 8 row groups, reduced in shared memory.
__global__ void k_sum_rows(i64 rows, int cols, const float* dy, float* dv) {
    int c = blockIdx.x * 32 + threadIdx.x;
    __shared__ double part[8][32];
    double acc = 0;
    if (c < cols)
        for (i64 r = threadIdx.y; r < rows; r += 8) acc += dy[r * cols + c];
    part[threadIdx.y][threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.y == 0 && c < cols) {
        double s = 0;
        for (int k = 0; k < 8; k++) s += part[k][threadIdx.x];
        dv[c] += (float)s;
    }
}

AMQT_EXPORT int amqt_sum_rows(i64 rows, int cols, const float* dy, float* dv) { AMQL_BIND_DEVICE();
    k_sum_rows<<<(cols + 31) / 32, dim3(32, 8), 0, TrainStream()>>>(rows, cols, dy, dv);
    return Status();
}

__global__ void k_gather_cols(i64 rows, int inCols, int outCols, const int* idx, const float* x, float* y) {
    GRID_STRIDE(i, rows * outCols) {
        i64 r = i / outCols; int j = (int)(i % outCols);
        y[i] = x[r * inCols + idx[j]];
    }
}

__global__ void k_scatter_cols_add(i64 rows, int inCols, int outCols, const int* idx, const float* dy, float* dx) {
    GRID_STRIDE(i, rows * outCols) {
        i64 r = i / outCols; int j = (int)(i % outCols);
        atomicAdd(&dx[r * inCols + idx[j]], dy[i]);
    }
}

AMQT_EXPORT int amqt_gather_cols(i64 rows, int inCols, int outCols, const int* idx, const float* x, float* y) { AMQL_BIND_DEVICE();
    k_gather_cols<<<Blocks(rows * outCols), 256, 0, TrainStream()>>>(rows, inCols, outCols, idx, x, y);
    return Status();
}

AMQT_EXPORT int amqt_scatter_cols_add(i64 rows, int inCols, int outCols, const int* idx, const float* dy, float* dx) { AMQL_BIND_DEVICE();
    k_scatter_cols_add<<<Blocks(rows * outCols), 256, 0, TrainStream()>>>(rows, inCols, outCols, idx, dy, dx);
    return Status();
}

__global__ void k_embedding(i64 n, int width, const float* table, const int* ids, float* y) {
    GRID_STRIDE(i, n * width) {
        i64 r = i / width; int c = (int)(i % width);
        y[i] = table[(i64)ids[r] * width + c];
    }
}

__global__ void k_embedding_bwd(i64 n, int width, const int* ids, const float* dy, float* dt) {
    GRID_STRIDE(i, n * width) {
        i64 r = i / width; int c = (int)(i % width);
        atomicAdd(&dt[(i64)ids[r] * width + c], dy[i]);
    }
}

AMQT_EXPORT int amqt_embedding(i64 n, int width, const float* table, const int* ids, float* y) { AMQL_BIND_DEVICE();
    k_embedding<<<Blocks(n * width), 256, 0, TrainStream()>>>(n, width, table, ids, y);
    return Status();
}

AMQT_EXPORT int amqt_embedding_bwd(i64 n, int width, const int* ids, const float* dy, float* dt) { AMQL_BIND_DEVICE();
    k_embedding_bwd<<<Blocks(n * width), 256, 0, TrainStream()>>>(n, width, ids, dy, dt);
    return Status();
}

// ── matrix products ──────────────────────────────────────────────────────

// Row-major C (m×n) = α·op(A)·op(B) + β·C, through column-major cuBLAS as
// Cᵀ = op(B)ᵀ·op(A)ᵀ.
AMQT_EXPORT int amqt_gemm(int transA, int transB, int m, int n, int k, float alpha,
    const float* a, int lda, const float* b, int ldb, float beta, float* c, int ldc) { AMQL_BIND_DEVICE();
    if (m == 0 || n == 0) return 0;
    cublasStatus_t s = cublasSgemm(gBlas,
        transB ? CUBLAS_OP_T : CUBLAS_OP_N, transA ? CUBLAS_OP_T : CUBLAS_OP_N,
        n, m, k, &alpha, b, ldb, a, lda, &beta, c, ldc);
    return s == CUBLAS_STATUS_SUCCESS ? Status() : -1000 - (int)s;
}

#ifndef AMQL_HIP
AMQT_EXPORT int amqt_gemm_bf16(int transA, int transB, int m, int n, int k, float alpha,
    const void* a, int lda, const void* b, int ldb, float beta, float* c, int ldc) { AMQL_BIND_DEVICE();
    if (m == 0 || n == 0) return 0;
    auto s = cublasGemmEx(gBlas, transB ? CUBLAS_OP_T : CUBLAS_OP_N, transA ? CUBLAS_OP_T : CUBLAS_OP_N,
        n, m, k, &alpha, b, CUDA_R_16BF, ldb, a, CUDA_R_16BF, lda, &beta, c, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return s == CUBLAS_STATUS_SUCCESS ? Status() : -1000 - (int)s;
}

__device__ __forceinline__ unsigned short nv_bf16_encode(float x);

// Gather one group of interleaved heads into contiguous row-major matrices.
__global__ void k_pack_heads(i64 size, int cols, const float* x, int ld, i64 stride, unsigned short* y) {
    int h = blockIdx.y;
    GRID_STRIDE(i, size) y[h * size + i] = nv_bf16_encode(x[h * stride + (i / cols) * ld + i % cols]);
}
#endif

static int GemmBatched(unsigned short* work, int transA, int transB, int m, int n, int k, float alpha,
    const float* a, int lda, i64 strideA, const float* b, int ldb, i64 strideB,
    float beta, float* c, int ldc, i64 strideC, int count) {
#ifndef AMQL_HIP
    if (work) {
        i64 na = (i64)m * k, nb = (i64)n * k;
        int ca = transA ? m : k, cb = transB ? k : n;
        auto aw = work;
        auto bw = work + na * count;
        k_pack_heads<<<dim3(Blocks(na), count), 256, 0, TrainStream()>>>(na, ca, a, lda, strideA, aw);
        k_pack_heads<<<dim3(Blocks(nb), count), 256, 0, TrainStream()>>>(nb, cb, b, ldb, strideB, bw);
        auto s = cublasGemmStridedBatchedEx(gBlas,
            transB ? CUBLAS_OP_T : CUBLAS_OP_N, transA ? CUBLAS_OP_T : CUBLAS_OP_N,
            n, m, k, &alpha, bw, CUDA_R_16BF, cb, nb, aw, CUDA_R_16BF, ca, na,
            &beta, c, CUDA_R_32F, ldc, strideC, count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        return s == CUBLAS_STATUS_SUCCESS ? Status() : -1000 - (int)s;
    }
#endif
    cublasStatus_t s = cublasSgemmStridedBatched(gBlas,
        transB ? CUBLAS_OP_T : CUBLAS_OP_N, transA ? CUBLAS_OP_T : CUBLAS_OP_N,
        n, m, k, &alpha, b, ldb, strideB, a, lda, strideA, &beta, c, ldc, strideC, count);
    return s == CUBLAS_STATUS_SUCCESS ? Status() : -1000 - (int)s;
}

// ── norms ────────────────────────────────────────────────────────────────

__global__ void k_norm_fwd(int kind, int width, const float* x, const float* w, float offset, const float* bias,
    float eps, float* y, float* stats) {
    i64 r = blockIdx.x;
    const float* xr = x + r * width;
    double mean = 0;
    if (kind == 1) {
        double s = 0;
        for (int i = threadIdx.x; i < width; i += blockDim.x) s += xr[i];
        mean = block_sum(s) / width;
    }
    double ss = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) { double d = xr[i] - mean; ss += d * d; }
    double inv = 1.0 / sqrt(block_sum(ss) / width + eps);
    if (threadIdx.x == 0) { stats[2 * r] = (float)inv; stats[2 * r + 1] = (float)mean; }
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float scale = (w ? w[i] : 1.f) + offset;
        y[r * width + i] = (float)((xr[i] - mean) * inv * scale) + (bias ? bias[i] : 0.f);
    }
}

__global__ void k_norm_bwd(int kind, int width, const float* x, const float* w, float offset, const float* stats,
    const float* dy, float* dx) {
    i64 r = blockIdx.x;
    double inv = stats[2 * r], mean = stats[2 * r + 1];
    double sDxh = 0, sDxhXh = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        double xh = (x[r * width + i] - mean) * inv;
        double dxh = dy[r * width + i] * ((w ? w[i] : 1.f) + offset);
        sDxh += dxh; sDxhXh += dxh * xh;
    }
    double meanDxh = kind == 1 ? block_sum(sDxh) / width : 0.0;
    double meanDxhXh = block_sum(sDxhXh) / width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        double xh = (x[r * width + i] - mean) * inv;
        double dxh = dy[r * width + i] * ((w ? w[i] : 1.f) + offset);
        dx[r * width + i] += (float)(inv * (dxh - meanDxh - xh * meanDxhXh));
    }
}

// dw[i] += Σ_r dy·x̂, dbias[i] += Σ_r dy — 32 columns × 8 row groups a block.
__global__ void k_norm_bwd_params(i64 rows, int width, const float* x, const float* stats, const float* dy, float* dw, float* db) {
    int c = blockIdx.x * 32 + threadIdx.x;
    __shared__ double pw[8][32], pb[8][32];
    double aw = 0, ab = 0;
    if (c < width)
        for (i64 r = threadIdx.y; r < rows; r += 8) {
            double xh = (x[r * width + c] - stats[2 * r + 1]) * stats[2 * r];
            aw += dy[r * width + c] * xh;
            ab += dy[r * width + c];
        }
    pw[threadIdx.y][threadIdx.x] = aw; pb[threadIdx.y][threadIdx.x] = ab;
    __syncthreads();
    if (threadIdx.y == 0 && c < width) {
        double sw = 0, sb = 0;
        for (int k = 0; k < 8; k++) { sw += pw[k][threadIdx.x]; sb += pb[k][threadIdx.x]; }
        if (dw) dw[c] += (float)sw;
        if (db) db[c] += (float)sb;
    }
}

static int RowThreads(int width) { return width >= 1024 ? 1024 : (width >= 256 ? 256 : (width >= 128 ? 128 : 64)); }

AMQT_EXPORT int amqt_norm_fwd(int kind, i64 rows, int width, const float* x, const float* w, float offset, const float* bias,
    float eps, float* y, float* stats) { AMQL_BIND_DEVICE();
    k_norm_fwd<<<(unsigned)rows, RowThreads(width), 0, TrainStream()>>>(kind, width, x, w, offset, bias, eps, y, stats);
    return Status();
}

AMQT_EXPORT int amqt_norm_bwd(int kind, i64 rows, int width, const float* x, const float* w, float offset, const float* stats,
    const float* dy, float* dx, float* dw, float* db) { AMQL_BIND_DEVICE();
    k_norm_bwd<<<(unsigned)rows, RowThreads(width), 0, TrainStream()>>>(kind, width, x, w, offset, stats, dy, dx);
    if (dw || db) k_norm_bwd_params<<<(width + 31) / 32, dim3(32, 8), 0, TrainStream()>>>(rows, width, x, stats, dy, dw, db);
    return Status();
}

__global__ void k_l2_fwd(int width, const float* x, float eps, float* y, float* stats) {
    i64 r = blockIdx.x;
    double ss = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) { double v = x[r * width + i]; ss += v * v; }
    double inv = 1.0 / sqrt(block_sum(ss) + eps);
    if (threadIdx.x == 0) stats[r] = (float)inv;
    for (int i = threadIdx.x; i < width; i += blockDim.x) y[r * width + i] = (float)(x[r * width + i] * inv);
}

__global__ void k_l2_bwd(int width, const float* y, const float* stats, const float* dy, float* dx) {
    i64 r = blockIdx.x;
    double dot = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) dot += (double)dy[r * width + i] * y[r * width + i];
    dot = block_sum(dot);
    double inv = stats[r];
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        dx[r * width + i] += (float)(inv * (dy[r * width + i] - y[r * width + i] * dot));
}

AMQT_EXPORT int amqt_l2_fwd(i64 rows, int width, const float* x, float eps, float* y, float* stats) { AMQL_BIND_DEVICE();
    k_l2_fwd<<<(unsigned)rows, RowThreads(width), 0, TrainStream()>>>(width, x, eps, y, stats);
    return Status();
}

AMQT_EXPORT int amqt_l2_bwd(i64 rows, int width, const float* y, const float* stats, const float* dy, float* dx) { AMQL_BIND_DEVICE();
    k_l2_bwd<<<(unsigned)rows, RowThreads(width), 0, TrainStream()>>>(width, y, stats, dy, dx);
    return Status();
}

__global__ void k_grms_fwd(int width, const float* x, const float* z, const float* w, float eps, int sig, float* y, float* stats) {
    i64 r = blockIdx.x;
    double ss = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) { double v = x[r * width + i]; ss += v * v; }
    double inv = 1.0 / sqrt(block_sum(ss) / width + eps);
    if (threadIdx.x == 0) stats[r] = (float)inv;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        i64 o = r * width + i;
        y[o] = (float)(x[o] * inv * w[i] * act_f(sig ? 4 : 1, z[o]));
    }
}

__global__ void k_grms_bwd(int width, const float* x, const float* z, const float* w, int sig, const float* stats,
    const float* dy, float* dx, float* dz) {
    i64 r = blockIdx.x;
    double inv = stats[r];
    int kind = sig ? 4 : 1;
    double dot = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        i64 o = r * width + i;
        double xh = x[o] * inv;
        dot += dy[o] * w[i] * act_f(kind, z[o]) * xh;
        dz[o] += (float)(dy[o] * xh * w[i] * act_d(kind, z[o]));
    }
    double meanDot = block_sum(dot) / width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        i64 o = r * width + i;
        double xh = x[o] * inv;
        double dxh = dy[o] * w[i] * act_f(kind, z[o]);
        dx[o] += (float)(inv * (dxh - xh * meanDot));
    }
}

__global__ void k_grms_bwd_w(i64 rows, int width, const float* x, const float* z, int sig, const float* stats, const float* dy, float* dw) {
    int c = blockIdx.x * 32 + threadIdx.x;
    __shared__ double part[8][32];
    double acc = 0;
    if (c < width)
        for (i64 r = threadIdx.y; r < rows; r += 8) {
            i64 o = r * width + c;
            acc += dy[o] * x[o] * stats[r] * act_f(sig ? 4 : 1, z[o]);
        }
    part[threadIdx.y][threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.y == 0 && c < width) {
        double s = 0;
        for (int k = 0; k < 8; k++) s += part[k][threadIdx.x];
        dw[c] += (float)s;
    }
}

AMQT_EXPORT int amqt_grms_fwd(i64 rows, int width, const float* x, const float* z, const float* w, float eps, int sig, float* y, float* stats) { AMQL_BIND_DEVICE();
    k_grms_fwd<<<(unsigned)rows, RowThreads(width), 0, TrainStream()>>>(width, x, z, w, eps, sig, y, stats);
    return Status();
}

AMQT_EXPORT int amqt_grms_bwd(i64 rows, int width, const float* x, const float* z, const float* w, int sig, const float* stats,
    const float* dy, float* dx, float* dz, float* dw) { AMQL_BIND_DEVICE();
    k_grms_bwd<<<(unsigned)rows, RowThreads(width), 0, TrainStream()>>>(width, x, z, w, sig, stats, dy, dx, dz);
    k_grms_bwd_w<<<(width + 31) / 32, dim3(32, 8), 0, TrainStream()>>>(rows, width, x, z, sig, stats, dy, dw);
    return Status();
}

// ── rotary position ──────────────────────────────────────────────────────

__global__ void k_rope(i64 rows, int cols, int headDim, const float* x, const int* pos, const int* partner,
    const float* self, const float* other, float* y, int transpose) {
    GRID_STRIDE(idx, rows * cols) {
        i64 r = idx / cols;
        int col = (int)(idx % cols);
        int head = col / headDim, i = col % headDim;
        int j = partner[i];
        i64 t = (i64)pos[r] * headDim;
        i64 base = r * cols + (i64)head * headDim;
        if (!transpose) y[idx] = self[t + i] * x[base + i] + other[t + i] * x[base + j];
        else y[idx] += self[t + i] * x[base + i] + other[t + j] * x[base + j];
    }
}

AMQT_EXPORT int amqt_rope(i64 rows, int cols, int headDim, const float* x, const int* pos, const int* partner,
    const float* self, const float* other, float* y, int transpose) { AMQL_BIND_DEVICE();
    k_rope<<<Blocks(rows * cols), 256, 0, TrainStream()>>>(rows, cols, headDim, x, pos, partner, self, other, y, transpose);
    return Status();
}

// ── the best column of each row ──────────────────────────────────────────

// One block a row: the row's largest value, then the first column holding it (the CPU's loop
// keeps the first of equal values too). out[row] is that column, as a float.
__global__ void k_row_argmax(int cols, const float* x, float* out) {
    i64 row = blockIdx.x;
    const float* xr = x + row * cols;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) mx = fmaxf(mx, xr[j]);
    mx = block_max(mx);
    __shared__ int first;
    if (threadIdx.x == 0) first = cols;
    __syncthreads();
    for (int j = threadIdx.x; j < cols; j += blockDim.x) if (xr[j] == mx) { atomicMin(&first, j); break; }
    __syncthreads();
    if (threadIdx.x == 0) out[row] = (float)(first < cols ? first : 0);
}

AMQT_EXPORT int amqt_row_argmax(i64 rows, int cols, const float* x, float* out) { AMQL_BIND_DEVICE();
    if (rows > 0) k_row_argmax<<<(unsigned)rows, 256, 0, TrainStream()>>>(cols, x, out);
    return Status();
}

// ── softmax attention ────────────────────────────────────────────────────

// In place over each row of scores: the cap, the mask, the softmax. A row's query is query
// row % queries of its head, at position offset + that in the sequence of keys.
__global__ void k_attn_softmax(int seq, int queries, int offset, float* p, float* capped, float cap, int causal, int window) {
    i64 row = blockIdx.x;
    int i = offset + (int)(row % queries);
    float* pr = p + row * seq;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < seq; j += blockDim.x) {
        bool masked = (causal && j > i) || (window > 0 && i - j >= window);
        float s = pr[j];
        if (cap > 0.f) { s = cap * tanhf(s / cap); if (capped) capped[row * seq + j] = s; }
        s = masked ? -INFINITY : s;
        pr[j] = s;
        mx = fmaxf(mx, s);
    }
    mx = block_max(mx);
    double sum = 0;
    for (int j = threadIdx.x; j < seq; j += blockDim.x) {
        float e = pr[j] == -INFINITY ? 0.f : expf(pr[j] - mx);
        pr[j] = e;
        sum += e;
    }
    sum = block_sum(sum);
    float inv = sum > 0 ? (float)(1.0 / sum) : 0.f;
    for (int j = threadIdx.x; j < seq; j += blockDim.x) pr[j] *= inv;
}

// dS = P ⊙ (dP − Σ P·dP) ⊙ cap' · scale, in place over dP.
__global__ void k_attn_softmax_bwd(int seq, const float* p, float* dp, const float* capped, float cap, float scale) {
    i64 row = blockIdx.x;
    const float* pr = p + row * seq;
    float* dr = dp + row * seq;
    double dot = 0;
    for (int j = threadIdx.x; j < seq; j += blockDim.x) dot += (double)pr[j] * dr[j];
    dot = block_sum(dot);
    for (int j = threadIdx.x; j < seq; j += blockDim.x) {
        float g = (float)(pr[j] * (dr[j] - dot));
        if (capped) { float t = capped[row * seq + j] / cap; g *= 1.f - t * t; }
        dr[j] = g * scale;
    }
}

// q [B·T, Hq·D], k/v [B·T, Hkv·D], o [B·T, Hq·D], probs [B·Hq·T, T].
static int amqt_attn_fwd_impl(int batch, int seq, int queries, int qHeads, int kvHeads, int headDim, float scale, float cap,
    int causal, int window, const float* q, const float* k, const float* v, float* o, float* probs, float* capped, unsigned short* work) { AMQL_BIND_DEVICE();
    int group = qHeads / kvHeads;
    int qDim = qHeads * headDim, kvDim = kvHeads * headDim;
    i64 tt = (i64)queries * seq;
    for (int b = 0; b < batch; b++) {
        const float* qb = q + (i64)b * queries * qDim;
        const float* kb = k + (i64)b * seq * kvDim;
        const float* vb = v + (i64)b * seq * kvDim;
        float* pb = probs + (i64)b * qHeads * tt;
        for (int j = 0; j < group; j++) {
            // S[h] = scale·Q_h·K_kvᵀ for h = kv·group + j, batched over kv.
            int s = GemmBatched(work, 0, 1, queries, seq, headDim, scale,
                qb + j * headDim, qDim, (i64)group * headDim,
                kb, kvDim, headDim,
                0.f, pb + (i64)j * tt, seq, (i64)group * tt, kvHeads);
            if (s) return s;
        }
        int threads = seq >= 1024 ? 1024 : (seq >= 256 ? 256 : 64);
        k_attn_softmax<<<(unsigned)(qHeads * queries), threads, 0, TrainStream()>>>(seq, queries, seq - queries, pb, capped ? capped + (i64)b * qHeads * tt : nullptr, cap, causal, window);
        for (int j = 0; j < group; j++) {
            int s = GemmBatched(work, 0, 0, queries, headDim, seq, 1.f,
                pb + (i64)j * tt, seq, (i64)group * tt,
                vb, kvDim, headDim,
                0.f, o + (i64)b * queries * qDim + j * headDim, qDim, (i64)group * headDim, kvHeads);
            if (s) return s;
        }
    }
    return Status();
}

AMQT_EXPORT int amqt_attn_fwd(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
    int causal, int window, const float* q, const float* k, const float* v, float* o, float* probs, float* capped) {
    return amqt_attn_fwd_impl(batch, seq, seq, qHeads, kvHeads, headDim, scale, cap, causal, window, q, k, v, o, probs, capped, nullptr);
}

// The last Tq rows of each sequence as queries against all T of its keys (a block's queries
// against context and block): q and o [B·Tq, Hq·D], k/v [B·T, Hkv·D], probs [B·Hq·Tq, T].
AMQT_EXPORT int amqt_attn_rect_fwd(int batch, int seq, int queries, int qHeads, int kvHeads, int headDim, float scale, float cap,
    int causal, int window, const float* q, const float* k, const float* v, float* o, float* probs, float* capped) {
    return amqt_attn_fwd_impl(batch, seq, queries, qHeads, kvHeads, headDim, scale, cap, causal, window, q, k, v, o, probs, capped, nullptr);
}

#ifndef AMQL_HIP
AMQT_EXPORT int amqt_attn_fwd_bf16(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
    int causal, int window, const float* q, const float* k, const float* v, float* o, float* probs, float* capped, unsigned short* work) {
    return amqt_attn_fwd_impl(batch, seq, seq, qHeads, kvHeads, headDim, scale, cap, causal, window, q, k, v, o, probs, capped, work);
}

AMQT_EXPORT int amqt_attn_rect_fwd_bf16(int batch, int seq, int queries, int qHeads, int kvHeads, int headDim, float scale, float cap,
    int causal, int window, const float* q, const float* k, const float* v, float* o, float* probs, float* capped, unsigned short* work) {
    return amqt_attn_fwd_impl(batch, seq, queries, qHeads, kvHeads, headDim, scale, cap, causal, window, q, k, v, o, probs, capped, work);
}
#endif

// scratch: [Hq·Tq, T] floats.
static int amqt_attn_bwd_impl(int batch, int seq, int queries, int qHeads, int kvHeads, int headDim, float scale, float cap,
    const float* q, const float* k, const float* v, const float* probs, const float* capped, const float* dOut,
    float* dq, float* dk, float* dv, float* scratch, unsigned short* work) { AMQL_BIND_DEVICE();
    int group = qHeads / kvHeads;
    int qDim = qHeads * headDim, kvDim = kvHeads * headDim;
    i64 tt = (i64)queries * seq;
    int threads = seq >= 1024 ? 1024 : (seq >= 256 ? 256 : 64);
    for (int b = 0; b < batch; b++) {
        i64 qo = (i64)b * queries * qDim, ko = (i64)b * seq * kvDim;
        const float* pb = probs + (i64)b * qHeads * tt;
        for (int j = 0; j < group; j++) {
            // dP = dO_h·V_kvᵀ
            int s = GemmBatched(work, 0, 1, queries, seq, headDim, 1.f,
                dOut + qo + j * headDim, qDim, (i64)group * headDim,
                v + ko, kvDim, headDim,
                0.f, scratch + (i64)j * tt, seq, (i64)group * tt, kvHeads);
            if (s) return s;
            // dV_kv += P_hᵀ·dO_h
            s = GemmBatched(work, 1, 0, seq, headDim, queries, 1.f,
                pb + (i64)j * tt, seq, (i64)group * tt,
                dOut + qo + j * headDim, qDim, (i64)group * headDim,
                1.f, dv + ko, kvDim, headDim, kvHeads);
            if (s) return s;
        }
        k_attn_softmax_bwd<<<(unsigned)(qHeads * queries), threads, 0, TrainStream()>>>(seq, pb, scratch,
            capped ? capped + (i64)b * qHeads * tt : nullptr, cap, scale);
        for (int j = 0; j < group; j++) {
            // dQ_h += dS_h·K_kv;  dK_kv += dS_hᵀ·Q_h
            int s = GemmBatched(work, 0, 0, queries, headDim, seq, 1.f,
                scratch + (i64)j * tt, seq, (i64)group * tt,
                k + ko, kvDim, headDim,
                1.f, dq + qo + j * headDim, qDim, (i64)group * headDim, kvHeads);
            if (s) return s;
            s = GemmBatched(work, 1, 0, seq, headDim, queries, 1.f,
                scratch + (i64)j * tt, seq, (i64)group * tt,
                q + qo + j * headDim, qDim, (i64)group * headDim,
                1.f, dk + ko, kvDim, headDim, kvHeads);
            if (s) return s;
        }
    }
    return Status();
}

AMQT_EXPORT int amqt_attn_bwd(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
    const float* q, const float* k, const float* v, const float* probs, const float* capped, const float* dOut,
    float* dq, float* dk, float* dv, float* scratch) {
    return amqt_attn_bwd_impl(batch, seq, seq, qHeads, kvHeads, headDim, scale, cap, q, k, v, probs, capped, dOut, dq, dk, dv, scratch, nullptr);
}

// As amqt_attn_bwd for amqt_attn_rect_fwd's shapes; scratch: [Hq·Tq, T] floats.
AMQT_EXPORT int amqt_attn_rect_bwd(int batch, int seq, int queries, int qHeads, int kvHeads, int headDim, float scale, float cap,
    const float* q, const float* k, const float* v, const float* probs, const float* capped, const float* dOut,
    float* dq, float* dk, float* dv, float* scratch) {
    return amqt_attn_bwd_impl(batch, seq, queries, qHeads, kvHeads, headDim, scale, cap, q, k, v, probs, capped, dOut, dq, dk, dv, scratch, nullptr);
}

#ifndef AMQL_HIP
AMQT_EXPORT int amqt_attn_bwd_bf16(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
    const float* q, const float* k, const float* v, const float* probs, const float* capped, const float* dOut,
    float* dq, float* dk, float* dv, float* scratch, unsigned short* work) {
    return amqt_attn_bwd_impl(batch, seq, seq, qHeads, kvHeads, headDim, scale, cap, q, k, v, probs, capped, dOut, dq, dk, dv, scratch, work);
}

AMQT_EXPORT int amqt_attn_rect_bwd_bf16(int batch, int seq, int queries, int qHeads, int kvHeads, int headDim, float scale, float cap,
    const float* q, const float* k, const float* v, const float* probs, const float* capped, const float* dOut,
    float* dq, float* dk, float* dv, float* scratch, unsigned short* work) {
    return amqt_attn_bwd_impl(batch, seq, queries, qHeads, kvHeads, headDim, scale, cap, q, k, v, probs, capped, dOut, dq, dk, dv, scratch, work);
}
#endif

// ── causal depthwise convolution ─────────────────────────────────────────

__global__ void k_conv_fwd(int batch, int seq, int ch, int kernel, const float* x, const float* w, const float* bias, int silu, float* y, float* pre) {
    GRID_STRIDE(idx, (i64)batch * seq * ch) {
        int c = (int)(idx % ch);
        i64 row = idx / ch;
        int t = (int)(row % seq);
        i64 b = row / seq;
        float acc = bias ? bias[c] : 0.f;
        for (int j = 0; j < kernel; j++) {
            int src = t - (kernel - 1) + j;
            if (src >= 0) acc += w[c * kernel + j] * x[(b * seq + src) * ch + c];
        }
        if (pre) pre[idx] = acc;
        y[idx] = silu ? act_f(1, acc) : acc;
    }
}

__global__ void k_conv_dpre(i64 n, int silu, const float* pre, const float* dy, float* dpre) {
    GRID_STRIDE(i, n) dpre[i] = silu ? dy[i] * act_d(1, pre[i]) : dy[i];
}

__global__ void k_conv_bwd_x(int batch, int seq, int ch, int kernel, const float* w, const float* dpre, float* dx) {
    GRID_STRIDE(idx, (i64)batch * seq * ch) {
        int c = (int)(idx % ch);
        i64 row = idx / ch;
        int t = (int)(row % seq);
        i64 b = row / seq;
        float acc = 0.f;
        for (int j = 0; j < kernel; j++) {
            int dst = t + (kernel - 1) - j;
            if (dst < seq) acc += w[c * kernel + j] * dpre[(b * seq + dst) * ch + c];
        }
        dx[idx] += acc;
    }
}

// One block per channel: taps and bias reduced over every row.
__global__ void k_conv_bwd_w(int batch, int seq, int ch, int kernel, const float* x, const float* dpre, float* dw, float* db) {
    int c = blockIdx.x;
    for (int j = 0; j < kernel; j++) {
        double acc = 0;
        for (i64 r = threadIdx.x; r < (i64)batch * seq; r += blockDim.x) {
            int t = (int)(r % seq);
            int src = t - (kernel - 1) + j;
            if (src >= 0) acc += (double)dpre[r * ch + c] * x[(r - t + src) * ch + c];
        }
        acc = block_sum(acc);
        if (threadIdx.x == 0) dw[c * kernel + j] += (float)acc;
    }
    if (db) {
        double acc = 0;
        for (i64 r = threadIdx.x; r < (i64)batch * seq; r += blockDim.x) acc += dpre[r * ch + c];
        acc = block_sum(acc);
        if (threadIdx.x == 0) db[c] += (float)acc;
    }
}

AMQT_EXPORT int amqt_conv_fwd(int batch, int seq, int ch, int kernel, const float* x, const float* w, const float* bias, int silu, float* y, float* pre) { AMQL_BIND_DEVICE();
    i64 n = (i64)batch * seq * ch;
    k_conv_fwd<<<Blocks(n), 256, 0, TrainStream()>>>(batch, seq, ch, kernel, x, w, bias, silu, y, pre);
    return Status();
}

// scratch: [B·T·C] floats.
AMQT_EXPORT int amqt_conv_bwd(int batch, int seq, int ch, int kernel, const float* x, const float* w, int silu, const float* pre,
    const float* dy, float* dx, float* dw, float* db, float* scratch) { AMQL_BIND_DEVICE();
    i64 n = (i64)batch * seq * ch;
    k_conv_dpre<<<Blocks(n), 256, 0, TrainStream()>>>(n, silu, pre, dy, scratch);
    k_conv_bwd_x<<<Blocks(n), 256, 0, TrainStream()>>>(batch, seq, ch, kernel, w, scratch, dx);
    k_conv_bwd_w<<<ch, 256, 0, TrainStream()>>>(batch, seq, ch, kernel, x, scratch, dw, db);
    return Status();
}

// ── gated delta rule ─────────────────────────────────────────────────────

__global__ void k_gates_fwd(i64 n, int heads, const float* a, const float* b, const float* aLog, const float* dt, float* g, float* beta) {
    GRID_STRIDE(i, n) {
        int h = (int)(i % heads);
        double x = (double)a[i] + dt[h];
        double sp = x > 20 ? x : log1p(exp(x));
        g[i] = (float)(-exp((double)aLog[h]) * sp);
        beta[i] = sigm(b[i]);
    }
}

__global__ void k_gates_bwd(i64 rows, int heads, const float* a, const float* aLog, const float* dt, const float* g, const float* beta,
    const float* dg, const float* dBeta, float* da, float* db, float* dLog, float* dDt) {
    int h = blockIdx.x;
    double ea = exp((double)aLog[h]);
    double accLog = 0, accDt = 0;
    for (i64 r = threadIdx.x; r < rows; r += blockDim.x) {
        i64 i = r * heads + h;
        double x = (double)a[i] + dt[h];
        double s = 1.0 / (1.0 + exp(-x));
        double dx = dg[i] * -ea * s;
        da[i] += (float)dx;
        accDt += dx;
        accLog += (double)dg[i] * g[i];
        db[i] += dBeta[i] * beta[i] * (1.f - beta[i]);
    }
    accLog = block_sum(accLog);
    accDt = block_sum(accDt);
    if (threadIdx.x == 0) { dLog[h] += (float)accLog; dDt[h] += (float)accDt; }
}

AMQT_EXPORT int amqt_gates_fwd(i64 rows, int heads, const float* a, const float* b, const float* aLog, const float* dt, float* g, float* beta) { AMQL_BIND_DEVICE();
    i64 n = rows * heads;
    k_gates_fwd<<<Blocks(n), 256, 0, TrainStream()>>>(n, heads, a, b, aLog, dt, g, beta);
    return Status();
}

AMQT_EXPORT int amqt_gates_bwd(i64 rows, int heads, const float* a, const float* aLog, const float* dt, const float* g, const float* beta,
    const float* dg, const float* dBeta, float* da, float* db, float* dLog, float* dDt) { AMQL_BIND_DEVICE();
    k_gates_bwd<<<heads, 256, 0, TrainStream()>>>(rows, heads, a, aLog, dt, g, beta, dg, dBeta, da, db, dLog, dDt);
    return Status();
}

// One block per (sequence, head, 32 value columns). Lane d of every warp owns
// column d of the state, kept in shared memory as S[K][32]; the block's warps
// split the keys between them, so a token costs each thread K/warps steps, and
// the warps' partial sums meet in shared memory. Each token is one pass over
// the column: the pass that applies the update of token t also takes the
// product with the key of token t+1, which is what t+1 needs first.

static int DeltaWarps(int K) {
    int j = K / 16;                // 8 warps for 128 keys: measured best of 1, 2, 4, 8
    if (j > 8) j = 8;
    if (j > K) j = K;
    if (j < 1) j = 1;
    return j;
}

__global__ void k_delta_fwd(int seq, int heads, int K, int V, float scale, int chunk, int chunks,
    const float* q, const float* k, const float* v, const float* g, const float* beta, float* o, float* cps) {
    extern __shared__ float sh[];
    int T = blockDim.x, J = T / 32;
    float* S = sh;                 // K × 32
    float* kb = sh + K * 32;       // 2K: the key of this token and of the next, alternating
    float* qb = kb + 2 * K;        // K
    float* pa = qb + K;            // J × 32: each warp's part of S·k
    float* po = pa + J * 32;       // J × 32: each warp's part of S·q
    int groups = V / 32;
    int bh = blockIdx.x / groups;
    int grp = blockIdx.x % groups;
    int h = bh % heads, b = bh / heads;
    int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int lo = (int)((i64)w * K / J), hi = (int)((i64)(w + 1) * K / J);
    int d = grp * 32 + lane;
    for (int kk = lo; kk < hi; kk++) S[kk * 32 + lane] = 0.f;
    for (int kk = tid; kk < K; kk += T) kb[kk] = k[(i64)b * seq * heads * K + (i64)h * K + kk];
    float a = 0.f;                 // S·k for the state before the token
    for (int t = 0; t < seq; t++) {
        i64 row = (i64)b * seq + t;
        if (t % chunk == 0) {
            float* cp = cps + (((i64)b * chunks + t / chunk) * heads + h) * K * V;
            for (int kk = lo; kk < hi; kk++) cp[kk * V + d] = S[kk * 32 + lane];
        }
        const float* kc = kb + (t & 1) * K;
        float* kn = kb + ((t + 1) & 1) * K;
        bool more = t + 1 < seq;
        for (int kk = tid; kk < K; kk += T) {
            qb[kk] = q[row * heads * K + (i64)h * K + kk];
            kn[kk] = more ? k[(row + 1) * heads * K + (i64)h * K + kk] : 0.f;
        }
        __syncthreads();
        float decay = expf(g[row * heads + h]);
        float be = beta[row * heads + h];
        float delta = (v[row * heads * V + (i64)h * V + d] - decay * a) * be;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
        int kk = lo;
        for (; kk + 3 < hi; kk += 4) {
            float s0 = decay * S[kk * 32 + lane] + kc[kk] * delta;
            float s1 = decay * S[(kk + 1) * 32 + lane] + kc[kk + 1] * delta;
            float s2 = decay * S[(kk + 2) * 32 + lane] + kc[kk + 2] * delta;
            float s3 = decay * S[(kk + 3) * 32 + lane] + kc[kk + 3] * delta;
            S[kk * 32 + lane] = s0; S[(kk + 1) * 32 + lane] = s1; S[(kk + 2) * 32 + lane] = s2; S[(kk + 3) * 32 + lane] = s3;
            o0 += s0 * qb[kk]; o1 += s1 * qb[kk + 1]; o2 += s2 * qb[kk + 2]; o3 += s3 * qb[kk + 3];
            a0 += s0 * kn[kk]; a1 += s1 * kn[kk + 1]; a2 += s2 * kn[kk + 2]; a3 += s3 * kn[kk + 3];
        }
        for (; kk < hi; kk++) {
            float s0 = decay * S[kk * 32 + lane] + kc[kk] * delta;
            S[kk * 32 + lane] = s0;
            o0 += s0 * qb[kk];
            a0 += s0 * kn[kk];
        }
        pa[w * 32 + lane] = (a0 + a1) + (a2 + a3);
        po[w * 32 + lane] = (o0 + o1) + (o2 + o3);
        __syncthreads();
        a = 0.f;
        for (int j = 0; j < J; j++) a += pa[j * 32 + lane];
        if (w == 0) {
            float acc = 0.f;
            for (int j = 0; j < J; j++) acc += po[j * 32 + lane];
            o[row * heads * V + (i64)h * V + d] = acc * scale;
        }
        __syncthreads();
    }
}

AMQT_EXPORT int amqt_delta_fwd(int batch, int seq, int heads, int K, int V, float scale, int chunk,
    const float* q, const float* k, const float* v, const float* g, const float* beta, float* o, float* cps) { AMQL_BIND_DEVICE();
    if (V % 32 != 0) return -2000;
    int chunks = (seq + chunk - 1) / chunk;
    int J = DeltaWarps(K);
    size_t shared = (size_t)(K * 32 + 3 * K + 2 * J * 32) * sizeof(float);
    if (shared > 48 * 1024) cudaFuncSetAttribute(k_delta_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared);
    k_delta_fwd<<<batch * heads * (V / 32), 32 * J, shared, TrainStream()>>>(seq, heads, K, V, scale, chunk, chunks, q, k, v, g, beta, o, cps);
    return Status();
}

// The backward of 32 columns, a chunk at a time from the last: the states of
// the chunk are recomputed from its checkpoint into scratch (the state before
// each step, and the δ and Sᵀk of each step), then walked back. The warps
// split the keys as in the forward. Gradients on q and k sum over every
// column: each thread writes the share of its column for its keys into shared
// memory, and the threads then sum the keys between them.
__global__ void k_delta_bwd(int seq, int heads, int K, int V, float scale, int chunk, int chunks,
    const float* q, const float* k, const float* v, const float* g, const float* beta, const float* cps, const float* dO,
    float* dq, float* dk, float* dv, float* dg, float* dBeta, float* scratch) {
    extern __shared__ float sh[];
    int T = blockDim.x, J = T / 32;
    float* S = sh;                 // K × 32: the running state, then the shares to sum
    float* dS = sh + K * 32;       // K × 32
    float* kb = sh + 2 * K * 32;   // 2K
    float* qb = kb + 2 * K;        // K
    float* part = qb + K;          // J × 32
    int groups = V / 32;
    int bh = blockIdx.x / groups;
    int grp = blockIdx.x % groups;
    int h = bh % heads, b = bh / heads;
    int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int lo = (int)((i64)w * K / J), hi = (int)((i64)(w + 1) * K / J);
    int d = grp * 32 + lane;
    float* prev = scratch + (i64)blockIdx.x * ((i64)chunk * K * 32 + 2LL * chunk * 32);
    float* deltas = prev + (i64)chunk * K * 32;
    float* mems = deltas + (i64)chunk * 32;
    for (int kk = lo; kk < hi; kk++) dS[kk * 32 + lane] = 0.f;
    for (int c = chunks - 1; c >= 0; c--) {
        int t0 = c * chunk;
        int t1 = min(seq, t0 + chunk);
        const float* cp = cps + (((i64)b * chunks + c) * heads + h) * K * V;
        __syncthreads();
        for (int kk = tid; kk < K; kk += T) kb[kk] = k[((i64)b * seq + t0) * heads * K + (i64)h * K + kk];
        __syncthreads();
        float a = 0.f;
        for (int kk = lo; kk < hi; kk++) {
            float s = cp[kk * V + d];
            S[kk * 32 + lane] = s;
            a += s * kb[kk];
        }
        part[w * 32 + lane] = a;
        __syncthreads();
        a = 0.f;
        for (int j = 0; j < J; j++) a += part[j * 32 + lane];
        for (int t = t0; t < t1; t++) {
            int local = t - t0;
            i64 row = (i64)b * seq + t;
            const float* kc = kb + (local & 1) * K;
            float* kn = kb + ((local + 1) & 1) * K;
            bool more = t + 1 < t1;
            __syncthreads();
            for (int kk = tid; kk < K; kk += T) kn[kk] = more ? k[(row + 1) * heads * K + (i64)h * K + kk] : 0.f;
            __syncthreads();
            float decay = expf(g[row * heads + h]);
            float be = beta[row * heads + h];
            float m = decay * a;
            float delta = (v[row * heads * V + (i64)h * V + d] - m) * be;
            if (w == 0) {
                mems[local * 32 + lane] = m;
                deltas[local * 32 + lane] = delta;
            }
            float* pw = prev + (i64)local * K * 32;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            int kk = lo;
            for (; kk + 3 < hi; kk += 4) {
                float p0 = S[kk * 32 + lane], p1 = S[(kk + 1) * 32 + lane], p2 = S[(kk + 2) * 32 + lane], p3 = S[(kk + 3) * 32 + lane];
                pw[kk * 32 + lane] = p0; pw[(kk + 1) * 32 + lane] = p1; pw[(kk + 2) * 32 + lane] = p2; pw[(kk + 3) * 32 + lane] = p3;
                float s0 = decay * p0 + kc[kk] * delta, s1 = decay * p1 + kc[kk + 1] * delta;
                float s2 = decay * p2 + kc[kk + 2] * delta, s3 = decay * p3 + kc[kk + 3] * delta;
                S[kk * 32 + lane] = s0; S[(kk + 1) * 32 + lane] = s1; S[(kk + 2) * 32 + lane] = s2; S[(kk + 3) * 32 + lane] = s3;
                a0 += s0 * kn[kk]; a1 += s1 * kn[kk + 1]; a2 += s2 * kn[kk + 2]; a3 += s3 * kn[kk + 3];
            }
            for (; kk < hi; kk++) {
                float p0 = S[kk * 32 + lane];
                pw[kk * 32 + lane] = p0;
                float s0 = decay * p0 + kc[kk] * delta;
                S[kk * 32 + lane] = s0;
                a0 += s0 * kn[kk];
            }
            part[w * 32 + lane] = (a0 + a1) + (a2 + a3);
            __syncthreads();
            a = 0.f;
            for (int j = 0; j < J; j++) a += part[j * 32 + lane];
        }
        for (int t = t1 - 1; t >= t0; t--) {
            int local = t - t0;
            i64 row = (i64)b * seq + t;
            __syncthreads();
            for (int kk = tid; kk < K; kk += T) {
                kb[kk] = k[row * heads * K + (i64)h * K + kk];
                qb[kk] = q[row * heads * K + (i64)h * K + kk];
            }
            __syncthreads();
            float decay = expf(g[row * heads + h]);
            float be = beta[row * heads + h];
            float delta = deltas[local * 32 + lane];
            float dov = dO[row * heads * V + (i64)h * V + d];
            float sdov = scale * dov;
            const float* pv = prev + (i64)local * K * 32;
            // dq = scale·S_t·dO (summed over columns); dS += scale·q ⊗ dO; dδ = dSᵀk
            float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
            int kk = lo;
            for (; kk + 3 < hi; kk += 4) {
                S[kk * 32 + lane] = (decay * pv[kk * 32 + lane] + kb[kk] * delta) * sdov;
                S[(kk + 1) * 32 + lane] = (decay * pv[(kk + 1) * 32 + lane] + kb[kk + 1] * delta) * sdov;
                S[(kk + 2) * 32 + lane] = (decay * pv[(kk + 2) * 32 + lane] + kb[kk + 2] * delta) * sdov;
                S[(kk + 3) * 32 + lane] = (decay * pv[(kk + 3) * 32 + lane] + kb[kk + 3] * delta) * sdov;
                float d0 = dS[kk * 32 + lane] + qb[kk] * sdov, d1 = dS[(kk + 1) * 32 + lane] + qb[kk + 1] * sdov;
                float d2 = dS[(kk + 2) * 32 + lane] + qb[kk + 2] * sdov, d3 = dS[(kk + 3) * 32 + lane] + qb[kk + 3] * sdov;
                dS[kk * 32 + lane] = d0; dS[(kk + 1) * 32 + lane] = d1; dS[(kk + 2) * 32 + lane] = d2; dS[(kk + 3) * 32 + lane] = d3;
                e0 += d0 * kb[kk]; e1 += d1 * kb[kk + 1]; e2 += d2 * kb[kk + 2]; e3 += d3 * kb[kk + 3];
            }
            for (; kk < hi; kk++) {
                S[kk * 32 + lane] = (decay * pv[kk * 32 + lane] + kb[kk] * delta) * sdov;
                float d0 = dS[kk * 32 + lane] + qb[kk] * sdov;
                dS[kk * 32 + lane] = d0;
                e0 += d0 * kb[kk];
            }
            part[w * 32 + lane] = (e0 + e1) + (e2 + e3);
            __syncthreads();
            float dDelta = 0.f;
            for (int j = 0; j < J; j++) dDelta += part[j * 32 + lane];
            for (kk = tid; kk < K; kk += T) {
                float s = 0.f;
                for (int l = 0; l < 32; l++) s += S[kk * 32 + l];
                atomicAdd(&dq[row * heads * K + (i64)h * K + kk], s);
            }
            if (w == 0) {
                dv[row * heads * V + (i64)h * V + d] += be * dDelta;
                float bPart = warp_sum(dDelta * (v[row * heads * V + (i64)h * V + d] - mems[local * 32 + lane]));
                if (lane == 0) atomicAdd(&dBeta[row * heads + h], bPart);
            }
            __syncthreads();
            float dm = -be * dDelta;
            float ddm = decay * dm;
            // dk = dS·δ + S'·dm;  dS' = dS + k ⊗ dm;  dg = Σ dS'⊙prev · decay;  dS ← decay·dS'
            float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
            for (kk = lo; kk + 3 < hi; kk += 4) {
                float p0 = pv[kk * 32 + lane], p1 = pv[(kk + 1) * 32 + lane], p2 = pv[(kk + 2) * 32 + lane], p3 = pv[(kk + 3) * 32 + lane];
                float d0 = dS[kk * 32 + lane], d1 = dS[(kk + 1) * 32 + lane], d2 = dS[(kk + 2) * 32 + lane], d3 = dS[(kk + 3) * 32 + lane];
                S[kk * 32 + lane] = d0 * delta + p0 * ddm; S[(kk + 1) * 32 + lane] = d1 * delta + p1 * ddm;
                S[(kk + 2) * 32 + lane] = d2 * delta + p2 * ddm; S[(kk + 3) * 32 + lane] = d3 * delta + p3 * ddm;
                d0 += kb[kk] * dm; d1 += kb[kk + 1] * dm; d2 += kb[kk + 2] * dm; d3 += kb[kk + 3] * dm;
                g0 += d0 * p0; g1 += d1 * p1; g2 += d2 * p2; g3 += d3 * p3;
                dS[kk * 32 + lane] = d0 * decay; dS[(kk + 1) * 32 + lane] = d1 * decay;
                dS[(kk + 2) * 32 + lane] = d2 * decay; dS[(kk + 3) * 32 + lane] = d3 * decay;
            }
            for (; kk < hi; kk++) {
                float p0 = pv[kk * 32 + lane];
                float d0 = dS[kk * 32 + lane];
                S[kk * 32 + lane] = d0 * delta + p0 * ddm;
                d0 += kb[kk] * dm;
                g0 += d0 * p0;
                dS[kk * 32 + lane] = d0 * decay;
            }
            float aPart = warp_sum((g0 + g1) + (g2 + g3));
            if (lane == 0) atomicAdd(&dg[row * heads + h], aPart * decay);
            __syncthreads();
            for (kk = tid; kk < K; kk += T) {
                float s = 0.f;
                for (int l = 0; l < 32; l++) s += S[kk * 32 + l];
                atomicAdd(&dk[row * heads * K + (i64)h * K + kk], s);
            }
        }
    }
}

AMQT_EXPORT i64 amqt_delta_bwd_scratch(int batch, int heads, int K, int V, int chunk) { AMQL_BIND_DEVICE();
    return (i64)batch * heads * (V / 32) * ((i64)chunk * K * 32 + 2LL * chunk * 32);
}

AMQT_EXPORT int amqt_delta_bwd(int batch, int seq, int heads, int K, int V, float scale, int chunk,
    const float* q, const float* k, const float* v, const float* g, const float* beta, const float* cps, const float* dO,
    float* dq, float* dk, float* dv, float* dg, float* dBeta, float* scratch) { AMQL_BIND_DEVICE();
    if (V % 32 != 0) return -2000;
    int chunks = (seq + chunk - 1) / chunk;
    int J = DeltaWarps(K);
    size_t shared = (size_t)(2 * K * 32 + 3 * K + J * 32) * sizeof(float);
    if (shared > 48 * 1024) cudaFuncSetAttribute(k_delta_bwd, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared);
    k_delta_bwd<<<batch * heads * (V / 32), 32 * J, shared, TrainStream()>>>(seq, heads, K, V, scale, chunk, chunks,
        q, k, v, g, beta, cps, dO, dq, dk, dv, dg, dBeta, scratch);
    return Status();
}

// ── loss and optimiser ───────────────────────────────────────────────────

__global__ void k_cross_entropy(int vocab, float* logits, const int* targets, const float* weight, float* loss) {
    i64 r = blockIdx.x;
    float* row = logits + r * vocab;
    int target = targets[r];
    if (target < 0) {
        for (int i = threadIdx.x; i < vocab; i += blockDim.x) row[i] = 0.f;
        if (threadIdx.x == 0) loss[r] = 0.f;
        return;
    }
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) mx = fmaxf(mx, row[i]);
    mx = block_max(mx);
    double sum = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) sum += exp((double)row[i] - mx);
    sum = block_sum(sum);
    double lse = mx + log(sum);
    float tv = row[target];
    __syncthreads();
    float w = weight[r];
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) row[i] = (float)(exp((double)row[i] - lse) * w);
    __syncthreads();
    if (threadIdx.x == 0) {
        loss[r] = (float)(lse - tv);
        row[target] -= w;
    }
}

AMQT_EXPORT int amqt_cross_entropy(i64 rows, int vocab, float* logits, const int* targets, const float* weight, float* loss) { AMQL_BIND_DEVICE();
    k_cross_entropy<<<(unsigned)rows, 1024, 0, TrainStream()>>>(vocab, logits, targets, weight, loss);
    return Status();
}

__global__ void k_reduce(i64 n, const float* x, int squares, double* out) {
    double acc = 0;
    GRID_STRIDE(i, n) acc += squares ? (double)x[i] * x[i] : (double)x[i];
    acc = block_sum(acc);
    if (threadIdx.x == 0) atomicAdd(out, acc);
}

static double* gReduce = nullptr;

AMQT_EXPORT int amqt_reduce(i64 n, const float* x, int squares, double* result) { AMQL_BIND_DEVICE();
    if (!gReduce && cudaMalloc(&gReduce, sizeof(double)) != cudaSuccess) return -1;
    cudaMemsetAsync(gReduce, 0, sizeof(double), gTrain);
    int blocks = Blocks(n, 256);
    if (blocks > 1024) blocks = 1024;
    k_reduce<<<blocks, 256, 0, TrainStream()>>>(n, x, squares, gReduce);
    if (cudaMemcpyAsync(result, gReduce, sizeof(double), cudaMemcpyDeviceToHost, gTrain) != cudaSuccess ||
        cudaStreamSynchronize(gTrain) != cudaSuccess) { int s = Status(); return s ? s : -1; }
    return Status();
}

__global__ void k_adamw(i64 n, float* p, const float* g, float* m, float* v, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2) {
    GRID_STRIDE(i, n) {
        float gi = g[i];
        float mi = b1 * m[i] + (1.f - b1) * gi;
        float vi = b2 * v[i] + (1.f - b2) * gi * gi;
        m[i] = mi; v[i] = vi;
        float mh = mi / bc1, vh = vi / bc2;
        p[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * p[i]);
    }
}

AMQT_EXPORT int amqt_adamw(i64 n, float* p, const float* g, float* m, float* v, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2) { AMQL_BIND_DEVICE();
    k_adamw<<<Blocks(n), 256, 0, TrainStream()>>>(n, p, g, m, v, lr, b1, b2, eps, wd, bc1, bc2);
    return Status();
}

// ══ NVFP4-aware training (IBackend.Nvfp4Round) ═══════════════════════════════
// The master weight clamped to its block's range in place, and the value the
// forward pass reads: the nearest FP4 code (ties to the smaller magnitude, the
// grid's midpoints as thresholds, as Nvfp4.NearestMagnitude) decoded under the
// container's fixed scales as (code * scale) * global. Blocks are 16 values.

__device__ __forceinline__ float fp4_nearest(float a) {
    return a <= 0.25f ? 0.f : a <= 0.75f ? 0.5f : a <= 1.25f ? 1.f : a <= 1.75f ? 1.5f :
           a <= 2.5f ? 2.f : a <= 3.5f ? 3.f : a <= 5.f ? 4.f : 6.f;
}

__global__ void k_nvfp4_round(i64 n, float* master, const float* scales, float global, float* value) {
    GRID_STRIDE(i, n) {
        float scale = scales[i / 16];
        float step = __fmul_rn(scale, global);
        float top = __fmul_rn(__fmul_rn(6.f, scale), global); // the largest code decoded, in the decoder's order
        float x = fminf(fmaxf(master[i], -top), top);
        master[i] = x;
        float y = step > 0.f ? __fmul_rn(__fmul_rn(fp4_nearest(__fdiv_rn(fabsf(x), step)), scale), global) : 0.f;
        value[i] = copysignf(y, x);
    }
}

AMQT_EXPORT int amqt_nvfp4_round(i64 n, float* master, const float* scales, float global, float* value) { AMQL_BIND_DEVICE();
    k_nvfp4_round<<<Blocks(n), 256, 0, TrainStream()>>>(n, master, scales, global, value);
    return Status();
}

// ══ KV rounding (IBackend.KvRound) ═══════════════════════════════════════════
// Keys or values as the engine stores them: format 1 FP16 (round to nearest),
// 2 NVFP4 as kv4_write_head writes it and kv4_load reads it back (head scale
// |max|/(448·6), E4M3 block scales of 16, E2M1 codes by e2m1_code's thresholds).
// A thread a head of a row.

__device__ __forceinline__ float kvr_e2m1(float x) {
    float a = fabsf(x);
    float m = a <= 0.25f ? 0.f : a < 0.75f ? 0.5f : a <= 1.25f ? 1.f : a < 1.75f ? 1.5f
            : a <= 2.5f ? 2.f : a < 3.5f ? 3.f : a <= 5.f ? 4.f : 6.f;
    return x < 0.f ? -m : m;
}

__global__ void k_kv_round(i64 heads, int d, int format, const float* x, float* y) {
    GRID_STRIDE(t, heads) {
        const float* src = x + t * d;
        float* dst = y + t * d;
        if (format == 1) {
            for (int c = 0; c < d; c++) dst[c] = __half2float(__float2half_rn(src[c]));
            continue;
        }
        if (format != 2) {
            for (int c = 0; c < d; c++) dst[c] = src[c];
            continue;
        }
        float ha = 0.f;
        for (int c = 0; c < d; c++) ha = fmaxf(ha, fabsf(src[c]));
        const float s0 = ha / (448.f * 6.f);
        for (int b = 0; b < d; b += 16) {
            float am = 0.f;
            for (int j = 0; j < 16; j++) am = fmaxf(am, fabsf(src[b + j]));
            unsigned char sb = s0 > 0.f ? (unsigned char)__nv_cvt_float_to_fp8(am / 6.f / s0, __NV_SATFINITE, __NV_E4M3) : 0;
            __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sb, __NV_E4M3);
            float s = __half2float(*reinterpret_cast<__half*>(&hr)) * s0;
            float inv = s > 0.f ? 1.f / s : 0.f;
            for (int j = 0; j < 16; j++) dst[b + j] = s > 0.f ? kvr_e2m1(src[b + j] * inv) * s : 0.f;
        }
    }
}

AMQT_EXPORT int amqt_kv_round(i64 heads, int d, int format, const float* x, float* y) { AMQL_BIND_DEVICE();
    if (format == 2 && d % 16 != 0) return -1;
    k_kv_round<<<Blocks(heads), 256, 0, TrainStream()>>>(heads, d, format, x, y);
    return Status();
}

// ══ extra operators (src/Amql.Train/Backend/IBackend.Extra.cs) ══════════════
// Depth mixes and routers, the length clip, residual convolutions with
// token-dependent taps, attention with a relative bias and sinks, and the
// n-gram embedding's signed root and dilated convolution. Each backward adds.

__global__ void k_row_softmax(int cols, const float* x, float* y) {
    i64 r = blockIdx.x;
    const float* xr = x + r * cols;
    float* yr = y + r * cols;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) mx = fmaxf(mx, xr[j]);
    mx = block_max(mx);
    double sum = 0;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) { float e = expf(xr[j] - mx); yr[j] = e; sum += e; }
    sum = block_sum(sum);
    float inv = (float)(1.0 / sum);
    for (int j = threadIdx.x; j < cols; j += blockDim.x) yr[j] *= inv;
}

__global__ void k_row_softmax_bwd(int cols, const float* y, const float* dy, float* dx) {
    i64 r = blockIdx.x;
    double dot = 0;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) dot += (double)y[r * cols + j] * dy[r * cols + j];
    dot = block_sum(dot);
    for (int j = threadIdx.x; j < cols; j += blockDim.x)
        dx[r * cols + j] += (float)(y[r * cols + j] * (dy[r * cols + j] - dot));
}

AMQT_EXPORT int amqt_row_softmax(i64 rows, int cols, const float* x, float* y) { AMQL_BIND_DEVICE();
    k_row_softmax<<<(unsigned)rows, RowThreads(cols), 0, TrainStream()>>>(cols, x, y);
    return Status();
}

AMQT_EXPORT int amqt_row_softmax_bwd(i64 rows, int cols, const float* y, const float* dy, float* dx) { AMQL_BIND_DEVICE();
    k_row_softmax_bwd<<<(unsigned)rows, RowThreads(cols), 0, TrainStream()>>>(cols, y, dy, dx);
    return Status();
}

__global__ void k_clip_fwd(int width, float threshold, const float* x, float* y) {
    i64 r = blockIdx.x;
    double ss = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) { double v = x[r * width + i]; ss += v * v; }
    ss = block_sum(ss);
    double f = threshold / (sqrt(ss) + 1e-6);
    if (f > 1.0) f = 1.0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) y[r * width + i] = (float)(x[r * width + i] * f);
}

__global__ void k_clip_bwd(int width, float threshold, const float* x, const float* dy, float* dx) {
    i64 r = blockIdx.x;
    double ss = 0, xdy = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        double v = x[r * width + i];
        ss += v * v;
        xdy += v * dy[r * width + i];
    }
    ss = block_sum(ss);
    xdy = block_sum(xdy);
    double n = sqrt(ss);
    double f = threshold / (n + 1e-6);
    if (f >= 1.0) {
        for (int i = threadIdx.x; i < width; i += blockDim.x) dx[r * width + i] += dy[r * width + i];
        return;
    }
    double k = threshold / ((n + 1e-6) * (n + 1e-6)) * xdy / n;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        dx[r * width + i] += (float)(f * dy[r * width + i] - k * x[r * width + i]);
}

AMQT_EXPORT int amqt_clip_fwd(i64 rows, int width, float threshold, const float* x, float* y) { AMQL_BIND_DEVICE();
    k_clip_fwd<<<(unsigned)rows, RowThreads(width), 0, TrainStream()>>>(width, threshold, x, y);
    return Status();
}

AMQT_EXPORT int amqt_clip_bwd(i64 rows, int width, float threshold, const float* x, const float* dy, float* dx) { AMQL_BIND_DEVICE();
    k_clip_bwd<<<(unsigned)rows, RowThreads(width), 0, TrainStream()>>>(width, threshold, x, dy, dx);
    return Status();
}

__global__ void k_sumnorm_fwd(int cols, float eps, const float* x, float* y) {
    i64 r = blockIdx.x;
    double s = 0;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) s += x[r * cols + j];
    s = block_sum(s) + eps;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) y[r * cols + j] = (float)(x[r * cols + j] / s);
}

__global__ void k_sumnorm_bwd(int cols, float eps, const float* x, const float* dy, float* dx) {
    i64 r = blockIdx.x;
    double s = 0, dot = 0;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) { s += x[r * cols + j]; dot += (double)dy[r * cols + j] * x[r * cols + j]; }
    s = block_sum(s) + eps;
    dot = block_sum(dot);
    double back = dot / (s * s);
    for (int j = threadIdx.x; j < cols; j += blockDim.x) dx[r * cols + j] += (float)(dy[r * cols + j] / s - back);
}

AMQT_EXPORT int amqt_sumnorm_fwd(i64 rows, int cols, float eps, const float* x, float* y) { AMQL_BIND_DEVICE();
    k_sumnorm_fwd<<<(unsigned)rows, RowThreads(cols), 0, TrainStream()>>>(cols, eps, x, y);
    return Status();
}

AMQT_EXPORT int amqt_sumnorm_bwd(i64 rows, int cols, float eps, const float* x, const float* dy, float* dx) { AMQL_BIND_DEVICE();
    k_sumnorm_bwd<<<(unsigned)rows, RowThreads(cols), 0, TrainStream()>>>(cols, eps, x, dy, dx);
    return Status();
}

// ── depthwise causal convolution with token-dependent taps ───────────────

__global__ void k_dynconv_fwd(int batch, int seq, int ch, int kernel, int heads, const float* x, const float* taps, const float* dyn, float* y) {
    int perHead = ch / heads;
    GRID_STRIDE(idx, (i64)batch * seq * ch) {
        int c = (int)(idx % ch);
        i64 row = idx / ch;
        int t = (int)(row % seq);
        int h = c / perHead;
        double sum = 0;
        for (int lag = 0; lag < kernel && lag <= t; lag++)
            sum += ((double)taps[lag * ch + c] + dyn[row * heads * kernel + h * kernel + lag]) * x[(row - lag) * ch + c];
        y[idx] = (float)sum;
    }
}

__global__ void k_dynconv_bwd_x(int batch, int seq, int ch, int kernel, int heads, const float* taps, const float* dyn, const float* dy, float* dx) {
    int perHead = ch / heads;
    GRID_STRIDE(idx, (i64)batch * seq * ch) {
        int c = (int)(idx % ch);
        i64 row = idx / ch;
        int t = (int)(row % seq);
        int h = c / perHead;
        double sum = 0;
        for (int lag = 0; lag < kernel && t + lag < seq; lag++) {
            i64 at = row + lag;
            sum += ((double)taps[lag * ch + c] + dyn[at * heads * kernel + h * kernel + lag]) * dy[at * ch + c];
        }
        dx[idx] += (float)sum;
    }
}

__global__ void k_dynconv_bwd_taps(i64 rows, int seq, int ch, int kernel, const float* x, const float* dy, float* dTaps) {
    GRID_STRIDE(task, (i64)kernel * ch) {
        int lag = (int)(task / ch), c = (int)(task % ch);
        double sum = 0;
        for (i64 row = 0; row < rows; row++)
            if (row % seq >= lag) sum += (double)dy[row * ch + c] * x[(row - lag) * ch + c];
        dTaps[task] += (float)sum;
    }
}

__global__ void k_dynconv_bwd_dyn(int batch, int seq, int ch, int kernel, int heads, const float* x, const float* dy, float* dDyn) {
    int perHead = ch / heads;
    GRID_STRIDE(idx, (i64)batch * seq * heads * kernel) {
        int lag = (int)(idx % kernel);
        int h = (int)(idx / kernel % heads);
        i64 row = idx / kernel / heads;
        int t = (int)(row % seq);
        if (lag > t) continue;
        double sum = 0;
        for (int c = h * perHead; c < (h + 1) * perHead; c++) sum += (double)dy[row * ch + c] * x[(row - lag) * ch + c];
        dDyn[idx] += (float)sum;
    }
}

AMQT_EXPORT int amqt_dynconv_fwd(int batch, int seq, int ch, int kernel, int heads, const float* x, const float* taps, const float* dyn, float* y) { AMQL_BIND_DEVICE();
    k_dynconv_fwd<<<Blocks((i64)batch * seq * ch), 256, 0, TrainStream()>>>(batch, seq, ch, kernel, heads, x, taps, dyn, y);
    return Status();
}

AMQT_EXPORT int amqt_dynconv_bwd(int batch, int seq, int ch, int kernel, int heads, const float* x, const float* taps, const float* dyn,
    const float* dy, float* dx, float* dTaps, float* dDyn) { AMQL_BIND_DEVICE();
    i64 rows = (i64)batch * seq;
    k_dynconv_bwd_x<<<Blocks(rows * ch), 256, 0, TrainStream()>>>(batch, seq, ch, kernel, heads, taps, dyn, dy, dx);
    k_dynconv_bwd_taps<<<Blocks((i64)kernel * ch, 64), 64, 0, TrainStream()>>>(rows, seq, ch, kernel, x, dy, dTaps);
    k_dynconv_bwd_dyn<<<Blocks(rows * heads * kernel), 256, 0, TrainStream()>>>(batch, seq, ch, kernel, heads, x, dy, dDyn);
    return Status();
}

// ── dilated depthwise causal convolution ─────────────────────────────────

__global__ void k_dilconv_fwd(int batch, int seq, int ch, int kernel, int dilation, const float* x, const float* w, float* y) {
    GRID_STRIDE(idx, (i64)batch * seq * ch) {
        int c = (int)(idx % ch);
        i64 row = idx / ch;
        int t = (int)(row % seq);
        double sum = 0;
        for (int j = 0; j < kernel; j++) {
            int back = (kernel - 1 - j) * dilation;
            if (t >= back) sum += (double)w[c * kernel + j] * x[(row - back) * ch + c];
        }
        y[idx] = (float)sum;
    }
}

__global__ void k_dilconv_bwd_x(int batch, int seq, int ch, int kernel, int dilation, const float* w, const float* dy, float* dx) {
    GRID_STRIDE(idx, (i64)batch * seq * ch) {
        int c = (int)(idx % ch);
        i64 row = idx / ch;
        int t = (int)(row % seq);
        double sum = 0;
        for (int j = 0; j < kernel; j++) {
            int ahead = (kernel - 1 - j) * dilation;
            if (t + ahead < seq) sum += (double)w[c * kernel + j] * dy[(row + ahead) * ch + c];
        }
        dx[idx] += (float)sum;
    }
}

__global__ void k_dilconv_bwd_w(i64 rows, int seq, int ch, int kernel, int dilation, const float* x, const float* dy, float* dw) {
    GRID_STRIDE(task, (i64)ch * kernel) {
        int c = (int)(task / kernel), j = (int)(task % kernel);
        int back = (kernel - 1 - j) * dilation;
        double sum = 0;
        for (i64 row = 0; row < rows; row++)
            if (row % seq >= back) sum += (double)dy[row * ch + c] * x[(row - back) * ch + c];
        dw[task] += (float)sum;
    }
}

AMQT_EXPORT int amqt_dilconv_fwd(int batch, int seq, int ch, int kernel, int dilation, const float* x, const float* w, float* y) { AMQL_BIND_DEVICE();
    k_dilconv_fwd<<<Blocks((i64)batch * seq * ch), 256, 0, TrainStream()>>>(batch, seq, ch, kernel, dilation, x, w, y);
    return Status();
}

AMQT_EXPORT int amqt_dilconv_bwd(int batch, int seq, int ch, int kernel, int dilation, const float* x, const float* w,
    const float* dy, float* dx, float* dw) { AMQL_BIND_DEVICE();
    i64 rows = (i64)batch * seq;
    k_dilconv_bwd_x<<<Blocks(rows * ch), 256, 0, TrainStream()>>>(batch, seq, ch, kernel, dilation, w, dy, dx);
    k_dilconv_bwd_w<<<Blocks((i64)ch * kernel, 64), 64, 0, TrainStream()>>>(rows, seq, ch, kernel, dilation, x, dy, dw);
    return Status();
}

// ── signed root ──────────────────────────────────────────────────────────

__global__ void k_sroot_fwd(i64 n, float floor, const float* x, float* y) {
    GRID_STRIDE(i, n) {
        float v = x[i];
        float s = v > 0.f ? 1.f : (v < 0.f ? -1.f : 0.f);
        y[i] = s * sqrtf(fmaxf(fabsf(v), floor));
    }
}

__global__ void k_sroot_bwd(i64 n, float floor, const float* x, const float* dy, float* dx) {
    GRID_STRIDE(i, n) {
        float a = fabsf(x[i]);
        if (a > floor) dx[i] += dy[i] * 0.5f / sqrtf(a);
    }
}

AMQT_EXPORT int amqt_sroot_fwd(i64 n, float floor, const float* x, float* y) { AMQL_BIND_DEVICE();
    k_sroot_fwd<<<Blocks(n), 256, 0, TrainStream()>>>(n, floor, x, y);
    return Status();
}

AMQT_EXPORT int amqt_sroot_bwd(i64 n, float floor, const float* x, const float* dy, float* dx) { AMQL_BIND_DEVICE();
    k_sroot_bwd<<<Blocks(n), 256, 0, TrainStream()>>>(n, floor, x, dy, dx);
    return Status();
}

// ── softmax attention with a relative score bias and sink logits ─────────

// One row of one sequence's scores (row = h·seq + i): the cap, the bias
// profile[i, h, i − j], the mask, the softmax with the sink in its denominator.
__global__ void k_attnx_softmax(int seq, int heads, float* p, float* capped, float cap, int causal, int window,
    const float* profile, int extent, const float* sinks) {
    i64 row = blockIdx.x;
    int i = (int)(row % seq);
    int h = (int)(row / seq);
    float* pr = p + row * seq;
    float sink = sinks ? sinks[(i64)i * heads + h] : -INFINITY;
    float mx = sink;
    for (int j = threadIdx.x; j < seq; j += blockDim.x) {
        bool masked = (causal && j > i) || (window > 0 && i - j >= window);
        float s = pr[j];
        if (cap > 0.f) { s = cap * tanhf(s / cap); if (capped) capped[row * seq + j] = s; }
        int dist = i - j;
        if (profile && dist >= 0 && dist < extent) s += profile[((i64)i * heads + h) * extent + dist];
        s = masked ? -INFINITY : s;
        pr[j] = s;
        mx = fmaxf(mx, s);
    }
    mx = block_max(mx);
    double sum = 0;
    for (int j = threadIdx.x; j < seq; j += blockDim.x) {
        float e = pr[j] == -INFINITY ? 0.f : expf(pr[j] - mx);
        pr[j] = e;
        sum += e;
    }
    sum = block_sum(sum);
    if (sinks) sum += exp((double)sink - mx);
    float inv = sum > 0 ? (float)(1.0 / sum) : 0.f;
    for (int j = threadIdx.x; j < seq; j += blockDim.x) pr[j] *= inv;
}

// dS = P ⊙ (dP − Σ P·dP): into the bias profile as it is, then through the cap
// and the scale in place over dP; the sink's logit takes −(1 − Σ P)·Σ P·dP.
__global__ void k_attnx_softmax_bwd(int seq, int heads, const float* p, float* dp, const float* capped, float cap, float scale,
    float* dProfile, int extent, float* dSinks) {
    i64 row = blockIdx.x;
    int i = (int)(row % seq);
    int h = (int)(row / seq);
    const float* pr = p + row * seq;
    float* dr = dp + row * seq;
    double dot = 0, mass = 0;
    for (int j = threadIdx.x; j < seq; j += blockDim.x) { dot += (double)pr[j] * dr[j]; mass += pr[j]; }
    dot = block_sum(dot);
    mass = block_sum(mass);
    if (dSinks && threadIdx.x == 0) dSinks[(i64)i * heads + h] += (float)(-(1.0 - mass) * dot);
    for (int j = threadIdx.x; j < seq; j += blockDim.x) {
        float g = (float)(pr[j] * (dr[j] - dot));
        int dist = i - j;
        if (dProfile && dist >= 0 && dist < extent) dProfile[((i64)i * heads + h) * extent + dist] += g;
        if (capped) { float t = capped[row * seq + j] / cap; g *= 1.f - t * t; }
        dr[j] = g * scale;
    }
}

// As amqt_attn_fwd; profile [B·T, Hq·extent] and sinks [B·T, Hq] may be null.
static int amqt_attnx_fwd_impl(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
    int causal, int window, const float* q, const float* k, const float* v, float* o, float* probs, float* capped,
    const float* profile, int extent, const float* sinks, unsigned short* work) { AMQL_BIND_DEVICE();
    int group = qHeads / kvHeads;
    int qDim = qHeads * headDim, kvDim = kvHeads * headDim;
    i64 tt = (i64)seq * seq;
    for (int b = 0; b < batch; b++) {
        const float* qb = q + (i64)b * seq * qDim;
        const float* kb = k + (i64)b * seq * kvDim;
        const float* vb = v + (i64)b * seq * kvDim;
        float* pb = probs + (i64)b * qHeads * tt;
        for (int j = 0; j < group; j++) {
            int s = GemmBatched(work, 0, 1, seq, seq, headDim, scale,
                qb + j * headDim, qDim, (i64)group * headDim,
                kb, kvDim, headDim,
                0.f, pb + (i64)j * tt, seq, (i64)group * tt, kvHeads);
            if (s) return s;
        }
        int threads = seq >= 1024 ? 1024 : (seq >= 256 ? 256 : 64);
        k_attnx_softmax<<<(unsigned)(qHeads * seq), threads, 0, TrainStream()>>>(seq, qHeads, pb, capped ? capped + (i64)b * qHeads * tt : nullptr,
            cap, causal, window, profile ? profile + (i64)b * seq * qHeads * extent : nullptr, extent,
            sinks ? sinks + (i64)b * seq * qHeads : nullptr);
        for (int j = 0; j < group; j++) {
            int s = GemmBatched(work, 0, 0, seq, headDim, seq, 1.f,
                pb + (i64)j * tt, seq, (i64)group * tt,
                vb, kvDim, headDim,
                0.f, o + (i64)b * seq * qDim + j * headDim, qDim, (i64)group * headDim, kvHeads);
            if (s) return s;
        }
    }
    return Status();
}

AMQT_EXPORT int amqt_attnx_fwd(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
    int causal, int window, const float* q, const float* k, const float* v, float* o, float* probs, float* capped,
    const float* profile, int extent, const float* sinks) {
    return amqt_attnx_fwd_impl(batch, seq, qHeads, kvHeads, headDim, scale, cap, causal, window, q, k, v, o, probs, capped, profile, extent, sinks, nullptr);
}

#ifndef AMQL_HIP
AMQT_EXPORT int amqt_attnx_fwd_bf16(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
    int causal, int window, const float* q, const float* k, const float* v, float* o, float* probs, float* capped,
    const float* profile, int extent, const float* sinks, unsigned short* work) {
    return amqt_attnx_fwd_impl(batch, seq, qHeads, kvHeads, headDim, scale, cap, causal, window, q, k, v, o, probs, capped, profile, extent, sinks, work);
}
#endif

// scratch: [Hq·T, T] floats.
static int amqt_attnx_bwd_impl(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
    const float* q, const float* k, const float* v, const float* probs, const float* capped, const float* dOut,
    float* dq, float* dk, float* dv, float* scratch, float* dProfile, int extent, float* dSinks, unsigned short* work) { AMQL_BIND_DEVICE();
    int group = qHeads / kvHeads;
    int qDim = qHeads * headDim, kvDim = kvHeads * headDim;
    i64 tt = (i64)seq * seq;
    int threads = seq >= 1024 ? 1024 : (seq >= 256 ? 256 : 64);
    for (int b = 0; b < batch; b++) {
        i64 qo = (i64)b * seq * qDim, ko = (i64)b * seq * kvDim;
        const float* pb = probs + (i64)b * qHeads * tt;
        for (int j = 0; j < group; j++) {
            int s = GemmBatched(work, 0, 1, seq, seq, headDim, 1.f,
                dOut + qo + j * headDim, qDim, (i64)group * headDim,
                v + ko, kvDim, headDim,
                0.f, scratch + (i64)j * tt, seq, (i64)group * tt, kvHeads);
            if (s) return s;
            s = GemmBatched(work, 1, 0, seq, headDim, seq, 1.f,
                pb + (i64)j * tt, seq, (i64)group * tt,
                dOut + qo + j * headDim, qDim, (i64)group * headDim,
                1.f, dv + ko, kvDim, headDim, kvHeads);
            if (s) return s;
        }
        k_attnx_softmax_bwd<<<(unsigned)(qHeads * seq), threads, 0, TrainStream()>>>(seq, qHeads, pb, scratch,
            capped ? capped + (i64)b * qHeads * tt : nullptr, cap, scale,
            dProfile ? dProfile + (i64)b * seq * qHeads * extent : nullptr, extent,
            dSinks ? dSinks + (i64)b * seq * qHeads : nullptr);
        for (int j = 0; j < group; j++) {
            int s = GemmBatched(work, 0, 0, seq, headDim, seq, 1.f,
                scratch + (i64)j * tt, seq, (i64)group * tt,
                k + ko, kvDim, headDim,
                1.f, dq + qo + j * headDim, qDim, (i64)group * headDim, kvHeads);
            if (s) return s;
            s = GemmBatched(work, 1, 0, seq, headDim, seq, 1.f,
                scratch + (i64)j * tt, seq, (i64)group * tt,
                q + qo + j * headDim, qDim, (i64)group * headDim,
                1.f, dk + ko, kvDim, headDim, kvHeads);
            if (s) return s;
        }
    }
    return Status();
}

AMQT_EXPORT int amqt_attnx_bwd(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
    const float* q, const float* k, const float* v, const float* probs, const float* capped, const float* dOut,
    float* dq, float* dk, float* dv, float* scratch, float* dProfile, int extent, float* dSinks) {
    return amqt_attnx_bwd_impl(batch, seq, qHeads, kvHeads, headDim, scale, cap, q, k, v, probs, capped, dOut, dq, dk, dv, scratch, dProfile, extent, dSinks, nullptr);
}

#ifndef AMQL_HIP
AMQT_EXPORT int amqt_attnx_bwd_bf16(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
    const float* q, const float* k, const float* v, const float* probs, const float* capped, const float* dOut,
    float* dq, float* dk, float* dv, float* scratch, float* dProfile, int extent, float* dSinks, unsigned short* work) {
    return amqt_attnx_bwd_impl(batch, seq, qHeads, kvHeads, headDim, scale, cap, q, k, v, probs, capped, dOut, dq, dk, dv, scratch, dProfile, extent, dSinks, work);
}
#endif

// ══ SOAP-Muon (src/Amql.Train/Training/SoapMuon.cs) ══════════════════════════
// The two factorisations the optimiser needs on small square matrices (the side
// of a weight it preconditions, k × k) and its one elementwise step. The
// tensors are row-major and cuSOLVER is column-major: QR transposes in and out;
// the eigendecomposition reads the row-major upper triangle (the column-major
// lower one) of a symmetric matrix. CpuBackend.Soap.cs is the reference.

static cusolverDnHandle_t gSolver = nullptr;   // on the trainer's stream, as every kernel here
static void* gSolverWork = nullptr;
static size_t gSolverWorkBytes = 0;
static int* gSolverInfo = nullptr;

static int SolverWork(size_t bytes, void** p) {
    if (!gSolver) {
        if (cusolverDnCreate(&gSolver) != CUSOLVER_STATUS_SUCCESS) return -1;
        if (cusolverDnSetStream(gSolver, gTrain) != CUSOLVER_STATUS_SUCCESS) { cusolverDnDestroy(gSolver); gSolver = nullptr; return -1; }
    }
    if (!gSolverInfo && cudaMalloc(&gSolverInfo, sizeof(int)) != cudaSuccess) return -2;
    if (bytes > gSolverWorkBytes) {
        // The last factorisation may still be reading it.
        if (gSolverWork && cudaStreamSynchronize(gTrain) != cudaSuccess) return -3;
        if (gSolverWork) cudaFree(gSolverWork);
        gSolverWork = nullptr;
        gSolverWorkBytes = 0;
        if (cudaMalloc(&gSolverWork, bytes) != cudaSuccess) return -3;
        gSolverWorkBytes = bytes;
    }
    *p = gSolverWork;
    return 0;
}

static int SolverInfo() {
    int info = 0;
    if (cudaMemcpyAsync(&info, gSolverInfo, sizeof(int), cudaMemcpyDeviceToHost, gTrain) != cudaSuccess ||
        cudaStreamSynchronize(gTrain) != cudaSuccess) return -4;
    return info;
}

// y (cols × rows, row-major) = xᵀ, x rows × cols row-major.
template <typename TI, typename TO>
__global__ void k_soap_transpose(int rows, int cols, const TI* x, TO* y) {
    GRID_STRIDE(i, (i64)rows * cols) {
        i64 r = i / cols, c = i % cols;
        y[c * rows + r] = (TO)x[i];
    }
}

// Column-major eigenvectors (columns ascending) to row-major columns descending.
template <typename T>
__global__ void k_soap_eig_out(int n, const T* a, const T* w, float* vectors, float* values) {
    GRID_STRIDE(i, (i64)n * n) {
        i64 r = i / n, j = i % n;
        vectors[i] = (float)a[(n - 1 - j) * (i64)n + r];
        if (r == 0) values[j] = (float)w[n - 1 - j];
    }
}

// q (n × n) = the orthonormal factor of a = QR (Householder: geqrf, then orgqr).
AMQT_EXPORT int amqt_qr(int n, const float* a, float* q) { AMQL_BIND_DEVICE();
    if (n <= 0) return 0;
    void* work;
    int rc = SolverWork(16, &work);
    if (rc) return rc;
    int l1 = 0, l2 = 0;
    // The size queries read no values: the output stands in for the matrix and tau.
    if (cusolverDnSgeqrf_bufferSize(gSolver, n, n, q, n, &l1) != CUSOLVER_STATUS_SUCCESS) return -5;
    if (cusolverDnSorgqr_bufferSize(gSolver, n, n, n, q, n, q, &l2) != CUSOLVER_STATUS_SUCCESS) return -6;
    int lwork = l1 > l2 ? l1 : l2;
    rc = SolverWork(((size_t)n * n + n + lwork) * sizeof(float), &work);
    if (rc) return rc;
    float* A = (float*)work;
    float* tau = A + (i64)n * n;
    float* lw = tau + n;
    k_soap_transpose<float, float><<<Blocks((i64)n * n), 256, 0, TrainStream()>>>(n, n, a, A);   // row-major a, column-major A
    if (cusolverDnSgeqrf(gSolver, n, n, A, n, tau, lw, lwork, gSolverInfo) != CUSOLVER_STATUS_SUCCESS) return -7;
    if ((rc = SolverInfo()) != 0) return rc < 0 ? rc : -100 - rc;
    if (cusolverDnSorgqr(gSolver, n, n, n, A, n, tau, lw, lwork, gSolverInfo) != CUSOLVER_STATUS_SUCCESS) return -8;
    if ((rc = SolverInfo()) != 0) return rc < 0 ? rc : -100 - rc;
    k_soap_transpose<float, float><<<Blocks((i64)n * n), 256, 0, TrainStream()>>>(n, n, A, q);   // column-major Q, row-major q
    return Status();
}

// a = V diag(values) Vᵀ for a symmetric n × n (only its row-major upper triangle
// is read): vectors' column j the eigenvector of values[j], descending. Computed
// in f64 (syevd), given back in f32.
AMQT_EXPORT int amqt_eigh(int n, const float* a, float* vectors, float* values) { AMQL_BIND_DEVICE();
    if (n <= 0) return 0;
    void* work;
    int rc = SolverWork(16, &work);   // makes the solver handle
    if (rc) return rc;
    int lwork = 0;
    // In f64 always: f32 syevd is accurate only relative to the largest eigenvalue, so the eigenvectors of
    // small eigenvalues (1e-6 of the largest: 5e-2 off) differ from the managed backend's; once a weight, so cheap.
    if (cusolverDnDsyevd_bufferSize(gSolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, (double*)nullptr, n,
            (double*)nullptr, &lwork) != CUSOLVER_STATUS_SUCCESS) return -10;
    rc = SolverWork(((size_t)n * n + n + lwork) * sizeof(double), &work);
    if (rc) return rc;
    double* D = (double*)work;
    double* dw = D + (i64)n * n;
    double* dl = dw + n;
    k_soap_transpose<float, double><<<Blocks((i64)n * n), 256, 0, TrainStream()>>>(n, n, a, D);   // the same triangle, widened
    if (cusolverDnDsyevd(gSolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, D, n, dw, dl, lwork, gSolverInfo)
        != CUSOLVER_STATUS_SUCCESS) return -11;
    if ((rc = SolverInfo()) != 0) return rc < 0 ? rc : -100 - rc;
    k_soap_eig_out<double><<<Blocks((i64)n * n), 256, 0, TrainStream()>>>(n, D, dw, vectors, values);
    return Status();
}

__global__ void k_div_sqrt(i64 n, float eps, const float* x, const float* v, float* y) {
    GRID_STRIDE(i, n) y[i] = x[i] / (sqrtf(v[i]) + eps);
}

// y = x / (√v + eps), elementwise (y may be x).
AMQT_EXPORT int amqt_div_sqrt(i64 n, float eps, const float* x, const float* v, float* y) { AMQL_BIND_DEVICE();
    k_div_sqrt<<<Blocks(n), 256, 0, TrainStream()>>>(n, eps, x, v, y);
    return Status();
}

// ══ Rowan (src/Amql.Train/Backend/IBackend.Rowan.cs) ═════════════════════════
// Row-wise adaptive Nesterov (docs/rowan.md): a block a row, the row sums in
// double as the CPU reference accumulates them. The elementwise arithmetic is
// f32, as k_adamw's. The BF16 pack/unpack of the compact form is the NVFP4
// section's (below, bit for bit Nvfp4Codec); declared here so the step's kernel
// can sit with its own.
__device__ __forceinline__ float nv_bf16(unsigned short h);
__device__ __forceinline__ unsigned short nv_bf16_encode(float x);

__global__ void k_row_squares(int cols, const float* x, float* row) {
    i64 r = blockIdx.x;
    const float* xr = x + r * cols;
    double acc = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) acc += (double)xr[c] * xr[c];
    acc = block_sum(acc);
    if (threadIdx.x == 0) row[r] = (float)acc;
}

AMQT_EXPORT int amqt_row_squares(int rows, int cols, const float* x, float* row) { AMQL_BIND_DEVICE();
    if (rows <= 0) return 0;
    k_row_squares<<<rows, 256, 0, TrainStream()>>>(cols, x, row);
    return Status();
}

// Only thread zero consumes these sums. Reduce both norms together, with one
// barrier and no broadcast. Each call uses distinct scratch (different N).
// For 256 threads the first two final-warp offsets (16 and 8) add only zeros.
template<int N>
__device__ __forceinline__ void rowan_sums(double (&v)[N]) {
    __shared__ double partial[N][8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        #pragma unroll
        for (int k = 0; k < N; ++k) v[k] += __shfl_down_sync(0xffffffff, v[k], o);
    }
    #pragma unroll
    for (int k = 0; k < N; ++k) if (lane == 0) partial[k][warp] = v[k];
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int k = 0; k < N; ++k) v[k] = lane < 8 ? partial[k][lane] : 0.;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            #pragma unroll
            for (int k = 0; k < N; ++k) v[k] += __shfl_down_sync(0xffffffff, v[k], o);
        }
    }
}

// The whole step, a block a row: the moments and the look-ahead (kept in shared
// memory while cols ≤ 12288 — 48 KB, the default dynamic limit; wider rows
// recompute it in the apply pass from the updated m and the untouched g, the
// same f32 arithmetic), the row second moment, the trust-capped scale, and the
// apply that also accumulates the next step's weight-row norms. g is read only.
// The launch is 256 threads (one block a row) whatever the width: every kernel that launches a block
// per row here does, and the reduction is a sum of doubles either way. A square m == n matrix
// (rows == cols) gets the same treatment — no rows == cols special case anywhere in the kernel or its
// launch — so a square weight is stepped exactly as a same-width rectangular one is.
__global__ void k_rowan_step(int cols, float* p, const float* g, float* m, float* rowV, float* rowW2,
        float lr, float b1, float b2, float bc1, float bc2, float eps, float trust, float floor, float decay) {
    extern __shared__ float su[];
    i64 r = blockIdx.x;
    const float* gr = g + r * cols;
    float* mr = m + r * cols;
    float* pr = p + r * cols;
    bool keep = cols <= 12288;
    double g2 = 0, u2 = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float gi = gr[c];
        float mi = b1 * mr[c] + (1.f - b1) * gi;
        float ui = (b1 * mi + (1.f - b1) * gi) / bc1;
        mr[c] = mi;
        if (keep) su[c] = ui;
        g2 += (double)gi * gi;
        u2 += (double)ui * ui;
    }
    double norms[] = {g2, u2};
    rowan_sums(norms);
    g2 = norms[0];
    u2 = norms[1];
    __shared__ float srow;
    if (threadIdx.x == 0) {
        float rv = (float)(b2 * (double)rowV[r] + (1. - b2) * g2 / cols);
        rowV[r] = rv;
        float denom = sqrtf(rv / bc2) + eps;
        float unorm = sqrtf((float)u2);
        float lambda = 1.f;
        if (trust > 0.f && unorm > 0.f) {
            float allowed = trust * (sqrtf(rowW2[r]) + floor * sqrtf((float)cols));
            lambda = fminf(1.f, allowed / (lr * unorm / denom));
        }
        srow = denom > 0.f ? lr * lambda / denom : 0.f;
    }
    __syncthreads();
    float s = srow;
    double acc = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float ui = keep ? su[c] : (b1 * mr[c] + (1.f - b1) * gr[c]) / bc1;
        float old = pr[c];
        acc += (double)old * old;
        pr[c] = decay * old - s * ui;
    }
    double weight[] = {acc};
    rowan_sums(weight);
    if (threadIdx.x == 0) rowW2[r] = (float)weight[0];
}

AMQT_EXPORT int amqt_rowan_step(int rows, int cols, float* p, const float* g, float* m, float* rowV, float* rowW2,
        float lr, float b1, float b2, float bc1, float bc2, float eps, float trust, float floor, float decay) {
    AMQL_BIND_DEVICE();
    if (rows <= 0) return 0;
    size_t shared = cols <= 12288 ? (size_t)cols * sizeof(float) : 0;
    k_rowan_step<<<rows, 256, shared, TrainStream()>>>(cols, p, g, m, rowV, rowW2, lr, b1, b2, bc1, bc2, eps, trust, floor, decay);
    return Status();
}

// The same step with the moment held packed BF16 (an unsigned short an element, Nvfp4Codec's
// round-to-nearest-even, bit for bit the CPU backend's): the state is the quantised M — mi is
// computed in f32, stored rounded, and U is evaluated at the stored value, so the shared-memory
// path, the wide-row recompute (cols > 12288) and the CPU's rented buffer are the same arithmetic,
// and the trust cap's ‖U‖ is the norm of the update actually applied.
__global__ void k_rowan_step_bf16(int cols, float* p, const float* g, unsigned short* m, float* rowV, float* rowW2,
        float lr, float b1, float b2, float bc1, float bc2, float eps, float trust, float floor, float decay) {
    extern __shared__ float su[];
    i64 r = blockIdx.x;
    const float* gr = g + r * cols;
    unsigned short* mr = m + r * cols;
    float* pr = p + r * cols;
    bool keep = cols <= 12288;
    double g2 = 0, u2 = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float gi = gr[c];
        float mi = b1 * nv_bf16(mr[c]) + (1.f - b1) * gi;
        mr[c] = nv_bf16_encode(mi);
        float mq = nv_bf16(mr[c]);
        float ui = (b1 * mq + (1.f - b1) * gi) / bc1;
        if (keep) su[c] = ui;
        g2 += (double)gi * gi;
        u2 += (double)ui * ui;
    }
    double norms[] = {g2, u2};
    rowan_sums(norms);
    g2 = norms[0];
    u2 = norms[1];
    __shared__ float srow;
    if (threadIdx.x == 0) {
        float rv = (float)(b2 * (double)rowV[r] + (1. - b2) * g2 / cols);
        rowV[r] = rv;
        float denom = sqrtf(rv / bc2) + eps;
        float unorm = sqrtf((float)u2);
        float lambda = 1.f;
        if (trust > 0.f && unorm > 0.f) {
            float allowed = trust * (sqrtf(rowW2[r]) + floor * sqrtf((float)cols));
            lambda = fminf(1.f, allowed / (lr * unorm / denom));
        }
        srow = denom > 0.f ? lr * lambda / denom : 0.f;
    }
    __syncthreads();
    float s = srow;
    double acc = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float ui = keep ? su[c] : (b1 * nv_bf16(mr[c]) + (1.f - b1) * gr[c]) / bc1;
        float old = pr[c];
        acc += (double)old * old;
        pr[c] = decay * old - s * ui;
    }
    double weight[] = {acc};
    rowan_sums(weight);
    if (threadIdx.x == 0) rowW2[r] = (float)weight[0];
}

AMQT_EXPORT int amqt_rowan_step_bf16(int rows, int cols, float* p, const float* g, void* m, float* rowV, float* rowW2,
        float lr, float b1, float b2, float bc1, float bc2, float eps, float trust, float floor, float decay) {
    AMQL_BIND_DEVICE();
    if (rows <= 0) return 0;
    size_t shared = cols <= 12288 ? (size_t)cols * sizeof(float) : 0;
    k_rowan_step_bf16<<<rows, 256, shared, TrainStream()>>>(cols, p, g, (unsigned short*)m, rowV, rowW2, lr, b1, b2, bc1, bc2, eps, trust, floor, decay);
    return Status();
}

// ══ Native NVFP4 training (IBackend.Nvfp4.cs) ════════════════════════════════
// Weights held as their FP4 codes (two to a byte, even element low), E4M3 block
// scales of 16 and a f32 global; residuals and compact optimiser moments packed
// beside them. Bit for bit Nvfp4Codec (src/Amql.Train/Backend/Nvfp4Codec.cs):
// every product and sum is a single rounded operation (__fmul_rn and friends),
// so nothing is contracted into a fused multiply-add.

__constant__ float c_fp4_grid[8] = { 0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f };

__device__ __forceinline__ float nv_e4m3(unsigned int b) {
    int e = (b >> 3) & 0xF, m = b & 7;
    float v;
    if (e == 0) v = __fmul_rn((float)m, 1.f / 512.f);
    else if (e == 0xF && m == 7) v = __int_as_float(0x7FC00000);
    else v = __int_as_float(((e - 7 + 127) << 23) | (m << 20));
    return (b & 0x80) ? -v : v;
}

__device__ __forceinline__ unsigned int nv_e4m3_encode(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned int sign = (bits >> 24) & 0x80;
    float a = fabsf(x);
    if (!(a > 0.f)) return isnan(x) ? 0u : sign;
    if (a >= 448.f) return sign | 0x7E;
    if (a < 1.f / 64.f) {
        float q = __fmul_rn(a, 512.f);
        int m = (int)q;
        float frac = __fsub_rn(q, (float)m);
        if (frac > 0.5f || (frac == 0.5f && (m & 1) == 1)) m++;
        return sign | (unsigned int)m;
    }
    unsigned int ab = __float_as_uint(a);
    int exp = (int)(ab >> 23) - 127;
    unsigned int mant = ab & 0x7FFFFF;
    unsigned int keep = mant >> 20, rest = mant & 0xFFFFF;
    if (rest > 0x80000 || (rest == 0x80000 && (keep & 1) == 1)) keep++;
    int field = exp + 7;
    if (keep == 8) { keep = 0; field++; }
    if (field > 15 || (field == 15 && keep == 7)) return sign | 0x7E;
    return sign | ((unsigned int)field << 3) | keep;
}

__device__ __forceinline__ float nv_bf16(unsigned short h) { return __uint_as_float(((unsigned int)h) << 16); }

__device__ __forceinline__ unsigned short nv_bf16_encode(float x) {
    unsigned int bits = __float_as_uint(x);
    if (isnan(x)) return (unsigned short)((bits >> 16) | 0x40);
    return (unsigned short)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ unsigned long long nv_mix(unsigned long long z) {
    z ^= z >> 30; z *= 0xBF58476D1CE4E5B9ULL;
    z ^= z >> 27; z *= 0x94D049BB133111EBULL;
    z ^= z >> 31; return z;
}

__device__ __forceinline__ float nv_uniform(unsigned long long key, i64 element) {
    return __fmul_rn((float)(nv_mix(key + (unsigned long long)(element + 1) * 0x9E3779B97F4A7C15ULL) >> 40), 1.f / 16777216.f);
}

__device__ __forceinline__ float nv_code(int code, float scale, float global) {
    float v = __fmul_rn(__fmul_rn(c_fp4_grid[code & 7], scale), global);
    return (code & 8) ? -v : v;
}

__device__ __forceinline__ int nv_nibble(const uint8_t* codes, i64 j) {
    uint8_t b = codes[j >> 1];
    return (j & 1) ? (b >> 4) : (b & 0xF);
}

__device__ __forceinline__ float nv_residual(const uint8_t* res, int kind, i64 j) {
    if (kind == 1) return __fmul_rn(nv_e4m3(res[j]), 1.f / 128.f);
    if (kind == 2) return nv_bf16((unsigned short)(res[2 * j] | (res[2 * j + 1] << 8)));
    return 0.f;
}

__global__ void k_nvfp4_decode(i64 n, const uint8_t* codes, const uint8_t* scales, float global, i64 first,
                               const uint8_t* res, int kind, float* y) {
    GRID_STRIDE(i, n) {
        i64 j = first + i;
        float scale = nv_e4m3(scales[j / 16]);
        float v = nv_code(nv_nibble(codes, j), scale, global);
        if (kind != 0) v = __fadd_rn(v, __fmul_rn(nv_residual(res, kind, j), __fmul_rn(scale, global)));
        y[i] = v;
    }
}

AMQT_EXPORT int amqt_nvfp4_decode(i64 n, const void* codes, const void* scales, float global, i64 first, const void* res, int kind, float* y) {
    AMQL_BIND_DEVICE();
    if (n <= 0) return 0;
    k_nvfp4_decode<<<Blocks(n), 256, 0, TrainStream()>>>(n, (const uint8_t*)codes, (const uint8_t*)scales, global, first,
                                       (const uint8_t*)res, res ? kind : 0, y);
    return Status();
}

// One element: its new code, the residual in steps, and whether it saturated (Nvfp4Codec.EncodeElement).
__device__ __forceinline__ int nv_encode_element(float x, int old, float scale, float global, int nearest, float u,
                                                 float* resid, int* saturated) {
    *saturated = 0;
    float step = __fmul_rn(scale, global);
    if (!(step > 0.f)) { *resid = 0.f; return old; }
    float a = fabsf(x);
    int negative = (__float_as_uint(x) >> 31) != 0;
    int k;
    float top = __fmul_rn(__fmul_rn(c_fp4_grid[7], scale), global);
    if (!(a < top)) { k = 7; *saturated = a > top; }
    else {
        k = 0;
        while (k < 6 && __fmul_rn(__fmul_rn(c_fp4_grid[k + 1], scale), global) <= a) k++;
        float lo = __fmul_rn(__fmul_rn(c_fp4_grid[k], scale), global);
        float hi = __fmul_rn(__fmul_rn(c_fp4_grid[k + 1], scale), global);
        int up = nearest ? (__fsub_rn(a, lo) > __fsub_rn(hi, a)) : (u < __fdiv_rn(__fsub_rn(a, lo), __fsub_rn(hi, lo)));
        if (up) k++;
    }
    int code = k == 0 ? (old & 8) : (k | (negative ? 8 : 0));
    if (*saturated || isnan(x)) *resid = 0.f;
    else *resid = __fdiv_rn(__fsub_rn(x, nv_code(code, scale, global)), step);
    return code;
}

// A thread a pair of elements (one byte of codes); counts per block, then one atomic each.
__global__ void k_nvfp4_encode(i64 pairs, const float* w, uint8_t* codes, const uint8_t* scales, float global, i64 first,
                               uint8_t* res, int kind, int nearest, unsigned long long key, i64 elementBase,
                               unsigned long long* stats) {
    __shared__ unsigned long long sChanged, sSaturated;
    if (threadIdx.x == 0) { sChanged = 0; sSaturated = 0; }
    __syncthreads();
    unsigned long long changed = 0, saturated = 0;
    GRID_STRIDE(pair, pairs) {
        i64 j0 = first + 2 * pair;
        uint8_t byte = codes[j0 >> 1];
        uint8_t out = byte;
        for (int h = 0; h < 2; h++) {
            i64 i = 2 * pair + h, j = j0 + h;
            float scale = nv_e4m3(scales[j / 16]);
            int old = h ? (byte >> 4) : (byte & 0xF);
            float u = nearest ? 0.f : nv_uniform(key, elementBase + i);
            float r; int sat;
            int code = nv_encode_element(w[i], old, scale, global, nearest, u, &r, &sat);
            out = h ? (uint8_t)((out & 0x0F) | (code << 4)) : (uint8_t)((out & 0xF0) | code);
            changed += code != old; saturated += sat;
            if (kind == 1) res[j] = (uint8_t)nv_e4m3_encode(__fmul_rn(r, 128.f));
            else if (kind == 2) { unsigned short b = nv_bf16_encode(r); res[2 * j] = (uint8_t)b; res[2 * j + 1] = (uint8_t)(b >> 8); }
        }
        codes[j0 >> 1] = out;
    }
    if (changed) atomicAdd(&sChanged, changed);
    if (saturated) atomicAdd(&sSaturated, saturated);
    __syncthreads();
    if (threadIdx.x == 0) {
        if (sChanged) atomicAdd(&stats[0], sChanged);
        if (sSaturated) atomicAdd(&stats[1], sSaturated);
    }
}

AMQT_EXPORT int amqt_nvfp4_encode(i64 n, const float* w, void* codes, const void* scales, float global, i64 first, void* res,
                                  int kind, int nearest, unsigned long long key, i64 elementBase, void* stats) {
    AMQL_BIND_DEVICE();
    if ((first & 1) || (n & 1)) return -1000;
    if (n <= 0) return 0;
    i64 pairs = n / 2;
    k_nvfp4_encode<<<Blocks(pairs), 256, 0, TrainStream()>>>(pairs, w, (uint8_t*)codes, (const uint8_t*)scales, global, first,
                                           (uint8_t*)res, res ? kind : 0, nearest, key, elementBase, (unsigned long long*)stats);
    return Status();
}

// AdamW's arithmetic on one element (k_adamw's formula, with no contraction).
__device__ __forceinline__ void nv_adamw(float* p, float g, float* m, float* v, float lr, float b1, float b2, float eps, float wd,
                                         float bc1, float bc2) {
    float mi = __fadd_rn(__fmul_rn(b1, *m), __fmul_rn(__fsub_rn(1.f, b1), g));
    float vi = __fadd_rn(__fmul_rn(b2, *v), __fmul_rn(__fmul_rn(__fsub_rn(1.f, b2), g), g));
    *m = mi; *v = vi;
    float mh = __fdiv_rn(mi, bc1), vh = __fdiv_rn(vi, bc2);
    float pi = *p;
    *p = __fsub_rn(pi, __fmul_rn(lr, __fadd_rn(__fdiv_rn(mh, __fadd_rn(__fsqrt_rn(vh), eps)), __fmul_rn(wd, pi))));
}

__global__ void k_adamw_bf16(i64 n, float* p, const float* g, unsigned short* m, unsigned short* v, float lr, float b1, float b2,
                             float eps, float wd, float bc1, float bc2) {
    GRID_STRIDE(i, n) {
        float mi = nv_bf16(m[i]), vi = nv_bf16(v[i]);
        nv_adamw(&p[i], g[i], &mi, &vi, lr, b1, b2, eps, wd, bc1, bc2);
        m[i] = nv_bf16_encode(mi); v[i] = nv_bf16_encode(vi);
    }
}

// Nearest entry of a sorted 256-entry map, ties to the lower index (Nvfp4Codec.Nearest).
__device__ __forceinline__ int nv_nearest(const float* map, float x) {
    if (!(x > map[0])) return 0;
    if (x >= map[255]) return 255;
    int lo = 0, hi = 255;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (map[mid] < x) lo = mid + 1; else hi = mid; }
    return __fsub_rn(x, map[lo - 1]) <= __fsub_rn(map[lo], x) ? lo - 1 : lo;
}

__device__ __forceinline__ float block_max256(float v, float* shared) {
    shared[threadIdx.x] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + s]);
        __syncthreads();
    }
    float r = shared[0];
    __syncthreads();
    return r;
}

// A block of 256 threads a quantisation block of 256 elements.
__global__ void k_adamw_8bit(i64 n, float* p, const float* g, uint8_t* mq, uint8_t* vq, float* absM, float* absV, const float* maps,
                             float lr, float b1, float b2, float eps, float wd, float bc1, float bc2) {
    __shared__ float smap[512];
    __shared__ float red[256];
    for (int t = threadIdx.x; t < 512; t += blockDim.x) smap[t] = maps[t];
    __syncthreads();
    i64 blk = blockIdx.x;
    i64 i = blk * 256 + threadIdx.x;
    bool live = i < n;
    float mi = 0.f, vi = 0.f;
    if (live) {
        mi = __fmul_rn(smap[mq[i]], absM[blk]);
        vi = __fmul_rn(smap[256 + vq[i]], absV[blk]);
        nv_adamw(&p[i], g[i], &mi, &vi, lr, b1, b2, eps, wd, bc1, bc2);
    }
    float peakM = block_max256(live ? fabsf(mi) : 0.f, red);
    float peakV = block_max256(live ? fabsf(vi) : 0.f, red);
    if (live) {
        mq[i] = (uint8_t)nv_nearest(smap, peakM > 0.f ? __fdiv_rn(mi, peakM) : 0.f);
        vq[i] = (uint8_t)nv_nearest(smap + 256, peakV > 0.f ? __fdiv_rn(vi, peakV) : 0.f);
    }
    if (threadIdx.x == 0) { absM[blk] = peakM; absV[blk] = peakV; }
}

AMQT_EXPORT int amqt_adamw_compact(i64 n, float* p, const float* g, void* m, void* v, int format, const float* maps,
                                   float lr, float b1, float b2, float eps, float wd, float bc1, float bc2) {
    AMQL_BIND_DEVICE();
    if (n <= 0) return 0;
    if (format == 1) {
        k_adamw_bf16<<<Blocks(n), 256, 0, TrainStream()>>>(n, p, g, (unsigned short*)m, (unsigned short*)v, lr, b1, b2, eps, wd, bc1, bc2);
    } else if (format == 2) {
        i64 blocks = (n + 255) / 256, at = (n + 3) / 4;
        k_adamw_8bit<<<(unsigned int)blocks, 256, 0, TrainStream()>>>(n, p, g, (uint8_t*)m, (uint8_t*)v, (float*)m + at, (float*)v + at, maps,
                                                    lr, b1, b2, eps, wd, bc1, bc2);
    } else return -1001;
    return Status();
}

__global__ void k_state_encode_8bit(i64 n, const float* x, uint8_t* q, float* absmax, const float* map) {
    __shared__ float red[256];
    i64 blk = blockIdx.x, i = blk * 256 + threadIdx.x;
    bool live = i < n;
    float xi = live ? x[i] : 0.f;
    float peak = block_max256(fabsf(xi), red);
    if (live) q[i] = (uint8_t)nv_nearest(map, peak > 0.f ? __fdiv_rn(xi, peak) : 0.f);
    if (threadIdx.x == 0) absmax[blk] = peak;
}

__global__ void k_state_decode_8bit(i64 n, const uint8_t* q, const float* absmax, const float* map, float* y) {
    GRID_STRIDE(i, n) y[i] = __fmul_rn(map[q[i]], absmax[i / 256]);
}

__global__ void k_state_bf16(i64 n, const float* x, unsigned short* h, float* y, int encode) {
    GRID_STRIDE(i, n) { if (encode) h[i] = nv_bf16_encode(x[i]); else y[i] = nv_bf16(h[i]); }
}

AMQT_EXPORT int amqt_state_code(i64 n, float* x, void* packed, int format, const float* maps, int isSigned, int encode) {
    AMQL_BIND_DEVICE();
    if (n <= 0) return 0;
    if (format == 1) {
        k_state_bf16<<<Blocks(n), 256, 0, TrainStream()>>>(n, x, (unsigned short*)packed, x, encode);
    } else if (format == 2) {
        const float* map = maps + (isSigned ? 0 : 256);
        i64 at = (n + 3) / 4;
        if (encode) k_state_encode_8bit<<<(unsigned int)((n + 255) / 256), 256, 0, TrainStream()>>>(n, x, (uint8_t*)packed, (float*)packed + at, map);
        else k_state_decode_8bit<<<Blocks(n), 256, 0, TrainStream()>>>(n, (const uint8_t*)packed, (const float*)packed + at, map, x);
    } else return -1001;
    return Status();
}

// ── loop adapter training (src/Amql.Train/Loop/LoopLoss.cs and LoopOps.cs; host twins in CpuBackend.Loop.cs) ──

// y = x ⊙ row, the [cols] row broadcast over every row of x (accumulate: y +=).
__global__ void k_mul_row_bcast(i64 n, int cols, const float* x, const float* row, float* y, int accumulate) {
    GRID_STRIDE(i, n) {
        float v = __fmul_rn(x[i], row[i % cols]);       // rounded on their own (no fused add), as the host twin
        y[i] = accumulate ? __fadd_rn(y[i], v) : v;
    }
}

AMQT_EXPORT int amqt_mul_row_bcast(i64 rows, int cols, const float* x, const float* row, float* y, int accumulate) { AMQL_BIND_DEVICE();
    i64 n = rows * cols;
    if (n == 0) return 0;
    k_mul_row_bcast<<<Blocks(n), 256, 0, TrainStream()>>>(n, cols, x, row, y, accumulate);
    return Status();
}

// out[c] (+)= Σ_r dy[r, c]·x[r, c], summed in double: 32 columns a block, 8 rows of threads.
__global__ void k_column_dot(i64 rows, int cols, const float* dy, const float* x, float* out, int accumulate) {
    __shared__ double part[8][32];
    int c = blockIdx.x * 32 + threadIdx.x;
    double acc = 0;
    if (c < cols) {
        for (i64 r = threadIdx.y; r < rows; r += 8) acc += (double)dy[r * cols + c] * x[r * cols + c];
    }
    part[threadIdx.y][threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.y == 0 && c < cols) {
        double s = 0;
        for (int j = 0; j < 8; j++) s += part[j][threadIdx.x];
        out[c] = accumulate ? out[c] + (float)s : (float)s;
    }
}

AMQT_EXPORT int amqt_column_dot(i64 rows, int cols, const float* dy, const float* x, float* out, int accumulate) { AMQL_BIND_DEVICE();
    if (cols == 0) return 0;
    k_column_dot<<<(unsigned)((cols + 31) / 32), dim3(32, 8), 0, TrainStream()>>>(rows, cols, dy, x, out, accumulate);
    return Status();
}

// A float's bits as an unsigned key in the float's order.
__device__ __forceinline__ unsigned int loop_order_key(float f) {
    unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The row's log-sum-exp in double (the host's LoopLoss.LogSoftmax: max, then Σ exp(z − max)).
__device__ double loop_lse(const float* row, int vocab) {
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) mx = fmaxf(mx, row[i]);
    mx = block_max(mx);
    double sum = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) sum += exp((double)row[i] - mx);
    sum = block_sum(sum);
    return mx + log(sum);
}

// One block a row of logits [rows, vocab] (blockDim a multiple of 32): the row's top k by value, ties to the lower
// index, in that order (ids written as floats: exact below 2^24), their log-probabilities, the summed probability of
// the stop tokens and the loss on the target (0 without one). k ≤ kPow2 ≤ 1024, kPow2 a power of two.
// The k-th largest key by a radix select over the keys' bytes, the keys above it gathered, the ties taken in index
// order, then the k sorted (bitonic). The host twin is LoopTeacherRow.From.
__global__ void k_loop_teachers(int vocab, int k, int kPow2, const float* logits, const int* targets, const int* stops, int nStops,
    float* topIds, float* topLogp, float* stopProb, float* targetNll) {
    extern __shared__ unsigned char loopShared[];
    unsigned int* keys = (unsigned int*)loopShared;
    int* ids = (int*)(keys + kPow2);
    __shared__ unsigned int hist[256];
    __shared__ unsigned int sPrefix;
    __shared__ int sNeed, sCount;
    __shared__ int warpCounts[32];
    i64 r = blockIdx.x;
    const float* row = logits + r * vocab;
    int tid = threadIdx.x, T = blockDim.x;
    double lse = loop_lse(row, vocab);

    unsigned int prefix = 0, mask = 0;
    if (tid == 0) sNeed = k;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += T) hist[i] = 0u;
        __syncthreads();
        for (int i = tid; i < vocab; i += T) {
            unsigned int key = loop_order_key(row[i]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int need = sNeed, d = 255;
            unsigned int above = 0;
            for (; d > 0; d--) {
                if (above + hist[d] >= (unsigned int)need) break;
                above += hist[d];
            }
            sNeed = need - (int)above;
            sPrefix = prefix | ((unsigned int)d << shift);
        }
        __syncthreads();
        prefix = sPrefix;
        mask |= 255u << shift;
        __syncthreads();
    }
    unsigned int kth = prefix;
    int ties = sNeed;
    if (tid == 0) sCount = 0;
    __syncthreads();
    for (int i = tid; i < vocab; i += T) {
        unsigned int key = loop_order_key(row[i]);
        if (key > kth) {
            int p = atomicAdd(&sCount, 1);
            keys[p] = key;
            ids[p] = i;
        }
    }
    __syncthreads();
    int greater = sCount;
    int lane = tid & 31, warp = tid >> 5, warps = T >> 5;
    for (int base = 0, taken = 0; base < vocab && taken < ties; base += T) {
        int i = base + tid;
        int flag = i < vocab && loop_order_key(row[i]) == kth ? 1 : 0;
        unsigned int ballot = __ballot_sync(0xffffffffu, flag);
        if (lane == 0) warpCounts[warp] = __popc(ballot);
        __syncthreads();
        int before = 0, total = 0;
        for (int w = 0; w < warps; w++) {
            if (w < warp) before += warpCounts[w];
            total += warpCounts[w];
        }
        int pos = taken + before + __popc(ballot & ((1u << lane) - 1u));
        if (flag && pos < ties) {
            keys[greater + pos] = kth;
            ids[greater + pos] = i;
        }
        taken += total;
        __syncthreads();
    }
    for (int j = k + tid; j < kPow2; j += T) {
        keys[j] = 0u;
        ids[j] = 0x7fffffff;
    }
    __syncthreads();
    // "Before": a larger key, or an equal key and a lower index.
    for (int size = 2; size <= kPow2; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int t = tid; t < kPow2; t += T) {
                int partner = t ^ stride;
                if (partner > t) {
                    unsigned int ka = keys[t], kb = keys[partner];
                    int ia = ids[t], ib = ids[partner];
                    bool aFirst = ka > kb || (ka == kb && ia < ib);
                    bool swap = (t & size) == 0 ? !aFirst : aFirst;
                    if (swap) {
                        keys[t] = kb; keys[partner] = ka;
                        ids[t] = ib; ids[partner] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int j = tid; j < k; j += T) {
        int id = ids[j];
        topIds[r * k + j] = (float)id;
        topLogp[r * k + j] = (float)((double)row[id] - lse);
    }
    if (tid == 0) {
        double sp = 0;
        for (int s = 0; s < nStops; s++) sp += exp((double)row[stops[s]] - lse);
        stopProb[r] = (float)sp;
        int t = targets[r];
        targetNll[r] = t >= 0 ? (float)(lse - (double)row[t]) : 0.f;
    }
}

AMQT_EXPORT int amqt_loop_teachers(i64 rows, int vocab, int k, const float* logits, const int* targets, const int* stops, int nStops,
    float* topIds, float* topLogp, float* stopProb, float* targetNll) { AMQL_BIND_DEVICE();
    if (k < 1 || k > 1024 || k > vocab || vocab >= (1 << 24)) return -2001;
    if (rows == 0) return 0;
    int kPow2 = 1;
    while (kPow2 < k) kPow2 <<= 1;
    size_t shared = (size_t)kPow2 * 8;
    k_loop_teachers<<<(unsigned)rows, 512, shared, TrainStream()>>>(vocab, k, kPow2, logits, targets, stops, nStops,
        topIds, topLogp, stopProb, targetNll);
    return Status();
}

// One block a row: the loop adapter's loss parts at the row (cross-entropy, top-k KL with the rest as one bucket,
// stop hazard) into parts[r·3 ..], and with grad the row's logits overwritten by its share of ∂L/∂logits. scales[r·5]:
// the CE, KL and hazard scales (the row's weight over its total, times λ), whether the row has a teacher, whether the
// hazard applies. targets[r] < 0: no CE. The formulas and floors are LoopLoss.Row's (its host twin), in double.
__global__ void k_loop_loss(int vocab, int k, float* logits, const int* targets, const int* top, const float* topLogp,
    const float* stopProb, const int* stops, int nStops, const float* scales, float* parts, int grad) {
    extern __shared__ double loopLossShared[];
    double* pTop = loopLossShared;
    double* pStop = loopLossShared + k;
    i64 r = blockIdx.x;
    float* row = logits + r * vocab;
    int tid = threadIdx.x, T = blockDim.x;
    const float* sc = scales + r * 5;
    double ceS = sc[0], klS = sc[1], stopS = sc[2];
    bool teacher = sc[3] != 0.f, stopOn = teacher && sc[4] != 0.f && nStops > 0;
    int target = targets[r];
    double lse = loop_lse(row, vocab);
    double ceLoss = target >= 0 ? lse - (double)row[target] : 0.0;

    double sumT = 0, sumS = 0, kl = 0;
    if (teacher) {
        for (int j = tid; j < k; j += T) {
            int id = top[r * k + j];
            double lt = topLogp[r * k + j], pt = exp(lt), lp = (double)row[id] - lse, p = exp(lp);
            pTop[j] = p;
            sumT += pt;
            sumS += p;
            kl += pt * (lt - lp);
        }
    }
    sumT = block_sum(sumT);
    sumS = block_sum(sumS);
    kl = block_sum(kl);
    double restT = fmax(0.0, 1.0 - sumT), restRaw = 1.0 - sumS, rest = fmax(restRaw, 1e-6);
    bool bucket = teacher && restT > 1e-12;
    if (bucket) kl += restT * (log(restT) - log(rest));

    double raw = 0;
    if (stopOn) {
        for (int s = tid; s < nStops; s += T) {
            double p = exp((double)row[stops[s]] - lse);
            pStop[s] = p;
            raw += p;
        }
    }
    raw = block_sum(raw);
    double q = 0, pc = 0, hazard = 0;
    if (stopOn) {
        q = fmin(fmax((double)stopProb[r], 1e-7), 1 - 1e-7);
        pc = fmin(fmax(raw, 1e-7), 1 - 1e-7);
        hazard = q * (log(q) - log(pc)) + (1 - q) * (log(1 - q) - log(1 - pc));
    }
    if (tid == 0) {
        parts[r * 3] = (float)ceLoss;
        parts[r * 3 + 1] = teacher ? (float)kl : 0.f;
        parts[r * 3 + 2] = (float)hazard;
    }
    if (!grad) return;

    bool klOn = teacher && klS != 0;
    bool restLive = bucket && restRaw >= 1e-6;
    double offK = sumT + (restLive ? restT * (1 - 1 / rest) : 0), onK = sumT + (restLive ? restT : 0);
    bool stopG = stopOn && stopS != 0 && raw == pc;
    double off = stopG ? (q - pc) / (1 - pc) : 0, on = stopG ? 1 - q / pc : 0;
    double base = (target >= 0 ? ceS : 0) + (klOn ? klS * offK : 0) + (stopG ? stopS * off : 0);
    __syncthreads();
    for (int i = tid; i < vocab; i += T) row[i] = (float)(exp((double)row[i] - lse) * base);
    __syncthreads();
    if (klOn) {
        for (int j = tid; j < k; j += T) {
            row[top[r * k + j]] += (float)(klS * pTop[j] * (onK - offK) - klS * exp((double)topLogp[r * k + j]));
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (stopG) for (int s = 0; s < nStops; s++) row[stops[s]] += (float)(stopS * pStop[s] * (on - off));
        if (target >= 0 && ceS != 0) row[target] -= (float)ceS;
    }
}

AMQT_EXPORT int amqt_loop_loss(i64 rows, int vocab, int k, float* logits, const int* targets, const int* top, const float* topLogp,
    const float* stopProb, const int* stops, int nStops, const float* scales, float* parts, int grad) { AMQL_BIND_DEVICE();
    if (k < 0 || k > 1024 || nStops < 0 || nStops > 1024) return -2002;
    if (rows == 0) return 0;
    size_t shared = (size_t)(k + nStops) * 8;
    if (shared == 0) shared = 8;
    k_loop_loss<<<(unsigned)rows, 512, shared, TrainStream()>>>(vocab, k, logits, targets, top, topLogp, stopProb, stops, nStops,
        scales, parts, grad);
    return Status();
}
