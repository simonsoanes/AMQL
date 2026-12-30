// amql_block_attention.cu — a block drafter's attention over whole sequences (IBackend.BlockAttention.cs,
// src/Amql.Train/Backend/CpuBackend.BlockAttention.cs is the reference these kernels are checked against).
//
// Each anchor's `block` query rows attend to the context's keys at the positions their window reaches and to their
// own block's keys, causal: a query at position p = anchor + j sees context positions max(0, p − window + 1) …
// anchor − 1, then block rows 0 … j. The context's keys and values are read in place (row = position), so no
// anchor's window is gathered, and no probabilities are kept: the forward writes each row and head's log-sum-exp and
// the backward rebuilds the probabilities from it.
//
// Arithmetic: dot products, exponentials and the gradients' sums in f32; the softmax's sum and D in double through
// block_sum. D = Σ p·(dO·v) comes from the keys (a first pass), not from the forward's output, so a row's score
// gradients sum to zero however the output was stored.
//
// Determinism: no atomics. Every gradient element is written by exactly one thread block, which adds its sum in a fixed
// order: dq by the block of its (row, head); a context row's dk and dv by the block of its (position, KV head), which
// walks the anchors and rows that see it in order; a block row's dk and dv by the block of its (row, KV head). The
// backward's three kernels share D through a scratch buffer the caller passes.

#include "amql_gpu.h"
#include <cstdint>
#include <cmath>

#if defined(_WIN32) || defined(_MSC_VER)
  #define AMQT_EXPORT extern "C" __declspec(dllexport)
#else
  #define AMQT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

typedef long long i64;

cudaStream_t TrainStream();   // amql_train.cu

static int Status() {
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : -(int)e;
}

struct BlockAttn {
    int anchors, n, qHeads, kvHeads, d, window, block;
    float scale;
    __host__ __device__ int qDim() const { return qHeads * d; }
    __host__ __device__ int kvDim() const { return kvHeads * d; }
    __host__ __device__ int rows() const { return anchors * block; }
    __host__ __device__ int group() const { return qHeads / kvHeads; }
    __host__ __device__ int keysMax() const { return window + block; }
};

// Block-wide sum of one double per thread (blockDim a multiple of 32, ≤ 1024), as amql_train.cu's.
__device__ double ba_block_sum(double v) {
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

__device__ float ba_block_max(float v) {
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

// Two block-wide sums at once (one barrier pair for both).
__device__ void ba_block_sum2(float& a, float& b) {
    __shared__ float sa[32], sb[32];
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_down_sync(0xffffffff, a, o);
        b += __shfl_down_sync(0xffffffff, b, o);
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (lane == 0) { sa[warp] = a; sb[warp] = b; }
    __syncthreads();
    a = threadIdx.x < warps ? sa[threadIdx.x] : 0.f;
    b = threadIdx.x < warps ? sb[threadIdx.x] : 0.f;
    if (warp == 0) {
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_down_sync(0xffffffff, a, o);
            b += __shfl_down_sync(0xffffffff, b, o);
        }
    }
    __shared__ float ta, tb;
    if (threadIdx.x == 0) { ta = a; tb = b; }
    __syncthreads();
    a = ta;
    b = tb;
}

// The key k of a query row (anchor i at position s, row j): context position from + k, else block row k − (s − from).
__device__ __forceinline__ void ba_key(const BlockAttn& g, int i, int s, int j, int k, int& from, bool& ctx, int& row) {
    from = max(0, s + j - g.window + 1);
    ctx = k < s - from;
    row = ctx ? from + k : i * g.block + (k - (s - from));
}

// Forward: a block a (row, head); a thread a key for the scores, then a thread a channel for the output.
// Shared: q [d], then the row's scores [keysMax].
__global__ void k_block_attn_fwd(BlockAttn g, const float* q, const float* kc, const float* vc, const float* kb, const float* vb,
        const int* at, float* o, float* lse) {
    extern __shared__ float sh[];
    float* sq = sh;
    float* sc = sh + g.d;
    int r = blockIdx.x, h = blockIdx.y, kvh = h / g.group(), i = r / g.block, j = r % g.block, s = at[i];
    int from = max(0, s + j - g.window + 1), keys = s - from + j + 1;
    const float* qr = q + (i64)r * g.qDim() + h * g.d;
    for (int c = threadIdx.x; c < g.d; c += blockDim.x) sq[c] = qr[c];
    __syncthreads();
    float mx = -INFINITY;
    for (int k = threadIdx.x; k < keys; k += blockDim.x) {
        bool ctx = k < s - from;
        int row = ctx ? from + k : i * g.block + (k - (s - from));
        const float* kr = (ctx ? kc : kb) + (i64)row * g.kvDim() + kvh * g.d;
        float dot = 0.f;
        for (int c = 0; c < g.d; c++) dot += sq[c] * kr[c];
        sc[k] = dot * g.scale;
        mx = fmaxf(mx, sc[k]);
    }
    mx = ba_block_max(mx);
    double sum = 0;
    for (int k = threadIdx.x; k < keys; k += blockDim.x) {
        float e = expf(sc[k] - mx);
        sc[k] = e;
        sum += e;
    }
    sum = ba_block_sum(sum);
    float inv = (float)(1.0 / sum);
    float* orow = o + (i64)r * g.qDim() + h * g.d;
    for (int c = threadIdx.x; c < g.d; c += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < keys; k++) {
            bool ctx = k < s - from;
            int row = ctx ? from + k : i * g.block + (k - (s - from));
            acc += sc[k] * (ctx ? vc : vb)[(i64)row * g.kvDim() + kvh * g.d + c];
        }
        orow[c] = acc * inv;
    }
    if (threadIdx.x == 0) lse[(i64)r * g.qHeads + h] = (float)(mx + log(sum));
}

// Backward, first kernel: a block a (row, head). D from the keys, then dS, then dq; D kept for the key kernels.
// Shared: q [d], dO [d], then p·… [keysMax] and dP [keysMax].
__global__ void k_block_attn_dq(BlockAttn g, const float* q, const float* kc, const float* vc, const float* kb, const float* vb,
        const int* at, const float* lse, const float* dO, float* dq, float* dBuf) {
    extern __shared__ float sh[];
    float* sq = sh;
    float* sdo = sh + g.d;
    float* sp = sh + 2 * g.d;
    float* sdp = sp + g.keysMax();
    int r = blockIdx.x, h = blockIdx.y, kvh = h / g.group(), i = r / g.block, j = r % g.block, s = at[i];
    int from = max(0, s + j - g.window + 1), keys = s - from + j + 1;
    i64 qAt = (i64)r * g.qDim() + h * g.d;
    for (int c = threadIdx.x; c < g.d; c += blockDim.x) {
        sq[c] = q[qAt + c];
        sdo[c] = dO[qAt + c];
    }
    __syncthreads();
    float l = lse[(i64)r * g.qHeads + h];
    double dd = 0;
    for (int k = threadIdx.x; k < keys; k += blockDim.x) {
        bool ctx = k < s - from;
        int row = ctx ? from + k : i * g.block + (k - (s - from));
        i64 kAt = (i64)row * g.kvDim() + kvh * g.d;
        const float* kr = (ctx ? kc : kb) + kAt;
        const float* vr = (ctx ? vc : vb) + kAt;
        float dot = 0.f, dp = 0.f;
        for (int c = 0; c < g.d; c++) {
            dot += sq[c] * kr[c];
            dp += sdo[c] * vr[c];
        }
        float p = expf(dot * g.scale - l);
        sp[k] = p;
        sdp[k] = dp;
        dd += (double)p * dp;
    }
    dd = ba_block_sum(dd);
    for (int k = threadIdx.x; k < keys; k += blockDim.x) sp[k] = sp[k] * (sdp[k] - (float)dd) * g.scale;   // dS
    __syncthreads();
    for (int c = threadIdx.x; c < g.d; c += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < keys; k++) {
            bool ctx = k < s - from;
            int row = ctx ? from + k : i * g.block + (k - (s - from));
            acc += sp[k] * (ctx ? kc : kb)[(i64)row * g.kvDim() + kvh * g.d + c];
        }
        dq[qAt + c] += acc;
    }
    if (threadIdx.x == 0) dBuf[(i64)r * g.qHeads + h] = (float)dd;
}

// One query row and head's part of a key's gradients: its p and dS against key row kr / vr, a thread a channel.
__device__ __forceinline__ void ba_key_grad(const BlockAttn& g, const float* q, const float* dO, const float* lse, const float* dBuf,
        int r, int h, const float* kr, const float* vr, int c, float& dk, float& dv) {
    i64 qAt = (i64)r * g.qDim() + h * g.d;
    float qc = c < g.d ? q[qAt + c] : 0.f, oc = c < g.d ? dO[qAt + c] : 0.f;
    float dot = c < g.d ? qc * kr[c] : 0.f, dp = c < g.d ? oc * vr[c] : 0.f;
    ba_block_sum2(dot, dp);
    float p = expf(dot * g.scale - lse[(i64)r * g.qHeads + h]);
    float ds = p * (dp - dBuf[(i64)r * g.qHeads + h]) * g.scale;
    dk += ds * qc;
    dv += p * oc;
}

// Backward, a context row's keys and values: a block a (position, KV head), a thread a channel. It walks every anchor
// in order, and in it the rows whose window reaches the position (anchor > position ≥ anchor + j − window + 1).
__global__ void k_block_attn_dkv_ctx(BlockAttn g, const float* q, const float* kc, const float* vc, const int* at, const float* lse,
        const float* dO, const float* dBuf, float* dkc, float* dvc) {
    int pos = blockIdx.x, kvh = blockIdx.y, c = threadIdx.x;
    i64 kAt = (i64)pos * g.kvDim() + kvh * g.d;
    float dk = 0.f, dv = 0.f;
    for (int i = 0; i < g.anchors; i++) {
        int s = at[i];
        if (s <= pos) continue;
        int last = min(g.block - 1, pos - s + g.window - 1);
        for (int j = 0; j <= last; j++) {
            for (int h = kvh * g.group(); h < (kvh + 1) * g.group(); h++) {
                ba_key_grad(g, q, dO, lse, dBuf, i * g.block + j, h, kc + kAt, vc + kAt, c, dk, dv);
            }
        }
    }
    if (c < g.d) {
        dkc[kAt + c] += dk;
        dvc[kAt + c] += dv;
    }
}

// Backward, a block row's keys and values: a block a (block row, KV head); the rows of its anchor at or after it.
__global__ void k_block_attn_dkv_blk(BlockAttn g, const float* q, const float* kb, const float* vb, const float* lse,
        const float* dO, const float* dBuf, float* dkb, float* dvb) {
    int rk = blockIdx.x, kvh = blockIdx.y, c = threadIdx.x, i = rk / g.block, jk = rk % g.block;
    i64 kAt = (i64)rk * g.kvDim() + kvh * g.d;
    float dk = 0.f, dv = 0.f;
    for (int j = jk; j < g.block; j++) {
        for (int h = kvh * g.group(); h < (kvh + 1) * g.group(); h++) {
            ba_key_grad(g, q, dO, lse, dBuf, i * g.block + j, h, kb + kAt, vb + kAt, c, dk, dv);
        }
    }
    if (c < g.d) {
        dkb[kAt + c] += dk;
        dvb[kAt + c] += dv;
    }
}

static int ba_threads(int d) { int t = ((d + 31) / 32) * 32; return t < 32 ? 32 : (t > 1024 ? 1024 : t); }

static bool ba_valid(const BlockAttn& g) {
    return g.anchors > 0 && g.n > 0 && g.kvHeads > 0 && g.qHeads % g.kvHeads == 0 && g.d > 0 && g.d <= 1024
        && g.block > 0 && g.block <= g.window;
}

AMQT_EXPORT int amqt_block_attention_fwd(int anchors, int n, int qHeads, int kvHeads, int d, float scale, int window, int block,
        const float* q, const float* kc, const float* vc, const float* kb, const float* vb, const int* at, float* o, float* lse) {
    AMQL_BIND_DEVICE();
    BlockAttn g{anchors, n, qHeads, kvHeads, d, window, block, scale};
    if (!ba_valid(g)) return -1000;
    size_t shared = (size_t)(g.d + g.keysMax()) * sizeof(float);
    if (shared > 48 * 1024) cudaFuncSetAttribute(k_block_attn_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared);
    k_block_attn_fwd<<<dim3(g.rows(), qHeads), 128, shared, TrainStream()>>>(g, q, kc, vc, kb, vb, at, o, lse);
    return Status();
}

// dBuf: [anchors·block, qHeads] floats of scratch (D a row and head), written by the first kernel, read by the other two.
AMQT_EXPORT int amqt_block_attention_bwd(int anchors, int n, int qHeads, int kvHeads, int d, float scale, int window, int block,
        const float* q, const float* kc, const float* vc, const float* kb, const float* vb, const int* at, const float* lse,
        const float* dO, float* dq, float* dkc, float* dvc, float* dkb, float* dvb, float* dBuf) {
    AMQL_BIND_DEVICE();
    BlockAttn g{anchors, n, qHeads, kvHeads, d, window, block, scale};
    if (!ba_valid(g)) return -1000;
    cudaStream_t st = TrainStream();
    size_t shared = (size_t)(2 * g.d + 2 * g.keysMax()) * sizeof(float);
    if (shared > 48 * 1024) cudaFuncSetAttribute(k_block_attn_dq, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared);
    k_block_attn_dq<<<dim3(g.rows(), qHeads), 128, shared, st>>>(g, q, kc, vc, kb, vb, at, lse, dO, dq, dBuf);
    int t = ba_threads(d);
    k_block_attn_dkv_ctx<<<dim3(n, kvHeads), t, 0, st>>>(g, q, kc, vc, at, lse, dO, dBuf, dkc, dvc);
    k_block_attn_dkv_blk<<<dim3(g.rows(), kvHeads), t, 0, st>>>(g, q, kb, vb, lse, dO, dBuf, dkb, dvb);
    return Status();
}
