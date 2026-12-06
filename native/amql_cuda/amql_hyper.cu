// amql_hyper.cu — the multi-stream gated residual (hyper-connections) and the
// shared expert's gate, for the device engine. The mathematics is
// GenericRuntime.HyperConnection.cs's and GenericRuntime.cs's, to rounding:
// the residual is [rows, streams·hidden]; each sub-block reads a gated mean of
// the streams and writes back into every stream with its own gate.

#include "amql_engine.h"

// ── grouped RMSNorm ────────────────────────────────────────────────────────
// Each group-wide slice of a width-wide row normalised on its own, times its
// slice of the weight (+ offset): one launch for every stream of every row.

__global__ void norm_grouped_kernel(const float* x, long long ldx, float* out, long long ldo,
    int group, const float* w, float off, float eps)
{
    pdl_wait();
    __shared__ float red[32];
    int r = blockIdx.x, g = blockIdx.y;
    const float* xr = x + (long long)r * ldx + (long long)g * group;
    float* orow = out + (long long)r * ldo + (long long)g * group;
    const float* wg = w + (long long)g * group;
    float ss = 0.f;
    for (int c = threadIdx.x; c < group; c += blockDim.x) { float v = xr[c]; ss += v * v; }
    float inv = rsqrtf(block_sum(ss, red) / group + eps);
    for (int c = threadIdx.x; c < group; c += blockDim.x) orow[c] = xr[c] * inv * (wg[c] + off);
}

AMQE_EXPORT int amqe_norm_grouped(Engine* e, const float* x, long long ldx, float* out, long long ldo,
    int rows, int width, int group, const float* w, float off, float eps)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || group < 1 || width % group != 0) return -100;
    int threads = group >= 1024 ? 1024 : (group >= 512 ? 512 : (group >= 128 ? 128 : 32));
    launch(norm_grouped_kernel, dim3(rows, width / group), threads, 0, e->stream, x, ldx, out, ldo, group, w, off, eps);
    return ok(cudaGetLastError());
}

// ── scaled activation, in place ────────────────────────────────────────────
// y = post · act(pre · x). The hyper read's silu(mix / S) and the write gates'
// 2·sigmoid(inject / S). act: 1 = silu, 4 = sigmoid (as amql_engine.h's codes).

__global__ void act_scaled_kernel(float* x, long long count, float pre, int act, float post)
{
    pdl_wait();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = x[i] * pre;
    v = act == ACT_SILU ? silu(v) : act == ACT_SIGMOID ? sigmoidf_(v) : v;
    x[i] = post * v;
}

AMQE_EXPORT int amqe_act_scaled(Engine* e, float* x, long long count, float pre, int act, float post)
{ AMQL_BIND_DEVICE();
    if (count < 1) return 0;
    launch(act_scaled_kernel, (unsigned)((count + 255) / 256), 256, 0, e->stream, x, count, pre, act, post);
    return ok(cudaGetLastError());
}

// ── the gated read's mean ──────────────────────────────────────────────────
// out[r,i] = Σ_s sigmoid(gates[r,s·h+i]) · normed[r,s·h+i] / S, hidden-wide.

__global__ void hyper_mix_kernel(const float* normed, const float* gates, float* out,
    long long count, int streams, int hidden)
{
    pdl_wait();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= count) return;
    long long r = i / hidden;
    int c = (int)(i % hidden);
    const float* n = normed + r * streams * hidden;
    const float* g = gates + r * streams * hidden;
    float acc = 0.f;
    for (int s = 0; s < streams; s++)
    {
        acc += sigmoidf_(g[(long long)s * hidden + c]) * n[(long long)s * hidden + c];
    }
    out[i] = acc / streams;
}

AMQE_EXPORT int amqe_hyper_mix(Engine* e, const float* normed, const float* gates, float* out,
    int rows, int streams, int hidden)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || streams < 1 || hidden < 1) return -100;
    long long count = (long long)rows * hidden;
    launch(hyper_mix_kernel, (unsigned)((count + 255) / 256), 256, 0, e->stream, normed, gates, out, count, streams, hidden);
    return ok(cudaGetLastError());
}

// ── the whole gated read, one launch, for a step's few rows ────────────────
//
// norm → down → silu(/S) → up → (inject → 2·sigmoid(/S)) → gated mean, the
// seven launches above as one kernel: a block a row, 1024 threads. The normed
// streams and the gates sit in shared memory (2·width·4 bytes, over the static
// limit: opted in), the low-rank mix beside them. Decode and verify rows take
// this; a prompt's many rows keep the cuBLAS path. The sums are the same
// products in a different order, to rounding.

template <typename WT>
__global__ void __launch_bounds__(1024) hyper_read_kernel(const float* x, long long ldx,
    int streams, int hidden, int lowrank, const float* normW, float normOff, float normEps,
    const WT* down, const unsigned char* downScales, const float* downRowScale,
    const WT* up, const unsigned char* upScales, const float* upRowScale,
    const WT* inject, const unsigned char* injectScales, const float* injectRowScale,
    float* read, float* injectOut)
{
    pdl_enter();
    extern __shared__ float sm[];
    float* normed = sm;                       // [streams·hidden]
    float* gates = normed + streams * hidden; // [streams·hidden]
    float* mix = gates + streams * hidden;    // [lowrank]
    float* ss = mix + lowrank;                // [streams]
    float* injRaw = ss + streams;             // [streams]
    float* inv = injRaw + streams;            // [streams]
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int width = streams * hidden;
    const float* xr = x + (long long)r * ldx;
    const int S = streams;
    if (tid < S) { ss[tid] = 0.f; injRaw[tid] = 0.f; }
    __syncthreads();
    // Per-stream sum of squares: a warp reduces its lanes' share, one atomic a warp.
    for (int s = 0; s < S; s++)
    {
        float part = 0.f;
        for (int c = s * hidden + tid; c < (s + 1) * hidden; c += blockDim.x)
        {
            const float v = xr[c];
            part += v * v;
        }
        part = warp_sum(part);
        if (lane == 0) atomicAdd(&ss[s], part);
    }
    __syncthreads();
    if (tid < S) inv[tid] = rsqrtf(ss[tid] / hidden + normEps);
    __syncthreads();
    for (int c = tid; c < width; c += blockDim.x)
        normed[c] = xr[c] * inv[c / hidden] * (normW[c] + normOff);
    __syncthreads();
    // down: a warp an output, the dot over the normed row in shared memory.
    for (int l = warp; l < lowrank; l += blockDim.x >> 5)
    {
        float dot = 0.f;
        for (int c = lane * 8; c < width; c += 256)
        {
            float wv[8];
            loadw(down, downScales, (long long)l * width + c, wv);
            #pragma unroll
            for (int i = 0; i < 8; i++) dot = fmaf(wv[i], normed[c + i], dot);
        }
        dot = warp_sum(dot);
        if (lane == 0)
        {
            const float rs = downRowScale ? downRowScale[l] : 1.f;
            mix[l] = silu(dot * rs / S);
        }
    }
    __syncthreads();
    // up: a thread its columns' gates, the dot over the mix in shared memory.
    for (int c = tid; c < width; c += blockDim.x)
    {
        float dot = 0.f;
        for (int l = 0; l < lowrank; l += 8)
        {
            float wv[8];
            loadw(up, upScales, (long long)c * lowrank + l, wv);
            #pragma unroll
            for (int i = 0; i < 8; i++) dot = fmaf(wv[i], mix[l + i], dot);
        }
        const float rs = upRowScale ? upRowScale[c] : 1.f;
        gates[c] = dot * rs;
    }
    __syncthreads();
    // inject: the write gates, a warp-reduced dot per stream over the WHOLE
    // width-wide normed row (Inject_s is width-wide, not hidden-wide).
    if (inject)
    {
        for (int s = 0; s < S; s++)
        {
            float part = 0.f;
            for (int c = tid; c < width; c += blockDim.x)
                part = fmaf(loadw1(inject, injectScales, (long long)s * width + c), normed[c], part);
            part = warp_sum(part);
            if (lane == 0) atomicAdd(&injRaw[s], part);
        }
        __syncthreads();
        if (tid < S)
        {
            const float rs = injectRowScale ? injectRowScale[tid] : 1.f;
            injectOut[(long long)r * S + tid] = 2.f * sigmoidf_(injRaw[tid] * rs / S);
        }
    }
    // The gated mean: sigmoid(gate) · normed, summed over the streams.
    for (int i = tid; i < hidden; i += blockDim.x)
    {
        float acc = 0.f;
        for (int s = 0; s < S; s++)
            acc += sigmoidf_(gates[(long long)s * hidden + i]) * normed[(long long)s * hidden + i];
        read[(long long)r * hidden + i] = acc / S;
    }
}

// 0: done; -100: a shape or form this kernel does not take (the caller runs the
// seven-launch path). inject may be absent (injectType -1).
AMQE_EXPORT int amqe_hyper_read(Engine* e, const float* x, long long ldx, int rows, int streams, int hidden, int lowrank,
    const float* normW, float normOff, float normEps,
    const void* down, int downType, const unsigned char* downScales, const float* downRowScale,
    const void* up, int upType, const unsigned char* upScales, const float* upRowScale,
    const void* inject, int injectType, const unsigned char* injectScales, const float* injectRowScale,
    float* read, float* injectOut)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || rows > 8 || streams < 1 || streams > 16 || hidden < 32 || hidden % 32 != 0 ||
        (hidden > 1024 && hidden % 1024 != 0) ||
        lowrank < 8 || lowrank % 8 != 0 || (streams * hidden) % 8 != 0) return -100;
    const int threads = hidden < 1024 ? hidden : 1024;
    if (downType != upType || (inject && injectType != downType)) return -100;
    if (downType < 0 || downType > 3) return -100;
    if ((downType >= 2 && (!downScales || !upScales || (inject && !injectScales)))) return -100;
    const size_t smem = (size_t)(2 * streams * hidden + lowrank + 3 * streams) * sizeof(float);
    static int most = 0;
    if (most == 0)
    {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || most <= 0) most = 48 * 1024;
        cudaGetLastError();
    }
    if (smem > (size_t)most) return -100;
    static bool attrSet[4] = {};
    const dim3 grid(rows);
    #define HYPER_READ_LAUNCH(WT) \
        do { \
            if (!attrSet[downType]) { \
                if (cudaFuncSetAttribute(hyper_read_kernel<WT>, cudaFuncAttributeMaxDynamicSharedMemorySize, most) != cudaSuccess) return ok(cudaGetLastError()); \
                attrSet[downType] = true; \
            } \
            launch(hyper_read_kernel<WT>, grid, threads, smem, e->stream, x, ldx, streams, hidden, lowrank, normW, normOff, normEps, \
                (const WT*)down, downScales, downRowScale, (const WT*)up, upScales, upRowScale, \
                (const WT*)inject, injectScales, injectRowScale, read, injectOut); \
        } while (0)
    switch (downType)
    {
        case 0: HYPER_READ_LAUNCH(__nv_bfloat16); break;
        case 1: HYPER_READ_LAUNCH(float); break;
        case 2: HYPER_READ_LAUNCH(Fp4Nv); break;
        default: HYPER_READ_LAUNCH(Fp4Mx); break;
    }
    #undef HYPER_READ_LAUNCH
    return ok(cudaGetLastError());
}

// ── the write gates alone, for a prompt's many rows ────────────────────────
// inject[r,s] = 2·sigmoid(dot(normed_r, Inject_s) · rowScale_s / S). A block a
// (row, stream): the dot on 8-element weight reads, one reduction. The cuBLAS
// GEMM of four output rows is a shape it handles poorly at prompt rows.

template <typename WT>
__global__ void hyper_inject_kernel(const float* normed, long long ldn, int streams, int hidden,
    const WT* w, const unsigned char* scales, const float* rowScale, float* out)
{
    pdl_enter();
    __shared__ float red[32];
    const int r = blockIdx.x / streams, s = blockIdx.x % streams;
    const int width = streams * hidden;
    // Inject_s is width-wide: the dot is over the whole normed row, not a slice.
    const float* nr = normed + (long long)r * ldn;
    float dot = 0.f;
    for (int c = threadIdx.x * 8; c < width; c += blockDim.x * 8)
    {
        float wv[8];
        loadw(w, scales, (long long)s * width + c, wv);
        #pragma unroll
        for (int i = 0; i < 8; i++) dot = fmaf(wv[i], nr[c + i], dot);
    }
    dot = block_sum(dot, red);
    if (threadIdx.x == 0)
    {
        const float rs = rowScale ? rowScale[s] : 1.f;
        out[(long long)r * streams + s] = 2.f * sigmoidf_(dot * rs / streams);
    }
}

// 0: done; -100: a shape or form the seven-launch path should take instead.
AMQE_EXPORT int amqe_hyper_inject(Engine* e, const float* normed, long long ldn, int rows, int streams, int hidden,
    const void* w, int wType, const unsigned char* scales, const float* rowScale, float* out)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || streams < 1 || streams > 16 || hidden < 8 || hidden % 8 != 0) return -100;
    if (wType < 0 || wType > 3 || (wType >= 2 && !scales)) return -100;
    const dim3 grid(rows * streams);
    switch (wType)
    {
        case 0: launch(hyper_inject_kernel<__nv_bfloat16>, grid, 256, 0, e->stream, normed, ldn, streams, hidden, (const __nv_bfloat16*)w, scales, rowScale, out); break;
        case 1: launch(hyper_inject_kernel<float>, grid, 256, 0, e->stream, normed, ldn, streams, hidden, (const float*)w, scales, rowScale, out); break;
        case 2: launch(hyper_inject_kernel<Fp4Nv>, grid, 256, 0, e->stream, normed, ldn, streams, hidden, (const Fp4Nv*)w, scales, rowScale, out); break;
        default: launch(hyper_inject_kernel<Fp4Mx>, grid, 256, 0, e->stream, normed, ldn, streams, hidden, (const Fp4Mx*)w, scales, rowScale, out); break;
    }
    return ok(cudaGetLastError());
}

// ── the gated write ────────────────────────────────────────────────────────
// x[r,s·h+i] += out[r,i] · inject[r,s] on every stream.

__global__ void hyper_write_kernel(float* x, long long ldx, const float* out, const float* inject,
    long long count, int streams, int hidden)
{
    pdl_wait();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= count) return;
    long long sh = (long long)streams * hidden;
    long long r = i / sh;
    int rem = (int)(i % sh);
    int s = rem / hidden, c = rem % hidden;
    x[r * ldx + (long long)s * hidden + c] += out[r * hidden + c] * inject[r * streams + s];
}

AMQE_EXPORT int amqe_hyper_write(Engine* e, float* x, long long ldx, const float* out, const float* inject,
    int rows, int streams, int hidden)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || streams < 1 || hidden < 1) return -100;
    long long count = (long long)rows * streams * hidden;
    launch(hyper_write_kernel, (unsigned)((count + 255) / 256), 256, 0, e->stream, x, ldx, out, inject, count, streams, hidden);
    return ok(cudaGetLastError());
}

// ── the embedding on every stream ──────────────────────────────────────────
// [rows, hidden] → [rows, streams·hidden], every stream a copy of the row.

__global__ void repeat_streams_kernel(const float* x, float* out, long long count, int streams, int hidden)
{
    pdl_wait();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= count) return;
    long long r = i / hidden;
    int c = (int)(i % hidden);
    for (int s = 0; s < streams; s++)
    {
        out[(r * streams + s) * hidden + c] = x[i];
    }
}

AMQE_EXPORT int amqe_repeat_streams(Engine* e, const float* x, float* out, int rows, int streams, int hidden)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || streams < 1 || hidden < 1) return -100;
    long long count = (long long)rows * hidden;
    launch(repeat_streams_kernel, (unsigned)((count + 255) / 256), 256, 0, e->stream, x, out, count, streams, hidden);
    return ok(cudaGetLastError());
}

// ── the shared expert's gate ───────────────────────────────────────────────
// out_r *= sigmoid(dot(input_r, gateW)): every token's shared expert scaled by
// its own gate (GenericRuntime.cs's shared-expert join).

__global__ void gate_rows_kernel(float* out, const float* gateW, const float* input, int hidden)
{
    pdl_wait();
    __shared__ float red[32];
    int r = blockIdx.x;
    const float* ir = input + (long long)r * hidden;
    float dot = 0.f;
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) dot += ir[c] * gateW[c];
    float g = sigmoidf_(block_sum(dot, red));
    float* orow = out + (long long)r * hidden;
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) orow[c] *= g;
}

AMQE_EXPORT int amqe_gate_rows(Engine* e, float* out, const float* gateW, const float* input, int rows, int hidden)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || hidden < 1) return -100;
    int threads = hidden >= 1024 ? 1024 : (hidden >= 512 ? 512 : (hidden >= 128 ? 128 : 32));
    launch(gate_rows_kernel, rows, threads, 0, e->stream, out, gateW, input, hidden);
    return ok(cudaGetLastError());
}

// ── the hashed n-gram embedding (PLE) ──────────────────────────────────────
//
// NgramHashing's 64-bit integer arithmetic on the device, over a per-sequence
// token history, so a decode step stays capturable. The gather reads the table
// shards as stored (BF16 or f32); the gate and the dilated conv are
// GenericRuntime.HyperConnection.cs's RunNgramEmbedding, to rounding.

__global__ void ngram_init_kernel(int* tok, int eos, int nMinus1, float* conv, long long convCount)
{
    pdl_wait();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < nMinus1) tok[i] = eos;
    if (i < convCount) conv[i] = 0.f;
}

AMQE_EXPORT int amqe_ngram_init(Engine* e, int* tok, int eos, int nMinus1, float* conv, size_t convBytes)
{ AMQL_BIND_DEVICE();
    long long convCount = (long long)(convBytes / 4);
    long long total = nMinus1 > convCount ? nMinus1 : convCount;
    if (total < 1) return 0;
    launch(ngram_init_kernel, (unsigned)((total + 255) / 256), 256, 0, e->stream, tok, eos, nMinus1, conv, convCount);
    return ok(cudaGetLastError());
}

// One block per sequence, a thread per row: each row's n-grams read the carried
// history and the pass's tokens before it (an n-gram never reaches back across
// an eos). After every row is hashed the block carries the history forward, and
// snaps it after each row but the last for a verify that keeps only some.
__global__ void ngram_hash_kernel(const int* tokens, void* histories, int batched,
    const long long* mult, const long long* sizes, const long long* offsets,
    int n, int perNgram, int heads, int eos, int rowsPerSeq, long long* ids, int* tokSnap)
{
    pdl_wait();
    int seq = blockIdx.x;
    int* history = batched ? ((int* const*)histories)[seq] : (int*)histories;
    const int* tok = tokens + (long long)seq * rowsPerSeq;
    int carried[16];
    for (int s = 0; s < n - 1; s++) carried[s] = history[s];
    for (int r = threadIdx.x; r < rowsPerSeq; r += blockDim.x)
    {
        long long shifted[16];
        shifted[0] = tok[r];
        bool crossed = false;
        for (int s = 1; s < n; s++)
        {
            int prev = r - s >= 0 ? tok[r - s] : carried[n - 1 + (r - s)];
            crossed |= prev == eos;
            shifted[s] = crossed ? eos : prev;
        }
        long long* out = ids + ((long long)seq * rowsPerSeq + r) * heads;
        for (int ngram = 2; ngram <= n; ngram++)
        {
            long long mixed = shifted[0] * mult[0];
            for (int pos = 1; pos < ngram; pos++) mixed ^= shifted[pos] * mult[pos];
            int start = (ngram - 2) * perNgram;
            for (int h = 0; h < perNgram; h++)
            {
                long long size = sizes[start + h];
                long long id = mixed % size;
                if (id < 0) id += size;   // torch.remainder takes the divisor's sign
                out[start + h] = id + offsets[start + h];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        if (tokSnap)
        {
            for (int r = 0; r < rowsPerSeq - 1; r++)
            {
                for (int s = 0; s < n - 1; s++)
                {
                    int at = r + 1 - (n - 1) + s;
                    tokSnap[(long long)r * (n - 1) + s] = at >= 0 ? tok[at] : carried[n - 1 + at];
                }
            }
        }
        for (int s = 0; s < n - 1; s++)
        {
            int at = rowsPerSeq - (n - 1) + s;
            history[s] = at >= 0 ? tok[at] : carried[n - 1 + at];
        }
    }
}

AMQE_EXPORT int amqe_ngram_hash(Engine* e, const int* tokens, void* histories, int batched,
    const long long* mult, const long long* sizes, const long long* offsets,
    int n, int perNgram, int heads, int eos, int seqs, int rowsPerSeq, long long* ids, int* tokSnap)
{ AMQL_BIND_DEVICE();
    if (n < 2 || n > 16 || seqs < 1 || rowsPerSeq < 1) return -100;
    launch(ngram_hash_kernel, seqs, 128, 0, e->stream, tokens, histories, batched, mult, sizes, offsets,
        n, perNgram, heads, eos, rowsPerSeq, ids, tokSnap);
    return ok(cudaGetLastError());
}

// ── n-gram table rows ──────────────────────────────────────────────────────
//
// A table row (rowWidth values) is held as one of:
//   0  BF16                    2 bytes a value
//   1  f32                     4 bytes a value
//   5  Q8: int8 codes, then an f32 scale (|max| / 127); padded to 16 bytes
//   6  NVFP4: E2M1 codes two to a byte (low nibble first), an E4M3 scale per 16
//      values, then an f32 scale (|max| / (448·6)); padded to 16 bytes (the
//      NVFP4 KV row of one head)
// The tables may be device memory or pinned host memory mapped into the
// device's address space: the gather reads either inside a captured graph.

constexpr int NG_BF16 = 0, NG_F32 = 1, NG_Q8 = 5, NG_NVFP4 = 6;

__host__ __device__ __forceinline__ int ng4_scale_off(int w) { return ((w / 2 + w / 16) + 3) & ~3; }

__host__ __device__ __forceinline__ long long ng_row_bytes(int w, int type)
{
    switch (type)
    {
        case NG_BF16: return 2LL * w;
        case NG_F32: return 4LL * w;
        case NG_Q8: return ((long long)w + 4 + 15) & ~15LL;
        case NG_NVFP4: return ((long long)ng4_scale_off(w) + 4 + 15) & ~15LL;
        default: return -1;
    }
}

/// Bytes of one row of rowWidth values in table format type, or -1.
AMQE_EXPORT long long amqe_ngram_row_bytes(int rowWidth, int type)
{ AMQL_BIND_DEVICE();
    if (rowWidth < 1) return -1;
    if (type == NG_NVFP4 && rowWidth % 16 != 0) return -1;
    return ng_row_bytes(rowWidth, type);
}

// Each hashed id's row, from whichever shard holds it, widened into the
// embedding: out[(r·heads + h)·rowWidth ..] = table_shard(id)[id - start ..].
// A warp a row, its lanes on neighbouring values: a mapped host table is read
// in whole PCIe transactions.
template <int TYPE>
__global__ void ngram_gather_kernel(const long long* ids, const void* const* tables, const long long* starts,
    int shards, int rows, int heads, int rowWidth, float* out)
{
    pdl_wait();
    long long i = (blockIdx.x * (long long)blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (i >= (long long)rows * heads) return;
    long long id = ids[i];
    int lo = 0, hi = shards - 1;
    while (lo < hi)
    {
        int mid = (lo + hi + 1) / 2;
        if (starts[mid] <= id) lo = mid; else hi = mid - 1;
    }
    const unsigned char* row = (const unsigned char*)tables[lo] + (id - starts[lo]) * ng_row_bytes(rowWidth, TYPE);
    float* o = out + i * rowWidth;
    if constexpr (TYPE == NG_BF16)
    {
        for (int c = lane; c < rowWidth; c += 32) o[c] = __bfloat162float(((const __nv_bfloat16*)row)[c]);
    }
    else if constexpr (TYPE == NG_F32)
    {
        for (int c = lane; c < rowWidth; c += 32) o[c] = ((const float*)row)[c];
    }
    else if constexpr (TYPE == NG_Q8)
    {
        float s = *(const float*)(row + rowWidth);
        for (int c = lane; c < rowWidth; c += 32) o[c] = (float)((const signed char*)row)[c] * s;
    }
    else
    {
        float s0 = *(const float*)(row + ng4_scale_off(rowWidth));
        for (int c = lane; c < rowWidth; c += 32)
        {
            unsigned int code = (row[c >> 1] >> ((c & 1) << 2)) & 15u;
            o[c] = e2m1_of(code) * e4m3_value(row[rowWidth / 2 + (c >> 4)]) * s0;
        }
    }
}

AMQE_EXPORT int amqe_ngram_gather(Engine* e, const long long* ids, const void* const* tables, int wType,
    const long long* starts, int shards, int rows, int heads, int rowWidth, float* out)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || heads < 1 || shards < 1) return -100;
    long long count = (long long)rows * heads;
    unsigned grid = (unsigned)((count * 32 + 255) / 256);
    switch (wType)
    {
        case NG_BF16: launch(ngram_gather_kernel<NG_BF16>, grid, 256, 0, e->stream, ids, tables, starts, shards, rows, heads, rowWidth, out); break;
        case NG_F32: launch(ngram_gather_kernel<NG_F32>, grid, 256, 0, e->stream, ids, tables, starts, shards, rows, heads, rowWidth, out); break;
        case NG_Q8: launch(ngram_gather_kernel<NG_Q8>, grid, 256, 0, e->stream, ids, tables, starts, shards, rows, heads, rowWidth, out); break;
        case NG_NVFP4:
            if (rowWidth % 16 != 0) return -100;
            launch(ngram_gather_kernel<NG_NVFP4>, grid, 256, 0, e->stream, ids, tables, starts, shards, rows, heads, rowWidth, out); break;
        default: return -100;
    }
    return ok(cudaGetLastError());
}

// BF16 rows into Q8 or NVFP4 rows, a warp a row (rowWidth ≤ 1024).
template <int TYPE>
__global__ void ngram_quantise_kernel(const __nv_bfloat16* src, unsigned char* dst, long long rows, int w)
{
    extern __shared__ float rowBuf[];   // a warp's row each
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    long long r = blockIdx.x * (long long)(blockDim.x >> 5) + warp;
    if (r >= rows) return;
    float* x = rowBuf + warp * w;
    const __nv_bfloat16* in = src + r * w;
    float am = 0.f;
    for (int c = lane; c < w; c += 32)
    {
        float v = __bfloat162float(in[c]);
        x[c] = v;
        am = fmaxf(am, fabsf(v));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    __syncwarp();
    unsigned char* out = dst + r * ng_row_bytes(w, TYPE);
    if constexpr (TYPE == NG_Q8)
    {
        float s = am / 127.f;
        float inv = s > 0.f ? 1.f / s : 0.f;
        for (int c = lane; c < w; c += 32)
            ((signed char*)out)[c] = (signed char)max(-127, min(127, __float2int_rn(x[c] * inv)));
        if (lane == 0) *(float*)(out + w) = s;
    }
    else
    {
        float s0 = am / (448.f * 6.f);
        for (int b = lane; b < w / 16; b += 32)
        {
            const float* blk = x + b * 16;
            float bm = 0.f;
            #pragma unroll
            for (int j = 0; j < 16; j++) bm = fmaxf(bm, fabsf(blk[j]));
            unsigned char sb = s0 > 0.f ? (unsigned char)__nv_cvt_float_to_fp8(bm / 6.f / s0, __NV_SATFINITE, __NV_E4M3) : 0;
            float s = e4m3_value(sb) * s0;
            float inv = s > 0.f ? 1.f / s : 0.f;
            #pragma unroll
            for (int j = 0; j < 8; j++)
            {
                unsigned int lo = s > 0.f ? e2m1_code(blk[2 * j] * inv) : 0u;
                unsigned int hi = s > 0.f ? e2m1_code(blk[2 * j + 1] * inv) : 0u;
                out[b * 8 + j] = (unsigned char)(lo | (hi << 4));
            }
            out[w / 2 + b] = sb;
        }
        if (lane == 0) *(float*)(out + ng4_scale_off(w)) = s0;
    }
}

/// rows BF16 rows of rowWidth values (device) into table format type (5 Q8, 6 NVFP4)
/// at dst (device, amqe_ngram_row_bytes apart). On the engine's stream.
AMQE_EXPORT int amqe_ngram_quantise(Engine* e, const void* src, void* dst, long long rows, int rowWidth, int type)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || rowWidth < 1 || rowWidth > 1024) return -100;
    const int warps = 8;
    unsigned grid = (unsigned)((rows + warps - 1) / warps);
    size_t smem = (size_t)warps * rowWidth * sizeof(float);
    switch (type)
    {
        case NG_Q8:
            if (smem > 48 * 1024 && cudaFuncSetAttribute(ngram_quantise_kernel<NG_Q8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return -100;
            launch(ngram_quantise_kernel<NG_Q8>, grid, warps * 32, smem, e->stream, (const __nv_bfloat16*)src, (unsigned char*)dst, rows, rowWidth);
            break;
        case NG_NVFP4:
            if (rowWidth % 16 != 0) return -100;
            if (smem > 48 * 1024 && cudaFuncSetAttribute(ngram_quantise_kernel<NG_NVFP4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return -100;
            launch(ngram_quantise_kernel<NG_NVFP4>, grid, warps * 32, smem, e->stream, (const __nv_bfloat16*)src, (unsigned char*)dst, rows, rowWidth);
            break;
        default: return -100;
    }
    return ok(cudaGetLastError());
}

/// Pinned host memory mapped into the device's address space: *host for the
/// host's copies, *device for kernels (the same address on most systems).
AMQE_EXPORT int amqe_host_alloc_mapped(void** host, void** device, size_t bytes)
{ AMQL_BIND_DEVICE();
    *host = nullptr;
    *device = nullptr;
    int rc = ok(cudaHostAlloc(host, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    if (rc != 0) { cudaGetLastError(); return rc; }
    rc = ok(cudaHostGetDevicePointer(device, *host, 0));
    if (rc != 0) { cudaFreeHost(*host); *host = nullptr; }
    return rc;
}

/// 1 when the device shares the host's memory (an integrated GPU, or unified
/// memory such as Grace systems): a device allocation is then host memory too.
AMQE_EXPORT int amqe_device_integrated(void)
{ AMQL_BIND_DEVICE();
    int dev = 0, integrated = 0, pageable = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
    cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev);
    cudaGetLastError();
    return integrated || pageable ? 1 : 0;
}

/// Copies device bytes to host memory on the engine's stream and waits.
AMQE_EXPORT int amqe_download_sync(Engine* e, void* host, const void* device, size_t bytes)
{ AMQL_BIND_DEVICE();
    int rc = ok(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, e->stream));
    return rc != 0 ? rc : ok(cudaStreamSynchronize(e->stream));
}

// The streams gate the value: g = sigmoid(sign(d)·sqrt(max(|d|, 1e-6))),
// d = dot(key_s, query_s)/√hidden; out_s = g · value.
__global__ void ngram_gate_kernel(const float* key, const float* query, const float* value, float* out,
    int streams, int hidden)
{
    pdl_wait();
    __shared__ float red[32];
    int r = blockIdx.x, s = blockIdx.y;
    long long off = (long long)r * streams * hidden + (long long)s * hidden;
    const float* k = key + off;
    const float* q = query + off;
    float dot = 0.f;
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) dot += k[c] * q[c];
    float d = block_sum(dot, red) / sqrtf((float)hidden);
    float g = sigmoidf_(copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d));
    const float* v = value + (long long)r * hidden;
    float* o = out + off;
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) o[c] = g * v[c];
}

AMQE_EXPORT int amqe_ngram_gate(Engine* e, const float* key, const float* query, const float* value, float* out,
    int rows, int streams, int hidden)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || streams < 1 || hidden < 1) return -100;
    int threads = hidden >= 1024 ? 1024 : (hidden >= 512 ? 512 : (hidden >= 128 ? 128 : 32));
    launch(ngram_gate_kernel, dim3(rows, streams), threads, 0, e->stream, key, query, value, out, streams, hidden);
    return ok(cudaGetLastError());
}

// The dilated depthwise causal conv (dilation = n-gram size), SiLU, added to the
// pre-norm gated value; the history carries the last (kernel-1)·dilation rows of
// conv input across passes. One block per (sequence, channel slice); a verify
// snaps the history after each row but the last, before it advances.
__global__ void ngram_conv_kernel(const float* convIn, const float* gated, const float* w, void* histories, int batched,
    int rowsPerSeq, int width, int kernel, int dilation, float* out, float* convSnap)
{
    pdl_wait();
    int seq = blockIdx.x;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= width) return;
    float* history = batched ? ((float* const*)histories)[seq] : (float*)histories;
    int span = (kernel - 1) * dilation;
    long long base = (long long)seq * rowsPerSeq * width;
    const float* in = convIn + base;
    const float* ga = gated + base;
    float* o = out + base;
    const float* wc = w + (long long)c * kernel;
    for (int r = 0; r < rowsPerSeq; r++)
    {
        float sum = 0.f;
        for (int j = 0; j < kernel; j++)
        {
            int pos = r - (kernel - 1 - j) * dilation;
            float v = pos >= 0 ? in[(long long)pos * width + c] : history[(long long)(span + pos) * width + c];
            sum += wc[j] * v;
        }
        o[(long long)r * width + c] = ga[(long long)r * width + c] + silu(sum);
    }
    if (convSnap)
    {
        for (int r = 0; r < rowsPerSeq - 1; r++)
        {
            for (int i = 0; i < span; i++)
            {
                int pos = r + 1 - span + i;
                float v = pos >= 0 ? in[(long long)pos * width + c] : history[(long long)(span + pos) * width + c];
                convSnap[((long long)r * span + i) * width + c] = v;
            }
        }
    }
    for (int i = 0; i < span; i++)
    {
        int pos = rowsPerSeq - span + i;
        float v = pos >= 0 ? in[(long long)pos * width + c] : history[(long long)(span + pos) * width + c];
        history[(long long)i * width + c] = v;
    }
}

AMQE_EXPORT int amqe_ngram_conv(Engine* e, const float* convIn, const float* gated, const float* w, void* histories, int batched,
    int seqs, int rowsPerSeq, int width, int kernel, int dilation, float* out, float* convSnap)
{ AMQL_BIND_DEVICE();
    if (seqs < 1 || rowsPerSeq < 1 || kernel < 1 || kernel > 9) return -100;
    launch(ngram_conv_kernel, dim3(seqs, (width + 255) / 256), 256, 0, e->stream, convIn, gated, w, histories, batched,
        rowsPerSeq, width, kernel, dilation, out, convSnap);
    return ok(cudaGetLastError());
}
