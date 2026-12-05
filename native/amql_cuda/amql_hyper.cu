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

// Each hashed id's row, from whichever shard holds it, widened into the
// embedding: out[(r·heads + h)·rowWidth ..] = table_shard(id)[id - start ..].
template <typename WT>
__global__ void ngram_gather_kernel(const long long* ids, const void* const* tables, const long long* starts,
    int shards, int rows, int heads, int rowWidth, float* out)
{
    pdl_wait();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)rows * heads) return;
    long long id = ids[i];
    int lo = 0, hi = shards - 1;
    while (lo < hi)
    {
        int mid = (lo + hi + 1) / 2;
        if (starts[mid] <= id) lo = mid; else hi = mid - 1;
    }
    const WT* row = (const WT*)tables[lo] + (id - starts[lo]) * rowWidth;
    float* o = out + i * rowWidth;
    for (int c = 0; c < rowWidth; c++) o[c] = load1(row, c);
}

AMQE_EXPORT int amqe_ngram_gather(Engine* e, const long long* ids, const void* const* tables, int wType,
    const long long* starts, int shards, int rows, int heads, int rowWidth, float* out)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || heads < 1 || shards < 1) return -100;
    long long count = (long long)rows * heads;
    unsigned grid = (unsigned)((count + 255) / 256);
    switch (wType)
    {
        case 0: launch(ngram_gather_kernel<__nv_bfloat16>, grid, 256, 0, e->stream, ids, tables, starts, shards, rows, heads, rowWidth, out); break;
        case 1: launch(ngram_gather_kernel<float>, grid, 256, 0, e->stream, ids, tables, starts, shards, rows, heads, rowWidth, out); break;
        default: return -100;
    }
    return ok(cudaGetLastError());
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
