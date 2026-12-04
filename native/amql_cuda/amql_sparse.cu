// amql_sparse.cu — block-sparse (indexed) softmax attention on the device.
//
// An indexer projects each row to `heads` query heads and one key head of
// width d. Its raw keys are kept per sequence, one row per position; every
// `ratio` positions a block completes, and its key — the mean of the block's
// raw keys, RMS-normed and rotated at the block's first position — is kept
// beside them. A query at position p sees nb = (p + 1) / ratio complete
// blocks: it keeps all of them when nb <= topK, else the topK with the highest
// score (the sum over its heads of relu(q_h · block key) / sqrt(d), ties to
// the lower block), plus the incomplete tail nb·ratio .. p.
//
// Selection and attention are separate launches with the block list between
// them ([rows x topK] int32, ascending, -1 past a row's count): a node that
// holds some of the attention's heads can attend under a list another node
// selected. Nothing here is launched for a layer without an indexer.
//
// Positions come from the sequence's counter (pos[0] the first row's, pos[1]
// the cache's exact rows as amql_engine.cu reads them), so the decode step
// stays capturable: grids are sized by capacity or by the budget, never by
// the position.

#include "amql_engine.h"

// The cache readers, as amql_engine.cu lays NVFP4 and exact rows out (kv4_row_at, kv_at).
static __host__ __device__ __forceinline__ int sx_head_off(int kvDim) { return ((kvDim / 2 + kvDim / 16) + 3) & ~3; }
static __host__ __device__ __forceinline__ int sx_row_bytes(int kvDim, int hkv) { return (sx_head_off(kvDim) + 4 * hkv + 15) & ~15; }
static __host__ __device__ __forceinline__ int sx_ex_rows(int exact) { return exact & 0x3FFFFFFF; }
static __host__ __device__ __forceinline__ bool sx_ex_f16(int exact) { return (exact >> 30) & 1; }

static __host__ __device__ __forceinline__ long long sx_row_at(long long key, int exact, int kvDim, int hkv)
{
    int rows = sx_ex_rows(exact);
    long long w = sx_ex_f16(exact) ? 2 : 4;
    return key < rows ? key * kvDim * w
                      : (long long)rows * kvDim * w + (key - rows) * sx_row_bytes(kvDim, hkv);
}

static __device__ __forceinline__ float sx_e2m1(unsigned int code)
{
    unsigned int m = code & 7u;
    float v = m < 4 ? 0.5f * m : m == 4 ? 2.f : m == 5 ? 3.f : m == 6 ? 4.f : 6.f;
    return (code & 8u) ? -v : v;
}

template <bool FP4>
static __device__ __forceinline__ float sx_kv_at(const float* cache, long long key, int col, int kvDim, int d, int exact)
{
    if constexpr (!FP4)
    {
        return cache[key * kvDim + col];
    }
    else
    {
        if (key < sx_ex_rows(exact))
        {
            long long idx = key * kvDim + col;
            return sx_ex_f16(exact) ? __half2float(reinterpret_cast<const __half*>(cache)[idx]) : cache[idx];
        }
        const unsigned char* row = reinterpret_cast<const unsigned char*>(cache) + sx_row_at(key, exact, kvDim, kvDim / d);
        unsigned int code = (row[col >> 1] >> ((col & 1) << 2)) & 15u;
        float s = e4m3_value(row[kvDim / 2 + (col >> 4)]) * reinterpret_cast<const float*>(row + sx_head_off(kvDim))[col / d];
        return sx_e2m1(code) * s;
    }
}

// RMS norm of d values in shared memory, in place: x · rsqrt(mean(x²) + eps) · (w + off).
static __device__ __forceinline__ void sx_rms(float* buf, int d, const float* w, float off, float eps, float* red)
{
    float ss = 0.f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) ss += buf[c] * buf[c];
    float inv = rsqrtf(block_sum(ss, red) / d + eps);
    for (int c = threadIdx.x; c < d; c += blockDim.x) buf[c] = buf[c] * inv * (w[c] + off);
    __syncthreads();
}

// Multi-axis rotary positions (see Engine::ropeAxes): a row inside the table turns pair i by its
// axis pairAxis[i]'s position; any other row by its position plus the sequence's offset (pos[3]).
struct SxAxes { const int* axes; const signed char* pairAxis; int first, count; };

// The rotary at `position`, as amql_engine.cu's attention prep rotates (pairs i and
// i + pairs, or 2i and 2i + 1 interleaved; angles in double).
static __device__ __forceinline__ void sx_rope(float* buf, int position, const float* invFreq, int pairs, double ropeScale, int interleaved,
    int delta = 0, SxAxes ax = SxAxes{})
{
    const int* row = ax.axes && position >= ax.first && position < ax.first + ax.count ? ax.axes + 3LL * (position - ax.first) : nullptr;
    for (int i = threadIdx.x; i < pairs; i += blockDim.x)
    {
        int ia = interleaved ? 2 * i : i;
        int ib = interleaved ? ia + 1 : i + pairs;
        double angle = (double)(row ? row[ax.pairAxis[i]] : position + delta) * invFreq[i];
        double s, c;
        sincos(angle, &s, &c);
        c *= ropeScale; s *= ropeScale;
        double x1 = buf[ia], x2 = buf[ib];
        buf[ia] = (float)(x1 * c - x2 * s);
        buf[ib] = (float)(x1 * s + x2 * c);
    }
    __syncthreads();
}

// ── the indexer: queries, raw keys, block keys ─────────────────────────────

struct IxPrepArgs
{
    const float* proj; int ldp;          // [rows, (heads + 1)·d]: query heads, then the key head
    int heads, d;
    float* q;                            // [rows, heads·d], normed and rotated
    float* keys; const int* pos;         // one sequence: its raw keys [capacity, d], its counter
    float* const* keyTab; const int* const* posTab; const float* const* freqTab;   // a batch: row r its own
    const float* normW; float normOff, normEps;
    const float* invFreq; int pairs; double ropeScale; int interleaved, rope;
    SxAxes axes;
};

// One block per (row, head); head == heads is the key, stored raw at the row's position.
__global__ void index_prep_kernel(IxPrepArgs a)
{
    pdl_enter();
    extern __shared__ float buf[];   // d floats
    __shared__ float red[32];
    int r = blockIdx.x, h = blockIdx.y, d = a.d;
    const float* src = a.proj + (long long)r * a.ldp + (long long)h * d;
    int position = a.posTab ? *a.posTab[r] : *a.pos + r;
    if (h == a.heads)
    {
        float* keys = a.keyTab ? a.keyTab[r] : a.keys;
        for (int c = threadIdx.x; c < d; c += blockDim.x) keys[(long long)position * d + c] = src[c];
        return;
    }
    for (int c = threadIdx.x; c < d; c += blockDim.x) buf[c] = src[c];
    __syncthreads();
    if (a.normW) sx_rms(buf, d, a.normW, a.normOff, a.normEps, red);
    int delta = a.posTab ? a.posTab[r][3] : a.pos[3];
    if (a.rope) sx_rope(buf, position, a.freqTab ? a.freqTab[r] : a.invFreq, a.pairs, a.ropeScale, a.interleaved, delta, a.axes);
    for (int c = threadIdx.x; c < d; c += blockDim.x) a.q[(long long)r * a.heads * d + (long long)h * d + c] = buf[c];
}

struct IxPoolArgs
{
    const float* keys; float* blocks; const int* pos; int rows;
    const float* const* keyTab; float* const* blockTab; const int* const* posTab; const float* const* freqTab;
    int d, ratio;
    const float* normW; float normOff, normEps;
    const float* invFreq; int pairs; double ropeScale; int interleaved, rope;
    SxAxes axes;
};

// The blocks this pass's rows complete: block b's key is the mean of its raw keys
// (summed in order, then divided), normed, rotated at b·ratio. x: candidate blocks; y: batch rows.
__global__ void index_pool_kernel(IxPoolArgs a)
{
    pdl_enter();
    extern __shared__ float buf[];   // d floats
    __shared__ float red[32];
    int r = blockIdx.y, d = a.d, ratio = a.ratio;
    bool batch = a.posTab != nullptr;
    int pos0 = batch ? *a.posTab[r] : *a.pos;
    int n = batch ? 1 : a.rows;
    const float* keys = batch ? a.keyTab[r] : a.keys;
    float* blocks = batch ? a.blockTab[r] : a.blocks;
    int b = pos0 / ratio + (int)blockIdx.x;
    if (b >= (pos0 + n) / ratio) return;
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        float s = 0.f;
        for (int i = 0; i < ratio; i++) s += keys[((long long)b * ratio + i) * d + c];
        buf[c] = s / ratio;
    }
    __syncthreads();
    if (a.normW) sx_rms(buf, d, a.normW, a.normOff, a.normEps, red);
    // Rotated at its first row's position. A batch carries no axis table: a block that completes in
    // decode starts in the prompt's last rows, past its images (an image never ends a prompt).
    int delta = batch ? a.posTab[r][3] : a.pos[3];
    if (a.rope) sx_rope(buf, b * ratio, batch && a.freqTab ? a.freqTab[r] : a.invFreq, a.pairs, a.ropeScale, a.interleaved, delta, a.axes);
    for (int c = threadIdx.x; c < d; c += blockDim.x) blocks[(long long)b * d + c] = buf[c];
}

static int launch_index_prep(Engine* e, int rows, const IxPrepArgs& a)
{
    if (rows < 1 || a.heads < 1 || a.d < 1) return -100;
    int threads = a.d >= 128 ? 128 : 64;
    launch(index_prep_kernel, dim3(rows, a.heads + 1), threads, a.d * sizeof(float), e->stream, a);
    return ok(cudaGetLastError());
}

static int launch_index_pool(Engine* e, dim3 grid, const IxPoolArgs& a)
{
    if (a.ratio < 1 || a.d < 1) return -100;
    int threads = a.d >= 128 ? 128 : 64;
    launch(index_pool_kernel, grid, threads, a.d * sizeof(float), e->stream, a);
    return ok(cudaGetLastError());
}

/// One sequence's rows at *pos..: the indexer's queries to q, its raw keys to keys
/// (one row of d per position), then the block keys of every block those rows
/// complete to blocks (one row of d per block).
AMQE_EXPORT int amqe_index_prep(Engine* e, const float* proj, int ldp, int rows, int heads, int d,
    float* q, float* keys, float* blocks, const int* pos, int ratio,
    const float* qNormW, const float* kNormW, float normOff, float normEps,
    const float* invFreq, int pairs, double ropeScale, int interleaved, int rope)
{ AMQL_BIND_DEVICE();
    IxPrepArgs p{ proj, ldp, heads, d, q, keys, pos, nullptr, nullptr, nullptr,
        qNormW, normOff, normEps, invFreq, pairs, ropeScale, interleaved, rope,
        SxAxes{ e->ropeAxes, e->ropePairAxis, e->ropeAxesFirst, e->ropeAxesCount } };
    int rc = launch_index_prep(e, rows, p);
    if (rc != 0) return rc;
    IxPoolArgs b{ keys, blocks, pos, rows, nullptr, nullptr, nullptr, nullptr, d, ratio,
        kNormW, normOff, normEps, invFreq, pairs, ropeScale, interleaved, rope,
        SxAxes{ e->ropeAxes, e->ropePairAxis, e->ropeAxesFirst, e->ropeAxesCount } };
    return launch_index_pool(e, dim3(rows / (ratio > 0 ? ratio : 1) + 1, 1), b);
}

/// One row for each of `batch` sequences: row r at *poss[r], into keyTab[r] and blockTab[r].
AMQE_EXPORT int amqe_index_prep_batch(Engine* e, const float* proj, int ldp, int batch, int heads, int d,
    float* q, float* const* keyTab, float* const* blockTab, const int* const* poss, int ratio,
    const float* qNormW, const float* kNormW, float normOff, float normEps,
    const float* const* freqTab, int pairs, double ropeScale, int interleaved, int rope)
{ AMQL_BIND_DEVICE();
    IxPrepArgs p{ proj, ldp, heads, d, q, nullptr, nullptr, keyTab, poss, rope ? freqTab : nullptr,
        qNormW, normOff, normEps, nullptr, pairs, ropeScale, interleaved, rope };
    int rc = launch_index_prep(e, batch, p);
    if (rc != 0) return rc;
    IxPoolArgs b{ nullptr, nullptr, nullptr, 1, keyTab, blockTab, poss, rope ? freqTab : nullptr, d, ratio,
        kNormW, normOff, normEps, nullptr, pairs, ropeScale, interleaved, rope };
    return launch_index_pool(e, dim3(1, batch), b);
}

// ── selection: block scores, then the top k ────────────────────────────────

struct IxSelArgs
{
    const float* q; int heads, d;                 // [rows, heads·d]
    const float* blocks; const float* const* blockTab;
    const int* pos; const int* const* posTab; int row0;   // row r stands at *pos + row0 + r (one sequence)
    int ratio, topK; float scale;
    float* scores; long long ldScores;            // [rows, ldScores]
    int* sel;                                     // [rows, topK]
};

constexpr int IX_SCORE_WARPS = 8;
constexpr int IX_SCORE_PER_WARP = 8;
constexpr int IX_SCORE_BLOCKS = IX_SCORE_WARPS * IX_SCORE_PER_WARP;   // blocks a CTA scores

__device__ __forceinline__ int sx_position(const int* pos, const int* const* posTab, int row0, int r)
{
    return posTab ? *posTab[r] : *pos + row0 + r;
}

// x: runs of IX_SCORE_BLOCKS blocks (sized by capacity); y: rows. A row within its budget scores nothing.
__global__ void __launch_bounds__(IX_SCORE_WARPS * 32) index_score_kernel(IxSelArgs a)
{
    pdl_enter();
    extern __shared__ float qs[];   // heads·d
    int r = blockIdx.y;
    int p = sx_position(a.pos, a.posTab, a.row0, r);
    int nb = (p + 1) / a.ratio;
    int b0 = (int)blockIdx.x * IX_SCORE_BLOCKS;
    if (nb <= a.topK || b0 >= nb) return;
    int width = a.heads * a.d;
    const float* qr = a.q + (long long)r * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) qs[i] = qr[i];
    __syncthreads();
    const float* blocks = a.blockTab ? a.blockTab[r] : a.blocks;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int k = 0; k < IX_SCORE_PER_WARP; k++)
    {
        int b = b0 + warp * IX_SCORE_PER_WARP + k;
        if (b >= nb) break;
        const float* kb = blocks + (long long)b * a.d;
        float total = 0.f;
        for (int h = 0; h < a.heads; h++)
        {
            float dot = 0.f;
            for (int c = lane; c < a.d; c += 32) dot = fmaf(qs[h * a.d + c], kb[c], dot);
            dot = warp_sum(dot);
            total += fmaxf(dot, 0.f);
        }
        if (lane == 0) a.scores[(long long)r * a.ldScores + b] = total * a.scale;
    }
}

// A score as an unsigned key ordered like the score (scores are >= 0; -0 and NaN count as 0).
__device__ __forceinline__ unsigned int sx_key(float v) { return __float_as_uint(v > 0.f ? v : 0.f); }

// Exclusive prefix count of `flag` over the block's threads in order, and the total.
__device__ __forceinline__ void sx_count(bool flag, int* warpTotals, int& before, int& total)
{
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    unsigned int ballot = __ballot_sync(0xffffffffu, flag);
    if (lane == 0) warpTotals[warp] = __popc(ballot);
    __syncthreads();
    int acc = 0, all = 0;
    for (int w = 0; w < warps; w++)
    {
        int t = warpTotals[w];
        if (w < warp) acc += t;
        all += t;
    }
    __syncthreads();
    before = acc + __popc(ballot & ((1u << lane) - 1u));
    total = all;
}

constexpr int IX_SELECT_THREADS = 512;

// One block per row: the topK blocks by score (ties to the lower block), written
// ascending; a row with no more blocks than topK keeps all of them. The k-th largest
// key is found by an MSB-first radix select (four 8-bit passes), then one ordered
// pass takes every key above it and the first ties.
__global__ void __launch_bounds__(IX_SELECT_THREADS) index_select_kernel(IxSelArgs a)
{
    pdl_enter();
    __shared__ unsigned int hist[256];
    __shared__ unsigned int chosen[2];
    __shared__ int warpTotals[32];
    int r = blockIdx.x;
    int p = sx_position(a.pos, a.posTab, a.row0, r);
    int nb = (p + 1) / a.ratio;
    int* sel = a.sel + (long long)r * a.topK;
    if (nb <= a.topK)
    {
        for (int j = threadIdx.x; j < a.topK; j += blockDim.x) sel[j] = j < nb ? j : -1;
        return;
    }
    const float* sc = a.scores + (long long)r * a.ldScores;
    unsigned int prefix = 0, mask = 0;
    int remaining = a.topK;
    for (int shift = 24; shift >= 0; shift -= 8)
    {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int j = threadIdx.x; j < nb; j += blockDim.x)
        {
            unsigned int u = sx_key(sc[j]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            int above = 0;
            unsigned int digit = 0;
            for (int dg = 255; dg >= 0; dg--)
            {
                int c = (int)hist[dg];
                if (above + c >= remaining) { digit = (unsigned int)dg; break; }
                above += c;
            }
            chosen[0] = prefix | (digit << shift);
            chosen[1] = (unsigned int)(remaining - above);
        }
        __syncthreads();
        prefix = chosen[0];
        remaining = (int)chosen[1];
        mask |= 255u << shift;
        __syncthreads();
    }
    // prefix is the k-th largest key; `remaining` of the keys equal to it are taken.
    int taken = 0, ties = 0;
    for (int base = 0; base < nb; base += blockDim.x)
    {
        int j = base + (int)threadIdx.x;
        unsigned int u = j < nb ? sx_key(sc[j]) : 0u;
        bool gt = j < nb && u > prefix, eq = j < nb && u == prefix;
        int eqBefore, eqTotal;
        sx_count(eq, warpTotals, eqBefore, eqTotal);
        bool take = gt || (eq && ties + eqBefore < remaining);
        int takeBefore, takeTotal;
        sx_count(take, warpTotals, takeBefore, takeTotal);
        if (take) sel[taken + takeBefore] = j;
        taken += takeTotal;
        ties += eqTotal;
    }
}

/// Each row's block list: rows at *pos + row0 + r (one sequence, blocks) or *poss[r]
/// (a batch, blockTab[r]); q [rows, heads·d] the indexer's queries; scores scratch of
/// [rows x ldScores] floats, ldScores at least the most complete blocks a row can see;
/// sel [rows x topK] int32. Two launches: scores, then the top k.
AMQE_EXPORT int amqe_index_select(Engine* e, const float* q, int heads, int d,
    const float* blocks, const float* const* blockTab, const int* pos, const int* const* poss, int row0, int rows,
    int ratio, int topK, float scale, float* scores, long long ldScores, int* sel)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || ratio < 1 || topK < 1 || heads < 1 || d < 1 || ldScores < 1) return -100;
    IxSelArgs a{ q, heads, d, blocks, blockTab, pos, poss, row0, ratio, topK, scale, scores, ldScores, sel };
    unsigned runs = (unsigned)((ldScores + IX_SCORE_BLOCKS - 1) / IX_SCORE_BLOCKS);
    size_t smem = (size_t)heads * d * sizeof(float);
    static size_t configured = 48 * 1024;
    if (smem > configured)
    {
        if (cudaFuncSetAttribute(index_score_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return -100;
        configured = smem;
    }
    launch(index_score_kernel, dim3(runs, rows), IX_SCORE_WARPS * 32, smem, e->stream, a);
    launch(index_select_kernel, dim3(rows), IX_SELECT_THREADS, 0, e->stream, a);
    return ok(cudaGetLastError());
}

// ── attention over a block list ─────────────────────────────────────────────
//
// A row's keys, in order: its listed blocks (ratio keys each), then the tail
// nb·ratio .. p. At most (topK + 1)·ratio keys, so the splits are fixed by the
// budget, whatever the position: a captured step stays valid as the sequence
// grows. Each split takes SX_KEYS of a row's keys; a second pass merges the
// splits' partial softmaxes (as amql_engine.cu's decode attention does).

constexpr int SX_KEYS = 32;
constexpr int SX_THREADS = 256;

struct BlockAttnArgs
{
    const float* q;                                  // [rows, hq·d]
    const float* k; const float* v;                  // one sequence's caches
    const float* const* kTab; const float* const* vTab;   // a batch's, row r its own
    const int* pos; const int* const* posTab; int row0;
    int hq, hkv, d;
    float scale, softcap;
    const int* sel; int topK, ratio;                 // [rows, topK]
    float* part; int nsplit;                         // [rows, hq, nsplit, d + 2]
};

__device__ __forceinline__ float sx_softcapped(float s, float softcap)
{
    return softcap > 0.f ? softcap * tanhf(s / softcap) : s;
}

template <int DPL, bool FP4>
__global__ void __launch_bounds__(SX_THREADS) block_attention_kernel(BlockAttnArgs a)
{
    pdl_enter();
    const int D = a.d;
    constexpr int WARPS = SX_THREADS / 32;
    __shared__ float sp[SX_KEYS];
    __shared__ int keyOf[SX_KEYS];
    __shared__ float red[32];
    int h = blockIdx.x, r = blockIdx.y, split = blockIdx.z;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* kCache = a.kTab ? a.kTab[r] : a.k;
    const float* vCache = a.vTab ? a.vTab[r] : a.v;
    int qPos = sx_position(a.pos, a.posTab, a.row0, r);
    int nb = (qPos + 1) / a.ratio;
    int nsel = min(nb, a.topK);
    int listed = nsel * a.ratio;
    int count = listed + (qPos + 1 - nb * a.ratio);
    int v0 = split * SX_KEYS, v1 = min(v0 + SX_KEYS, count);
    float* out = a.part + (((long long)r * a.hq + h) * a.nsplit + split) * (D + 2);
    if (v0 >= v1)
    {
        if (threadIdx.x == 0) { out[0] = -INFINITY; out[1] = 0.f; }
        return;
    }
    int n = v1 - v0;
    const int* sel = a.sel + (long long)r * a.topK;
    if ((int)threadIdx.x < n)
    {
        int j = v0 + (int)threadIdx.x;
        keyOf[threadIdx.x] = j < listed ? sel[j / a.ratio] * a.ratio + j % a.ratio : nb * a.ratio + (j - listed);
    }
    __syncthreads();
    int kvh = h / (a.hq / a.hkv);
    int kvDim = a.hkv * D;
    int exact = FP4 ? (a.posTab ? a.posTab[r][1] : a.pos[1]) : 0;
    const float* qr = a.q + ((long long)r * a.hq + h) * D;
    float qv[DPL];
    #pragma unroll
    for (int i = 0; i < DPL; i++) qv[i] = lane + 32 * i < D ? qr[lane + 32 * i] : 0.f;

    for (int j0 = warp * 4; j0 < n; j0 += WARPS * 4)
    {
        float s[4] = { 0.f, 0.f, 0.f, 0.f };
        #pragma unroll
        for (int u = 0; u < 4; u++)
        {
            int j = j0 + u;
            if (j < n)
            {
                long long key = keyOf[j];
                #pragma unroll
                for (int i = 0; i < DPL; i++)
                    if (lane + 32 * i < D) s[u] = fmaf(qv[i], sx_kv_at<FP4>(kCache, key, kvh * D + lane + 32 * i, kvDim, D, exact), s[u]);
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; u++)
        {
            float t = warp_sum(s[u]) * a.scale;
            if (lane == 0 && j0 + u < n) sp[j0 + u] = sx_softcapped(t, a.softcap);
        }
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, sp[j]);
    m = block_max(m, red);
    float l = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
    {
        float p = __expf(sp[j] - m);
        sp[j] = p;
        l += p;
    }
    l = block_sum(l, red);   // its barriers also publish sp
    for (int c = threadIdx.x; c < D; c += blockDim.x)
    {
        float acc = 0.f;
        for (int j = 0; j < n; j++) acc = fmaf(sp[j], sx_kv_at<FP4>(vCache, keyOf[j], kvh * D + c, kvDim, D, exact), acc);
        out[2 + c] = acc;
    }
    if (threadIdx.x == 0) { out[0] = m; out[1] = l; }
}

// Merges a row and head's splits, normalises, gates and writes the context.
__global__ void block_attention_combine_kernel(const float* part, const float* gate, float* out, int hq, int d, int nsplit)
{
    pdl_enter();
    extern __shared__ float wts[];   // nsplit
    __shared__ float red[32];
    int h = blockIdx.x, r = blockIdx.y;
    const float* base = part + ((long long)r * hq + h) * nsplit * (d + 2);
    float m = -INFINITY;
    for (int s = threadIdx.x; s < nsplit; s += blockDim.x) m = fmaxf(m, base[(long long)s * (d + 2)]);
    m = block_max(m, red);
    float l = 0.f;
    for (int s = threadIdx.x; s < nsplit; s += blockDim.x)
    {
        float ms = base[(long long)s * (d + 2)];
        float w = ms == -INFINITY ? 0.f : __expf(ms - m);
        wts[s] = w;
        l += w * base[(long long)s * (d + 2) + 1];
    }
    l = block_sum(l, red);
    float inv = l > 0.f ? 1.f / l : 0.f;
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        float v = 0.f;
        for (int s = 0; s < nsplit; s++)
            if (wts[s] != 0.f) v = fmaf(wts[s], base[(long long)s * (d + 2) + 2 + c], v);
        v *= inv;
        long long o = ((long long)r * hq + h) * d + c;
        if (gate) v *= sigmoidf_(gate[o]);
        out[o] = v;
    }
}

static int sx_splits(int topK, int ratio) { return (int)(((long long)(topK + 1) * ratio + SX_KEYS - 1) / SX_KEYS); }

/// Floats of `part` scratch amqe_block_attention needs for `rows` rows.
AMQE_EXPORT long long amqe_block_attention_part(int rows, int hq, int d, int topK, int ratio)
{ AMQL_BIND_DEVICE();
    return (long long)rows * hq * sx_splits(topK, ratio) * (d + 2);
}

template <int DPL>
static int launch_block_attention(Engine* e, const BlockAttnArgs& a, int rows, const float* gate, float* out)
{
    dim3 grid(a.hq, rows, a.nsplit);
    if (e->kvFp4)
        launch(block_attention_kernel<DPL, true>, grid, SX_THREADS, 0, e->stream, a);
    else
        launch(block_attention_kernel<DPL, false>, grid, SX_THREADS, 0, e->stream, a);
    int threads = a.d < 128 ? 128 : a.d;
    launch(block_attention_combine_kernel, dim3(a.hq, rows), threads, a.nsplit * sizeof(float), e->stream,
        (const float*)a.part, gate, out, a.hq, a.d, a.nsplit);
    return ok(cudaGetLastError());
}

/// Softmax attention of q [rows, hq·d] over each row's listed blocks and its tail,
/// into out [rows, hq·d] (gated when gate is given). One sequence (kCache, vCache, rows
/// at *pos + row0 + r) or a batch (kCaches[r], vCaches[r], row r at *poss[r]). sel is
/// [rows x topK] as amqe_index_select writes it; part holds amqe_block_attention_part floats.
AMQE_EXPORT int amqe_block_attention(Engine* e, const float* q, const float* kCache, const float* vCache,
    const float* const* kCaches, const float* const* vCaches, const float* gate, float* out,
    const int* pos, const int* const* poss, int row0, int rows, int hq, int hkv, int d,
    float scale, float softcap, const int* sel, int topK, int ratio, float* part)
{ AMQL_BIND_DEVICE();
    if (d < 1 || (d > 256 && d != 512) || rows < 1 || hkv < 1 || hq % hkv != 0 || topK < 1 || ratio < 1) return -100;
    BlockAttnArgs a{ q, kCache, vCache, kCaches, vCaches, pos, poss, row0, hq, hkv, d, scale, softcap,
        sel, topK, ratio, part, sx_splits(topK, ratio) };
    switch ((d + 31) / 32)
    {
#define SX_CASE(n) case n: return launch_block_attention<n>(e, a, rows, gate, out);
        SX_CASE(1) SX_CASE(2) SX_CASE(3) SX_CASE(4) SX_CASE(5) SX_CASE(6) SX_CASE(7) SX_CASE(8) SX_CASE(16)
#undef SX_CASE
        default: return -100;
    }
}
