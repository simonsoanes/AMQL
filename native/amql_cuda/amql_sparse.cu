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
// A prefix (a prefix-tuning adapter's rows at positions 0 .. P-1, P a whole
// number of blocks) gives a row F = P / ratio blocks it keeps on top of its
// budget and never scores: its list is then 0 .. F-1 and the topK best of
// blocks F .. nb-1, or every block while nb - F <= topK, at most topK + F
// entries. The _prefixed entry points take P (one sequence) or a P a row (a
// batch) and the lists' width, which must hold topK + F of every row; a
// single sequence's width topK + F is a list every attention kernel reads as
// it reads one of topK (min(nb, width) entries, none of them -1).
//
// Positions come from the sequence's counter (pos[0] the first row's, pos[1]
// the cache's exact rows as amql_engine.cu reads them), so the decode step
// stays capturable: grids are sized by capacity or by the budget, never by
// the position.

#include "amql_engine.h"
#include <stdio.h>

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
    int* sel;                                     // [rows, width]
    int aggregate = 1;                            // the histogram's adds through warp leaders (AMQE_SELECT_AGGREGATE=0: each its own)
    int prefix = 0;                               // a prefix's rows (every row's), or
    const int* prefixTab = nullptr;               // row r's (a batch)
    int width = 0;                                // the lists' row stride (topK when 0)
};

// The blocks a row keeps on top of its budget, unscored: its prefix's.
__device__ __forceinline__ int sx_forced(const IxSelArgs& a, int r)
{
    return (a.prefixTab ? a.prefixTab[r] : a.prefix) / a.ratio;
}

static int sx_aggregate()
{
    static int on = -1;
    if (on < 0)
    {
        const char* v = getenv("AMQE_SELECT_AGGREGATE");
        on = v && v[0] == '0' ? 0 : 1;
    }
    return on;
}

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
    int forced = sx_forced(a, r);
    int b0 = (int)blockIdx.x * IX_SCORE_BLOCKS;
    if (nb - forced <= a.topK || b0 >= nb) return;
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
        if (b < forced) continue;   // a prefix's block: kept, never scored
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

// Counts one into hist[bin] for each thread with `in` (every thread of the warp calls it).
// Scores close together share their high bits, so most of a pass's adds land on a few bins:
// lanes with the same bin add once, through their leader (the counts are the same either way).
__device__ __forceinline__ void sx_hist_add(unsigned int* hist, unsigned int bin, bool in, int aggregate)
{
#if defined(AMQL_HIP)
    if (in) atomicAdd(&hist[bin], 1u);
#else
    if (!aggregate)
    {
        if (in) atomicAdd(&hist[bin], 1u);
        return;
    }
    unsigned int active = __ballot_sync(0xffffffffu, in);
    if (!in) return;
    unsigned int same = __match_any_sync(active, bin);
    if ((__ffs(same) - 1) == (int)(threadIdx.x & 31)) atomicAdd(&hist[bin], (unsigned int)__popc(same));
#endif
}

constexpr int IX_SELECT_THREADS = 512;

// One block per row: the topK blocks by score (ties to the lower block), written
// ascending; a row with no more blocks than topK keeps all of them. The k-th largest
// key is found by an MSB-first radix select (four 8-bit passes), then one ordered
// pass takes every key above it and the first ties. A row's prefix blocks (the first
// F) come first, unscored, and the top k is of the blocks after them; -1 to the width.
__global__ void __launch_bounds__(IX_SELECT_THREADS) index_select_kernel(IxSelArgs a)
{
    pdl_enter();
    __shared__ unsigned int hist[256];
    __shared__ unsigned int chosen[2];
    __shared__ int warpTotals[32];
    int r = blockIdx.x;
    int p = sx_position(a.pos, a.posTab, a.row0, r);
    int nb = (p + 1) / a.ratio;
    const int width = a.width > 0 ? a.width : a.topK;
    const int forced = sx_forced(a, r);
    int* sel = a.sel + (long long)r * width;
    if (nb - forced <= a.topK)
    {
        for (int j = threadIdx.x; j < width; j += blockDim.x) sel[j] = j < nb ? j : -1;
        return;
    }
    for (int j = threadIdx.x; j < width; j += blockDim.x)
    {
        if (j < forced) sel[j] = j;
        else if (j >= forced + a.topK) sel[j] = -1;
    }
    sel += forced;
    const float* sc = a.scores + (long long)r * a.ldScores;
    unsigned int prefix = 0, mask = 0;
    int remaining = a.topK;
    for (int shift = 24; shift >= 0; shift -= 8)
    {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int base = forced; base < nb; base += blockDim.x)
        {
            int j = base + (int)threadIdx.x;
            unsigned int u = j < nb ? sx_key(sc[j]) : 0u;
            bool in = j < nb && (u & mask) == prefix;
            sx_hist_add(hist, (u >> shift) & 255u, in, a.aggregate);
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
    for (int base = forced; base < nb; base += blockDim.x)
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
AMQE_EXPORT int amqe_index_select_prefixed(Engine* e, const float* q, int heads, int d,
    const float* blocks, const float* const* blockTab, const int* pos, const int* const* poss, int row0, int rows,
    int ratio, int topK, float scale, float* scores, long long ldScores, int* sel,
    int prefix, const int* prefixTab, int width);

AMQE_EXPORT int amqe_index_select(Engine* e, const float* q, int heads, int d,
    const float* blocks, const float* const* blockTab, const int* pos, const int* const* poss, int row0, int rows,
    int ratio, int topK, float scale, float* scores, long long ldScores, int* sel)
{
    return amqe_index_select_prefixed(e, q, heads, d, blocks, blockTab, pos, poss, row0, rows, ratio, topK, scale,
        scores, ldScores, sel, 0, nullptr, topK);
}

/// amqe_index_select under a prefix: rows keep the first prefix / ratio blocks on top of topK,
/// unscored (prefix for every row, or prefixTab[r] for row r of a batch); sel is [rows x width],
/// width at least topK plus every row's prefix blocks.
AMQE_EXPORT int amqe_index_select_prefixed(Engine* e, const float* q, int heads, int d,
    const float* blocks, const float* const* blockTab, const int* pos, const int* const* poss, int row0, int rows,
    int ratio, int topK, float scale, float* scores, long long ldScores, int* sel,
    int prefix, const int* prefixTab, int width)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || ratio < 1 || topK < 1 || heads < 1 || d < 1 || ldScores < 1) return -100;
    if (prefix < 0 || prefix % ratio != 0 || width < topK + prefix / ratio) return -100;
    IxSelArgs a{ q, heads, d, blocks, blockTab, pos, poss, row0, ratio, topK, scale, scores, ldScores, sel };
    a.aggregate = sx_aggregate();
    a.prefix = prefix;
    a.prefixTab = prefixTab;
    a.width = width;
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
    const int* sel; int topK, ratio;                 // [rows, topK]: topK the lists' width
    float* part; int nsplit;                         // [rows, hq, nsplit, d + 2]
    const int* prefixTab = nullptr; int budget = 0;  // a batch under prefixes: row r lists min(nb, budget + prefixTab[r] / ratio)
};

// The blocks row r lists: min(nb, width), or under a batch's prefixes its own budget plus its prefix's blocks.
__device__ __forceinline__ int sx_listed_blocks(const BlockAttnArgs& a, int r, int nb)
{
    return min(nb, a.prefixTab ? a.budget + a.prefixTab[r] / a.ratio : a.topK);
}

__device__ __forceinline__ float sx_softcapped(float s, float softcap)
{
    return softcap > 0.f ? softcap * tanhf(s / softcap) : s;
}

// Where a listed key's row starts and how to read it. A value takes a code, a block scale and
// its head's scale in NVFP4, so the row and the head's scale are found once a key, and the
// loops below fetch a group of values before they add them: waiting for each load in turn was
// most of this kernel's time. The sums keep their order, so the values are sx_kv_at's bits.
constexpr int SX_AHEAD = 8;    // keys whose values are fetched together
enum { SX_ROWS_F32 = 0, SX_ROWS_F16 = 1, SX_ROWS_NV4 = 2, SX_ROWS_MIXED = 3 };

template <int MODE>
struct SxValue
{
    // One value's fetched bytes, and its decode.
    float f; unsigned int code, scale;
    __device__ __forceinline__ void fetch(const float* cache, long long key, int col, int kvDim, int d, int exact)
    {
        if constexpr (MODE == SX_ROWS_F32) f = cache[key * kvDim + col];
        else if constexpr (MODE == SX_ROWS_F16) code = reinterpret_cast<const unsigned short*>(cache)[key * kvDim + col];
        else if constexpr (MODE == SX_ROWS_NV4)
        {
            const unsigned char* row = reinterpret_cast<const unsigned char*>(cache) + sx_row_at(key, exact, kvDim, kvDim / d);
            code = row[col >> 1];
            scale = row[kvDim / 2 + (col >> 4)];
        }
        else f = sx_kv_at<true>(cache, key, col, kvDim, d, exact);
    }
    __device__ __forceinline__ float value(int col, float headScale) const
    {
        if constexpr (MODE == SX_ROWS_F16)
        {
            const unsigned short u = (unsigned short)code;
            return __half2float(*reinterpret_cast<const __half*>(&u));
        }
        else if constexpr (MODE == SX_ROWS_NV4) return sx_e2m1((code >> ((col & 1) << 2)) & 15u) * (e4m3_value((unsigned char)scale) * headScale);
        else return f;
    }
};

struct BlockAttnRun
{
    const float* kCache; const float* vCache; const float* q;
    int n, kvh, kvDim, d, exact, lane, warp;
    float scale, softcap;
};

template <int MODE, int DPL>
__device__ __forceinline__ void block_attention_scores(const BlockAttnRun& t, const int* keyOf, const float* kHead, float* sp)
{
    const int lane = t.lane, D = t.d;
    float qv[DPL];
    #pragma unroll
    for (int i = 0; i < DPL; i++) qv[i] = lane + 32 * i < D ? t.q[lane + 32 * i] : 0.f;
    for (int j0 = t.warp * 4; j0 < t.n; j0 += SX_THREADS / 32 * 4)
    {
        SxValue<MODE> x[4][DPL];
        float hs[4], s[4];
        #pragma unroll
        for (int u = 0; u < 4; u++)
        {
            const int j = min(j0 + u, t.n - 1);
            const long long key = keyOf[j];
            hs[u] = MODE == SX_ROWS_NV4 ? kHead[j] : 0.f;
            #pragma unroll
            for (int i = 0; i < DPL; i++) x[u][i].fetch(t.kCache, key, t.kvh * D + min(lane + 32 * i, D - 1), t.kvDim, D, t.exact);
        }
        #pragma unroll
        for (int u = 0; u < 4; u++)
        {
            s[u] = 0.f;
            #pragma unroll
            for (int i = 0; i < DPL; i++)
                if (lane + 32 * i < D) s[u] = fmaf(qv[i], x[u][i].value(t.kvh * D + lane + 32 * i, hs[u]), s[u]);
        }
        #pragma unroll
        for (int u = 0; u < 4; u++)
        {
            float v = warp_sum(s[u]) * t.scale;
            if (lane == 0 && j0 + u < t.n) sp[j0 + u] = sx_softcapped(v, t.softcap);
        }
    }
}

template <int MODE>
__device__ __forceinline__ void block_attention_values(const BlockAttnRun& t, const int* keyOf, const float* vHead, const float* sp, float* out)
{
    for (int c = threadIdx.x; c < t.d; c += blockDim.x)
    {
        const int col = t.kvh * t.d + c;
        float acc = 0.f;
        for (int j0 = 0; j0 < t.n; j0 += SX_AHEAD)
        {
            SxValue<MODE> x[SX_AHEAD];
            #pragma unroll
            for (int u = 0; u < SX_AHEAD; u++) x[u].fetch(t.vCache, keyOf[min(j0 + u, t.n - 1)], col, t.kvDim, t.d, t.exact);
            #pragma unroll
            for (int u = 0; u < SX_AHEAD; u++)
                if (j0 + u < t.n) acc = fmaf(sp[j0 + u], x[u].value(col, MODE == SX_ROWS_NV4 ? vHead[j0 + u] : 0.f), acc);
        }
        out[c] = acc;
    }
}

template <int DPL, bool FP4>
__global__ void __launch_bounds__(SX_THREADS) block_attention_kernel(BlockAttnArgs a)
{
    pdl_enter();
    const int D = a.d;
    __shared__ float sp[SX_KEYS], kHead[SX_KEYS], vHead[SX_KEYS];
    __shared__ int keyOf[SX_KEYS];
    __shared__ float red[32];
    int h = blockIdx.x, r = blockIdx.y, split = blockIdx.z;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* kCache = a.kTab ? a.kTab[r] : a.k;
    const float* vCache = a.vTab ? a.vTab[r] : a.v;
    int qPos = sx_position(a.pos, a.posTab, a.row0, r);
    int nb = (qPos + 1) / a.ratio;
    int nsel = sx_listed_blocks(a, r, nb);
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
    const int kvh = h / (a.hq / a.hkv);
    const int kvDim = a.hkv * D;
    const int exact = FP4 ? (a.posTab ? a.posTab[r][1] : a.pos[1]) : 0;
    bool plainRow = false, codedRow = false;
    if ((int)threadIdx.x < n)
    {
        int j = v0 + (int)threadIdx.x;
        const int key = j < listed ? sel[j / a.ratio] * a.ratio + j % a.ratio : nb * a.ratio + (j - listed);
        keyOf[threadIdx.x] = key;
        plainRow = key < sx_ex_rows(exact);
        codedRow = !plainRow;
        if (FP4 && codedRow)
        {
            const long long at = sx_row_at(key, exact, kvDim, a.hkv) + sx_head_off(kvDim) + 4LL * kvh;
            const float ks = *reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(kCache) + at);
            const float vs = *reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(vCache) + at);
            kHead[threadIdx.x] = ks;
            vHead[threadIdx.x] = vs;
        }
    }
    int mode = SX_ROWS_F32;
    if (FP4)
    {
        const bool anyPlain = __syncthreads_or(plainRow), anyCoded = __syncthreads_or(codedRow);
        mode = anyPlain ? (anyCoded || !sx_ex_f16(exact) ? SX_ROWS_MIXED : SX_ROWS_F16) : SX_ROWS_NV4;
    }
    else __syncthreads();
    const BlockAttnRun t{ kCache, vCache, a.q + ((long long)r * a.hq + h) * D, n, kvh, kvDim, D, exact, lane, warp, a.scale, a.softcap };
    if (!FP4) block_attention_scores<SX_ROWS_F32, DPL>(t, keyOf, kHead, sp);
    else if (mode == SX_ROWS_F16) block_attention_scores<SX_ROWS_F16, DPL>(t, keyOf, kHead, sp);
    else if (mode == SX_ROWS_NV4) block_attention_scores<SX_ROWS_NV4, DPL>(t, keyOf, kHead, sp);
    else block_attention_scores<SX_ROWS_MIXED, DPL>(t, keyOf, kHead, sp);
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
    if (!FP4) block_attention_values<SX_ROWS_F32>(t, keyOf, vHead, sp, out + 2);
    else if (mode == SX_ROWS_F16) block_attention_values<SX_ROWS_F16>(t, keyOf, vHead, sp, out + 2);
    else if (mode == SX_ROWS_NV4) block_attention_values<SX_ROWS_NV4>(t, keyOf, vHead, sp, out + 2);
    else block_attention_values<SX_ROWS_MIXED>(t, keyOf, vHead, sp, out + 2);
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
        for (int s0 = 0; s0 < nsplit; s0 += SX_AHEAD)
        {
            float x[SX_AHEAD];   // fetched together, added in order; an empty split's sums were never written
            #pragma unroll
            for (int u = 0; u < SX_AHEAD; u++) x[u] = base[(long long)min(s0 + u, nsplit - 1) * (d + 2) + 2 + c];
            #pragma unroll
            for (int u = 0; u < SX_AHEAD; u++)
            {
                const float w = s0 + u < nsplit ? wts[s0 + u] : 0.f;
                if (w != 0.f) v = fmaf(w, x[u], v);
            }
        }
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

// ── the same, a KV head's query heads together ──────────────────────────────
//
// The kernel above has a block a query head, so the G query heads that share a KV head each
// fetch and decode the same keys and values; from an NVFP4 cache that decode is most of the
// time (GB10, 8 rows of 16 heads over 2048 keys: 1.17 ms). Here a block takes a row, a KV head
// and SG_KEYS of the row's keys, decodes each value once and adds it into all G heads' sums.
// A split's sums are of its own row alone, so a row's bits do not depend on the rows beside
// it. AMQE_BLOCK_GROUP=0 keeps the kernel above; both leave the splits to the same combine.

constexpr int SG_KEYS = 128;
constexpr int SG_THREADS = 256;

// DPL neighbouring values of a key's row, fetched as one word where the cache is NVFP4.
template <int MODE, int DPL>
struct SgRun
{
    float f[MODE == SX_ROWS_NV4 ? 1 : DPL]; unsigned int code, scale;
    __device__ __forceinline__ void fetch(const float* cache, long long key, int col, int kvDim, int d, int exact)
    {
        if constexpr (MODE == SX_ROWS_NV4)
        {
            const unsigned char* row = reinterpret_cast<const unsigned char*>(cache) + sx_row_at(key, exact, kvDim, kvDim / d);
            if constexpr (DPL == 8) code = *reinterpret_cast<const unsigned int*>(row + (col >> 1));
            else code = *reinterpret_cast<const unsigned short*>(row + (col >> 1));
            scale = row[kvDim / 2 + (col >> 4)];
        }
        else
        {
            #pragma unroll
            for (int i = 0; i < DPL; i++)
            {
                if constexpr (MODE == SX_ROWS_F32) f[i] = cache[key * kvDim + col + i];
                else if constexpr (MODE == SX_ROWS_F16) f[i] = __half2float(reinterpret_cast<const __half*>(cache)[key * kvDim + col + i]);
                else f[i] = sx_kv_at<true>(cache, key, col + i, kvDim, d, exact);
            }
        }
    }
    // What value(i, step) multiplies a code by: half the block's scale times its head's, since codes count halves.
    __device__ __forceinline__ float step(float headScale) const
    {
        if constexpr (MODE == SX_ROWS_NV4) return 0.5f * (e4m3_value((unsigned char)scale) * headScale);
        else return 1.f;
    }
    __device__ __forceinline__ float value(int i, float by) const
    {
        if constexpr (MODE == SX_ROWS_NV4)
        {
            const unsigned int c = code >> (4 * i);
            const int m = (int)((0xC8643210u >> (4 * (c & 7u))) & 15u);
            return (float)((c & 8u) ? -m : m) * by;
        }
        else return f[i];
    }
};

// 32 sums a lane, each lane's share of them; lane i returns the i-th's total over the warp.
__device__ __forceinline__ float sg_warp_totals(float (&v)[32], int lane)
{
    #pragma unroll
    for (int half = 16; half > 0; half >>= 1)
    {
        const bool upper = (lane & half) != 0;
        #pragma unroll
        for (int i = 0; i < half; i++)
        {
            const float keep = upper ? v[i + half] : v[i], give = upper ? v[i] : v[i + half];
            v[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, give, half);
        }
    }
    return v[0];
}

template <int MODE, int G, int DPL>
__device__ __forceinline__ void block_group_scores(const BlockAttnRun& t, const int* keyOf, const float* kHead, float* sp)
{
    constexpr int KU = 32 / G;   // keys a warp takes at once
    const int at = t.lane * DPL;
    float qv[G][DPL];
    #pragma unroll
    for (int h = 0; h < G; h++)
        #pragma unroll
        for (int i = 0; i < DPL; i++) qv[h][i] = t.q[h * t.d + at + i];
    for (int j0 = t.warp * KU; j0 < t.n; j0 += SG_THREADS / 32 * KU)
    {
        SgRun<MODE, DPL> x[KU];
        float by[KU], s[32];
        #pragma unroll
        for (int u = 0; u < KU; u++)
        {
            const int j = min(j0 + u, t.n - 1);
            by[u] = MODE == SX_ROWS_NV4 ? kHead[j] : 0.f;
            x[u].fetch(t.kCache, keyOf[j], t.kvh * t.d + at, t.kvDim, t.d, t.exact);
        }
        #pragma unroll
        for (int u = 0; u < KU; u++)
        {
            const float step = x[u].step(by[u]);
            #pragma unroll
            for (int h = 0; h < G; h++) s[u * G + h] = 0.f;
            #pragma unroll
            for (int i = 0; i < DPL; i++)
            {
                const float k = x[u].value(i, step);
                #pragma unroll
                for (int h = 0; h < G; h++) s[u * G + h] = fmaf(qv[h][i], k, s[u * G + h]);
            }
        }
        // Sum u·G + h is head h's score of key j0 + u, which is also its place in sp.
        const float v = sg_warp_totals(s, t.lane) * t.scale;
        if (j0 + t.lane / G < t.n) sp[j0 * G + t.lane] = sx_softcapped(v, t.softcap);
    }
}

template <int MODE, int G>
__device__ __forceinline__ void block_group_values(const BlockAttnRun& t, const int* keyOf, const float* vHead, const float* sp,
    float* out, long long perHead)
{
    const int c = threadIdx.x;
    if (c >= t.d) return;
    const int col = t.kvh * t.d + c;
    float acc[G];
    #pragma unroll
    for (int h = 0; h < G; h++) acc[h] = 0.f;
    for (int j0 = 0; j0 < t.n; j0 += SX_AHEAD)
    {
        SxValue<MODE> x[SX_AHEAD];
        #pragma unroll
        for (int u = 0; u < SX_AHEAD; u++) x[u].fetch(t.vCache, keyOf[min(j0 + u, t.n - 1)], col, t.kvDim, t.d, t.exact);
        #pragma unroll
        for (int u = 0; u < SX_AHEAD; u++)
        {
            if (j0 + u >= t.n) continue;
            const float v = x[u].value(col, MODE == SX_ROWS_NV4 ? vHead[j0 + u] : 0.f);
            #pragma unroll
            for (int h4 = 0; h4 < G; h4 += 4)
            {
                const float4 p = *reinterpret_cast<const float4*>(sp + (j0 + u) * G + h4);
                acc[h4] = fmaf(p.x, v, acc[h4]); acc[h4 + 1] = fmaf(p.y, v, acc[h4 + 1]);
                acc[h4 + 2] = fmaf(p.z, v, acc[h4 + 2]); acc[h4 + 3] = fmaf(p.w, v, acc[h4 + 3]);
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < G; h++) out[h * perHead + 2 + c] = acc[h];
}

// x: the KV head; y: the row; z: the split.
template <int G, int DPL, bool FP4>
__global__ void __launch_bounds__(SG_THREADS) block_attention_group_kernel(BlockAttnArgs a)
{
    pdl_enter();
    __shared__ __align__(16) float sp[SG_KEYS * G];
    __shared__ float kHead[SG_KEYS], vHead[SG_KEYS];
    __shared__ int keyOf[SG_KEYS];
    const int D = a.d, kvh = blockIdx.x, r = blockIdx.y, split = blockIdx.z;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* kCache = a.kTab ? a.kTab[r] : a.k;
    const float* vCache = a.vTab ? a.vTab[r] : a.v;
    const int qPos = sx_position(a.pos, a.posTab, a.row0, r);
    const int nb = (qPos + 1) / a.ratio;
    const int listed = sx_listed_blocks(a, r, nb) * a.ratio;
    const int count = listed + (qPos + 1 - nb * a.ratio);
    const int v0 = split * SG_KEYS, n = min(SG_KEYS, count - v0);
    // Head h of the group's split: the floats block_attention_combine_kernel reads.
    const long long perHead = (long long)a.nsplit * (D + 2);
    float* out = a.part + (((long long)r * a.hq + kvh * G) * a.nsplit + split) * (D + 2);
    if (n <= 0)
    {
        if (threadIdx.x < G) { out[threadIdx.x * perHead] = -INFINITY; out[threadIdx.x * perHead + 1] = 0.f; }
        return;
    }
    const int* sel = a.sel + (long long)r * a.topK;
    const int kvDim = a.hkv * D;
    const int exact = FP4 ? (a.posTab ? a.posTab[r][1] : a.pos[1]) : 0;
    bool plainRow = false, codedRow = false;
    if ((int)threadIdx.x < n)
    {
        const int j = v0 + (int)threadIdx.x;
        const int key = j < listed ? sel[j / a.ratio] * a.ratio + j % a.ratio : nb * a.ratio + (j - listed);
        keyOf[threadIdx.x] = key;
        plainRow = key < sx_ex_rows(exact);
        codedRow = !plainRow;
        if (FP4 && codedRow)
        {
            const long long at = sx_row_at(key, exact, kvDim, a.hkv) + sx_head_off(kvDim) + 4LL * kvh;
            kHead[threadIdx.x] = *reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(kCache) + at);
            vHead[threadIdx.x] = *reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(vCache) + at);
        }
    }
    int mode = SX_ROWS_F32;
    if (FP4)
    {
        const bool anyPlain = __syncthreads_or(plainRow), anyCoded = __syncthreads_or(codedRow);
        mode = anyPlain ? (anyCoded || !sx_ex_f16(exact) ? SX_ROWS_MIXED : SX_ROWS_F16) : SX_ROWS_NV4;
    }
    else __syncthreads();
    const BlockAttnRun t{ kCache, vCache, a.q + ((long long)r * a.hq + kvh * G) * D, n, kvh, kvDim, D, exact, lane, warp, a.scale, a.softcap };
    if (!FP4) block_group_scores<SX_ROWS_F32, G, DPL>(t, keyOf, kHead, sp);
    else if (mode == SX_ROWS_F16) block_group_scores<SX_ROWS_F16, G, DPL>(t, keyOf, kHead, sp);
    else if (mode == SX_ROWS_NV4) block_group_scores<SX_ROWS_NV4, G, DPL>(t, keyOf, kHead, sp);
    else block_group_scores<SX_ROWS_MIXED, G, DPL>(t, keyOf, kHead, sp);
    __syncthreads();
    if (warp < G)   // a warp a head
    {
        float m = -INFINITY, l = 0.f;
        for (int j = lane; j < n; j += 32) m = fmaxf(m, sp[j * G + warp]);
        m = warp_max(m);
        for (int j = lane; j < n; j += 32)
        {
            const float p = __expf(sp[j * G + warp] - m);
            sp[j * G + warp] = p;
            l += p;
        }
        l = warp_sum(l);
        if (lane == 0) { out[warp * perHead] = m; out[warp * perHead + 1] = l; }
    }
    __syncthreads();
    if (!FP4) block_group_values<SX_ROWS_F32, G>(t, keyOf, vHead, sp, out, perHead);
    else if (mode == SX_ROWS_F16) block_group_values<SX_ROWS_F16, G>(t, keyOf, vHead, sp, out, perHead);
    else if (mode == SX_ROWS_NV4) block_group_values<SX_ROWS_NV4, G>(t, keyOf, vHead, sp, out, perHead);
    else block_group_values<SX_ROWS_MIXED, G>(t, keyOf, vHead, sp, out, perHead);
}

static int gBlockGroup = -1;   // -1: AMQE_BLOCK_GROUP decides (0 turns it off)

/// The grouped kernel on (1), off (0), or as AMQE_BLOCK_GROUP says (-1). For the parity tests.
AMQE_EXPORT void amqe_set_block_group(int on) { gBlockGroup = on; }

static bool block_group_on()
{
    if (gBlockGroup < 0) { const char* v = getenv("AMQE_BLOCK_GROUP"); gBlockGroup = v && v[0] == '0' ? 0 : 1; }
    return gBlockGroup != 0;
}

template <int G, int DPL>
static int launch_block_attention_group(Engine* e, BlockAttnArgs a, int rows, const float* gate, float* out)
{
    a.nsplit = (int)(((long long)(a.topK + 1) * a.ratio + SG_KEYS - 1) / SG_KEYS);
    const dim3 grid(a.hkv, rows, a.nsplit);
    if (e->kvFp4)
        launch(block_attention_group_kernel<G, DPL, true>, grid, SG_THREADS, 0, e->stream, a);
    else
        launch(block_attention_group_kernel<G, DPL, false>, grid, SG_THREADS, 0, e->stream, a);
    launch(block_attention_combine_kernel, dim3(a.hq, rows), a.d < 128 ? 128 : a.d, a.nsplit * sizeof(float), e->stream,
        (const float*)a.part, gate, out, a.hq, a.d, a.nsplit);
    return ok(cudaGetLastError());
}

/// Softmax attention of q [rows, hq·d] over each row's listed blocks and its tail,
/// into out [rows, hq·d] (gated when gate is given). One sequence (kCache, vCache, rows
/// at *pos + row0 + r) or a batch (kCaches[r], vCaches[r], row r at *poss[r]). sel is
/// [rows x topK] as amqe_index_select writes it; part holds amqe_block_attention_part floats.
AMQE_EXPORT int amqe_block_attention_prefixed(Engine* e, const float* q, const float* kCache, const float* vCache,
    const float* const* kCaches, const float* const* vCaches, const float* gate, float* out,
    const int* pos, const int* const* poss, int row0, int rows, int hq, int hkv, int d,
    float scale, float softcap, const int* sel, int topK, int ratio, float* part, const int* prefixTab, int budget);

AMQE_EXPORT int amqe_block_attention(Engine* e, const float* q, const float* kCache, const float* vCache,
    const float* const* kCaches, const float* const* vCaches, const float* gate, float* out,
    const int* pos, const int* const* poss, int row0, int rows, int hq, int hkv, int d,
    float scale, float softcap, const int* sel, int topK, int ratio, float* part)
{
    return amqe_block_attention_prefixed(e, q, kCache, vCache, kCaches, vCaches, gate, out, pos, poss, row0, rows,
        hq, hkv, d, scale, softcap, sel, topK, ratio, part, nullptr, 0);
}

/// amqe_block_attention over lists of width topK of which row r of a batch lists
/// min(nb, budget + prefixTab[r] / ratio) (amqe_index_select_prefixed's, rows under different
/// prefixes); prefixTab null: min(nb, topK), as amqe_block_attention. part is sized by topK.
AMQE_EXPORT int amqe_block_attention_prefixed(Engine* e, const float* q, const float* kCache, const float* vCache,
    const float* const* kCaches, const float* const* vCaches, const float* gate, float* out,
    const int* pos, const int* const* poss, int row0, int rows, int hq, int hkv, int d,
    float scale, float softcap, const int* sel, int topK, int ratio, float* part, const int* prefixTab, int budget)
{ AMQL_BIND_DEVICE();
    if (d < 1 || (d > 256 && d != 512) || rows < 1 || hkv < 1 || hq % hkv != 0 || topK < 1 || ratio < 1) return -100;
    if (prefixTab && (budget < 1 || budget > topK)) return -100;
    BlockAttnArgs a{ q, kCache, vCache, kCaches, vCaches, pos, poss, row0, hq, hkv, d, scale, softcap,
        sel, topK, ratio, part, sx_splits(topK, ratio) };
    a.prefixTab = prefixTab;
    a.budget = budget;
    if (block_group_on() && (d == 128 || d == 256))
    {
        const int g = hq / hkv;
        if (g == 8) return d == 256 ? launch_block_attention_group<8, 8>(e, a, rows, gate, out) : launch_block_attention_group<8, 4>(e, a, rows, gate, out);
        if (g == 4) return d == 256 ? launch_block_attention_group<4, 8>(e, a, rows, gate, out) : launch_block_attention_group<4, 4>(e, a, rows, gate, out);
    }
    switch ((d + 31) / 32)
    {
#define SX_CASE(n) case n: return launch_block_attention<n>(e, a, rows, gate, out);
        SX_CASE(1) SX_CASE(2) SX_CASE(3) SX_CASE(4) SX_CASE(5) SX_CASE(6) SX_CASE(7) SX_CASE(8) SX_CASE(16)
#undef SX_CASE
        default: return -100;
    }
}

// ── prompt chunks: the indexer's scores as one GEMM ────────────────────────
//
// For a prompt chunk (positions known on the host) the block scores of every row are
// products of its queries with every block key: S = Q·Kᵀ over the rows' heads at once
// (FP32, never TF32: the scores choose the blocks), then each row's sum over its heads of
// relu(S) times the scale, summed in the order index_score_kernel sums them.

// scores[r][j] = scale · Σ_h relu(tmp[r·heads + h][j]) for j below row r's complete blocks.
__global__ void index_relu_sum_kernel(const float* tmp, long long ldTmp, float* scores, long long ldScores,
    int heads, int rows, int pos0, int ratio, int nbMost, float scale)
{
    pdl_enter();
    int r = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int nb = (pos0 + r + 1) / ratio;
    if (r >= rows || j >= nb || j >= nbMost) return;
    float total = 0.f;
    for (int h = 0; h < heads; h++) total += fmaxf(tmp[((long long)r * heads + h) * ldTmp + j], 0.f);
    scores[(long long)r * ldScores + j] = total * scale;
}

// ── prompt chunks: the indexer's scores without a score a head ─────────────
//
// The GEMM above writes every head's score of every block, heads times the bytes of the sum, and
// the relu sum reads them all back. Here the queries and block keys go to FP16 once (they are
// normed, so their values lie well inside its range) and a block of the grid takes 128 block keys
// by 128 query heads on the tensor cores, a row's heads side by side: the relu sum is formed in
// registers and only the sums are written.

#if !defined(AMQL_HIP)

constexpr int IS_M = 128;     // block keys a block of the grid
constexpr int IS_N = 128;     // query heads
constexpr int IS_KT = 64;     // of the width a stage
constexpr int IS_LD = IS_KT + 8;

// f32 to FP16, count values (even).
__global__ void index_half_kernel(const float* in, __half* out, long long count)
{
    pdl_enter();
    const long long i = 4 * (blockIdx.x * (long long)blockDim.x + threadIdx.x);
    if (i >= count) return;
    const float4 v = *reinterpret_cast<const float4*>(in + i);
    const uint2 h = make_uint2(half2_bits(v.x, v.y), half2_bits(v.z, v.w));
    *reinterpret_cast<uint2*>(out + i) = h;
}

struct IndexTileArgs
{
    const __half* q; const __half* keys;      // [rows, heads, d], [blocks, d]
    float* scores; long long ldScores;
    int d, heads, rows, pos0, ratio, blocks; float scale;
};

__global__ void __launch_bounds__(256) index_score_tiled_kernel(IndexTileArgs a)
{
    pdl_enter();
    extern __shared__ __align__(16) unsigned char is_smem[];
    __half* sA = reinterpret_cast<__half*>(is_smem);
    __half* sB = sA + IS_M * IS_LD;
    const int j0 = blockIdx.x * IS_M, perBlock = IS_N / a.heads, r0 = blockIdx.y * perBlock;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wm = (warp & 3) * 32, wn = (warp >> 2) * 64;
    // Nothing here for rows that see no block this far.
    if (j0 >= (a.pos0 + min(a.rows, r0 + perBlock)) / a.ratio) return;
    float acc[2][8][4];
    #pragma unroll
    for (int m = 0; m < 2; m++)
        #pragma unroll
        for (int n = 0; n < 8; n++) acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.f;
    for (int k0 = 0; k0 < a.d; k0 += IS_KT)
    {
        for (int i = threadIdx.x; i < (IS_M + IS_N) * (IS_KT / 8); i += blockDim.x)
        {
            const int row = i / (IS_KT / 8), c = (i % (IS_KT / 8)) * 8;
            const __half* src = nullptr;
            if (k0 + c < a.d)
            {
                if (row < IS_M) { if (j0 + row < a.blocks) src = a.keys + (long long)(j0 + row) * a.d + k0 + c; }
                else if (r0 + (row - IS_M) / a.heads < a.rows) src = a.q + ((long long)r0 * a.heads + row - IS_M) * a.d + k0 + c;
            }
            __half* dst = sA + row * IS_LD + c;
            if (src) amql_cp_async16(dst, src);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
        AMQL_CP_ASYNC_COMMIT();
        AMQL_CP_ASYNC_WAIT(0);
        __syncthreads();
        auto pair = [](const __half* p) { return *reinterpret_cast<const unsigned int*>(p); };
        #pragma unroll
        for (int k = 0; k < IS_KT; k += 16)
        {
            unsigned int f[2][4];
            #pragma unroll
            for (int m = 0; m < 2; m++)
            {
                const __half* p = sA + (wm + m * 16 + g) * IS_LD + k + 2 * t;
                f[m][0] = pair(p);
                f[m][1] = pair(p + 8 * IS_LD);
                f[m][2] = pair(p + 8);
                f[m][3] = pair(p + 8 * IS_LD + 8);
            }
            #pragma unroll
            for (int n = 0; n < 8; n++)
            {
                const __half* p = sB + (wn + n * 8 + g) * IS_LD + k + 2 * t;
                const unsigned int b0 = pair(p), b1 = pair(p + 8);
                #pragma unroll
                for (int m = 0; m < 2; m++) mma16816(acc[m][n], f[m], b0, b1);
            }
        }
        __syncthreads();
    }
    // A lane holds query heads 2t and 2t + 1 of each run of eight; a row's heads are 2, 4 or 8 of them.
    #pragma unroll
    for (int n = 0; n < 8; n++)
    {
        const int r = r0 + (wn + n * 8 + 2 * t) / a.heads;
        const bool writes = ((2 * t) & (a.heads - 1)) == 0;
        const int nb = (a.pos0 + r + 1) / a.ratio;
        #pragma unroll
        for (int m = 0; m < 2; m++)
        {
            #pragma unroll
            for (int half = 0; half < 2; half++)
            {
                const int j = j0 + wm + m * 16 + g + 8 * half;
                float v = fmaxf(acc[m][n][2 * half], 0.f) + fmaxf(acc[m][n][2 * half + 1], 0.f);
                if (a.heads >= 4) v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (a.heads >= 8) v += __shfl_xor_sync(0xffffffffu, v, 2);
                if (writes && r < a.rows && j < nb && j < a.blocks) a.scores[(long long)r * a.ldScores + j] = v * a.scale;
            }
        }
    }
}

static int gIndexTiles = -1;   // -1: AMQE_INDEX_TILES decides (on unless 0)

static bool index_tiles()
{
    if (gIndexTiles < 0) { const char* v = getenv("AMQE_INDEX_TILES"); gIndexTiles = v && v[0] == '0' ? 0 : 1; }
    return gIndexTiles == 1;
}

// Every row's scores into `scores`, or false when the shape or the scratch does not suit (nothing has run).
static bool index_scores_tiled(Engine* e, const float* q, int heads, int d, const float* blocks, int first, int rows, int ratio,
    float scale, float* scores, long long ldScores, float* tmp, long long tmpFloats)
{
    if (!index_tiles() || e->prefillF32 || (heads != 2 && heads != 4 && heads != 8) || d < 8 || d % 8 != 0) return false;
    const int nb = (first + rows) / ratio;
    const long long nq = (long long)rows * heads * d, nk = (long long)nb * d;
    if ((nq + nk) / 2 + 8 > tmpFloats || (((uintptr_t)tmp | (uintptr_t)q | (uintptr_t)blocks) & 15) != 0) return false;
    __half* hq = reinterpret_cast<__half*>(tmp);
    __half* hk = hq + nq;
    launch(index_half_kernel, (unsigned)((nq / 4 + 255) / 256), 256, 0, e->stream, q, hq, nq);
    launch(index_half_kernel, (unsigned)((nk / 4 + 255) / 256), 256, 0, e->stream, blocks, hk, nk);
    IndexTileArgs a{ hq, hk, scores, ldScores, d, heads, rows, first, ratio, nb, scale };
    const int per = IS_N / heads;
    launch(index_score_tiled_kernel, dim3((nb + IS_M - 1) / IS_M, (rows + per - 1) / per), 256,
        (size_t)(IS_M + IS_N) * IS_LD * sizeof(__half), e->stream, a);
    return true;
}
#else
static int gIndexTiles = 0;
static bool index_tiles() { return false; }
static bool index_scores_tiled(Engine*, const float*, int, int, const float*, int, int, int, float, float*, long long, float*, long long) { return false; }
#endif

/// Turns the prompt chunks' tiled block scores on (1), off (0) or leaves them (-1); returns what it was.
AMQE_EXPORT int amqe_index_tiles(int on)
{
    const int was = index_tiles() ? 1 : 0;
    if (on >= 0) gIndexTiles = on ? 1 : 0;
    return was;
}

/// amqe_index_select for one sequence's prompt rows whose first position the host knows
/// (pos0, of row 0; the device counter pos still marks where the sequence stands): the
/// scores through cuBLAS in groups of rows that fit tmp (tmpFloats floats), then the
/// same top k. Returns -200 when tmp cannot hold even one row's scores.
AMQE_EXPORT int amqe_index_select_rows_prefixed(Engine* e, const float* q, int heads, int d, const float* blocks,
    const int* pos, int pos0, int row0, int rows, int ratio, int topK, float scale,
    float* scores, long long ldScores, int* sel, float* tmp, long long tmpFloats, int prefix, int width);

AMQE_EXPORT int amqe_index_select_rows(Engine* e, const float* q, int heads, int d, const float* blocks,
    const int* pos, int pos0, int row0, int rows, int ratio, int topK, float scale,
    float* scores, long long ldScores, int* sel, float* tmp, long long tmpFloats)
{
    return amqe_index_select_rows_prefixed(e, q, heads, d, blocks, pos, pos0, row0, rows, ratio, topK, scale,
        scores, ldScores, sel, tmp, tmpFloats, 0, topK);
}

/// amqe_index_select_rows under a prefix of `prefix` rows (a whole number of blocks, kept by every
/// row on top of topK and never chosen by score); sel is [rows x width], width >= topK + prefix / ratio.
/// The prefix's blocks may be scored with the rest (their keys are zeros); the top k never takes them.
AMQE_EXPORT int amqe_index_select_rows_prefixed(Engine* e, const float* q, int heads, int d, const float* blocks,
    const int* pos, int pos0, int row0, int rows, int ratio, int topK, float scale,
    float* scores, long long ldScores, int* sel, float* tmp, long long tmpFloats, int prefix, int width)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || ratio < 1 || topK < 1 || heads < 1 || d < 1 || ldScores < 1) return -100;
    if (prefix < 0 || prefix % ratio != 0 || width < topK + prefix / ratio) return -100;
    const int forced = prefix / ratio;
    int first = pos0 + row0;                    // row 0's position
    int nbMost = (first + rows) / ratio;        // the complete blocks the last row sees
    if (nbMost > ldScores) return -100;
    if (nbMost - forced > topK && !index_scores_tiled(e, q, heads, d, blocks, first, rows, ratio, scale, scores, ldScores, tmp, tmpFloats))
    {
        long long ld = nbMost;
        long long per = tmpFloats / (ld * heads);
        if (per < 1) return -200;
        const float one = 1.f, zero = 0.f;
        for (int r0 = 0; r0 < rows; r0 += (int)per)
        {
            int n = (int)(per < rows - r0 ? per : rows - r0);
            int nbHere = (first + r0 + n) / ratio;
            if (nbHere - forced <= topK) continue;   // these rows keep every block
            // Column-major tmp[nbHere x n·heads] = Kbᵀ · Q: row (r, h) of the scores is column r·heads + h.
            auto st = cublasGemmEx(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, nbHere, n * heads, d,
                &one, blocks, CUDA_R_32F, d, q + (long long)r0 * heads * d, CUDA_R_32F, d,
                &zero, tmp, CUDA_R_32F, (int)ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
            dim3 grid((unsigned)((nbHere + 255) / 256), (unsigned)n);
            launch(index_relu_sum_kernel, grid, 256, 0, e->stream, (const float*)tmp, ld,
                scores + (long long)r0 * ldScores, ldScores, heads, n, first + r0, ratio, nbHere, scale);
        }
    }
    IxSelArgs a{ q, heads, d, blocks, nullptr, pos, nullptr, row0, ratio, topK, scale, scores, ldScores, sel };
    a.aggregate = sx_aggregate();
    a.prefix = prefix;
    a.width = width;
    launch(index_select_kernel, dim3(rows), IX_SELECT_THREADS, 0, e->stream, a);
    return ok(cudaGetLastError());
}

// ── prompt chunks: each row over its own listed keys ───────────────────────
//
// One block per (row, KV head): the row's keys (its listed blocks, then its tail), LR_KEYS at a
// time, one a thread. A thread scores its key against every query head the KV head serves (the
// queries in shared memory, so each key is read once for the group), the block takes each head's
// maximum and sum for an online softmax, and each thread then accumulates one dimension of every
// head's output over the pass's keys. A row's work is its budget, whatever its position; f32
// throughout, like the exact prompt path.

constexpr int LR_THREADS = 256;
constexpr int LR_GMAX = 8;             // query heads a KV head may serve
constexpr int LR_KEYS = LR_THREADS;    // keys a pass takes

// Eight values of a cache row from column c (a multiple of 8, inside one head).
template <bool FP4>
static __device__ __forceinline__ void lr_load8(const float* cache, long long key, int c, int kvDim, int d, int exact, float* o)
{
    if constexpr (FP4)
    {
        if (key >= sx_ex_rows(exact))
        {
            const unsigned char* row = reinterpret_cast<const unsigned char*>(cache) + sx_row_at(key, exact, kvDim, kvDim / d);
            unsigned int w = *reinterpret_cast<const unsigned int*>(row + (c >> 1));
            float s = e4m3_value(row[kvDim / 2 + (c >> 4)]) * reinterpret_cast<const float*>(row + sx_head_off(kvDim))[c / d];
            #pragma unroll
            for (int i = 0; i < 4; i++)
            {
                float2 f = e2m1x2_value((unsigned char)(w >> (8 * i)));   // low nibble first, as sx_kv_at reads
                o[2 * i] = f.x * s;
                o[2 * i + 1] = f.y * s;
            }
            return;
        }
        if (sx_ex_f16(exact))
        {
            uint4 w = *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(cache) + key * kvDim + c);
            const __half2* h = reinterpret_cast<const __half2*>(&w);
            #pragma unroll
            for (int i = 0; i < 4; i++)
            {
                float2 f = __half22float2(h[i]);
                o[2 * i] = f.x;
                o[2 * i + 1] = f.y;
            }
            return;
        }
    }
    const float4* p = reinterpret_cast<const float4*>(cache + key * kvDim + c);
    float4 x = p[0], y = p[1];
    o[0] = x.x; o[1] = x.y; o[2] = x.z; o[3] = x.w;
    o[4] = y.x; o[5] = y.y; o[6] = y.z; o[7] = y.w;
}

struct ListedArgs
{
    const float* q; const float* k; const float* v; const float* gate; float* out;
    int pos0, hq, hkv, d, exact;
    float scale, softcap;
    const int* sel; int topK, ratio;
};

template <bool FP4>
__global__ void __launch_bounds__(LR_THREADS) rows_listed_kernel(ListedArgs a)
{
    pdl_enter();
    extern __shared__ float lsm[];          // queries [d][LR_GMAX], then the pass's weights [LR_KEYS][LR_GMAX]
    __shared__ int keyOf[LR_KEYS];
    // NVFP4: a key's row (bytes from the cache; -1 for an exact row), its head's block scales
    // (each the e4m3 scale times the head's), and the e2m1 values: the per-value conversions
    // otherwise outnumber the multiplies.
    __shared__ long long rowOf[FP4 ? LR_KEYS : 1];
    __shared__ float vScale[FP4 ? LR_KEYS * (LR_THREADS / 16) : 1];
    __shared__ float e2m1[16];
    __shared__ float red[LR_THREADS / 32][LR_GMAX];
    __shared__ float mRun[LR_GMAX], lRun[LR_GMAX], corr[LR_GMAX];
    int r = blockIdx.x, kvh = blockIdx.y;
    int g = a.hq / a.hkv, D = a.d, kvDim = a.hkv * D;
    float* qs = lsm;
    float* ps = lsm + D * LR_GMAX;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int qPos = a.pos0 + r;
    int nb = (qPos + 1) / a.ratio;
    int listed = min(nb, a.topK) * a.ratio;
    int count = listed + (qPos + 1 - nb * a.ratio);
    for (int i = threadIdx.x; i < D * LR_GMAX; i += blockDim.x)
    {
        int c = i / LR_GMAX, h = i - c * LR_GMAX;
        qs[i] = h < g ? a.q[((long long)r * a.hq + kvh * g + h) * D + c] : 0.f;
    }
    if (threadIdx.x < LR_GMAX)
    {
        mRun[threadIdx.x] = -INFINITY;
        lRun[threadIdx.x] = 0.f;
    }
    if (FP4 && threadIdx.x < 16) e2m1[threadIdx.x] = sx_e2m1(threadIdx.x);
    const int* sel = a.sel + (long long)r * a.topK;
    float acc[LR_GMAX];
    #pragma unroll
    for (int h = 0; h < LR_GMAX; h++) acc[h] = 0.f;
    __syncthreads();
    for (int j0 = 0; j0 < count; j0 += LR_KEYS)
    {
        int j = j0 + (int)threadIdx.x;
        bool live = j < count;
        long long key = 0;
        if (live) key = j < listed ? (long long)sel[j / a.ratio] * a.ratio + j % a.ratio : (long long)nb * a.ratio + (j - listed);
        keyOf[threadIdx.x] = (int)key;
        if constexpr (FP4)
        {
            bool packed = live && key >= sx_ex_rows(a.exact);
            long long off = packed ? sx_row_at(key, a.exact, kvDim, a.hkv) : -1;
            rowOf[threadIdx.x] = off;
            if (packed)
            {
                const unsigned char* row = reinterpret_cast<const unsigned char*>(a.v) + off;
                float hs = reinterpret_cast<const float*>(row + sx_head_off(kvDim))[kvh];
                const unsigned char* sc = row + kvDim / 2 + kvh * (D / 16);
                for (int b = 0; b < D / 16; b++) vScale[threadIdx.x * (LR_THREADS / 16) + b] = e4m3_value(sc[b]) * hs;
            }
        }
        float s[LR_GMAX];
        #pragma unroll
        for (int h = 0; h < LR_GMAX; h++) s[h] = 0.f;
        if (live)
        {
            const unsigned char* krow = nullptr;
            float khs = 0.f;
            if constexpr (FP4)
            {
                if (key >= sx_ex_rows(a.exact))
                {
                    krow = reinterpret_cast<const unsigned char*>(a.k) + sx_row_at(key, a.exact, kvDim, a.hkv);
                    khs = reinterpret_cast<const float*>(krow + sx_head_off(kvDim))[kvh];
                }
            }
            uint4 codes = make_uint4(0, 0, 0, 0);
            float sc0 = 0.f, sc1 = 0.f;
            for (int c = 0; c < D; c += 8)
            {
                float kv[8];
                if (FP4 && krow)
                {
                    // Heads of a multiple of 32: 32 values a 16-byte load, each 16 under one e4m3 scale.
                    int col = kvh * D + c;
                    unsigned int w;
                    float sc;
                    if ((D & 31) == 0)
                    {
                        if ((c & 31) == 0)
                        {
                            codes = *reinterpret_cast<const uint4*>(krow + (col >> 1));
                            sc0 = e4m3_value(krow[kvDim / 2 + (col >> 4)]) * khs;
                            sc1 = e4m3_value(krow[kvDim / 2 + (col >> 4) + 1]) * khs;
                        }
                        int part = (c >> 3) & 3;
                        w = part == 0 ? codes.x : part == 1 ? codes.y : part == 2 ? codes.z : codes.w;
                        sc = part < 2 ? sc0 : sc1;
                    }
                    else
                    {
                        w = *reinterpret_cast<const unsigned int*>(krow + (col >> 1));
                        sc = e4m3_value(krow[kvDim / 2 + (col >> 4)]) * khs;
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; i++) kv[i] = e2m1[(w >> (4 * i)) & 15u] * sc;
                }
                else
                {
                    lr_load8<FP4>(a.k, key, kvh * D + c, kvDim, D, a.exact, kv);
                }
                #pragma unroll
                for (int i = 0; i < 8; i++)
                {
                    const float4* qq = reinterpret_cast<const float4*>(qs + (c + i) * LR_GMAX);
                    float4 q0 = qq[0], q1 = qq[1];
                    s[0] = fmaf(q0.x, kv[i], s[0]); s[1] = fmaf(q0.y, kv[i], s[1]);
                    s[2] = fmaf(q0.z, kv[i], s[2]); s[3] = fmaf(q0.w, kv[i], s[3]);
                    s[4] = fmaf(q1.x, kv[i], s[4]); s[5] = fmaf(q1.y, kv[i], s[5]);
                    s[6] = fmaf(q1.z, kv[i], s[6]); s[7] = fmaf(q1.w, kv[i], s[7]);
                }
            }
        }
        #pragma unroll
        for (int h = 0; h < LR_GMAX; h++)
        {
            s[h] = live ? sx_softcapped(s[h] * a.scale, a.softcap) : -INFINITY;
            float m = warp_max(s[h]);
            if (lane == 0) red[warp][h] = m;
        }
        __syncthreads();
        if (threadIdx.x < LR_GMAX)
        {
            int h = threadIdx.x;
            float m = -INFINITY;
            for (int w = 0; w < LR_THREADS / 32; w++) m = fmaxf(m, red[w][h]);
            float mNew = fmaxf(mRun[h], m);   // finite: every pass holds a key the row sees
            corr[h] = mRun[h] == -INFINITY ? 0.f : __expf(mRun[h] - mNew);
            mRun[h] = mNew;
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < LR_GMAX; h++)
        {
            float p = live ? __expf(s[h] - mRun[h]) : 0.f;
            ps[threadIdx.x * LR_GMAX + h] = p;
            float t = warp_sum(p);
            if (lane == 0) red[warp][h] = t;
        }
        __syncthreads();
        if (threadIdx.x < LR_GMAX)
        {
            int h = threadIdx.x;
            float t = 0.f;
            for (int w = 0; w < LR_THREADS / 32; w++) t += red[w][h];
            lRun[h] = lRun[h] * corr[h] + t;
        }
        int n = min(LR_KEYS, count - j0);
        for (int c = threadIdx.x; c < D; c += blockDim.x)   // D <= LR_THREADS: one dimension a thread
        {
            #pragma unroll
            for (int h = 0; h < LR_GMAX; h++) acc[h] *= corr[h];
            for (int jj = 0; jj < n; jj++)
            {
                float vv;
                if constexpr (FP4)
                {
                    long long off = rowOf[jj];
                    if (off >= 0)
                    {
                        int col = kvh * D + c;
                        unsigned int code = (reinterpret_cast<const unsigned char*>(a.v)[off + (col >> 1)] >> ((col & 1) << 2)) & 15u;
                        vv = e2m1[code] * vScale[jj * (LR_THREADS / 16) + (c >> 4)];
                    }
                    else
                    {
                        vv = sx_kv_at<FP4>(a.v, keyOf[jj], kvh * D + c, kvDim, D, a.exact);
                    }
                }
                else
                {
                    vv = sx_kv_at<FP4>(a.v, keyOf[jj], kvh * D + c, kvDim, D, a.exact);
                }
                const float4* pp = reinterpret_cast<const float4*>(ps + jj * LR_GMAX);
                float4 p0 = pp[0], p1 = pp[1];
                acc[0] = fmaf(p0.x, vv, acc[0]); acc[1] = fmaf(p0.y, vv, acc[1]);
                acc[2] = fmaf(p0.z, vv, acc[2]); acc[3] = fmaf(p0.w, vv, acc[3]);
                acc[4] = fmaf(p1.x, vv, acc[4]); acc[5] = fmaf(p1.y, vv, acc[5]);
                acc[6] = fmaf(p1.z, vv, acc[6]); acc[7] = fmaf(p1.w, vv, acc[7]);
            }
        }
        __syncthreads();
    }
    for (int c = threadIdx.x; c < D; c += blockDim.x)
    {
        #pragma unroll
        for (int h = 0; h < LR_GMAX; h++)
        {
            if (h >= g) break;
            long long o = ((long long)r * a.hq + kvh * g + h) * D + c;
            float v = acc[h] / lRun[h];
            if (a.gate) v *= sigmoidf_(a.gate[o]);
            a.out[o] = v;
        }
    }
}

/// Prompt attention of one sequence's chunk under block lists (sel [rows x topK] as
/// amqe_index_select writes it), rows at pos0..: each row over its own listed keys and tail
/// (see above). No scratch and no wait. Returns -200 for a geometry it does not take (more
/// than LR_GMAX query heads a KV head, heads wider than LR_THREADS or not a multiple of 8 (16 for
/// an NVFP4 or FP16 cache), or
/// rows that see the rows after them): the caller then takes another path.
AMQE_EXPORT int amqe_block_rows_listed(Engine* e, const float* q, const float* kCache, const float* vCache,
    const float* gate, float* out, int pos0, int rows, int hq, int hkv, int d, float scale, float softcap, int exact,
    const int* sel, int topK, int ratio)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || hkv < 1 || hq % hkv != 0 || d < 1 || topK < 1 || ratio < 1) return -100;
    if (e->reach || hq / hkv > LR_GMAX || d > LR_THREADS || d % (e->kvFp4 ? 16 : 8) != 0) return -200;
    ListedArgs a{ q, kCache, vCache, gate, out, pos0, hq, hkv, d, exact, scale, softcap, sel, topK, ratio };
    size_t smem = (size_t)(d + LR_KEYS) * LR_GMAX * sizeof(float);
    if (e->kvFp4)
        launch(rows_listed_kernel<true>, dim3(rows, hkv), LR_THREADS, smem, e->stream, a);
    else
        launch(rows_listed_kernel<false>, dim3(rows, hkv), LR_THREADS, smem, e->stream, a);
    return ok(cudaGetLastError());
}

// ── prompt chunks: each tile of rows over the union of its rows' blocks ────
//
// A chunk's rows run in tiles of `tile` rows. A tile's keys are the blocks any of its rows
// lists, and every block from its first row's tail to its last row (the tails, and the blocks
// that complete inside the tile), ascending. They are gathered (widened to f32 from an FP16 or
// NVFP4 cache) into a compact K and V per KV head, then per tile and KV head: S = Q·Kᵀ over
// the tile's rows × the group's query heads (one GEMM), a softmax with each row masked to its
// own blocks, its tail and its position, and O = P·V (one GEMM). The keys and the softmax are
// what amqe_attention_rows computes under a block list; a row's work is bounded by its tile's
// union instead of the whole span before it.

constexpr int GR_UNION_THREADS = 1024;

struct RowsGeo
{
    int pos0, rows, tile, ratio, topK;
    int ubLd;    // blocks a tile's union may hold: every block up to the chunk's last row
    int visLd;   // words of a row's visibility bits over its tile's union
};

// One block per tile: its union, ascending, into ub[t], and the count into counts[t].
__global__ void __launch_bounds__(GR_UNION_THREADS) rows_union_kernel(const int* sel, RowsGeo g, int* ub, int* counts)
{
    pdl_enter();
    extern __shared__ unsigned bits[];
    __shared__ int scan[GR_UNION_THREADS];
    int t = blockIdx.x;
    int r0 = t * g.tile, r1 = min(g.rows, r0 + g.tile);
    int pLast = g.pos0 + r1 - 1;
    int lastBlock = pLast / g.ratio;
    int words = (lastBlock + 1 + 31) >> 5;
    for (int w = threadIdx.x; w < words; w += blockDim.x) bits[w] = 0u;
    __syncthreads();
    const int* s = sel + (long long)r0 * g.topK;
    for (int i = threadIdx.x; i < (r1 - r0) * g.topK; i += blockDim.x)
    {
        int b = s[i];
        if (b >= 0) atomicOr(&bits[b >> 5], 1u << (b & 31));
    }
    for (int b = (g.pos0 + r0 + 1) / g.ratio + (int)threadIdx.x; b <= lastBlock; b += blockDim.x)
        atomicOr(&bits[b >> 5], 1u << (b & 31));
    __syncthreads();
    // Each thread a run of words: its count, an inclusive scan over the threads, then its blocks in order.
    int per = (words + blockDim.x - 1) / blockDim.x;
    int w0 = threadIdx.x * per, w1 = min(words, w0 + per);
    int mine = 0;
    for (int w = w0; w < w1; w++) mine += __popc(bits[w]);
    scan[threadIdx.x] = mine;
    __syncthreads();
    for (int off = 1; off < (int)blockDim.x; off <<= 1)
    {
        int v = (int)threadIdx.x >= off ? scan[threadIdx.x - off] : 0;
        __syncthreads();
        scan[threadIdx.x] += v;
        __syncthreads();
    }
    int at = scan[threadIdx.x] - mine;
    int* out = ub + (long long)t * g.ubLd;
    for (int w = w0; w < w1; w++)
    {
        unsigned v = bits[w];
        for (int k = 0; v != 0u && k < 32; k++, v >>= 1)
            if (v & 1u) out[at++] = (w << 5) + k;
    }
    if (threadIdx.x == blockDim.x - 1) counts[t] = scan[threadIdx.x];
}

// The first index in u[0..n) whose block is at least b.
__device__ __forceinline__ int gr_lower_bound(const int* u, int n, int b)
{
    int lo = 0, hi = n;
    while (lo < hi)
    {
        int mid = (lo + hi) >> 1;
        if (u[mid] < b) lo = mid + 1; else hi = mid;
    }
    return lo;
}

// x: a tile's rows; y: tiles. A row's bit u is set when its tile's union block u is one the row
// lists or lies in its tail (the softmax also masks keys past the row's position).
__global__ void rows_visible_kernel(const int* sel, RowsGeo g, const int* ub, const int* counts, unsigned* vis)
{
    pdl_enter();
    int t = blockIdx.y, rl = blockIdx.x, r = t * g.tile + rl;
    unsigned* bits = vis + ((long long)t * g.tile + rl) * g.visLd;
    for (int w = threadIdx.x; w < g.visLd; w += blockDim.x) bits[w] = 0u;
    __syncthreads();
    if (r >= g.rows) return;
    int n = counts[t];
    const int* u = ub + (long long)t * g.ubLd;
    int nb = (g.pos0 + r + 1) / g.ratio;
    const int* s = sel + (long long)r * g.topK;
    for (int j = threadIdx.x; j < g.topK; j += blockDim.x)
    {
        int b = s[j];
        if (b < 0) continue;
        int at = gr_lower_bound(u, n, b);
        atomicOr(&bits[at >> 5], 1u << (at & 31));
    }
    for (int at = gr_lower_bound(u, n, nb) + (int)threadIdx.x; at < n; at += blockDim.x)
        atomicOr(&bits[at >> 5], 1u << (at & 31));
}

struct RowsGatherArgs
{
    const float* k; const float* v; int exact, hkv, d;
    const int* ub; const int* counts; RowsGeo g;
    int t0, umax;            // the group's first tile, and keys a tile's K and V hold
    float* kg; float* vg;    // [tiles of the group, hkv, umax, d]
};

// x: a key of the tile's union (padding and keys past its last row are zeros); y: the group's tiles.
template <bool FP4>
__global__ void rows_gather_kernel(RowsGatherArgs a)
{
    pdl_enter();
    int j = blockIdx.x, tl = blockIdx.y, t = a.t0 + tl;
    int ratio = a.g.ratio;
    int r1 = min(a.g.rows, (t + 1) * a.g.tile);
    long long pLast = (long long)a.g.pos0 + r1 - 1;
    long long key = -1;
    if (j < a.counts[t] * ratio)
    {
        long long k2 = (long long)a.ub[(long long)t * a.g.ubLd + j / ratio] * ratio + j % ratio;
        if (k2 <= pLast) key = k2;
    }
    int kvDim = a.hkv * a.d;
    for (int c = threadIdx.x; c < kvDim; c += blockDim.x)
    {
        int kh = c / a.d, cc = c - kh * a.d;
        long long o = (((long long)tl * a.hkv + kh) * a.umax + j) * a.d + cc;
        float kv = 0.f, vv = 0.f;
        if (key >= 0)
        {
            kv = sx_kv_at<FP4>(a.k, key, c, kvDim, a.d, a.exact);
            vv = sx_kv_at<FP4>(a.v, key, c, kvDim, a.d, a.exact);
        }
        a.kg[o] = kv;
        a.vg[o] = vv;
    }
}

// x: (row of the tile, query head); y: the group's tiles. qc[tile, kvHead, row·g + head in group, d];
// rows past the chunk are zeros.
__global__ void rows_q_gather_kernel(const float* q, float* qc, RowsGeo g, int t0, int hq, int hkv, int d)
{
    pdl_enter();
    int x = blockIdx.x, tl = blockIdx.y;
    int rl = x / hq, h = x - rl * hq, grp = hq / hkv;
    int kh = h / grp, hh = h - kh * grp;
    int r = (t0 + tl) * g.tile + rl;
    float* dst = qc + ((((long long)tl * hkv + kh) * g.tile + rl) * grp + hh) * d;
    const float* src = q + ((long long)r * hq + h) * d;
    for (int c = threadIdx.x; c < d; c += blockDim.x) dst[c] = r < g.rows ? src[c] : 0.f;
}

// x: (row of the tile, head in group); y: (tile of the group, KV head). The scores row masked
// (union padding, keys past the row's position, blocks it does not see), scaled, softcapped
// and softmaxed in place, as attn_softmax_rows_kernel does over the whole span.
__global__ void rows_softmax_kernel(float* s, RowsGeo g, const int* ub, const int* counts, const unsigned* vis,
    int t0, int hkv, int grp, int umax, float scale, float softcap)
{
    pdl_enter();
    __shared__ float red[32];
    int c = blockIdx.x, y = blockIdx.y;
    int tl = y / hkv, t = t0 + tl;
    int rl = c / grp, r = t * g.tile + rl;
    float* row = s + ((long long)y * g.tile * grp + c) * umax;
    if (r >= g.rows)
    {
        for (int j = threadIdx.x; j < umax; j += blockDim.x) row[j] = 0.f;
        return;
    }
    int ratio = g.ratio;
    int qPos = g.pos0 + r;
    int nk = counts[t] * ratio;
    const int* u = ub + (long long)t * g.ubLd;
    const unsigned* bits = vis + ((long long)t * g.tile + rl) * g.visLd;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < umax; j += blockDim.x)
    {
        bool masked = j >= nk;
        if (!masked)
        {
            int ui = j / ratio;
            long long key = (long long)u[ui] * ratio + (j - ui * ratio);
            masked = key > qPos || !((bits[ui >> 5] >> (ui & 31)) & 1u);
        }
        float v = masked ? -INFINITY : sx_softcapped(row[j] * scale, softcap);
        row[j] = v;
        m = fmaxf(m, v);
    }
    m = block_max(m, red);
    float sum = 0.f;
    for (int j = threadIdx.x; j < umax; j += blockDim.x)
    {
        float v = row[j];
        float ev = v == -INFINITY ? 0.f : __expf(v - m);
        row[j] = ev;
        sum += ev;
    }
    float inv = 1.f / block_sum(sum, red);
    for (int j = threadIdx.x; j < umax; j += blockDim.x) row[j] *= inv;
}

// x: (row of the tile, query head); y: the group's tiles. The context back to [rows, hq, d], gated.
__global__ void rows_scatter_kernel(const float* oc, const float* gate, float* out, RowsGeo g, int t0, int hq, int hkv, int d)
{
    pdl_enter();
    int x = blockIdx.x, tl = blockIdx.y;
    int rl = x / hq, h = x - rl * hq, grp = hq / hkv;
    int kh = h / grp, hh = h - kh * grp;
    int r = (t0 + tl) * g.tile + rl;
    if (r >= g.rows) return;
    const float* src = oc + ((((long long)tl * hkv + kh) * g.tile + rl) * grp + hh) * d;
    long long o = ((long long)r * hq + h) * d;
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        float v = src[c];
        if (gate) v *= sigmoidf_(gate[o + c]);
        out[o + c] = v;
    }
}

static long long gr_align(long long n) { return (n + 63) & ~63LL; }

/// Prompt attention of one sequence's chunk under block lists (sel [rows x topK] as
/// amqe_index_select writes it), rows at pos0.., each tile of `tile` rows over the union of
/// its rows' blocks (see above). scratch holds scratchFloats floats: the unions, then per
/// tile of a group 2·hkv·U·d (K, V) + tile·hq·d (Q, then the context) + tile·hq·U (scores),
/// U the most keys a tile's union holds. Waits for the device once (the unions' sizes set the
/// GEMMs'). Returns -200 when the scratch cannot hold one tile, or a row would see the rows
/// after it (amqe_set_reach): the caller then takes another path.
AMQE_EXPORT int amqe_block_rows_attention(Engine* e, const float* q, const float* kCache, const float* vCache,
    const float* gate, float* out, int pos0, int rows, int hq, int hkv, int d, float scale, float softcap, int exact,
    const int* sel, int topK, int ratio, int tile, float* scratch, long long scratchFloats)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || hkv < 1 || hq % hkv != 0 || d < 1 || topK < 1 || ratio < 1 || tile < 1) return -100;
    if (e->reach) return -200;
    int grp = hq / hkv;
    int tiles = (rows + tile - 1) / tile;
    RowsGeo g{ pos0, rows, tile, ratio, topK, 0, 0 };
    g.ubLd = (pos0 + rows - 1) / ratio + 1;
    size_t unionSmem = (size_t)((g.ubLd + 31) >> 5) * 4;
    if (unionSmem > 48 * 1024) return -200;
    // The fixed part: counts and unions; the rows' bits follow once the unions' sizes are known.
    long long fixedFloats = gr_align(tiles) + gr_align((long long)tiles * g.ubLd);
    if (fixedFloats > scratchFloats) return -200;
    int* counts = reinterpret_cast<int*>(scratch);
    int* ub = counts + gr_align(tiles);
    launch(rows_union_kernel, dim3(tiles), GR_UNION_THREADS, unionSmem, e->stream, sel, g, ub, counts);
    int rc = ok(cudaGetLastError());
    if (rc != 0) return rc;
    static thread_local int* host = nullptr;
    static thread_local int hostCap = 0;
    if (tiles > hostCap)
    {
        if (host) cudaFreeHost(host);
        host = nullptr;
        hostCap = 0;
        if (cudaMallocHost(&host, (size_t)tiles * sizeof(int)) != cudaSuccess) return -2;
        hostCap = tiles;
    }
    cudaMemcpyAsync(host, counts, (size_t)tiles * sizeof(int), cudaMemcpyDeviceToHost, e->stream);
    rc = ok(cudaStreamSynchronize(e->stream));
    if (rc != 0) return rc;
    int most = 0;
    long long all = 0;
    for (int t = 0; t < tiles; t++)
    {
        most = host[t] > most ? host[t] : most;
        all += host[t];
    }
    static int stats = -1;
    if (stats < 0) stats = getenv("AMQE_BLOCK_ROWS_STATS") != nullptr ? 1 : 0;
    if (stats)
        fprintf(stderr, "block rows: at %d, %d rows, %d tiles of %d: union %d blocks at most, %.0f on average (%d complete before the chunk)\n",
            pos0, rows, tiles, tile, most, (double)all / tiles, pos0 / ratio);
    int umax = (int)gr_align((long long)most * ratio);   // keys a tile's K and V hold, a multiple of 64
    g.visLd = (most + 31) >> 5;
    long long visFloats = gr_align((long long)tiles * tile * g.visLd);
    unsigned* vis = reinterpret_cast<unsigned*>(ub + gr_align((long long)tiles * g.ubLd));
    float* work = reinterpret_cast<float*>(vis) + visFloats;
    long long left = scratchFloats - fixedFloats - visFloats;
    long long qFloats = gr_align((long long)hkv * tile * grp * d);           // Q, then the context
    long long kvFloats = gr_align((long long)hkv * umax * d);                // K, and V
    long long sFloats = gr_align((long long)hkv * tile * grp * umax);        // the scores
    long long perTile = qFloats + 2 * kvFloats + sFloats;
    long long fit = left > 0 ? left / perTile : 0;
    int group = (int)(fit < tiles ? fit : tiles);
    if (group < 1) return -200;
    launch(rows_visible_kernel, dim3(tile, tiles), 128, 0, e->stream, sel, g, (const int*)ub, (const int*)counts, vis);
    float* qc = work;
    float* kg = qc + group * qFloats;
    float* vg = kg + group * kvFloats;
    float* sc = vg + group * kvFloats;
    cublasComputeType_t ct = e->prefillF32 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_FAST_TF32;
    const float one = 1.f, zero = 0.f;
    int gatherThreads = hkv * d >= 256 ? 256 : 128;
    int qThreads = d >= 128 ? 128 : 64;
    int qRows = tile * grp;
    for (int t0 = 0; t0 < tiles; t0 += group)
    {
        int nt = tiles - t0 < group ? tiles - t0 : group;
        RowsGatherArgs ga{ kCache, vCache, exact, hkv, d, ub, counts, g, t0, umax, kg, vg };
        if (e->kvFp4)
            launch(rows_gather_kernel<true>, dim3(umax, nt), gatherThreads, 0, e->stream, ga);
        else
            launch(rows_gather_kernel<false>, dim3(umax, nt), gatherThreads, 0, e->stream, ga);
        launch(rows_q_gather_kernel, dim3(tile * hq, nt), qThreads, 0, e->stream, q, qc, g, t0, hq, hkv, d);
        int batch = nt * hkv;
        // Column-major S[umax x qRows] = Kᵀ · Q per (tile, KV head): row-major scores [qRows][umax].
        auto st = cublasGemmStridedBatchedEx(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, umax, qRows, d,
            &one, kg, CUDA_R_32F, d, (long long)umax * d, qc, CUDA_R_32F, d, (long long)qRows * d,
            &zero, sc, CUDA_R_32F, umax, (long long)qRows * umax, batch, ct, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
        launch(rows_softmax_kernel, dim3(qRows, batch), 256, 0, e->stream, sc, g, (const int*)ub, (const int*)counts,
            (const unsigned*)vis, t0, hkv, grp, umax, scale, softcap);
        // O[d x qRows] = V · P, over Q's place.
        st = cublasGemmStridedBatchedEx(e->blas, CUBLAS_OP_N, CUBLAS_OP_N, d, qRows, umax,
            &one, vg, CUDA_R_32F, d, (long long)umax * d, sc, CUDA_R_32F, umax, (long long)qRows * umax,
            &zero, qc, CUDA_R_32F, d, (long long)qRows * d, batch, ct, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
        launch(rows_scatter_kernel, dim3(tile * hq, nt), qThreads, 0, e->stream, (const float*)qc, gate, out, g, t0, hq, hkv, d);
    }
    return ok(cudaGetLastError());
}

// ── prompt chunks: 16-row tiles over their blocks, on the tensor cores ─────
//
// Neighbouring rows list mostly the same blocks, and the KV head's query heads share its keys,
// so a block takes 16 rows by one KV head: each warp one query head (the mma's own 16 rows),
// all of them over the same staged keys. The tile's keys are the union of its rows' blocks
// (rows_union_kernel), TA_KT at a time, each read and decoded once for the 16 rows of up to
// eight heads: K and V as FP16 in shared memory, S = Q·Kᵀ in registers, the rows' own blocks
// and positions masked (rows_visible_kernel's bits), an online softmax, then O += P·V from the
// same registers. The next stage's cache rows load into registers while a stage is computed.
// 16 rows' union is about three times one row's list, so the reads fall some five times against
// rows_listed_kernel's, and three times the products run on far faster units.

#if !defined(AMQL_HIP)

constexpr int TA_ROWS = 16;
constexpr int TA_KT = 32;          // keys a stage
constexpr int TA_THREADS = 256;    // a warp a query head

struct TiledArgs
{
    const float* q; const float* k; const float* v; const float* gate; float* out;
    int hq, hkv, exact;
    float scale, softcap;
    RowsGeo g; const int* ub; const int* counts; const unsigned* vis;
};

// 32 values of a cache row, as stored: an NVFP4 row's codes and its two block scales.
struct TaRaw { uint4 code; unsigned int sc; float hs; long long key; };

template <int D, bool FP4>
__device__ __forceinline__ void ta_fetch(TaRaw& w, const float* cache, long long key, int kvh, int c, int hkv, int exact)
{
    w.key = key;
    if constexpr (FP4)
    {
        const int kvDim = hkv * D;
        if (key >= sx_ex_rows(exact))
        {
            const unsigned char* row = reinterpret_cast<const unsigned char*>(cache) + sx_row_at(key, exact, kvDim, hkv);
            const int col = kvh * D + c;
            w.code = *reinterpret_cast<const uint4*>(row + (col >> 1));
            w.sc = *reinterpret_cast<const unsigned short*>(row + kvDim / 2 + (col >> 4));
            w.hs = reinterpret_cast<const float*>(row + sx_head_off(kvDim))[kvh];
        }
    }
}

// Those values to FP16 at dst (zeros where the key is none).
template <int D, bool FP4>
__device__ __forceinline__ void ta_store(const TaRaw& w, __half* dst, const __half* e2m1, const float* cache, int kvh, int c, int hkv, int exact)
{
    unsigned int* o = reinterpret_cast<unsigned int*>(dst);
    if (w.key < 0)
    {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dst + 16) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dst + 24) = make_uint4(0, 0, 0, 0);
        return;
    }
    if (FP4 && w.key >= sx_ex_rows(exact))
    {
        const float s0 = e4m3_value((unsigned char)(w.sc & 255u)) * w.hs, s1 = e4m3_value((unsigned char)(w.sc >> 8)) * w.hs;
        auto value = [&](unsigned int c4) { return *reinterpret_cast<const float*>(e2m1 + c4 * (D + 8)); };
        const unsigned int code[4] = { w.code.x, w.code.y, w.code.z, w.code.w };
        #pragma unroll
        for (int p = 0; p < 4; p++)
        {
            const float s = p < 2 ? s0 : s1;
            #pragma unroll
            for (int i = 0; i < 4; i++)
                o[p * 4 + i] = half2_bits(value((code[p] >> (8 * i)) & 15u) * s, value((code[p] >> (8 * i + 4)) & 15u) * s);
        }
        return;
    }
    for (int i = 0; i < 32; i += 8)
    {
        float x[8];
        lr_load8<FP4>(cache, w.key, kvh * D + c + i, hkv * D, D, exact, x);
        #pragma unroll
        for (int j = 0; j < 4; j++) o[i / 2 + j] = half2_bits(x[2 * j], x[2 * j + 1]);
    }
}

template <int D, bool FP4>
__global__ void __launch_bounds__(TA_THREADS) rows_tiled_kernel(TiledArgs a)
{
    pdl_enter();
    constexpr int LD = D + 8;
    constexpr int NT = D / 8, ST = TA_KT / 8;
    constexpr int CK = D / 32;                                          // 32-value pieces of a head's row
    constexpr int ITEMS = (2 * TA_KT * CK + TA_THREADS - 1) / TA_THREADS;   // a thread's pieces a stage
    constexpr float LOG2E = 1.4426950408889634f;
    extern __shared__ __align__(16) unsigned char ta_smem[];
    __half* sK = reinterpret_cast<__half*>(ta_smem);
    __half* sV = sK + TA_KT * LD;
    __half* sQ = sV + TA_KT * LD;                                       // [head][16][LD]
    // The two small tables sit in the rows' padding: with 256-wide heads the operands take all a block may have.
    auto key_at = [&](int slot) -> int& { return *reinterpret_cast<int*>(sK + slot * LD + D); };
    const __half* e2m1 = sQ + D;                                        // value c at row c's padding
    const int kvh = blockIdx.x, tl = blockIdx.y, grp = a.hq / a.hkv, ratio = a.g.ratio;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int r0 = tl * TA_ROWS, h = kvh * grp + warp;
    const long long pLast = (long long)a.g.pos0 + min(a.g.rows, r0 + TA_ROWS) - 1;
    const int nu = a.counts[tl], nk = nu * ratio;
    const int* u = a.ub + (long long)tl * a.g.ubLd;
    if (threadIdx.x < 16) *reinterpret_cast<float*>(sQ + threadIdx.x * LD + D) = sx_e2m1(threadIdx.x);
    for (int i = threadIdx.x; i < grp * TA_ROWS * D / 2; i += blockDim.x)
    {
        const int c = (i % (D / 2)) * 2, at = i / (D / 2), r = at % TA_ROWS, hh = at / TA_ROWS;
        float2 v = make_float2(0.f, 0.f);
        if (r0 + r < a.g.rows) v = *reinterpret_cast<const float2*>(a.q + ((long long)(r0 + r) * a.hq + kvh * grp + hh) * D + c);
        *reinterpret_cast<unsigned int*>(sQ + at * LD + c) = half2_bits(v.x * a.scale, v.y * a.scale);
    }
    __syncthreads();   // the first stage decodes through the table
    auto block_at = [&](int slot) { return slot < nk ? __ldg(u + slot / ratio) : -1; };
    auto key_of = [&](int block, int slot) {
        const long long key = block < 0 ? -1 : (long long)block * ratio + slot % ratio;
        return key <= pLast ? key : -1;
    };
    // Piece m of this thread: index i of [K then V][key][piece].
    TaRaw next[ITEMS];
    int ahead[ITEMS];                                                   // the blocks of the stage after next
    #pragma unroll
    for (int m = 0; m < ITEMS; m++)
    {
        const int i = threadIdx.x + m * TA_THREADS, slot = (i / CK) % TA_KT;
        next[m].key = -1;
        ahead[m] = -1;
        if (i >= 2 * TA_KT * CK) continue;
        const long long key = key_of(block_at(slot), slot);
        if (key >= 0) ta_fetch<D, FP4>(next[m], i < TA_KT * CK ? a.k : a.v, key, kvh, (i % CK) * 32, a.hkv, a.exact);
        ahead[m] = block_at(slot + TA_KT);
    }
    float o[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float mLo = -INFINITY, mHi = -INFINITY, lLo = 0.f, lHi = 0.f;
    const long long qLo = (long long)a.g.pos0 + r0 + g, qHi = qLo + 8;
    const unsigned* visLo = a.vis + ((long long)tl * TA_ROWS + g) * a.g.visLd;
    const unsigned* visHi = visLo + 8LL * a.g.visLd;

    for (int k0 = 0; k0 < nk; k0 += TA_KT)
    {
        // This stage's rows are here (or on their way); start the next stage's.
        #pragma unroll
        for (int m = 0; m < ITEMS; m++)
        {
            const int i = threadIdx.x + m * TA_THREADS, slot = (i / CK) % TA_KT, c = (i % CK) * 32;
            if (i >= 2 * TA_KT * CK) continue;
            const bool isK = i < TA_KT * CK;
            const TaRaw now = next[m];
            next[m].key = -1;
            const long long key = key_of(ahead[m], slot);
            if (key >= 0) ta_fetch<D, FP4>(next[m], isK ? a.k : a.v, key, kvh, c, a.hkv, a.exact);
            ahead[m] = block_at(k0 + 2 * TA_KT + slot);
            ta_store<D, FP4>(now, (isK ? sK : sV) + slot * LD + c, e2m1, isK ? a.k : a.v, kvh, c, a.hkv, a.exact);
            if (isK && c == 0) key_at(slot) = (int)now.key;
        }
        __syncthreads();
        if (warp < grp)
        {
            float s[ST][4];
            #pragma unroll
            for (int n = 0; n < ST; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
            const __half* qa = sQ + (warp * TA_ROWS + g) * LD + 2 * t;
            auto pair = [](const __half* p) { return *reinterpret_cast<const unsigned int*>(p); };
            #pragma unroll
            for (int c = 0; c < D; c += 16)
            {
                unsigned int f[4] = { pair(qa + c), pair(qa + 8 * LD + c), pair(qa + c + 8), pair(qa + 8 * LD + c + 8) };
                #pragma unroll
                for (int n = 0; n < ST; n++)
                {
                    const __half* kb = sK + (n * 8 + g) * LD + c + 2 * t;
                    mma16816(s[n], f, pair(kb), pair(kb + 8));
                }
            }
            // The stage's blocks lie in one word of a row's bits: ratio divides the stage.
            const int u0 = k0 / ratio;
            const unsigned bLo = visLo[u0 >> 5] >> (u0 & 31), bHi = visHi[u0 >> 5] >> (u0 & 31);
            float tLo = -INFINITY, tHi = -INFINITY;
            #pragma unroll
            for (int n = 0; n < ST; n++)
            {
                #pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    const int slot = n * 8 + 2 * t + (e & 1), key = key_at(slot);
                    const bool seen = key >= 0 && key <= (e < 2 ? qLo : qHi) && (((e < 2 ? bLo : bHi) >> (slot / ratio)) & 1u);
                    const float v = seen ? sx_softcapped(s[n][e], a.softcap) * LOG2E : -INFINITY;
                    s[n][e] = v;
                    if (e < 2) tLo = fmaxf(tLo, v); else tHi = fmaxf(tHi, v);
                }
            }
            tLo = fmaxf(tLo, __shfl_xor_sync(0xffffffffu, tLo, 1));
            tLo = fmaxf(tLo, __shfl_xor_sync(0xffffffffu, tLo, 2));
            tHi = fmaxf(tHi, __shfl_xor_sync(0xffffffffu, tHi, 1));
            tHi = fmaxf(tHi, __shfl_xor_sync(0xffffffffu, tHi, 2));
            const float nLo = fmaxf(mLo, tLo), nHi = fmaxf(mHi, tHi);
            const float uLo = nLo == -INFINITY ? 0.f : nLo, uHi = nHi == -INFINITY ? 0.f : nHi;
            const float cLo = exp2f(mLo - uLo), cHi = exp2f(mHi - uHi);
            mLo = nLo; mHi = nHi;
            float sumLo = 0.f, sumHi = 0.f;
            #pragma unroll
            for (int n = 0; n < ST; n++)
            {
                s[n][0] = exp2f(s[n][0] - uLo); s[n][1] = exp2f(s[n][1] - uLo);
                s[n][2] = exp2f(s[n][2] - uHi); s[n][3] = exp2f(s[n][3] - uHi);
                sumLo += s[n][0] + s[n][1];
                sumHi += s[n][2] + s[n][3];
            }
            lLo = lLo * cLo + sumLo;
            lHi = lHi * cHi + sumHi;
            #pragma unroll
            for (int n = 0; n < NT; n++) { o[n][0] *= cLo; o[n][1] *= cLo; o[n][2] *= cHi; o[n][3] *= cHi; }
            // O += P·V: P's accumulator layout is the A fragment's, 16 keys at a time.
            #pragma unroll
            for (int kk = 0; kk < TA_KT / 16; kk++)
            {
                unsigned int f[4] = { half2_bits(s[2 * kk][0], s[2 * kk][1]), half2_bits(s[2 * kk][2], s[2 * kk][3]),
                                      half2_bits(s[2 * kk + 1][0], s[2 * kk + 1][1]), half2_bits(s[2 * kk + 1][2], s[2 * kk + 1][3]) };
                #pragma unroll
                for (int np = 0; np < NT / 2; np++)
                {
                    unsigned int b[4];
                    const __half* p = sV + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LD + np * 16 + (lane >> 4) * 8;
                    const unsigned at = (unsigned)__cvta_generic_to_shared(p);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(at));
                    mma16816(o[2 * np], f, b[0], b[1]);
                    mma16816(o[2 * np + 1], f, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }
    if (warp >= grp) return;
    lLo += __shfl_xor_sync(0xffffffffu, lLo, 1);
    lLo += __shfl_xor_sync(0xffffffffu, lLo, 2);
    lHi += __shfl_xor_sync(0xffffffffu, lHi, 1);
    lHi += __shfl_xor_sync(0xffffffffu, lHi, 2);
    const float iLo = lLo > 0.f ? 1.f / lLo : 0.f, iHi = lHi > 0.f ? 1.f / lHi : 0.f;
    #pragma unroll
    for (int n = 0; n < NT; n++)
    {
        const int c = n * 8 + 2 * t;
        #pragma unroll
        for (int half = 0; half < 2; half++)
        {
            const int r = r0 + g + 8 * half;
            if (r >= a.g.rows) continue;
            const long long at = ((long long)r * a.hq + h) * D + c;
            const float inv = half ? iHi : iLo;
            float2 v = make_float2(o[n][2 * half] * inv, o[n][2 * half + 1] * inv);
            if (a.gate) { v.x *= sigmoidf_(a.gate[at]); v.y *= sigmoidf_(a.gate[at + 1]); }
            *reinterpret_cast<float2*>(a.out + at) = v;
        }
    }
}

template <int D>
static int launch_rows_tiled(Engine* e, const TiledArgs& a, int tiles)
{
    const size_t smem = (size_t)(2 * TA_KT + a.hq / a.hkv * TA_ROWS) * (D + 8) * sizeof(__half);
    static int fits[2] = { -1, -1 };
    int& ok2 = fits[e->kvFp4 ? 1 : 0];
    if (ok2 < 0)
    {
        const int most = (int)((size_t)(2 * TA_KT + LR_GMAX * TA_ROWS) * (D + 8) * sizeof(__half));
        auto st = e->kvFp4 ? cudaFuncSetAttribute(rows_tiled_kernel<D, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, most)
                           : cudaFuncSetAttribute(rows_tiled_kernel<D, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, most);
        ok2 = st == cudaSuccess ? 1 : 0;
        cudaGetLastError();
    }
    if (!ok2) return -200;
    if (e->kvFp4) launch(rows_tiled_kernel<D, true>, dim3(a.hkv, tiles), TA_THREADS, smem, e->stream, a);
    else launch(rows_tiled_kernel<D, false>, dim3(a.hkv, tiles), TA_THREADS, smem, e->stream, a);
    return ok(cudaGetLastError());
}
#endif

/// Prompt attention of one sequence's chunk under block lists (as amqe_block_rows_listed), 16
/// rows a tile over the union of their blocks, on the tensor cores (see above). FP16 operands,
/// f32 sums. No wait on the device. -200: a geometry it does not take, or the exact prompt path
/// (amqe_set_prefill_f32) is on; the caller then takes another.
AMQE_EXPORT int amqe_block_rows_tiled(Engine* e, const float* q, const float* kCache, const float* vCache,
    const float* gate, float* out, int pos0, int rows, int hq, int hkv, int d, float scale, float softcap, int exact,
    const int* sel, int topK, int ratio)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || hkv < 1 || hq % hkv != 0 || d < 1 || topK < 1 || ratio < 1) return -100;
#if defined(AMQL_HIP)
    return -200;
#else
    if (e->reach || e->prefillF32 || hq / hkv > LR_GMAX || ratio > TA_KT || (ratio & (ratio - 1)) != 0) return -200;
    if ((d != 64 && d != 128 && d != 256) || (((uintptr_t)kCache | (uintptr_t)vCache) & 15) != 0) return -200;
    const int blocks = (pos0 + rows - 1) / ratio + 1;
    const size_t unionSmem = (size_t)((blocks + 31) >> 5) * 4;
    if (unionSmem > 46 * 1024) return -200;
    const int tiles = (rows + TA_ROWS - 1) / TA_ROWS;
    // A tile's union: every row's list, and the blocks from the first row's tail to the last row.
    const long long cap = (long long)TA_ROWS * topK + TA_ROWS / ratio + 2;
    RowsGeo g{ pos0, rows, TA_ROWS, ratio, topK, 0, 0 };
    g.ubLd = (int)(blocks < cap ? blocks : cap);
    g.visLd = (g.ubLd + 31) >> 5;
    const long long countsAt = 0, ubAt = gr_align(tiles), visAt = ubAt + gr_align((long long)tiles * g.ubLd);
    const size_t need = (size_t)(visAt + (long long)tiles * TA_ROWS * g.visLd);
    if (need > e->scoresElems)
    {
        if (e->scores) { cudaStreamSynchronize(e->stream); cudaFree(e->scores); }
        e->scores = nullptr;
        e->scoresElems = 0;
        amql_cache_yield(need * sizeof(float));
        if (cudaMalloc(&e->scores, need * sizeof(float)) != cudaSuccess) return -200;
        e->scoresElems = need;
    }
    int* counts = reinterpret_cast<int*>(e->scores) + countsAt;
    int* ub = reinterpret_cast<int*>(e->scores) + ubAt;
    unsigned* vis = reinterpret_cast<unsigned*>(e->scores) + visAt;
    launch(rows_union_kernel, dim3(tiles), GR_UNION_THREADS, unionSmem, e->stream, sel, g, ub, counts);
    launch(rows_visible_kernel, dim3(TA_ROWS, tiles), 256, 0, e->stream, sel, g, (const int*)ub, (const int*)counts, vis);
    TiledArgs a{ q, kCache, vCache, gate, out, hq, hkv, exact, scale, softcap, g, ub, counts, vis };
    switch (d)
    {
        case 64: return launch_rows_tiled<64>(e, a, tiles);
        case 128: return launch_rows_tiled<128>(e, a, tiles);
        default: return launch_rows_tiled<256>(e, a, tiles);
    }
#endif
}
