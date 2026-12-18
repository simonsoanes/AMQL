// amql_block_draft.cu — the pieces of a drafter that drafts a block of tokens in one pass
// from hidden states tapped out of the model: a depthwise two-tap convolution whose taps
// each row sets for itself, the best few of each row of logits, and one path through
// those candidates scored by a low-rank pair table.

#include "amql_engine.h"

// ── a two-tap convolution with per-row taps ────────────────────────────────
//
// out[t][c] (= or +=) (base[c] + dyn[t][c / group]) · x[t][c]
//                   + (base[C + c] + dyn[t][G + c / group]) · x[t − 1][c]
// where G = C / group, and the second term is absent on the first row of each block
// of `block` rows. dyn is [rows][ldDyn] (its first 2·G entries read); base is [2][C]
// (the current row's tap, then the previous row's). out must not be x.
__global__ void dyn_conv2_kernel(const float* __restrict__ x, int ldx, float* __restrict__ out, int ldo,
    int rows, int channels, const float* __restrict__ base, const float* __restrict__ dyn, int ldDyn,
    int group, int block, int accumulate)
{
    pdl_enter();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * channels) return;
    int t = (int)(i / channels), c = (int)(i % channels);
    int groups = channels / group;
    const float* d = dyn + (long long)t * ldDyn;
    float acc = (base[c] + d[c / group]) * x[(long long)t * ldx + c];
    if (t % block != 0)
        acc += (base[channels + c] + d[groups + c / group]) * x[(long long)(t - 1) * ldx + c];
    float* o = out + (long long)t * ldo + c;
    if (accumulate) *o += acc;
    else *o = acc;
}

AMQE_EXPORT int amqe_dyn_conv2(Engine* e, const float* x, int ldx, float* out, int ldo, int rows, int channels,
    const float* base, const float* dyn, int ldDyn, int group, int block, int accumulate)
{ AMQL_BIND_DEVICE();
    if (rows <= 0) return 0;
    if (group < 1 || channels % group != 0 || block < 1 || x == out) return -100;
    long long n = (long long)rows * channels;
    launch(dyn_conv2_kernel, (unsigned)((n + 255) / 256), 256, 0, e->stream,
        x, ldx, out, ldo, rows, channels, base, dyn, ldDyn, group, block, accumulate);
    return ok(cudaGetLastError());
}

// ── the best k of each row ─────────────────────────────────────────────────
//
// Two launches: each of SLICES blocks a row keeps the best k of its slice (k rounds of
// a block-wide argmax over the slice in shared memory), then one block a row the best k
// of those. Values descend; a tie goes to the lower index.

static constexpr int TOPK_SLICES = 64, TOPK_MAX = 16, TOPK_THREADS = 256;

__device__ __forceinline__ bool topk_better(float v, int i, float bv, int bi)
{
    return v > bv || (v == bv && i < bi);
}

// Block-wide best (value, index) of each thread's (v, i); every thread gets it.
__device__ __forceinline__ void topk_block_best(float& v, int& i, float* sv, int* si)
{
    for (int o = 16; o > 0; o >>= 1)
    {
        float ov = __shfl_xor_sync(0xffffffffu, v, o);
        int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (topk_better(ov, oi, v, i)) { v = ov; i = oi; }
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) { sv[warp] = v; si[warp] = i; }
    __syncthreads();
    if (warp == 0)
    {
        v = lane < warps ? sv[lane] : -INFINITY;
        i = lane < warps ? si[lane] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1)
        {
            float ov = __shfl_xor_sync(0xffffffffu, v, o);
            int oi = __shfl_xor_sync(0xffffffffu, i, o);
            if (topk_better(ov, oi, v, i)) { v = ov; i = oi; }
        }
        if (lane == 0) { sv[0] = v; si[0] = i; }
    }
    __syncthreads();
    v = sv[0];
    i = si[0];
}

// grid (rows, TOPK_SLICES): slice s of row r → part[(r · SLICES + s) · k ..]
__global__ void __launch_bounds__(TOPK_THREADS) topk_slice_kernel(const float* __restrict__ x, long long ldx, int n, int k,
    float* __restrict__ partV, int* __restrict__ partI)
{
    pdl_enter();
    extern __shared__ float slice[];
    __shared__ float sv[32];
    __shared__ int si[32];
    int r = blockIdx.x, s = blockIdx.y;
    int per = (n + TOPK_SLICES - 1) / TOPK_SLICES;
    int from = s * per, len = min(per, n - from);
    const float* row = x + (long long)r * ldx;
    for (int j = threadIdx.x; j < len; j += blockDim.x) slice[j] = row[from + j];
    __syncthreads();
    long long out = ((long long)r * TOPK_SLICES + s) * k;
    for (int round = 0; round < k; round++)
    {
        float v = -INFINITY;
        int at = 0x7fffffff;
        for (int j = threadIdx.x; j < len; j += blockDim.x)
            if (topk_better(slice[j], j, v, at)) { v = slice[j]; at = j; }
        topk_block_best(v, at, sv, si);
        if (threadIdx.x == 0)
        {
            bool found = at != 0x7fffffff && v > -INFINITY;
            partV[out + round] = found ? v : -INFINITY;
            partI[out + round] = found ? from + at : -1;
            if (found) slice[at] = -INFINITY;
        }
        __syncthreads();
    }
}

// one block a row, a thread a part entry: the best k of its SLICES · k entries (a token is
// in one slice only, so the entry a round takes is one thread's)
__global__ void __launch_bounds__(TOPK_SLICES * TOPK_MAX) topk_merge_kernel(const float* __restrict__ partV,
    const int* __restrict__ partI, int k, float* __restrict__ outV, int* __restrict__ outI, int ldo)
{
    pdl_enter();
    __shared__ float sv[32];
    __shared__ int si[32];
    int r = blockIdx.x, m = TOPK_SLICES * k, j = threadIdx.x;
    float mine = -INFINITY;
    int id = 0x7fffffff;
    if (j < m && partI[(long long)r * m + j] >= 0)
    {
        mine = partV[(long long)r * m + j];
        id = partI[(long long)r * m + j];
    }
    for (int round = 0; round < k; round++)
    {
        float v = mine;
        int at = id;
        topk_block_best(v, at, sv, si);
        if (at != 0x7fffffff && at == id) mine = -INFINITY, id = 0x7fffffff;
        if (threadIdx.x == 0)
        {
            bool found = at != 0x7fffffff;
            outV[(long long)r * ldo + round] = found ? v : -INFINITY;
            outI[(long long)r * ldo + round] = found ? at : -1;
        }
    }
}

/// Scratch floats amqe_row_topk needs for `rows` rows (values and indices).
AMQE_EXPORT long long amqe_row_topk_scratch(int rows, int k) { return 2LL * rows * TOPK_SLICES * k; }

/// The best k (≤ 16) of each of `rows` rows of n values (row r at x + r · ldx): values to
/// outV and indices to outI, row r at r · ldo, best first, a tie to the lower index.
AMQE_EXPORT int amqe_row_topk(Engine* e, const float* x, long long ldx, int rows, int n, int k,
    float* outV, int* outI, int ldo, float* scratch)
{ AMQL_BIND_DEVICE();
    if (rows <= 0) return 0;
    if (k < 1 || k > TOPK_MAX || n < 1 || ldo < k) return -100;
    int per = (n + TOPK_SLICES - 1) / TOPK_SLICES;
    size_t smem = (size_t)per * sizeof(float);
    if (smem > 48 * 1024)
    {
        if (cudaFuncSetAttribute(topk_slice_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return -100;
    }
    float* partV = scratch;
    int* partI = reinterpret_cast<int*>(scratch + (long long)rows * TOPK_SLICES * k);
    launch(topk_slice_kernel, dim3(rows, TOPK_SLICES), TOPK_THREADS, smem, e->stream, x, ldx, n, k, partV, partI);
    launch(topk_merge_kernel, rows, TOPK_SLICES * TOPK_MAX, 0, e->stream, (const float*)partV, (const int*)partI, k, outV, outI, ldo);
    return ok(cudaGetLastError());
}

// ── one path through the candidates ────────────────────────────────────────
//
// Row j offers candidates ids[j][0..k) with scores vals[j][..] (logits, or anything a
// row's constant shift leaves the choice of unchanged). Walking the rows in order, each
// candidate's score gains the pair term Σ_r pred[prev][r] · h[j][r] · succ[cand][r], prev
// being the token picked at the row before (the anchor before the first); the pick is the
// best (the lower candidate on a tie). Writes the picks to outIds and each pick's share of
// the softmax of its row's scores to outShares. pred and succ are BF16 [vocab][rank]; rank 0
// is no pair table (h, pred and succ unread), so each row's best candidate.
// One block: a warp a candidate.
__global__ void candidate_walk_kernel(const float* __restrict__ vals, const int* __restrict__ ids, int ld, int k,
    const float* __restrict__ h, int rank, const __nv_bfloat16* __restrict__ pred, const __nv_bfloat16* __restrict__ succ,
    const int* __restrict__ anchor, int rows, int* __restrict__ outIds, float* __restrict__ outShares)
{
    pdl_enter();
    __shared__ float score[TOPK_MAX];
    __shared__ int prevS;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    if (threadIdx.x == 0) prevS = *anchor;
    __syncthreads();
    for (int j = 0; j < rows; j++)
    {
        int prev = prevS;
        const float* hj = h + (long long)j * rank;
        for (int c = warp; c < k; c += warps)
        {
            int cand = ids[(long long)j * ld + c];
            float v = 0.f;
            if (cand >= 0 && prev >= 0 && rank > 0)
            {
                const __nv_bfloat16* pr = pred + (long long)prev * rank;
                const __nv_bfloat16* sr = succ + (long long)cand * rank;
                for (int i = lane; i < rank; i += 32)
                    v += __bfloat162float(pr[i]) * hj[i] * __bfloat162float(sr[i]);
                v = warp_sum(v);
            }
            if (lane == 0) score[c] = cand >= 0 ? vals[(long long)j * ld + c] + v : -INFINITY;
        }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            int best = -1;
            float top = -INFINITY;
            for (int c = 0; c < k; c++)
                if (score[c] > top || (best < 0 && score[c] > -INFINITY)) { top = score[c]; best = c; }
            float z = 0.f;
            if (best >= 0)
                for (int c = 0; c < k; c++)
                    if (score[c] > -INFINITY) z += expf(score[c] - top);
            int pick = best >= 0 ? ids[(long long)j * ld + best] : 0;
            outIds[j] = pick;
            outShares[j] = z > 0.f ? 1.f / z : 0.f;
            prevS = best >= 0 ? pick : -1;
        }
        __syncthreads();
    }
}

AMQE_EXPORT int amqe_candidate_walk(Engine* e, const float* vals, const int* ids, int ld, int k,
    const float* h, int rank, const void* pred, const void* succ, const int* anchor, int rows, int* outIds, float* outShares)
{ AMQL_BIND_DEVICE();
    if (rows <= 0) return 0;
    if (k < 1 || k > TOPK_MAX || rank < 0 || (rank > 0 && (!h || !pred || !succ))) return -100;
    launch(candidate_walk_kernel, 1, 32 * k, 0, e->stream, vals, ids, ld, k, h, rank,
        (const __nv_bfloat16*)pred, (const __nv_bfloat16*)succ, anchor, rows, outIds, outShares);
    return ok(cudaGetLastError());
}

// ── rows from one strided buffer to another ────────────────────────────────

/// `rows` rows of `width` bytes, from src (rows `spitch` bytes apart) to dst (`dpitch`
/// apart), device to device, in stream order (captured into a pass when issued inside one).
AMQE_EXPORT int amqe_copy_rows(Engine* e, void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, int rows)
{ AMQL_BIND_DEVICE();
    if (rows <= 0) return 0;
    return ok(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, (size_t)rows, cudaMemcpyDeviceToDevice, e->stream));
}
