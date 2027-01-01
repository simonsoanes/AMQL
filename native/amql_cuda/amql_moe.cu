// amql_moe.cu — routed experts for the device-resident engine (amql_engine.cu).

#include "amql_engine.h"
#include <mma.h>
#include <mutex>
#include <unordered_map>

// ── MXFP8 weights ──────────────────────────────────────────────────────────
//
// E4M3 elements, an E8M0 exponent per 32 (packed experts stored MXFP8).
// The tag picks the reader, as Fp4Nv and Fp4Mx do; a row is k bytes.


// The softcapped GLU (ExpertGateSoftcappedGlu): cap(g) . sigmoid(g) . cap(u), cap(v) = c . tanh(v / c).
__device__ __forceinline__ float softcapped_glu(float g, float u, float gateCap, float upCap)
{
    return tanhf(g / gateCap) * gateCap / (1.f + expf(-g)) * (tanhf(u / upCap) * upCap);
}

// ── timing marks ──────────────────────────────────────────────────────────
//
// An event after each device call of a captured step: the time between two is
// what the call took on the GPU. For profiling alone.

struct Marks { cudaEvent_t at[4096]; int n = 0, made = 0; };
static Marks* gMarks = nullptr;

AMQE_EXPORT int amqe_mark(Engine* e)
{ AMQL_BIND_DEVICE();
    if (!gMarks || gMarks->n >= 4096) return 0;
    if (gMarks->n == gMarks->made)
    {
        if (cudaEventCreate(&gMarks->at[gMarks->made]) != cudaSuccess) return -1;
        gMarks->made++;
    }
    return ok(cudaEventRecord(gMarks->at[gMarks->n++], e->stream));
}

AMQE_EXPORT int amqe_marks_begin(Engine* e)
{ AMQL_BIND_DEVICE();
    if (!gMarks) gMarks = new Marks();
    gMarks->n = 0;
    return 0;
}

/// milliseconds[k] = from mark k to the one before it (mark 0: 0). Returns how many.
AMQE_EXPORT int amqe_marks_end(Engine* e, float* milliseconds, int most)
{ AMQL_BIND_DEVICE();
    if (!gMarks) return 0;
    int n = gMarks->n < most ? gMarks->n : most;
    for (int k = 0; k < n; k++)
    {
        milliseconds[k] = 0.f;
        if (k > 0 && cudaEventElapsedTime(&milliseconds[k], gMarks->at[k - 1], gMarks->at[k]) != cudaSuccess) milliseconds[k] = 0.f;
    }
    return n;
}

// ── routed experts ─────────────────────────────────────────────────────────
//
// A layer's experts are stacked into one matrix a projection: expert e's rows
// are e·rowsPerExpert on. Each row routes to topK experts, a (row, slot) pair
// each. Pairs of one expert run together in groups of up to R, so a prompt
// reads an expert's weights once for R pairs rather than once a pair; a
// decode step's pairs mostly have experts of their own. A pair's output is the
// same sum in the same order whatever group it falls in, so a token's result
// does not depend on what ran beside it.

struct MoeRouteArgs
{
    const void* w; int experts; int hidden; int topK;
    const float* x; int ldx;
    float normEps;            // > 0: what the router reads is x RMS-normalised (no weight)
    const float* inScale;     // [hidden] times 1/sqrt(hidden), or null
    const float* expertScale; // [experts], or null
    int normaliseSelected;
    int* idx; float* wt;      // [rows x topK]
    // With an input norm for the experts, x normalised by it is written here too
    // (the sum of squares is taken once for both).
    const float* inNormW; float inNormOff; float inNormEps; float* normed;
    // A hint about which experts the text needs (docs/expert-hints.md), or null: [experts]
    // added to every row's scores before the picks. biasWeighs: the mixture's weights feel it
    // too; otherwise it only chooses, and the chosen are weighed by the router's own scores.
    const float* bias; int biasWeighs;
    // Above 0: a row keeps the fewest of its topK picks, highest first, whose probabilities are at
    // least this share of all topK's; the rest are index -1 with weight 0 (amqe_moe_experts_some).
    float cover;
};

// A row's topK experts and weights from its scores p[experts] (shared or scratch, published
// to the caller): softmax, then the picks. `lane` is the calling warp's lane: the
// one-block kernels pass threadIdx.x of warp 0, the tiled kernel a warp a row. One warp
// does it all and the block's other threads return (the caller's guard): a block-wide
// argmax a round (two barriers and a serial pass over the warps, topK times) cost more
// than the scores themselves (13 us against 5 on an RTX 5090).
// Max, exponentials and argmax are the same in any order, so the picks and, with the
// weights renormalised over the picks, the weights are the same bits as before; only the
// softmax's sum over every expert (the weights' scale without renormalising) is summed in
// another order.
__device__ __forceinline__ void moe_route_pick(const MoeRouteArgs& a, int r, float* p, int lane)
{
    const int E = a.experts;
    if (a.bias) for (int e = lane; e < E; e += 32) p[e] += a.bias[e];
    float m = -INFINITY;
    for (int e = lane; e < E; e += 32) m = fmaxf(m, p[e]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float sum = 0.f;
    for (int e = lane; e < E; e += 32) { const float v = __expf(p[e] - m); p[e] = v; sum += v; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    // Highest first, an earlier expert first among equals: topK rounds of warp argmax
    // over the probabilities, the chosen one masked each round (its value kept for the
    // weights). A lane reads and masks only its own experts (e % 32 == lane), and the
    // butterfly leaves every lane with the round's choice.
    float total = 0.f;
    for (int k = 0; k < a.topK; k++)
    {
        float best = -INFINITY;
        int bestE = E;
        for (int e = lane; e < E; e += 32)
        {
            const float v = p[e];
            if (v > best || (v == best && e < bestE)) { best = v; bestE = e; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oe = __shfl_xor_sync(0xffffffffu, bestE, o);
            if (ov > best || (ov == best && oe < bestE)) { best = ov; bestE = oe; }
        }
        if (bestE < E && lane == (bestE & 31)) p[bestE] = -INFINITY;
        if (a.bias && !a.biasWeighs) best *= __expf(-a.bias[bestE]);
        if (lane == 0)
        {
            a.idx[(long long)r * a.topK + k] = bestE;
            a.wt[(long long)r * a.topK + k] = best;   // its probability, scaled below
        }
        total += best;
    }
    if (lane == 0)
    {
        int keep = a.topK;
        if (a.cover > 0.f)
        {
            const float need = a.cover * total;
            float have = 0.f;
            for (int k = 0; k < a.topK; k++)
            {
                have += a.wt[(long long)r * a.topK + k];
                if (have >= need) { keep = k + 1; total = have; break; }
            }
        }
        const float scale = a.normaliseSelected ? (total > 0.f ? 1.f / total : 0.f) : 1.f / sum;
        for (int k = 0; k < a.topK; k++)
        {
            const long long at = (long long)r * a.topK + k;
            if (k >= keep) { a.idx[at] = -1; a.wt[at] = 0.f; continue; }
            a.wt[at] = a.wt[at] * scale * (a.expertScale ? a.expertScale[a.idx[at]] : 1.f);
        }
    }
}

template <typename WT>
__global__ void __launch_bounds__(1024) moe_route_kernel(MoeRouteArgs a)
{
    pdl_trigger();
    {
        // The router never changes: into L2 while the kernel before is finishing.
        const char* w = static_cast<const char*>(a.w);
        const long long bytes = (long long)a.experts * a.hidden * sizeof(WT);
        for (long long off = (long long)threadIdx.x * 128; blockIdx.x == 0 && off < bytes; off += 128LL * blockDim.x)
            AMQL_PREFETCH_L2(w + off);
    }
    pdl_wait();
    extern __shared__ float buf[];        // hidden + experts floats
    __shared__ float red[32];
    const int r = blockIdx.x, H = a.hidden, E = a.experts;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int WARPS = blockDim.x >> 5;
    constexpr int RW = 4;
    float* xs = buf;
    float* p = buf + H;
    const float* xr = a.x + (long long)r * a.ldx;
    float inv = 1.f;
    if (a.normEps > 0.f || a.inNormW)
    {
        float ss = 0.f;
        for (int c = threadIdx.x; c < H; c += blockDim.x) ss += xr[c] * xr[c];
        const float mean = block_sum(ss, red) / H;
        if (a.normEps > 0.f) inv = rsqrtf(mean + a.normEps);
        if (a.inNormW)
        {
            const float ninv = rsqrtf(mean + a.inNormEps);
            float* out = a.normed + (long long)r * H;
            for (int c = threadIdx.x; c < H; c += blockDim.x) out[c] = xr[c] * ninv * (a.inNormW[c] + a.inNormOff);
        }
    }
    const float root = a.inScale ? rsqrtf((float)H) : 1.f;
    for (int c = threadIdx.x; c < H; c += blockDim.x)
        xs[c] = xr[c] * inv * (a.inScale ? a.inScale[c] * root : 1.f);
    __syncthreads();
    const WT* W = static_cast<const WT*>(a.w);
    const int kv = H & ~7;
    for (int e0 = warp * RW; e0 < E; e0 += WARPS * RW)
    {
        float t[RW];
        #pragma unroll
        for (int q = 0; q < RW; q++) t[q] = 0.f;
        #pragma unroll 4
        for (int c = lane * 8; c < kv; c += 256)
        {
            float wv[RW][8];
            #pragma unroll
            for (int q = 0; q < RW; q++) load8(W, (long long)min(e0 + q, E - 1) * H + c, wv[q]);
            #pragma unroll
            for (int i = 0; i < 8; i++)
            {
                const float v = xs[c + i];
                #pragma unroll
                for (int q = 0; q < RW; q++) t[q] = fmaf(wv[q][i], v, t[q]);
            }
        }
        for (int c = kv + lane; c < H; c += 32)
            #pragma unroll
            for (int q = 0; q < RW; q++) t[q] = fmaf(load1(W, (long long)min(e0 + q, E - 1) * H + c), xs[c], t[q]);
        #pragma unroll
        for (int q = 0; q < RW; q++)
        {
            const float v = warp_sum(t[q]);
            if (lane == 0 && e0 + q < E) p[e0 + q] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) moe_route_pick(a, r, p, threadIdx.x);
}

// A step's few rows, split: one block a row leaves one SM streaming the whole router
// (256 experts x 2048 BF16 is 1 MB: ~29 us) while the rest of the device idles. Here a
// block takes a row and a run of `per` experts and writes their scores; the row's last
// block to finish (a ticket a row, put back to 0 by that block) makes the picks from them,
// with no second launch. Each score and each pick is the sum the one-block kernel forms,
// in the same order (the blocks have its thread count, which fixes the order of the
// norm's sum of squares; a score's order depends on the lane alone), so the routing and
// its weights are the same bits.
template <typename WT>
__global__ void __launch_bounds__(1024) moe_route_scores_kernel(MoeRouteArgs a, int per, int nb, float* scores, int* tickets)
{
    pdl_trigger();
    const int r = blockIdx.x / nb, H = a.hidden, E = a.experts;
    const int eFirst = (blockIdx.x % nb) * per, eEnd = min(E, eFirst + per);
    {
        const char* w = static_cast<const char*>(a.w) + (long long)eFirst * H * sizeof(WT);
        const long long bytes = (long long)(eEnd - eFirst) * H * sizeof(WT);
        for (long long off = (long long)threadIdx.x * 128; r == 0 && off < bytes; off += 128LL * blockDim.x)
            AMQL_PREFETCH_L2(w + off);
    }
    pdl_wait();
    extern __shared__ float xs[];         // hidden floats
    __shared__ float red[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int WARPS = blockDim.x >> 5;
    constexpr int RW = 4;
    const float* xr = a.x + (long long)r * a.ldx;
    float inv = 1.f;
    if (a.normEps > 0.f || a.inNormW)
    {
        float ss = 0.f;
        for (int c = threadIdx.x; c < H; c += blockDim.x) ss += xr[c] * xr[c];
        const float mean = block_sum(ss, red) / H;
        if (a.normEps > 0.f) inv = rsqrtf(mean + a.normEps);
        if (a.inNormW && eFirst == 0)
        {
            const float ninv = rsqrtf(mean + a.inNormEps);
            float* out = a.normed + (long long)r * H;
            for (int c = threadIdx.x; c < H; c += blockDim.x) out[c] = xr[c] * ninv * (a.inNormW[c] + a.inNormOff);
        }
    }
    const float root = a.inScale ? rsqrtf((float)H) : 1.f;
    for (int c = threadIdx.x; c < H; c += blockDim.x)
        xs[c] = xr[c] * inv * (a.inScale ? a.inScale[c] * root : 1.f);
    __syncthreads();
    const WT* W = static_cast<const WT*>(a.w);
    const int kv = H & ~7;
    float* out = scores + (long long)r * E;
    for (int e0 = eFirst + warp * RW; e0 < eEnd; e0 += WARPS * RW)
    {
        float t[RW];
        #pragma unroll
        for (int q = 0; q < RW; q++) t[q] = 0.f;
        #pragma unroll 4
        for (int c = lane * 8; c < kv; c += 256)
        {
            float wv[RW][8];
            #pragma unroll
            for (int q = 0; q < RW; q++) load8(W, (long long)min(e0 + q, eEnd - 1) * H + c, wv[q]);
            #pragma unroll
            for (int i = 0; i < 8; i++)
            {
                const float v = xs[c + i];
                #pragma unroll
                for (int q = 0; q < RW; q++) t[q] = fmaf(wv[q][i], v, t[q]);
            }
        }
        for (int c = kv + lane; c < H; c += 32)
            #pragma unroll
            for (int q = 0; q < RW; q++) t[q] = fmaf(load1(W, (long long)min(e0 + q, eEnd - 1) * H + c), xs[c], t[q]);
        #pragma unroll
        for (int q = 0; q < RW; q++)
        {
            const float v = warp_sum(t[q]);
            if (lane == 0 && e0 + q < eEnd) out[e0 + q] = v;
        }
    }
    // The row's last block makes its picks: every block's scores are written and fenced
    // before its ticket is taken, so the last sees them all.
    __shared__ int lastBlock;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) lastBlock = atomicAdd(&tickets[r], 1) == nb - 1;
    __syncthreads();
    if (!lastBlock) return;
    __threadfence();
    float* p = xs;                        // the launch gives max(hidden, experts) floats
    for (int e = threadIdx.x; e < E; e += blockDim.x) p[e] = __ldcg(out + e);
    if (threadIdx.x == 0) tickets[r] = 0;
    __syncthreads();
    if (threadIdx.x < 32) moe_route_pick(a, r, p, threadIdx.x);
}

// The split router's scores: [kRouteRows x kRouteExperts] floats an engine, then a ticket
// a row (ints, zeroed once: the row's last block puts its ticket back), made once and
// never moved (a captured step holds the address), freed with the engine.
static const int kRouteRows = 8, kRouteExperts = 4096;
static std::mutex gRouteMutex;
static std::unordered_map<Engine*, float*> gRouteScores;

// Null while the stream is being captured and nothing was made before: an allocation
// there invalidates the capture, so that pass routes with one block a row.
static float* route_scores(Engine* e)
{
    std::lock_guard<std::mutex> lock(gRouteMutex);
    auto it = gRouteScores.find(e);
    if (it != gRouteScores.end()) return it->second;
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(e->stream, &capturing) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    if (capturing != cudaStreamCaptureStatusNone) return nullptr;
    float* buf = nullptr;
    const size_t scoreBytes = (size_t)kRouteRows * kRouteExperts * sizeof(float);
    if (cudaMalloc(&buf, scoreBytes + kRouteRows * sizeof(int)) != cudaSuccess) { cudaGetLastError(); buf = nullptr; }
    else if (cudaMemset(reinterpret_cast<char*>(buf) + scoreBytes, 0, kRouteRows * sizeof(int)) != cudaSuccess)
    {
        cudaGetLastError();
        cudaFree(buf);
        buf = nullptr;
    }
    gRouteScores[e] = buf;
    return buf;
}

static void route_scores_free(Engine* e)
{
    std::lock_guard<std::mutex> lock(gRouteMutex);
    auto it = gRouteScores.find(e);
    if (it == gRouteScores.end()) return;
    if (it->second) cudaFree(it->second);
    gRouteScores.erase(it);
}

// Experts a block of the split router takes (AMQE_ROUTE_SPLIT; 0 keeps one block a row).
static int route_split()
{
    static int per = -1;
    if (per < 0) { const char* v = getenv("AMQE_ROUTE_SPLIT"); per = v ? atoi(v) : 16; if (per < 0) per = 0; }
    return per;
}

// ── the prompt rows' router, rows tiled with the weight read once a block ───
//
// One block a row re-reads the whole router (256 experts x 2048 BF16 is 1 MB) from L2 for
// every row: a 1,024-row chunk moves ~1 GB through L2 a routed layer, most of the ~200 us
// the call measures. Here a block takes kRouteRG rows and every warp an expert-quad, so
// the quad's weights stream from L2 into L1 once for all the block's rows. Each score
// keeps the one-block kernel's arithmetic exactly — the same lane-strided chunks of K,
// the same fma sequence a lane, the same tail loop, the same warp_sum butterfly — so the
// scores, the picks and the weights are the same bits, and the softmax's order-free max
// and argmax stay so too. The block's rows then make their picks from the scores in
// shared memory (the same moe_route_pick) with no second launch. It needs the router to
// read x as it lies (no input norm, scale or expert input norm to write); anything else
// keeps the one-block kernel. A cuBLAS SGEMM over the widened weight was tried first and
// measured 3x faster still, but its summation order flipped near-tie picks on the real
// model's clustered scores (+2% perplexity at 4,096 on Qwen4-35B); this kernel is the
// speed without that cost.

constexpr int kRouteRG = 8;      // rows a block routes together
constexpr int kRouteWarps = 8;   // warps a block, an expert-quad each
constexpr int kRouteKT = 256;    // values of K a warp stages in shared at a time

template <typename WT>
__global__ void __launch_bounds__(kRouteWarps * 32) moe_route_tiled_kernel(MoeRouteArgs a, int rows)
{
    pdl_trigger();
    {
        // The router never changes: into L2 while the kernel before is finishing.
        const char* wc = static_cast<const char*>(a.w);
        const long long bytes = (long long)a.experts * a.hidden * sizeof(WT);
        for (long long off = (long long)threadIdx.x * 128; blockIdx.x == 0 && off < bytes; off += 128LL * blockDim.x)
            AMQL_PREFETCH_L2(wc + off);
    }
    pdl_wait();
    // The block's scores, then each warp's staged tile (an expert-quad x kRouteKT weights, the
    // quad the warp owns this iteration), then the rows' staged x tile. W and x cross warps
    // within a tile (x is every warp's input), so a __syncthreads fences each tile; the picks
    // take the block-wide barrier at the end.
    extern __shared__ float routeSm[];         // kRouteRG x experts scores
    const int rows0 = blockIdx.x * kRouteRG;
    const int myRows = min(kRouteRG, rows - rows0);
    const int H = a.hidden, E = a.experts;
    WT* wtile = reinterpret_cast<WT*>(routeSm + (size_t)kRouteRG * E);
    float* xs = reinterpret_cast<float*>(wtile + (size_t)kRouteWarps * 4 * kRouteKT);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int RW = 4;
    const int quads = (E + RW - 1) / RW;
    const WT* W = static_cast<const WT*>(a.w);
    const int kv = H & ~7;
    const int tiles = (kv + kRouteKT - 1) / kRouteKT;
    for (int qi = warp; qi < quads; qi += kRouteWarps)
    {
        const int e0 = qi * RW;
        float t[kRouteRG][RW];
        #pragma unroll
        for (int r = 0; r < kRouteRG; r++)
        {
            #pragma unroll
            for (int q = 0; q < RW; q++) t[r][q] = 0.f;
        }
        for (int tile = 0; tile < tiles; tile++)
        {
            const int c0 = tile * kRouteKT;
            const int width = min(kRouteKT, kv - c0);       // 8-aligned: kv and kRouteKT are
            // Stage the quad's W tile, sixteen bytes a lane, and the rows' x tile, a float a
            // thread (shared: plain loads, no __ldg).
            const int per4 = 16 / (int)sizeof(WT);          // elements a 16-byte chunk
            const int chunks = width / per4;
            for (int ch = lane; ch < RW * chunks; ch += 32)
            {
                const int q = ch / chunks, c16 = (ch % chunks) * per4;
                *reinterpret_cast<uint4*>(wtile + ((size_t)warp * RW + q) * kRouteKT + c16) =
                    *reinterpret_cast<const uint4*>(W + (long long)min(e0 + q, E - 1) * H + c0 + c16);
            }
            for (int idx = threadIdx.x; idx < myRows * width; idx += blockDim.x)
            {
                const int r = idx / width, cc = idx % width;
                xs[r * kRouteKT + cc] = a.x[(long long)(rows0 + r) * a.ldx + c0 + cc];
            }
            __syncthreads();
            // One chunk of K a lane a tile (kRouteKT = 256): the one-block kernel's sequence.
            const int c = lane * 8;
            if (c < width)
            {
                float wv[RW][8];
                #pragma unroll
                for (int q = 0; q < RW; q++)
                {
                    const WT* wq = wtile + ((size_t)warp * RW + q) * kRouteKT + c;
                    if constexpr (sizeof(WT) == 2)
                    {
                        const uint4 v = *reinterpret_cast<const uint4*>(wq);
                        wv[q][0] = bf16_lo(v.x); wv[q][1] = bf16_hi(v.x);
                        wv[q][2] = bf16_lo(v.y); wv[q][3] = bf16_hi(v.y);
                        wv[q][4] = bf16_lo(v.z); wv[q][5] = bf16_hi(v.z);
                        wv[q][6] = bf16_lo(v.w); wv[q][7] = bf16_hi(v.w);
                    }
                    else
                    {
                        const float4 a4 = *reinterpret_cast<const float4*>(wq);
                        const float4 b4 = *reinterpret_cast<const float4*>(wq + 4);
                        wv[q][0] = a4.x; wv[q][1] = a4.y; wv[q][2] = a4.z; wv[q][3] = a4.w;
                        wv[q][4] = b4.x; wv[q][5] = b4.y; wv[q][6] = b4.z; wv[q][7] = b4.w;
                    }
                }
                for (int r = 0; r < myRows; r++)
                {
                    #pragma unroll
                    for (int i = 0; i < 8; i++)
                    {
                        const float v = xs[r * kRouteKT + c + i];
                        #pragma unroll
                        for (int q = 0; q < RW; q++) t[r][q] = fmaf(wv[q][i], v, t[r][q]);
                    }
                }
            }
            __syncthreads();
        }
        for (int r = 0; r < myRows; r++)
        {
            const float* xr = a.x + (long long)(rows0 + r) * a.ldx;
            for (int c = kv + lane; c < H; c += 32)
                #pragma unroll
                for (int q = 0; q < RW; q++) t[r][q] = fmaf(load1(W, (long long)min(e0 + q, E - 1) * H + c), xr[c], t[r][q]);
        }
        #pragma unroll
        for (int r = 0; r < kRouteRG; r++)
        {
            if (r >= myRows) break;
            #pragma unroll
            for (int q = 0; q < RW; q++)
            {
                const float v = warp_sum(t[r][q]);
                if (lane == 0 && e0 + q < E) routeSm[r * E + e0 + q] = v;
            }
        }
        __syncthreads();
    }
    __syncthreads();
    // The picks: a warp a row over the shared scores, the same moe_route_pick.
    if (warp < myRows)
    {
        moe_route_pick(a, rows0 + warp, routeSm + (long long)warp * E, lane);
    }
}

static int gRouteTile = -1;   // -1: AMQE_MOE_ROUTE_TILE decides (off unless 1)
static int gRouteTileFromOverride = -1;
static int route_tile_from()
{
    if (gRouteTile < 0) { const char* v = getenv("AMQE_MOE_ROUTE_TILE"); gRouteTile = v && v[0] == '1' ? 1 : 0; }
    if (gRouteTile != 1) return 0;
    if (gRouteTileFromOverride >= 1) return gRouteTileFromOverride;
    static int from = -1;
    if (from < 0) { const char* v = getenv("AMQE_MOE_ROUTE_TILE_FROM"); from = v ? atoi(v) : 9; if (from < 1) from = 9; }
    return from;
}

/// Sets whether the prompt rows' router tiles rows a block (1) or runs one block a row
/// (0), for every engine of the process; -1 leaves it. Returns what it was. For A/B
/// tests: the tiled kernel is the one-block kernel's arithmetic, the same bits.
AMQE_EXPORT int amqe_route_tile(int on)
{
    const int was = route_tile_from() > 0 ? 1 : 0;
    if (on >= 0) gRouteTile = on;
    return was;
}

/// Sets the row count the tiled router engages from, for A/B tests; -1 restores the
/// AMQE_MOE_ROUTE_TILE_FROM default (9: past the split decode path's rows). Returns
/// what it was.
AMQE_EXPORT int amqe_route_tile_from(int from)
{
    const int was = route_tile_from();
    if (from >= 1) gRouteTileFromOverride = from;
    else if (from < 0) gRouteTileFromOverride = -1;
    return was;
}

// The prompt rows' router as one f32 GEMM: the BF16 router widened once a call (2 MB for 256
// experts of 2,048), every row's scores, then the same picks. The one-block kernel streams the
// router from L2 for every row; this reads it a few times. The scores are f32 sums in another
// order: a pick differs only where two experts' scores agree to f32 rounding.
static int gRouteGemm = -1;   // -1: AMQE_MOE_ROUTE_GEMM decides (on unless 0)

static bool route_gemm()
{
    if (gRouteGemm < 0) { const char* v = getenv("AMQE_MOE_ROUTE_GEMM"); gRouteGemm = v && v[0] == '0' ? 0 : 1; }
    return gRouteGemm == 1;
}

/// Turns the prompt rows' router GEMM on (1), off (0) or leaves it (-1); returns what it was.
AMQE_EXPORT int amqe_route_gemm(int on)
{
    const int was = route_gemm() ? 1 : 0;
    if (on >= 0) gRouteGemm = on ? 1 : 0;
    return was;
}

__global__ void moe_route_widen_kernel(const __nv_bfloat16* w, float* out, long long count)
{
    pdl_enter();
    const long long i = 2 * (blockIdx.x * (long long)blockDim.x + threadIdx.x);
    if (i >= count) return;
    if (i + 1 < count) *reinterpret_cast<float2*>(out + i) = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w + i));
    else out[i] = __bfloat162float(w[i]);
}

__global__ void moe_route_pick_kernel(MoeRouteArgs a, const float* scores)
{
    pdl_enter();
    extern __shared__ float p[];
    const float* row = scores + (long long)blockIdx.x * a.experts;
    for (int e = threadIdx.x; e < a.experts; e += blockDim.x) p[e] = row[e];
    __syncthreads();
    moe_route_pick(a, blockIdx.x, p, threadIdx.x);
}

static int route_rows_gemm(Engine* e, const MoeRouteArgs& a, int wType, int rows)
{
    const long long wn = (long long)a.experts * a.hidden;
    const size_t need = (size_t)rows * a.experts + (wType == 0 ? wn : 0);
    if (need > e->scoresElems)
    {
        if (e->scores) { cudaStreamSynchronize(e->stream); cudaFree(e->scores); }
        e->scores = nullptr;
        e->scoresElems = 0;
        amql_cache_yield(need * sizeof(float));
        if (cudaMalloc(&e->scores, need * sizeof(float)) != cudaSuccess) return -200;
        e->scoresElems = need;
    }
    const float* w = static_cast<const float*>(a.w);
    if (wType == 0)
    {
        float* wide = e->scores + (size_t)rows * a.experts;
        launch(moe_route_widen_kernel, (unsigned)((wn / 2 + 256) / 256), 256, 0, e->stream, static_cast<const __nv_bfloat16*>(a.w), wide, wn);
        w = wide;
    }
    const float one = 1.f, zero = 0.f;
    auto st = cublasGemmEx(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, a.experts, rows, a.hidden, &one, w, CUDA_R_32F, a.hidden,
        a.x, CUDA_R_32F, a.ldx, &zero, e->scores, CUDA_R_32F, a.experts, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
    launch(moe_route_pick_kernel, rows, 32, (size_t)a.experts * sizeof(float), e->stream, a, (const float*)e->scores);
    return ok(cudaGetLastError());
}

/// 1 when this engine's steps can take the split router (its scores are made), 0 when a
/// step recorded now would keep the one-block kernel. For tests.
AMQE_EXPORT int amqe_moe_route_splits(Engine* e)
{ AMQL_BIND_DEVICE();
    std::lock_guard<std::mutex> lock(gRouteMutex);
    auto it = gRouteScores.find(e);
    return it != gRouteScores.end() && it->second ? 1 : 0;
}

AMQE_EXPORT int amqe_moe_route_hinted(Engine* e, const void* w, int wType, int experts, int hidden, int topK,
    const float* x, int ldx, int rows, float normEps, const float* inScale, const float* expertScale, int normaliseSelected,
    int* idx, float* wt, const float* inNormW, float inNormOff, float inNormEps, float* normed, const float* bias, int biasWeighs);

/// Each row's topK experts and their weights. With inNormW, normed[r] = x[r]
/// normalised by it (what the experts read, when the router reads x itself).
AMQE_EXPORT int amqe_moe_route(Engine* e, const void* w, int wType, int experts, int hidden, int topK,
    const float* x, int ldx, int rows, float normEps, const float* inScale, const float* expertScale, int normaliseSelected,
    int* idx, float* wt, const float* inNormW, float inNormOff, float inNormEps, float* normed)
{
    return amqe_moe_route_hinted(e, w, wType, experts, hidden, topK, x, ldx, rows, normEps, inScale, expertScale, normaliseSelected,
        idx, wt, inNormW, inNormOff, inNormEps, normed, nullptr, 0);
}

AMQE_EXPORT int amqe_moe_route_covered(Engine* e, const void* w, int wType, int experts, int hidden, int topK,
    const float* x, int ldx, int rows, float normEps, const float* inScale, const float* expertScale, int normaliseSelected,
    int* idx, float* wt, const float* inNormW, float inNormOff, float inNormEps, float* normed, const float* bias, int biasWeighs, float cover);

/// amqe_moe_route with a hint over the experts (MoeRouteArgs::bias), the same for every row.
AMQE_EXPORT int amqe_moe_route_hinted(Engine* e, const void* w, int wType, int experts, int hidden, int topK,
    const float* x, int ldx, int rows, float normEps, const float* inScale, const float* expertScale, int normaliseSelected,
    int* idx, float* wt, const float* inNormW, float inNormOff, float inNormEps, float* normed, const float* bias, int biasWeighs)
{
    return amqe_moe_route_covered(e, w, wType, experts, hidden, topK, x, ldx, rows, normEps, inScale, expertScale, normaliseSelected,
        idx, wt, inNormW, inNormOff, inNormEps, normed, bias, biasWeighs, 0.f);
}

/// amqe_moe_route_hinted (bias may be null), each row keeping only the picks that cover `cover` of its
/// topK's probability (MoeRouteArgs::cover; 0 keeps them all): the others are index -1 with weight 0,
/// for amqe_moe_experts_some. topK may be every expert.
AMQE_EXPORT int amqe_moe_route_covered(Engine* e, const void* w, int wType, int experts, int hidden, int topK,
    const float* x, int ldx, int rows, float normEps, const float* inScale, const float* expertScale, int normaliseSelected,
    int* idx, float* wt, const float* inNormW, float inNormOff, float inNormEps, float* normed, const float* bias, int biasWeighs, float cover)
{ AMQL_BIND_DEVICE();
    if (topK < 1 || topK > experts || !(cover >= 0.f && cover <= 1.f)) return -100;
    if (bias && !normaliseSelected && !biasWeighs) return -102;   // the softmax's sum is over the hinted scores
    MoeRouteArgs a{ w, experts, hidden, topK, x, ldx, normEps, inScale, expertScale, normaliseSelected, idx, wt,
        inNormW, inNormOff, inNormEps, normed, bias, biasWeighs, cover };
    size_t smem = (size_t)(hidden + experts) * sizeof(float);
    if (smem > 44 * 1024) return -101;
    const int threads = experts > 64 ? 1024 : experts > 32 ? 512 : 256;
    const int per = route_split();
    // The split router's scores, made on the first routed pass of any size and before any path
    // returns: a prompt comes first, and a captured step can't allocate, so it would keep the
    // one-block kernel (~19 us a layer against ~9) for as long as its graph lives.
    if (per > 0 && experts > per && experts <= kRouteExperts) route_scores(e);
    const bool plain = (wType == 0 || wType == 1) && a.normEps == 0.f && !a.inScale && !a.inNormW;   // x as it lies
    if (rows >= 9 && plain && !e->prefillF32 && route_tile_from() == 0 && route_gemm())   // the exact prompt path keeps its sums
    {
        const int rc = route_rows_gemm(e, a, wType, rows);
        if (rc != -200) return rc;
    }
    // The prompt rows' tiled kernel: the router reads x as it lies (no input norm, scale
    // or expert input norm to fold in), and there are rows enough for a block to tile.
    if (const int tileFrom = route_tile_from(); tileFrom > 0 && rows >= tileFrom && (wType == 0 || wType == 1) &&
        a.normEps == 0.f && !a.inScale && !a.inNormW && (hidden & 7) == 0)
    {
        const size_t tileBytes = (size_t)kRouteWarps * 4 * kRouteKT * (wType == 0 ? sizeof(__nv_bfloat16) : sizeof(float));
        const size_t sm = (size_t)kRouteRG * experts * sizeof(float) + tileBytes +
            (size_t)kRouteRG * kRouteKT * sizeof(float);
        if (sm <= 44 * 1024)
        {
            const unsigned blocks = (unsigned)((rows + kRouteRG - 1) / kRouteRG);
            if (wType == 0) launch(moe_route_tiled_kernel<__nv_bfloat16>, blocks, kRouteWarps * 32, sm, e->stream, a, rows);
            else launch(moe_route_tiled_kernel<float>, blocks, kRouteWarps * 32, sm, e->stream, a, rows);
            return ok(cudaGetLastError());
        }
    }
    if (per > 0 && rows <= kRouteRows && experts > per && experts <= kRouteExperts && (wType == 0 || wType == 1))
    {
        if (float* scores = route_scores(e))
        {
            const int nb = (experts + per - 1) / per;
            int* tickets = reinterpret_cast<int*>(scores + (size_t)kRouteRows * kRouteExperts);
            const size_t sm = (size_t)max(hidden, experts) * sizeof(float);
            if (wType == 0) launch(moe_route_scores_kernel<__nv_bfloat16>, rows * nb, threads, sm, e->stream, a, per, nb, scores, tickets);
            else launch(moe_route_scores_kernel<float>, rows * nb, threads, sm, e->stream, a, per, nb, scores, tickets);
            return ok(cudaGetLastError());
        }
    }
    if (wType == 0) launch(moe_route_kernel<__nv_bfloat16>, rows, threads, smem, e->stream, a);
    else if (wType == 1) launch(moe_route_kernel<float>, rows, threads, smem, e->stream, a);
    else return -100;
    return ok(cudaGetLastError());
}

// The pairs ordered by expert, and within one by row, so a prompt's blocks (and the
// GEMMs' rounding) come out the same every run. A row's experts are distinct, so a
// pair's place among its expert's is the rows before it with that expert: a bit a
// row and a popcount. groups[3g] = expert, first entry of order, pairs (0 past the
// last group); with R = 0, groups[e] = the expert's pairs instead.
__global__ void __launch_bounds__(256) moe_group_kernel(const int* idx, int rows, int topK, int experts, int R, int maxGroups,
    int* order, int* groups)
{
    pdl_enter();
    extern __shared__ int moeSm[];
    const int words = (rows + 31) / 32;
    unsigned int* bits = reinterpret_cast<unsigned int*>(moeSm);      // [experts x words]
    int* before = moeSm + experts * words;                            // [experts x words] pairs in the words before
    int* first = before + experts * words;                            // [experts] its first entry of order
    for (int i = threadIdx.x; i < experts * words; i += blockDim.x) bits[i] = 0;
    __syncthreads();
    const int pairs = rows * topK;
    for (int i = threadIdx.x; i < pairs; i += blockDim.x)
    {
        const int r = i / topK;
        if (idx[i] < 0) continue;   // a pair of another node's experts (amqe_moe_experts_range)
        atomicOr(&bits[idx[i] * words + (r >> 5)], 1u << (r & 31));
    }
    __syncthreads();
    for (int e = threadIdx.x; e < experts; e += blockDim.x)
    {
        int c = 0;
        for (int w = 0; w < words; w++) { before[e * words + w] = c; c += __popc(bits[e * words + w]); }
        first[e] = c;   // its count, until the pass below
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        int at = 0, g = 0;
        for (int e = 0; e < experts; e++)
        {
            const int c = first[e];
            first[e] = at;
            if (R == 0) groups[e] = c;
            else for (int j = 0; j < c; j += R)
            {
                groups[3 * g] = e;
                groups[3 * g + 1] = at + j;
                groups[3 * g + 2] = min(R, c - j);
                g++;
            }
            at += c;
        }
        for (; g < maxGroups; g++) groups[3 * g + 2] = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x)
    {
        const int r = i / topK, e = idx[i], w = r >> 5;
        if (e < 0) continue;
        order[first[e] + before[e * words + w] + __popc(bits[e * words + w] & ((1u << (r & 31)) - 1u))] = i;
    }
}

// Shared memory for that.
static size_t moe_group_smem(int rows, int experts)
{
    return (2 * ((size_t)(rows + 31) / 32) + 1) * experts * sizeof(int);
}

// The most rows one grouping takes on this device (its shared memory per block).
static int moe_group_rows(int experts)
{
    static int most = 0;
    if (most == 0)
    {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || most <= 0) most = 48 * 1024;
        cudaGetLastError();
    }
    const long long words = ((long long)most / ((long long)experts * (long long)sizeof(int)) - 1) / 2;
    return words < 1 ? 32 : (int)(words * 32);
}

static int launch_moe_group(Engine* e, const int* idx, int rows, int topK, int experts, int R, int maxGroups, int* order, int* groups)
{
    size_t smem = moe_group_smem(rows, experts);
    if (smem > 47 * 1024)
    {
        // Past what a kernel may have unasked: what the device allows a block.
        static int most = 0;
        if (most == 0)
        {
            int dev = 0;
            cudaGetDevice(&dev);
            if (cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || most <= 0) most = 1;
            cudaFuncSetAttribute(moe_group_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, most);
            cudaGetLastError();
        }
        if (smem > (size_t)most) return -101;
    }
    launch(moe_group_kernel, 1, 256, smem, e->stream, idx, rows, topK, experts, R, maxGroups, order, groups);
    return ok(cudaGetLastError());
}

// The same order for a chunk whose rows' bits do not fit a block: every split of the chunk
// would read the layer's experts again. Pieces of MOE_PIECE rows rank their pairs side by
// side, the counts are summed over the pieces, and each pair then knows its place.
constexpr int MOE_PIECE = 1024;
__device__ __forceinline__ int block_scan_int(int v, int* sm, int* total);

// rank[pair] = the piece's earlier rows with the pair's expert; counts[piece][expert].
__global__ void __launch_bounds__(256) moe_rank_kernel(const int* idx, int rows, int topK, int experts, int* rank, int* counts)
{
    pdl_enter();
    extern __shared__ int moeSm[];
    const int r0 = blockIdx.x * MOE_PIECE, n = min(MOE_PIECE, rows - r0), words = MOE_PIECE / 32, pairs = n * topK;
    unsigned int* bits = reinterpret_cast<unsigned int*>(moeSm);      // [experts x words]
    unsigned short* before = reinterpret_cast<unsigned short*>(moeSm + experts * words);
    const int* in = idx + (long long)r0 * topK;
    for (int i = threadIdx.x; i < experts * words; i += blockDim.x) bits[i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x)
    {
        const int r = i / topK, e = in[i];
        if (e >= 0) atomicOr(&bits[e * words + (r >> 5)], 1u << (r & 31));
    }
    __syncthreads();
    for (int e = threadIdx.x; e < experts; e += blockDim.x)
    {
        int c = 0;
        for (int w = 0; w < words; w++) { before[e * words + w] = (unsigned short)c; c += __popc(bits[e * words + w]); }
        counts[(long long)blockIdx.x * experts + e] = c;
    }
    __syncthreads();
    int* out = rank + (long long)r0 * topK;
    for (int i = threadIdx.x; i < pairs; i += blockDim.x)
    {
        const int r = i / topK, e = in[i], w = r >> 5;
        out[i] = e < 0 ? -1 : before[e * words + w] + __popc(bits[e * words + w] & ((1u << (r & 31)) - 1u));
    }
}

// groups[e] = the expert's pairs; counts[piece][e] becomes the piece's first entry of order.
__global__ void __launch_bounds__(1024) moe_piece_starts_kernel(int pieces, int experts, int* counts, int* groups)
{
    pdl_enter();
    __shared__ int sm[33];
    const int per = (experts + blockDim.x - 1) / blockDim.x;
    const int e0 = min(experts, (int)threadIdx.x * per), e1 = min(experts, e0 + per);
    int sum = 0;
    for (int e = e0; e < e1; e++)
    {
        int c = 0;
        for (int p = 0; p < pieces; p++) c += counts[(long long)p * experts + e];
        groups[e] = c;
        sum += c;
    }
    int all, at = block_scan_int(sum, sm, &all);
    for (int e = e0; e < e1; e++)
        for (int p = 0; p < pieces; p++)
        {
            int* c = counts + (long long)p * experts + e;
            const int n = *c;
            *c = at;
            at += n;
        }
}

__global__ void moe_place_kernel(const int* idx, int pairs, int topK, int experts, const int* rank, const int* starts, int* order)
{
    pdl_enter();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs || idx[i] < 0) return;
    order[starts[(long long)(i / topK / MOE_PIECE) * experts + idx[i]] + rank[i]] = i;
}

// moe_group_kernel's result with R = 0, any number of rows; scratch: groups past its first
// `experts` entries. False: not a shape it takes, nothing launched.
static bool launch_moe_group_pieces(Engine* e, const int* idx, int rows, int topK, int experts, int* order, int* groups)
{
    const int pieces = (rows + MOE_PIECE - 1) / MOE_PIECE, pairs = rows * topK;
    const size_t smem = (size_t)experts * (MOE_PIECE / 32) * (sizeof(int) + sizeof(short));
    if (smem > 48 * 1024 || (long long)pieces * experts > 2LL * pairs + 2LL * experts) return false;
    int* rank = groups + experts;
    int* counts = rank + pairs;
    launch(moe_rank_kernel, pieces, 256, smem, e->stream, idx, rows, topK, experts, rank, counts);
    launch(moe_piece_starts_kernel, 1, 1024, 0, e->stream, pieces, experts, counts, groups);
    launch(moe_place_kernel, (pairs + 255) / 256, 256, 0, e->stream, idx, pairs, topK, experts, (const int*)rank, (const int*)counts, order);
    return true;
}

struct MoeGemvArgs
{
    const void* w; const unsigned char* wScales; const float* rowScale;
    int n; int k; int rowsPerExpert;
    const float* x; long long ldx; int xDiv;   // pair p reads row p / xDiv of x
    const int* order; const int* groups;       // null order: pair g is group g, expert idx[g]
    const int* idx;
    float* y;                                  // [pairs x n]
    int act; int glu;
    float gateCap, upCap;                      // PAIR: the softcapped GLU's caps
};

// One warp per RW output rows of a group's expert, over the group's R inputs.
// A GLU takes an output's gate and up rows together, so their loads are in
// flight at once: rows j and n + j, or with PAIR rows 2j and 2j + 1 (gate and
// up interleaved) through the softcapped GLU.
template <typename WT, int R, int RW, bool GLU, bool PAIR = false, bool SKIP = false>
__global__ void __launch_bounds__(256) moe_gemv_kernel(MoeGemvArgs a)
{
    pdl_enter();
    constexpr int WARPS = 8;
    constexpr int S = GLU ? 2 : 1;
    const int g = blockIdx.y;
    int expert, start = 0, live = 1;
    if (a.order)
    {
        expert = a.groups[3 * g];
        start = a.groups[3 * g + 1];
        live = a.groups[3 * g + 2];
        if (live == 0) return;
    }
    else expert = a.idx[g];
    if constexpr (SKIP)
    {
        if (expert < 0) return;   // another node's expert: not computed
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int k = a.k;
    const WT* W = static_cast<const WT*>(a.w);
    const float* xr[R];
    float* yr[R];
    #pragma unroll
    for (int r = 0; r < R; r++)
    {
        int pair = a.order ? a.order[start + (r < live ? r : 0)] : g;
        xr[r] = a.x + (long long)(pair / a.xDiv) * a.ldx;
        yr[r] = a.y + (long long)pair * a.n;
    }
    const int jb = (blockIdx.x * WARPS + warp) * RW;
    if (jb >= a.n) return;
    const long long rowBase0 = (long long)expert * a.rowsPerExpert;
    constexpr bool fp4 = WTraits<WT>::fp4;
    constexpr int E = fp4 ? 32 : 8;
    const bool vec = (k & (E - 1)) == 0 && (a.ldx & 3) == 0;
    const int kv = vec ? k : 0;
    float acc[S][RW][R];
    long long base[S][RW];
    #pragma unroll
    for (int s = 0; s < S; s++)
        #pragma unroll
        for (int q = 0; q < RW; q++)
        {
            const int jj = jb + q < a.n ? jb + q : jb;
            base[s][q] = (rowBase0 + (PAIR ? 2 * jj + s : jj + (s ? a.n : 0))) * k;
            #pragma unroll
            for (int r = 0; r < R; r++) acc[s][q][r] = 0.f;
        }
    #pragma unroll 2
    for (int c0 = lane * E; c0 < kv; c0 += 32 * E)
    {
        uint4 packs[S][RW];
        if constexpr (fp4)
        {
            #pragma unroll
            for (int s = 0; s < S; s++)
                #pragma unroll
                for (int q = 0; q < RW; q++)
                    packs[s][q] = __ldg(reinterpret_cast<const uint4*>(static_cast<const unsigned char*>(a.w) + ((base[s][q] + c0) >> 1)));
        }
        #pragma unroll
        for (int t = 0; t < E / 8; t++)
        {
            const int c = c0 + 8 * t;
            float4 x0[R], x1[R];
            #pragma unroll
            for (int r = 0; r < R; r++)
            {
                x0[r] = reinterpret_cast<const float4*>(xr[r] + c)[0];
                x1[r] = reinterpret_cast<const float4*>(xr[r] + c)[1];
            }
            #pragma unroll
            for (int s = 0; s < S; s++)
                #pragma unroll
                for (int q = 0; q < RW; q++)
                {
                    float wv[8];
                    float gsc = 1.f;
                    if constexpr (fp4)
                    {
                        const uint4 p = packs[s][q];
                        decode8_e2m1(t == 0 ? p.x : t == 1 ? p.y : t == 2 ? p.z : p.w, wv);
                        gsc = fp4_block_scale(W, a.wScales, base[s][q] + c);
                    }
                    else loadw(W, a.wScales, base[s][q] + c, wv);
                    #pragma unroll
                    for (int r = 0; r < R; r++)
                    {
                        float v = wv[0] * x0[r].x;
                        v = fmaf(wv[1], x0[r].y, v);
                        v = fmaf(wv[2], x0[r].z, v); v = fmaf(wv[3], x0[r].w, v);
                        v = fmaf(wv[4], x1[r].x, v); v = fmaf(wv[5], x1[r].y, v);
                        v = fmaf(wv[6], x1[r].z, v); v = fmaf(wv[7], x1[r].w, v);
                        acc[s][q][r] = fp4 ? fmaf(gsc, v, acc[s][q][r]) : acc[s][q][r] + v;
                    }
                }
        }
    }
    for (int c = kv + lane; c < k; c += 32)
        #pragma unroll
        for (int s = 0; s < S; s++)
            #pragma unroll
            for (int q = 0; q < RW; q++)
            {
                const float wv = loadw1(W, a.wScales, base[s][q] + c);
                #pragma unroll
                for (int r = 0; r < R; r++) acc[s][q][r] = fmaf(wv, xr[r][c], acc[s][q][r]);
            }
    #pragma unroll
    for (int q = 0; q < RW; q++)
        #pragma unroll
        for (int r = 0; r < R; r++)
        {
            float v[S];
            #pragma unroll
            for (int s = 0; s < S; s++) v[s] = warp_sum(acc[s][q][r]);
            const int j = jb + q;
            if (lane != 0 || j >= a.n || r >= live) continue;
            if (a.rowScale)
                #pragma unroll
                for (int s = 0; s < S; s++) v[s] *= a.rowScale[rowBase0 + (PAIR ? 2 * j + s : (s ? a.n : 0) + j)];
            if constexpr (PAIR) yr[r][j] = softcapped_glu(v[0], v[S - 1], a.gateCap, a.upCap);
            else yr[r][j] = GLU ? activate(v[0], a.act) * v[S - 1] : activate(v[0], a.act);
        }
}

// How a row count runs: pairs of one expert to a group (R), and output rows to
// a warp (RW: more where the rows are short, so a warp's fixed cost is spread).
static void moe_shape(int rows, int k, int glu, int* R, int* RW)
{
    static int alone = -1;   // AMQE_MOE_ALONE: up to this many rows, each pair is a group of its own
    if (alone < 0) { const char* v = getenv("AMQE_MOE_ALONE"); alone = v ? atoi(v) : 8; }
    *R = rows <= alone ? 1 : rows <= 64 ? 2 : 8;
    *RW = k * (glu ? 2 : 1) >= 4096 ? 1 : *R >= 8 ? 2 : 4;
}

template <typename WT>
static bool launch_moe_gemv_sx(Engine* e, const MoeGemvArgs& a, int R, int RW, int groups, bool skip);

template <typename WT>
static int launch_moe_gemv(Engine* e, const MoeGemvArgs& a, int R, int RW, int groups, bool skip = false)
{
    if (launch_moe_gemv_sx<WT>(e, a, R, RW, groups, skip)) return ok(cudaGetLastError());
    const dim3 grid((a.n + 8 * RW - 1) / (8 * RW), groups);
    if (skip && !a.order)
    {
        // One pair a group, some of them another node's (index -1): those are skipped.
        if (R != 1 || (RW != 1 && RW != 4)) return -100;
        if (a.glu)
        {
            if (RW == 1) launch(moe_gemv_kernel<WT, 1, 1, true, false, true>, grid, 256, 0, e->stream, a);
            else launch(moe_gemv_kernel<WT, 1, 4, true, false, true>, grid, 256, 0, e->stream, a);
        }
        else
        {
            if (RW == 1) launch(moe_gemv_kernel<WT, 1, 1, false, false, true>, grid, 256, 0, e->stream, a);
            else launch(moe_gemv_kernel<WT, 1, 4, false, false, true>, grid, 256, 0, e->stream, a);
        }
        return ok(cudaGetLastError());
    }
#define MOE_CASE(r, w) case r * 16 + w: \
        if (a.glu) launch(moe_gemv_kernel<WT, r, w, true>, grid, 256, 0, e->stream, a); \
        else launch(moe_gemv_kernel<WT, r, w, false>, grid, 256, 0, e->stream, a); break;
    switch (R * 16 + RW)
    {
        MOE_CASE(1, 1) MOE_CASE(1, 4) MOE_CASE(2, 1) MOE_CASE(2, 4) MOE_CASE(8, 1) MOE_CASE(8, 2)
        default: return -100;
    }
#undef MOE_CASE
    return ok(cudaGetLastError());
}

static int moe_gemv(Engine* e, int wType, const MoeGemvArgs& a, int R, int RW, int groups, bool skip = false)
{
    switch (wType)
    {
        case 0: return launch_moe_gemv<__nv_bfloat16>(e, a, R, RW, groups, skip);
        case 1: return launch_moe_gemv<float>(e, a, R, RW, groups, skip);
        case 2: return launch_moe_gemv<Fp4Nv>(e, a, R, RW, groups, skip);
        case 3: return launch_moe_gemv<Fp4Mx>(e, a, R, RW, groups, skip);
        case 4: return launch_moe_gemv<Fp8Mx>(e, a, R, RW, groups, skip);   // MXFP8: amqe_moe_experts_paired_step only
        default: return -100;
    }
}

struct MoeMixArgs
{
    const void* w; const unsigned char* wScales; const float* rowScale;
    int n; int k; int topK;
    const float* glu;            // [rows x topK x k]
    const int* idx; const float* wt;
    float* out;                  // [rows x n]
};

// The down projection of a decode step: an output takes its row's topK experts
// together, weighted, in the order they were picked. One warp per RW outputs.
template <typename WT, int RW, bool SKIP = false>
__global__ void __launch_bounds__(256) moe_mix_kernel(MoeMixArgs a)
{
    pdl_enter();
    constexpr int WARPS = 8, AHEAD = 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = blockIdx.y, k = a.k;
    // SKIP: only the row's slots whose expert this node holds (index >= 0), in their order.
    __shared__ int liveSlot[SKIP ? 64 : 1];
    __shared__ int liveCount;
    int slots = a.topK;
    if constexpr (SKIP)
    {
        if (threadIdx.x == 0)
        {
            int n = 0;
            for (int s = 0; s < a.topK; s++)
                if (a.idx[(long long)r * a.topK + s] >= 0) liveSlot[n++] = s;
            liveCount = n;
        }
        __syncthreads();
        slots = liveCount;
    }
    const int jb = (blockIdx.x * WARPS + warp) * RW;
    if (jb >= a.n) return;
    const WT* W = static_cast<const WT*>(a.w);
    constexpr bool fp4 = WTraits<WT>::fp4;
    constexpr int E = fp4 ? 32 : 8;
    const int kv = (k & (E - 1)) == 0 ? k : 0;
    float out[RW];
    #pragma unroll
    for (int q = 0; q < RW; q++) out[q] = 0.f;
    // AHEAD slots' first loads are in flight together.
    for (int s0 = 0; s0 < slots; s0 += AHEAD)
    {
        float acc[AHEAD][RW];
        long long rowAt[AHEAD];
        const float* x[AHEAD];
        int slotAt[AHEAD];
        #pragma unroll
        for (int t = 0; t < AHEAD; t++)
        {
            const int slot = SKIP ? liveSlot[min(s0 + t, slots - 1)] : min(s0 + t, a.topK - 1);
            slotAt[t] = slot;
            rowAt[t] = (long long)a.idx[(long long)r * a.topK + slot] * a.n;
            x[t] = a.glu + ((long long)r * a.topK + slot) * k;
            #pragma unroll
            for (int q = 0; q < RW; q++) acc[t][q] = 0.f;
        }
        for (int c0 = lane * E; c0 < kv; c0 += 32 * E)
        {
            uint4 packs[AHEAD][RW];
            if constexpr (fp4)
            {
                #pragma unroll
                for (int t = 0; t < AHEAD; t++)
                    #pragma unroll
                    for (int q = 0; q < RW; q++)
                        packs[t][q] = __ldg(reinterpret_cast<const uint4*>(static_cast<const unsigned char*>(a.w) +
                            (((rowAt[t] + min(jb + q, a.n - 1)) * k + c0) >> 1)));
            }
            #pragma unroll
            for (int t = 0; t < AHEAD; t++)
                #pragma unroll
                for (int u = 0; u < E / 8; u++)
                {
                    const int c = c0 + 8 * u;
                    const float4 x0 = reinterpret_cast<const float4*>(x[t] + c)[0];
                    const float4 x1 = reinterpret_cast<const float4*>(x[t] + c)[1];
                    #pragma unroll
                    for (int q = 0; q < RW; q++)
                    {
                        const long long base = (rowAt[t] + min(jb + q, a.n - 1)) * k + c;
                        float wv[8];
                        float gsc = 1.f;
                        if constexpr (fp4)
                        {
                            const uint4 p = packs[t][q];
                            decode8_e2m1(u == 0 ? p.x : u == 1 ? p.y : u == 2 ? p.z : p.w, wv);
                            gsc = fp4_block_scale(W, a.wScales, base);
                        }
                        else loadw(W, a.wScales, base, wv);
                        float v = wv[0] * x0.x;
                        v = fmaf(wv[1], x0.y, v);
                        v = fmaf(wv[2], x0.z, v); v = fmaf(wv[3], x0.w, v);
                        v = fmaf(wv[4], x1.x, v); v = fmaf(wv[5], x1.y, v);
                        v = fmaf(wv[6], x1.z, v); v = fmaf(wv[7], x1.w, v);
                        acc[t][q] = fp4 ? fmaf(gsc, v, acc[t][q]) : acc[t][q] + v;
                    }
                }
        }
        for (int c = kv + lane; c < k; c += 32)
            #pragma unroll
            for (int t = 0; t < AHEAD; t++)
                #pragma unroll
                for (int q = 0; q < RW; q++)
                    acc[t][q] = fmaf(loadw1(W, a.wScales, (rowAt[t] + min(jb + q, a.n - 1)) * k + c), x[t][c], acc[t][q]);
        #pragma unroll
        for (int t = 0; t < AHEAD; t++)
        {
            if (s0 + t >= slots) break;
            const float wt = a.wt[(long long)r * a.topK + (SKIP ? slotAt[t] : s0 + t)];
            #pragma unroll
            for (int q = 0; q < RW; q++)
                out[q] = fmaf(wt * (a.rowScale ? a.rowScale[rowAt[t] + min(jb + q, a.n - 1)] : 1.f), acc[t][q], out[q]);
        }
    }
    #pragma unroll
    for (int q = 0; q < RW; q++)
    {
        const float v = warp_sum(out[q]);
        if (lane == 0 && jb + q < a.n) a.out[(long long)r * a.n + jb + q] = v;
    }
}

// ── a step's experts with x in shared memory ───────────────────────────────
//
// moe_gemv_kernel and moe_mix_kernel give a lane 32 elements (16 bytes) of a
// 4-bit row, so the lanes of a warp read x 128 bytes apart: 32 cache lines for
// every float4, which costs more than the weights. Here x is copied into shared
// memory first, swizzled (float4 u of a row at u ^ ((u >> 3) & 7)) so the
// lanes' float4s fall in distinct banks. Each output is summed exactly as the
// kernels above sum it. AMQE_MOE_SHARED_X=0 keeps them.

__device__ __forceinline__ int moe_swz(int u) { return u ^ ((u >> 3) & 7); }

// The block scales of a lane's 32 elements from idx, fetched as one, and the one for its
// group of eight t. Weights are never written, so both kernels fetch before they need them.
__device__ __forceinline__ unsigned moe_scales(const Fp4Nv*, const unsigned char* s, long long idx) { return __ldg(reinterpret_cast<const unsigned short*>(s + (idx >> 4))); }
__device__ __forceinline__ unsigned moe_scales(const Fp4Mx*, const unsigned char* s, long long idx) { return __ldg(s + (idx >> 5)); }
__device__ __forceinline__ float moe_scale_of(const Fp4Nv*, unsigned b, int t) { return e4m3_value((unsigned char)(t < 2 ? b & 0xff : b >> 8)); }
__device__ __forceinline__ float moe_scale_of(const Fp4Mx*, unsigned b, int) { return e8m0_value((unsigned char)b); }

// The gate and up products of one pair a group (a step's few rows), 4-bit
// weights, as moe_gemv_kernel<WT, 1, RW, GLU> computes them.
template <typename WT, int RW, bool GLU>
__global__ void __launch_bounds__(256) moe_gemv_sx_kernel(MoeGemvArgs a)
{
    static_assert(WTraits<WT>::fp4, "4-bit weights");
    extern __shared__ float4 mxs[];   // the pair's x row, swizzled
    constexpr int WARPS = 8;
    constexpr int S = GLU ? 2 : 1;
    constexpr int E = 32;
    const int g = blockIdx.y;
    const int expert = a.idx[g];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int k = a.k, k4 = k >> 2;
    const WT* W = static_cast<const WT*>(a.w);
    const int jb = (blockIdx.x * WARPS + warp) * RW;
    const long long rowBase0 = (long long)expert * a.rowsPerExpert;
    long long base[S][RW];
    #pragma unroll
    for (int s = 0; s < S; s++)
        #pragma unroll
        for (int q = 0; q < RW; q++)
        {
            const int jj = jb + q < a.n ? jb + q : jb;
            base[s][q] = (rowBase0 + jj + (s ? a.n : 0)) * k;
        }
    pdl_trigger();
    const bool live = jb < a.n;
    uint4 packs[S][RW];
    unsigned scales[S][RW];
    auto fetch = [&](int c0, uint4 (&p)[S][RW], unsigned (&b)[S][RW])
    {
        #pragma unroll
        for (int s = 0; s < S; s++)
            #pragma unroll
            for (int q = 0; q < RW; q++)
            {
                if (live && c0 < k)
                {
                    p[s][q] = __ldg(reinterpret_cast<const uint4*>(static_cast<const unsigned char*>(a.w) + ((base[s][q] + c0) >> 1)));
                    b[s][q] = moe_scales(W, a.wScales, base[s][q] + c0);
                }
                else { p[s][q] = make_uint4(0, 0, 0, 0); b[s][q] = 0; }
            }
    };
    pdl_wait();
    fetch(lane * E, packs, scales);
    const float* xr = a.x + (long long)(g / a.xDiv) * a.ldx;
    for (int i = threadIdx.x; i < k4; i += blockDim.x) mxs[moe_swz(i)] = reinterpret_cast<const float4*>(xr)[i];
    __syncthreads();
    if (!live) return;
    float acc[S][RW];
    #pragma unroll
    for (int s = 0; s < S; s++)
        #pragma unroll
        for (int q = 0; q < RW; q++) acc[s][q] = 0.f;
    #pragma unroll 2
    for (int c0 = lane * E; c0 < k; c0 += 32 * E)
    {
        uint4 np[S][RW];
        unsigned ns[S][RW];
        fetch(c0 + 32 * E, np, ns);   // the next run on its way while this one is summed
        #pragma unroll
        for (int t = 0; t < E / 8; t++)
        {
            const int c = c0 + 8 * t, u = c >> 2;
            const float4 x0 = mxs[moe_swz(u)], x1 = mxs[moe_swz(u + 1)];
            #pragma unroll
            for (int s = 0; s < S; s++)
                #pragma unroll
                for (int q = 0; q < RW; q++)
                {
                    float wv[8];
                    const uint4 p = packs[s][q];
                    decode8_e2m1(t == 0 ? p.x : t == 1 ? p.y : t == 2 ? p.z : p.w, wv);
                    const float gsc = moe_scale_of(W, scales[s][q], t);
                    float v = wv[0] * x0.x;
                    v = fmaf(wv[1], x0.y, v);
                    v = fmaf(wv[2], x0.z, v); v = fmaf(wv[3], x0.w, v);
                    v = fmaf(wv[4], x1.x, v); v = fmaf(wv[5], x1.y, v);
                    v = fmaf(wv[6], x1.z, v); v = fmaf(wv[7], x1.w, v);
                    acc[s][q] = fmaf(gsc, v, acc[s][q]);
                }
        }
        #pragma unroll
        for (int s = 0; s < S; s++)
            #pragma unroll
            for (int q = 0; q < RW; q++) { packs[s][q] = np[s][q]; scales[s][q] = ns[s][q]; }
    }
    float* y = a.y + (long long)g * a.n;
    #pragma unroll
    for (int q = 0; q < RW; q++)
    {
        float v[S];
        #pragma unroll
        for (int s = 0; s < S; s++) v[s] = warp_sum(acc[s][q]);
        const int j = jb + q;
        if (lane != 0 || j >= a.n) continue;
        if (a.rowScale)
            #pragma unroll
            for (int s = 0; s < S; s++) v[s] *= a.rowScale[rowBase0 + (s ? a.n : 0) + j];
        y[j] = GLU ? activate(v[0], a.act) * v[S - 1] : activate(v[0], a.act);
    }
}

// The down projection of a step's few rows, 4-bit weights, as moe_mix_kernel
// computes it, spread wider: a block takes OB outputs of one row, and its lane
// groups (P lanes, as many as moe_mix_kernel's warp has columns for) take one
// (slot, output) product each into shared memory; then a group an output adds
// its slots in their order and reduces as warp_sum does (lanes past P held
// +0, so those butterfly levels add +0).
template <typename WT, int OB, int P>
__global__ void __launch_bounds__(256) moe_mix_sx_kernel(MoeMixArgs a)
{
    static_assert(WTraits<WT>::fp4, "4-bit weights");
    static_assert(P >= 1 && P <= 32 && (P & (P - 1)) == 0, "P a power of two");
    constexpr int THREADS = 256, GROUPS = THREADS / P, E = 32;
    extern __shared__ float4 mxs[];                        // [topK][k / 4] swizzled, then [topK][OB][P] partials
    const int lane = threadIdx.x & 31, gi = threadIdx.x / P, li = threadIdx.x % P;
    const int r = blockIdx.y, k = a.k, k4 = k >> 2, topK = a.topK, n = a.n;
    const int jb = blockIdx.x * OB;
    float* accS = reinterpret_cast<float*>(mxs + (long long)topK * k4);
    const WT* W = static_cast<const WT*>(a.w);
    pdl_trigger();
    pdl_wait();
    const float4* x4 = reinterpret_cast<const float4*>(a.glu + (long long)r * topK * k);
    for (int i = threadIdx.x; i < topK * k4; i += THREADS)
    {
        const int t = i / k4, u = i - t * k4;
        mxs[t * k4 + moe_swz(u)] = x4[i];
    }
    __syncthreads();
    // Phase 1: item (t, q) = it, it + GROUPS, ...; four in flight at a time.
    const int items = topK * OB;
    for (int it0 = gi; it0 < items; it0 += 4 * GROUPS)
    {
        long long rowAt[4];
        float acc[4];
        #pragma unroll
        for (int v = 0; v < 4; v++)
        {
            const int it = min(it0 + v * GROUPS, items - 1);
            const int t = it / OB, q = it % OB;
            rowAt[v] = ((long long)a.idx[(long long)r * topK + t] * n + min(jb + q, n - 1)) * k;
            acc[v] = 0.f;
        }
        for (int c0 = li * E; c0 < k; c0 += 32 * E)
        {
            uint4 packs[4];
            unsigned scales[4];
            #pragma unroll
            for (int v = 0; v < 4; v++)
            {
                packs[v] = __ldg(reinterpret_cast<const uint4*>(static_cast<const unsigned char*>(a.w) + ((rowAt[v] + c0) >> 1)));
                scales[v] = moe_scales(W, a.wScales, rowAt[v] + c0);
            }
            #pragma unroll
            for (int v = 0; v < 4; v++)
            {
                const int it = min(it0 + v * GROUPS, items - 1);
                const int t = it / OB;
                #pragma unroll
                for (int uu = 0; uu < E / 8; uu++)
                {
                    const int c = c0 + 8 * uu, u = c >> 2;
                    const float4 x0 = mxs[t * k4 + moe_swz(u)], x1 = mxs[t * k4 + moe_swz(u + 1)];
                    float wv[8];
                    const uint4 p = packs[v];
                    decode8_e2m1(uu == 0 ? p.x : uu == 1 ? p.y : uu == 2 ? p.z : p.w, wv);
                    const float gsc = moe_scale_of(W, scales[v], uu);
                    float s = wv[0] * x0.x;
                    s = fmaf(wv[1], x0.y, s);
                    s = fmaf(wv[2], x0.z, s); s = fmaf(wv[3], x0.w, s);
                    s = fmaf(wv[4], x1.x, s); s = fmaf(wv[5], x1.y, s);
                    s = fmaf(wv[6], x1.z, s); s = fmaf(wv[7], x1.w, s);
                    acc[v] = fmaf(gsc, s, acc[v]);
                }
            }
        }
        #pragma unroll
        for (int v = 0; v < 4; v++)
            if (it0 + v * GROUPS < items) accS[(it0 + v * GROUPS) * P + li] = acc[v];
    }
    __syncthreads();
    // Phase 2: a group an output.
    for (int q0 = 0; q0 < OB; q0 += GROUPS)   // every lane takes the same turns: the shuffles are warp-wide
    {
        const int q = q0 + gi, j = jb + q;
        const bool on = q < OB;
        float out = 0.f;
        if (on)
            for (int t = 0; t < topK; t++)
            {
                const float wt = a.wt[(long long)r * topK + t];
                const long long rowT = (long long)a.idx[(long long)r * topK + t] * n;
                out = fmaf(wt * (a.rowScale ? a.rowScale[rowT + min(j, n - 1)] : 1.f), accS[(t * OB + q) * P + li], out);
            }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            out = o >= P ? __fadd_rn(out, 0.f) : out + __shfl_xor_sync(0xffffffffu, out, o);
        if (on && li == 0 && j < n) a.out[(long long)r * n + j] = out;
    }
}

extern int gGemvSharedX;       // amql_engine.cu
static int gMoeSharedX = -1;   // -1: AMQE_MOE_SHARED_X decides (0 turns it off)

static bool moe_shared_x()
{
    if (gMoeSharedX < 0) { const char* v = getenv("AMQE_MOE_SHARED_X"); gMoeSharedX = v && v[0] == '0' ? 0 : 1; }
    return gMoeSharedX == 1;
}

/// The x-in-shared-memory paths on (1) or off (0), or as their switches say (-1):
/// gemv the 4-bit GEMV's (amql_engine.cu), moe the experts'. For parity tests.
AMQE_EXPORT void amqe_set_shared_x(int gemv, int moe)
{ AMQL_BIND_DEVICE();
    gGemvSharedX = gemv < 0 ? -1 : (gemv ? 1 : 0);
    gMoeSharedX = moe < 0 ? -1 : (moe ? 1 : 0);
}

// One pair a group over 4-bit weights with x in shared memory: true when launched.
template <typename WT>
static bool launch_moe_gemv_sx(Engine* e, const MoeGemvArgs& a, int R, int RW, int groups, bool skip)
{
    if constexpr (!WTraits<WT>::fp4) return false;
    else
    {
        if (!moe_shared_x() || skip || a.order || R != 1 || (RW != 1 && RW != 4)) return false;
        if ((a.k & 31) != 0 || (a.ldx & 3) != 0 || (size_t)a.k * sizeof(float) > 48 * 1024 ||
            (reinterpret_cast<uintptr_t>(a.x) & 15) != 0) return false;
        const dim3 grid((a.n + 8 * RW - 1) / (8 * RW), groups);
        const size_t smem = (size_t)a.k * sizeof(float);
        if (a.glu) { if (RW == 1) launch(moe_gemv_sx_kernel<WT, 1, true>, grid, 256, smem, e->stream, a); else launch(moe_gemv_sx_kernel<WT, 4, true>, grid, 256, smem, e->stream, a); }
        else { if (RW == 1) launch(moe_gemv_sx_kernel<WT, 1, false>, grid, 256, smem, e->stream, a); else launch(moe_gemv_sx_kernel<WT, 4, false>, grid, 256, smem, e->stream, a); }
        return true;
    }
}

// The down projection's mix over 4-bit weights with x in shared memory: true when launched.
// OB outputs a block: 8 up to four rows, 16 past them (measured on an RTX 5090, k = 512).
template <typename WT, int OB>
static bool launch_moe_mix_sx_ob(Engine* e, const MoeMixArgs& a, int rows)
{
    const int lanes = a.k / 32 < 32 ? a.k / 32 : 32;   // the lanes moe_mix_kernel's warp has columns for
    const size_t smem = ((size_t)a.topK * a.k + (size_t)a.topK * OB * 32) * sizeof(float);
    if (smem > 48 * 1024) return false;
    const dim3 grid((a.n + OB - 1) / OB, rows);
    if (lanes > 16) launch(moe_mix_sx_kernel<WT, OB, 32>, grid, 256, smem, e->stream, a);
    else if (lanes > 8) launch(moe_mix_sx_kernel<WT, OB, 16>, grid, 256, smem, e->stream, a);
    else if (lanes > 4) launch(moe_mix_sx_kernel<WT, OB, 8>, grid, 256, smem, e->stream, a);
    else return false;
    return true;
}

template <typename WT>
static bool launch_moe_mix_sx(Engine* e, const MoeMixArgs& a, int rows, bool skip)
{
    if constexpr (!WTraits<WT>::fp4) return false;
    else
    {
        if (!moe_shared_x() || skip || (a.k & 31) != 0 || a.topK < 1 ||
            (reinterpret_cast<uintptr_t>(a.glu) & 15) != 0) return false;
        return rows <= 4 ? launch_moe_mix_sx_ob<WT, 8>(e, a, rows) : launch_moe_mix_sx_ob<WT, 16>(e, a, rows);
    }
}

template <typename WT>
static void launch_moe_mix(Engine* e, const MoeMixArgs& a, int rows, bool skip = false)
{
    if (launch_moe_mix_sx<WT>(e, a, rows, skip)) return;
    if (skip) launch(moe_mix_kernel<WT, 2, true>, dim3((a.n + 15) / 16, rows), 256, 0, e->stream, a);
    else launch(moe_mix_kernel<WT, 2>, dim3((a.n + 15) / 16, rows), 256, 0, e->stream, a);
}

// ── a step's experts on the tensor cores (swap-AB) ─────────────────────────
//
// A verify step's rows share many experts, which the kernels above read once a
// pair. Here an expert's weight rows go in the mma's 16-row slot and the step's
// pairs of that expert in its 8 columns (NC tiles of 8), so a step reads each
// expert once. A block is TC_WARPS warps: RG groups of 32 weight rows (two
// tiles; for a GLU, 16 gate rows and their 16 up rows) by KW warps along k. A
// lane loads its own 16 bytes of four rows a chunk of 128 values straight into
// registers (two chunks in flight), decodes them times their block scale to
// BF16 (exact), and multiplies. x goes in as two BF16s, hi = bf16(x) and
// lo = bf16(x - hi), two products each, so the sum keeps ~16 bits of x's
// mantissa, not 8. The k-warps' sums add in warp order, and a column never
// depends on the others, so a pair's output is the same bits whatever rows share
// the step: decode and verify agree. Block of a pair's expert: the block of its
// first pair; the rest return. Off unless AMQE_MOE_TC=1.
constexpr int TC_WARPS = 8;
constexpr int TC_THREADS = 32 * TC_WARPS;
constexpr int TC_CHUNK = 128;             // values of a row a warp takes at a time (64 bytes)
constexpr int TC_MAX_ROWS = 16;           // most rows a step this path takes (two column tiles)
constexpr int TC_MAX_PAIRS = 512;         // most pairs a step (rows x top-k)

template <typename WT> struct TcScale;
template <> struct TcScale<Fp4Nv>   // an E4M3 scale per 16 values: two a lane's 32
{
    __device__ static unsigned load(const unsigned char* s, long long e) { return __ldg(reinterpret_cast<const unsigned short*>(s + (e >> 4))); }
    __device__ static float of(unsigned b, int w) { return e4m3_value((unsigned char)(w < 2 ? b & 0xff : b >> 8)); }
};
template <> struct TcScale<Fp4Mx>   // an E8M0 scale per 32: one a lane's 32
{
    __device__ static unsigned load(const unsigned char* s, long long e) { return __ldg(s + (e >> 5)); }
    __device__ static float of(unsigned b, int) { return e8m0_value((unsigned char)b); }
};

#if !defined(AMQL_HIP)
// c (16 x 8, f32) += a (16 x 16, BF16) · b (16 x 8, BF16).
__device__ __forceinline__ void tc_mma(float* c, const unsigned* a, unsigned b0, unsigned b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Eight E2M1 values times their scale as four BF16 pairs (exact: a 2-bit E2M1
// mantissa times a 4-bit E4M3 one, or a power of two, fits BF16's 8).
__device__ __forceinline__ void tc_decode(unsigned int word, float s, unsigned* p)
{
    float v[8];
    decode8_e2m1(word, v);
    #pragma unroll
    for (int q = 0; q < 4; q++)
        p[q] = (__float_as_uint(v[2 * q + 1] * s) & 0xffff0000u) | (__float_as_uint(v[2 * q] * s) >> 16);
}

// x's four values as hi and lo BF16 pairs.
__device__ __forceinline__ void tc_split(float4 f, unsigned* h2, unsigned* l2)
{
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(f.x, f.y), h1 = __floats2bfloat162_rn(f.z, f.w);
    const __nv_bfloat162 l0 = __floats2bfloat162_rn(f.x - __low2float(h0), f.y - __high2float(h0));
    const __nv_bfloat162 l1 = __floats2bfloat162_rn(f.z - __low2float(h1), f.w - __high2float(h1));
    h2[0] = *reinterpret_cast<const unsigned*>(&h0); h2[1] = *reinterpret_cast<const unsigned*>(&h1);
    l2[0] = *reinterpret_cast<const unsigned*>(&l0); l2[1] = *reinterpret_cast<const unsigned*>(&l1);
}
#endif

// The mma's fragments, for lane (g = lane / 4, t = lane % 4): A rows g and g + 8,
// B column g, C rows g and g + 8 by columns 2t and 2t + 1. A k-step's fragment
// columns 2t, 2t + 1 and 2t + 8, 2t + 9 are taken to be the lane's values
// e0 + 4s + {0, 1} and {2, 3} (e0 = its 32 values of the chunk, s the step), in A
// and B alike, so a lane's A comes from one 16-byte read of each row and its B
// from 32 consecutive values of x: the product is the same sum, reordered.
template <typename WT, bool GLU, int NC, int KW>
__global__ void __launch_bounds__(TC_THREADS, 2) moe_tc_kernel(MoeGemvArgs a)
{
#if defined(AMQL_HIP)
    (void)a;
#else
    constexpr int RG = TC_WARPS / KW;   // groups of 32 weight rows a block
    __shared__ float red[RG][KW > 1 ? KW - 1 : 1][32][2 * NC * 4];
    __shared__ int pairAt[8 * NC];
    __shared__ int liveS;
    __shared__ int ids[TC_MAX_PAIRS];
    pdl_enter();
    const int g = blockIdx.y, pairs = gridDim.y, tid = threadIdx.x;
    for (int q = tid; q < pairs; q += TC_THREADS) ids[q] = a.idx[q];
    __syncthreads();
    const int expert = ids[g];
    if (expert < 0) return;   // another node's expert (amqe_moe_experts_range)
    // Only the block of the expert's first pair runs; it takes every pair of the expert.
    bool before = false;
    for (int q = tid; q < g; q += TC_THREADS) before |= ids[q] == expert;
    if (__syncthreads_or(before)) return;
    const int lane = tid & 31, warp = tid >> 5;
    if (warp == 0)
    {
        int cnt = 0;
        for (int q0 = g; q0 < pairs; q0 += 32)
        {
            const int q = q0 + lane;
            const bool m = q < pairs && ids[q] == expert;
            const unsigned b = __ballot_sync(0xffffffffu, m);
            const int at = cnt + __popc(b & ((1u << lane) - 1u));
            if (m && at < 8 * NC) pairAt[at] = q;
            cnt += __popc(b);
        }
        if (lane == 0) liveS = min(cnt, 8 * NC);
    }
    __syncthreads();
    const int live = liveS;
    const int k = a.k, n = a.n, chunks = k / TC_CHUNK;
    const int rg = warp / KW, kw = warp % KW;
    const int gq = lane >> 2, t = lane & 3;
    const long long rowBase0 = (long long)expert * a.rowsPerExpert;
    const int j0 = (blockIdx.x * RG + rg) * (GLU ? 16 : 32);
    // The lane's rows gq + 8i (i = 0..3): tile i / 2, its rows gq and gq + 8.
    long long rowAt[4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        const int r = gq + 8 * i;
        rowAt[i] = (GLU ? rowBase0 + (r < 16 ? 0 : n) + min(j0 + (r & 15), n - 1) : rowBase0 + min(j0 + r, n - 1)) * k;
    }
    const float* xr[NC];
    #pragma unroll
    for (int nc = 0; nc < NC; nc++)
    {
        const int col = 8 * nc + gq;
        xr[nc] = col < live ? a.x + (long long)(pairAt[col] / a.xDiv) * a.ldx : nullptr;
    }
    const unsigned char* W = static_cast<const unsigned char*>(a.w);
    float acc[2][NC][4];
    #pragma unroll
    for (int tt = 0; tt < 2; tt++)
        #pragma unroll
        for (int nc = 0; nc < NC; nc++)
            #pragma unroll
            for (int i = 0; i < 4; i++) acc[tt][nc][i] = 0.f;
    for (int c0 = kw; c0 < chunks; c0 += 2 * KW)
    {
        // Two chunks' weights in flight before any product; x (in L2) a chunk at a time.
        uint4 wv[2][4];
        unsigned sb[2][4];
        #pragma unroll
        for (int u = 0; u < 2; u++)
        {
            const long long e = (long long)min(c0 + u * KW, chunks - 1) * TC_CHUNK + 32 * t;
            #pragma unroll
            for (int i = 0; i < 4; i++)
            {
                wv[u][i] = __ldg(reinterpret_cast<const uint4*>(W + ((rowAt[i] + e) >> 1)));
                sb[u][i] = TcScale<WT>::load(a.wScales, rowAt[i] + e);
            }
        }
        #pragma unroll
        for (int u = 0; u < 2; u++)
        {
            if (c0 + u * KW >= chunks) break;
            const long long e = (long long)(c0 + u * KW) * TC_CHUNK + 32 * t;
            float4 xv[NC][8];
            #pragma unroll
            for (int nc = 0; nc < NC; nc++)
                #pragma unroll
                for (int q = 0; q < 8; q++)
                    xv[nc][q] = xr[nc] ? __ldg(reinterpret_cast<const float4*>(xr[nc] + e) + q) : make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int w = 0; w < 4; w++)   // the lane's four words: steps 2w and 2w + 1
            {
                unsigned p[4][4];
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    tc_decode(w == 0 ? wv[u][i].x : w == 1 ? wv[u][i].y : w == 2 ? wv[u][i].z : wv[u][i].w, TcScale<WT>::of(sb[u][i], w), p[i]);
                #pragma unroll
                for (int h = 0; h < 2; h++)
                {
                    unsigned bh[NC][2], bl[NC][2];
                    #pragma unroll
                    for (int nc = 0; nc < NC; nc++) tc_split(xv[nc][2 * w + h], bh[nc], bl[nc]);
                    #pragma unroll
                    for (int tt = 0; tt < 2; tt++)
                    {
                        const unsigned af[4] = { p[2 * tt][2 * h], p[2 * tt + 1][2 * h], p[2 * tt][2 * h + 1], p[2 * tt + 1][2 * h + 1] };
                        #pragma unroll
                        for (int nc = 0; nc < NC; nc++)
                        {
                            tc_mma(acc[tt][nc], af, bh[nc][0], bh[nc][1]);
                            tc_mma(acc[tt][nc], af, bl[nc][0], bl[nc][1]);
                        }
                    }
                }
            }
        }
    }
    // The k-warps' sums, added in warp order.
    if (KW > 1)
    {
        if (kw > 0)
        {
            #pragma unroll
            for (int tt = 0; tt < 2; tt++)
                #pragma unroll
                for (int nc = 0; nc < NC; nc++)
                    #pragma unroll
                    for (int i = 0; i < 4; i++) red[rg][kw - 1][lane][(tt * NC + nc) * 4 + i] = acc[tt][nc][i];
        }
        __syncthreads();
        if (kw != 0) return;
        #pragma unroll
        for (int w = 0; w < KW - 1; w++)
            #pragma unroll
            for (int tt = 0; tt < 2; tt++)
                #pragma unroll
                for (int nc = 0; nc < NC; nc++)
                    #pragma unroll
                    for (int i = 0; i < 4; i++) acc[tt][nc][i] += red[rg][w][lane][(tt * NC + nc) * 4 + i];
    }
    #pragma unroll
    for (int nc = 0; nc < NC; nc++)
        #pragma unroll
        for (int i = 0; i < 4; i++)
        {
            const int col = 8 * nc + 2 * t + (i & 1), rr = gq + 8 * (i >> 1);
            if (col >= live) continue;
            float* y = a.y + (long long)pairAt[col] * n;
            if (GLU)
            {
                const int j = j0 + rr;
                if (j >= n) continue;
                float gate = acc[0][nc][i], up = acc[1][nc][i];
                if (a.rowScale) { gate *= a.rowScale[rowBase0 + j]; up *= a.rowScale[rowBase0 + n + j]; }
                y[j] = activate(gate, a.act) * up;
            }
            else
                #pragma unroll
                for (int tt = 0; tt < 2; tt++)
                {
                    const int j = j0 + 16 * tt + rr;
                    if (j >= n) continue;
                    float v = acc[tt][nc][i];
                    if (a.rowScale) v *= a.rowScale[rowBase0 + j];
                    y[j] = activate(v, a.act);
                }
        }
#endif
}

static int gMoeTc = -1;   // -1: AMQE_MOE_TC decides (1 turns it on)

static bool moe_tc()
{
    if (gMoeTc < 0) { const char* v = getenv("AMQE_MOE_TC"); gMoeTc = v && v[0] == '1' ? 1 : 0; }
    return gMoeTc == 1;
}

/// A step's experts on the tensor cores on (1) or off (0), or as AMQE_MOE_TC says
/// (-1). Returns the setting before. For parity tests and benches.
AMQE_EXPORT int amqe_moe_tc(int on)
{
    const int was = moe_tc() ? 1 : 0;
    gMoeTc = on < 0 ? -1 : (on ? 1 : 0);
    return was;
}

// One projection of a step's pairs (idx: a pair's expert, the pair's x row is
// p / xDiv) on the tensor cores: true when launched.
template <typename WT>
static bool launch_moe_tc_typed(Engine* e, const MoeGemvArgs& a, int rows, int pairs)
{
#if defined(AMQL_HIP)
    (void)e; (void)a; (void)rows; (void)pairs;
    return false;
#else
    // One row has no expert to share, and the CUDA-core kernels are faster there (RTX 5090).
    if (rows < 2 || rows > TC_MAX_ROWS || pairs > TC_MAX_PAIRS || a.order || a.k % TC_CHUNK != 0 || a.k < 2 * TC_CHUNK ||
        a.n < 16 || (a.glu && a.n % 16 != 0) || (a.ldx & 3) != 0 || (reinterpret_cast<uintptr_t>(a.x) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(a.w) & 15) != 0 || (reinterpret_cast<uintptr_t>(a.wScales) & 1) != 0) return false;
    // k-warps: two chunks each, at most eight; the rest of the block's warps take more rows.
    const int kw = a.k >= 16 * TC_CHUNK ? 8 : a.k >= 8 * TC_CHUNK ? 4 : 2;
    const int rowsBlock = (TC_WARPS / kw) * (a.glu ? 16 : 32);
    const dim3 grid((a.n + rowsBlock - 1) / rowsBlock, pairs);
    auto go = [&](auto kwc)
    {
        constexpr int KW = decltype(kwc)::value;
        if (rows <= 8)
        {
            if (a.glu) launch(moe_tc_kernel<WT, true, 1, KW>, grid, TC_THREADS, 0, e->stream, a);
            else launch(moe_tc_kernel<WT, false, 1, KW>, grid, TC_THREADS, 0, e->stream, a);
        }
        else
        {
            if (a.glu) launch(moe_tc_kernel<WT, true, 2, KW>, grid, TC_THREADS, 0, e->stream, a);
            else launch(moe_tc_kernel<WT, false, 2, KW>, grid, TC_THREADS, 0, e->stream, a);
        }
    };
    if (kw == 8) go(std::integral_constant<int, 8>{});
    else if (kw == 4) go(std::integral_constant<int, 4>{});
    else go(std::integral_constant<int, 2>{});
    return true;
#endif
}

static bool launch_moe_tc(Engine* e, int wType, const MoeGemvArgs& a, int rows, int pairs)
{
    if (!moe_tc()) return false;
    switch (wType)
    {
        case 2: return launch_moe_tc_typed<Fp4Nv>(e, a, rows, pairs);
        case 3: return launch_moe_tc_typed<Fp4Mx>(e, a, rows, pairs);
        default: return false;
    }
}

struct MoeFinishArgs
{
    const float* slots; const float* wt; int topK; int hidden;
    const float* dense;                         // the dense FFN's output, or null
    const float* denseNormW; float denseNormOff, denseNormEps;   // its norm, or null
    const float* routedNormW; float routedNormOff, routedNormEps; // the mixture's norm, or null
    const float* outNormW; float outNormOff, outNormEps;          // the sum's norm, or null
    float* x; float resScale; float mul;        // x = (x + resScale · sum) · mul
    int replace;                                // 1: x = sum
};

// The end of a routed layer in one pass: the mixture (slots in the order they were
// picked), the norms around it, the dense FFN beside it, and the residual.
__global__ void __launch_bounds__(1024) moe_finish_kernel(MoeFinishArgs a)
{
    pdl_enter();
    extern __shared__ float fin[];   // hidden
    __shared__ float red[32];
    const int r = blockIdx.x, H = a.hidden;
    float ssR = 0.f, ssD = 0.f;
    const float* dense = a.dense ? a.dense + (long long)r * H : nullptr;
    for (int c = threadIdx.x; c < H; c += blockDim.x)
    {
        float t = 0.f;
        if (a.topK == 0) t = a.slots[(long long)r * H + c];   // mixed already
        for (int s = 0; s < a.topK; s++)
        {
            const long long pair = (long long)r * a.topK + s;
            t = fmaf(a.wt[pair], a.slots[pair * H + c], t);
        }
        fin[c] = t;
        ssR += t * t;
        if (dense) ssD += dense[c] * dense[c];
    }
    const float invR = a.routedNormW ? rsqrtf(block_sum(ssR, red) / H + a.routedNormEps) : 1.f;
    const float invD = a.denseNormW ? rsqrtf(block_sum(ssD, red) / H + a.denseNormEps) : 1.f;
    __syncthreads();
    float ss = 0.f;
    for (int c = threadIdx.x; c < H; c += blockDim.x)
    {
        float v = fin[c];
        if (a.routedNormW) v = v * invR * (a.routedNormW[c] + a.routedNormOff);
        if (dense) v += a.denseNormW ? dense[c] * invD * (a.denseNormW[c] + a.denseNormOff) : dense[c];
        fin[c] = v;
        ss += v * v;
    }
    const float inv = a.outNormW ? rsqrtf(block_sum(ss, red) / H + a.outNormEps) : 1.f;
    float* xr = a.x + (long long)r * H;
    for (int c = threadIdx.x; c < H; c += blockDim.x)
    {
        float v = fin[c];
        if (a.outNormW) v = v * inv * (a.outNormW[c] + a.outNormOff);
        xr[c] = a.replace ? v : (xr[c] + a.resScale * v) * a.mul;
    }
}

/// The experts of amqe_moe_experts joined to the residual x: the weighted slots
/// (with topK 0, the mixture it made already),
/// then each norm that is given (RMS, no bias), the dense FFN's output and
/// x = (x + resScale · sum) · mul, or with replace x = sum.
AMQE_EXPORT int amqe_moe_finish(Engine* e, const float* slots, const float* wt, int topK, int hidden, int rows,
    const float* dense, const float* denseNormW, float denseNormOff, float denseNormEps,
    const float* routedNormW, float routedNormOff, float routedNormEps,
    const float* outNormW, float outNormOff, float outNormEps,
    float* x, float resScale, float mul, int replace)
{ AMQL_BIND_DEVICE();
    size_t smem = (size_t)hidden * sizeof(float);
    if (smem > 44 * 1024) return -101;
    MoeFinishArgs a{ slots, wt, topK, hidden, dense, denseNormW, denseNormOff, denseNormEps,
        routedNormW, routedNormOff, routedNormEps, outNormW, outNormOff, outNormEps, x, resScale, mul, replace };
    launch(moe_finish_kernel, rows, hidden >= 1024 ? 1024 : 256, smem, e->stream, a);
    return ok(cudaGetLastError());
}

// ── prompts: each expert's rows gathered, tensor-core GEMMs ───────────────
//
// The pairs of one expert are gathered into blocks of MOE_BLOCK rows (the last
// one padded with zeros), in BF16 like every other prompt activation. The
// experts in use are decoded to BF16 a few at a time into scratch that stays in
// L2, and one batched GEMM runs their blocks.

constexpr int MOE_BLOCK = 32;
// Expert weights as MXFP8 (E4M3 elements, E8M0 per 32): prompts only (amqe_moe_experts_paired).
constexpr int WT_MXFP8 = 4;

// x[block][row] = bf16(x of the pair there), zero past the block's last pair.
__global__ void moe_gather_kernel(const float* x, long long ldx, int xDiv, const int* order, const int* blocks, int k, __nv_bfloat16* out)
{
    pdl_enter();
    const int b = blockIdx.x, r = blockIdx.y;
    const int start = blocks[3 * b + 1], live = blocks[3 * b + 2];
    if (live == 0) return;   // past the last block of a plan made on the device
    __nv_bfloat16* o = out + ((long long)b * MOE_BLOCK + r) * k;
    const float* xr = r < live ? x + (long long)(order[start + r] / xDiv) * ldx : nullptr;
    for (int c = threadIdx.x; c < k; c += blockDim.x) o[c] = __float2bfloat16_rn(xr ? xr[c] : 0.f);
}

// The GLU of a block's raw products, as the down projection's BF16 input.
__global__ void moe_glu_kernel(const float* raw, int n, const int* blocks, const float* rowScale, int rowsPerExpert, int act, __nv_bfloat16* out)
{
    pdl_enter();
    const int b = blockIdx.x, r = blockIdx.y;
    if (blocks[3 * b + 2] == 0) return;
    const float* in = raw + ((long long)b * MOE_BLOCK + r) * 2 * n;
    __nv_bfloat16* o = out + ((long long)b * MOE_BLOCK + r) * n;
    const float* rs = rowScale ? rowScale + (long long)blocks[3 * b] * rowsPerExpert : nullptr;
    for (int c = threadIdx.x; c < n; c += blockDim.x)
    {
        float g = in[c], u = in[n + c];
        if (rs) { g *= rs[c]; u *= rs[n + c]; }
        o[c] = __float2bfloat16_rn(activate(g, act) * u);
    }
}

// The GLU of interleaved rows (gate 2c, up 2c + 1), each softcapped:
// cap(g) · sigmoid(g) · cap(u), with cap(v) = c · tanh(v / c).
__global__ void moe_glu_pairs_kernel(const float* raw, int n, const int* blocks, const float* rowScale, int rowsPerExpert,
                                     float gateCap, float upCap, __nv_bfloat16* out)
{
    pdl_enter();
    const int b = blockIdx.x, r = blockIdx.y;
    if (blocks[3 * b + 2] == 0) return;
    const float* in = raw + ((long long)b * MOE_BLOCK + r) * 2 * n;
    __nv_bfloat16* o = out + ((long long)b * MOE_BLOCK + r) * n;
    const float* rs = rowScale ? rowScale + (long long)blocks[3 * b] * rowsPerExpert : nullptr;
    for (int c = threadIdx.x; c < n; c += blockDim.x)
    {
        float g = in[2 * c], u = in[2 * c + 1];
        if (rs) { g *= rs[2 * c]; u *= rs[2 * c + 1]; }
        o[c] = __float2bfloat16_rn(tanhf(g / gateCap) * gateCap / (1.f + expf(-g)) * (tanhf(u / upCap) * upCap));
    }
}

// Each pair's output back in pair order.
__global__ void moe_scatter_kernel(const float* raw, int n, const int* order, const int* blocks, const float* rowScale, float* slots)
{
    pdl_enter();
    const int b = blockIdx.x, r = blockIdx.y;
    const int start = blocks[3 * b + 1], live = blocks[3 * b + 2];
    if (r >= live) return;
    const float* in = raw + ((long long)b * MOE_BLOCK + r) * n;
    float* o = slots + (long long)order[start + r] * n;
    const float* rs = rowScale ? rowScale + (long long)blocks[3 * b] * n : nullptr;
    for (int c = threadIdx.x; c < n; c += blockDim.x) o[c] = rs ? in[c] * rs[c] : in[c];
}

// The weights of the experts listed, 32 elements a thread. Element times block
// scale is exact in BF16, so the top half of the f32 is the value.
template <typename WT>
__global__ void moe_decode_kernel(const WT* w, const unsigned char* scales, const int* experts, long long elements, __nv_bfloat16* out)
{
    pdl_enter();
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 32;
    if (i >= elements) return;
    const long long at = (long long)experts[blockIdx.y] * elements + i;
    const uint4 packed = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const unsigned char*>(w) + (at >> 1)));
    const unsigned int words[4] = { packed.x, packed.y, packed.z, packed.w };
    const float s0 = fp4_block_scale(w, scales, at), s1 = fp4_block_scale(w, scales, at + 16);
    uint4* o = reinterpret_cast<uint4*>(out + (long long)blockIdx.y * elements + i);
    #pragma unroll
    for (int t = 0; t < 4; t++)
    {
        float v[8];
        decode8_e2m1(words[t], v);
        const float sc = t < 2 ? s0 : s1;
        unsigned int p[4];
        #pragma unroll
        for (int q = 0; q < 4; q++)
            p[q] = (__float_as_uint(v[2 * q + 1] * sc) & 0xffff0000u) | (__float_as_uint(v[2 * q] * sc) >> 16);
        o[t] = make_uint4(p[0], p[1], p[2], p[3]);
    }
}

// MXFP8 (E4M3 elements, an E8M0 exponent per 32), 32 elements a thread. Element
// times a power of two is exact in BF16.
__global__ void moe_decode_mxfp8_kernel(const unsigned char* w, const unsigned char* scales, const int* experts, long long elements, __nv_bfloat16* out)
{
    pdl_enter();
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 32;
    if (i >= elements) return;
    const long long at = (long long)experts[blockIdx.y] * elements + i;
    const uint4* q = reinterpret_cast<const uint4*>(w + at);
    const uint4 a = __ldg(q), c = __ldg(q + 1);
    const unsigned int words[8] = { a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w };
    const float s = e8m0_value(__ldg(scales + (at >> 5)));
    uint4* o = reinterpret_cast<uint4*>(out + (long long)blockIdx.y * elements + i);
    #pragma unroll
    for (int t = 0; t < 4; t++)
    {
        unsigned int p[4];
        #pragma unroll
        for (int h = 0; h < 2; h++)
        {
            const unsigned int wd = words[2 * t + h];
            __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wd & 0xffffu), __NV_E4M3);
            __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wd >> 16), __NV_E4M3);
            const float2 x0 = __half22float2(*reinterpret_cast<__half2*>(&lo)), x1 = __half22float2(*reinterpret_cast<__half2*>(&hi));
            p[2 * h] = (__float_as_uint(x0.y * s) & 0xffff0000u) | (__float_as_uint(x0.x * s) >> 16);
            p[2 * h + 1] = (__float_as_uint(x1.y * s) & 0xffff0000u) | (__float_as_uint(x1.x * s) >> 16);
        }
        o[t] = make_uint4(p[0], p[1], p[2], p[3]);
    }
}

static int moe_decode(Engine* e, const void* w, int type, const unsigned char* scales, const int* experts, int count, long long elements, __nv_bfloat16* out)
{
    dim3 grid((unsigned)((elements / 32 + 255) / 256), count);
    switch (type)
    {
        case 2: launch(moe_decode_kernel<Fp4Nv>, grid, 256, 0, e->stream, (const Fp4Nv*)w, scales, experts, elements, out); break;
        case 3: launch(moe_decode_kernel<Fp4Mx>, grid, 256, 0, e->stream, (const Fp4Mx*)w, scales, experts, elements, out); break;
        case WT_MXFP8: launch(moe_decode_mxfp8_kernel, grid, 256, 0, e->stream, (const unsigned char*)w, scales, experts, elements, out); break;
        default: return -100;
    }
    return ok(cudaGetLastError());
}

// ── FP4 experts straight from their packed weights ────────────────────────
//
// raw[block row][n] = Σk xb[block row][k] · W_expert[n][k], for every 32-row block
// of one expert's pairs: the weight tile is decoded into shared memory as BF16
// (element times block scale is exact there) and multiplied on the tensor cores.
// The weights are read once, at 4 bits, instead of decoded to a BF16 copy and
// read again. A CTA: one block's 32 rows by 64 columns, K in steps of 64.
constexpr int FG_N = 64, FG_K = 64, FG_PAD = 8;

template <typename WT>
__global__ void __launch_bounds__(128) moe_fp4_gemm_kernel(const unsigned char* w, const unsigned char* scales,
    const int* blocks, const __nv_bfloat16* xb, int n, int k, float* raw)
{
    pdl_enter();
    using namespace nvcuda;
    __shared__ __align__(32) __nv_bfloat16 xs[MOE_BLOCK][FG_K + FG_PAD];
    __shared__ __align__(32) __nv_bfloat16 ws[FG_N][FG_K + FG_PAD];
    const int b = blockIdx.y, n0 = blockIdx.x * FG_N, tid = threadIdx.x, warp = tid >> 5;
    if (blocks[3 * b + 2] == 0) return;   // past the last block of a plan made on the device
    const long long expertBase = (long long)blocks[3 * b] * n * k;
    const __nv_bfloat16* xrow = xb + (long long)b * MOE_BLOCK * k;
    // This thread's weight piece: 32 elements of one row.
    const int wr = tid >> 1, wc = (tid & 1) * 32;
    const long long wRow = expertBase + (long long)(n0 + wr) * k + wc;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.f);
    wmma::fill_fragment(acc[1], 0.f);
    for (int k0 = 0; k0 < k; k0 += FG_K)
    {
        // Activations: 32 x 64 BF16, two 16-byte pieces a thread.
        #pragma unroll
        for (int p = 0; p < 2; p++)
        {
            const int piece = tid + p * 128, r = piece >> 3, c = (piece & 7) * 8;
            *reinterpret_cast<uint4*>(&xs[r][c]) = __ldg(reinterpret_cast<const uint4*>(xrow + (long long)r * k + k0 + c));
        }
        // Weights: 32 packed elements a thread, decoded with their block scales.
        const long long at = wRow + k0;
        const uint4 packed = __ldg(reinterpret_cast<const uint4*>(w + (at >> 1)));
        const unsigned int words[4] = { packed.x, packed.y, packed.z, packed.w };
        const float s0 = fp4_block_scale((const WT*)nullptr, scales, at), s1 = fp4_block_scale((const WT*)nullptr, scales, at + 16);
        #pragma unroll
        for (int t = 0; t < 4; t++)
        {
            float v[8];
            decode8_e2m1(words[t], v);
            const float sc = t < 2 ? s0 : s1;
            unsigned int p[4];
            #pragma unroll
            for (int q = 0; q < 4; q++)
                p[q] = (__float_as_uint(v[2 * q + 1] * sc) & 0xffff0000u) | (__float_as_uint(v[2 * q] * sc) >> 16);
            *reinterpret_cast<uint4*>(&ws[wr][wc + 8 * t]) = make_uint4(p[0], p[1], p[2], p[3]);
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < FG_K; kk += 16)
        {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
            wmma::load_matrix_sync(bf, &ws[warp * 16][kk], FG_K + FG_PAD);
            #pragma unroll
            for (int m = 0; m < 2; m++)
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                wmma::load_matrix_sync(af, &xs[m * 16][kk], FG_K + FG_PAD);
                wmma::mma_sync(acc[m], af, bf, acc[m]);
            }
        }
        __syncthreads();
    }
    float* out = raw + (long long)b * MOE_BLOCK * n + n0 + warp * 16;
    wmma::store_matrix_sync(out, acc[0], n, wmma::mem_row_major);
    wmma::store_matrix_sync(out + 16LL * n, acc[1], n, wmma::mem_row_major);
}

// The same product, weight-stationary: a CTA takes a run of up to R blocks of
// one expert, so each weight tile is decoded once and serves every block of
// the run. The run's activation tiles and the weight tile sit in shared memory
// together; K in steps of 64 as before. At chunk rows where an expert holds
// several blocks this divides its weight traffic by the run length.
template <typename WT, int R>
__global__ void __launch_bounds__(128) moe_fp4_gemm_ws_kernel(const unsigned char* w, const unsigned char* scales,
    const int* blocks, const int* runs, const __nv_bfloat16* xb, int n, int k, float* raw)
{
    pdl_enter();
    using namespace nvcuda;
    __shared__ __align__(32) __nv_bfloat16 xs[R][MOE_BLOCK][FG_K + FG_PAD];
    __shared__ __align__(32) __nv_bfloat16 ws[FG_N][FG_K + FG_PAD];
    const int run = blockIdx.y, n0 = blockIdx.x * FG_N, tid = threadIdx.x, warp = tid >> 5;
    const int b0 = runs[2 * run], cnt = runs[2 * run + 1];
    if (cnt == 0) return;   // past the last run of a plan made on the device
    const long long expertBase = (long long)blocks[3 * b0] * n * k;
    const int wr = tid >> 1, wc = (tid & 1) * 32;
    const long long wRow = expertBase + (long long)(n0 + wr) * k + wc;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[R][2];
    #pragma unroll
    for (int r = 0; r < R; r++)
    {
        wmma::fill_fragment(acc[r][0], 0.f);
        wmma::fill_fragment(acc[r][1], 0.f);
    }
    for (int k0 = 0; k0 < k; k0 += FG_K)
    {
        // Activations: every block of the run, 32 x 64 BF16 each.
        #pragma unroll
        for (int r = 0; r < R; r++)
        {
            if (r >= cnt) break;
            const __nv_bfloat16* xrow = xb + (long long)(b0 + r) * MOE_BLOCK * k + k0;
            #pragma unroll
            for (int p = 0; p < 2; p++)
            {
                const int piece = tid + p * 128, rr = piece >> 3, c = (piece & 7) * 8;
                *reinterpret_cast<uint4*>(&xs[r][rr][c]) = __ldg(reinterpret_cast<const uint4*>(xrow + (long long)rr * k + c));
            }
        }
        // Weights: one tile, decoded once for the whole run.
        const long long at = wRow + k0;
        const uint4 packed = __ldg(reinterpret_cast<const uint4*>(w + (at >> 1)));
        const unsigned int words[4] = { packed.x, packed.y, packed.z, packed.w };
        const float s0 = fp4_block_scale((const WT*)nullptr, scales, at), s1 = fp4_block_scale((const WT*)nullptr, scales, at + 16);
        #pragma unroll
        for (int t = 0; t < 4; t++)
        {
            float v[8];
            decode8_e2m1(words[t], v);
            const float sc = t < 2 ? s0 : s1;
            unsigned int p[4];
            #pragma unroll
            for (int q = 0; q < 4; q++)
                p[q] = (__float_as_uint(v[2 * q + 1] * sc) & 0xffff0000u) | (__float_as_uint(v[2 * q] * sc) >> 16);
            *reinterpret_cast<uint4*>(&ws[wr][wc + 8 * t]) = make_uint4(p[0], p[1], p[2], p[3]);
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < FG_K; kk += 16)
        {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
            wmma::load_matrix_sync(bf, &ws[warp * 16][kk], FG_K + FG_PAD);
            #pragma unroll
            for (int r = 0; r < R; r++)
            {
                if (r >= cnt) break;
                #pragma unroll
                for (int m = 0; m < 2; m++)
                {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::load_matrix_sync(af, &xs[r][m * 16][kk], FG_K + FG_PAD);
                    wmma::mma_sync(acc[r][m], af, bf, acc[r][m]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < R; r++)
    {
        if (r >= cnt) break;
        float* out = raw + (long long)(b0 + r) * MOE_BLOCK * n + n0 + warp * 16;
        wmma::store_matrix_sync(out, acc[r][0], n, wmma::mem_row_major);
        wmma::store_matrix_sync(out + 16LL * n, acc[r][1], n, wmma::mem_row_major);
    }
}

// The same product with the weight reads coalesced. Reading 32 bytes of each of
// 64 rows a step, as above, gets ~114 GB/s from GB10's LPDDR5X; a warp reading
// whole 128-byte lines of a row gets ~240. So a load step here is 256 elements
// (128 bytes) of each row: eight threads a row, the packed words staged in
// shared memory with the step's block scales, then decoded and multiplied in
// four steps of 64 exactly as above, so the sums are the same. The next load
// step is in flight while those four run, and each 64-step's activations while
// the one before it runs. RUNS: a CTA takes a run of up to R
// blocks of one expert (weight-stationary); else one block, R 1.
constexpr int FG_KO = 256;               // a load step: 128 bytes of each weight row
constexpr int FG_RAW = FG_KO / 32 + 1;   // uint4 a staged row, one of padding against bank conflicts

template <typename WT> struct FgScales;
template <> struct FgScales<Fp4Nv>   // an E4M3 scale per 16: 16 bytes a row a load step
{
    using T = uint4;
    __device__ static float get(const unsigned char* row, int ch, int half) { return e4m3_value(row[2 * ch + half]); }
};
template <> struct FgScales<Fp4Mx>   // an E8M0 scale per 32: 8 bytes a row a load step
{
    using T = uint2;
    __device__ static float get(const unsigned char* row, int ch, int) { return e8m0_value(row[ch]); }
};

template <typename WT, int R, bool RUNS>
__global__ void __launch_bounds__(128) moe_fp4_gemm_co_kernel(const unsigned char* w, const unsigned char* scales,
    const int* blocks, const int* runs, const __nv_bfloat16* xb, int n, int k, float* raw)
{
    pdl_enter();
    using namespace nvcuda;
    using ST = typename FgScales<WT>::T;
    __shared__ __align__(32) __nv_bfloat16 xs[R][MOE_BLOCK][FG_K + FG_PAD];
    __shared__ __align__(32) __nv_bfloat16 ws[FG_N][FG_K + FG_PAD];
    __shared__ __align__(16) uint4 wraw[FG_N][FG_RAW];
    __shared__ __align__(16) unsigned char sc[FG_N][16];
    const int n0 = blockIdx.x * FG_N, tid = threadIdx.x, warp = tid >> 5;
    int b0, cnt;
    if (RUNS) { b0 = runs[2 * blockIdx.y]; cnt = runs[2 * blockIdx.y + 1]; if (cnt == 0) return; }
    else { b0 = blockIdx.y; cnt = 1; if (blocks[3 * b0 + 2] == 0) return; }   // past the last block of a device plan
    const long long rowBase = (long long)blocks[3 * b0] * n * k + (long long)n0 * k;   // element of tile row 0, k 0
    // Loads: rows lr + 16i, 16 bytes at chunk lc; the scales of row tid (tid < 64).
    const int lr = tid >> 3, lc = tid & 7;
    uint4 pk[4];
    ST ps;
    auto load = [&](int ko)
    {
        #pragma unroll
        for (int i = 0; i < 4; i++)
            pk[i] = __ldg(reinterpret_cast<const uint4*>(w + ((rowBase + (long long)(lr + 16 * i) * k + ko + lc * 32) >> 1)));
        if (tid < FG_N)
            ps = __ldg(reinterpret_cast<const ST*>(scales + (rowBase + (long long)tid * k + ko) / WTraits<WT>::block));
    };
    // Decode: row wr, 32 elements at half wh of each 64-step.
    const int wr = tid >> 1, wh = tid & 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[R][2];
    #pragma unroll
    for (int r = 0; r < R; r++)
    {
        wmma::fill_fragment(acc[r][0], 0.f);
        wmma::fill_fragment(acc[r][1], 0.f);
    }
    // Activations: rows xr0 and xr0 + 16 of each block, 8 at xc; a 64-step ahead in registers.
    const int xr0 = tid >> 3, xc = (tid & 7) * 8;
    uint4 xp[R][2];
    auto loadx = [&](int k0)
    {
        #pragma unroll
        for (int r = 0; r < R; r++)
        {
            if (r >= cnt) break;
            const __nv_bfloat16* xrow = xb + (long long)(b0 + r) * MOE_BLOCK * k + k0 + xc;
            xp[r][0] = __ldg(reinterpret_cast<const uint4*>(xrow + (long long)xr0 * k));
            xp[r][1] = __ldg(reinterpret_cast<const uint4*>(xrow + (long long)(xr0 + 16) * k));
        }
    };
    load(0);
    loadx(0);
    for (int ko = 0; ko < k; ko += FG_KO)
    {
        #pragma unroll
        for (int i = 0; i < 4; i++) wraw[lr + 16 * i][lc] = pk[i];
        if (tid < FG_N) *reinterpret_cast<ST*>(&sc[tid][0]) = ps;
        __syncthreads();
        if (ko + FG_KO < k) load(ko + FG_KO);
        #pragma unroll 1
        for (int s = 0; s < FG_KO / FG_K; s++)
        {
            const int k0 = ko + s * FG_K;
            #pragma unroll
            for (int r = 0; r < R; r++)
            {
                if (r >= cnt) break;
                *reinterpret_cast<uint4*>(&xs[r][xr0][xc]) = xp[r][0];
                *reinterpret_cast<uint4*>(&xs[r][xr0 + 16][xc]) = xp[r][1];
            }
            if (k0 + FG_K < k) loadx(k0 + FG_K);
            {
                const int ch = 2 * s + wh;
                const uint4 packed = wraw[wr][ch];
                const unsigned int words[4] = { packed.x, packed.y, packed.z, packed.w };
                const float s0 = FgScales<WT>::get(sc[wr], ch, 0), s1 = FgScales<WT>::get(sc[wr], ch, 1);
                #pragma unroll
                for (int t = 0; t < 4; t++)
                {
                    float v[8];
                    decode8_e2m1(words[t], v);
                    const float scl = t < 2 ? s0 : s1;
                    unsigned int q4[4];
                    #pragma unroll
                    for (int q = 0; q < 4; q++)
                        q4[q] = (__float_as_uint(v[2 * q + 1] * scl) & 0xffff0000u) | (__float_as_uint(v[2 * q] * scl) >> 16);
                    *reinterpret_cast<uint4*>(&ws[wr][wh * 32 + 8 * t]) = make_uint4(q4[0], q4[1], q4[2], q4[3]);
                }
            }
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < FG_K; kk += 16)
            {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                wmma::load_matrix_sync(bf, &ws[warp * 16][kk], FG_K + FG_PAD);
                #pragma unroll
                for (int r = 0; r < R; r++)
                {
                    if (r >= cnt) break;
                    #pragma unroll
                    for (int m = 0; m < 2; m++)
                    {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                        wmma::load_matrix_sync(af, &xs[r][m * 16][kk], FG_K + FG_PAD);
                        wmma::mma_sync(acc[r][m], af, bf, acc[r][m]);
                    }
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++)
    {
        if (r >= cnt) break;
        float* out = raw + (long long)(b0 + r) * MOE_BLOCK * n + n0 + warp * 16;
        wmma::store_matrix_sync(out, acc[r][0], n, wmma::mem_row_major);
        wmma::store_matrix_sync(out + 16LL * n, acc[r][1], n, wmma::mem_row_major);
    }
}

// AMQE_MOE_COALESCE=0: the 32-bytes-a-row kernels above.
static bool moe_coalesce_off()
{
    static int off = -1;
    if (off < 0) { const char* v = getenv("AMQE_MOE_COALESCE"); off = v && v[0] == '0' ? 1 : 0; }
    return off == 1;
}

// 0: done; -100: not a form or shape this kernel takes. runs/runCount/R describe
// the weight-stationary grouping (R 1: a CTA per block, the original kernel).
static bool moe_fp4_gemm_takes(int type, int n, int k)
{
    static int off = -1;   // AMQE_MOE_FP4_GEMM=0: the decode-then-cuBLAS path
    if (off < 0) { const char* v = getenv("AMQE_MOE_FP4_GEMM"); off = v && v[0] == '0' ? 1 : 0; }
    return !off && (type == 2 || type == 3) && n % FG_N == 0 && k % FG_K == 0;
}

// AMQE_MOE_WS=0: a CTA per block, not runs of an expert's blocks.
static bool moe_ws_off()
{
    static int off = -1;
    if (off < 0) { const char* v = getenv("AMQE_MOE_WS"); off = v && v[0] == '0' ? 1 : 0; }
    return off == 1;
}

static int moe_fp4_gemm(Engine* e, const void* w, int type, const unsigned char* scales, const int* blocks, int count,
                        const int* runs, int runCount, int R, const __nv_bfloat16* xb, int n, int k, float* raw)
{
    if (!moe_fp4_gemm_takes(type, n, k) || count < 1) return -100;
    // The coalesced kernels read a step's scales as one 16- or 8-byte word a row.
    const bool co = !moe_coalesce_off() && k % FG_KO == 0 && ((uintptr_t)scales & 15) == 0;
    if (co)
    {
        const unsigned char* wb = (const unsigned char*)w;
        if (R > 1 && runCount > 0)
        {
            const dim3 grid(n / FG_N, runCount);
            if (R == 2)
            {
                if (type == 2) launch(moe_fp4_gemm_co_kernel<Fp4Nv, 2, true>, grid, 128, 0, e->stream, wb, scales, blocks, runs, xb, n, k, raw);
                else launch(moe_fp4_gemm_co_kernel<Fp4Mx, 2, true>, grid, 128, 0, e->stream, wb, scales, blocks, runs, xb, n, k, raw);
            }
            else
            {
                if (type == 2) launch(moe_fp4_gemm_co_kernel<Fp4Nv, 4, true>, grid, 128, 0, e->stream, wb, scales, blocks, runs, xb, n, k, raw);
                else launch(moe_fp4_gemm_co_kernel<Fp4Mx, 4, true>, grid, 128, 0, e->stream, wb, scales, blocks, runs, xb, n, k, raw);
            }
            return ok(cudaGetLastError());
        }
        const dim3 grid(n / FG_N, count);
        if (type == 2) launch(moe_fp4_gemm_co_kernel<Fp4Nv, 1, false>, grid, 128, 0, e->stream, wb, scales, blocks, (const int*)nullptr, xb, n, k, raw);
        else launch(moe_fp4_gemm_co_kernel<Fp4Mx, 1, false>, grid, 128, 0, e->stream, wb, scales, blocks, (const int*)nullptr, xb, n, k, raw);
        return ok(cudaGetLastError());
    }
    if (R > 1 && runCount > 0)
    {
        const dim3 grid(n / FG_N, runCount);
        if (R == 2)
        {
            if (type == 2) launch(moe_fp4_gemm_ws_kernel<Fp4Nv, 2>, grid, 128, 0, e->stream, (const unsigned char*)w, scales, blocks, runs, xb, n, k, raw);
            else launch(moe_fp4_gemm_ws_kernel<Fp4Mx, 2>, grid, 128, 0, e->stream, (const unsigned char*)w, scales, blocks, runs, xb, n, k, raw);
        }
        else
        {
            if (type == 2) launch(moe_fp4_gemm_ws_kernel<Fp4Nv, 4>, grid, 128, 0, e->stream, (const unsigned char*)w, scales, blocks, runs, xb, n, k, raw);
            else launch(moe_fp4_gemm_ws_kernel<Fp4Mx, 4>, grid, 128, 0, e->stream, (const unsigned char*)w, scales, blocks, runs, xb, n, k, raw);
        }
        return ok(cudaGetLastError());
    }
    const dim3 grid(n / FG_N, count);
    if (type == 2) launch(moe_fp4_gemm_kernel<Fp4Nv>, grid, 128, 0, e->stream, (const unsigned char*)w, scales, blocks, xb, n, k, raw);
    else launch(moe_fp4_gemm_kernel<Fp4Mx>, grid, 128, 0, e->stream, (const unsigned char*)w, scales, blocks, xb, n, k, raw);
    return ok(cudaGetLastError());
}

struct MoePrompt   // scratch of the prompt path, grown as needed, and the side stream
{
    void* buf[5] = {};
    size_t bytes[5] = {};
    int* counts = nullptr;         // host, pinned
    char* table = nullptr;         // host, pinned: blocks, expert ids and GEMM pointers
    size_t tableBytes = 0;
    cudaStream_t side = nullptr, main = nullptr;   // amqe_side_begin
    cudaEvent_t fork = nullptr, join = nullptr;
    int inSide = 0;
    void* get(int i, size_t need)
    {
        if (need > bytes[i])
        {
            if (buf[i]) cudaFree(buf[i]);
            buf[i] = nullptr;
            bytes[i] = 0;
            amql_cache_yield(need);
            if (cudaMalloc(&buf[i], need) != cudaSuccess) return nullptr;
            bytes[i] = need;
        }
        return buf[i];
    }
};

void moe_prompt_free(Engine* e)
{
    route_scores_free(e);
    if (!e->moe) return;
    for (int i = 0; i < 5; i++) if (e->moe->buf[i]) cudaFree(e->moe->buf[i]);
    if (e->moe->counts) cudaFreeHost(e->moe->counts);
    if (e->moe->table) cudaFreeHost(e->moe->table);
    if (e->moe->side) { cudaStreamSynchronize(e->moe->side); cudaStreamDestroy(e->moe->side); }
    if (e->moe->fork) cudaEventDestroy(e->moe->fork);
    if (e->moe->join) cudaEventDestroy(e->moe->join);
    delete e->moe;
    e->moe = nullptr;
}

#ifndef MOE_DECODE_EXPERTS
#define MOE_DECODE_EXPERTS 8   // decoded at once
#endif

// ── the prompt's blocks planned on the device ─────────────────────────────
//
// The host path below downloads each expert's pair count and lays out the
// blocks and runs itself, which stops the stream once a layer. When both of an
// expert's products take the fused FP4 GEMM, the same layout is made here from
// the counts in device memory: a counting sort (moe_group_kernel's per-expert
// counts, an exclusive scan of pairs, blocks and runs, each expert's entries
// written at its offset). The kernels after it launch over the most blocks and
// runs the pairs can make and stop at the first empty one. The blocks, their
// order and the pairs in each are the host path's, so the results are too.

// Exclusive prefix of v over the block (blockDim a multiple of 32); *total, the sum.
__device__ __forceinline__ int block_scan_int(int v, int* sm, int* total)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    int inc = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        const int t = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += t;
    }
    __syncthreads();
    if (lane == 31) sm[warp] = inc;
    __syncthreads();
    if (warp == 0)
    {
        int s = lane < warps ? sm[lane] : 0;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            const int t = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += t;
        }
        if (lane < warps) sm[lane] = s;
        if (lane == 31) sm[32] = s;
    }
    __syncthreads();
    *total = sm[32];
    return (warp ? sm[warp - 1] : 0) + inc - v;
}

// blocks[3b] = expert, first entry of order, pairs (0 from the last block to maxBlocks);
// runs[2r] = first block, blocks (0 from the last run to maxRuns), runs of up to R
// blocks of one expert, R as the host path picks it but at most rCap.
__global__ void __launch_bounds__(1024) moe_plan_kernel(const int* counts, int experts, int rCap, int maxBlocks, int maxRuns,
    int* blocks, int* runs)
{
    pdl_enter();
    __shared__ int sm[33];
    const int per = (experts + blockDim.x - 1) / blockDim.x;
    const int e0 = min(experts, (int)threadIdx.x * per), e1 = min(experts, e0 + per);
    int pairs = 0, nb = 0, used = 0;
    for (int x = e0; x < e1; x++)
    {
        const int c = counts[x];
        pairs += c;
        nb += (c + MOE_BLOCK - 1) / MOE_BLOCK;
        used += c > 0;
    }
    int allPairs, allBlocks, allUsed, allRuns;
    int at = block_scan_int(pairs, sm, &allPairs);
    int b = block_scan_int(nb, sm, &allBlocks);
    block_scan_int(used, sm, &allUsed);
    int R = 1;
    if (rCap > 1 && allUsed > 0)
    {
        const int avg = (allBlocks + allUsed - 1) / allUsed;
        R = avg <= 1 ? 1 : avg <= 2 ? 2 : 4;
        if (R > rCap) R = rCap;
    }
    int nr = 0;
    for (int x = e0; x < e1; x++) nr += ((counts[x] + MOE_BLOCK - 1) / MOE_BLOCK + R - 1) / R;
    int r = block_scan_int(nr, sm, &allRuns);
    for (int x = e0; x < e1; x++)
    {
        const int c = counts[x];
        if (c == 0) continue;
        const int first = b, nbx = (c + MOE_BLOCK - 1) / MOE_BLOCK;
        for (int j = 0; j < c; j += MOE_BLOCK, b++)
        {
            blocks[3 * b] = x;
            blocks[3 * b + 1] = at + j;
            blocks[3 * b + 2] = c - j < MOE_BLOCK ? c - j : MOE_BLOCK;
        }
        for (int j = 0; j < nbx; j += R, r++)
        {
            runs[2 * r] = first + j;
            runs[2 * r + 1] = nbx - j < R ? nbx - j : R;
        }
        at += c;
    }
    for (int i = allBlocks + threadIdx.x; i < maxBlocks; i += blockDim.x)
    {
        blocks[3 * i] = 0; blocks[3 * i + 1] = 0; blocks[3 * i + 2] = 0;
    }
    for (int i = allRuns + threadIdx.x; i < maxRuns; i += blockDim.x)
    {
        runs[2 * i] = 0; runs[2 * i + 1] = 0;
    }
}

// AMQE_MOE_DEVICE_PLAN=0: the prompt's blocks laid out on the host (a stream sync a layer).
static int gMoeDevicePlan = -1;
static bool moe_device_plan_on()
{
    if (gMoeDevicePlan < 0) { const char* v = getenv("AMQE_MOE_DEVICE_PLAN"); gMoeDevicePlan = v && v[0] == '0' ? 0 : 1; }
    return gMoeDevicePlan == 1;
}

/// Sets whether routed prompts lay out their blocks on the device (1) or the host (0),
/// for every engine of the process; -1 leaves it. Returns what it was. For A/B tests.
AMQE_EXPORT int amqe_moe_device_plan(int on)
{
    const int was = moe_device_plan_on() ? 1 : 0;
    if (on == 0 || on == 1) gMoeDevicePlan = on;
    return was;
}

// ── W4A4: NVFP4 experts against NVFP4 activations ─────────────────────────
//
// A prompt chunk's expert products on the FP4 tensor cores: the activations are
// rounded to NVFP4 as well (E2M1 codes, an E4M3 scale per 16 values and an f32
// scale a row, amax / (6 · 448)), and mma.sync kind::mxf4nvf4 multiplies both at
// four bits, so nothing is widened to BF16 and an instruction covers 64 values of
// K. Each token is rounded once, not once a pair; the gate/up product gathers its
// rows from those planes by the pairs' order, and the down product's input is the
// GLU, rounded the same way as it is formed. The layout of the plan (blocks of 32
// rows of one expert, runs of up to R of them) and of the raw products are the
// A16 path's, so the scatter after them is unchanged.
//
// The instruction needs an architecture-specific build (sm_120a, sm_121a); other
// builds keep the A16 path. Rounding the activations is a change of numerics, so
// it is opt-in: AMQE_MOE_W4A4=1 takes it for chunks of AMQE_MOE_W4A4_FROM rows or
// more (1,024). The fragment and scale layouts follow basalt's NVFP4 expert GEMM
// (github.com/jesdga95/basalt, MIT), whose weights hold a 16-value block's codes
// in another order; here both operands keep the stored order (element 2j in the
// low nibble of byte j), which is the instruction's own K order.

#if !defined(AMQL_HIP) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define AMQL_FP4_MMA 1
#endif

constexpr int W4_N = 128;          // weight rows a CTA
constexpr int W4_KT = 128;         // values of K a stage: 64 code bytes a row
constexpr int W4_STAGES = 3;
constexpr int W4_BROW = 80;        // bytes a staged weight row (64 used): rows land on distinct banks
constexpr int W4_THREADS = 256;

template <int R> struct W4Layout
{
    static constexpr int rows = R * MOE_BLOCK;
    static constexpr int aCodes = rows * 64, aScales = rows * 8;
    static constexpr int bCodes = W4_N * W4_BROW, bScales = W4_N * 8;
    static constexpr int stage = aCodes + aScales + bCodes + bScales;
    static constexpr int smem = W4_STAGES * stage;
};

__global__ void w4a4_probe_kernel(int* out)
{
#if defined(AMQL_FP4_MMA)
    *out = 1;
#else
    *out = 0;
#endif
}

// Whether this build has the FP4 instruction for the current device (asked once).
static bool w4a4_built()
{
    static int built = -1;
    if (built < 0)
    {
        built = 0;
        int* d = nullptr;
        int h = 0;
        if (cudaMalloc(&d, sizeof(int)) == cudaSuccess)
        {
            w4a4_probe_kernel<<<1, 1>>>(d);
            if (cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess) built = h;
            cudaFree(d);
        }
        cudaGetLastError();
    }
    return built == 1;
}

static int gMoeW4a4 = -1;   // -1: AMQE_MOE_W4A4 decides (off unless 1)
static int moe_w4a4_from(bool shard = false)
{
    if (gMoeW4a4 < 0) { const char* v = getenv("AMQE_MOE_W4A4"); gMoeW4a4 = v && v[0] == '1' ? 1 : 0; }
    if (!shard && gMoeW4a4 != 1) return 0;
    static int from = -1;
    if (from < 0) { const char* v = getenv("AMQE_MOE_W4A4_FROM"); from = v ? atoi(v) : 1024; if (from < 1) from = 1024; }
    return from;
}

/// Sets whether prompt chunks run NVFP4 experts with NVFP4 activations (1) or 16-bit
/// ones (0), for every engine of the process; -1 leaves it. Returns what it was, or
/// -1 when this build or device has no FP4 instruction. For A/B tests.
AMQE_EXPORT int amqe_moe_w4a4(int on)
{ AMQL_BIND_DEVICE();
    const int was = moe_w4a4_from() > 0 ? 1 : 0;
    if (!w4a4_built()) return -1;
    if (on == 0 || on == 1) gMoeW4a4 = on;
    return was;
}

#if defined(AMQL_FP4_MMA)
__device__ __forceinline__ uint32_t w4_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void w4_cp16(void* dst, const void* src)
{ asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(w4_smem(dst)), "l"(src)); }
__device__ __forceinline__ void w4_cp8(void* dst, const void* src)
{ asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(w4_smem(dst)), "l"(src)); }
__device__ __forceinline__ void w4_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void w4_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

// c += A (16 rows x 64 values) · B (64 values x 8 weight rows), both E2M1 with a UE4M3 scale per 16.
__device__ __forceinline__ void w4_mma(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa, unsigned sfb)
{
    constexpr unsigned short id = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(id), "h"(id),
                   "r"(sfb), "h"(id), "h"(id));
}

__device__ __forceinline__ void w4_ldmatrix4(unsigned* r, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// Byte lb of a 64-byte staged activation row rr: the four 16-byte chunks rotate with
// the row, so the eight rows of an ldmatrix read distinct banks.
__device__ __forceinline__ int w4_swz(int rr, int lb) { return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15); }

// 16 values (times inv) as E2M1 codes, element 2j in the low nibble of byte j.
__device__ __forceinline__ uint2 w4_codes16(const float* v, float inv)
{
    uint32_t w[2] = { 0, 0 };
    #pragma unroll
    for (int j = 0; j < 8; j++)
    {
        unsigned short c;
        asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u16.u8 %0, t; }"
            : "=h"(c) : "f"(v[2 * j + 1] * inv), "f"(v[2 * j] * inv));
        w[j >> 2] |= (uint32_t)(c & 0xff) << (8 * (j & 3));
    }
    return make_uint2(w[0], w[1]);
}
#endif

// A row's 16-value block b as NVFP4: its scale byte, the codes, given the row's g.
// The row's values come from get(c) (c in [0, cols)).
template <typename Get>
__device__ __forceinline__ void w4_quant_row(Get get, int cols, float amax, unsigned char* codes, unsigned char* scales, float* gs)
{
#if defined(AMQL_FP4_MMA)
    const int lane = threadIdx.x & 31, nb = cols / 16;
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) *gs = g;
    const float rawInvG = g > 0.f ? 1.f / g : 0.f;
    const float invG = isfinite(rawInvG) ? rawInvG : 0.f;
    for (int b = lane; b < nb; b += 32)
    {
        float v[16];
        float m = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; j++) { v[j] = get(16 * b + j); m = fmaxf(m, fabsf(v[j])); }
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * invG * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const __half_raw hr = __nv_cvt_fp8_to_halfraw(sb, __NV_E4M3);
        const float sdg = __half2float(*reinterpret_cast<const __half*>(&hr)) * g;
        const float rawInv = sdg > 0.f ? 1.f / sdg : 0.f;
        const float inv = isfinite(rawInv) ? rawInv : 0.f;
        *reinterpret_cast<uint2*>(codes + 8 * b) = w4_codes16(v, inv);
        scales[b] = (unsigned char)sb;
    }
#endif
}

// Token rows of x as NVFP4 planes: codes [rows][cols / 2], scales [rows][cols / 16], gs [rows].
// A warp a row.
__global__ void __launch_bounds__(256) w4a4_quant_tokens_kernel(const float* x, long long ldx, int rows, int cols,
    unsigned char* codes, unsigned char* scales, float* gs)
{
    pdl_enter();
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float* xr = x + (long long)r * ldx;
    float amax = 0.f;
    for (int c = lane; c < cols; c += 32) amax = fmaxf(amax, fabsf(xr[c]));
    amax = warp_max(amax);
    w4_quant_row([&](int c) { return xr[c]; }, cols, amax, codes + (long long)r * (cols / 2), scales + (long long)r * (cols / 16), gs + r);
}

// TP activations use the same three planes as W4A4. One thread expands eight values.
__global__ void tp_expand_kernel(const unsigned* codes, const unsigned char* scales,
    const float* gs, float* dst, int cols, long long words)
{
    pdl_enter();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const __half_raw h = __nv_cvt_fp8_to_halfraw(scales[i / 2], __NV_E4M3);
    float scale = __half2float(*reinterpret_cast<const __half*>(&h)) * gs[i / (cols / 8)];
    float values[8];
    decode8_e2m1(codes[i], values);
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[8 * i + j] = values[j] * scale;
}

AMQE_EXPORT int amqe_tp_nvfp4(Engine* e, int enabled)
{
    AMQL_BIND_DEVICE();
    e->tpNvfp4 = enabled && w4a4_built();
    return e->tpNvfp4;
}

AMQE_EXPORT int amqe_tp_convert(Engine* e, unsigned char* packed, float* values, int rows, int cols, int pack)
{
    AMQL_BIND_DEVICE();
    if (!e->tpNvfp4 || cols <= 0 || cols % 64 || rows <= 0) return -1;
    long long count = (long long)rows * cols;
    auto* scales = packed + count / 2;
    auto* gs = reinterpret_cast<float*>(scales + count / 16);
    if (pack)
    {
        launch(w4a4_quant_tokens_kernel, (rows + 7) / 8, 256, 0, e->stream,
            values, (long long)cols, rows, cols, packed, scales, gs);
    }
    else
    {
        launch(tp_expand_kernel, (unsigned)((count / 8 + 255) / 256), 256, 0, e->stream,
            reinterpret_cast<const unsigned*>(packed), scales, gs, values, cols, count / 8);
    }
    return (int)cudaGetLastError();
}

// The GLU of each block row's gate/up products (the A16 path's glu kernels' arithmetic)
// as NVFP4 planes, a row per block row ([maxBlocks · 32][n / 2], [..][n / 16], gs);
// rows past a block's last pair are zero. A warp a row.
__global__ void __launch_bounds__(256) w4a4_glu_quant_kernel(const float* raw, int n, const int* blocks, int blockRows,
    const float* rowScale, int rowsPerExpert, int paired, int act, float gateCap, float upCap,
    unsigned char* codes, unsigned char* scales, float* gs)
{
    pdl_enter();
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= blockRows) return;
    const int b = row / MOE_BLOCK, r = row % MOE_BLOCK;
    unsigned char* co = codes + (long long)row * (n / 2);
    unsigned char* so = scales + (long long)row * (n / 16);
    if (r >= blocks[3 * b + 2])
    {
        for (int c = lane * 16; c < n / 2; c += 512) *reinterpret_cast<uint4*>(co + c) = make_uint4(0, 0, 0, 0);
        for (int c = lane; c < n / 16; c += 32) so[c] = 0;
        if (lane == 0) gs[row] = 0.f;
        return;
    }
    const float* in = raw + (long long)row * 2 * n;
    const float* rs = rowScale ? rowScale + (long long)blocks[3 * b] * rowsPerExpert : nullptr;
    auto glu = [&](int c) -> float
    {
        if (paired)
        {
            float g = in[2 * c], u = in[2 * c + 1];
            if (rs) { g *= rs[2 * c]; u *= rs[2 * c + 1]; }
            return tanhf(g / gateCap) * gateCap / (1.f + expf(-g)) * (tanhf(u / upCap) * upCap);
        }
        float g = in[c], u = in[n + c];
        if (rs) { g *= rs[c]; u *= rs[n + c]; }
        return activate(g, act) * u;
    };
    float amax = 0.f;
    for (int c = lane; c < n; c += 32) amax = fmaxf(amax, fabsf(glu(c)));
    amax = warp_max(amax);
    w4_quant_row(glu, n, amax, co, so, gs + row);
}

// raw[block row][n0 + c] = gs[row] · Σk A[row][k] · W[expert][n0 + c][k] over a run of up
// to R blocks of one expert (or one block, RUNS false). GATHER: a row's activations are
// its token's (order[pair] / topK) in the token planes; else the block row's own.
// A CTA: the run's rows by 128 weight rows, K 128 values a stage through a cp.async
// ring; warp w takes weight rows 16w..16w + 15 against every row of the run.
// DENSE: one matrix of n rows (n a multiple of 16) against topK token rows, the
// token planes' own rows in blocks of 32, R blocks a CTA (blocks, runs and order
// unused); token rows past topK and weight rows past n are read clamped and not stored.
// SCATTER: raw is the slots, a row a pair, and each live row goes to its pair's own
// (moe_scatter_kernel's work, rowScale as there), so the products are never written twice.
template <int R, bool RUNS, bool GATHER, bool DENSE = false, bool SCATTER = false>
__global__ void __launch_bounds__(W4_THREADS) w4a4_gemm_kernel(const unsigned char* w, const unsigned char* wScales,
    const int* blocks, const int* runs, const int* order, int topK,
    const unsigned char* aCodes, const unsigned char* aScales, const float* gs, int n, int k, float* raw, const float* rowScale)
{
    pdl_enter();
#if defined(AMQL_FP4_MMA)
    using L = W4Layout<R>;
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ int srcRow[L::rows];
    __shared__ float rowG[L::rows];
    __shared__ int pairOf[SCATTER ? L::rows : 1];   // -1: no pair in that row
    const int n0 = blockIdx.x * W4_N, tid = threadIdx.x;
    const int tokens = topK;   // DENSE: the token rows
    int b0, cnt;
    if (DENSE) { b0 = blockIdx.y * R; cnt = min(R, (tokens - b0 * MOE_BLOCK + MOE_BLOCK - 1) / MOE_BLOCK); if (cnt <= 0) return; }
    else if (RUNS) { b0 = runs[2 * blockIdx.y]; cnt = runs[2 * blockIdx.y + 1]; if (cnt == 0) return; }
    else { b0 = blockIdx.y; cnt = 1; if (blocks[3 * b0 + 2] == 0) return; }
    const int expert = DENSE ? 0 : blocks[3 * b0];
    if (tid < L::rows)
    {
        const int bi = tid / MOE_BLOCK, rr = tid % MOE_BLOCK;
        int src;
        if (DENSE) src = min((b0 + (bi < cnt ? bi : 0)) * MOE_BLOCK + rr, tokens - 1);
        else if (bi >= cnt) src = GATHER ? order[blocks[3 * b0 + 1]] / topK : b0 * MOE_BLOCK;   // never stored
        else if (!GATHER) src = (b0 + bi) * MOE_BLOCK + rr;
        else
        {
            const int start = blocks[3 * (b0 + bi) + 1], live = blocks[3 * (b0 + bi) + 2];
            src = order[start + (rr < live ? rr : 0)] / topK;
        }
        srcRow[tid] = src;
        if (SCATTER) pairOf[tid] = bi < cnt && rr < blocks[3 * (b0 + bi) + 2] ? order[blocks[3 * (b0 + bi) + 1] + rr] : -1;
        rowG[tid] = gs[src];
    }
    __syncthreads();
    const int liveRows = cnt * MOE_BLOCK;
    const long long wRow0 = (long long)expert * n + n0;   // the tile's first weight row
    const unsigned char* wc = w + wRow0 * (k / 2);
    const unsigned char* ws = wScales + wRow0 * (k / 16);
    const int nkt = k / W4_KT;

    auto stageAt = [&](int s) { return smem + s * L::stage; };
    auto load = [&](int s, int kt)
    {
        unsigned char* st = stageAt(s);
        unsigned char* sa = st;
        unsigned char* saS = st + L::aCodes;
        unsigned char* sb = saS + L::aScales;
        unsigned char* sbS = sb + L::bCodes;
        // Activations: the live rows' 64 code bytes (four 16-byte chunks) and 8 scale bytes.
        for (int i = tid; i < liveRows * 4; i += W4_THREADS)
        {
            const int row = i >> 2, ch = i & 3;
            w4_cp16(sa + row * 64 + w4_swz(row, ch * 16), aCodes + (long long)srcRow[row] * (k / 2) + kt * 64 + ch * 16);
        }
        if (tid < liveRows) w4_cp8(saS + tid * 8, aScales + (long long)srcRow[tid] * (k / 16) + kt * 8);
        // Weights: 128 rows of 64 code bytes and 8 scale bytes (past n: the last row again).
        #pragma unroll
        for (int i = tid; i < W4_N * 4; i += W4_THREADS)
        {
            const int row = i >> 2, ch = i & 3;
            const int wr = DENSE ? min(row, n - 1 - n0) : row;
            w4_cp16(sb + row * W4_BROW + ch * 16, wc + (long long)wr * (k / 2) + kt * 64 + ch * 16);
        }
        if (tid < W4_N) w4_cp8(sbS + tid * 8, ws + (long long)(DENSE ? min(tid, n - 1 - n0) : tid) * (k / 16) + kt * 8);
    };

    const int lane = tid & 31, warp = tid >> 5, group = lane >> 2, tig = lane & 3;
    const int aRow = (lane & 7) + (((lane >> 3) & 1) << 3), aCol = (lane >> 4) * 16;
    const int sfaRow = ((lane & 1) << 3) | (lane >> 2);
    const int mTiles = 2 * cnt;   // m16 tiles holding live blocks
    float acc[2 * R][2][4];
    #pragma unroll
    for (int i = 0; i < 2 * R; i++)
        #pragma unroll
        for (int t = 0; t < 2; t++)
            #pragma unroll
            for (int q = 0; q < 4; q++) acc[i][t][q] = 0.f;

    #pragma unroll
    for (int s = 0; s < W4_STAGES - 1; s++)
    {
        if (s < nkt) load(s, s);
        w4_commit();
    }
    for (int kt = 0; kt < nkt; kt++)
    {
        w4_wait<W4_STAGES - 2>();
        __syncthreads();
        if (kt + W4_STAGES - 1 < nkt) load((kt + W4_STAGES - 1) % W4_STAGES, kt + W4_STAGES - 1);
        w4_commit();
        const unsigned char* st = stageAt(kt % W4_STAGES);
        const unsigned char* sa = st;
        const unsigned char* saS = st + L::aCodes;
        const unsigned char* sb = saS + L::aScales;
        const unsigned char* sbS = sb + L::bCodes;
        #pragma unroll
        for (int s = 0; s < 2; s++)
        {
            unsigned b0r[2], b1r[2], sbr[2];
            #pragma unroll
            for (int t = 0; t < 2; t++)
            {
                const int sr = warp * 16 + t * 8 + group;
                const unsigned char* p = sb + sr * W4_BROW + s * 32;
                b0r[t] = *reinterpret_cast<const uint32_t*>(p + 4 * tig);
                b1r[t] = *reinterpret_cast<const uint32_t*>(p + 16 + 4 * tig);
                const unsigned v = *reinterpret_cast<const uint32_t*>(sbS + sr * 8 + 4 * s) & 0x7f7f7f7fu;
                sbr[t] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);   // the NaN code as zero
            }
            #pragma unroll
            for (int mt = 0; mt < 2 * R; mt++)
            {
                if (mt >= mTiles) break;
                unsigned af[4];
                const int row = mt * 16 + aRow;
                w4_ldmatrix4(af, w4_smem(sa + row * 64 + w4_swz(row, s * 32 + aCol)));
                const unsigned asc = *reinterpret_cast<const uint32_t*>(saS + (mt * 16 + sfaRow) * 8 + 4 * s);
                #pragma unroll
                for (int t = 0; t < 2; t++) w4_mma(acc[mt][t], af, b0r[t], b1r[t], asc, sbr[t]);
            }
        }
    }
    w4_wait<0>();
    #pragma unroll
    for (int mt = 0; mt < 2 * R; mt++)
    {
        if (mt >= mTiles) break;
        #pragma unroll
        for (int h = 0; h < 2; h++)
        {
            const int row = mt * 16 + group + 8 * h;
            if (DENSE && b0 * MOE_BLOCK + row >= tokens) continue;
            const float g = rowG[row];
            if (SCATTER)
            {
                const int pair = pairOf[row];
                if (pair < 0) continue;
                const int c0 = n0 + warp * 16 + 2 * tig;
                float* o = raw + (long long)pair * n + c0;
                #pragma unroll
                for (int t = 0; t < 2; t++)
                {
                    float2 v = make_float2(acc[mt][t][2 * h] * g, acc[mt][t][2 * h + 1] * g);
                    if (rowScale)
                    {
                        const float2 rs = *reinterpret_cast<const float2*>(rowScale + (long long)expert * n + c0 + 8 * t);
                        v.x *= rs.x;
                        v.y *= rs.y;
                    }
                    *reinterpret_cast<float2*>(o + 8 * t) = v;
                }
                continue;
            }
            float* out = raw + ((long long)b0 * MOE_BLOCK + row) * n + n0 + warp * 16 + 2 * tig;
            #pragma unroll
            for (int t = 0; t < 2; t++)
                if (!DENSE || n0 + warp * 16 + 8 * t < n)
                    *reinterpret_cast<float2*>(out + 8 * t) = make_float2(acc[mt][t][2 * h] * g, acc[mt][t][2 * h + 1] * g);
        }
    }
#endif
}

template <int R, bool RUNS, bool GATHER, bool DENSE = false, bool SCATTER = false>
static void launch_w4a4_gemm(Engine* e, dim3 grid, const unsigned char* w, const unsigned char* wScales, const int* blocks,
    const int* runs, const int* order, int topK, const unsigned char* aCodes, const unsigned char* aScales, const float* gs,
    int n, int k, float* raw, const float* rowScale = nullptr)
{
    static bool set = false;
    if (!set)
    {
        cudaFuncSetAttribute(w4a4_gemm_kernel<R, RUNS, GATHER, DENSE, SCATTER>, cudaFuncAttributeMaxDynamicSharedMemorySize, W4Layout<R>::smem);
        set = true;
    }
    launch(w4a4_gemm_kernel<R, RUNS, GATHER, DENSE, SCATTER>, grid, W4_THREADS, W4Layout<R>::smem, e->stream,
        w, wScales, blocks, runs, order, topK, aCodes, aScales, gs, n, k, raw, rowScale);
}

template <bool GATHER, bool SCATTER = false>
static void w4a4_gemm(Engine* e, int R, const unsigned char* w, const unsigned char* wScales, const int* blocks, int maxBlocks,
    const int* runs, int maxRuns, const int* order, int topK, const unsigned char* aCodes, const unsigned char* aScales,
    const float* gs, int n, int k, float* raw, const float* rowScale = nullptr)
{
    if (R == 4) launch_w4a4_gemm<4, true, GATHER, false, SCATTER>(e, dim3(n / W4_N, maxRuns), w, wScales, blocks, runs, order, topK, aCodes, aScales, gs, n, k, raw, rowScale);
    else if (R == 2) launch_w4a4_gemm<2, true, GATHER, false, SCATTER>(e, dim3(n / W4_N, maxRuns), w, wScales, blocks, runs, order, topK, aCodes, aScales, gs, n, k, raw, rowScale);
    else launch_w4a4_gemm<1, false, GATHER, false, SCATTER>(e, dim3(n / W4_N, maxBlocks), w, wScales, blocks, runs, order, topK, aCodes, aScales, gs, n, k, raw, rowScale);
}

// Whether a chunk's experts take the W4A4 path: NVFP4 both, K and N in whole stages and
// tiles, 16-byte aligned weights and scales, enough rows.
static bool w4a4_takes(Engine* e, int guType, int dType, const void* gateUp, const unsigned char* guScales, const void* down,
    const unsigned char* dScales, int hidden, int inter, int tokens)
{
    const int from = moe_w4a4_from(e->tpNvfp4 != 0);
    if (from <= 0 || tokens < from || guType != 2 || dType != 2) return false;
    if (hidden % W4_KT != 0 || inter % W4_KT != 0 || hidden % W4_N != 0 || (2 * inter) % W4_N != 0) return false;
    auto aligned = [](const void* p) { return ((uintptr_t)p & 15) == 0; };
    if (!aligned(gateUp) || !aligned(guScales) || !aligned(down) || !aligned(dScales)) return false;
    return w4a4_built();
}

// ── dense projections at four bits both sides ─────────────────────────────
//
// A prompt chunk's dense NVFP4 projection (attention, the Gated DeltaNet's) on the same
// kernel, the matrix one "expert" and the chunk's tokens its blocks: the activations
// rounded once to NVFP4 (as the experts' are), the weights read as stored, no BF16
// copy. Opt-in like the experts: AMQE_DENSE_W4A4=1, from AMQE_DENSE_W4A4_FROM rows (1,024).

static int gDenseW4a4 = -1;   // -1: AMQE_DENSE_W4A4 decides (off unless 1)
static thread_local int tDenseW4a4Rows = 0;   // > 0: this thread's passes, whatever the process says
static int dense_w4a4_from(bool shard = false)
{
    if (tDenseW4a4Rows > 0) return tDenseW4a4Rows;
    if (gDenseW4a4 < 0) { const char* v = getenv("AMQE_DENSE_W4A4"); gDenseW4a4 = v && v[0] == '1' ? 1 : 0; }
    if (!shard && gDenseW4a4 != 1) return 0;
    static int from = -1;
    if (from < 0) { const char* v = getenv("AMQE_DENSE_W4A4_FROM"); from = v ? atoi(v) : 1024; if (from < 9) from = 1024; }
    return from;
}

/// Sets whether prompt chunks run dense NVFP4 projections with NVFP4 activations (1) or
/// 16-bit ones (0), for every engine of the process; -1 leaves it. Returns what it was,
/// or -1 when this build or device has no FP4 instruction.
AMQE_EXPORT int amqe_dense_w4a4(int on)
{ AMQL_BIND_DEVICE();
    const int was = dense_w4a4_from() > 0 ? 1 : 0;
    if (!w4a4_built()) return -1;
    if (on == 0 || on == 1) gDenseW4a4 = on;
    return was;
}

/// Passes the calling thread makes from here on run dense NVFP4 projections of `rows` rows or
/// more with NVFP4 activations, whatever the process and other threads do; 0 ends that.
/// Returns what it was, or -1, with nothing changed, when this build or device has no FP4 instruction.
AMQE_EXPORT int amqe_dense_w4a4_rows(int rows)
{ AMQL_BIND_DEVICE();
    if (!w4a4_built()) return -1;
    const int was = tDenseW4a4Rows;
    tDenseW4a4Rows = rows > 0 ? rows : 0;
    return was;
}

size_t w4a4_dense_scratch(int rows, int k)
{
    auto up16 = [](size_t b) { return (b + 15) & ~(size_t)15; };
    return up16((size_t)rows * (k / 2)) + up16((size_t)rows * (k / 16)) + up16((size_t)rows * 4);
}

bool w4a4_dense_takes(Engine* e, int wType, const void* w, const unsigned char* wScales, int n, int k, int rows)
{
    const int from = dense_w4a4_from(e->tpNvfp4 != 0);
    if (from <= 0 || rows < from || wType != 2 || k % W4_KT != 0 || n % 16 != 0 || n < 16) return false;
    if (((uintptr_t)w & 15) != 0 || ((uintptr_t)wScales & 15) != 0) return false;
    return w4a4_built();
}

/// raw[r][j] = Σk x[r][k] · W[j][k] with x rounded to NVFP4 by rows (W's tensor scales
/// not applied); scratch holds w4a4_dense_scratch(rows, k) bytes.
int w4a4_dense(Engine* e, const void* w, const unsigned char* wScales, int n, int k,
    const float* x, int ldx, int rows, float* raw, void* scratch)
{
    auto up16 = [](size_t b) { return (b + 15) & ~(size_t)15; };
    unsigned char* codes = (unsigned char*)scratch;
    unsigned char* scales = codes + up16((size_t)rows * (k / 2));
    float* gs = (float*)(scales + up16((size_t)rows * (k / 16)));
    launch(w4a4_quant_tokens_kernel, (rows + 7) / 8, 256, 0, e->stream, x, (long long)ldx, rows, k, codes, scales, gs);
    const dim3 grid((n + W4_N - 1) / W4_N, (rows + 4 * MOE_BLOCK - 1) / (4 * MOE_BLOCK));
    launch_w4a4_gemm<4, true, false, true>(e, grid, (const unsigned char*)w, wScales, nullptr, nullptr, nullptr, rows,
        codes, scales, gs, n, k, raw);
    return ok(cudaGetLastError());
}

// The W4A4 products over a plan already laid out (blk, runs; runs of up to rCap blocks).
static int moe_experts_w4a4(Engine* e, MoePrompt& m,
    const void* gateUp, const unsigned char* guScales, const float* guRowScale,
    const void* down, const unsigned char* dScales, const float* dRowScale,
    int hidden, int inter, int act, const float* x, int ldx, int topK, int pairs, const int* order,
    const int* blk, int maxBlocks, const int* runs, int maxRuns, int rCap, float* raw, float* slots,
    int paired, float gateCap, float upCap)
{
    const int tokens = pairs / topK;
    const size_t blockRows = (size_t)maxBlocks * MOE_BLOCK;
    auto up16 = [](size_t b) { return (b + 15) & ~(size_t)15; };
    const size_t tCodes = up16((size_t)tokens * (hidden / 2)), tScales = up16((size_t)tokens * (hidden / 16)), tG = up16((size_t)tokens * 4);
    const size_t gCodes = up16(blockRows * (inter / 2)), gScales = up16(blockRows * (inter / 16)), gG = up16(blockRows * 4);
    auto* base = (unsigned char*)m.get(4, tCodes + tScales + tG + gCodes + gScales + gG);
    if (!base) return -2;
    unsigned char* tc = base;
    unsigned char* ts = tc + tCodes;
    float* tg = (float*)(ts + tScales);
    unsigned char* gc = (unsigned char*)tg + tG;
    unsigned char* gsc = gc + gCodes;
    float* gg = (float*)(gsc + gScales);
    launch(w4a4_quant_tokens_kernel, (tokens + 7) / 8, 256, 0, e->stream, x, (long long)ldx, tokens, hidden, tc, ts, tg);
    const int R = rCap >= 4 ? 4 : rCap >= 2 ? 2 : 1;
    w4a4_gemm<true>(e, R, (const unsigned char*)gateUp, guScales, blk, maxBlocks, runs, maxRuns, order, topK, tc, ts, tg, 2 * inter, hidden, raw);
    launch(w4a4_glu_quant_kernel, (unsigned)((blockRows + 7) / 8), 256, 0, e->stream, (const float*)raw, inter, blk, (int)blockRows,
        guRowScale, 2 * inter, paired, act, gateCap, upCap, gc, gsc, gg);
    w4a4_gemm<false, true>(e, R, (const unsigned char*)down, dScales, blk, maxBlocks, runs, maxRuns, order, topK, gc, gsc, gg, hidden, inter, slots, dRowScale);
    return ok(cudaGetLastError());
}

// The device-planned prompt path: both products on the fused FP4 GEMM. 1: not taken
// (the caller runs the host path).
static int moe_experts_prompt_device(Engine* e, MoePrompt& m,
    const void* gateUp, int guType, const unsigned char* guScales, const float* guRowScale,
    const void* down, int dType, const unsigned char* dScales, const float* dRowScale,
    int experts, int hidden, int inter, int act,
    const float* x, int ldx, int topK, int pairs, const int* order, const int* counts, float* slots,
    int paired, float gateCap, float upCap)
{
    if (!moe_device_plan_on() || !moe_fp4_gemm_takes(guType, 2 * inter, hidden) || !moe_fp4_gemm_takes(dType, hidden, inter)) return 1;
    // The most blocks: Σ ceil(c / 32) over the experts in use is at most (pairs + 31 · used) / 32.
    const long long usedMost = experts < pairs ? experts : pairs;
    const int maxBlocks = (int)(((long long)pairs + (MOE_BLOCK - 1) * usedMost) / MOE_BLOCK), maxRuns = maxBlocks;
    if (maxBlocks < 1) return 1;
    // The run kernel's R is fixed at launch: the most rows per expert can ask for
    // (pairs per expert past two blocks' worth: 4). The plan's runs are never longer.
    const int rCap = moe_ws_off() ? 1 : (long long)pairs > 2LL * MOE_BLOCK * experts ? 4 : 2;
    const size_t rowsAll = (size_t)maxBlocks * MOE_BLOCK;
    const size_t inCols = hidden > inter ? hidden : inter, outCols = hidden > 2 * inter ? hidden : 2 * inter;
    const bool w4 = w4a4_takes(e, guType, dType, gateUp, guScales, down, dScales, hidden, inter, pairs / topK);
    auto* raw = (float*)m.get(1, rowsAll * (w4 ? 2 * inter : outCols) * sizeof(float));   // w4: down writes the slots
    auto* plan = (int*)m.get(3, (size_t)(3 * maxBlocks + 2 * maxRuns) * sizeof(int));
    if (!raw || !plan) return -2;
    int* blk = plan;
    int* runs = plan + 3 * maxBlocks;
    launch(moe_plan_kernel, 1, 1024, 0, e->stream, counts, experts, rCap, maxBlocks, maxRuns, blk, runs);
    if (w4)
        return moe_experts_w4a4(e, m, gateUp, guScales, guRowScale, down, dScales, dRowScale, hidden, inter, act, x, ldx, topK, pairs,
            order, blk, maxBlocks, runs, maxRuns, rCap, raw, slots, paired, gateCap, upCap);
    auto* xb = (__nv_bfloat16*)m.get(0, rowsAll * inCols * sizeof(__nv_bfloat16));
    if (!xb) return -2;
    const dim3 grid(maxBlocks, MOE_BLOCK);
    launch(moe_gather_kernel, grid, 256, 0, e->stream, x, (long long)ldx, topK, order, (const int*)blk, hidden, xb);
    int rc = moe_fp4_gemm(e, gateUp, guType, guScales, blk, maxBlocks, runs, rCap > 1 ? maxRuns : 0, rCap, xb, 2 * inter, hidden, raw);
    if (rc) return rc;
    if (paired) launch(moe_glu_pairs_kernel, grid, 256, 0, e->stream, (const float*)raw, inter, (const int*)blk, guRowScale, 2 * inter, gateCap, upCap, xb);
    else launch(moe_glu_kernel, grid, 256, 0, e->stream, (const float*)raw, inter, (const int*)blk, guRowScale, 2 * inter, act, xb);
    rc = moe_fp4_gemm(e, down, dType, dScales, blk, maxBlocks, runs, rCap > 1 ? maxRuns : 0, rCap, xb, hidden, inter, raw);
    if (rc) return rc;
    launch(moe_scatter_kernel, grid, 256, 0, e->stream, (const float*)raw, hidden, order, (const int*)blk, dRowScale, slots);
    return ok(cudaGetLastError());
}

static int moe_experts_prompt(Engine* e,
    const void* gateUp, int guType, const unsigned char* guScales, const float* guRowScale,
    const void* down, int dType, const unsigned char* dScales, const float* dRowScale,
    int experts, int hidden, int inter, int act,
    const float* x, int ldx, int topK, int pairs, int* order, int* groups, float* slots,
    int paired = 0, float gateCap = 0.f, float upCap = 0.f)
{
    if (!e->moe) e->moe = new MoePrompt();
    MoePrompt& m = *e->moe;
    const int onDevice = moe_experts_prompt_device(e, m, gateUp, guType, guScales, guRowScale, down, dType, dScales, dRowScale,
        experts, hidden, inter, act, x, ldx, topK, pairs, order, groups, slots, paired, gateCap, upCap);
    if (onDevice != 1) return onDevice;
    if (!m.counts && cudaMallocHost(&m.counts, 4096 * sizeof(int)) != cudaSuccess) return -2;
    // How many pairs each expert has is the host's to know: it shapes the GEMMs.
    if (cudaMemcpyAsync(m.counts, groups, experts * sizeof(int), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return -3;
    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -3;
    int blocks = 0, used = 0;
    for (int x0 = 0; x0 < experts; x0++)
    {
        blocks += (m.counts[x0] + MOE_BLOCK - 1) / MOE_BLOCK;
        used += m.counts[x0] > 0;
    }
    // Runs of up to R blocks of one expert: the weight-stationary GEMM decodes
    // a weight tile once and serves every block of its run. R follows the
    // average blocks an expert holds (AMQE_MOE_WS=0: a CTA per block, as before).
    int R = 1, runCount = blocks;
    if (!moe_ws_off() && used > 0)
    {
        const int avg = (blocks + used - 1) / used;
        R = avg <= 1 ? 1 : avg <= 2 ? 2 : 4;
        if (R > 1)
        {
            runCount = 0;
            for (int x0 = 0; x0 < experts; x0++)
            {
                if (m.counts[x0] == 0) continue;
                const int nb = (m.counts[x0] + MOE_BLOCK - 1) / MOE_BLOCK;
                runCount += (nb + R - 1) / R;
            }
        }
    }
    // Host table: blocks [3 ints], used experts' ids, the GEMM pointers, then the runs.
    size_t ints = (size_t)(3 * blocks + used) * sizeof(int);
    ints = (ints + 15) & ~(size_t)15;
    const size_t bytes = ints + (size_t)6 * blocks * sizeof(void*) + (R > 1 ? (size_t)2 * runCount * sizeof(int) : 0);
    if (bytes > m.tableBytes)
    {
        if (m.table) cudaFreeHost(m.table);
        m.table = nullptr;
        m.tableBytes = 0;
        if (cudaMallocHost(&m.table, bytes * 2) != cudaSuccess) return -2;
        m.tableBytes = bytes * 2;
    }
    const long long guElems = 2LL * inter * hidden, dElems = (long long)hidden * inter;
    const long long most = guElems > dElems ? guElems : dElems;
    const size_t rowsAll = (size_t)blocks * MOE_BLOCK;
    const size_t inCols = hidden > inter ? hidden : inter, outCols = hidden > 2 * inter ? hidden : 2 * inter;
    auto* xb = (__nv_bfloat16*)m.get(0, rowsAll * inCols * sizeof(__nv_bfloat16));
    auto* raw = (float*)m.get(1, rowsAll * outCols * sizeof(float));
    auto* wb = (__nv_bfloat16*)m.get(2, (size_t)MOE_DECODE_EXPERTS * most * sizeof(__nv_bfloat16));
    auto* table = (char*)m.get(3, bytes);
    if (!xb || !raw || !wb || !table) return -2;
    int* hb = (int*)m.table;
    int* ids = hb + 3 * blocks;
    void** ptrs = (void**)(m.table + ints);
    void** pa = ptrs, **pb = ptrs + blocks, **pc = ptrs + 2 * blocks;             // gate and up
    void** qa = ptrs + 3 * blocks, **qb = ptrs + 4 * blocks, **qc = ptrs + 5 * blocks;   // down
    int b = 0, at = 0, u = 0;
    int firstBlock[4097];
    for (int x0 = 0; x0 < experts; x0++)
    {
        const int c = m.counts[x0];
        if (c == 0) continue;
        firstBlock[u] = b;
        ids[u] = x0;
        for (int j = 0; j < c; j += MOE_BLOCK, b++)
        {
            hb[3 * b] = x0;
            hb[3 * b + 1] = at + j;
            hb[3 * b + 2] = c - j < MOE_BLOCK ? c - j : MOE_BLOCK;
            const int slot = u % MOE_DECODE_EXPERTS;
            pa[b] = guType >= 2 ? (void*)(wb + slot * guElems) : (void*)((const __nv_bfloat16*)gateUp + (long long)x0 * guElems);
            pb[b] = xb + (size_t)b * MOE_BLOCK * hidden;
            pc[b] = raw + (size_t)b * MOE_BLOCK * 2 * inter;
            qa[b] = dType >= 2 ? (void*)(wb + slot * dElems) : (void*)((const __nv_bfloat16*)down + (long long)x0 * dElems);
            qb[b] = xb + (size_t)b * MOE_BLOCK * inter;
            qc[b] = raw + (size_t)b * MOE_BLOCK * hidden;
        }
        at += c;
        u++;
    }
    firstBlock[u] = b;
    const size_t runsAt = ints + (size_t)6 * blocks * sizeof(void*);
    if (R > 1)
    {
        auto* runsHost = (int*)(m.table + runsAt);
        int rn = 0;
        for (int u0 = 0; u0 < used; u0++)
        {
            for (int j = firstBlock[u0]; j < firstBlock[u0 + 1]; j += R)
            {
                runsHost[2 * rn] = j;
                runsHost[2 * rn + 1] = firstBlock[u0 + 1] - j < R ? firstBlock[u0 + 1] - j : R;
                rn++;
            }
        }
    }
    if (cudaMemcpyAsync(table, m.table, bytes, cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return -3;
    const int* blk = (const int*)table;
    const int* idd = blk + 3 * blocks;
    void** dev = (void**)(table + ints);
    const int* runsDev = (const int*)(table + runsAt);
    const float one = 1.f, zero = 0.f;
    const dim3 grid(blocks, MOE_BLOCK);
    launch(moe_gather_kernel, grid, 256, 0, e->stream, x, (long long)ldx, topK, order, blk, hidden, xb);
    int fused = moe_fp4_gemm(e, gateUp, guType, guScales, blk, blocks, runsDev, runCount, R, xb, 2 * inter, hidden, raw);
    if (fused != 0 && fused != -100) return fused;
    for (int u0 = 0; fused != 0 && u0 < used; u0 += MOE_DECODE_EXPERTS)
    {
        const int n = used - u0 < MOE_DECODE_EXPERTS ? used - u0 : MOE_DECODE_EXPERTS;
        if (guType >= 2) { int rc = moe_decode(e, gateUp, guType, guScales, idd + u0, n, guElems, wb); if (rc) return rc; }
        const int f = firstBlock[u0], count = firstBlock[u0 + n] - f;
        auto st = cublasGemmBatchedEx(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * inter, MOE_BLOCK, hidden, &one,
            (const void* const*)(dev + f), CUDA_R_16BF, hidden, (const void* const*)(dev + blocks + f), CUDA_R_16BF, hidden,
            &zero, (void* const*)(dev + 2 * blocks + f), CUDA_R_32F, 2 * inter, count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
    }
    if (paired) launch(moe_glu_pairs_kernel, grid, 256, 0, e->stream, raw, inter, blk, guRowScale, 2 * inter, gateCap, upCap, xb);
    else launch(moe_glu_kernel, grid, 256, 0, e->stream, raw, inter, blk, guRowScale, 2 * inter, act, xb);
    fused = moe_fp4_gemm(e, down, dType, dScales, blk, blocks, runsDev, runCount, R, xb, hidden, inter, raw);
    if (fused != 0 && fused != -100) return fused;
    for (int u0 = 0; fused != 0 && u0 < used; u0 += MOE_DECODE_EXPERTS)
    {
        const int n = used - u0 < MOE_DECODE_EXPERTS ? used - u0 : MOE_DECODE_EXPERTS;
        if (dType >= 2) { int rc = moe_decode(e, down, dType, dScales, idd + u0, n, dElems, wb); if (rc) return rc; }
        const int f = firstBlock[u0], count = firstBlock[u0 + n] - f;
        auto st = cublasGemmBatchedEx(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, hidden, MOE_BLOCK, inter, &one,
            (const void* const*)(dev + 3 * blocks + f), CUDA_R_16BF, inter, (const void* const*)(dev + 4 * blocks + f), CUDA_R_16BF, inter,
            &zero, (void* const*)(dev + 5 * blocks + f), CUDA_R_32F, hidden, count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
    }
    launch(moe_scatter_kernel, grid, 256, 0, e->stream, raw, hidden, order, blk, dRowScale, slots);
    return ok(cudaGetLastError());
}

// ── a branch beside the main stream ───────────────────────────────────────
//
// In a decode step a layer's dense FFN and its experts read the same residual and
// neither needs the other: the dense one runs on a side stream, forked from the
// main one and joined again before the two are summed. A captured graph holds
// them as parallel branches.

AMQE_EXPORT int amqe_side_begin(Engine* e)
{ AMQL_BIND_DEVICE();
    if (!e->moe) e->moe = new MoePrompt();
    MoePrompt& m = *e->moe;
    if (m.inSide) return -100;
    if (!m.side)
    {
        if (amql_serving_stream(&m.side) != cudaSuccess) return -1;
        if (cudaEventCreateWithFlags(&m.fork, cudaEventDisableTiming) != cudaSuccess) return -1;
        if (cudaEventCreateWithFlags(&m.join, cudaEventDisableTiming) != cudaSuccess) return -1;
    }
    int r = ok(cudaEventRecord(m.fork, e->stream));
    if (!r) r = ok(cudaStreamWaitEvent(m.side, m.fork, 0));
    if (r) return r;
    m.main = e->stream;
    e->stream = m.side;
    m.inSide = 1;
    return 0;
}

/// Back to the main stream, which runs on beside what the side one was given.
AMQE_EXPORT int amqe_side_end(Engine* e)
{ AMQL_BIND_DEVICE();
    if (!e->moe || !e->moe->inSide) return -100;
    MoePrompt& m = *e->moe;
    int r = ok(cudaEventRecord(m.join, m.side));
    e->stream = m.main;
    m.inSide = 0;
    return r;
}

/// The main stream waits for the side one.
AMQE_EXPORT int amqe_side_join(Engine* e) { AMQL_BIND_DEVICE(); return ok(cudaStreamWaitEvent(e->stream, e->moe->join, 0)); }

/// slots[pair] = each of a row's topK gated experts over x: amqe_moe_finish weighs
/// and joins them. A few rows (decode) are mixed here: slots[row] is then the
/// weighted sum and *mixed is 1. gateUp: [experts x 2·inter] rows of hidden (an expert's gate
/// rows, then its up rows); down: [experts x hidden] rows of inter. Scratch: order
/// and groups [3 x (pairs + experts)] ints, glu [pairs x inter] floats. Prompts (BF16,
/// enough rows) run on tensor cores; decode, and prompts kept at f32, on the f32 kernels.
static int moe_experts(Engine* e,
    const void* gateUp, int guType, const unsigned char* guScales, const float* guRowScale,
    const void* down, int dType, const unsigned char* dScales, const float* dRowScale,
    int experts, int hidden, int inter, int topK, int act,
    const float* x, int ldx, int rows, const int* idx, const float* wt,
    int* order, int* groups, float* glu, float* slots, int* mixed, bool skip);

AMQE_EXPORT int amqe_moe_experts(Engine* e,
    const void* gateUp, int guType, const unsigned char* guScales, const float* guRowScale,
    const void* down, int dType, const unsigned char* dScales, const float* dRowScale,
    int experts, int hidden, int inter, int topK, int act,
    const float* x, int ldx, int rows, const int* idx, const float* wt,
    int* order, int* groups, float* glu, float* slots, int* mixed)
{ AMQL_BIND_DEVICE();
    return moe_experts(e, gateUp, guType, guScales, guRowScale, down, dType, dScales, dRowScale,
        experts, hidden, inter, topK, act, x, ldx, rows, idx, wt, order, groups, glu, slots, mixed, false);
}

/// amqe_moe_experts where a pair may have no expert (index -1, weight 0: amqe_moe_route_covered): those
/// pairs are skipped, not computed.
AMQE_EXPORT int amqe_moe_experts_some(Engine* e,
    const void* gateUp, int guType, const unsigned char* guScales, const float* guRowScale,
    const void* down, int dType, const unsigned char* dScales, const float* dRowScale,
    int experts, int hidden, int inter, int topK, int act,
    const float* x, int ldx, int rows, const int* idx, const float* wt,
    int* order, int* groups, float* glu, float* slots, int* mixed)
{ AMQL_BIND_DEVICE();
    return moe_experts(e, gateUp, guType, guScales, guRowScale, down, dType, dScales, dRowScale,
        experts, hidden, inter, topK, act, x, ldx, rows, idx, wt, order, groups, glu, slots, mixed, true);
}

// A pair's expert as this node's stack numbers it: e - first when e is one of its
// count experts, -1 (skipped) otherwise.
__global__ void moe_local_kernel(const int* idx, int pairs, int first, int count, int* local)
{
    pdl_enter();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const int e = idx[i] - first;
    local[i] = e >= 0 && e < count ? e : -1;
}

/// amqe_moe_experts over a node's share of a layer's experts (tensor parallelism):
/// its stack holds experts [first, first + experts) of the layer's, and idx/wt are the
/// coordinator's selection over all of them. Pairs of other experts are skipped, not
/// computed: their slots are zero (with *mixed, a row's mixture is over its own pairs
/// alone, zero when it has none). local: [rows x topK] ints of scratch, the selection
/// re-based. The weights are the selection's own, so amqe_moe_finish over the slots
/// gives this node's part of the mixture.
AMQE_EXPORT int amqe_moe_experts_range(Engine* e,
    const void* gateUp, int guType, const unsigned char* guScales, const float* guRowScale,
    const void* down, int dType, const unsigned char* dScales, const float* dRowScale,
    int experts, int first, int hidden, int inter, int topK, int act,
    const float* x, int ldx, int rows, const int* idx, const float* wt, int* local,
    int* order, int* groups, float* glu, float* slots, int* mixed)
{ AMQL_BIND_DEVICE();
    const int pairs = rows * topK;
    if (pairs < 1 || experts < 1 || first < 0) return -100;
    launch(moe_local_kernel, (pairs + 255) / 256, 256, 0, e->stream, idx, pairs, first, experts, local);
    int rc = ok(cudaGetLastError());
    if (rc) return rc;
    return moe_experts(e, gateUp, guType, guScales, guRowScale, down, dType, dScales, dRowScale,
        experts, hidden, inter, topK, act, x, ldx, rows, local, wt, order, groups, glu, slots, mixed, true);
}

static int moe_experts(Engine* e,
    const void* gateUp, int guType, const unsigned char* guScales, const float* guRowScale,
    const void* down, int dType, const unsigned char* dScales, const float* dRowScale,
    int experts, int hidden, int inter, int topK, int act,
    const float* x, int ldx, int rows, const int* idx, const float* wt,
    int* order, int* groups, float* glu, float* slots, int* mixed, bool skip)
{
    *mixed = 0;
    if ((guType >= 2 && (hidden % 32 != 0 || !guScales)) || (dType >= 2 && (inter % 32 != 0 || !dScales))) return -100;
    const int pairs = rows * topK;
    static int from = -1;   // AMQE_MOE_GEMM_FROM: rows from which a prompt takes the tensor cores
    if (from < 0) { const char* v = getenv("AMQE_MOE_GEMM_FROM"); from = v ? atoi(v) : 64; if (from < 2) from = 64; }
    // Skipping: only the pairs of the node's own experts get slots, so the others are zero.
    auto zero = [&]() { return skip ? ok(cudaMemsetAsync(slots, 0, (size_t)pairs * hidden * sizeof(float), e->stream)) : 0; };
    if (rows >= from && !e->prefillF32 && experts <= 4096 && guType != 1 && dType != 1 && hidden % 8 == 0 && inter % 8 == 0)
    {
        // A chunk longer than one grouping holds runs as pieces of rows, each its own pass.
        // At four bits both sides the pieces are grouped as one, which reads the experts once.
        const int most = moe_group_rows(experts);
        const bool whole = rows > most && w4a4_takes(e, guType, dType, gateUp, guScales, down, dScales, hidden, inter, rows) &&
            moe_device_plan_on() && launch_moe_group_pieces(e, idx, rows, topK, experts, order, groups);
        if (rows > most && !whole)
        {
            const int pieces = (rows + most - 1) / most, step = (rows + pieces - 1) / pieces;
            for (int r0 = 0; r0 < rows; r0 += step)
            {
                const int n = rows - r0 < step ? rows - r0 : step;
                const long long p0 = (long long)r0 * topK;
                int rc = moe_experts(e, gateUp, guType, guScales, guRowScale, down, dType, dScales, dRowScale,
                    experts, hidden, inter, topK, act, x + (long long)r0 * ldx, ldx, n, idx + p0, wt + p0,
                    order, groups, glu, slots + p0 * hidden, mixed, skip);
                if (rc) return rc;
            }
            return 0;
        }
        int rc = whole ? ok(cudaGetLastError()) : launch_moe_group(e, idx, rows, topK, experts, 0, 0, order, groups);
        if (!rc) rc = zero();
        if (rc) return rc;
        return moe_experts_prompt(e, gateUp, guType, guScales, guRowScale, down, dType, dScales, dRowScale,
            experts, hidden, inter, act, x, ldx, topK, pairs, order, groups, slots);
    }
    {
        // A chunk longer than one grouping on this path (a prompt kept at f32, or one under AMQE_MOE_GEMM_FROM)
        // runs as pieces of rows, as the tensor-core path above does: a row's experts read nothing of the other
        // rows, so the pieces give the same slots. The pieces differ by at most one row, so each is more than half
        // a grouping (at least 16 rows), never a step's few rows that mix their slots here.
        const int most = moe_group_rows(experts);
        if (rows > most)
        {
            const int pieces = (rows + most - 1) / most;
            for (int i = 0; i < pieces; i++)
            {
                const int r0 = (int)((long long)rows * i / pieces), r1 = (int)((long long)rows * (i + 1) / pieces);
                const long long p0 = (long long)r0 * topK;
                int pieceMixed = 0;
                int rc = moe_experts(e, gateUp, guType, guScales, guRowScale, down, dType, dScales, dRowScale,
                    experts, hidden, inter, topK, act, x + (long long)r0 * ldx, ldx, r1 - r0, idx + p0, wt + p0,
                    order, groups, glu, slots + p0 * hidden, &pieceMixed, skip);
                if (rc) return rc;
                if (pieceMixed) return -100;   // cannot happen with pieces this long; never mix some rows and not others
            }
            *mixed = 0;
            return 0;
        }
    }
    int R, rwUp, rwDown;
    moe_shape(rows, hidden, 1, &R, &rwUp);
    moe_shape(rows, inter, 0, &R, &rwDown);
    {
        // A step's few rows on the tensor cores: slots[pair] unweighted, so not mixed here.
        MoeGemvArgs a{ gateUp, guScales, guRowScale, inter, hidden, 2 * inter, x, ldx, topK, nullptr, groups, idx, glu, act, 1 };
        if (launch_moe_tc(e, guType, a, rows, pairs))
        {
            int rc = ok(cudaGetLastError());
            if (!rc) rc = zero();
            if (rc) return rc;
            MoeGemvArgs b{ down, dScales, dRowScale, hidden, inter, hidden, glu, inter, 1, nullptr, groups, idx, slots, ACT_NONE, 0 };
            if (launch_moe_tc(e, dType, b, rows, pairs)) return ok(cudaGetLastError());
            int rd, unused;
            moe_shape(1, inter, 0, &unused, &rd);
            return moe_gemv(e, dType, b, 1, rd, pairs, skip);
        }
    }
    int count = pairs;
    if (R > 1)
    {
        int most = (pairs + R - 1) / R + experts;
        if (count > most) count = most;
        int rc = launch_moe_group(e, idx, rows, topK, experts, R, count, order, groups);
        if (rc) return rc;
    }
    const int* ord = R > 1 ? order : nullptr;
    MoeGemvArgs a{ gateUp, guScales, guRowScale, inter, hidden, 2 * inter, x, ldx, topK, ord, groups, idx, glu, act, 1 };
    int rc = moe_gemv(e, guType, a, R, rwUp, count, skip);
    if (rc) return rc;
    if (rows <= 8 && topK <= 64)   // the mix holds a row's slots in registers and shared memory: up to 64
    {
        MoeMixArgs mixArgs{ down, dScales, dRowScale, hidden, inter, topK, glu, idx, wt, slots };
        switch (dType)
        {
            case 0: launch_moe_mix<__nv_bfloat16>(e, mixArgs, rows, skip); break;
            case 1: launch_moe_mix<float>(e, mixArgs, rows, skip); break;
            case 2: launch_moe_mix<Fp4Nv>(e, mixArgs, rows, skip); break;
            case 3: launch_moe_mix<Fp4Mx>(e, mixArgs, rows, skip); break;
            default: return -100;
        }
        *mixed = 1;
        return ok(cudaGetLastError());
    }
    rc = zero();
    if (rc) return rc;
    MoeGemvArgs b{ down, dScales, dRowScale, hidden, inter, hidden, glu, inter, 1, ord, groups, idx, slots, ACT_NONE, 0 };
    return moe_gemv(e, dType, b, R, rwDown, count, skip);
}

/// A prompt's experts on the tensor cores, for gate and up rows interleaved
/// (gate 2c, up 2c + 1) and each softcapped (a softcapped GLU): slots[pair] = the
/// expert's output for that pair, unweighted. guType and dType: 0 BF16, 2 NVFP4,
/// 3 MXFP4, 4 MXFP8; a row scale is [experts x rows], or null. Scratch as for
/// amqe_moe_experts. -100: not a shape or mode this path takes (the caller runs
/// its own kernels), as with prompts kept at f32.
AMQE_EXPORT int amqe_moe_experts_paired(Engine* e,
    const void* gateUp, int guType, const unsigned char* guScales, const float* guRowScale,
    const void* down, int dType, const unsigned char* dScales, const float* dRowScale,
    int experts, int hidden, int inter, int topK, float gateCap, float upCap,
    const float* x, int ldx, int rows, const int* idx, int* order, int* groups, float* slots)
{ AMQL_BIND_DEVICE();
    auto takes = [](int t) { return t == 0 || t == 2 || t == 3 || t == WT_MXFP8; };
    if (e->prefillF32 || experts > 4096 || !takes(guType) || !takes(dType) || hidden % 32 != 0 || inter % 32 != 0) return -100;
    if ((guType != 0 && !guScales) || (dType != 0 && !dScales)) return -100;
    const int most = moe_group_rows(experts);
    if (rows > most)
    {
        for (int r0 = 0; r0 < rows; r0 += most)
        {
            const int n = rows - r0 < most ? rows - r0 : most;
            const long long p0 = (long long)r0 * topK;
            int rc = amqe_moe_experts_paired(e, gateUp, guType, guScales, guRowScale, down, dType, dScales, dRowScale,
                experts, hidden, inter, topK, gateCap, upCap, x + (long long)r0 * ldx, ldx, n, idx + p0, order, groups, slots + p0 * hidden);
            if (rc) return rc;
        }
        return 0;
    }
    int rc = launch_moe_group(e, idx, rows, topK, experts, 0, 0, order, groups);
    if (rc) return rc;
    return moe_experts_prompt(e, gateUp, guType, guScales, guRowScale, down, dType, dScales, dRowScale,
        experts, hidden, inter, ACT_NONE, x, ldx, topK, rows * topK, order, groups, slots, 1, gateCap, upCap);
}

/// A decode step's experts (rows <= 8) for gate and up rows interleaved and
/// softcapped: glu[pair] = the softcapped GLU of the pair's expert,
/// then slots[pair] = its down projection, unweighted (the caller weighs and
/// sums them). A warp takes several short down rows of one pair, which suits
/// narrow experts (1,152 wide, say) better than amqe_moe_experts' mix. guType
/// and dType: 0 BF16, 1 f32, 2 NVFP4, 3 MXFP4, 4 MXFP8; a row scale is
/// [experts x rows] or null. glu: [rows x topK x inter], slots [rows x topK x hidden].
AMQE_EXPORT int amqe_moe_experts_paired_step(Engine* e,
    const void* gateUp, int guType, const unsigned char* guScales, const float* guRowScale,
    const void* down, int dType, const unsigned char* dScales, const float* dRowScale,
    int experts, int hidden, int inter, int topK, float gateCap, float upCap,
    const float* x, int ldx, int rows, const int* idx, float* glu, float* slots)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || rows > 8 || guType < 0 || guType > 4 || dType < 0 || dType > 4) return -100;
    if ((guType >= 2 && (hidden % 32 != 0 || !guScales)) || (dType >= 2 && (inter % 32 != 0 || !dScales))) return -100;
    int R, rw;
    moe_shape(rows, hidden, 1, &R, &rw);
    if (R != 1) return -100;
    MoeGemvArgs a{ gateUp, guScales, guRowScale, inter, hidden, 2 * inter, x, ldx, topK, nullptr, nullptr, idx, glu, ACT_NONE, 1, gateCap, upCap };
    const dim3 grid((inter + 8 * rw - 1) / (8 * rw), rows * topK);
    auto up = [&](auto tag) {
        using WT = decltype(tag);
        if (rw == 1) launch(moe_gemv_kernel<WT, 1, 1, true, true>, grid, 256, 0, e->stream, a);
        else launch(moe_gemv_kernel<WT, 1, 4, true, true>, grid, 256, 0, e->stream, a);
    };
    switch (guType)
    {
        case 0: up(__nv_bfloat16{}); break;
        case 1: up(float{}); break;
        case 2: up(Fp4Nv{}); break;
        case 3: up(Fp4Mx{}); break;
        default: up(Fp8Mx{}); break;
    }
    int rd;
    moe_shape(rows, inter, 0, &R, &rd);
    MoeGemvArgs b{ down, dScales, dRowScale, hidden, inter, hidden, glu, inter, 1, nullptr, nullptr, idx, slots, ACT_NONE, 0, 0.f, 0.f };
    return moe_gemv(e, dType, b, 1, rd, rows * topK);
}

// y = (y + scale · b) · mul: the residual join of a layer that scales what it passes on.
__global__ void add_scaled_mul_kernel(float* y, const float* b, float scale, float mul, long long count)
{
    pdl_enter();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < count) y[i] = (y[i] + scale * b[i]) * mul;
}

AMQE_EXPORT int amqe_add_scaled_mul(Engine* e, float* y, const float* b, float scale, float mul, long long count)
{ AMQL_BIND_DEVICE();
    launch(add_scaled_mul_kernel, (unsigned)((count + 255) / 256), 256, 0, e->stream, y, b, scale, mul, count);
    return ok(cudaGetLastError());
}

// ── calibration: each expert's Gram ───────────────────────────────────────

__global__ void moe_gram_gather_kernel(const float* x, long long ldx, int xDiv, const int* order, const float* wt, int k, float* out)
{
    pdl_enter();
    const int pair = order[blockIdx.x];
    const float w = wt[pair];
    const float* xr = x + (long long)(pair / xDiv) * ldx;
    for (int c = threadIdx.x; c < k; c += blockDim.x) out[(long long)blockIdx.x * k + c] = xr[c] * w;
}

/// h[expert] += Xᵀ X over the rows routed to it, each scaled by its routing weight
/// (what its error is scaled by too). x: [pairs / xDiv x ldx]; h: [experts x k x k];
/// tmp: [pairs x k] floats; rows: host, the rows each expert had are added to it.
AMQE_EXPORT int amqe_moe_gram(Engine* e, const int* idx, const float* wt, int rows, int topK, int experts,
    const float* x, int ldx, int xDiv, int k, int* order, int* groups, float* tmp, float* h, long long* rowsOf)
{ AMQL_BIND_DEVICE();
    const int most = moe_group_rows(experts);
    if (rows > most)
    {
        // The Grams are sums over rows: pieces of rows add up to the whole.
        for (int r0 = 0; r0 < rows; r0 += most)
        {
            const int n = rows - r0 < most ? rows - r0 : most;
            const long long p0 = (long long)r0 * topK;
            int rc = amqe_moe_gram(e, idx + p0, wt + p0, n, topK, experts, x + (p0 / xDiv) * ldx, ldx, xDiv, k, order, groups, tmp, h, rowsOf);
            if (rc) return rc;
        }
        return 0;
    }
    int rc = launch_moe_group(e, idx, rows, topK, experts, 0, 0, order, groups);
    if (rc) return rc;
    int counts[4096];
    if (experts > 4096) return -100;
    if (cudaMemcpyAsync(counts, groups, experts * sizeof(int), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return -3;
    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -3;
    launch(moe_gram_gather_kernel, rows * topK, 256, 0, e->stream, x, (long long)ldx, xDiv, order, wt, k, tmp);
    const float one = 1.f;
    int at = 0;
    for (int g = 0; g < experts; g++)
    {
        const int c = counts[g];
        if (c == 0) continue;
        auto st = cublasSgemm(e->blas, CUBLAS_OP_N, CUBLAS_OP_T, k, k, c, &one, tmp + (size_t)at * k, k, tmp + (size_t)at * k, k,
            &one, h + (size_t)g * k * k, k);
        if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
        rowsOf[g] += c;
        at += c;
    }
    return ok(cudaGetLastError());
}

// x = (x + resScale · rmsnorm(b)) · mul: a post norm and the residual join in one.
__global__ void __launch_bounds__(1024) norm_join_kernel(float* x, const float* b, int hidden, const float* w, float off, float eps,
    float resScale, float mul)
{
    pdl_enter();
    __shared__ float red[32];
    const int r = blockIdx.x;
    const float* br = b + (long long)r * hidden;
    float* xr = x + (long long)r * hidden;
    float ss = 0.f;
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) ss += br[c] * br[c];
    const float inv = rsqrtf(block_sum(ss, red) / hidden + eps);
    for (int c = threadIdx.x; c < hidden; c += blockDim.x)
        xr[c] = (xr[c] + resScale * (br[c] * inv * (w[c] + off))) * mul;
}

AMQE_EXPORT int amqe_norm_join(Engine* e, float* x, const float* b, int rows, int hidden, const float* w, float off, float eps,
    float resScale, float mul)
{ AMQL_BIND_DEVICE();
    launch(norm_join_kernel, rows, hidden >= 1024 ? 1024 : 256, 0, e->stream, x, b, hidden, w, off, eps, resScale, mul);
    return ok(cudaGetLastError());
}

// ── a pass's picked experts gathered from host memory ──────────────────────
// A layer whose expert stack lives in pinned host memory mapped into the device
// (GpuEngine.HostExperts.cs) reads its picked experts over the bus. The expert
// kernels read them with too few loads in flight to fill the bus; these two
// kernels copy them first into a device buffer, at the bus's rate, and the expert
// kernels then run on that buffer as a stack of `pairs` experts.

// The distinct experts of the pass in order of first appearance: slotExpert[s] is
// the expert slot s holds (-1 past the last), local[p] the slot of pair p. One block;
// pairs is a decode step's or a short verify's (rows x topK, well under 1024).
__global__ void moe_slots_kernel(const int* idx, int pairs, int* local, int* slotExpert)
{
    pdl_enter();
    if (threadIdx.x != 0) return;
    int count = 0;
    for (int p = 0; p < pairs; p++)
    {
        const int e = idx[p];
        if (e < 0) { local[p] = -1; continue; }   // a pair with no expert (amqe_moe_route_covered)
        int s = -1;
        for (int q = 0; q < count; q++)
        {
            if (slotExpert[q] == e) { s = q; break; }
        }
        if (s < 0) { s = count++; slotExpert[s] = e; }
        local[p] = s;
    }
    for (int q = count; q < pairs; q++) slotExpert[q] = -1;
}

// Copies each slot's expert: part k (packed elements, block scales, row scales) is
// bytes[k] per expert, at src[k] + e * bytes[k] into dst[k] + slot * bytes[k].
// blockIdx.y is the slot; blocks along x stride its bytes. Each thread keeps four
// 16-byte loads in flight before it stores, the loads that fill the bus.
struct MoeGatherParts { const unsigned char* src[3]; unsigned char* dst[3]; long long bytes[3]; };

__global__ void __launch_bounds__(256) moe_expert_gather_kernel(MoeGatherParts parts, const int* slotExpert)
{
    pdl_enter();
    const int e = slotExpert[blockIdx.y];
    if (e < 0) return;
    for (int k = 0; k < 3; k++)
    {
        const long long n = parts.bytes[k];
        if (n == 0) continue;
        const unsigned char* s = parts.src[k] + (long long)e * n;
        unsigned char* d = parts.dst[k] + (long long)blockIdx.y * n;
        if (n % 16 != 0)
        {
            // An expert not a whole number of 16-byte vectors: its later experts are not aligned to them.
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) d[i] = s[i];
            continue;
        }
        const long long vecs = n / 16;
        const uint4* s4 = (const uint4*)s;
        uint4* d4 = (uint4*)d;
        const long long stride = (long long)gridDim.x * blockDim.x;
        long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        for (; i + 3 * stride < vecs; i += 4 * stride)
        {
            uint4 a = s4[i], b = s4[i + stride], c = s4[i + 2 * stride], f = s4[i + 3 * stride];
            d4[i] = a; d4[i + stride] = b; d4[i + 2 * stride] = c; d4[i + 3 * stride] = f;
        }
        for (; i < vecs; i += stride) d4[i] = s4[i];
    }
}

/// The distinct experts of a pass's pairs into slots (see moe_slots_kernel):
/// local [pairs] and slotExpert [pairs] ints of device scratch.
AMQE_EXPORT int amqe_moe_slots(Engine* e, const int* idx, int pairs, int* local, int* slotExpert)
{ AMQL_BIND_DEVICE();
    if (pairs < 1) return -100;
    launch(moe_slots_kernel, 1, 32, 0, e->stream, idx, pairs, local, slotExpert);
    return ok(cudaGetLastError());
}

/// Copies the experts slotExpert names (up to `slots` of them) from a stack's three
/// parts — src0 packed elements, src1 block scales, src2 row scales, each bytesK per
/// expert, a part of 0 bytes skipped — into dst0..2 slot by slot. Every pointer may be
/// mapped host memory or device memory. Captured in a graph like any launch.
AMQE_EXPORT int amqe_moe_gather(Engine* e, const int* slotExpert, int slots,
    const void* src0, void* dst0, long long bytes0, const void* src1, void* dst1, long long bytes1,
    const void* src2, void* dst2, long long bytes2)
{ AMQL_BIND_DEVICE();
    if (slots < 1) return -100;
    if ((bytes0 | bytes1 | bytes2) < 0) return -100;
    MoeGatherParts p{ { (const unsigned char*)src0, (const unsigned char*)src1, (const unsigned char*)src2 },
                      { (unsigned char*)dst0, (unsigned char*)dst1, (unsigned char*)dst2 }, { bytes0, bytes1, bytes2 } };
    // Enough blocks per slot that a slot's largest part takes about four loads a thread.
    long long most = bytes0 > bytes1 ? bytes0 : bytes1;
    if (bytes2 > most) most = bytes2;
    int bx = (int)((most / 16 + 4 * 256 - 1) / (4 * 256));
    if (bx < 1) bx = 1;
    if (bx > 256) bx = 256;
    launch(moe_expert_gather_kernel, dim3(bx, slots), 256, 0, e->stream, p, slotExpert);
    return ok(cudaGetLastError());
}
