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

// ── the whole gated read for a step's few rows: two multi-block launches ───
//
// norm → down → silu(/S) → up → (inject → 2·sigmoid(/S)) → gated mean, the
// seven launches above as two GEMVs spread over the whole device:
//
//  1. down (+ inject), split by stream: a block takes RW output rows and one
//     stream's h columns, its eight warps striding over them. The grouped norm
//     is fused the way the engine fuses an RMS norm: each warp sums x² and the
//     weight·x·(normW + off) products over its own columns, and the block
//     leaves one partial dot per (row, output, stream) and each stream's Σx² in
//     scratch. Nothing is staged and nothing waits on a norm pass; a block
//     reads only its stream's slice of x and of the norm weight. The inject
//     projection's S rows read the same normed row, so they ride along as the
//     last outputs.
//  2. up + gated mean: every block first finishes the down projection from
//     the partials (Σ_s rsqrt(ss_s/h + eps)·dot_s, then silu(·/S)) into shared
//     memory — block 0 also writes the write gates, 2·sigmoid(·/S). Then a warp
//     a hidden column i, its lanes split by stream (32/S lanes each) over the
//     S up rows s·h + i, so the S gates of column i meet in one warp; the mean
//     Σ_s sigmoid(gate)·normed / S is its epilogue.
//
// The gated write that comes just before a read (the mixer's, before the FFN's
// read) can ride along: launch 1 reads x_s + branch · inject_s in place of x
// and copies the old gates, and launch 2, whose warps own a column of every
// stream, forms the same sums and stores them into x. No launch both reads and
// writes x across blocks.
//
// Each output's sum is the same for any row count (the split and order depend
// on the shape alone), so a verify's rows match one-row decode. The products
// are the managed path's in another order: equal to rounding.

constexpr int HR_WARPS = 8;

struct HyperReadArgs
{
    const float* x; long long ldx;
    int streams, hidden, lowrank, outs;
    const float* normW; float normOff, normEps;
    const void* down; const unsigned char* downScales; const float* downRowScale;
    const void* up; const unsigned char* upScales; const float* upRowScale;
    const void* inject; const unsigned char* injectScales; const float* injectRowScale;
    const float* branch;   // with the gated write fused in: x_s + branch · inject_s is read, and launch 2 stores it
    float* xw;             // x, written back by launch 2 (with branch)
    float* injectIn;       // the write gates the fused write uses (launch 1 copies them for launch 2)
    float* part;       // [rows, outs, streams] partial dots, [rows, streams] Σx², [rows, streams] old gates
    float* read;       // [rows, hidden]
    float* injectOut;  // [rows, streams]
};

template <typename WT, int R, int RW>
__global__ void __launch_bounds__(256) hyper_down_kernel(HyperReadArgs a)
{
    __shared__ float part[HR_WARPS][RW][R];
    __shared__ float partSs[HR_WARPS][R];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int S = a.streams, h = a.hidden, L = a.lowrank, width = S * h, outs = a.outs;
    const int s = blockIdx.x % S, jb = (blockIdx.x / S) * RW;
    const long long rowBytes = WTraits<WT>::rowBytes(width);
    bool live[RW];
    #pragma unroll
    for (int q = 0; q < RW; q++) live[q] = jb + q < outs;
    pdl_trigger();
    // The weights are never written: pull this block's slice of its rows into
    // L2 while the kernel before is still finishing.
    #pragma unroll
    for (int q = 0; q < RW; q++)
    {
        if (!live[q]) continue;
        const int j = jb + q;
        const char* base = (j < L ? reinterpret_cast<const char*>(a.down) + (long long)j * rowBytes
                                  : reinterpret_cast<const char*>(a.inject) + (long long)(j - L) * rowBytes)
                         + WTraits<WT>::rowBytes(s * h);
        const long long sliceBytes = WTraits<WT>::rowBytes(h);
        for (long long off = (long long)threadIdx.x * 128; off < sliceBytes; off += 128LL * blockDim.x)
            AMQL_PREFETCH_L2(base + off);
    }
    pdl_wait();

    float acc[RW][R], ssq[R];
    #pragma unroll
    for (int r = 0; r < R; r++)
    {
        ssq[r] = 0.f;
        #pragma unroll
        for (int q = 0; q < RW; q++) acc[q][r] = 0.f;
    }
    const int c1 = (s + 1) * h;
    #pragma unroll 2
    for (int c = s * h + (warp * 32 + lane) * 8; c < c1; c += 32 * 8 * HR_WARPS)
    {
        float wv[RW][8];
        #pragma unroll
        for (int q = 0; q < RW; q++)
        {
            const int j = jb + q;
            if (live[q])
            {
                if (j < L) loadw(static_cast<const WT*>(a.down), a.downScales, (long long)j * width + c, wv[q]);
                else loadw(static_cast<const WT*>(a.inject), a.injectScales, (long long)(j - L) * width + c, wv[q]);
            }
            else
            {
                #pragma unroll
                for (int i = 0; i < 8; i++) wv[q][i] = 0.f;
            }
        }
        const float4 n0 = *reinterpret_cast<const float4*>(a.normW + c);
        const float4 n1 = *reinterpret_cast<const float4*>(a.normW + c + 4);
        const float g[8] = { n0.x + a.normOff, n0.y + a.normOff, n0.z + a.normOff, n0.w + a.normOff,
                             n1.x + a.normOff, n1.y + a.normOff, n1.z + a.normOff, n1.w + a.normOff };
        #pragma unroll
        for (int r = 0; r < R; r++)
        {
            const float4* xp = reinterpret_cast<const float4*>(a.x + (long long)r * a.ldx + c);
            const float4 x0 = xp[0], x1 = xp[1];
            float xv[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
            if (a.branch)
            {
                // The gated write before this read: x_s + branch · inject_s.
                const float4* bp = reinterpret_cast<const float4*>(a.branch + (long long)r * h + (c - s * h));
                const float4 b0 = bp[0], b1 = bp[1];
                const float bv[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
                const float gi = a.injectIn[(long long)r * S + s];
                #pragma unroll
                for (int i = 0; i < 8; i++) xv[i] = fmaf(bv[i], gi, xv[i]);
            }
            float t = ssq[r];
            #pragma unroll
            for (int i = 0; i < 8; i++) t = fmaf(xv[i], xv[i], t);
            ssq[r] = t;
            #pragma unroll
            for (int q = 0; q < RW; q++)
            {
                float d = acc[q][r];
                #pragma unroll
                for (int i = 0; i < 8; i++) d = fmaf(wv[q][i], xv[i] * g[i], d);
                acc[q][r] = d;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++)
    {
        ssq[r] = warp_sum(ssq[r]);
        #pragma unroll
        for (int q = 0; q < RW; q++) acc[q][r] = warp_sum(acc[q][r]);
    }
    if (lane == 0)
    {
        #pragma unroll
        for (int r = 0; r < R; r++)
        {
            partSs[warp][r] = ssq[r];
            #pragma unroll
            for (int q = 0; q < RW; q++) part[warp][q][r] = acc[q][r];
        }
    }
    __syncthreads();
    // The block's partials, its warps added in order: a thread an (output, row).
    for (int t = threadIdx.x; t < RW * R; t += blockDim.x)
    {
        const int q = t / R, r = t % R, j = jb + q;
        if (j >= outs) continue;
        float d = 0.f;
        for (int w = 0; w < HR_WARPS; w++) d += part[w][q][r];
        a.part[((long long)r * outs + j) * S + s] = d;
    }
    if (jb == 0)
    {
        for (int r = threadIdx.x; r < R; r += blockDim.x)
        {
            float ss = 0.f;
            for (int w = 0; w < HR_WARPS; w++) ss += partSs[w][r];
            a.part[(long long)R * outs * S + r * S + s] = ss;
            // The old write gates, for launch 2: block 0 there overwrites them.
            if (a.branch) a.part[(long long)R * (outs + 1) * S + r * S + s] = a.injectIn[(long long)r * S + s];
        }
    }
}

template <typename WT, int R>
__global__ void __launch_bounds__(256) hyper_up_kernel(HyperReadArgs a)
{
    extern __shared__ float sm[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int S = a.streams, h = a.hidden, L = a.lowrank, outs = a.outs;
    float* mixS = sm;                              // [R, lowrank]
    float* invS = sm + R * L;                      // [R, streams]
    const int lps = 32 / S;                        // lanes a stream
    const int s = lane / lps, li = lane % lps;
    const int i = blockIdx.x * HR_WARPS + warp;    // this warp's hidden column
    const long long row = (long long)s * h + i;    // its up row in stream s
    const WT* up = static_cast<const WT*>(a.up);
    pdl_trigger();
    if (i < h)
    {
        const long long rowBytes = WTraits<WT>::rowBytes(L);
        const char* base = reinterpret_cast<const char*>(a.up) + row * rowBytes;
        for (long long off = (long long)li * 128; off < rowBytes; off += 128LL * lps)
            AMQL_PREFETCH_L2(base + off);
    }
    pdl_wait();
    // The down projection finished: each stream's 1/rms, then the mix.
    const float* ss = a.part + (long long)R * outs * S;
    for (int t = threadIdx.x; t < R * S; t += blockDim.x) invS[t] = rsqrtf(ss[t] / h + a.normEps);
    __syncthreads();
    for (int t = threadIdx.x; t < R * L; t += blockDim.x)
    {
        const int r = t / L, l = t % L;
        const float* p = a.part + ((long long)r * outs + l) * S;
        float total = 0.f;
        for (int st = 0; st < S; st++) total = fmaf(invS[r * S + st], p[st], total);
        const float rs = a.downRowScale ? a.downRowScale[l] : 1.f;
        mixS[t] = silu(total * rs / S);
    }
    if (blockIdx.x == 0 && a.inject)
    {
        for (int t = threadIdx.x; t < R * S; t += blockDim.x)
        {
            const int r = t / S, k = t % S;
            const float* p = a.part + ((long long)r * outs + L + k) * S;
            float total = 0.f;
            for (int st = 0; st < S; st++) total = fmaf(invS[r * S + st], p[st], total);
            const float rs = a.injectRowScale ? a.injectRowScale[k] : 1.f;
            a.injectOut[(long long)r * S + k] = 2.f * sigmoidf_(total * rs / S);
        }
    }
    __syncthreads();
    if (i >= h) return;
    float dot[R];
    #pragma unroll
    for (int r = 0; r < R; r++) dot[r] = 0.f;
    #pragma unroll 4
    for (int l = li * 8; l < L; l += 8 * lps)
    {
        float wv[8];
        loadw(up, a.upScales, row * L + l, wv);
        #pragma unroll
        for (int r = 0; r < R; r++)
        {
            const float4* m = reinterpret_cast<const float4*>(mixS + r * L + l);
            const float4 m0 = m[0], m1 = m[1];
            float d = dot[r];
            d = fmaf(wv[0], m0.x, d); d = fmaf(wv[1], m0.y, d); d = fmaf(wv[2], m0.z, d); d = fmaf(wv[3], m0.w, d);
            d = fmaf(wv[4], m1.x, d); d = fmaf(wv[5], m1.y, d); d = fmaf(wv[6], m1.z, d); d = fmaf(wv[7], m1.w, d);
            dot[r] = d;
        }
    }
    // Within a stream's lanes: its gate. Across the streams: the mean.
    const float rs = a.upRowScale ? a.upRowScale[row] : 1.f;
    const float nw = a.normW[row] + a.normOff;
    #pragma unroll
    for (int r = 0; r < R; r++)
    {
        float d = dot[r];
        for (int o = lps >> 1; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        float xv = a.x[(long long)r * a.ldx + row];
        if (a.branch)
        {
            // The fused write, as launch 1 read it; this warp owns column i of every stream.
            xv = fmaf(a.branch[(long long)r * h + i], a.part[(long long)R * (outs + 1) * S + r * S + s], xv);
            if (li == 0) a.xw[(long long)r * a.ldx + row] = xv;
        }
        const float normed = xv * invS[r * S + s] * nw;
        float v = li == 0 ? sigmoidf_(d * rs) * normed : 0.f;
        for (int o = lps; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) a.read[(long long)r * h + i] = v / S;
    }
}

// Down outputs a block (RW). A block reads its stream's x (every row) and norm weights
// itself, so at two outputs that is more bytes than its weights; four halve it. Eight
// only at one or two rows, for the accumulators. No output's sum depends on it.
template <typename WT, int R>
static void launch_hyper_down(Engine* e, const HyperReadArgs& a, int rw)
{
    const int S = a.streams;
    auto grid = [&](int per) { return (unsigned)(((a.outs + per - 1) / per) * S); };
    constexpr int RW8 = R <= 2 ? 8 : 4;
    if (rw >= 8 && R <= 2) launch(hyper_down_kernel<WT, R, RW8>, grid(RW8), 256, 0, e->stream, a);
    else if (rw >= 4) launch(hyper_down_kernel<WT, R, 4>, grid(4), 256, 0, e->stream, a);
    else if (rw >= 2) launch(hyper_down_kernel<WT, R, 2>, grid(2), 256, 0, e->stream, a);
    else launch(hyper_down_kernel<WT, R, 1>, grid(1), 256, 0, e->stream, a);
}

template <typename WT>
static void launch_hyper_down_rows(Engine* e, const HyperReadArgs& a, int rows, int rw)
{
    switch (rows)
    {
        case 1: launch_hyper_down<WT, 1>(e, a, rw); break;
        case 2: launch_hyper_down<WT, 2>(e, a, rw); break;
        case 3: launch_hyper_down<WT, 3>(e, a, rw); break;
        case 4: launch_hyper_down<WT, 4>(e, a, rw); break;
        case 5: launch_hyper_down<WT, 5>(e, a, rw); break;
        case 6: launch_hyper_down<WT, 6>(e, a, rw); break;
        case 7: launch_hyper_down<WT, 7>(e, a, rw); break;
        default: launch_hyper_down<WT, 8>(e, a, rw); break;
    }
}

template <typename WT>
static void launch_hyper_up_rows(Engine* e, const HyperReadArgs& a, int rows)
{
    const unsigned grid = (unsigned)((a.hidden + HR_WARPS - 1) / HR_WARPS);
    const size_t smem = (size_t)rows * (a.lowrank + a.streams) * sizeof(float);
    switch (rows)
    {
        case 1: launch(hyper_up_kernel<WT, 1>, grid, 256, smem, e->stream, a); break;
        case 2: launch(hyper_up_kernel<WT, 2>, grid, 256, smem, e->stream, a); break;
        case 3: launch(hyper_up_kernel<WT, 3>, grid, 256, smem, e->stream, a); break;
        case 4: launch(hyper_up_kernel<WT, 4>, grid, 256, smem, e->stream, a); break;
        case 5: launch(hyper_up_kernel<WT, 5>, grid, 256, smem, e->stream, a); break;
        case 6: launch(hyper_up_kernel<WT, 6>, grid, 256, smem, e->stream, a); break;
        case 7: launch(hyper_up_kernel<WT, 7>, grid, 256, smem, e->stream, a); break;
        default: launch(hyper_up_kernel<WT, 8>, grid, 256, smem, e->stream, a); break;
    }
}

// 0: done; -100: a shape or form these kernels do not take (the caller runs
// the seven-launch path). inject may be absent (injectType -1). scratch holds
// scratchFloats floats, of which rows·(outs + 1)·streams pass between the two
// launches (outs = lowrank, + streams with inject).
AMQE_EXPORT int amqe_hyper_read(Engine* e, const float* x, long long ldx, int rows, int streams, int hidden, int lowrank,
    const float* normW, float normOff, float normEps,
    const void* down, int downType, const unsigned char* downScales, const float* downRowScale,
    const void* up, int upType, const unsigned char* upScales, const float* upRowScale,
    const void* inject, int injectType, const unsigned char* injectScales, const float* injectRowScale,
    float* read, float* injectOut, const float* branch, float* scratch, long long scratchFloats)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || rows > 8 || !(streams == 1 || streams == 2 || streams == 4 || streams == 8)) return -100;
    if (hidden < 8 || hidden % 8 != 0 || lowrank < 8 || lowrank % 8 != 0 || ldx % 4 != 0) return -100;
    if (inject && injectType != downType) return -100;
    if (downType < 0 || downType > 4 || upType < 0 || upType > 4) return -100;
    // 4-bit and 8-bit rows need their block scales (eight elements never straddle a block).
    if (downType >= 2 && (!downScales || (inject && !injectScales))) return -100;
    if (upType >= 2 && !upScales) return -100;
    const int outs = lowrank + (inject ? streams : 0);
    if ((long long)rows * (outs + 2) * streams > scratchFloats) return -100;
    if (branch && !injectOut) return -100;
    if ((size_t)rows * (lowrank + streams) * sizeof(float) > 48 * 1024) return -100;
    static int rwEnv = -1;   // AMQL_HYPER_RW=1|2|4|8: down outputs a block (8 at one or two rows only)
    if (rwEnv < 0) { const char* v = getenv("AMQL_HYPER_RW"); rwEnv = v ? atoi(v) : 4; }
    HyperReadArgs a{ x, ldx, streams, hidden, lowrank, outs, normW, normOff, normEps,
                     down, downScales, downRowScale, up, upScales, upRowScale,
                     inject, injectScales, injectRowScale, branch, const_cast<float*>(x), injectOut, scratch, read, injectOut };
    switch (downType)
    {
        case 0: launch_hyper_down_rows<__nv_bfloat16>(e, a, rows, rwEnv); break;
        case 1: launch_hyper_down_rows<float>(e, a, rows, rwEnv); break;
        case 2: launch_hyper_down_rows<Fp4Nv>(e, a, rows, rwEnv); break;
        case 3: launch_hyper_down_rows<Fp4Mx>(e, a, rows, rwEnv); break;
        default: launch_hyper_down_rows<Fp8Mx>(e, a, rows, rwEnv); break;
    }
    int rc = ok(cudaGetLastError());
    if (rc != 0) return rc;
    switch (upType)
    {
        case 0: launch_hyper_up_rows<__nv_bfloat16>(e, a, rows); break;
        case 1: launch_hyper_up_rows<float>(e, a, rows); break;
        case 2: launch_hyper_up_rows<Fp4Nv>(e, a, rows); break;
        case 3: launch_hyper_up_rows<Fp4Mx>(e, a, rows); break;
        default: launch_hyper_up_rows<Fp8Mx>(e, a, rows); break;
    }
    return ok(cudaGetLastError());
}

// ── the whole gated read for a prompt's rows ───────────────────────────────
//
// (write →) norm → down and inject → silu → up → gated mean, bound by the bytes they
// move: apart, a site of 1,024 rows by 4 x 2,048 moves ~320 MiB for 8 MiB of weights.
// Here it is three passes over the residual instead of eight:
//
//  1. a block a (row, stream) reads its slice of x once, adds the gated write that came
//     before (branch · inject, stored back), normalises it and writes it as BF16;
//  2. one cuBLAS GEMM over the down and inject rows, stacked [lowrank + S, S·h]; its few
//     outputs through their activations, the mix to BF16;
//  3. up on the tensor cores, a block 128 rows by 32 hidden columns of all S streams: the
//     gates never leave the registers, and the epilogue reads x again (f32, times step 1's
//     1/rms and the norm's weight) for the mean.
//
// The products are the separate launches' in another order; nothing is rounded that they do
// not round. BF16 weights and four streams; anything else declines (-100).

#if !defined(AMQL_HIP)

constexpr int HU_M = 128;      // rows a block
constexpr int HU_S = 4;        // streams
constexpr int HU_COLS = 32;    // hidden columns a block
constexpr int HU_N = HU_S * HU_COLS;
constexpr int HU_KT = 64;      // of the mix's width a stage
constexpr int HU_LD = HU_KT + 8;
constexpr int HN_PAIRS = 4;    // pairs of a slice a thread may hold

__global__ void __launch_bounds__(1024) hyper_norm_rows_kernel(float* x, long long ldx, int streams, int hidden,
    const float* normW, float off, float eps, const float* branch, const float* injectIn,
    __nv_bfloat16* normed, float* inv)
{
    pdl_enter();
    __shared__ float red[32];
    const int r = blockIdx.x, s = blockIdx.y, pairs = hidden / 2, T = blockDim.x;
    float2* xr = reinterpret_cast<float2*>(x + (long long)r * ldx + (long long)s * hidden);
    const float2* wr = reinterpret_cast<const float2*>(normW + (long long)s * hidden);
    float2 v[HN_PAIRS];
    float ss = 0.f;
    const float2* br = branch ? reinterpret_cast<const float2*>(branch + (long long)r * hidden) : nullptr;
    const float gi = branch ? injectIn[(long long)r * streams + s] : 0.f;
    for (int k = 0, p = threadIdx.x; k < HN_PAIRS && p < pairs; k++, p += T)
    {
        float2 t = xr[p];
        if (br)
        {
            const float2 b = br[p];
            t.x += b.x * gi;
            t.y += b.y * gi;
            xr[p] = t;
        }
        ss += t.x * t.x + t.y * t.y;
        v[k] = t;
    }
    const float iv = rsqrtf(block_sum(ss, red) / hidden + eps);
    if (threadIdx.x == 0) inv[(long long)r * streams + s] = iv;
    __nv_bfloat162* nr = reinterpret_cast<__nv_bfloat162*>(normed + ((long long)r * streams + s) * hidden);
    for (int k = 0, p = threadIdx.x; k < HN_PAIRS && p < pairs; k++, p += T)
    {
        const float2 w = wr[p];
        nr[p] = __floats2bfloat162_rn(v[k].x * iv * (w.x + off), v[k].y * iv * (w.y + off));
    }
}

// The GEMM's outputs [rows, lowrank + S]: the mix to BF16 through silu(·/S), the write gates 2·sigmoid(·/S).
__global__ void hyper_act_rows_kernel(const float* raw, long long count, int outs, int lowrank, int streams,
    __nv_bfloat16* mix, float* injectOut)
{
    pdl_enter();
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= count) return;
    const long long r = i / outs;
    const int l = (int)(i % outs);
    const float v = raw[i] * (1.f / streams);
    if (l < lowrank) mix[r * lowrank + l] = __float2bfloat16_rn(silu(v));
    else injectOut[r * streams + (l - lowrank)] = 2.f * sigmoidf_(v);
}

__device__ __forceinline__ void hu_mma(float* c, const unsigned int* a, unsigned int b0, unsigned int b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int hu_pair(const __nv_bfloat16* p) { return *reinterpret_cast<const unsigned int*>(p); }

// Output n of a block is hidden column n / S of stream n % S, so a tile of eight outputs holds two
// columns' every stream and one exchange between neighbouring lanes sums a column.
__global__ void __launch_bounds__(256) hyper_up_rows_kernel(const float* x, long long ldx, int rows, int hidden, int lowrank,
    const float* normW, float off, const float* inv, const __nv_bfloat16* mix, const __nv_bfloat16* up, float* read)
{
    pdl_enter();
    extern __shared__ __align__(16) unsigned char hu_smem[];
    __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(hu_smem);
    __nv_bfloat16* sB = sA + HU_M * HU_LD;
    const int c0 = blockIdx.x * HU_COLS, r0 = blockIdx.y * HU_M;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wm = (warp & 1) * 64, wn = (warp >> 1) * 32;
    float acc[4][4][4];
    #pragma unroll
    for (int m = 0; m < 4; m++)
        #pragma unroll
        for (int n = 0; n < 4; n++) acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.f;
    for (int k0 = 0; k0 < lowrank; k0 += HU_KT)
    {
        for (int i = threadIdx.x; i < (HU_M + HU_N) * (HU_KT / 8); i += blockDim.x)
        {
            const int row = i / (HU_KT / 8), c = (i % (HU_KT / 8)) * 8;
            const __nv_bfloat16* src = nullptr;
            if (k0 + c < lowrank)
            {
                if (row < HU_M)
                {
                    if (r0 + row < rows) src = mix + (long long)(r0 + row) * lowrank + k0 + c;
                }
                else
                {
                    const int n = row - HU_M, col = c0 + n / HU_S;
                    if (col < hidden) src = up + ((long long)(n % HU_S) * hidden + col) * lowrank + k0 + c;
                }
            }
            __nv_bfloat16* dst = sA + row * HU_LD + c;
            if (src) amql_cp_async16(dst, src);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
        AMQL_CP_ASYNC_COMMIT();
        AMQL_CP_ASYNC_WAIT(0);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < HU_KT; k += 16)
        {
            unsigned int a[4][4];
            #pragma unroll
            for (int m = 0; m < 4; m++)
            {
                const __nv_bfloat16* p = sA + (wm + m * 16 + g) * HU_LD + k + 2 * t;
                a[m][0] = hu_pair(p);
                a[m][1] = hu_pair(p + 8 * HU_LD);
                a[m][2] = hu_pair(p + 8);
                a[m][3] = hu_pair(p + 8 * HU_LD + 8);
            }
            #pragma unroll
            for (int n = 0; n < 4; n++)
            {
                const __nv_bfloat16* p = sB + (wn + n * 8 + g) * HU_LD + k + 2 * t;
                const unsigned int b0 = hu_pair(p), b1 = hu_pair(p + 8);
                #pragma unroll
                for (int m = 0; m < 4; m++) hu_mma(acc[m][n], a[m], b0, b1);
            }
        }
        __syncthreads();
    }
    // Lanes t = 0, 1 hold column n0's streams {0,1} and {2,3}; t = 2, 3 the next column's.
    const int s0 = (t & 1) * 2;
    #pragma unroll
    for (int n = 0; n < 4; n++)
    {
        const int col = c0 + (wn + n * 8) / HU_S + (t >> 1);
        const bool in = col < hidden;
        const long long at0 = (long long)s0 * hidden + col, at1 = at0 + hidden;
        const float w0 = in ? normW[at0] + off : 0.f, w1 = in ? normW[at1] + off : 0.f;
        #pragma unroll
        for (int m = 0; m < 4; m++)
        {
            #pragma unroll
            for (int half = 0; half < 2; half++)
            {
                const int r = r0 + wm + m * 16 + g + half * 8;
                float v = 0.f;
                const bool live = in && r < rows;
                if (live)
                {
                    const float* xr = x + (long long)r * ldx;
                    const float* iv = inv + (long long)r * HU_S + s0;
                    v = sigmoidf_(acc[m][n][2 * half]) * (xr[at0] * iv[0] * w0)
                      + sigmoidf_(acc[m][n][2 * half + 1]) * (xr[at1] * iv[1] * w1);
                }
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (live && (t & 1) == 0) read[(long long)r * hidden + col] = v * (1.f / HU_S);
            }
        }
    }
}
#endif

/// The gated read of a prompt's rows in the three passes above; with `branch`, the gated write
/// before it (x_s += branch · inject_s, the gates in injectOut on entry). `stacked` is the down
/// projection's rows then the inject's, BF16. `mix` holds rows·(lowrank + streams) floats and
/// `scratch` rows·streams·hidden. -100: not a shape or form it takes; nothing has run.
AMQE_EXPORT int amqe_hyper_read_rows(Engine* e, float* x, long long ldx, int rows, int streams, int hidden, int lowrank,
    const float* normW, float normOff, float normEps, const void* stacked, int stackedType, const void* up, int upType,
    float* read, float* injectOut, const float* branch, float* mix, float* scratch)
{ AMQL_BIND_DEVICE();
#if defined(AMQL_HIP)
    return -100;
#else
    if (rows < 9 || streams != HU_S || stackedType != 0 || upType != 0 || e->prefillF32) return -100;
    if (hidden < 32 || hidden % 32 != 0 || lowrank < 8 || lowrank % 8 != 0 || ldx % 2 != 0 || !injectOut) return -100;
    // Threads: a pair each where the slice is short, whole warps.
    int threads = hidden / 2 >= 1024 ? 1024 : ((hidden / 2 + 31) & ~31);
    if ((hidden / 2 + threads - 1) / threads > HN_PAIRS) return -100;
    if ((((uintptr_t)up) & 15) != 0) return -100;
    const int outs = lowrank + streams, width = streams * hidden;
    const size_t need = (size_t)rows * width;
    if (need > e->xbElems)
    {
        if (e->xb) { cudaStreamSynchronize(e->stream); cudaFree(e->xb); }
        e->xb = nullptr;
        e->xbElems = 0;
        amql_cache_yield(need * sizeof(__nv_bfloat16));
        if (cudaMalloc(&e->xb, need * sizeof(__nv_bfloat16)) != cudaSuccess) return -2;
        e->xbElems = need;
    }
    __nv_bfloat16* mixB = reinterpret_cast<__nv_bfloat16*>(scratch);                  // [rows, lowrank]
    float* inv = scratch + (((size_t)rows * lowrank / 2 + 3) & ~(size_t)3);            // [rows, streams]
    launch(hyper_norm_rows_kernel, dim3(rows, streams), threads, 0, e->stream, x, ldx, streams, hidden, normW, normOff, normEps,
        branch, (const float*)injectOut, e->xb, inv);
    const float one = 1.f, zero = 0.f;
    auto st = cublasGemmEx(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, outs, rows, width, &one, stacked, CUDA_R_16BF, width,
        e->xb, CUDA_R_16BF, width, &zero, mix, CUDA_R_32F, outs, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
    const long long count = (long long)rows * outs;
    launch(hyper_act_rows_kernel, (unsigned)((count + 255) / 256), 256, 0, e->stream, (const float*)mix, count, outs, lowrank, streams, mixB, injectOut);
    launch(hyper_up_rows_kernel, dim3((hidden + HU_COLS - 1) / HU_COLS, (rows + HU_M - 1) / HU_M), 256,
        (size_t)(HU_M + HU_N) * HU_LD * sizeof(__nv_bfloat16), e->stream, (const float*)x, ldx, rows, hidden, lowrank, normW, normOff,
        (const float*)inv, (const __nv_bfloat16*)mixB, (const __nv_bfloat16*)up, read);
    return ok(cudaGetLastError());
#endif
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

// ── a low-rank update beside a down-projection ─────────────────────────────
// y_r += scale · B · (A · act_r) for each of `rows` rows: a LoRA's own f32 path
// beside the frozen down-projection whose input is act (rows × inter) and whose
// output is y (rows × hidden), as GenericRuntime's FfnAdapter adds it. A is
// rank × inter, B is hidden × rank, both row-major. The caller passes the rows
// of one adapter (docs/dynamic-prefix-learning-adapters.md, "The seam"), so
// rows of a pass that run different adapters, or none, are separate launches
// and the base product stays one shared GEMM.

#define AMQE_LORA_MAX_RANK 64

__global__ void lora_add_kernel(float* y, const float* act, const float* A, const float* B,
                                int hidden, int inter, int rank, float scale)
{
    pdl_wait();
    __shared__ float red[32];
    __shared__ float u[AMQE_LORA_MAX_RANK];
    int r = blockIdx.x;
    const float* ar = act + (long long)r * inter;
    for (int k = 0; k < rank; k++)
    {
        const float* ak = A + (long long)k * inter;
        float dot = 0.f;
        for (int c = threadIdx.x; c < inter; c += blockDim.x) dot += ak[c] * ar[c];
        float s = block_sum(dot, red);
        if (threadIdx.x == 0) u[k] = s * scale;
    }
    __syncthreads();
    float* yr = y + (long long)r * hidden;
    for (int h = threadIdx.x; h < hidden; h += blockDim.x)
    {
        const float* bh = B + (long long)h * rank;
        float s = 0.f;
        for (int k = 0; k < rank; k++) s += bh[k] * u[k];
        yr[h] += s;
    }
}

AMQE_EXPORT int amqe_lora_add(Engine* e, float* y, const float* act, const float* A, const float* B,
                              int rows, int hidden, int inter, int rank, float scale)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || hidden < 1 || inter < 1 || rank < 1 || rank > AMQE_LORA_MAX_RANK) return -100;
    int wide = inter > hidden ? inter : hidden;
    int threads = wide >= 1024 ? 1024 : (wide >= 512 ? 512 : (wide >= 128 ? 128 : 32));
    launch(lora_add_kernel, rows, threads, 0, e->stream, y, act, A, B, hidden, inter, rank, scale);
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
    pdl_enter();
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
