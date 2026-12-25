// amql_gdn.cu — the Gated DeltaNet mixer over a prompt chunk, laid out to move few bytes.
//
// The recurrence is amql_engine.cu's (its chunked form, "WY"). Over C rows from a state S₀, with
// G_t the running sum of log-decays inside them and unit keys k and queries q:
//   R_t = v_t − e^(G_t)·k_t·S₀
//   Δ   = L·R,   L = (I + A)⁻¹·diag(β),   A_ts = β_t·e^(G_t−G_s)·(k_t·k_s)  (s < t)
//   o_t = e^(G_t)·q_t·S₀ + Σ_{s≤t} P_ts·Δ_s,   P_ts = e^(G_t−G_s)·(q_t·k_s)
//   S_C = e^(G_C)·S₀ + Σ_s e^(G_C−G_s)·k_s ⊗ Δ_s
// Only L, P and a few factors a row are formed ahead, [C × C] a (value head, C rows). Everything
// else is done by the block that carries the state, straight from the convolution's rows, so no
// widened copy of the keys, no solved right-hand sides and no state snapshots go through device
// memory: on a device whose bandwidth is the limit, those copies were most of the time.

#include "amql_engine.h"

namespace {

constexpr int GDN_CONV_ROWS = 32;

// Depthwise causal conv + SiLU. Block (128 channels, 32 rows): a thread a channel, rows in order,
// so each input is read once (and the kernel − 1 before the block's first).
__global__ void gdnp_conv_kernel(const float* __restrict__ proj, int ldp, int rows, int channels, const float* __restrict__ w,
    int kernel, const float* __restrict__ history, float* __restrict__ out)
{
    pdl_enter();
    const int c = blockIdx.x * 128 + threadIdx.x, r0 = blockIdx.y * GDN_CONV_ROWS;
    if (c >= channels) return;
    const int hl = kernel - 1, n = min(GDN_CONV_ROWS, rows - r0);
    float wc[9], x[8 + 8];
    #pragma unroll
    for (int i = 0; i < 9; i++) wc[i] = i < kernel ? w[(long long)c * kernel + i] : 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++)
    {
        const int p = r0 - hl + i;
        x[i] = i >= hl ? 0.f : p >= 0 ? proj[(long long)p * ldp + c] : history[(long long)c * hl + (-p - 1)];
    }
    for (int r = 0; r < n; r += 8)
    {
        float y[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) y[i] = r + i < n ? proj[(long long)(r0 + r + i) * ldp + c] : 0.f;
        // x[0..hl) are the inputs before row r, oldest first.
        #pragma unroll
        for (int i = 0; i < 8; i++)
        {
            float acc = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; j++) if (j < hl) acc += wc[j] * (i + j < hl ? x[i + j] : y[i + j - hl]);
            acc += wc[hl] * y[i];
            if (r + i < n) out[(long long)(r0 + r + i) * channels + c] = silu(acc);
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) if (j < hl) x[j] = y[8 - hl + j];
    }
}

__global__ void gdnp_conv_advance_kernel(const float* proj, int ldp, int rows, int channels, int kernel, float* history)
{
    pdl_enter();
    const int c = blockIdx.x * blockDim.x + threadIdx.x, hl = kernel - 1;
    if (c >= channels) return;
    for (int i = hl - 1; i >= 0; i--)
    {
        const int p = rows - 1 - i;
        history[(long long)c * hl + i] = p >= 0 ? proj[(long long)p * ldp + c] : history[(long long)c * hl + (i - rows)];
    }
}

// What a (value head, C rows) needs beside its rows, in device memory: Lᵀ and Pᵀ, then per row
// e^(G_t)/|k_t|, e^(G_t)/|q_t| and e^(G_C−G_t)/|k_t|, then e^(G_C).
template <int C> __host__ __device__ constexpr int gdnp_aux() { return 2 * C * C + 4 * C; }

// Block (key head, C rows), 256 threads: the norms, K·Kᵀ and Q·Kᵀ once, then L, P and the
// factors for each value head that shares them.
template <int KD, int C>
__global__ void __launch_bounds__(256) gdnp_prep_kernel(const float* __restrict__ conv, int convDim, int keyDim,
    const float* __restrict__ proj, int ldp, int bOff, int aOff, const float* __restrict__ aLog, const float* __restrict__ dtBias,
    int rows, int nk, int nv, float* __restrict__ aux)
{
    pdl_enter();
    extern __shared__ float sm[];
    float* k = sm;               // [C][KD]
    float* q = k + C * KD;       // [C][KD]
    float* kk = q + C * KD;      // [C][C]
    float* qq = kk + C * C;      // [C][C]
    float* g = qq + C * C;       // [C]
    float* bt = g + C;           // [C]
    float* A = bt + C;           // [C][C]: A_ts at s·C + t
    const int kh = blockIdx.x, c = blockIdx.y, nC = gridDim.y, tid = threadIdx.x;
    const int r0 = c * C, n = min(C, rows - r0);
    for (int idx = tid; idx < C * KD / 4; idx += 256)
    {
        const int t = idx / (KD / 4), i = idx % (KD / 4) * 4;
        const float* row = conv + (long long)(r0 + t) * convDim + kh * KD + i;
        if (t < n) { amql_cp_async16(k + t * KD + i, row + keyDim); amql_cp_async16(q + t * KD + i, row); }
        else
        {
            *reinterpret_cast<float4*>(k + t * KD + i) = make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(q + t * KD + i) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    AMQL_CP_ASYNC_COMMIT();
    AMQL_CP_ASYNC_WAIT(0);
    __syncthreads();
    // Raw products first; the norms are |k_t|² = kk[t][t] and |q_t|², summed beside them.
    constexpr int PT = C * C / 256 > 0 ? C * C / 256 : 1;
    {
        float a[PT] = {}, b[PT] = {}, qn = 0.f;
        const int base = tid * PT, t = base / C, s = base % C;
        if (base < C * C)
        {
            #pragma unroll 4
            for (int i = 0; i < KD; i += 4)
            {
                const float4 kt = *reinterpret_cast<const float4*>(k + t * KD + i), qt = *reinterpret_cast<const float4*>(q + t * KD + i);
                #pragma unroll
                for (int p = 0; p < PT; p++)
                {
                    const float4 ks = *reinterpret_cast<const float4*>(k + (s + p) * KD + i);
                    a[p] = fmaf(kt.x, ks.x, a[p]); a[p] = fmaf(kt.y, ks.y, a[p]); a[p] = fmaf(kt.z, ks.z, a[p]); a[p] = fmaf(kt.w, ks.w, a[p]);
                    b[p] = fmaf(qt.x, ks.x, b[p]); b[p] = fmaf(qt.y, ks.y, b[p]); b[p] = fmaf(qt.z, ks.z, b[p]); b[p] = fmaf(qt.w, ks.w, b[p]);
                }
                if (s == 0) { qn = fmaf(qt.x, qt.x, qn); qn = fmaf(qt.y, qt.y, qn); qn = fmaf(qt.z, qt.z, qn); qn = fmaf(qt.w, qt.w, qn); }
            }
            #pragma unroll
            for (int p = 0; p < PT; p++) { kk[t * C + s + p] = a[p]; qq[t * C + s + p] = b[p]; }
        }
        __syncthreads();
        if (base < C * C && s == 0) k[t] = rsqrtf(qn + 1e-6f);   // the keys are read: their space holds the norms
        if (tid < C) q[tid] = rsqrtf(kk[tid * C + tid] + 1e-6f);
    }
    __syncthreads();
    const float* qInv = k;
    const float* kInv = q;
    const int per = nv / nk;
    for (int v = 0; v < per; v++)
    {
        const int h = kh * per + v;
        float* ax = aux + ((long long)h * nC + c) * gdnp_aux<C>();
        if (tid < C)
        {
            float gv = 0.f, bv = 0.f;
            if (tid < n)
            {
                const float* pr = proj + (long long)(r0 + tid) * ldp;
                const float x = pr[aOff + h] + dtBias[h];
                gv = -expf(aLog[h]) * (x > 20.f ? x : log1pf(expf(x)));
                bv = sigmoidf_(pr[bOff + h]);
            }
            bt[tid] = bv;
            g[tid] = gv;
        }
        __syncthreads();
        if (tid == 0)
        {
            float run = 0.f;
            for (int t = 0; t < C; t++) { run += g[t]; g[t] = run; }
        }
        __syncthreads();
        const float gL = g[C - 1];
        for (int idx = tid; idx < C * C; idx += 256)
        {
            const int s = idx / C, t = idx % C;
            const float d = s <= t ? expf(g[t] - g[s]) * kInv[s] : 0.f;
            A[idx] = s < t ? bt[t] * d * kInv[t] * kk[t * C + s] : 0.f;
            ax[C * C + idx] = d * qInv[t] * qq[t * C + s];
        }
        if (tid < C)
        {
            const float eg = expf(g[tid]);
            const bool live = tid < n;
            ax[2 * C * C + tid] = live ? eg * kInv[tid] : 0.f;
            ax[2 * C * C + C + tid] = live ? eg * qInv[tid] : 0.f;
            ax[2 * C * C + 2 * C + tid] = live ? expf(gL - g[tid]) * kInv[tid] : 0.f;
            ax[2 * C * C + 3 * C + tid] = expf(gL);
        }
        __syncthreads();
        // (I + A)·X = diag(β), a column a thread: x_t = β_t·[t = j] − Σ_{s<t} A_ts·x_s.
        if (tid < C)
        {
            float x[C];
            #pragma unroll
            for (int t = 0; t < C; t++) x[t] = t == tid ? bt[t] : 0.f;
            #pragma unroll
            for (int s = 0; s < C - 1; s++)
            {
                const float4* col = reinterpret_cast<const float4*>(A + s * C);
                #pragma unroll
                for (int t4 = (s + 1) / 4; t4 < C / 4; t4++)
                {
                    const float4 a = col[t4];
                    if (4 * t4 > s) x[4 * t4] = fmaf(-a.x, x[s], x[4 * t4]);
                    if (4 * t4 + 1 > s) x[4 * t4 + 1] = fmaf(-a.y, x[s], x[4 * t4 + 1]);
                    if (4 * t4 + 2 > s) x[4 * t4 + 2] = fmaf(-a.z, x[s], x[4 * t4 + 2]);
                    if (4 * t4 + 3 > s) x[4 * t4 + 3] = fmaf(-a.w, x[s], x[4 * t4 + 3]);
                }
            }
            #pragma unroll
            for (int t = 0; t < C; t += 4)
                *reinterpret_cast<float4*>(ax + tid * C + t) = make_float4(x[t], x[t + 1], x[t + 2], x[t + 3]);
        }
        __syncthreads();
    }
}

template <int KD, int C, int VT> __host__ __device__ constexpr int gdnp_scan_floats()
{
    return KD * VT + 2 * C * KD + gdnp_aux<C>() + C * VT;
}

// Block (VT value columns, value head): the state's slice stays in shared memory, C rows a step.
// A head's blocks are neighbours in the grid, so they read its rows at about the same time and
// share them through L2. Thread (RT rows, 4 columns).
template <int KD, int C, int VT, int RT>
__global__ void __launch_bounds__(C / RT * (VT / 4)) gdnp_scan_kernel(const float* __restrict__ conv, int convDim, int keyDim,
    const float* __restrict__ aux, int rows, int nk, int nv, int vd, float* __restrict__ state, float* __restrict__ out, int valueDim)
{
    pdl_enter();
    constexpr int CQ = VT / 4, TH = C / RT * CQ, IT = KD * VT / 4 / TH;   // IT: state rows a thread updates
    static_assert(IT % 4 == 0, "a thread updates whole quads of state rows");
    extern __shared__ float sm[];
    float* S = sm;                          // [KD][VT]
    float* q = S + KD * VT;                 // [C][KD]
    float* k = q + C * KD;                  // [C][KD]
    float* ax = k + C * KD;                 // Lᵀ, Pᵀ, factors
    float* D = ax + gdnp_aux<C>();          // [C][VT]: R, then Δ
    const int h = blockIdx.y, kh = h / (nv / nk), col0 = blockIdx.x * VT;
    const int tid = threadIdx.x, cq = tid % CQ, rt = tid / CQ, col = col0 + 4 * cq;
    const int nC = (rows + C - 1) / C;
    float* st = state + (long long)h * KD * vd + col;
    const int i0 = rt * IT;
    #pragma unroll
    for (int i = 0; i < IT; i++)
        *reinterpret_cast<float4*>(S + (i0 + i) * VT + 4 * cq) = *reinterpret_cast<const float4*>(st + (long long)(i0 + i) * vd);
    const float* fk = ax + 2 * C * C;
    const float* fq = fk + C;
    const float* fu = fq + C;
    const float* eL = fu + C;
    const float scale = rsqrtf((float)KD);

    // C rows of 512 contiguous bytes from the convolution; rows past the prompt's end keep what is
    // there, which their zero factors never let through.
    auto rowsIn = [&](float* dst, const float* src, int n)
    {
        for (int idx = tid; idx < n * KD / 4; idx += TH)
            amql_cp_async16(dst + idx * 4, src + (long long)(idx / (KD / 4)) * convDim + idx % (KD / 4) * 4);
    };
    auto auxIn = [&](int c)
    {
        const float* src = aux + ((long long)h * nC + c) * gdnp_aux<C>();
        for (int idx = tid; idx < gdnp_aux<C>() / 4; idx += TH) amql_cp_async16(ax + idx * 4, src + idx * 4);
    };
    const float* qk0 = conv + kh * KD;
    if (rows < C)
    {
        for (int idx = tid; idx < C * KD; idx += TH) { q[idx] = 0.f; k[idx] = 0.f; }
        __syncthreads();
    }
    rowsIn(q, qk0, min(C, rows));
    rowsIn(k, qk0 + keyDim, min(C, rows));
    auxIn(0);
    AMQL_CP_ASYNC_COMMIT();
    for (int c = 0; c < nC; c++)
    {
        const int r0 = c * C, n = min(C, rows - r0), next = r0 + C, nn = min(C, rows - next);
        float4 v[RT];
        #pragma unroll
        for (int a = 0; a < RT; a++)
        {
            const int t = rt * RT + a;
            v[a] = t < n ? *reinterpret_cast<const float4*>(conv + (long long)(r0 + t) * convDim + 2 * keyDim + h * vd + col)
                         : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        AMQL_CP_ASYNC_WAIT(0);
        __syncthreads();
        float ks[RT][4] = {}, qs[RT][4] = {};
        #pragma unroll 4
        for (int i = 0; i < KD; i += 4)
        {
            float4 s[4], ka[RT], qa[RT];
            #pragma unroll
            for (int j = 0; j < 4; j++) s[j] = *reinterpret_cast<const float4*>(S + (i + j) * VT + 4 * cq);
            #pragma unroll
            for (int a = 0; a < RT; a++)
            {
                ka[a] = *reinterpret_cast<const float4*>(k + (rt * RT + a) * KD + i);
                qa[a] = *reinterpret_cast<const float4*>(q + (rt * RT + a) * KD + i);
            }
            #pragma unroll
            for (int a = 0; a < RT; a++)
            {
                const float kv[4] = { ka[a].x, ka[a].y, ka[a].z, ka[a].w }, qv[4] = { qa[a].x, qa[a].y, qa[a].z, qa[a].w };
                #pragma unroll
                for (int j = 0; j < 4; j++)
                {
                    ks[a][0] = fmaf(kv[j], s[j].x, ks[a][0]); ks[a][1] = fmaf(kv[j], s[j].y, ks[a][1]);
                    ks[a][2] = fmaf(kv[j], s[j].z, ks[a][2]); ks[a][3] = fmaf(kv[j], s[j].w, ks[a][3]);
                    qs[a][0] = fmaf(qv[j], s[j].x, qs[a][0]); qs[a][1] = fmaf(qv[j], s[j].y, qs[a][1]);
                    qs[a][2] = fmaf(qv[j], s[j].z, qs[a][2]); qs[a][3] = fmaf(qv[j], s[j].w, qs[a][3]);
                }
            }
        }
        #pragma unroll
        for (int a = 0; a < RT; a++)
        {
            const int t = rt * RT + a;
            const float f = fk[t];
            *reinterpret_cast<float4*>(D + t * VT + 4 * cq) = make_float4(
                fmaf(-f, ks[a][0], v[a].x), fmaf(-f, ks[a][1], v[a].y), fmaf(-f, ks[a][2], v[a].z), fmaf(-f, ks[a][3], v[a].w));
            const float w = fq[t];
            #pragma unroll
            for (int j = 0; j < 4; j++) qs[a][j] *= w;
        }
        __syncthreads();
        if (nn > 0) rowsIn(q, qk0 + (long long)next * convDim, nn);   // the queries are read

        // Lower-triangular products over D: rows s ≤ t of this thread's columns.
        auto lower = [&](const float* mT, float o[RT][4])
        {
            const int last = rt * RT + RT;
            for (int s = 0; s < last; s++)
            {
                const float4 d = *reinterpret_cast<const float4*>(D + s * VT + 4 * cq);
                #pragma unroll
                for (int a = 0; a < RT; a++)
                {
                    const float m = mT[s * C + rt * RT + a];
                    o[a][0] = fmaf(m, d.x, o[a][0]); o[a][1] = fmaf(m, d.y, o[a][1]);
                    o[a][2] = fmaf(m, d.z, o[a][2]); o[a][3] = fmaf(m, d.w, o[a][3]);
                }
            }
        };
        float dl[RT][4] = {};
        lower(ax, dl);
        __syncthreads();
        #pragma unroll
        for (int a = 0; a < RT; a++)
            *reinterpret_cast<float4*>(D + (rt * RT + a) * VT + 4 * cq) = make_float4(dl[a][0], dl[a][1], dl[a][2], dl[a][3]);
        __syncthreads();
        lower(ax + C * C, qs);
        #pragma unroll
        for (int a = 0; a < RT; a++)
        {
            const int t = rt * RT + a;
            if (t < n)
                *reinterpret_cast<float4*>(out + (long long)(r0 + t) * valueDim + h * vd + col) =
                    make_float4(qs[a][0] * scale, qs[a][1] * scale, qs[a][2] * scale, qs[a][3] * scale);
        }

        float4 sv[IT];
        const float eg = eL[0];
        #pragma unroll
        for (int i = 0; i < IT; i++)
        {
            const float4 s = *reinterpret_cast<const float4*>(S + (i0 + i) * VT + 4 * cq);
            sv[i] = make_float4(s.x * eg, s.y * eg, s.z * eg, s.w * eg);
        }
        #pragma unroll 4
        for (int t = 0; t < C; t++)
        {
            float4 d = *reinterpret_cast<const float4*>(D + t * VT + 4 * cq);
            const float f = fu[t];
            d.x *= f; d.y *= f; d.z *= f; d.w *= f;
            #pragma unroll
            for (int i = 0; i < IT; i += 4)
            {
                const float4 kq = *reinterpret_cast<const float4*>(k + t * KD + i0 + i);
                const float kv[4] = { kq.x, kq.y, kq.z, kq.w };
                #pragma unroll
                for (int j = 0; j < 4; j++)
                {
                    sv[i + j].x = fmaf(kv[j], d.x, sv[i + j].x); sv[i + j].y = fmaf(kv[j], d.y, sv[i + j].y);
                    sv[i + j].z = fmaf(kv[j], d.z, sv[i + j].z); sv[i + j].w = fmaf(kv[j], d.w, sv[i + j].w);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < IT; i++) *reinterpret_cast<float4*>(S + (i0 + i) * VT + 4 * cq) = sv[i];
        if (nn > 0)
        {
            rowsIn(k, qk0 + keyDim + (long long)next * convDim, nn);
            auxIn(c + 1);
        }
        AMQL_CP_ASYNC_COMMIT();
    }
    AMQL_CP_ASYNC_WAIT(0);
    #pragma unroll
    for (int i = 0; i < IT; i++)
        *reinterpret_cast<float4*>(st + (long long)(i0 + i) * vd) = *reinterpret_cast<const float4*>(S + (i0 + i) * VT + 4 * cq);
}

// z-gated RMSNorm over each value head, in place. Block (value head, 8 rows): a warp a row.
__global__ void gdnp_gate_norm_kernel(float* o, int valueDim, int vd, int rows, const float* __restrict__ proj, int ldp, int zOff,
    const float* __restrict__ normW, float eps, int gateAct)
{
    pdl_enter();
    const int h = blockIdx.x, r = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    float4* row = reinterpret_cast<float4*>(o + (long long)r * valueDim + h * vd);
    const float4* z = reinterpret_cast<const float4*>(proj + (long long)r * ldp + zOff + h * vd);
    const float4* w = reinterpret_cast<const float4*>(normW);
    constexpr int MAX = 2;   // vd up to 256
    float4 x[MAX], zv[MAX];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < MAX; i++)
    {
        const int d = lane + 32 * i;
        if (d * 4 >= vd) continue;
        x[i] = row[d]; zv[i] = z[d];
        ss += x[i].x * x[i].x + x[i].y * x[i].y + x[i].z * x[i].z + x[i].w * x[i].w;
    }
    const float inv = rsqrtf(warp_sum(ss) / vd + eps);
    #pragma unroll
    for (int i = 0; i < MAX; i++)
    {
        const int d = lane + 32 * i;
        if (d * 4 >= vd) continue;
        const float4 nw = w[d];
        auto gate = [&](float a) { return gateAct ? sigmoidf_(a) : silu(a); };
        row[d] = make_float4(x[i].x * inv * nw.x * gate(zv[i].x), x[i].y * inv * nw.y * gate(zv[i].y),
                             x[i].z * inv * nw.z * gate(zv[i].z), x[i].w * inv * nw.w * gate(zv[i].w));
    }
}

template <typename F> bool gdnp_smem(F* kernel, size_t bytes)
{
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess;
}

struct GdnPrompt
{
    const float* proj; int ldp, rows, keyDim, valueDim, nk, nv, vd;
    const float *aLog, *dtBias; float *state, *conv, *out; int bOff, aOff;
};

template <int KD, int C, int VT, int RT>
int gdnp_run(Engine* e, const GdnPrompt& p)
{
    const int convDim = 2 * p.keyDim + p.valueDim, nC = (p.rows + C - 1) / C;
    const size_t need = (size_t)p.nv * nC * gdnp_aux<C>();
    const size_t prepSm = sizeof(float) * (2 * C * KD + 3 * C * C + 2 * C), scanSm = sizeof(float) * gdnp_scan_floats<KD, C, VT>();
    static int ready = -1;
    if (ready < 0) ready = gdnp_smem(gdnp_prep_kernel<KD, C>, prepSm) && gdnp_smem(gdnp_scan_kernel<KD, C, VT, RT>, scanSm) ? 1 : 0;
    if (!ready) return -100;
    if (need > e->chunkElems)
    {
        if (e->chunk) cudaFree(e->chunk);
        e->chunk = nullptr;
        e->chunkElems = 0;
        if (cudaMalloc(&e->chunk, need * sizeof(float)) != cudaSuccess) return -2;
        e->chunkElems = need;
    }
    launch(gdnp_prep_kernel<KD, C>, dim3(p.nk, nC), 256, prepSm, e->stream, p.conv, convDim, p.keyDim, p.proj, p.ldp, p.bOff, p.aOff,
        p.aLog, p.dtBias, p.rows, p.nk, p.nv, e->chunk);
    launch(gdnp_scan_kernel<KD, C, VT, RT>, dim3(p.vd / VT, p.nv), C / RT * (VT / 4), scanSm, e->stream, p.conv, convDim, p.keyDim,
        e->chunk, p.rows, p.nk, p.nv, p.vd, p.state, p.out, p.valueDim);
    return 0;
}

}   // namespace

/// amqe_gdn over the rows of a prompt chunk: the same arguments and results (they round
/// differently). -100 for a shape it does not take: use amqe_gdn.
AMQE_EXPORT int amqe_gdn_prompt(Engine* e, const float* proj, int ldp, int rows, int keyDim, int valueDim,
    int nk, int nv, int kd, int vd, const float* convW, int kernel, float* history,
    const float* aLog, const float* dtBias, const float* normW, float normEps,
    float* state, float* conv, float* out, int gateAct)
{ AMQL_BIND_DEVICE();
    const int convDim = 2 * keyDim + valueDim, bOff = convDim + valueDim, aOff = bOff + nv;
    static int off = -1;
    if (off < 0) { const char* v = getenv("AMQE_GDN_PROMPT"); off = v && v[0] == '0' ? 1 : 0; }   // 0: amqe_gdn's own paths
    if (off || rows < 1 || kd != 128 || vd % 64 != 0 || vd > 256 || nv % nk != 0 || kernel < 2 || kernel > 9 || convDim % 4 != 0 || valueDim % 4 != 0) return -100;
    launch(gdnp_conv_kernel, dim3((convDim + 127) / 128, (rows + GDN_CONV_ROWS - 1) / GDN_CONV_ROWS), 128, 0, e->stream,
        proj, ldp, rows, convDim, convW, kernel, history, conv);
    launch(gdnp_conv_advance_kernel, (convDim + 127) / 128, 128, 0, e->stream, proj, ldp, rows, convDim, kernel, history);
    const GdnPrompt p{ proj, ldp, rows, keyDim, valueDim, nk, nv, vd, aLog, dtBias, state, conv, out, bOff, aOff };
    // 64 value columns a block where the heads alone keep every SM busy (a head's rows are read by fewer
    // blocks); 32 on a larger device, which would leave SMs idle.
    const int rc = nv * (vd / 64) >= sm_count() ? gdnp_run<128, 32, 64, 2>(e, p) : gdnp_run<128, 32, 32, 2>(e, p);
    if (rc) return rc;
    launch(gdnp_gate_norm_kernel, dim3(nv, (rows + 7) / 8), 256, 0, e->stream, out, valueDim, vd, rows, proj, ldp, convDim, normW, normEps, gateAct);
    return ok(cudaGetLastError());
}

// ── a verify's state after the rows it keeps ───────────────────────────────

constexpr int GDN_RESTORE = 32;   // layers a launch
struct GdnRestoreArgs { float* state[GDN_RESTORE]; const float* snap[GDN_RESTORE]; GdnSnap at[GDN_RESTORE]; int rows; };

// x: the value head; y: the layer. Each element as gdn_scan_few_kernel steps it: s·decay, then k·Δ added.
__global__ void __launch_bounds__(256) gdn_restore_kernel(GdnRestoreArgs a)
{
    pdl_enter();
    const GdnSnap at = a.at[blockIdx.y];
    const int h = blockIdx.x;
    if (h >= at.nv) return;
    const float* snap = a.snap[blockIdx.y];
    const float* keys = snap + at.keys() + h / (at.nv / at.nk) * at.kd;
    const float* deltas = snap + at.deltas() + h * at.vd;
    const long long from = (long long)h * at.kd * at.vd;
    float decay[kGdnFewRows];
    for (int r = 0; r < a.rows; r++) decay[r] = snap[at.decays() + (long long)r * at.nv + h];
    for (int i = threadIdx.x; i < at.kd * at.vd / 4; i += blockDim.x)
    {
        const int row = i / (at.vd / 4), col = i % (at.vd / 4) * 4;
        float4 s = *reinterpret_cast<const float4*>(snap + from + i * 4LL);
        for (int r = 0; r < a.rows; r++)
        {
            const float k = keys[(long long)r * at.nk * at.kd + row];
            const float4 d = *reinterpret_cast<const float4*>(deltas + (long long)r * at.nv * at.vd + col);
            s.x *= decay[r]; s.y *= decay[r]; s.z *= decay[r]; s.w *= decay[r];
            s.x = fmaf(k, d.x, s.x); s.y = fmaf(k, d.y, s.y); s.z = fmaf(k, d.z, s.z); s.w = fmaf(k, d.w, s.w);
        }
        *reinterpret_cast<float4*>(a.state[blockIdx.y] + from + i * 4LL) = s;
    }
}

/// Bytes of a layer's snapshot: what amqe_gdn's stateSnap must hold.
AMQE_EXPORT long long amqe_gdn_snap_bytes(int nk, int nv, int kd, int vd) { return GdnSnap{ nk, nv, kd, vd }.floats() * 4; }

/// states[i] = layer i's state after the first `rows` rows of the last amqe_gdn that wrote snaps[i],
/// the same bits as had it run those rows alone. shapes: nk, nv, kd, vd a layer.
AMQE_EXPORT int amqe_gdn_restore(Engine* e, float* const* states, const float* const* snaps, const int* shapes, int n, int rows)
{ AMQL_BIND_DEVICE();
    if (n < 1 || rows < 1 || rows > kGdnFewRows) return -100;
    for (int i0 = 0; i0 < n; i0 += GDN_RESTORE)
    {
        GdnRestoreArgs a{};
        a.rows = rows;
        const int m = n - i0 < GDN_RESTORE ? n - i0 : GDN_RESTORE;
        int heads = 0;
        for (int i = 0; i < m; i++)
        {
            const int* s = shapes + 4 * (i0 + i);
            a.state[i] = states[i0 + i];
            a.snap[i] = snaps[i0 + i];
            a.at[i] = GdnSnap{ s[0], s[1], s[2], s[3] };
            if (s[1] > heads) heads = s[1];
        }
        launch(gdn_restore_kernel, dim3(heads, m), 256, 0, e->stream, a);
    }
    return ok(cudaGetLastError());
}
