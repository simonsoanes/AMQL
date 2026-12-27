// amql_streams.cu — the delta rule with several writes per token, and what a
// stack on a residual of several streams needs beside it (the CPU references
// are src/Amql.Inference/DeltaStepsKernel.cs and GenericRuntime.StreamResidual.cs;
// the P/Invoke declarations DeltaStepsNative.cs and GpuEngine.StreamResidual.cs).
//
//   amqe_delta_steps            `steps` delta-rule writes a token on a caller-owned state, one read
//   amqe_gated_group_norm       y = x · silu(z), RMS-normalised over runs of channels, weighted
//   amqe_stream_read            out = Σ_s coef_s · x_s
//   amqe_stream_write           x_s = keep_s · x_s + write_s · branch, in place
//   amqe_clamped_relu_squared   x = relu(c · tanh(x / c))², in place
//   amqe_rows_put               rows copied to a sequence's rows from its position on
//   amqe_token_select           each row's top-k keys by Σ_h w_h · relu(q_h · key)
//   amqe_latent_experts         Σ_e w_e · down_e · act(up_e · z) over each row's experts
//
// Nothing here knows a model: every width, coefficient and layout is the
// caller's. No kernel keeps state of its own: a sequence's state and rows are
// buffers the caller passes on every call, a position is read from device
// memory, and a row's arithmetic does not depend on how many rows a launch
// has, so a decode step's calls are captured into its CUDA graph. The delta
// kernels read no position and use no scratch, so rows of different sequences
// can share their launches.

#include "amql_engine.h"
#include <math.h>

namespace {

struct DeltaArgs
{
    const float* q; const float* k; const float* v; const float* g; const float* beta;
    int ldq, ldk, ldv, ldg, ldb;
    int rows, steps, keyGroups, heads, kDim, vDim, headMajor, decayPerKey;
    float* state; float* const* states;
    float* out; int ldo;
};

// One block a value head (and, for a batch, a row): a thread owns one value
// column of the head's state [kDim x vDim] and walks the rows in order.
__global__ void delta_steps_kernel(DeltaArgs a)
{
    pdl_enter();
    const int h = blockIdx.x;
    const int group = h / (a.heads / a.keyGroups);
    const bool batch = a.states != nullptr;
    const int first = batch ? blockIdx.y : 0, last = batch ? blockIdx.y + 1 : a.rows;
    float* S = (batch ? a.states[blockIdx.y] : a.state) + (long long)h * a.kDim * a.vDim;
    const float qScale = rsqrtf((float)a.kDim);
    for (int d = threadIdx.x; d < a.vDim; d += blockDim.x)
    {
        for (int t = first; t < last; t++)
        {
            const float* gRow = a.g + (long long)t * a.ldg;
            const float decay = a.decayPerKey ? 1.f : expf(gRow[h]);
            for (int s = 0; s < a.steps; s++)
            {
                const int ko = a.headMajor ? (group * a.steps + s) * a.kDim : (s * a.keyGroups + group) * a.kDim;
                const int vo = a.headMajor ? (h * a.steps + s) * a.vDim : (s * a.heads + h) * a.vDim;
                const int bo = a.headMajor ? h * a.steps + s : s * a.heads + h;
                const float* kp = a.k + (long long)t * a.ldk + ko;
                float n2 = 0.f;
                for (int kk = 0; kk < a.kDim; kk++) n2 = fmaf(kp[kk], kp[kk], n2);
                const float inv = rsqrtf(n2 + 1e-6f);
                float pred = 0.f;
                for (int kk = 0; kk < a.kDim; kk++)
                {
                    float sv = S[(long long)kk * a.vDim + d];
                    if (s == 0)
                    {
                        sv *= a.decayPerKey ? expf(gRow[h * a.kDim + kk]) : decay;
                        S[(long long)kk * a.vDim + d] = sv;
                    }
                    pred = fmaf(sv, kp[kk] * inv, pred);
                }
                const float delta = (a.v[(long long)t * a.ldv + vo + d] - pred) * a.beta[(long long)t * a.ldb + bo];
                for (int kk = 0; kk < a.kDim; kk++)
                    S[(long long)kk * a.vDim + d] = fmaf(kp[kk] * inv, delta, S[(long long)kk * a.vDim + d]);
            }
            const float* qp = a.q + (long long)t * a.ldq + group * a.kDim;
            float n2 = 0.f;
            for (int kk = 0; kk < a.kDim; kk++) n2 = fmaf(qp[kk], qp[kk], n2);
            const float inv = rsqrtf(n2 + 1e-6f) * qScale;
            float o = 0.f;
            for (int kk = 0; kk < a.kDim; kk++) o = fmaf(S[(long long)kk * a.vDim + d], qp[kk] * inv, o);
            a.out[(long long)t * a.ldo + h * a.vDim + d] = o;
        }
    }
}

__global__ void gated_group_norm_kernel(const float* x, int ldx, const float* z, int ldz, int rows, int width, int group,
    const float* __restrict__ weight, float eps, float* out, int ldo)
{
    pdl_enter();
    const int groups = width / group;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)rows * groups) return;
    const long long r = idx / groups;
    const int c0 = (int)(idx % groups) * group;
    const float* xr = x + r * ldx + c0;
    const float* zr = z + r * ldz + c0;
    float ss = 0.f;
    for (int i = 0; i < group; i++)
    {
        const float y = xr[i] * silu(zr[i]);
        ss = fmaf(y, y, ss);
    }
    const float inv = rsqrtf(ss / group + eps);
    float* o = out + r * ldo + c0;
    for (int i = 0; i < group; i++) o[i] = xr[i] * silu(zr[i]) * inv * weight[c0 + i];
}

// ── a residual of several streams ───────────────────────────────────────────

__global__ void stream_read_kernel(const float* __restrict__ x, int streams, int hidden, const float* __restrict__ coef,
    float* __restrict__ out, long long total)
{
    pdl_enter();
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float* row = x + idx / hidden * streams * hidden + idx % hidden;
    float v = 0.f;
    for (int s = 0; s < streams; s++) v = fmaf(coef[s], row[(long long)s * hidden], v);
    out[idx] = v;
}

__global__ void stream_write_kernel(float* __restrict__ x, int streams, int hidden, const float* __restrict__ branch,
    const float* __restrict__ write, const float* __restrict__ keep, long long total)
{
    pdl_enter();
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float* row = x + idx / hidden * streams * hidden + idx % hidden;
    const float b = branch[idx];
    for (int s = 0; s < streams; s++)
    {
        const float old = row[(long long)s * hidden];
        row[(long long)s * hidden] = fmaf(write[s], b, keep ? keep[s] * old : old);
    }
}

__device__ __forceinline__ float clamped_relu_squared(float x, float clamp)
{
    const float v = clamp * tanhf(x / clamp);
    return v > 0.f ? v * v : 0.f;
}

__global__ void clamped_relu_squared_kernel(float* x, long long total, float clamp)
{
    pdl_enter();
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) x[idx] = clamped_relu_squared(x[idx], clamp);
}

// ── per-token key selection ─────────────────────────────────────────────────

__global__ void rows_put_kernel(const float* __restrict__ x, int cols, float* __restrict__ dst, const int* pos, long long total)
{
    pdl_enter();
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) dst[(long long)pos[0] * cols + idx] = x[idx];
}

struct SelectArgs
{
    const float* q; int ldq; const float* w; int ldw; int heads, d;
    const float* keys; const int* pos;
    int row0, rows, topK; float wScale; float* scores; long long ldScores; int* sel;
};

// scores[r][j] = Σ_h w_h · relu(q_h · key_j) for the keys row r sees; skipped
// when it keeps them all.
__global__ void token_scores_kernel(SelectArgs a)
{
    pdl_enter();
    const int r = blockIdx.y;
    const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int n = a.pos[0] + a.row0 + r + 1;
    if (n <= a.topK || j >= n || j >= a.ldScores) return;
    const float* key = a.keys + j * a.d;
    const float* q = a.q + (long long)r * a.ldq;
    const float* w = a.w + (long long)r * a.ldw;
    float total = 0.f;
    for (int h = 0; h < a.heads; h++)
    {
        float dot = 0.f;
        for (int c = 0; c < a.d; c++) dot = fmaf(q[h * a.d + c], key[c], dot);
        total = fmaf(w[h] * a.wScale, dot > 0.f ? dot : 0.f, total);
    }
    a.scores[(long long)r * a.ldScores + j] = total;
}

// Orders floats as unsigned integers (the two zeros alike).
__device__ __forceinline__ unsigned int order_key(float f)
{
    if (f == 0.f) return 0x80000000u;
    const unsigned int b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// One block a row: the top-k threshold by bisection on the ordered bits, then
// the kept keys in ascending order, ties at the threshold to the lower index.
__global__ void token_select_kernel(SelectArgs a)
{
    pdl_enter();
    __shared__ int count;
    __shared__ int gtc[256], eqc[256], start[256], eqStart[256];
    const int r = blockIdx.x, tid = threadIdx.x, T = blockDim.x;
    int* sel = a.sel + (long long)r * a.topK;
    const int n = a.pos[0] + a.row0 + r + 1;
    if (n <= a.topK)
    {
        for (int t = tid; t < a.topK; t += T) sel[t] = t < n ? t : -1;
        return;
    }
    const float* s = a.scores + (long long)r * a.ldScores;
    unsigned int thr = 0;
    for (int bit = 31; bit >= 0; bit--)
    {
        const unsigned int cand = thr | (1u << bit);
        if (tid == 0) count = 0;
        __syncthreads();
        int c = 0;
        for (int j = tid; j < n; j += T) c += order_key(s[j]) >= cand ? 1 : 0;
        atomicAdd(&count, c);
        __syncthreads();
        if (count >= a.topK) thr = cand;
        __syncthreads();
    }
    const int chunk = (n + T - 1) / T;
    const int j0 = tid * chunk, j1 = min(n, j0 + chunk);
    int gt = 0, eq = 0;
    for (int j = j0; j < j1; j++)
    {
        const unsigned int key = order_key(s[j]);
        gt += key > thr ? 1 : 0;
        eq += key == thr ? 1 : 0;
    }
    gtc[tid] = gt;
    eqc[tid] = eq;
    __syncthreads();
    if (tid == 0)
    {
        int above = 0;
        for (int i = 0; i < T; i++) above += gtc[i];
        const int need = a.topK - above;
        int o = 0, seen = 0;
        for (int i = 0; i < T; i++)
        {
            start[i] = o;
            eqStart[i] = seen;
            const int room = need - seen;
            o += gtc[i] + min(eqc[i], room > 0 ? room : 0);
            seen += eqc[i];
        }
        count = need;
    }
    __syncthreads();
    const int need = count;
    int o = start[tid], seen = eqStart[tid];
    for (int j = j0; j < j1; j++)
    {
        const unsigned int key = order_key(s[j]);
        if (key > thr) sel[o++] = j;
        else if (key == thr)
        {
            if (seen < need) sel[o++] = j;
            seen++;
        }
    }
}

// ── routed experts in a latent width ────────────────────────────────────────

struct ExpertArgs
{
    const float* z; int ldz; int rows; const int* idx; const float* wts; int topK;
    const void* w; const unsigned char* scales; int inter, latent;
    float clamp; float* hid; float* out; int ldo;
};

// hid[r][slot][j] = act(up[e][j] · z[r]): a thread a hidden unit.
template <typename WT>
__global__ void experts_up_kernel(ExpertArgs a)
{
    pdl_enter();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int slot = blockIdx.y, r = blockIdx.z;
    if (j >= a.inter) return;
    const int e = a.idx[(long long)r * a.topK + slot];
    const WT* w = static_cast<const WT*>(a.w);
    const long long base = ((long long)e * a.inter + j) * a.latent;
    const float* z = a.z + (long long)r * a.ldz;
    float acc = 0.f, v[8];
    for (int c = 0; c < a.latent; c += 8)
    {
        loadw(w, a.scales, base + c, v);
        #pragma unroll
        for (int i = 0; i < 8; i++) acc = fmaf(v[i], z[c + i], acc);
    }
    a.hid[((long long)r * a.topK + slot) * a.inter + j] = clamped_relu_squared(acc, a.clamp);
}

// out[r][i] = Σ_slot w_slot · (down[e][i] · hid[r][slot]): a thread an output.
template <typename WT>
__global__ void experts_down_kernel(ExpertArgs a)
{
    pdl_enter();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= a.latent) return;
    const WT* w = static_cast<const WT*>(a.w);
    float total = 0.f;
    for (int slot = 0; slot < a.topK; slot++)
    {
        const int e = a.idx[(long long)r * a.topK + slot];
        const long long base = ((long long)e * a.latent + i) * a.inter;
        const float* h = a.hid + ((long long)r * a.topK + slot) * a.inter;
        float acc = 0.f, v[8];
        for (int c = 0; c < a.inter; c += 8)
        {
            loadw(w, a.scales, base + c, v);
            #pragma unroll
            for (int k = 0; k < 8; k++) acc = fmaf(v[k], h[c + k], acc);
        }
        total = fmaf(a.wts[(long long)r * a.topK + slot], acc, total);
    }
    a.out[(long long)r * a.ldo + i] = total;
}

unsigned grid_of(long long total, int threads) { return (unsigned)((total + threads - 1) / threads); }

// Weight types as the managed side numbers them (GpuEngine: BF16 0, F32 1, MXFP4 3).

int launch_up(Engine* e, int type, dim3 grid, const ExpertArgs& a)
{
    switch (type)
    {
        case 0: launch(experts_up_kernel<__nv_bfloat16>, grid, 128, 0, e->stream, a); break;
        case 1: launch(experts_up_kernel<float>, grid, 128, 0, e->stream, a); break;
        case 3: launch(experts_up_kernel<Fp4Mx>, grid, 128, 0, e->stream, a); break;
        default: return -100;
    }
    return ok(cudaGetLastError());
}

int launch_down(Engine* e, int type, dim3 grid, const ExpertArgs& a)
{
    switch (type)
    {
        case 0: launch(experts_down_kernel<__nv_bfloat16>, grid, 128, 0, e->stream, a); break;
        case 1: launch(experts_down_kernel<float>, grid, 128, 0, e->stream, a); break;
        case 3: launch(experts_down_kernel<Fp4Mx>, grid, 128, 0, e->stream, a); break;
        default: return -100;
    }
    return ok(cudaGetLastError());
}

}  // namespace

/// The delta rule with `steps` writes a token (the device counterpart of DeltaStepsKernel.Recurrent).
/// Per row: q [keyGroups · kDim], k [steps · keyGroups · kDim], v [steps · heads · vDim],
/// beta [steps · heads] (sigmoid applied), g [heads] the log-decay, or with decayPerKey
/// [heads · kDim]; each buffer with its own row stride. headMajor 1 lays k, v and beta out
/// [head, step, dim], 0 [step, head, dim]. q and k arrive raw: L2-normalised here (eps 1e-6),
/// q scaled by kDim^-0.5. Value head h reads key group h / (heads / keyGroups). Per token and head:
/// the state decays, each step writes S += k ⊗ ((v − Sᵀk) · beta), and the output is Sᵀq.
/// State: f32 [heads][kDim][vDim], caller-owned, advanced in place. With `state`, the rows are
/// one sequence's in order; with `states` (a device array of `rows` pointers), row r is one token
/// of the sequence whose state is states[r]. out [rows, heads · vDim], head-major.
/// Returns -100 for a geometry it does not take (vDim over 1024).
AMQE_EXPORT int amqe_delta_steps(Engine* e, const float* q, int ldq, const float* k, int ldk, const float* v, int ldv,
    const float* g, int ldg, const float* beta, int ldb, int rows, int steps, int keyGroups, int heads, int kDim, int vDim,
    int headMajor, int decayPerKey, float* state, float* const* states, float* out, int ldo)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || steps < 1 || keyGroups < 1 || heads < keyGroups || heads % keyGroups != 0 || kDim < 1 || vDim < 1 ||
        !q || !k || !v || !g || !beta || !out || (!state == !states)) return -4205;
    if (vDim > 1024) return -100;
    DeltaArgs a{ q, k, v, g, beta, ldq, ldk, ldv, ldg, ldb, rows, steps, keyGroups, heads, kDim, vDim, headMajor, decayPerKey,
        state, states, out, ldo };
    const int threads = vDim <= 32 ? 32 : ((vDim + 31) / 32) * 32;
    launch(delta_steps_kernel, dim3(heads, states ? rows : 1), threads, 0, e->stream, a);
    return ok(cudaGetLastError());
}

/// out = x · silu(z), each run of `group` channels RMS-normalised (y / √(mean(y²) + eps)), times
/// weight [width] (the device counterpart of DeltaStepsKernel.GatedGroupNorm). out may be x.
AMQE_EXPORT int amqe_gated_group_norm(Engine* e, const float* x, int ldx, const float* z, int ldz, int rows, int width, int group,
    const float* weight, float eps, float* out, int ldo)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || width < 1 || group < 1 || width % group != 0 || !x || !z || !weight || !out) return -4206;
    launch(gated_group_norm_kernel, grid_of((long long)rows * (width / group), 128), 128, 0, e->stream,
        x, ldx, z, ldz, rows, width, group, weight, eps, out, ldo);
    return ok(cudaGetLastError());
}

/// out [rows, hidden] = Σ_s coef[s] · x[r][s] of x [rows, streams · hidden].
AMQE_EXPORT int amqe_stream_read(Engine* e, const float* x, int rows, int streams, int hidden, const float* coef, float* out)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || streams < 1 || hidden < 1 || !x || !coef || !out) return -4201;
    const long long total = (long long)rows * hidden;
    launch(stream_read_kernel, grid_of(total, 256), 256, 0, e->stream, x, streams, hidden, coef, out, total);
    return ok(cudaGetLastError());
}

/// Every stream of x [rows, streams · hidden] in place: x_s = keep[s] · x_s + write[s] · branch
/// (keep null: 1), branch [rows, hidden].
AMQE_EXPORT int amqe_stream_write(Engine* e, float* x, int rows, int streams, int hidden, const float* branch,
    const float* write, const float* keep)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || streams < 1 || hidden < 1 || !x || !branch || !write) return -4202;
    const long long total = (long long)rows * hidden;
    launch(stream_write_kernel, grid_of(total, 256), 256, 0, e->stream, x, streams, hidden, branch, write, keep, total);
    return ok(cudaGetLastError());
}

/// x = relu(clamp · tanh(x / clamp))² over n values, in place.
AMQE_EXPORT int amqe_clamped_relu_squared(Engine* e, float* x, long long n, float clamp)
{ AMQL_BIND_DEVICE();
    if (n < 1 || !x || !(clamp > 0.f)) return -4203;
    launch(clamped_relu_squared_kernel, grid_of(n, 256), 256, 0, e->stream, x, n, clamp);
    return ok(cudaGetLastError());
}

/// x [rows, cols] copied to dst's rows pos[0], pos[0] + 1, ... (a sequence's f32 rows by position).
AMQE_EXPORT int amqe_rows_put(Engine* e, const float* x, int rows, int cols, float* dst, const int* pos)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || cols < 1 || !x || !dst || !pos) return -4207;
    const long long total = (long long)rows * cols;
    launch(rows_put_kernel, grid_of(total, 256), 256, 0, e->stream, x, cols, dst, pos, total);
    return ok(cudaGetLastError());
}

/// Each row's key list, sel [rows x topK] int32 ascending, -1 past its count. Row r stands at
/// p = pos[0] + row0 + r and sees keys 0..p of keys [positions, d]; it keeps them all when there are
/// at most topK, else the topK with the highest Σ_h w[h] · wScale · relu(q_h · key) (ties to the
/// lower key). q [rows, heads · d], w [rows, heads]. scores is scratch of [rows x ldScores] floats,
/// ldScores at least the keys the last row sees.
AMQE_EXPORT int amqe_token_select(Engine* e, const float* q, int ldq, const float* w, int ldw, int heads, int d,
    const float* keys, const int* pos, int row0, int rows, int topK, float wScale, float* scores, long long ldScores, int* sel)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || heads < 1 || d < 1 || topK < 1 || !q || !w || !keys || !pos || !scores || !sel || ldScores < 1) return -4208;
    SelectArgs a{ q, ldq, w, ldw, heads, d, keys, pos, row0, rows, topK, wScale, scores, ldScores, sel };
    launch(token_scores_kernel, dim3(grid_of(ldScores, 256), rows), 256, 0, e->stream, a);
    launch(token_select_kernel, dim3(rows), 256, 0, e->stream, a);
    return ok(cudaGetLastError());
}

/// out [rows, latent] = Σ_t wts[r][t] · down[e] · act(up[e] · z[r]), e = idx[r][t], act(v) =
/// relu(clamp · tanh(v / clamp))²: ungated experts stacked [experts, inter, latent] (up) and
/// [experts, latent, inter] (down), each BF16 (type 0), f32 (1) or MXFP4 (3: packed E2M1 with an
/// E8M0 scale per 32, its scales given). hid is scratch of [rows x topK x inter] floats. inter and
/// latent are multiples of 8 (of 32 for MXFP4). -100: a form it does not take.
AMQE_EXPORT int amqe_latent_experts(Engine* e, const float* z, int ldz, int rows, const int* idx, const float* wts, int topK,
    const void* up, const unsigned char* upScales, int upType, const void* down, const unsigned char* downScales, int downType,
    int inter, int latent, float clamp, float* hid, float* out, int ldo)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || topK < 1 || !z || !idx || !wts || !up || !down || !hid || !out || !(clamp > 0.f)) return -4210;
    if (inter % 8 != 0 || latent % 8 != 0) return -100;
    if ((upType == 3 && (latent % 32 != 0 || !upScales)) || (downType == 3 && (inter % 32 != 0 || !downScales))) return -100;
    const ExpertArgs u{ z, ldz, rows, idx, wts, topK, up, upScales, inter, latent, clamp, hid, out, ldo };
    if (int rc = launch_up(e, upType, dim3(grid_of(inter, 128), topK, rows), u)) return rc;
    const ExpertArgs dn{ z, ldz, rows, idx, wts, topK, down, downScales, inter, latent, clamp, hid, out, ldo };
    return launch_down(e, downType, dim3(grid_of(latent, 128), rows), dn);
}
