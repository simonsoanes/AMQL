// amql_streams.cu — the delta rule with several writes per token, on the device
// (the CPU reference is src/Amql.Inference/DeltaStepsKernel.cs; the P/Invoke
// declarations are src/Amql.Inference/DeltaStepsNative.cs).
//
//   amqe_delta_steps            `steps` delta-rule writes a token on a caller-owned state, one read
//   amqe_gated_group_norm       y = x · silu(z), RMS-normalised over runs of channels, weighted
//
// Nothing here knows a model: every width and layout is the caller's. Neither
// kernel keeps state of its own: a sequence's state is a buffer the caller
// passes on every call, no position is read, there is no scratch, and a row's
// arithmetic does not depend on how many rows a launch has, so a decode step's
// calls are captured into its CUDA graph and rows of different sequences can
// share a launch.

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

unsigned grid_of(long long total, int threads) { return (unsigned)((total + threads - 1) / threads); }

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
