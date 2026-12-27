// amql_branch.cu — elementwise kernels for stacks of single-branch layers and
// for a state loop with pass conditioning (docs/depth-ops.md; the managed side
// is src/Amql.Inference/GpuEngine.Branches.cs, the CPU reference
// GenericRuntime.Branches.cs). Each is a launch on the engine's stream that
// reads no position, so a decode step's calls are captured into its CUDA graph.
//
//   amqe_rows_affine        out = a ⊙ x + b + c ⊙ y, a, b, c one vector for every row
//                           (a pre-norm's scale and shift, a gated branch joining the
//                           residual, a loop's conditioned re-entry)
//   amqe_rows_relu_squared  x = relu(x)², in place
//   amqe_causal_conv_silu   a depthwise causal convolution with its history, then SiLU
//   amqe_decay_gates        g = −exp(rate) ⊙ softplus(a + bias), beta = sigmoid(b) (a delta rule's gates)
//   amqe_rows_activate      x = silu(x) or relu(x), in place
//   amqe_state_blend        out = state + exit ⊙ sigmoid(p + bias) ⊙ gain ⊙ (x − state)
//
// Nothing here knows a model: the vectors are the caller's.

#include "amql_gpu.h"
#include <math.h>

#if defined(_WIN32)
  #define BRANCH_EXPORT extern "C" __declspec(dllexport)
#else
  #define BRANCH_EXPORT extern "C" __attribute__((visibility("default")))
#endif

struct Engine;
extern "C" cudaStream_t amqe_stream(Engine* e);

namespace {

__global__ void k_rows_affine(const float* x, const float* __restrict__ a, const float* __restrict__ b,
    const float* y, const float* __restrict__ c, float* out, int d, long long total)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int i = (int)(idx % d);
    float v = x[idx] * (a ? a[i] : 1.f);
    if (b) v += b[i];
    if (y) v += y[idx] * (c ? c[i] : 1.f);
    out[idx] = v;
}

__global__ void k_relu_squared(float* x, long long total)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float v = x[idx];
    x[idx] = v > 0.f ? v * v : 0.f;
}

// A thread a channel, its rows in order: the window lives in registers, so the
// output may overwrite the input. history [channels x (kernel - 1)], entry 0 the
// most recent input, is advanced to the last rows.
__global__ void k_causal_conv_silu(const float* x, int ldx, int T, int channels, const float* __restrict__ w, int kernel,
    float* __restrict__ history, float* out, int ldo)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int hl = kernel - 1;
    float win[16];   // win[0] the oldest of the kernel - 1 inputs before the row
    for (int i = 0; i < hl; i++) win[i] = history[(long long)c * hl + (hl - 1 - i)];
    float wc[16];
    for (int i = 0; i < kernel; i++) wc[i] = w[(long long)c * kernel + i];
    for (int t = 0; t < T; t++)
    {
        const float cur = x[(long long)t * ldx + c];
        float acc = 0.f;
        for (int i = 0; i < hl; i++) acc += wc[i] * win[i];
        acc += wc[hl] * cur;
        out[(long long)t * ldo + c] = acc / (1.f + expf(-acc));
        for (int i = 0; i + 1 < hl; i++) win[i] = win[i + 1];
        if (hl > 0) win[hl - 1] = cur;
    }
    for (int i = 0; i < hl; i++) history[(long long)c * hl + (hl - 1 - i)] = win[i];
}

__global__ void k_state_blend(const float* state, const float* x, const float* p,
    const float* __restrict__ bias, const float* __restrict__ gain, const float* __restrict__ exitGate, float* out, int d, long long total)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int i = (int)(idx % d);
    const float s = state[idx];
    const float alpha = gain[i] / (1.f + expf(-(p[idx] + bias[i])));
    out[idx] = s + exitGate[i] * (alpha * (x[idx] - s));
}

__global__ void k_activate(float* x, long long total, int act)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float v = x[idx];
    x[idx] = act == 3 ? (v > 0.f ? v : 0.f) : v / (1.f + expf(-v));
}

// g = −exp(rate) · softplus(a + bias) over the first `heads` columns of a row, beta = sigmoid(b) over betaCols.
__global__ void k_decay_gates(const float* a, int lda, const float* b, int ldb, int heads, int betaCols,
    const float* __restrict__ rate, const float* __restrict__ bias, float* g, int ldg, float* beta, int ldbeta, long long total)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const long long r = idx / (heads + betaCols);
    const int c = (int)(idx % (heads + betaCols));
    if (c < heads)
    {
        const float x = a[r * lda + c] + bias[c];
        g[r * ldg + c] = -expf(rate[c]) * (x > 20.f ? x : log1pf(expf(x)));
    }
    else
    {
        const int j = c - heads;
        beta[r * ldbeta + j] = 1.f / (1.f + expf(-b[r * ldb + j]));
    }
}

unsigned blocks(long long total) { return (unsigned)((total + 255) / 256); }

}  // namespace

/// out[t][i] = a[i]·x[t][i] + b[i] + c[i]·y[t][i] over T rows of d. a null: 1;
/// b null: 0; y null: no second term; c null (with y): 1. out may be x or y.
BRANCH_EXPORT int amqe_rows_affine(Engine* e, const float* x, const float* a, const float* b, const float* y, const float* c,
                                   float* out, int T, int d)
{
    if (T < 1 || d < 1 || !x || !out) return -4101;
    const long long total = (long long)T * d;
    k_rows_affine<<<blocks(total), 256, 0, amqe_stream(e)>>>(x, a, b, y, c, out, d, total);
    return 0;
}

/// x = relu(x)² over n values, in place.
BRANCH_EXPORT int amqe_rows_relu_squared(Engine* e, float* x, long long n)
{
    if (n < 1 || !x) return -4102;
    k_relu_squared<<<blocks(n), 256, 0, amqe_stream(e)>>>(x, n);
    return 0;
}

/// out[t][c] = silu(Σ_j w[c][j] · in[t − (kernel − 1) + j][c]) for T rows of
/// `channels` (row strides ldx and ldo), the inputs before row 0 from history
/// [channels x (kernel − 1)] (entry 0 the most recent), which is advanced. The
/// last tap is on the current row. kernel 1..16. out may be x.
BRANCH_EXPORT int amqe_causal_conv_silu(Engine* e, const float* x, int ldx, int T, int channels, const float* w, int kernel,
                                        float* history, float* out, int ldo)
{
    if (T < 1 || channels < 1 || kernel < 1 || kernel > 16 || !x || !w || !out || (kernel > 1 && !history)) return -4103;
    k_causal_conv_silu<<<(channels + 127) / 128, 128, 0, amqe_stream(e)>>>(x, ldx, T, channels, w, kernel, history, out, ldo);
    return 0;
}

/// out = state + exit ⊙ (sigmoid(p + bias) ⊙ gain ⊙ (x − state)) over T rows of d;
/// bias, gain and exit are one vector of d for every row. out may be state.
BRANCH_EXPORT int amqe_state_blend(Engine* e, const float* state, const float* x, const float* p, const float* bias,
                                   const float* gain, const float* exitGate, float* out, int T, int d)
{
    if (T < 1 || d < 1 || !state || !x || !p || !bias || !gain || !exitGate || !out) return -4104;
    const long long total = (long long)T * d;
    k_state_blend<<<blocks(total), 256, 0, amqe_stream(e)>>>(state, x, p, bias, gain, exitGate, out, d, total);
    return 0;
}

/// x = act(x) over n values, in place: act 0 SiLU, 3 ReLU.
BRANCH_EXPORT int amqe_rows_activate(Engine* e, float* x, long long n, int act)
{
    if (n < 1 || !x || (act != 0 && act != 3)) return -4107;
    k_activate<<<blocks(n), 256, 0, amqe_stream(e)>>>(x, n, act);
    return 0;
}

/// g[r][h] = −exp(rate[h]) · softplus(a[r][h] + bias[h]) for `heads` columns (a delta rule's log-decay), and
/// beta[r][j] = sigmoid(b[r][j]) for betaCols columns (its write strengths). Row strides given; g may be a, beta may be b.
BRANCH_EXPORT int amqe_decay_gates(Engine* e, const float* a, int lda, const float* b, int ldb, int rows, int heads, int betaCols,
                                   const float* rate, const float* bias, float* g, int ldg, float* beta, int ldbeta)
{
    if (rows < 1 || heads < 1 || betaCols < 0 || !a || !rate || !bias || !g || (betaCols > 0 && (!b || !beta))) return -4108;
    const long long total = (long long)rows * (heads + betaCols);
    k_decay_gates<<<blocks(total), 256, 0, amqe_stream(e)>>>(a, lda, b, ldb, heads, betaCols, rate, bias, g, ldg, beta, ldbeta, total);
    return 0;
}
