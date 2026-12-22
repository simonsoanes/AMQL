// amql_rowan_warp.cu — the phase-4 Rowan step kernel (docs/rowan.md, phase 4): one
// warp a row, eight warps (eight rows) a block, and no __syncthreads anywhere.
//
// MEASURED NEGATIVE RESULT — not in the build list (AMQL_CUDA_SOURCES) and not
// routed by the CudaBackend; kept as a reference artifact, not compiled. The idea
// was that at 2048x2048 the block kernel's three block_sum reductions (9
// __syncthreads, shared-memory round trips, FP64 shuffles across 8 warps) cost more
// than the elementwise work once the weight is L2-resident, so a barrier-free
// warp layout would win. It does not. Isolated RTX 5090 runs, optimizer only, 40
// synchronised iterations (Rowan ms/step, warp vs block):
//
//   2048x2048    0.066 vs 0.053  (warp 1.25x SLOWER)
//   16384x1024   0.254 vs 0.235  (warp 1.08x slower)
//   64x64        0.011-0.019 vs 0.018  (within measurement noise)
//
// The barrier count was not the bottleneck. At L2-resident sizes the cost is FP64
// throughput (1/64 rate on a GeForce) and memory touches: the warp layout puts a
// 64-element serial FP64 chain in each of 32 lanes instead of an 8-element chain in
// each of 256, and recomputing the look-ahead U in the apply pass adds two reads an
// element — more work than the barriers it removes. So the square case is not a
// thread-layout problem; Rowan's win there is memory (5 touches against AdamW's 7,
// smaller optimizer state), not optimizer-kernel speed. Revisit only if the FP64
// strategy changes (e.g. float per-thread partials within the parity tolerance) or
// for rows short enough that the block kernel's 256 threads would mostly idle.
//
// The arithmetic is the block kernel's, element for element: the same f32 moment,
// look-ahead, trust cap and apply; the look-ahead U is recomputed in the apply pass
// from the updated m and the untouched g — the wide-row path's arithmetic, no shared
// memory — and the row sums accumulate in double per thread and reduce by warp
// shuffles. A row's sum order therefore differs from the block kernel's (five
// shuffle steps over 32 partials instead of the block tree), which the device-parity
// tests already accept: they compare against the CPU reference with a 3e-5 tolerance
// and note that only the row reductions' order differs. Parity passed at ~1e-9.

#include "amql_gpu.h"
#include <cstdint>
#include <cmath>

#if defined(_WIN32) || defined(_MSC_VER)
  #define AMQT_EXPORT extern "C" __declspec(dllexport)
#else
  #define AMQT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

typedef long long i64;

static int Status() {
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : -(int)e;
}

// Warp-wide sum of one double per lane; the sum lands in lane 0. Five shuffle
// steps, no barriers, no shared memory — the whole point of the warp a row layout.
__device__ __forceinline__ double warp_sum(double v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

// One warp a row. The row index is warp-uniform, so a whole warp leaves together
// and every __shfl_sync below sees all 32 of its lanes.
__global__ void k_rowan_step_warp(int rows, int cols, float* p, const float* g, float* m, float* rowV, float* rowW2,
        float lr, float b1, float b2, float bc1, float bc2, float eps, float trust, float floor, float decay) {
    i64 r = (i64)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    int lane = threadIdx.x & 31;
    const float* gr = g + r * cols;
    float* mr = m + r * cols;
    float* pr = p + r * cols;

    // The moment and the look-ahead, as the block kernel's first pass: mi is
    // stored, U is never kept — the apply pass recomputes it from the stored mi
    // and the untouched g, the same f32 arithmetic the wide-row path uses.
    double g2 = 0, u2 = 0;
    for (int c = lane; c < cols; c += 32) {
        float gi = gr[c];
        float mi = b1 * mr[c] + (1.f - b1) * gi;
        float ui = (b1 * mi + (1.f - b1) * gi) / bc1;
        mr[c] = mi;
        g2 += (double)gi * gi;
        u2 += (double)ui * ui;
    }
    g2 = warp_sum(g2);
    u2 = warp_sum(u2);

    // The row's step scale, as the block kernel's thread-0 block: the second
    // moment from g2, the trust cap against the previous step's weight-row norms,
    // and the look-ahead bias correction bc1 — then broadcast to the warp.
    float s = 0.f;
    if (lane == 0) {
        float rv = (float)(b2 * (double)rowV[r] + (1. - b2) * g2 / cols);
        rowV[r] = rv;
        float denom = sqrtf(rv / bc2) + eps;
        float unorm = sqrtf((float)u2);
        float lambda = 1.f;
        if (trust > 0.f && unorm > 0.f) {
            float allowed = trust * (sqrtf(rowW2[r]) + floor * sqrtf((float)cols));
            lambda = fminf(1.f, allowed / (lr * unorm / denom));
        }
        s = denom > 0.f ? lr * lambda / denom : 0.f;
    }
    s = __shfl_sync(0xffffffff, s, 0);

    // The apply: the update the block kernel applies from its shared su[], with
    // U recomputed here, and the next step's weight-row norms accumulated on the way.
    double acc = 0;
    for (int c = lane; c < cols; c += 32) {
        float ui = (b1 * mr[c] + (1.f - b1) * gr[c]) / bc1;
        float old = pr[c];
        acc += (double)old * old;
        pr[c] = decay * old - s * ui;
    }
    acc = warp_sum(acc);
    if (lane == 0) rowW2[r] = (float)acc;
}

AMQT_EXPORT int amqt_rowan_step_warp(int rows, int cols, float* p, const float* g, float* m, float* rowV, float* rowW2,
        float lr, float b1, float b2, float bc1, float bc2, float eps, float trust, float floor, float decay) {
    AMQL_BIND_DEVICE();
    if (rows <= 0) return 0;
    int blocks = (rows + 7) / 8;
    k_rowan_step_warp<<<blocks, 256>>>(rows, cols, p, g, m, rowV, rowW2,
        lr, b1, b2, bc1, bc2, eps, trust, floor, decay);
    return Status();
}