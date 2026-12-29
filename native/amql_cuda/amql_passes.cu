// amql_passes.cu — what joins the residual between and inside the extra passes of a
// loop adapter (docs/loop-adapters.md; GenericRuntime.LoopAdapter.cs is the managed
// form). The norms and the low-rank products are the engine's own kernels; this is the
// one step they do not have: rows added at the residual's own size, stream by stream.

#include "amql_engine.h"

// out = x·(1 + kx) + ku·u·rms(x)/rms(u) + kv·v·rms(x)/rms(v), each group-wide slice of a
// row on its own, rms(y) = sqrt(mean(y²) + eps). u may be null. out may be x. Each gate
// is width values, the same for every row.
__global__ void rows_join_matched_kernel(const float* x, const float* u, const float* v, float* out, long long ld,
    int group, const float* kx, const float* ku, const float* kv, float eps)
{
    pdl_wait();
    __shared__ float red[32];
    int r = blockIdx.x, g = blockIdx.y;
    long long at = (long long)r * ld + (long long)g * group, ga = (long long)g * group;
    const float* xr = x + at;
    const float* ur = u ? u + at : nullptr;
    const float* vr = v + at;
    float sx = 0.f, su = 0.f, sv = 0.f;
    for (int c = threadIdx.x; c < group; c += blockDim.x)
    {
        sx += xr[c] * xr[c];
        sv += vr[c] * vr[c];
        if (ur) su += ur[c] * ur[c];
    }
    sx = block_sum(sx, red);
    __syncthreads();
    sv = block_sum(sv, red);
    __syncthreads();
    float rx = sqrtf(sx / group + eps), tv = rx * rsqrtf(sv / group + eps), tu = 0.f;
    if (ur)
    {
        su = block_sum(su, red);
        __syncthreads();
        tu = rx * rsqrtf(su / group + eps);
    }
    for (int c = threadIdx.x; c < group; c += blockDim.x)
    {
        float y = xr[c];
        float add = kx[ga + c] * y + kv[ga + c] * (vr[c] * tv);
        if (ur) add += ku[ga + c] * (ur[c] * tu);
        out[at + c] = y + add;
    }
}

AMQE_EXPORT int amqe_rows_join_matched(Engine* e, const float* x, const float* u, const float* v, float* out, long long ld,
    int rows, int width, int group, const float* kx, const float* ku, const float* kv, float eps)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || group < 1 || width % group != 0 || !x || !v || !out || !kx || !kv || (u && !ku)) return -100;
    int threads = group >= 1024 ? 1024 : (group >= 512 ? 512 : (group >= 128 ? 128 : 32));
    launch(rows_join_matched_kernel, dim3(rows, width / group), threads, 0, e->stream, x, u, v, out, ld, group, kx, ku, kv, eps);
    return ok(cudaGetLastError());
}
