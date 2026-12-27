// amql_ffn.cu — a prompt chunk's gated feed-forward layer in one call.
//
// Run as two projections, the layer writes its gate and up products to memory as f32, reads
// them back, writes their product as f32, reads that and writes it again as BF16 for the
// down projection: for 2,000 rows of a 2,560 x 9,216 layer some 500 MB, which on a device with
// a CPU's memory (a DGX Spark reads about 230 GB/s) takes longer than the products do. Here the
// products are made, on such a device, a strip of output columns at a time, small enough to be read
// back from the L2 cache, and the gated value goes straight to BF16. Each weight is still read once.
//
// The arithmetic is amqe_linear's: products accumulated in f32, gate and activation in f32, one
// rounding to BF16. Nothing here knows a model.

#include "amql_engine.h"

namespace {

// dst[r, c] = bf16(act(raw[r, c]) * raw[r, cols + c]); two columns a thread.
__global__ void glu_to_bf16_kernel(const float* raw, int rows, int cols, int act, __nv_bfloat16* dst, int ldd)
{
    pdl_enter();
    const long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const int half = cols / 2;
    if (idx >= (long long)rows * half) return;
    const int r = (int)(idx / half), c = (int)(idx % half) * 2;
    const float* row = raw + (long long)r * 2 * cols;
    const float2 g = *reinterpret_cast<const float2*>(row + c), u = *reinterpret_cast<const float2*>(row + cols + c);
    *reinterpret_cast<__nv_bfloat162*>(dst + (long long)r * ldd + c) =
        __floats2bfloat162_rn(activate(g.x, act) * u.x, activate(g.y, act) * u.y);
}

__global__ void ffn_to_bf16_kernel(const float* x, int ldx, int rows, int k, __nv_bfloat16* dst)
{
    pdl_enter();
    const long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const int half = k / 2;
    if (idx >= (long long)rows * half) return;
    const int r = (int)(idx / half), c = (int)(idx % half) * 2;
    const float2 v = *reinterpret_cast<const float2*>(x + (long long)r * ldx + c);
    *reinterpret_cast<__nv_bfloat162*>(dst + (long long)r * k + c) = __floats2bfloat162_rn(v.x, v.y);
}

// The f32 products held at once: AMQE_FFN_STRIP_KB, or amqe_ffn_strip; 0 keeps the two projections.
// A device that shares the CPU's memory gets 8 MB, a third of a DGX Spark's L2 (2 MB was slower there, more products
// of fewer columns, and 32 MB was at 700 rows). One with memory of its own makes them whole: on an RTX 5090 strips
// of 8 MB cost 10 to 15% of a prompt, and whole is 1 to 2% faster than two projections.
long long gStrip = -1;
long long strip_bytes()
{
    if (gStrip < 0)
    {
        long long kb = 1LL << 32;
#if !defined(AMQL_HIP)
        int device = 0, integrated = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device);
        if (integrated) kb = 8192;
#endif
        if (const char* v = getenv("AMQE_FFN_STRIP_KB")) kb = atoll(v);
        gStrip = (kb < 0 ? 0 : kb) * 1024;
    }
    return gStrip;
}

unsigned blocks_of(long long items) { return (unsigned)((items + 255) / 256); }

}  // namespace

/// The kilobytes of products held at once from here on (0: off; negative: only ask). Returns what it was.
AMQE_EXPORT long long amqe_ffn_strip(long long kb)
{
    const long long was = strip_bytes() / 1024;
    if (kb >= 0) gStrip = kb * 1024;
    return was;
}

/// y = [y +] (act(x · Gᵀ) ⊙ (x · Uᵀ)) · Dᵀ over BF16 weights: `up` the gate's rows then the up projection's
/// [2·inter × k], `down` [n × inter]. `mid` holds rows × inter BF16 values, `raw` rows × 2·inter floats.
/// 1: done. 0: not a case this takes (the caller runs the two projections). Negative: an error.
AMQE_EXPORT int amqe_glu_ffn(Engine* e, const void* up, const void* down, int inter, int k, int n,
    const float* x, int ldx, int rows, int act, int join, float* y, int ldy, void* mid, float* raw)
{ AMQL_BIND_DEVICE();
    const long long budget = strip_bytes();
    if (budget <= 0 || rows < 16 || e->prefillF32 || (k % 8) || (inter % 256) || (ldx % 2)) return 0;
    const size_t need = (size_t)rows * k;
    if (need > e->xbElems)
    {
        if (e->xb) cudaFree(e->xb);
        e->xb = nullptr;
        e->xbElems = 0;
        amql_cache_yield(need * sizeof(__nv_bfloat16));
        if (cudaMalloc(&e->xb, need * sizeof(__nv_bfloat16)) != cudaSuccess) return -2;
        e->xbElems = need;
    }
    launch(ffn_to_bf16_kernel, blocks_of((long long)rows * (k / 2)), 256, 0, e->stream, x, ldx, rows, k, e->xb);

    long long strip = budget / ((long long)rows * 2 * sizeof(float)) / 256 * 256;
    if (strip < 256) strip = 256;
    if (strip > inter) strip = inter;
    const __nv_bfloat16* w = static_cast<const __nv_bfloat16*>(up);
    __nv_bfloat16* gated = static_cast<__nv_bfloat16*>(mid);
    const float one = 1.f, zero = 0.f;
    for (int at = 0; at < inter; at += (int)strip)
    {
        const int cols = (int)(inter - at < strip ? inter - at : strip);
        // Whole, the gate's rows and the up projection's are one matrix.
        const int parts = cols == inter ? 1 : 2, m = cols == inter ? 2 * inter : cols;
        for (int p = 0; p < parts; p++)
        {
            const auto st = cublasGemmEx(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, m, rows, k, &one,
                w + ((long long)p * inter + at) * k, CUDA_R_16BF, k, e->xb, CUDA_R_16BF, k, &zero,
                raw + (long long)p * cols, CUDA_R_32F, 2 * cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
        }
        launch(glu_to_bf16_kernel, blocks_of((long long)rows * (cols / 2)), 256, 0, e->stream, raw, rows, cols, act, gated + at, inter);
    }
    const auto st = cublasGemmEx(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, inter, &one,
        down, CUDA_R_16BF, inter, gated, CUDA_R_16BF, inter, join ? &one : &zero, y, CUDA_R_32F, ldy,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
    const int err = ok(cudaGetLastError());
    return err == 0 ? 1 : err;
}
