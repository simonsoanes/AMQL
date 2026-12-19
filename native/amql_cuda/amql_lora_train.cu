// amql_lora_train.cu — what a LoRA's training pass computes on the device after the engine's forward pass
// (GpuEngine.LoraGrad.cs; docs/dynamic-prefix-learning-adapters.md, "GPU training"): the loss over the head,
// its gradient back through the head and the final norm or multi-stream read to the residual, and from there
// each LoRA's factor gradients. The formulas are LoraTrainer.cs's HeadLossGrad and LoraGrads and
// LoraTrainer.Sites.cs's MixerReadBackward, which stay the host's independent reference; everything here is
// generic (a GEMM, a row reader, a cross-entropy, a norm backward and a gated read's backward), and the
// sequencing is the C# side's.
//
// Every launch runs on the engine's stream, after the pass that captured what it reads.

#include "amql_engine.h"
#include <mutex>

// ── an f32 GEMM on the engine's stream, without reduced precision ──────────
//
// Row-major: C[b] = alpha · op(A[b]) · op(B[b]) + beta · C[b] for b < batch, op(A) m × k, op(B) k × n,
// lda/ldb/ldc the stored rows' strides and strideA/B/C the distance between one batch's matrix and the next.
// cuBLAS is column-major, so it computes Cᵀ = op(B)ᵀ · op(A)ᵀ, the same flags. A handle of its own per
// device, in the pedantic math mode: the engine's may allow TF32, and a gradient is checked against an
// f32 reference.

static std::mutex gLtLock;
static cublasHandle_t gLtBlas[64] = {};

static cublasHandle_t lt_blas()
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return nullptr;
    if (!gLtBlas[dev])
    {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return nullptr;
#if defined(AMQL_HIP)
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
#else
        cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH);
#endif
        gLtBlas[dev] = h;
    }
    return gLtBlas[dev];
}

AMQE_EXPORT int amqe_lt_gemm(Engine* e, int transA, int transB, int m, int n, int k, float alpha,
    const float* A, int lda, long long strideA, const float* B, int ldb, long long strideB,
    float beta, float* C, int ldc, long long strideC, int batch)
{ AMQL_BIND_DEVICE();
    if (m < 1 || n < 1 || k < 1 || batch < 1) return m == 0 || n == 0 || batch == 0 ? 0 : -100;
    std::lock_guard<std::mutex> guard(gLtLock);
    cublasHandle_t h = lt_blas();
    if (!h) return -3;
    if (cublasSetStream(h, e->stream) != CUBLAS_STATUS_SUCCESS) return -4;
    cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N, opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasStatus_t st = batch == 1
        ? cublasSgemm(h, opB, opA, n, m, k, &alpha, B, ldb, A, lda, &beta, C, ldc)
        : cublasSgemmStridedBatched(h, opB, opA, n, m, k, &alpha, B, ldb, strideB, A, lda, strideA, &beta, C, ldc, strideC, batch);
    if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
    return ok(cudaGetLastError());
}

// ── a weight's rows as f32 ─────────────────────────────────────────────────
// out[r, c] = W[first + r, c], as the projections read it (wType as amqe_linear's): each element through its
// block scale, times the row's scale where the matrix has one (a 4-bit tensor scale, an int8 row's scale).

template <typename WT>
__global__ void lt_rows_kernel(const WT* w, const unsigned char* scales, const float* rowScale, long long first, int cols, float* out)
{
    pdl_enter();
    long long row = first + blockIdx.x;
    const float rs = rowScale ? rowScale[row] : 1.f;
    float* o = out + (long long)blockIdx.x * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) o[c] = loadw1(w, scales, row * cols + c) * rs;
}

AMQE_EXPORT int amqe_lt_rows(Engine* e, const void* w, int wType, const unsigned char* scales, const float* rowScale,
    long long first, int rows, int cols, float* out)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || cols < 1) return rows == 0 ? 0 : -100;
    switch (wType)
    {
        case 0: launch(lt_rows_kernel<__nv_bfloat16>, rows, 256, 0, e->stream, static_cast<const __nv_bfloat16*>(w), scales, rowScale, first, cols, out); break;
        case 1: launch(lt_rows_kernel<float>, rows, 256, 0, e->stream, static_cast<const float*>(w), scales, rowScale, first, cols, out); break;
        case 2: launch(lt_rows_kernel<Fp4Nv>, rows, 256, 0, e->stream, static_cast<const Fp4Nv*>(w), scales, rowScale, first, cols, out); break;
        case 3: launch(lt_rows_kernel<Fp4Mx>, rows, 256, 0, e->stream, static_cast<const Fp4Mx*>(w), scales, rowScale, first, cols, out); break;
        case 4: launch(lt_rows_kernel<Fp8Mx>, rows, 256, 0, e->stream, static_cast<const Fp8Mx*>(w), scales, rowScale, first, cols, out); break;
        case 5: launch(lt_rows_kernel<I8Row>, rows, 256, 0, e->stream, static_cast<const I8Row*>(w), scales, rowScale, first, cols, out); break;
        default: return -100;
    }
    return ok(cudaGetLastError());
}

// ── block reductions in double ─────────────────────────────────────────────

__device__ __forceinline__ double warp_sum_d(double v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Every thread gets the block's total. `shared` holds ≥ 32 doubles.
__device__ __forceinline__ double block_sum_d(double v, double* shared)
{
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int warps = (blockDim.x + 31) >> 5;
    v = warp_sum_d(v);
    __syncthreads();
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    if (threadIdx.x < 32)
    {
        double t = threadIdx.x < warps ? shared[threadIdx.x] : 0.0;
        t = warp_sum_d(t);
        if (threadIdx.x == 0) shared[0] = t;
    }
    __syncthreads();
    double total = shared[0];
    __syncthreads();
    return total;
}

// ── cross-entropy over the head's logits, in place ─────────────────────────
// A block per row of z (rows × vocab, row stride ld): with x = mult · z, logZ = max + log Σ exp(x − max),
// loss = logZ − x[target] (double), argmax = the first index of the largest x (as LoraTrainer.ArgMax and the
// sampler's greedy pick). With grad, z becomes the gradient on the raw logits: (softmax(x) − onehot) · mult ·
// weight, entries under `drop` in magnitude zero (HeadLossGrad drops them too).

__global__ void lt_xent_kernel(float* z, int vocab, long long ld, const int* targets, float mult, float weight,
    double drop, int grad, double* loss, int* argmax)
{
    pdl_enter();
    __shared__ double red[32];
    __shared__ float bestV[32];
    __shared__ int bestI[32];
    float* row = z + (long long)blockIdx.x * ld;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int v = threadIdx.x; v < vocab; v += blockDim.x)
    {
        float x = row[v] * mult;
        if (x > best) { best = x; bi = v; }   // a thread's indices rise, so the first wins a tie
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        float ov = __shfl_xor_sync(0xffffffffu, best, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = (blockDim.x + 31) >> 5;
    if (lane == 0) { bestV[warp] = best; bestI[warp] = bi; }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        for (int w = 1; w < warps; w++)
            if (bestV[w] > bestV[0] || (bestV[w] == bestV[0] && bestI[w] < bestI[0])) { bestV[0] = bestV[w]; bestI[0] = bestI[w]; }
    }
    __syncthreads();
    best = bestV[0];
    bi = bestI[0];
    double s = 0.0;
    for (int v = threadIdx.x; v < vocab; v += blockDim.x) s += exp((double)(row[v] * mult) - (double)best);
    double logZ = (double)best + log(block_sum_d(s, red));
    int t = targets[blockIdx.x];
    if (threadIdx.x == 0)
    {
        loss[blockIdx.x] = logZ - (double)(row[t] * mult);
        argmax[blockIdx.x] = bi;
    }
    __syncthreads();   // row[t] is read before any thread overwrites it
    if (!grad) return;
    for (int v = threadIdx.x; v < vocab; v += blockDim.x)
    {
        double p = exp((double)(row[v] * mult) - logZ) - (v == t ? 1.0 : 0.0);
        row[v] = fabs(p) < drop ? 0.f : (float)(p * mult * weight);
    }
}

AMQE_EXPORT int amqe_lt_xent(Engine* e, float* z, int rows, int vocab, long long ld, const int* targets, float mult, float weight,
    double drop, int grad, double* loss, int* argmax)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || vocab < 1 || ld < vocab) return rows == 0 ? 0 : -100;
    launch(lt_xent_kernel, rows, 1024, 0, e->stream, z, vocab, ld, targets, mult, weight, drop, grad, loss, argmax);
    return ok(cudaGetLastError());
}

// ── RMSNorm backward, by groups ────────────────────────────────────────────
// y = x · inv · (w + off), inv = (mean x² + eps)^-½ over each group-wide slice of a row (one group for a final
// norm, one per stream for a multi-stream read's norms): dx = dy·(w + off)·inv − x · (Σ dy·(w + off)·x) · inv³ / group.
// A block per (row, group); x and dy rows `width` apart, w the whole row's weight.

__global__ void lt_rms_bwd_kernel(const float* x, const float* dy, float* dx, int width, int group, const float* w, float off, float eps)
{
    pdl_enter();
    __shared__ double red[32];
    long long base = (long long)blockIdx.x * width + (long long)blockIdx.y * group;
    const float* wg = w + (long long)blockIdx.y * group;
    double ss = 0.0, dot = 0.0;
    for (int c = threadIdx.x; c < group; c += blockDim.x)
    {
        double xv = x[base + c];
        ss += xv * xv;
        dot += (double)dy[base + c] * ((double)wg[c] + off) * xv;
    }
    ss = block_sum_d(ss, red);
    dot = block_sum_d(dot, red);
    double inv = 1.0 / sqrt(ss / group + (double)eps);
    for (int c = threadIdx.x; c < group; c += blockDim.x)
    {
        double gy = (double)dy[base + c] * ((double)wg[c] + off);
        dx[base + c] = (float)(gy * inv - (double)x[base + c] * dot * inv * inv * inv / group);
    }
}

AMQE_EXPORT int amqe_lt_rms_bwd(Engine* e, const float* x, const float* dy, float* dx, int rows, int width, int group,
    const float* w, float off, float eps)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || group < 1 || width % group != 0) return rows == 0 ? 0 : -100;
    int threads = group >= 1024 ? 1024 : (group >= 512 ? 512 : 256);
    launch(lt_rms_bwd_kernel, dim3(rows, width / group), threads, 0, e->stream, x, dy, dx, width, group, w, off, eps);
    return ok(cudaGetLastError());
}

// ── back through a multi-stream residual's final read ──────────────────────
// LoraTrainer.Sites.cs's MixerReadBackward, a block per row. With n the per-stream RMS norm of x times
// (w + off), pre = Down·n / S, m = silu(pre), g = Up·m and read_i = Σ_s sigmoid(g_si)·n_si / S: from dRead
// (rows × hidden) to dx (rows × S·hidden). Down (low × width) and Up (width × low) are f32 (amqe_lt_rows);
// scratch holds 2·width floats a row (n, then dn); dx holds the gate gradient until it is written.
// Shared: 3·low + S + 32 doubles.

__global__ void lt_mixer_bwd_kernel(const float* x, int streams, int hidden, int low, const float* nw, float off, float eps,
    const float* down, const float* up, const float* dRead, float* dx, float* scratch)
{
    pdl_enter();
    extern __shared__ double sh[];
    double* pre = sh;
    double* m = pre + low;
    double* dPre = m + low;
    double* inv = dPre + low;
    double* red = inv + streams;
    int width = streams * hidden;
    long long r = blockIdx.x;
    const float* xr = x + r * width;
    float* n = scratch + r * 2 * width;
    float* dn = n + width;
    float* dGate = dx + r * width;
    const float* dr = dRead + r * hidden;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = (blockDim.x + 31) >> 5;

    for (int s = 0; s < streams; s++)
    {
        double ss = 0.0;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) { double v = xr[s * hidden + i]; ss += v * v; }
        ss = block_sum_d(ss, red);
        if (threadIdx.x == 0) inv[s] = 1.0 / sqrt(ss / hidden + (double)eps);
    }
    __syncthreads();
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        n[j] = (float)((double)xr[j] * inv[j / hidden] * ((double)nw[j] + off));
    __syncthreads();
    // pre and m: a warp a low-rank row.
    for (int k = warp; k < low; k += warps)
    {
        double sum = 0.0;
        for (int j = lane; j < width; j += 32) sum += (double)down[(long long)k * width + j] * n[j];
        sum = warp_sum_d(sum);
        if (lane == 0)
        {
            pre[k] = sum / streams;
            m[k] = pre[k] / (1.0 + exp(-pre[k]));
        }
    }
    __syncthreads();
    // The read's gradient on each n directly, and on each gate.
    for (int j = threadIdx.x; j < width; j += blockDim.x)
    {
        double gj = 0.0;
        for (int k = 0; k < low; k++) gj += (double)up[(long long)j * low + k] * m[k];
        double sig = 1.0 / (1.0 + exp(-gj));
        double d = (double)dr[j % hidden] / streams;
        dn[j] = (float)(d * sig);
        dGate[j] = (float)(d * n[j] * sig * (1.0 - sig));
    }
    __syncthreads();
    // Through Up, the SiLU and Down to n.
    for (int k = warp; k < low; k += warps)
    {
        double dm = 0.0;
        for (int j = lane; j < width; j += 32) dm += (double)up[(long long)j * low + k] * dGate[j];
        dm = warp_sum_d(dm);
        if (lane == 0)
        {
            double sig = 1.0 / (1.0 + exp(-pre[k]));
            dPre[k] = dm * sig * (1.0 + pre[k] * (1.0 - sig)) / streams;
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < width; j += blockDim.x)
    {
        double sum = 0.0;
        for (int k = 0; k < low; k++) sum += (double)down[(long long)k * width + j] * dPre[k];
        dn[j] = (float)((double)dn[j] + sum);
    }
    __syncthreads();
    // Back through each stream's RMS norm, as the final norm's backward does.
    for (int s = 0; s < streams; s++)
    {
        double dot = 0.0;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        {
            int j = s * hidden + i;
            dot += (double)dn[j] * ((double)nw[j] + off) * xr[j];
        }
        dot = block_sum_d(dot, red);
        double iv = inv[s];
        for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        {
            int j = s * hidden + i;
            double gy = (double)dn[j] * ((double)nw[j] + off);
            dGate[j] = (float)(gy * iv - (double)xr[j] * dot * iv * iv * iv / hidden);   // dx's row: the gates are done with
        }
    }
}

AMQE_EXPORT int amqe_lt_mixer_bwd(Engine* e, const float* x, int rows, int streams, int hidden, int low,
    const float* nw, float off, float eps, const float* down, const float* up, const float* dRead, float* dx, float* scratch)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || streams < 1 || hidden < 1 || low < 1) return rows == 0 ? 0 : -100;
    size_t smem = (size_t)(3 * low + streams + 32) * sizeof(double);
    if (smem > 48 * 1024) return -100;
    launch(lt_mixer_bwd_kernel, rows, 256, smem, e->stream, x, streams, hidden, low, nw, off, eps, down, up, dRead, dx, scratch);
    return ok(cudaGetLastError());
}
