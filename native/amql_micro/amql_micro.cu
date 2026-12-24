// amql_micro.cu — micromodels on the GPU: many small MLPs, many agents, one launch per tick.
//
// A pool holds any number of models, each resident on the device with its optimizer state and
// its replay ring. A tick is two launches on one stream:
//
//   K1  forward + ingest   one block per tile of rows of one model (every layer fused, the
//                          activations in shared memory), and one block per observation job
//                          (rows copied into the model's replay ring at the slots the host chose)
//       → an event: the host waits on it for the predictions, and nothing else
//   K2  train              one block per model being trained, looping its planned steps:
//                          minibatch drawn from the ring, forward, backward, gradient, update
//
// K2 runs after the host has its predictions and before the next tick's K1 (stream order), so
// training never delays a prediction and the next tick sees the trained weights. The stream has the
// device's highest priority, ahead of the language models' (amql_gpu.h); K2 shares it because the next
// K1 waits for K2, and a K2 held behind a language model would hold that prediction too. The host's
// inputs are read straight from mapped pinned memory and the outputs written straight to it
// (no copies); the staging area is double-buffered so the host fills tick N+1 while K2 of tick N
// still reads its plans.
//
// Arithmetic contract (Amql.MicroModel.Runtimes.MlpNetwork, the CPU reference): every a·b + c is
// one fmaf, every other product, sum and quotient is an explicitly rounded __fmul_rn / __fadd_rn /
// __fsub_rn / __fdiv_rn (so nvcc contracts nothing), and every sum runs in the same order as the
// CPU's. ReLU/linear networks therefore match the CPU bit for bit, forward and training; tanh and
// sigmoid differ by the last bits of tanhf/expf.

#include "../amql_cuda/amql_gpu.h"   // the CUDA/HIP platform header only: nothing of amql_cuda is linked
#include <cstdint>
#include <cstring>

#if defined(_WIN32) || defined(_MSC_VER)
  #define AMQM_EXPORT extern "C" __declspec(dllexport)
#else
  #define AMQM_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#define MM_MAX_LAYERS 16
#define MM_THREADS 256

enum { MM_LINEAR = 0, MM_RELU = 1, MM_TANH = 2, MM_SIGMOID = 3 };
enum { MM_SGD = 0, MM_ADAM = 1 };

struct MmModel
{
    float* params;
    float* m;
    float* v;
    float* grad;
    float* rx;
    float* ry;
    float* rw;
    int layers;
    int nparams;
    int replayCap;
    int sumWidths;
    int widths[MM_MAX_LAYERS + 1];
    int acts[MM_MAX_LAYERS];
    int wOff[MM_MAX_LAYERS];
    int bOff[MM_MAX_LAYERS];
};

// Host-written job records (layouts mirrored in Amql.MicroModel/Gpu/MicroGpuNative.cs).
struct MmTile        // 24 bytes
{
    int model;
    int rows;
    long long xOff;     // float index into staging
    long long yOff;     // float index into the output area
};

struct MmObserve     // 40 bytes
{
    int model;
    int rows;
    long long xOff;     // float index into staging: rows × in features
    long long tOff;     // rows × out targets
    long long wOff;     // rows weights
    long long slotsOff; // rows int ring slots
};

struct MmTrain       // 40 bytes
{
    int model;
    int steps;
    long long plansOff; // byte offset into staging of `steps` MmStep
    long long lossOff;  // float index into the output area of `steps` losses
    unsigned long long seed;
    int optimizer;
    int chunk;          // rows per pass through shared memory
};

struct MmStep        // 56 bytes
{
    long long step;
    int rows;
    int count;
    int update;
    float sgdRate;
    float beta1, oneMinusBeta1, beta2, oneMinusBeta2, epsilon, stepSize, invSqrtBc2;
    int pad;
};

struct MmPool
{
    int maxModels;
    MmModel* host;
    MmModel* dev;
    cudaStream_t stream;
    cudaEvent_t predicted;
    char* stagingHost[2];
    char* stagingDev[2];
    char* outHost[2];
    char* outDev[2];
    long long stagingBytes;
    long long outBytes;
    long long deviceBytes;
    int smemOptIn;
};

// ── the same functions as the CPU ──────────────────────────────────────────

__device__ __forceinline__ unsigned long long mm_mix(unsigned long long z)
{
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// DeterministicRandom.ReplayIndex.
__device__ __forceinline__ int mm_replay_index(unsigned long long seed, long long step, int row, int count)
{
    unsigned long long h = mm_mix(seed ^ mm_mix(((unsigned long long)step << 20) + (unsigned long long)row + 0x9E3779B97F4A7C15ULL));
    return (int)(h % (unsigned long long)count);
}

__device__ __forceinline__ float mm_act(float v, int act)
{
    switch (act)
    {
        case MM_RELU: return v > 0.f ? v : 0.f;
        case MM_TANH: return tanhf(v);
        case MM_SIGMOID: return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-v)));
        default: return v;
    }
}

__device__ __forceinline__ float mm_dact(float y, int act)
{
    switch (act)
    {
        case MM_RELU: return y > 0.f ? 1.f : 0.f;
        case MM_TANH: return __fsub_rn(1.f, __fmul_rn(y, y));
        case MM_SIGMOID: return __fmul_rn(y, __fsub_rn(1.f, y));
        default: return 1.f;
    }
}

// dst[r][j] = act(b[j] + Σ_k src[r][k]·W[k·out + j]) for `rows` rows; k ascending from the bias.
__device__ __forceinline__ void mm_layer(const float* __restrict__ W, const float* __restrict__ b, int act,
    const float* src, int inW, float* dst, int outW, int rows)
{
    for (int idx = threadIdx.x; idx < rows * outW; idx += blockDim.x)
    {
        int r = idx / outW, j = idx - r * outW;
        const float* s = src + r * inW;
        float acc = b[j];
        #pragma unroll 4
        for (int k = 0; k < inW; k++)
        {
            acc = fmaf(s[k], W[k * outW + j], acc);
        }
        dst[idx] = mm_act(acc, act);
    }
}

// ── K1: forward tiles + observation ingest ────────────────────────────────

__global__ void __launch_bounds__(MM_THREADS) mm_forward_ingest(const MmModel* __restrict__ models,
    const char* __restrict__ staging, float* __restrict__ out, long long tilesOff, int nTiles,
    long long obsOff, int smemW, int stageFloats)
{
    extern __shared__ float sm[];
    const float* sf = reinterpret_cast<const float*>(staging);
    if ((int)blockIdx.x < nTiles)
    {
        const MmTile t = reinterpret_cast<const MmTile*>(staging + tilesOff)[blockIdx.x];
        const MmModel& M = models[t.model];
        const int rows = t.rows;
        float* a = sm;
        float* b = sm + (size_t)rows * smemW;
        float* stage = sm + (size_t)2 * rows * smemW;
        const int in0 = M.widths[0];
        for (int i = threadIdx.x; i < rows * in0; i += blockDim.x)
        {
            a[i] = sf[t.xOff + i];
        }
        __syncthreads();
        for (int q = 0; q < M.layers; q++)
        {
            // a layer's weights then biases are contiguous: copied to shared memory together (coalesced,
            // every thread loading) when they fit, rather than read row by row from global memory
            const int inW = M.widths[q], outW = M.widths[q + 1], lp = inW * outW + outW;
            const float* W = M.params + M.wOff[q];
            if (lp <= stageFloats)
            {
                for (int i = threadIdx.x; i < lp; i += blockDim.x) stage[i] = W[i];
                __syncthreads();
                W = stage;
            }
            mm_layer(W, W + inW * outW, M.acts[q], a, inW, b, outW, rows);
            __syncthreads();
            float* s = a; a = b; b = s;
        }
        const int O = M.widths[M.layers];
        for (int i = threadIdx.x; i < rows * O; i += blockDim.x)
        {
            out[t.yOff + i] = a[i];
        }
        return;
    }
    const MmObserve o = reinterpret_cast<const MmObserve*>(staging + obsOff)[blockIdx.x - nTiles];
    const MmModel& M = models[o.model];
    const int I = M.widths[0], O = M.widths[M.layers];
    const int* slots = reinterpret_cast<const int*>(staging) + o.slotsOff;
    for (int i = threadIdx.x; i < o.rows * I; i += blockDim.x)
    {
        int r = i / I;
        M.rx[(long long)slots[r] * I + (i - r * I)] = sf[o.xOff + i];
    }
    for (int i = threadIdx.x; i < o.rows * O; i += blockDim.x)
    {
        int r = i / O;
        M.ry[(long long)slots[r] * O + (i - r * O)] = sf[o.tOff + i];
    }
    for (int r = threadIdx.x; r < o.rows; r += blockDim.x)
    {
        M.rw[slots[r]] = sf[o.wOff + r];
    }
}

// ── K2: training ───────────────────────────────────────────────────────────

__global__ void __launch_bounds__(MM_THREADS) mm_train(const MmModel* __restrict__ models,
    const char* __restrict__ staging, float* __restrict__ out, long long trainOff, int smemFloats)
{
    extern __shared__ float sm[];
    const MmTrain job = reinterpret_cast<const MmTrain*>(staging + trainOff)[blockIdx.x];
    const MmModel& M = models[job.model];
    const MmStep* plans = reinterpret_cast<const MmStep*>(staging + job.plansOff);
    const int L = M.layers, C = job.chunk, S = M.sumWidths, I = M.widths[0], O = M.widths[L];
    int pre[MM_MAX_LAYERS + 2];
    pre[0] = 0;
    for (int l = 0; l <= L; l++) pre[l + 1] = pre[l] + M.widths[l];
    float* acts = sm;                       // [layer][C rows][width]
    float* dl = sm + (size_t)C * S;         // same layout
    float* srow = dl + (size_t)C * S;       // C row scales
    int* sidx = reinterpret_cast<int*>(srow + C);   // C replay slots
    // the parameters in shared memory when they fit (re-read each step, after its update)
    float* Ps = reinterpret_cast<float*>(sidx + C);
    const bool staged = 2 * C * S + 2 * C + M.nparams <= smemFloats;
    float* P = M.params;
    const float* Pw = staged ? Ps : P;

    for (int s = 0; s < job.steps; s++)
    {
        const MmStep pl = plans[s];
        const int rows = pl.rows;
        for (int p = threadIdx.x; p < M.nparams; p += blockDim.x)
        {
            M.grad[p] = 0.f;
            if (staged) Ps[p] = P[p];
        }
        float loss = 0.f;
        for (int c0 = 0; c0 < rows; c0 += C)
        {
            const int cr = min(C, rows - c0);
            __syncthreads();
            for (int r = threadIdx.x; r < cr; r += blockDim.x)
            {
                int idx = mm_replay_index(job.seed, pl.step, c0 + r, pl.count);
                sidx[r] = idx;
                srow[r] = __fdiv_rn(M.rw[idx], (float)rows);
            }
            __syncthreads();
            for (int i = threadIdx.x; i < cr * I; i += blockDim.x)
            {
                int r = i / I;
                acts[i] = M.rx[(long long)sidx[r] * I + (i - r * I)];
            }
            __syncthreads();
            for (int l = 1; l <= L; l++)
            {
                mm_layer(Pw + M.wOff[l - 1], Pw + M.bOff[l - 1], M.acts[l - 1],
                    acts + (size_t)pre[l - 1] * C, M.widths[l - 1], acts + (size_t)pre[l] * C, M.widths[l], cr);
                __syncthreads();
            }
            // output deltas
            const int oact = M.acts[L - 1];
            float* y = acts + (size_t)pre[L] * C;
            float* dOut = dl + (size_t)pre[L] * C;
            for (int i = threadIdx.x; i < cr * O; i += blockDim.x)
            {
                int r = i / O, j = i - r * O;
                float e = __fsub_rn(y[i], M.ry[(long long)sidx[r] * O + j]);
                dOut[i] = __fmul_rn(__fmul_rn(e, mm_dact(y[i], oact)), srow[r]);
            }
            if (threadIdx.x == 0)
            {
                // the loss in the CPU's order: rows ascending, outputs ascending
                for (int r = 0; r < cr; r++)
                {
                    float rowSq = 0.f;
                    for (int j = 0; j < O; j++)
                    {
                        float e = __fsub_rn(y[r * O + j], M.ry[(long long)sidx[r] * O + j]);
                        rowSq = fmaf(e, e, rowSq);
                    }
                    loss = fmaf(__fmul_rn(0.5f, srow[r]), rowSq, loss);
                }
            }
            __syncthreads();
            // hidden deltas, from the top
            for (int l = L - 1; l >= 1; l--)
            {
                const int w = M.widths[l], outW = M.widths[l + 1];
                const float* Wn = Pw + M.wOff[l];
                const float* a = acts + (size_t)pre[l] * C;
                const float* dn = dl + (size_t)pre[l + 1] * C;
                float* d = dl + (size_t)pre[l] * C;
                const int act = M.acts[l - 1];
                for (int i = threadIdx.x; i < cr * w; i += blockDim.x)
                {
                    int r = i / w, k = i - r * w;
                    float acc = 0.f;
                    #pragma unroll 4
                    for (int j = 0; j < outW; j++)
                    {
                        acc = fmaf(dn[r * outW + j], Wn[k * outW + j], acc);
                    }
                    d[i] = __fmul_rn(acc, mm_dact(a[i], act));
                }
                __syncthreads();
            }
            // gradients: each parameter's sum over rows, ascending, continued across chunks
            for (int p = threadIdx.x; p < M.nparams; p += blockDim.x)
            {
                int q = 0;
                while (q + 1 < L && p >= M.wOff[q + 1]) q++;
                const int inW = M.widths[q], outW = M.widths[q + 1];
                const float* d = dl + (size_t)pre[q + 1] * C;
                float g = M.grad[p];
                if (p < M.bOff[q])
                {
                    const int k = (p - M.wOff[q]) / outW, j = (p - M.wOff[q]) - k * outW;
                    const float* ap = acts + (size_t)pre[q] * C;
                    for (int r = 0; r < cr; r++) g = fmaf(ap[r * inW + k], d[r * outW + j], g);
                }
                else
                {
                    const int j = p - M.bOff[q];
                    for (int r = 0; r < cr; r++) g = __fadd_rn(g, d[r * outW + j]);
                }
                M.grad[p] = g;
            }
        }
        __syncthreads();
        if (pl.update)
        {
            if (job.optimizer == MM_SGD)
            {
                const float n = -pl.sgdRate;
                for (int p = threadIdx.x; p < M.nparams; p += blockDim.x) P[p] = fmaf(n, M.grad[p], P[p]);
            }
            else
            {
                const float nstep = -pl.stepSize;
                for (int p = threadIdx.x; p < M.nparams; p += blockDim.x)
                {
                    float g = M.grad[p];
                    float mi = fmaf(pl.beta1, M.m[p], __fmul_rn(pl.oneMinusBeta1, g));
                    float vi = fmaf(pl.beta2, M.v[p], __fmul_rn(__fmul_rn(pl.oneMinusBeta2, g), g));
                    M.m[p] = mi;
                    M.v[p] = vi;
                    float denom = fmaf(__fsqrt_rn(vi), pl.invSqrtBc2, pl.epsilon);
                    P[p] = fmaf(nstep, __fdiv_rn(mi, denom), P[p]);
                }
            }
        }
        if (threadIdx.x == 0) out[job.lossOff + s] = loss;
        __syncthreads();
    }
}

// ── host API ───────────────────────────────────────────────────────────────

static int mm_ok(cudaError_t e) { return e == cudaSuccess ? 0 : -(int)e - 1000; }

/// The interface version of this library: bumped whenever an export's signature or a shared record's layout
/// changes. Amql.MicroModel refuses a library of another version (and runs micromodels on the CPU).
#define AMQM_ABI_VERSION 1
AMQM_EXPORT int amqm_abi_version(void) { return AMQM_ABI_VERSION; }

AMQM_EXPORT int amqm_available(void)
{ AMQL_BIND_DEVICE();
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0 ? 1 : 0;
}

/// A pool for up to maxModels models, with two staging areas of stagingBytes (host → device) and two
/// output areas of outBytes (device → host), all mapped pinned memory. Null on failure.
AMQM_EXPORT void* amqm_create(int maxModels, long long stagingBytes, long long outBytes)
{ AMQL_BIND_DEVICE();
    if (maxModels < 1 || stagingBytes < 1024 || outBytes < 256) return nullptr;
    MmPool* p = new MmPool();
    std::memset(p, 0, sizeof(MmPool));
    p->maxModels = maxModels;
    p->stagingBytes = stagingBytes;
    p->outBytes = outBytes;
    p->host = new MmModel[maxModels];
    std::memset(p->host, 0, sizeof(MmModel) * maxModels);
    bool fail = cudaMalloc(&p->dev, sizeof(MmModel) * maxModels) != cudaSuccess
        || amql_micro_stream(&p->stream) != cudaSuccess
        || cudaEventCreateWithFlags(&p->predicted, cudaEventDisableTiming) != cudaSuccess;
    for (int h = 0; h < 2 && !fail; h++)
    {
        fail = cudaHostAlloc((void**)&p->stagingHost[h], stagingBytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess
            || cudaHostGetDevicePointer((void**)&p->stagingDev[h], p->stagingHost[h], 0) != cudaSuccess
            || cudaHostAlloc((void**)&p->outHost[h], outBytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess
            || cudaHostGetDevicePointer((void**)&p->outDev[h], p->outHost[h], 0) != cudaSuccess;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    if (!fail && cudaDeviceGetAttribute(&p->smemOptIn, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) fail = true;
    if (!fail)
    {
        fail = cudaMemsetAsync(p->dev, 0, sizeof(MmModel) * maxModels, p->stream) != cudaSuccess
            || cudaFuncSetAttribute(mm_forward_ingest, cudaFuncAttributeMaxDynamicSharedMemorySize, p->smemOptIn) != cudaSuccess
            || cudaFuncSetAttribute(mm_train, cudaFuncAttributeMaxDynamicSharedMemorySize, p->smemOptIn) != cudaSuccess
            || cudaStreamSynchronize(p->stream) != cudaSuccess;
    }
    if (fail)
    {
        cudaGetLastError();
        for (int h = 0; h < 2; h++)
        {
            if (p->stagingHost[h]) cudaFreeHost(p->stagingHost[h]);
            if (p->outHost[h]) cudaFreeHost(p->outHost[h]);
        }
        if (p->dev) cudaFree(p->dev);
        if (p->predicted) cudaEventDestroy(p->predicted);
        if (p->stream) cudaStreamDestroy(p->stream);
        delete[] p->host;
        delete p;
        return nullptr;
    }
    return p;
}

static void mm_release(MmPool* p, int slot)
{
    MmModel& m = p->host[slot];
    if (m.params)
    {
        cudaFree(m.params);
        p->deviceBytes -= (long long)(4 * (long long)m.nparams * 4);
    }
    if (m.rx)
    {
        cudaFree(m.rx);
        p->deviceBytes -= (long long)m.replayCap * (m.widths[0] + m.widths[m.layers] + 1) * 4;
    }
    std::memset(&m, 0, sizeof(MmModel));
}

AMQM_EXPORT void amqm_destroy(void* pool)
{ AMQL_BIND_DEVICE();
    MmPool* p = (MmPool*)pool;
    if (!p) return;
    cudaStreamSynchronize(p->stream);
    for (int i = 0; i < p->maxModels; i++) mm_release(p, i);
    for (int h = 0; h < 2; h++)
    {
        cudaFreeHost(p->stagingHost[h]);
        cudaFreeHost(p->outHost[h]);
    }
    cudaFree(p->dev);
    cudaEventDestroy(p->predicted);
    cudaStreamDestroy(p->stream);
    delete[] p->host;
    delete p;
}

AMQM_EXPORT void* amqm_staging(void* pool, int half) { return ((MmPool*)pool)->stagingHost[half & 1]; }
AMQM_EXPORT void* amqm_output(void* pool, int half) { return ((MmPool*)pool)->outHost[half & 1]; }
/// The priority the pool's stream was made at and the device's highest (a lower number is a higher one), for the tests.
AMQM_EXPORT int amqm_stream_priority(void* pool, int* priority, int* greatest)
{ AMQL_BIND_DEVICE();
    int least = 0;
    int rc = mm_ok(cudaStreamGetPriority(((MmPool*)pool)->stream, priority));
    return rc ? rc : mm_ok(cudaDeviceGetStreamPriorityRange(&least, greatest));
}
AMQM_EXPORT int amqm_smem_optin(void* pool) { return ((MmPool*)pool)->smemOptIn; }
AMQM_EXPORT long long amqm_device_bytes(void* pool) { return ((MmPool*)pool)->deviceBytes; }

/// Defines (or redefines) slot `slot`: the architecture and parameters. The optimizer state starts at
/// zero. With replayCap > 0 a new replay ring is allocated (zeroed: empty); with replayCap == -1 the existing
/// ring is kept (a growth or rollback: the architecture changes, the observations stay); 0 none (frozen).
/// Transactional: the new buffers are allocated and filled first, the slot switches to them only when all of
/// that succeeded, and only then are the old ones freed. On any failure the slot is exactly as it was.
/// Synchronous.
AMQM_EXPORT int amqm_define(void* pool, int slot, int layers, const int* widths, const int* acts, const float* params, int replayCap)
{ AMQL_BIND_DEVICE();
    MmPool* p = (MmPool*)pool;
    if (!p || slot < 0 || slot >= p->maxModels || layers < 1 || layers > MM_MAX_LAYERS || replayCap < -1) return -1;
    int rc = mm_ok(cudaStreamSynchronize(p->stream));
    if (rc) return rc;
    const MmModel old = p->host[slot];
    const bool keepRing = replayCap == -1;
    if (keepRing && (!old.rx || old.widths[0] != widths[0] || old.widths[old.layers] != widths[layers])) return -2;

    MmModel n;
    std::memset(&n, 0, sizeof(MmModel));
    n.layers = layers;
    int np = 0, sum = 0;
    for (int l = 0; l <= layers; l++)
    {
        if (widths[l] < 1) return -3;
        n.widths[l] = widths[l];
        sum += widths[l];
    }
    for (int q = 0; q < layers; q++)
    {
        n.acts[q] = acts[q];
        n.wOff[q] = np;
        np += widths[q] * widths[q + 1];
        n.bOff[q] = np;
        np += widths[q + 1];
    }
    n.nparams = np;
    n.sumWidths = sum;

    // the new buffers
    float* block = nullptr;
    float* ring = nullptr;
    const int I = widths[0], O = widths[layers];
    const long long ringFloats = replayCap > 0 ? (long long)replayCap * (I + O + 1) : 0;
    rc = mm_ok(cudaMalloc(&block, 4LL * np * sizeof(float)));
    if (!rc && ringFloats > 0) rc = mm_ok(cudaMalloc(&ring, ringFloats * sizeof(float)));
    if (!rc) rc = mm_ok(cudaMemcpyAsync(block, params, np * sizeof(float), cudaMemcpyHostToDevice, p->stream));
    if (!rc) rc = mm_ok(cudaMemsetAsync(block + np, 0, 3LL * np * sizeof(float), p->stream));
    if (!rc && ring) rc = mm_ok(cudaMemsetAsync(ring, 0, ringFloats * sizeof(float), p->stream));
    n.params = block;
    n.m = block + np;
    n.v = block + 2LL * np;
    n.grad = block + 3LL * np;
    if (keepRing)
    {
        n.rx = old.rx; n.ry = old.ry; n.rw = old.rw; n.replayCap = old.replayCap;
    }
    else if (ring)
    {
        n.rx = ring;
        n.ry = ring + (long long)replayCap * I;
        n.rw = ring + (long long)replayCap * (I + O);
        n.replayCap = replayCap;
    }
    if (!rc) rc = mm_ok(cudaMemcpyAsync(p->dev + slot, &n, sizeof(MmModel), cudaMemcpyHostToDevice, p->stream));
    if (!rc) rc = mm_ok(cudaStreamSynchronize(p->stream));
    if (rc)
    {
        // nothing switched: the device copy still names the old buffers (a failed copy of the record
        // leaves it as it was; synchronise so no queued work still reads the new ones), free the new
        cudaStreamSynchronize(p->stream);
        cudaMemcpy(p->dev + slot, &old, sizeof(MmModel), cudaMemcpyHostToDevice);
        if (block) cudaFree(block);
        if (ring) cudaFree(ring);
        return rc;
    }

    // switched: free what the slot no longer uses
    p->host[slot] = n;
    p->deviceBytes += 4LL * np * 4 + ringFloats * 4;
    if (old.params)
    {
        cudaFree(old.params);
        p->deviceBytes -= 4LL * old.nparams * 4;
    }
    if (!keepRing && old.rx)
    {
        cudaFree(old.rx);
        p->deviceBytes -= (long long)old.replayCap * (old.widths[0] + old.widths[old.layers] + 1) * 4;
    }
    return 0;
}

AMQM_EXPORT int amqm_free(void* pool, int slot)
{ AMQL_BIND_DEVICE();
    MmPool* p = (MmPool*)pool;
    if (!p || slot < 0 || slot >= p->maxModels) return -1;
    int rc = mm_ok(cudaStreamSynchronize(p->stream));
    mm_release(p, slot);
    if (!rc) rc = mm_ok(cudaMemcpyAsync(p->dev + slot, &p->host[slot], sizeof(MmModel), cudaMemcpyHostToDevice, p->stream));
    if (!rc) rc = mm_ok(cudaStreamSynchronize(p->stream));
    return rc;
}

/// Copies slot's parameters to the host (after everything queued). Synchronous.
AMQM_EXPORT int amqm_read(void* pool, int slot, float* params)
{ AMQL_BIND_DEVICE();
    MmPool* p = (MmPool*)pool;
    if (!p || slot < 0 || slot >= p->maxModels || !p->host[slot].params) return -1;
    int rc = mm_ok(cudaMemcpyAsync(params, p->host[slot].params, p->host[slot].nparams * sizeof(float), cudaMemcpyDeviceToHost, p->stream));
    if (!rc) rc = mm_ok(cudaStreamSynchronize(p->stream));
    return rc;
}

/// Reads the Adam moments m and v (each nparams floats), for tests. Synchronous.
AMQM_EXPORT int amqm_read_moments(void* pool, int slot, float* m, float* v)
{ AMQL_BIND_DEVICE();
    MmPool* p = (MmPool*)pool;
    if (!p || slot < 0 || slot >= p->maxModels || !p->host[slot].params) return -1;
    const MmModel& x = p->host[slot];
    int rc = mm_ok(cudaMemcpyAsync(m, x.m, x.nparams * sizeof(float), cudaMemcpyDeviceToHost, p->stream));
    if (!rc) rc = mm_ok(cudaMemcpyAsync(v, x.v, x.nparams * sizeof(float), cudaMemcpyDeviceToHost, p->stream));
    if (!rc) rc = mm_ok(cudaStreamSynchronize(p->stream));
    return rc;
}

/// One tick (see the top of the file). Staging area `half` holds the jobs. Returns at once: the caller
/// waits for the predictions with amqm_wait. trainSmemBytes is the dynamic shared memory of K2.
AMQM_EXPORT int amqm_tick(void* pool, int half, int nTiles, int tileRows, int smemW, int stageFloats, long long tilesOff,
    int nObserve, long long obsOff, int nTrain, long long trainOff, int trainSmemBytes)
{ AMQL_BIND_DEVICE();
    MmPool* p = (MmPool*)pool;
    if (!p) return -1;
    half &= 1;
    if (nTiles + nObserve > 0)
    {
        size_t smem = ((size_t)2 * tileRows * smemW + stageFloats) * sizeof(float);
        if ((long long)smem > p->smemOptIn) return -4;
        mm_forward_ingest<<<nTiles + nObserve, MM_THREADS, smem, p->stream>>>(p->dev, p->stagingDev[half],
            (float*)p->outDev[half], tilesOff, nTiles, obsOff, smemW, stageFloats);
    }
    int rc = mm_ok(cudaEventRecord(p->predicted, p->stream));
    if (rc) return rc;
    if (nTrain > 0)
    {
        if (trainSmemBytes > p->smemOptIn) return -5;
        mm_train<<<nTrain, MM_THREADS, trainSmemBytes, p->stream>>>(p->dev, p->stagingDev[half], (float*)p->outDev[half], trainOff,
            trainSmemBytes / (int)sizeof(float));
    }
    return mm_ok(cudaGetLastError());
}

/// Waits for the last tick's predictions (not its training).
AMQM_EXPORT int amqm_wait(void* pool)
{ AMQL_BIND_DEVICE();
    MmPool* p = (MmPool*)pool;
    return p ? mm_ok(cudaEventSynchronize(p->predicted)) : -1;
}

/// Waits for everything queued, training included.
AMQM_EXPORT int amqm_sync(void* pool)
{ AMQL_BIND_DEVICE();
    MmPool* p = (MmPool*)pool;
    return p ? mm_ok(cudaStreamSynchronize(p->stream)) : -1;
}
