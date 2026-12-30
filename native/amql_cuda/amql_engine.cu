// amql_engine.cu — the device-resident decode engine.
//
// Where amql_cuda.cu offloads single operators from a host-driven loop (a
// round trip per GEMM), this file holds the pieces of a whole forward pass
// that stays on the device: weights uploaded once as BF16 (or f32 when the
// container or a patch makes them so), activations, KV cache and recurrent
// state all resident, and one decode step captured into a CUDA graph so a
// token costs one launch and two small copies.
//
// The managed side (Amql.Inference.GpuEngine) walks the op plan and issues
// these entry points in order; every kernel takes raw device pointers so
// the plan, not this file, decides the model's shape. Positions are read
// from a device counter (*pos), never baked into a launch, which is what
// lets the same captured graph serve every decode step.
//
// Numerics: f32 activations and accumulation throughout. Weights are the
// container's own values (BF16 widened exactly in registers). Results agree
// with the managed path to rounding (reduction order differs), not bit for
// bit.

#include "amql_engine.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <unordered_map>
#include <vector>

// ── stream captures and device-wide waits (amql_engine.h) ──────────────────

static std::mutex gCaptureMutex;
static std::condition_variable gCaptureChanged;
static int gCapturesOpen = 0;                 // captures under way, on any thread
static int gDeviceWaits = 0;                  // device-wide waits asked for or running
static std::atomic<long long> gCapturesBegun{0};
static thread_local int tCapturesOpen = 0;    // this thread's own

void amql_capture_enter()
{
    gCapturesBegun++;
    if (tCapturesOpen++ > 0) return;          // inside a capture of this thread's: already counted
    std::unique_lock<std::mutex> lock(gCaptureMutex);
    // A device-wide wait goes first, so captures that follow one another cannot hold it off for ever.
    gCaptureChanged.wait(lock, [] { return gDeviceWaits == 0; });
    gCapturesOpen++;
}

void amql_capture_leave()
{
    if (tCapturesOpen == 0) return;           // no capture of this thread's is open
    if (--tCapturesOpen > 0) return;
    {
        std::lock_guard<std::mutex> lock(gCaptureMutex);
        gCapturesOpen--;
    }
    gCaptureChanged.notify_all();
}

AmqlNoCapture::AmqlNoCapture() : held(tCapturesOpen == 0)
{
    if (!held) return;
    std::unique_lock<std::mutex> lock(gCaptureMutex);
    gDeviceWaits++;                           // captures that have not begun wait for this to go
    gCaptureChanged.wait(lock, [] { return gCapturesOpen == 0; });
}

AmqlNoCapture::~AmqlNoCapture()
{
    if (!held) return;
    {
        std::lock_guard<std::mutex> lock(gCaptureMutex);
        gDeviceWaits--;
    }
    gCaptureChanged.notify_all();
}

/// Waits for everything queued on the device, on every stream, without disturbing a capture.
AMQE_EXPORT int amqe_device_wait(void)
{ AMQL_BIND_DEVICE();
    AmqlNoCapture quiet;
    return ok(cudaDeviceSynchronize());
}

/// How many stream captures have begun in this process (for tests and diagnostics).
AMQE_EXPORT long long amqe_captures_begun(void) { return gCapturesBegun.load(); }

static void dense_cache_free(Engine* e);
static void dense_cache_yield(size_t need);
static bool process_cap_room(size_t need, bool keepReserve);
static void stream_marks_free(Engine* e);

int gPdlWanted = 1;

/// Whether the kernels launched from now on take part in dependent launch (a
/// captured graph keeps what it was captured with).
AMQE_EXPORT void amqe_set_pdl(int on) { AMQL_BIND_DEVICE(); gPdlWanted = on ? 1 : 0; }

static int create_engine(Engine** out, bool background)
{ AMQL_BIND_DEVICE();
    auto* e = new Engine();
    if (background)
    {
        int least, greatest;
        if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess ||
            least == greatest ||
            cudaStreamCreateWithPriority(&e->stream, cudaStreamNonBlocking, least) != cudaSuccess)
        {
            cudaGetLastError();
            delete e;
            return -1;
        }
    }
    else if (amql_serving_stream(&e->stream) != cudaSuccess) { delete e; return -1; }
    if (cublasCreate(&e->blas) != CUBLAS_STATUS_SUCCESS) { cudaStreamDestroy(e->stream); delete e; return -2; }
    if (cublasSetStream(e->blas, e->stream) != CUBLAS_STATUS_SUCCESS)
    {
        AmqlNoCapture quiet;
        cublasDestroy(e->blas);
        cudaStreamDestroy(e->stream);
        delete e;
        return -3;
    }
    // Plain FP32 SGEMM: no TF32 down-conversion.
    cublasSetMathMode(e->blas, CUBLAS_DEFAULT_MATH);
    *out = e;
    return 0;
}

AMQE_EXPORT int amqe_create(Engine** out) { return create_engine(out, false); }

AMQE_EXPORT int amqe_create_background(Engine** out)
{
#ifdef AMQL_HIP
    return -1;
#else
    return create_engine(out, true);
#endif
}

AMQE_EXPORT void amqe_destroy(Engine* e)
{ AMQL_BIND_DEVICE();
    if (!e) return;
    cudaStreamSynchronize(e->stream);
    if (e->exec) cudaGraphExecDestroy(e->exec);
    if (e->graph) cudaGraphDestroy(e->graph);
    if (e->widen) cudaFree(e->widen);
    if (e->xb) cudaFree(e->xb);
    if (e->scores) cudaFree(e->scores);
    if (e->kvWiden) cudaFree(e->kvWiden);
    if (e->chunk) cudaFree(e->chunk);
    dense_cache_free(e);
    stream_marks_free(e);
    moe_prompt_free(e);
    if (e->blas)
    {
        // cublasDestroy waits for the whole device (measured: beside a thread capturing a stream it
        // is refused with 900 and the capture ends 901; cublasCreate is not). So it takes turns
        // with the captures of every other engine, as the device-wide waits here do.
        AmqlNoCapture quiet;
        cublasDestroy(e->blas);
    }
    if (e->stream) cudaStreamDestroy(e->stream);
    delete e;
}

AMQE_EXPORT int amqe_alloc(void** ptr, size_t bytes)
{ AMQL_BIND_DEVICE();
    *ptr = nullptr;
    // Decoded dense weights are a cache: they give way to anything the engine must hold.
    dense_cache_yield(bytes);
    if (!process_cap_room(bytes, false))
    {
        // Past --gpu-memory (amqe_process_cap): the whole cache gives way, and if that is not
        // enough the allocation fails as it would on a smaller device, rather than taking the
        // process past its cap (where, under WDDM, the OS pages video memory to system RAM).
        dense_cache_yield((size_t)-1);
        if (!process_cap_room(bytes, false)) return ok(cudaErrorMemoryAllocation);
    }
    if (cudaMalloc(ptr, bytes == 0 ? 16 : bytes) == cudaSuccess) return 0;
    cudaGetLastError();
    dense_cache_yield((size_t)-1);
    return ok(cudaMalloc(ptr, bytes == 0 ? 16 : bytes));
}

void amql_cache_yield(size_t need) { dense_cache_yield(need); }

AMQE_EXPORT int amqe_free(void* ptr) { AMQL_BIND_DEVICE(); return ptr ? ok(cudaFree(ptr)) : 0; }

AMQE_EXPORT int amqe_host_alloc(void** ptr, size_t bytes) { AMQL_BIND_DEVICE(); return ok(cudaMallocHost(ptr, bytes)); }
AMQE_EXPORT int amqe_host_free(void* ptr) { AMQL_BIND_DEVICE(); return ptr ? ok(cudaFreeHost(ptr)) : 0; }

AMQE_EXPORT int amqe_sm_count(void)
{ AMQL_BIND_DEVICE();
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return sms;
}

AMQE_EXPORT int amqe_mem_info(size_t* freeBytes, size_t* totalBytes) { AMQL_BIND_DEVICE(); return ok(cudaMemGetInfo(freeBytes, totalBytes)); }

AMQE_EXPORT int amqe_upload(Engine* e, void* dst, const void* src, size_t bytes)
{ AMQL_BIND_DEVICE();
    int r = ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, e->stream));
    return r ? r : ok(cudaStreamSynchronize(e->stream));
}

AMQE_EXPORT int amqe_download(Engine* e, void* dst, const void* src, size_t bytes)
{ AMQL_BIND_DEVICE();
    int r = ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, e->stream));
    return r ? r : ok(cudaStreamSynchronize(e->stream));
}

/// Stream-ordered copies (captured into the graph when issued inside one).
AMQE_EXPORT int amqe_copy_async(Engine* e, void* dst, const void* src, size_t bytes, int kind)
{ AMQL_BIND_DEVICE();
    return ok(cudaMemcpyAsync(dst, src, bytes, (cudaMemcpyKind)kind, e->stream));
}

// Several copies on the device in one launch: a rewind restores a state and a history a
// layer, and as many separate copies cost the host more than the device spends moving the bytes.
constexpr int COPY_MANY = 128;                 // copies a launch (its arguments stay under 4 KB)
constexpr size_t COPY_MANY_CHUNK = 32 * 1024;  // bytes a block
struct CopyManyArgs
{
    uint4* dst[COPY_MANY]; const uint4* src[COPY_MANY];
    unsigned end[COPY_MANY];                   // the blocks of copies 0..i
    unsigned units[COPY_MANY];                 // 16-byte units of copy i
    int n;
};
__global__ void copy_many_kernel(const CopyManyArgs a)
{
    pdl_enter();
    int i = 0;
    while (i < a.n - 1 && blockIdx.x >= a.end[i]) i++;
    const unsigned first = (blockIdx.x - (i ? a.end[i - 1] : 0)) * (unsigned)(COPY_MANY_CHUNK / 16);
    const unsigned last = min(a.units[i], first + (unsigned)(COPY_MANY_CHUNK / 16));
    for (unsigned u = first + threadIdx.x; u < last; u += blockDim.x) a.dst[i][u] = a.src[i][u];
}

/// n device copies in the stream's order, as one launch where they allow it (16-byte aligned
/// and sized); no copy's destination may overlap another's source or destination.
AMQE_EXPORT int amqe_copy_many(Engine* e, void* const* dst, const void* const* src, const size_t* bytes, int n)
{ AMQL_BIND_DEVICE();
    CopyManyArgs a;
    a.n = 0;
    unsigned blocks = 0;
    auto flush = [&]()
    {
        if (a.n > 0) launch(copy_many_kernel, blocks, 256, 0, e->stream, a);
        a.n = 0;
        blocks = 0;
        return ok(cudaGetLastError());
    };
    for (int i = 0; i < n; i++)
    {
        if (bytes[i] == 0) continue;
        if (((reinterpret_cast<uintptr_t>(dst[i]) | reinterpret_cast<uintptr_t>(src[i]) | bytes[i]) & 15) != 0 || bytes[i] / 16 > 0xffffffffull)
        {
            const int rc = ok(cudaMemcpyAsync(dst[i], src[i], bytes[i], cudaMemcpyDeviceToDevice, e->stream));
            if (rc) return rc;
            continue;
        }
        a.dst[a.n] = static_cast<uint4*>(dst[i]);
        a.src[a.n] = static_cast<const uint4*>(src[i]);
        a.units[a.n] = (unsigned)(bytes[i] / 16);
        blocks += (unsigned)((bytes[i] + COPY_MANY_CHUNK - 1) / COPY_MANY_CHUNK);
        a.end[a.n++] = blocks;
        if (a.n == COPY_MANY) if (const int rc = flush()) return rc;
    }
    return flush();
}

AMQE_EXPORT int amqe_memset(Engine* e, void* dst, int value, size_t bytes)
{ AMQL_BIND_DEVICE();
    return ok(cudaMemsetAsync(dst, value, bytes, e->stream));
}

AMQE_EXPORT int amqe_sync(Engine* e) { AMQL_BIND_DEVICE(); return ok(cudaStreamSynchronize(e->stream)); }

/// The priority the engine's stream was made at (amql_serving_stream), for the tests.
AMQE_EXPORT int amqe_stream_priority(Engine* e, int* priority) { AMQL_BIND_DEVICE(); return ok(cudaStreamGetPriority(e->stream, priority)); }

// ── a point in the stream, waited on alone ─────────────────────────────────
//
// The host's n-gram row read wants the hash's ids, not the whole pass: the
// hash runs at the pass's start, a mark records its place, and the read waits
// on the mark while the device runs the layers before the gather. The copy
// that follows is a plain cudaMemcpy (the engine's stream is non-blocking, so
// it does not drag the stream's later work in); the mark guarantees the ids.

static std::mutex gStreamMarkMutex;
static std::unordered_map<Engine*, cudaEvent_t> gStreamMarks;

AMQE_EXPORT int amqe_stream_mark(Engine* e)
{ AMQL_BIND_DEVICE();
    std::lock_guard<std::mutex> lock(gStreamMarkMutex);
    cudaEvent_t ev;
    auto it = gStreamMarks.find(e);
    if (it == gStreamMarks.end())
    {
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return ok(cudaGetLastError());
        gStreamMarks[e] = ev;
    }
    else
    {
        ev = it->second;
    }
    return ok(cudaEventRecord(ev, e->stream));
}

AMQE_EXPORT int amqe_stream_wait(Engine* e)
{ AMQL_BIND_DEVICE();
    cudaEvent_t ev;
    {
        std::lock_guard<std::mutex> lock(gStreamMarkMutex);
        auto it = gStreamMarks.find(e);
        if (it == gStreamMarks.end()) return -100;
        ev = it->second;
    }
    return ok(cudaEventSynchronize(ev));
}

static void stream_marks_free(Engine* e)
{
    std::lock_guard<std::mutex> lock(gStreamMarkMutex);
    auto it = gStreamMarks.find(e);
    if (it == gStreamMarks.end()) return;
    cudaEventDestroy(it->second);
    gStreamMarks.erase(it);
}

/// A copy that waits for nothing but its own bytes: the caller guarantees the
/// source is written (amqe_stream_wait). The engine's stream is non-blocking.
AMQE_EXPORT int amqe_download_now(Engine* e, void* dst, const void* src, size_t bytes)
{ AMQL_BIND_DEVICE();
    return ok(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}
/// The engine's stream, for kernels in other sources (amql_depth.cu) that run beside the engine's calls.
AMQE_EXPORT cudaStream_t amqe_stream(Engine* e) { AMQL_BIND_DEVICE(); return e->stream; }

AMQE_EXPORT int amqe_last_error(void) { AMQL_BIND_DEVICE(); return (int)cudaGetLastError(); }

// ── graph capture ──────────────────────────────────────────────────────────

AMQE_EXPORT int amqe_capture_begin(Engine* e)
{ AMQL_BIND_DEVICE();
    if (e->exec) { cudaGraphExecDestroy(e->exec); e->exec = nullptr; }
    if (e->graph) { cudaGraphDestroy(e->graph); e->graph = nullptr; }
    amql_capture_enter();
    int r = ok(cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal));
    if (r) amql_capture_leave();
    return r;
}

AMQE_EXPORT int amqe_capture_end(Engine* e)
{ AMQL_BIND_DEVICE();
    int r = ok(cudaStreamEndCapture(e->stream, &e->graph));
    amql_capture_leave();
    if (r) return r;
    return ok(cudaGraphInstantiate(&e->exec, e->graph, 0));
}

AMQE_EXPORT int amqe_capture_drop(Engine* e)
{ AMQL_BIND_DEVICE();
    if (e->exec) { cudaGraphExecDestroy(e->exec); e->exec = nullptr; }
    if (e->graph) { cudaGraphDestroy(e->graph); e->graph = nullptr; }
    return 0;
}

AMQE_EXPORT int amqe_graph_launch(Engine* e)
{ AMQL_BIND_DEVICE();
    if (!e->exec) return -1;
    int r = ok(cudaGraphLaunch(e->exec, e->stream));
    return r ? r : ok(cudaStreamSynchronize(e->stream));
}

/// Launch only — the caller synchronises (amqe_sync) when it needs the result.
AMQE_EXPORT int amqe_graph_launch_async(Engine* e)
{ AMQL_BIND_DEVICE();
    if (!e->exec) return -1;
    return ok(cudaGraphLaunch(e->exec, e->stream));
}

// ── NVFP4 KV rows ──────────────────────────────────────────────────────────
//
// With kvFp4 a cache row (one position, kvDim = hkv·d values) is: the E2M1
// codes two to a byte (low nibble first), then an E4M3 scale per 16 values,
// then an f32 scale per head (its |max| / (448·6), so every block scale fits
// E4M3), padded to 16 bytes. A value is code · e4m3(block) · head scale.
// The writer quantises each row once; every reader dequantises as it loads.

__host__ __device__ __forceinline__ int kv4_head_off(int kvDim) { return ((kvDim / 2 + kvDim / 16) + 3) & ~3; }
__host__ __device__ __forceinline__ int kv4_row_bytes(int kvDim, int hkv) { return (kv4_head_off(kvDim) + 4 * hkv + 15) & ~15; }

// A sequence may keep its first rows exact (its position counter's second
// int, `exact`: the row count in the low 30 bits, and bit 30 set when they are
// FP16 rather than f32). An NVFP4 cache then holds those rows first, and NVFP4
// rows after them.
__host__ __device__ __forceinline__ int ex_rows(int exact) { return exact & 0x3FFFFFFF; }
__host__ __device__ __forceinline__ bool ex_f16(int exact) { return (exact >> 30) & 1; }

/// Byte offset of row key in such a cache.
__host__ __device__ __forceinline__ long long kv4_row_at(long long key, int exact, int kvDim, int hkv)
{
    int rows = ex_rows(exact);
    long long w = ex_f16(exact) ? 2 : 4;
    return key < rows ? key * kvDim * w
                      : (long long)rows * kvDim * w + (key - rows) * kv4_row_bytes(kvDim, hkv);
}

/// An exact row's value: f32, or FP16 when the sequence keeps them so.
__device__ __forceinline__ float kv_exact_at(const float* cache, long long idx, int exact)
{
    return ex_f16(exact) ? __half2float(reinterpret_cast<const __half*>(cache)[idx]) : cache[idx];
}

/// Value col of row key in a cache of kvDim-wide rows with d-wide heads.
template <bool FP4>
__device__ __forceinline__ float kv_at(const float* cache, long long key, int col, int kvDim, int d, int exact = 0)
{
    if constexpr (!FP4)
    {
        return cache[key * kvDim + col];
    }
    else
    {
        if (key < ex_rows(exact)) return kv_exact_at(cache, key * kvDim + col, exact);
        const unsigned char* row = reinterpret_cast<const unsigned char*>(cache) + kv4_row_at(key, exact, kvDim, kvDim / d);
        unsigned int code = (row[col >> 1] >> ((col & 1) << 2)) & 15u;
        float s = e4m3_value(row[kvDim / 2 + (col >> 4)]) * reinterpret_cast<const float*>(row + kv4_head_off(kvDim))[col / d];
        return e2m1_of(code) * s;
    }
}

AMQE_EXPORT long long amqe_kv_row_bytes(int hkv, int d, int fmt)
{ AMQL_BIND_DEVICE();
    int kvDim = hkv * d;
    return fmt ? kv4_row_bytes(kvDim, hkv) : (long long)kvDim * 4;
}

// ── GEMV: y[r, j] = epilogue(Σ_c W[j, c] · x[r, c]) for R ≤ 8 rows ─────────
//
// One warp per output row j (grid-stride, so a wide head reuses its blocks);
// each lane streams 16-byte runs of the weight row and dots them against
// every activation row. Optionally the rows are normalised first (the norm
// that precedes this projection, fused: each block normalises x into shared
// memory, which costs a re-read of x per block instead of a launch). The
// epilogue adds a bias, applies an activation, and adds into a residual (in
// place when y == residual — each element is read once, then written).

struct GemvArgs
{
    const void* w; int n; int k;
    const float* x; int ldx;
    float* y; int ldy;
    const float* bias;
    const float* residual; int ldr; float resScale;
    int act;
    int glu;          // 1: rows j and n + j are gate and up; y = act(g)·u (n = intermediate)
    const float* normW; float normOff; const float* normBias; float normEps; int normKind;
    int prefetch;     // pull the first rows into L2 before waiting on the previous kernel
    const unsigned char* wScales;   // 4-bit weights: the block scales
    const float* rowScale;          // 4-bit weights: each output row's tensor scale (null: 1)
};

// SPLIT warps share each output row (each takes every SPLIT-th 256-column
// run), so a narrow matrix — 1024 outputs over 170 SMs is six warps each —
// still keeps enough loads in flight to saturate memory.
template <typename WT, int R, int SPLIT, int RW, bool RMS>
__global__ void __launch_bounds__(256) gemv_kernel(GemvArgs a)
{
    constexpr int WARPS = 8;
    constexpr int GROUP = WARPS / SPLIT * RW;   // output rows per block iteration
    extern __shared__ float xs[];          // [R × k] when a norm other than RMS is fused
    __shared__ float red[32];
    __shared__ float part[SPLIT > 1 ? WARPS : 1][RW][2][R];
    __shared__ float partSs[SPLIT > 1 ? WARPS : 1][R];
    const WT* W = static_cast<const WT*>(a.w);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int sub = warp % SPLIT, slot = warp / SPLIT;
    int k = a.k;
    pdl_trigger();
    if (a.prefetch)
    {
        // The weights are never written: pull this block's first rows into L2
        // while the kernel before is still finishing.
        int rowsW0 = a.glu ? 2 : 1;
        long long rowBytes = WTraits<WT>::rowBytes(k);
        int jb0 = blockIdx.x * GROUP + slot * RW;
        for (int q = 0; q < RW; q++)
        {
            int j = jb0 + q;
            if (j >= a.n) break;
            for (int s0 = 0; s0 < rowsW0; s0++)
            {
                const char* row = reinterpret_cast<const char*>(a.w) + (long long)(s0 == 0 ? j : a.n + j) * rowBytes;
                for (long long off = (long long)(sub * 32 + lane) * 128; off < rowBytes; off += 128LL * 32 * SPLIT)
                    AMQL_PREFETCH_L2(row + off);
            }
        }
    }
    pdl_wait();
    const float* xb = a.x;
    int ldx = a.ldx;
    // RMS norm without a bias (the common case): each warp reads x and the
    // norm's weights straight from cache inside the dot loop and sums x² over
    // its own columns; 1/rms is one number per row, applied in the epilogue.
    // Nothing waits on a block-wide pass before the weights start streaming.
    constexpr bool rms = RMS;
    if (a.normW && !rms)
    {
        for (int r = 0; r < R; r++)
        {
            const float* xr = a.x + (long long)r * a.ldx;
            float mean = 0.f;
            if (a.normKind == 1)
            {
                float t = 0.f;
                for (int c = threadIdx.x; c < k; c += blockDim.x) t += xr[c];
                mean = block_sum(t, red) / k;
            }
            float ss = 0.f;
            for (int c = threadIdx.x; c < k; c += blockDim.x) { float d = xr[c] - mean; ss += d * d; }
            float inv = rsqrtf(block_sum(ss, red) / k + a.normEps);
            for (int c = threadIdx.x; c < k; c += blockDim.x)
            {
                float v = (xr[c] - mean) * inv * (a.normW[c] + a.normOff);
                if (a.normBias) v += a.normBias[c];
                xs[r * k + c] = v;
            }
        }
        __syncthreads();
        xb = xs;
        ldx = k;
    }
    const float* gw = a.normW;
    const float off = a.normOff;

    const int rowsW = a.glu ? 2 : 1;
    bool vec = (k & (WTraits<WT>::fp4 ? 31 : 7)) == 0 && (ldx & 3) == 0;
    int kv = vec ? k : 0;
    int groups = (a.n + GROUP - 1) / GROUP;
    for (int grp = blockIdx.x; grp < groups; grp += gridDim.x)
    {
        int jb = grp * GROUP + slot * RW;
        float acc[RW][2][R];
        float ssq[R];
        #pragma unroll
        for (int r = 0; r < R; r++) ssq[r] = 0.f;
        #pragma unroll
        for (int q = 0; q < RW; q++)
            #pragma unroll
            for (int s = 0; s < 2; s++)
                #pragma unroll
                for (int r = 0; r < R; r++) acc[q][s][r] = 0.f;

        for (int s = 0; s < rowsW; s++)
        {
            long long rowBase[RW];
            bool live[RW];
            #pragma unroll
            for (int q = 0; q < RW; q++)
            {
                live[q] = jb + q < a.n;
                rowBase[q] = (long long)(s == 0 ? jb + q : a.n + jb + q) * k;
            }
            // A lane takes E columns a step: 8 BF16 or f32 (16 or 32 bytes), or
            // 32 FP4 elements (16 bytes, one load for four groups of 8).
            constexpr bool fp4 = WTraits<WT>::fp4;
            constexpr int E = fp4 ? 32 : 8;
            #pragma unroll (fp4 ? (R == 1 ? 2 : kFp4Unroll) : 4)
            for (int c0 = (sub * 32 + lane) * E; c0 < kv; c0 += 32 * E * SPLIT)
            {
            uint4 packs[RW];
            if constexpr (fp4)
            {
                #pragma unroll
                for (int q = 0; q < RW; q++)
                    packs[q] = live[q]
                        ? __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const unsigned char*>(a.w) + ((rowBase[q] + c0) >> 1)))
                        : make_uint4(0, 0, 0, 0);
            }
            #pragma unroll
            for (int g = 0; g < E / 8; g++)
            {
                const int c = c0 + 8 * g;
                float wv[RW][8];
                float gsc[RW];   // 4-bit: the group's block scale, applied to its partial sum
                #pragma unroll
                for (int q = 0; q < RW; q++)
                {
                    if constexpr (fp4)
                    {
                        unsigned int word = g == 0 ? packs[q].x : g == 1 ? packs[q].y : g == 2 ? packs[q].z : packs[q].w;
                        decode8_e2m1(word, wv[q]);
                        gsc[q] = live[q] ? fp4_block_scale(W, a.wScales, rowBase[q] + c) : 0.f;
                    }
                    else if (live[q]) loadw(W, a.wScales, rowBase[q] + c, wv[q]);
                    else
                        #pragma unroll
                        for (int i = 0; i < 8; i++) wv[q][i] = 0.f;
                }
                float4 g0 = make_float4(1.f, 1.f, 1.f, 1.f), g1 = g0;
                if (rms)
                {
                    g0 = *reinterpret_cast<const float4*>(gw + c);
                    g1 = *reinterpret_cast<const float4*>(gw + c + 4);
                    g0.x += off; g0.y += off; g0.z += off; g0.w += off;
                    g1.x += off; g1.y += off; g1.z += off; g1.w += off;
                }
                #pragma unroll
                for (int r = 0; r < R; r++)
                {
                    const float4* xp = reinterpret_cast<const float4*>(xb + (long long)r * ldx + c);
                    float4 x0 = xp[0], x1 = xp[1];
                    if (rms)
                    {
                        if (s == 0)
                        {
                            float t = ssq[r];
                            t = fmaf(x0.x, x0.x, t); t = fmaf(x0.y, x0.y, t); t = fmaf(x0.z, x0.z, t); t = fmaf(x0.w, x0.w, t);
                            t = fmaf(x1.x, x1.x, t); t = fmaf(x1.y, x1.y, t); t = fmaf(x1.z, x1.z, t); t = fmaf(x1.w, x1.w, t);
                            ssq[r] = t;
                        }
                        x0.x *= g0.x; x0.y *= g0.y; x0.z *= g0.z; x0.w *= g0.w;
                        x1.x *= g1.x; x1.y *= g1.y; x1.z *= g1.z; x1.w *= g1.w;
                    }
                    #pragma unroll
                    for (int q = 0; q < RW; q++)
                    {
                        if constexpr (fp4)
                        {
                            float t = wv[q][0] * x0.x;
                            t = fmaf(wv[q][1], x0.y, t);
                            t = fmaf(wv[q][2], x0.z, t); t = fmaf(wv[q][3], x0.w, t);
                            t = fmaf(wv[q][4], x1.x, t); t = fmaf(wv[q][5], x1.y, t);
                            t = fmaf(wv[q][6], x1.z, t); t = fmaf(wv[q][7], x1.w, t);
                            acc[q][s][r] = fmaf(gsc[q], t, acc[q][s][r]);
                        }
                        else
                        {
                            float t = acc[q][s][r];
                            t = fmaf(wv[q][0], x0.x, t); t = fmaf(wv[q][1], x0.y, t);
                            t = fmaf(wv[q][2], x0.z, t); t = fmaf(wv[q][3], x0.w, t);
                            t = fmaf(wv[q][4], x1.x, t); t = fmaf(wv[q][5], x1.y, t);
                            t = fmaf(wv[q][6], x1.z, t); t = fmaf(wv[q][7], x1.w, t);
                            acc[q][s][r] = t;
                        }
                    }
                }
            }
            }
            for (int c = kv + sub * 32 + lane; c < k; c += 32 * SPLIT)
            {
                float gc = rms ? gw[c] + off : 1.f;
                #pragma unroll
                for (int r = 0; r < R; r++)
                {
                    float xv = xb[(long long)r * ldx + c];
                    if (rms && s == 0) ssq[r] = fmaf(xv, xv, ssq[r]);
                    xv *= gc;
                    #pragma unroll
                    for (int q = 0; q < RW; q++)
                    {
                        if (!live[q]) continue;
                        acc[q][s][r] = fmaf(loadw1(W, a.wScales, rowBase[q] + c), xv, acc[q][s][r]);
                    }
                }
            }
        }
        #pragma unroll
        for (int q = 0; q < RW; q++)
            #pragma unroll
            for (int s = 0; s < 2; s++)
                #pragma unroll
                for (int r = 0; r < R; r++) acc[q][s][r] = (s == 0 || a.glu) ? warp_sum(acc[q][s][r]) : 0.f;
        if (rms)
            #pragma unroll
            for (int r = 0; r < R; r++) ssq[r] = warp_sum(ssq[r]);

        if (SPLIT > 1)
        {
            if (lane == 0)
            {
                #pragma unroll
                for (int q = 0; q < RW; q++)
                    #pragma unroll
                    for (int s = 0; s < 2; s++)
                        #pragma unroll
                        for (int r = 0; r < R; r++) part[warp][q][s][r] = acc[q][s][r];
                #pragma unroll
                for (int r = 0; r < R; r++) partSs[warp][r] = ssq[r];
            }
            __syncthreads();
            if (sub == 0)
            {
                #pragma unroll
                for (int t = 1; t < SPLIT; t++)
                {
                    #pragma unroll
                    for (int q = 0; q < RW; q++)
                        #pragma unroll
                        for (int s = 0; s < 2; s++)
                            #pragma unroll
                            for (int r = 0; r < R; r++) acc[q][s][r] += part[warp + t][q][s][r];
                    #pragma unroll
                    for (int r = 0; r < R; r++) ssq[r] += partSs[warp + t][r];
                }
            }
            __syncthreads();
        }

        if (sub == 0 && lane == 0)
        {
            float inv[R];
            #pragma unroll
            for (int r = 0; r < R; r++) inv[r] = rms ? rsqrtf(ssq[r] / k + a.normEps) : 1.f;
            #pragma unroll
            for (int q = 0; q < RW; q++)
            {
                int j = jb + q;
                if (j >= a.n) continue;
                #pragma unroll
                for (int r = 0; r < R; r++)
                {
                    float g = acc[q][0][r] * inv[r], u = acc[q][1][r] * inv[r];
                    if (a.rowScale) { g *= a.rowScale[j]; if (a.glu) u *= a.rowScale[a.n + j]; }
                    float v;
                    if (a.glu)
                    {
                        if (a.bias) { g += a.bias[j]; u += a.bias[a.n + j]; }
                        v = activate(g, a.act) * u;
                    }
                    else
                    {
                        v = g;
                        if (a.bias) v += a.bias[j];
                        v = activate(v, a.act);
                    }
                    if (a.residual) v = a.residual[(long long)r * a.ldr + j] + a.resScale * v;
                    a.y[(long long)r * a.ldy + j] = v;
                }
            }
        }
    }
}


// RW output rows per warp: each activation load then serves RW weight rows.
template <typename WT, int SPLIT, int RW, bool RMS>
static void launch_gemv_rows(Engine* e, const GemvArgs& a, int rows, int blocks, size_t smem)
{
    switch (rows)
    {
        case 3: launch(gemv_kernel<WT, 3, SPLIT, RW, RMS>, blocks, 256, smem, e->stream, a); break;
        case 4: launch(gemv_kernel<WT, 4, SPLIT, RW, RMS>, blocks, 256, smem, e->stream, a); break;
        case 5: launch(gemv_kernel<WT, 5, SPLIT, RW, RMS>, blocks, 256, smem, e->stream, a); break;
        case 6: launch(gemv_kernel<WT, 6, SPLIT, RW, RMS>, blocks, 256, smem, e->stream, a); break;
        case 7: launch(gemv_kernel<WT, 7, SPLIT, RW, RMS>, blocks, 256, smem, e->stream, a); break;
        default: launch(gemv_kernel<WT, 8, SPLIT, RW, RMS>, blocks, 256, smem, e->stream, a); break;
    }
}

template <typename WT, int SPLIT, bool RMS>
static void launch_gemv_split(Engine* e, const GemvArgs& a, int rows, int rw, int blocks, size_t smem)
{
    if (rows == 1)
    {
        if (rw >= 8) launch(gemv_kernel<WT, 1, SPLIT, 8, RMS>, blocks, 256, smem, e->stream, a);
        else if (rw >= 4) launch(gemv_kernel<WT, 1, SPLIT, 4, RMS>, blocks, 256, smem, e->stream, a);
        else launch(gemv_kernel<WT, 1, SPLIT, 2, RMS>, blocks, 256, smem, e->stream, a);
        return;
    }
    if (rows == 2)
    {
        if (rw >= 4) launch(gemv_kernel<WT, 2, SPLIT, 4, RMS>, blocks, 256, smem, e->stream, a);
        else launch(gemv_kernel<WT, 2, SPLIT, 2, RMS>, blocks, 256, smem, e->stream, a);
        return;
    }
#ifndef AMQE_GEMV_BENCH_FEW_ROWS   // a benchmark build that only runs one or two rows
    if (rw >= 4) launch_gemv_rows<WT, SPLIT, 4, RMS>(e, a, rows, blocks, smem);
    else if (rw == 2) launch_gemv_rows<WT, SPLIT, 2, RMS>(e, a, rows, blocks, smem);
    else launch_gemv_rows<WT, SPLIT, 1, RMS>(e, a, rows, blocks, smem);
#endif
}

template <typename WT, bool RMS>
static void launch_gemv_kernel(Engine* e, const GemvArgs& a, int rows, int split, int rw, int blocks, size_t smem)
{
    switch (split)
    {
        case 1: launch_gemv_split<WT, 1, RMS>(e, a, rows, rw, blocks, smem); break;
        case 2: launch_gemv_split<WT, 2, RMS>(e, a, rows, rw, blocks, smem); break;
        case 8: launch_gemv_split<WT, 8, RMS>(e, a, rows, rw, blocks, smem); break;
        default: launch_gemv_split<WT, 4, RMS>(e, a, rows, rw, blocks, smem); break;
    }
}

// ── 4-bit GEMV with x in shared memory, for 1-8 rows ───────────────────────
//
// A lane of gemv_kernel takes 32 elements (16 bytes) of a 4-bit row, so it
// reads 128 bytes of each x row a step, and the 32 lanes of a warp read 32
// cache lines for every float4 of x: the x loads, not the weights, set the
// pace, and each row more costs as much again. Here a block first copies its
// rows of x into shared memory, swizzled so the lanes' float4s fall in
// distinct banks; the next weight run is in flight while one is used; the
// warp's partial sums are reduced together; and each lane writes its own
// outputs. Every output is summed exactly as gemv_kernel sums it at the same
// split (the same columns a lane, the same group-of-8 dot and block-scale FMA,
// the same butterfly pairs, the same split combine), so the values do not
// change, and with the row-invariant split neither do they with the row count.
// AMQE_GEMV_SHARED_X=0 keeps gemv_kernel.

// N partial sums (a power of two up to 32) across the warp, with warp_sum's
// pairs: a butterfly level halves the values a lane holds, so N sums take N - 1
// + 5 shuffles instead of 5N. Lane l ends with value l >> (5 - log2 N).
template <int N>
__device__ __forceinline__ float multi_warp_sum(float (&v)[N], int lane)
{
    static_assert(N >= 1 && N <= 32 && (N & (N - 1)) == 0, "a power of two up to 32");
    #pragma unroll
    for (int o = 16, cnt = N; o > 0; o >>= 1)
    {
        if (cnt > 1)
        {
            const int half = cnt / 2;
            const bool upper = (lane & o) != 0;
            #pragma unroll
            for (int i = 0; i < half; i++)
            {
                const float send = upper ? v[i] : v[i + half];
                const float keep = upper ? v[i + half] : v[i];
                v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
            }
            cnt = half;
        }
        else
        {
            v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
        }
    }
    return v[0];
}

__host__ __device__ constexpr int pow2_at_least(int x) { return x <= 1 ? 1 : x <= 2 ? 2 : x <= 4 ? 4 : x <= 8 ? 8 : x <= 16 ? 16 : 32; }
__host__ __device__ constexpr int log2_of(int x) { return x <= 1 ? 0 : 1 + log2_of(x / 2); }
// Warps a block and output rows a warp (measured on an RTX 5090 over k = 2048-6144).
__host__ __device__ constexpr int gemv_sx_warps(int R, int split, bool glu) { return !glu && R >= 4 && split > 1 ? 16 : 8; }
__host__ __device__ constexpr int gemv_sx_rw(int R, int split, bool glu) { return split > 1 && R >= 2 && R <= 3 && !glu ? 4 : 2; }
// Blocks an SM. Every block stages all of x, so past a few KB of it more blocks than an SM
// runs at once read x again for a few outputs each (at 5 rows by 4,096, five times the
// bytes of the weights): fewer blocks loop over the outputs instead.
static int gemv_sx_blocks_per_sm(size_t smem) { return smem <= 8 * 1024 ? 4 : smem <= 48 * 1024 ? 2 : 1; }
constexpr int kGemvSxSmem = 96 * 1024;   // x of R rows, R·k f32s; past it gemv_kernel runs
int gGemvSharedX = -1;   // -1: AMQE_GEMV_SHARED_X decides (0 turns it off); amqe_set_shared_x sets it

template <typename WT, int R, int SPLIT, bool RMS, bool GLU>
__global__ void __launch_bounds__(gemv_sx_warps(R, SPLIT, GLU) * 32) gemv_sx_kernel(GemvArgs a)
{
    static_assert(WTraits<WT>::fp4, "4-bit weights");
    constexpr int WARPS = gemv_sx_warps(R, SPLIT, GLU);
    constexpr int RW = gemv_sx_rw(R, SPLIT, GLU);
    constexpr int GROUP = WARPS / SPLIT * RW;
    constexpr int S = GLU ? 2 : 1;
    constexpr int RP = pow2_at_least(R);
    constexpr int NV = RW * S * RP;          // the partial sums a warp reduces: (s, q, r) at (s·RW + q)·RP + r
    static_assert(NV <= 32, "at most a value a lane");
    constexpr int LOGN = log2_of(NV);
    constexpr int E = 32;                    // elements a lane takes a step (16 bytes)
    constexpr int STEP = 32 * E * SPLIT;
    constexpr int BLOCK = WTraits<WT>::block;
    extern __shared__ float4 xs4[];          // [R][k / 4], each row's float4s swizzled
    __shared__ float part[SPLIT > 1 ? WARPS : 1][NV];
    __shared__ float partSs[SPLIT > 1 ? WARPS : 1][RP];
    const unsigned char* Wb = static_cast<const unsigned char*>(a.w);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int sub = warp % SPLIT, slot = warp / SPLIT;
    const int k = a.k, k4 = k >> 2;
    const int groups = (a.n + GROUP - 1) / GROUP;
    pdl_trigger();
    if (a.prefetch)
    {
        // The weights are never written: pull this block's first rows into L2
        // while the kernel before is still finishing.
        const long long rowBytes = WTraits<WT>::rowBytes(k);
        const int jb0 = blockIdx.x * GROUP + slot * RW;
        for (int q = 0; q < RW; q++)
        {
            const int j = jb0 + q;
            if (j >= a.n) break;
            for (int s0 = 0; s0 < S; s0++)
            {
                const char* row = static_cast<const char*>(a.w) + (long long)(s0 == 0 ? j : a.n + j) * rowBytes;
                for (long long off = (long long)(sub * 32 + lane) * 128; off < rowBytes; off += 128LL * 32 * SPLIT)
                    AMQL_PREFETCH_L2(row + off);
            }
        }
    }
    long long rowBase[RW][S];
    bool live[RW];
    uint4 pk[RW][S];
    unsigned int sb[RW][S];   // the run's block-scale bytes: two (NVFP4, 16 elements each) or one (MXFP4)
    auto rowsAt = [&](int jb)
    {
        #pragma unroll
        for (int q = 0; q < RW; q++)
        {
            live[q] = jb + q < a.n;
            #pragma unroll
            for (int s = 0; s < S; s++) rowBase[q][s] = (long long)(s == 0 ? jb + q : a.n + jb + q) * k;
        }
    };
    auto fetch = [&](int c, uint4 (&p)[RW][S], unsigned int (&b)[RW][S])
    {
        #pragma unroll
        for (int q = 0; q < RW; q++)
            #pragma unroll
            for (int s = 0; s < S; s++)
            {
                if (live[q] && c < k)
                {
                    const long long idx = rowBase[q][s] + c;
                    p[q][s] = __ldg(reinterpret_cast<const uint4*>(Wb + (idx >> 1)));
                    if (BLOCK == 16) b[q][s] = (unsigned int)__ldg(a.wScales + (idx >> 4)) | ((unsigned int)__ldg(a.wScales + (idx >> 4) + 1) << 8);
                    else b[q][s] = __ldg(a.wScales + (idx >> 5));
                }
                else
                {
                    p[q][s] = make_uint4(0, 0, 0, 0);
                    b[q][s] = 0;
                }
            }
    };
    const int cFirst = (sub * 32 + lane) * E;
    if (blockIdx.x < groups)
    {
        rowsAt(blockIdx.x * GROUP + slot * RW);
        fetch(cFirst, pk, sb);
    }
    pdl_wait();
    // x into shared memory: float4 u of a row at u ^ ((u >> 3) & 7), so the
    // lanes of a warp (eight float4s apart) read eight distinct bank quads.
    for (int i = threadIdx.x; i < R * k4; i += blockDim.x)
    {
        const int r = i / k4, u = i - r * k4;
        xs4[r * k4 + (u ^ ((u >> 3) & 7))] = *reinterpret_cast<const float4*>(a.x + (long long)r * a.ldx + 4 * u);
    }
    __syncthreads();
    const float* gw = a.normW;
    const float off = a.normOff;
    for (int grp = blockIdx.x; grp < groups; grp += gridDim.x)
    {
        const int jb = grp * GROUP + slot * RW;
        if (grp != blockIdx.x)
        {
            rowsAt(jb);
            fetch(cFirst, pk, sb);
        }
        float acc[RW][S][R];
        float ssq[R];
        #pragma unroll
        for (int r = 0; r < R; r++) ssq[r] = 0.f;
        #pragma unroll
        for (int q = 0; q < RW; q++)
            #pragma unroll
            for (int s = 0; s < S; s++)
                #pragma unroll
                for (int r = 0; r < R; r++) acc[q][s][r] = 0.f;
        for (int c0 = cFirst; c0 < k; c0 += STEP)
        {
            uint4 nk[RW][S];
            unsigned int nb[RW][S];
            fetch(c0 + STEP, nk, nb);
            #pragma unroll
            for (int g = 0; g < E / 8; g++)
            {
                const int c = c0 + 8 * g;
                float4 g0 = make_float4(1.f, 1.f, 1.f, 1.f), g1 = g0;
                if (RMS)
                {
                    g0 = *reinterpret_cast<const float4*>(gw + c);
                    g1 = *reinterpret_cast<const float4*>(gw + c + 4);
                    g0.x += off; g0.y += off; g0.z += off; g0.w += off;
                    g1.x += off; g1.y += off; g1.z += off; g1.w += off;
                }
                const int u0 = c >> 2, u1 = u0 + 1;
                float4 xr0[R], xr1[R];
                #pragma unroll
                for (int r = 0; r < R; r++)
                {
                    float4 x0 = xs4[r * k4 + (u0 ^ ((u0 >> 3) & 7))];
                    float4 x1 = xs4[r * k4 + (u1 ^ ((u1 >> 3) & 7))];
                    if (RMS)
                    {
                        float t = ssq[r];
                        t = fmaf(x0.x, x0.x, t); t = fmaf(x0.y, x0.y, t); t = fmaf(x0.z, x0.z, t); t = fmaf(x0.w, x0.w, t);
                        t = fmaf(x1.x, x1.x, t); t = fmaf(x1.y, x1.y, t); t = fmaf(x1.z, x1.z, t); t = fmaf(x1.w, x1.w, t);
                        ssq[r] = t;
                        x0.x *= g0.x; x0.y *= g0.y; x0.z *= g0.z; x0.w *= g0.w;
                        x1.x *= g1.x; x1.y *= g1.y; x1.z *= g1.z; x1.w *= g1.w;
                    }
                    xr0[r] = x0; xr1[r] = x1;
                }
                #pragma unroll
                for (int q = 0; q < RW; q++)
                    #pragma unroll
                    for (int s = 0; s < S; s++)
                    {
                        const unsigned int word = g == 0 ? pk[q][s].x : g == 1 ? pk[q][s].y : g == 2 ? pk[q][s].z : pk[q][s].w;
                        float wv[8];
                        decode8_e2m1(word, wv);
                        const unsigned char sbyte = BLOCK == 16 ? (unsigned char)(sb[q][s] >> (g < 2 ? 0 : 8)) : (unsigned char)sb[q][s];
                        const float gsc = live[q] ? (BLOCK == 16 ? e4m3_value(sbyte) : e8m0_value(sbyte)) : 0.f;
                        #pragma unroll
                        for (int r = 0; r < R; r++)
                        {
                            const float4 x0 = xr0[r], x1 = xr1[r];
                            float t = wv[0] * x0.x;
                            t = fmaf(wv[1], x0.y, t);
                            t = fmaf(wv[2], x0.z, t); t = fmaf(wv[3], x0.w, t);
                            t = fmaf(wv[4], x1.x, t); t = fmaf(wv[5], x1.y, t);
                            t = fmaf(wv[6], x1.z, t); t = fmaf(wv[7], x1.w, t);
                            acc[q][s][r] = fmaf(gsc, t, acc[q][s][r]);
                        }
                    }
            }
            #pragma unroll
            for (int q = 0; q < RW; q++)
                #pragma unroll
                for (int s = 0; s < S; s++) { pk[q][s] = nk[q][s]; sb[q][s] = nb[q][s]; }
        }
        float v[NV];
        #pragma unroll
        for (int s = 0; s < S; s++)
            #pragma unroll
            for (int q = 0; q < RW; q++)
                #pragma unroll
                for (int r = 0; r < RP; r++) v[(s * RW + q) * RP + r] = r < R ? acc[q][s][r] : 0.f;
        float mine = multi_warp_sum<NV>(v, lane);
        const int idx = lane >> (5 - LOGN);
        const bool holder = (lane & ((32 >> LOGN) - 1)) == 0;
        if (RMS)
            #pragma unroll
            for (int r = 0; r < R; r++) ssq[r] = warp_sum(ssq[r]);
        if (SPLIT > 1)
        {
            if (holder) part[warp][idx] = mine;
            if (RMS && lane == 0)
                #pragma unroll
                for (int r = 0; r < R; r++) partSs[warp][r] = ssq[r];
            __syncthreads();
            if (sub == 0)
            {
                #pragma unroll
                for (int t = 1; t < SPLIT; t++)
                {
                    mine += part[warp + t][idx];
                    if (RMS)
                        #pragma unroll
                        for (int r = 0; r < R; r++) ssq[r] += partSs[warp + t][r];
                }
            }
            __syncthreads();
        }
        // A gated output's up sum is NV / 2 values on: 16 lanes on.
        const float up = GLU ? __shfl_down_sync(0xffffffffu, mine, 16) : 0.f;
        if (sub == 0 && holder && idx < RW * RP)
        {
            const int q = idx / RP, r = idx % RP;
            const int j = jb + q;
            if (r < R && j < a.n)
            {
                float inv = 1.f;
                if (RMS)
                {
                    float sr = 0.f;
                    #pragma unroll
                    for (int rr = 0; rr < R; rr++) if (rr == r) sr = ssq[rr];
                    inv = rsqrtf(sr / k + a.normEps);
                }
                float g = mine * inv, u = up * inv;
                if (a.rowScale) { g *= a.rowScale[j]; if (GLU) u *= a.rowScale[a.n + j]; }
                float val;
                if (GLU)
                {
                    if (a.bias) { g += a.bias[j]; u += a.bias[a.n + j]; }
                    val = activate(g, a.act) * u;
                }
                else
                {
                    val = g;
                    if (a.bias) val += a.bias[j];
                    val = activate(val, a.act);
                }
                if (a.residual) val = a.residual[(long long)r * a.ldr + j] + a.resScale * val;
                a.y[(long long)r * a.ldy + j] = val;
            }
        }
    }
}

template <typename WT, int R, int SPLIT, bool RMS, bool GLU>
static void launch_gemv_sx_kernel(Engine* e, const GemvArgs& a, size_t smem)
{
    auto kernel = gemv_sx_kernel<WT, R, SPLIT, RMS, GLU>;
    static bool sized = false;
    if (!sized)
    {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kGemvSxSmem);
        sized = true;
    }
    constexpr int warps = gemv_sx_warps(R, SPLIT, GLU);
    constexpr int group = warps / SPLIT * gemv_sx_rw(R, SPLIT, GLU);
    const long long groups = ((long long)a.n + group - 1) / group;
    const long long cap = (long long)sm_count() * gemv_sx_blocks_per_sm(smem);
    launch(kernel, (int)(groups < cap ? groups : cap), warps * 32, smem, e->stream, a);
}

template <typename WT, int SPLIT, bool RMS, bool GLU>
static void launch_gemv_sx_rows(Engine* e, const GemvArgs& a, int rows, size_t smem)
{
    switch (rows)
    {
        case 1: launch_gemv_sx_kernel<WT, 1, SPLIT, RMS, GLU>(e, a, smem); break;
        case 2: launch_gemv_sx_kernel<WT, 2, SPLIT, RMS, GLU>(e, a, smem); break;
        case 3: launch_gemv_sx_kernel<WT, 3, SPLIT, RMS, GLU>(e, a, smem); break;
        case 4: launch_gemv_sx_kernel<WT, 4, SPLIT, RMS, GLU>(e, a, smem); break;
        case 5: launch_gemv_sx_kernel<WT, 5, SPLIT, RMS, GLU>(e, a, smem); break;
        case 6: launch_gemv_sx_kernel<WT, 6, SPLIT, RMS, GLU>(e, a, smem); break;
        case 7: launch_gemv_sx_kernel<WT, 7, SPLIT, RMS, GLU>(e, a, smem); break;
        default: launch_gemv_sx_kernel<WT, 8, SPLIT, RMS, GLU>(e, a, smem); break;
    }
}

/// The shared-x 4-bit GEMV when it takes this product (NVFP4 weights; split 1, 2
/// or 4; an RMS norm without a bias or none; x of the rows within the shared
/// memory it may have): true when launched.
template <typename WT>
static bool launch_gemv_sx(Engine* e, const GemvArgs& a, int rows, int split, bool rmsNorm)
{
    if constexpr (!std::is_same<WT, Fp4Nv>::value) return false;
    else
    {
        if (gGemvSharedX < 0) { const char* v = getenv("AMQE_GEMV_SHARED_X"); gGemvSharedX = v && v[0] == '0' ? 0 : 1; }
        if (gGemvSharedX != 1 || rows < 1 || rows > 8) return false;
        if (a.normW && !rmsNorm) return false;
        if ((a.k & 31) != 0 || (a.ldx & 3) != 0 || (reinterpret_cast<uintptr_t>(a.x) & 15) != 0) return false;
        const size_t smem = (size_t)rows * a.k * sizeof(float);
        if (smem > (size_t)kGemvSxSmem)
        {
            // Too wide for every row at once: four rows, then the rest. A row's sums do not
            // depend on the rows beside it, and the second launch finds the weights in L2.
            if (rows <= 4 || (size_t)4 * a.k * sizeof(float) > (size_t)kGemvSxSmem) return false;
            GemvArgs rest = a;
            rest.x += 4LL * a.ldx;
            rest.y += 4LL * a.ldy;
            if (a.residual) rest.residual += 4LL * a.ldr;
            return launch_gemv_sx<WT>(e, a, 4, split, rmsNorm) && launch_gemv_sx<WT>(e, rest, rows - 4, split, rmsNorm);
        }
        const bool glu = a.glu != 0;
#define GEMV_SX(SP) \
        if (rmsNorm) { if (glu) launch_gemv_sx_rows<WT, SP, true, true>(e, a, rows, smem); else launch_gemv_sx_rows<WT, SP, true, false>(e, a, rows, smem); } \
        else { if (glu) launch_gemv_sx_rows<WT, SP, false, true>(e, a, rows, smem); else launch_gemv_sx_rows<WT, SP, false, false>(e, a, rows, smem); }
        switch (split)
        {
            case 1: GEMV_SX(1) break;
            case 2: GEMV_SX(2) break;
            case 4: GEMV_SX(4) break;
            default: return false;
        }
#undef GEMV_SX
        return true;
    }
}

// Output rows per warp for 3+ activation rows: 2, or 4 from 6 rows (measured on
// Qwen3.5 0.8B, RTX 5090); AMQE_GEMV_RW=1, 2 or 4 fixes it. Each output keeps
// its own accumulation order, so the values do not depend on it.
static int gemv_rw(int rows)
{
    static int rw = -1;
    if (rw < 0) { const char* v = getenv("AMQE_GEMV_RW"); rw = v ? atoi(v) : 0; if (rw != 1 && rw != 2 && rw != 4) rw = 0; }
    return rw ? rw : (rows >= 6 ? 4 : 2);
}

template <typename WT>
static int launch_gemv(Engine* e, const GemvArgs& a, int rows)
{
    if (rows < 1 || rows > 8) return -100;
    if (gSms == 0)
    {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&gSms, cudaDevAttrMultiProcessorCount, dev);
        if (gSms <= 0) gSms = 64;
    }
    static int perSm = -1;
    if (perSm < 0)
    {
        const char* env = getenv("AMQE_NORM_BLOCKS_PER_SM");
        perSm = env ? atoi(env) : 4;
        if (perSm <= 0) perSm = 4;
    }
    // Warps per output row. One or two activation rows (decode) are pure
    // weight streaming: four warps a row keeps the most loads in flight, and
    // eight when the matrix is so narrow (n = 1024) that four leave the SMs
    // under ~24 warps each — within 2% of the best of 1/2/4/8 on every
    // Qwen3.5 0.8B and 4B projection (RTX 5090). From three rows the FMAs per
    // weight grow and fewer warps a row win: about 32 warps per SM.
    // AMQE_GEMV_SPLIT=1, 2, 4 or 8 fixes it.
    // Row-invariant (speculative decoding verifies drafts as extra rows and
    // needs each row's logits exactly as one-row decode gives them): the
    // one-row rule for every row count, since the split sets the order each
    // output is summed in. RW and the grid do not.
    // 4-bit weights: a row of k = 2560 is only 1,280 bytes, so the fixed cost
    // of a row (the warps' reduction, the epilogue) weighs four times as much,
    // and rows under 4096 take one warp each (four from 4096). Measured on
    // Qwen 3.5 4B, RTX 5090: a GDN in-projection or the head gains most, and a
    // verify of several rows (speculative decoding, which must keep the
    // one-row split) runs a fifth faster than at four warps a row.
    constexpr bool fp4w = WTraits<WT>::fp4;
    int split;
    if (fp4w && (rows <= 2 || e->rowInvariant)) split = a.k >= 4096 ? 4 : 1;
    else if (rows <= 2 || e->rowInvariant) split = (long long)a.n * 4 / 2 < (long long)gSms * 24 ? 8 : 4;
    else split = a.n >= gSms * 32 ? 1 : (a.n >= gSms * 12 ? 2 : 4);
    static int splitEnv = -1;
    if (splitEnv < 0) { const char* v = getenv("AMQE_GEMV_SPLIT"); splitEnv = v ? atoi(v) : 0; }
    if (splitEnv == 1 || splitEnv == 2 || splitEnv == 4 || splitEnv == 8) split = splitEnv;
    constexpr int stepCols = 32 * (WTraits<WT>::fp4 ? 32 : 8);   // columns one warp covers a step
    while (split > 1 && a.k < stepCols * split) split /= 2;
    static int rwDecode = -1;   // AMQE_GEMV_RW_DECODE=2|4: output rows per warp at one or two rows
    if (rwDecode < 0) { const char* v = getenv("AMQE_GEMV_RW_DECODE"); rwDecode = v ? atoi(v) : 0; }
    // Output rows per warp do not change any output's sum: 4 for 4-bit rows under 4096 wide.
    int rwDefault = fp4w && a.k < 4096 ? 4 : 2;
    // A gated matrix so narrow that four rows a warp leave half the SMs idle: two.
    if (rwDefault == 4 && a.glu && a.n < 32 * gSms) rwDefault = 2;
    int rw = rows <= 2 ? (rwDecode == 2 || rwDecode == 4 || rwDecode == 8 ? rwDecode : rwDefault)
                       : (fp4w && !getenv("AMQE_GEMV_RW") ? 4 : gemv_rw(rows));
    int perGroup = (8 / split) * rw;
    long long groups = ((long long)a.n + perGroup - 1) / perGroup;
    // An RMS norm (no bias) is applied inside the dot loop; any other norm is
    // staged in shared memory by every block first, which re-reads x per
    // block, so a wide matrix then runs on a bounded grid and its blocks loop
    // over rows instead. The RMS path is bounded too, more loosely, so the
    // head's ~60k row groups do not each re-read x and the norm weights.
    bool rmsNorm = a.normW && a.normKind == 0 && !a.normBias;
    if (launch_gemv_sx<WT>(e, a, rows, split, rmsNorm)) return ok(cudaGetLastError());
    bool staged = a.normW && !rmsNorm;
    long long cap = staged ? (long long)gSms * perSm : (rmsNorm ? (long long)gSms * 8 : groups);
    int blocks = (int)(groups < cap ? groups : cap);
    size_t smem = staged ? (size_t)rows * a.k * sizeof(float) : 0;
    if (smem > 48 * 1024) return -101;
    if (rmsNorm) launch_gemv_kernel<WT, true>(e, a, rows, split, rw, blocks, smem);
    else launch_gemv_kernel<WT, false>(e, a, rows, split, rw, blocks, smem);
    return ok(cudaGetLastError());
}

// ── batched rows: widen + SGEMM, then the same epilogue ───────────────────

__global__ void widen_bf16_kernel(const __nv_bfloat16* src, float* dst, long long count)
{
    pdl_enter();
    long long i = (blockIdx.x * (long long)blockDim.x + threadIdx.x) * 8;
    if (i + 8 <= count)
    {
        float v[8];
        load8(src, i, v);
        float4* d = reinterpret_cast<float4*>(dst + i);
        d[0] = make_float4(v[0], v[1], v[2], v[3]);
        d[1] = make_float4(v[4], v[5], v[6], v[7]);
    }
    else
    {
        for (; i < count; i++) dst[i] = __bfloat162float(src[i]);
    }
}

// dst[r, c] = bf16(x[r, c]) — round to nearest even, packed [rows × k].
__global__ void to_bf16_kernel(const float* x, int ldx, int rows, int k, __nv_bfloat16* dst)
{
    pdl_enter();
    long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    int k2 = k / 2;
    if (idx >= (long long)rows * k2) return;
    int r = (int)(idx / k2), c = (int)(idx % k2) * 2;
    float2 v = *reinterpret_cast<const float2*>(x + (long long)r * ldx + c);
    *reinterpret_cast<__nv_bfloat162*>(dst + (long long)r * k + c) = __floats2bfloat162_rn(v.x, v.y);
}

// out[r, j] = epilogue(raw[r, j]) — raw is the GEMM's [rows, n or 2n] output.
__global__ void epilogue_kernel(const float* raw, int ldraw, int rows, int n,
    float* y, int ldy, const float* bias, const float* residual, int ldr, float resScale, int act, int glu,
    const float* rowScale)
{
    pdl_enter();
    long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (idx >= (long long)rows * n) return;
    int r = (int)(idx / n), j = (int)(idx % n);
    float v;
    if (glu)
    {
        float g = raw[(long long)r * ldraw + j], u = raw[(long long)r * ldraw + n + j];
        if (rowScale) { g *= rowScale[j]; u *= rowScale[n + j]; }
        if (bias) { g += bias[j]; u += bias[n + j]; }
        v = activate(g, act) * u;
    }
    else
    {
        v = raw[(long long)r * ldraw + j];
        if (rowScale) v *= rowScale[j];
        if (bias) v += bias[j];
        v = activate(v, act);
    }
    if (residual) v = residual[(long long)r * ldr + j] + resScale * v;
    y[(long long)r * ldy + j] = v;
}

// A 4-bit or MXFP8 weight decoded, eight elements a thread: to BF16 (exact) without
// the row scale, for the tensor-core GEMM whose epilogue applies it, or to
// f32 with it, as the managed path decodes (element × block scale × tensor scale).
template <typename F, typename OUT>
__global__ void dequant_fp4_kernel(const F* w, const unsigned char* scales, const float* rowScale,
    int k, long long count, OUT* out)
{
    pdl_enter();
    long long i = (blockIdx.x * (long long)blockDim.x + threadIdx.x) * 8;
    if (i >= count) return;
    float v[8];
    loadw(w, scales, i, v);
    float rs = rowScale ? rowScale[i / k] : 1.f;
    #pragma unroll
    for (int t = 0; t < 8; t++)
    {
        if constexpr (sizeof(OUT) == 2) out[i + t] = __float2bfloat16_rn(v[t]);
        else out[i + t] = v[t] * rs;
    }
}

static int linear_fp4_gemm(Engine* e, const void* w, int wType, const unsigned char* wScales, const float* rowScale,
    int n, int k, const float* x, int ldx, int rows, float* y, int ldy,
    const float* bias, const float* residual, int ldr, float resScale, int act, int glu, float* raw);

static int linear_i8_gemm(Engine* e, const void* w, const float* rowScale,
    int n, int k, const float* x, int ldx, int rows, float* y, int ldy,
    const float* bias, const float* residual, int ldr, float resScale, int act, int glu, float* raw);

/// y = epilogue(x · Wᵀ). wType 0 = BF16, 1 = f32, 2 = NVFP4, 3 = MXFP4, 4 = MXFP8 (the
/// 4-bit layout above: wScales the block scales, rowScale each output row's
/// tensor scale or null), 5 = int8 rows (no block scales; rowScale each output
/// row's scale, required). `raw` is scratch for the batched path,
/// [rows × (glu ? 2n : n)] floats.
AMQE_EXPORT int amqe_linear(Engine* e, const void* w, int wType, int n, int k,
    const float* x, int ldx, int rows, float* y, int ldy,
    const float* bias, const float* residual, int ldr, float resScale, int act, int glu, float* raw,
    const float* normW, float normOff, const float* normBias, float normEps, int normKind,
    const unsigned char* wScales, const float* rowScale)
{ AMQL_BIND_DEVICE();
    if (rows <= 0) return 0;
    if (wType >= 2 && wType <= 4 && (k % 32 != 0 || wScales == nullptr)) return -100;
    if (wType == 5 && (k % 16 != 0 || rowScale == nullptr)) return -100;
    if (wType > 5) return -100;
    static int prefetch = -1;
    if (prefetch < 0) { const char* v = getenv("AMQE_GEMV_PREFETCH"); prefetch = v ? atoi(v) : 1; }
    GemvArgs a{ w, n, k, x, ldx, y, ldy, bias, residual, ldr, resScale, act, glu,
                normW, normOff, normBias, normEps, normKind, prefetch, wScales, rowScale };
    // AMQE_GEMM_FROM=N: N rows or more go to cuBLAS instead of the GEMV (default 9).
    static int gemmFrom = -1;
    if (gemmFrom < 0) { const char* v = getenv("AMQE_GEMM_FROM"); gemmFrom = v ? atoi(v) : 9; if (gemmFrom < 2) gemmFrom = 9; }
    if (normW && rows >= gemmFrom) return -101;
    if (rows < gemmFrom)
    {
        switch (wType)
        {
            case 0: return launch_gemv<__nv_bfloat16>(e, a, rows);
            case 1: return launch_gemv<float>(e, a, rows);
            case 2: return launch_gemv<Fp4Nv>(e, a, rows);
            case 3: return launch_gemv<Fp4Mx>(e, a, rows);
            case 4: return launch_gemv<Fp8Mx>(e, a, rows);
            case 5: return launch_gemv<I8Row>(e, a, rows);
            default: return -100;
        }
    }
    if (wType == 5)
        return linear_i8_gemm(e, w, rowScale, n, k, x, ldx, rows, y, ldy, bias, residual, ldr, resScale, act, glu, raw);
    if (wType >= 2)
        return linear_fp4_gemm(e, w, wType, wScales, rowScale, n, k, x, ldx, rows, y, ldy, bias, residual, ldr, resScale, act, glu, raw);
    if (rowScale) return -100;

    int outRows = glu ? 2 * n : n;
    bool direct = !glu && act == ACT_NONE && bias == nullptr &&
                  ((residual == nullptr) || (residual == y && ldr == ldy && resScale == 1.f));
    const float alpha = 1.f;
    if (wType == 0 && !e->prefillF32 && (k % 8) == 0 && (ldx % 2) == 0)
    {
        // BF16 tensor cores: activations rounded to BF16, the weights as
        // stored, products accumulated in f32.
        size_t need = (size_t)rows * k;
        if (need > e->xbElems)
        {
            if (e->xb) cudaFree(e->xb);
            e->xb = nullptr;
            e->xbElems = 0;
            dense_cache_yield(need * sizeof(__nv_bfloat16));
            if (cudaMalloc(&e->xb, need * sizeof(__nv_bfloat16)) != cudaSuccess) return -2;
            e->xbElems = need;
        }
        long long pairs = (long long)rows * (k / 2);
        launch(to_bf16_kernel, (unsigned)((pairs + 255) / 256), 256, 0, e->stream, x, ldx, rows, k, e->xb);
        const float beta = (direct && residual) ? 1.f : 0.f;
        float* c = direct ? y : raw;
        int ldc = direct ? ldy : outRows;
        int m = direct ? n : outRows;
        auto st = cublasGemmEx(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, m, rows, k,
            &alpha, w, CUDA_R_16BF, k, e->xb, CUDA_R_16BF, k, &beta, c, CUDA_R_32F, ldc,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
        if (direct) return ok(cudaGetLastError());
        long long total = (long long)rows * n;
        launch(epilogue_kernel, (unsigned)((total + 255) / 256), 256, 0, e->stream,
            raw, outRows, rows, n, y, ldy, bias, residual, ldr, resScale, act, glu, (const float*)nullptr);
        return ok(cudaGetLastError());
    }
    const float* wf = static_cast<const float*>(w);
    if (wType == 0)
    {
        size_t need = (size_t)outRows * k;
        if (need > e->widenElems)
        {
            if (e->widen) cudaFree(e->widen);
            e->widen = nullptr;
            e->widenElems = 0;
            dense_cache_yield(need * sizeof(float));
            if (cudaMalloc(&e->widen, need * sizeof(float)) != cudaSuccess) return -2;
            e->widenElems = need;
        }
        long long count = (long long)need;
        int threads = 256;
        long long blocks = (count / 8 + threads) / threads + 1;
        launch(widen_bf16_kernel, (unsigned)blocks, threads, 0, e->stream, static_cast<const __nv_bfloat16*>(w), e->widen, count);
        wf = e->widen;
    }

    // Fast path: plain residual add straight out of the GEMM (beta = 1).
    if (direct)
    {
        const float beta = residual ? 1.f : 0.f;
        auto st = cublasSgemm(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k,
            &alpha, wf, k, x, ldx, &beta, y, ldy);
        return st == CUBLAS_STATUS_SUCCESS ? ok(cudaGetLastError()) : -(1000 + (int)st);
    }
    const float beta0 = 0.f;
    auto st = cublasSgemm(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, outRows, rows, k,
        &alpha, wf, k, x, ldx, &beta0, raw, outRows);
    if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
    long long total = (long long)rows * n;
    launch(epilogue_kernel, (unsigned)((total + 255) / 256), 256, 0, e->stream,
        raw, outRows, rows, n, y, ldy, bias, residual, ldr, resScale, act, glu, (const float*)nullptr);
    return ok(cudaGetLastError());
}

// ── decoded dense weights, kept across chunks ─────────────────────────────
//
// A dense 4-bit projection decodes to a BF16 copy for the tensor-core GEMM.
// The copy is exact and the weights never change, so it is kept: a long prompt
// decodes each dense matrix once, not once a chunk. The cache has a byte budget
// (AMQE_DENSE_CACHE_MB, default 4096; 0 disables), no more than --gpu-memory leaves
// beside what the process holds (amqe_dense_cache_cap, amqe_process_cap), and keeps a reserve (an eighth of the
// device up to 2560 MB) both of the device's free memory and, under WDDM, of the
// OS's budget for the process (amql_wddm_memory). It fills once and then holds:
// a copy that does not fit decodes into scratch, and none is evicted to admit
// another (dense_cache_room says why). The
// reserve holds after the copy is made too: every later allocation of the
// engine (a growing KV cache, a chunk's scratch) first takes back what it needs
// from the cache (dense_cache_yield), so the cache only ever uses memory nothing
// else wants. A matrix over the budget, or an allocation that fails, decodes
// into scratch as before.

struct DenseCache
{
    struct Entry { const void* w; __nv_bfloat16* bf16; size_t bytes; };
    std::unordered_map<const void*, Entry> byWeight;
    std::vector<const void*> order;
    size_t total = 0, budget = 0;
};
static std::mutex gDenseMutex;
static std::unordered_map<Engine*, DenseCache*> gDense;
static std::atomic<size_t> gDenseHeld{0};                  // bytes in every engine's cache

// Device bytes left free while the cache holds anything: an eighth of the device, at most
// 2560 MB (0.5 GB of a 4 GB card, 1 GB of 8, 2.5 GB from 20 GB up), or AMQE_DENSE_RESERVE_MB
// (0 on a device nothing else draws on).
static size_t dense_reserve()
{
    static long long bytes = -1;
    if (bytes < 0)
    {
        const char* v = getenv("AMQE_DENSE_RESERVE_MB");
        if (v && atoll(v) >= 0) bytes = atoll(v) << 20;
        else
        {
            size_t freeB = 0, totalB = 0;
            if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess) { cudaGetLastError(); totalB = 0; }
            const long long cap = 2560LL << 20;
            bytes = totalB > 0 && (long long)(totalB / 8) < cap ? (long long)(totalB / 8) : cap;
        }
    }
    return (size_t)bytes;
}

static void dense_cache_evict(DenseCache* c, size_t pick)
{
    const void* key = c->order[pick];
    auto it = c->byWeight.find(key);
    cudaFree(it->second.bf16);
    c->total -= it->second.bytes;
    gDenseHeld -= it->second.bytes;
    c->byWeight.erase(it);
    c->order[pick] = c->order.back();
    c->order.pop_back();
}

static DenseCache* dense_cache(Engine* e)
{
    static const long long budgetMb = [] {
        const char* v = getenv("AMQE_DENSE_CACHE_MB");
        return v ? atoll(v) : 4096LL;
    }();
    if (budgetMb <= 0) return nullptr;
    std::lock_guard<std::mutex> lock(gDenseMutex);
    auto it = gDense.find(e);
    if (it != gDense.end()) return it->second;
    auto* c = new DenseCache();
    c->budget = (size_t)budgetMb << 20;
    if (e->denseCap < c->budget) c->budget = e->denseCap;
    gDense[e] = c;
    return c;
}

// Whether the device can take `need` more bytes and keep its reserve: in its free memory and,
// under WDDM, in the OS's budget for this process. Past that budget the OS pages the process's
// allocations to system memory, and its free memory does not show where the budget lies when
// other programs hold video memory.
static bool dense_device_room(size_t need)
{
    size_t freeB = 0, totalB = 0;
    cudaMemGetInfo(&freeB, &totalB);
    if (freeB < dense_reserve() + need) return false;
    size_t usage = 0, budget = 0;
    if (amql_wddm_memory(&usage, &budget) && usage + dense_reserve() + need > budget) return false;
    return process_cap_room(need, true);
}

// --gpu-memory as the most device memory the process may hold (DeviceBudget.cs), and the working
// reserve the dense cache leaves beside it for what grows while the model runs. 0: no cap.
static std::atomic<long long> gProcessCap{0}, gProcessReserve{0};

AMQE_EXPORT int amqe_process_cap(long long cap, long long reserve)
{
    gProcessCap = cap > 0 ? cap : 0;
    gProcessReserve = reserve > 0 ? reserve : 0;
    return 0;
}

// What the process holds on the current device and the OS's budget for it, as the OS counts them
// (amql_wddm_memory). 1 where the OS does not count per process (off Windows, under TCC): the
// managed side then estimates from the device's free memory.
AMQE_EXPORT int amqe_process_memory(size_t* usage, size_t* budget)
{ AMQL_BIND_DEVICE();
    *usage = 0; *budget = 0;
    return amql_wddm_memory(usage, budget) ? 0 : 1;
}

// Whether the process can take `need` more bytes and stay under its cap (keeping the working
// reserve too, for the dense cache). True without a cap, and where the OS does not count the
// process's memory: there the managed checks alone hold the cap.
static bool process_cap_room(size_t need, bool keepReserve)
{
    long long cap = gProcessCap.load();
    if (cap <= 0) return true;
    size_t usage = 0, budget = 0;
    if (!amql_wddm_memory(&usage, &budget)) return true;
    size_t keep = keepReserve ? (size_t)gProcessReserve.load() : 0;
    return usage + keep + need <= (size_t)cap;
}

// Whether the entry fits the budget with the device keeping its reserve. Nothing is evicted
// to make room: a prompt cycles through every layer, so a cache short of the whole set would
// free and allocate copies every chunk, and an allocation (slow under WDDM) plus a decode
// costs more than the decode into scratch alone. Copies that do not fit decode into scratch.
static bool dense_cache_room(DenseCache* c, size_t need)
{
    return c->total + need <= c->budget && dense_device_room(need);
}

// What --gpu-memory leaves for this engine's copies once its weights are placed. A cache
// over it gives back the difference at once.
AMQE_EXPORT int amqe_dense_cache_cap(Engine* e, long long bytes)
{ AMQL_BIND_DEVICE();
    e->denseCap = bytes < 0 ? 0 : (size_t)bytes;
    {
        std::lock_guard<std::mutex> lock(gDenseMutex);
        auto it = gDense.find(e);
        if (it == gDense.end()) return 0;
        DenseCache* c = it->second;
        if (e->denseCap < c->budget) c->budget = e->denseCap;
        if (c->total <= c->budget) return 0;
    }
    // Copies must go. Taken before the cache's mutex, which a capture under way may need before it can end.
    AmqlNoCapture quiet;
    std::lock_guard<std::mutex> lock(gDenseMutex);
    auto it = gDense.find(e);
    if (it == gDense.end()) return 0;
    DenseCache* c = it->second;
    if (c->total > c->budget) cudaDeviceSynchronize();   // a queued kernel may still read a copy
    while (c->total > c->budget && !c->order.empty())
        dense_cache_evict(c, (size_t)rand() % c->order.size());
    return 0;
}

// Before the engine allocates `need` bytes: cached copies go until the device would
// keep its reserve after it ((size_t)-1: all of them). Nothing to do, and no query of
// the device, while no cache holds anything.
static void dense_cache_yield(size_t need)
{
    if (gDenseHeld.load() == 0) return;
    {
        std::lock_guard<std::mutex> lock(gDenseMutex);
        bool any = false;
        for (auto& kv : gDense) any = any || !kv.second->order.empty();
        if (!any || (need != (size_t)-1 && dense_device_room(need))) return;   // nothing would go
    }
    // Copies must go. Taken before the cache's mutex, which a capture under way may need before it can end.
    AmqlNoCapture quiet;
    std::lock_guard<std::mutex> lock(gDenseMutex);
    bool waited = false;
    for (auto& kv : gDense)
    {
        DenseCache* c = kv.second;
        while (!c->order.empty() && (need == (size_t)-1 || !dense_device_room(need)))
        {
            // A queued kernel may still read the copy: let the device finish first.
            if (!waited) { cudaDeviceSynchronize(); waited = true; }
            dense_cache_evict(c, (size_t)rand() % c->order.size());
        }
    }
}

static void dense_cache_free(Engine* e)
{
    std::lock_guard<std::mutex> lock(gDenseMutex);
    auto it = gDense.find(e);
    if (it == gDense.end()) return;
    for (auto& kv : it->second->byWeight) cudaFree(kv.second.bf16);
    gDenseHeld -= it->second->total;
    delete it->second;
    gDense.erase(it);
}

// The host holds the serving engine between steps. An in-place FP4 update
// preserves the weight address used as the key of the decoded prompt cache.
AMQE_EXPORT int amqe_invalidate_dense_cache(Engine* e)
{ AMQL_BIND_DEVICE();
    cudaError_t rc = cudaStreamSynchronize(e->stream);
    if (rc != cudaSuccess) return ok(rc);
    dense_cache_free(e);
    return 0;
}

// Batched rows over a 4-bit weight: decoded whole into scratch (or its cached
// copy), then the BF16 path (exact BF16 weights, the row scale in the epilogue)
// or, with prefill at f32, the SGEMM path over the f32 decode. The decode is a
// read of the 4-bit weight and a write of its wide copy, small next to the GEMM
// over 512 rows — and paid once, not every chunk, when the cache holds it.
static int linear_fp4_gemm(Engine* e, const void* w, int wType, const unsigned char* wScales, const float* rowScale,
    int n, int k, const float* x, int ldx, int rows, float* y, int ldy,
    const float* bias, const float* residual, int ldr, float resScale, int act, int glu, float* raw)
{
    int outRows = glu ? 2 * n : n;
    long long count = (long long)outRows * k;
    unsigned blocks = (unsigned)((count / 8 + 255) / 256);
    const float alpha = 1.f, beta0 = 0.f;
    if (!e->prefillF32 && w4a4_dense_takes(e, wType, w, wScales, outRows, k, rows))
    {
        // NVFP4 activations on the FP4 tensor cores: the weight read as stored, no BF16 copy.
        const size_t need = (w4a4_dense_scratch(rows, k) + 1) / 2;
        if (need > e->xbElems)
        {
            if (e->xb) cudaFree(e->xb);
            e->xb = nullptr;
            e->xbElems = 0;
            dense_cache_yield(need * sizeof(__nv_bfloat16));
            if (cudaMalloc(&e->xb, need * sizeof(__nv_bfloat16)) != cudaSuccess) return -2;
            e->xbElems = need;
        }
        int rc = w4a4_dense(e, w, wScales, outRows, k, x, ldx, rows, raw, e->xb);
        if (rc) return rc;
        long long total = (long long)rows * n;
        launch(epilogue_kernel, (unsigned)((total + 255) / 256), 256, 0, e->stream,
            raw, outRows, rows, n, y, ldy, bias, residual, ldr, resScale, act, glu, rowScale);
        return ok(cudaGetLastError());
    }
    if (!e->prefillF32)
    {
        size_t need = (size_t)count;
        if (need * 2 > e->widenElems * 4)
        {
            if (e->widen) cudaFree(e->widen);
            e->widen = nullptr;
            e->widenElems = 0;
            dense_cache_yield(need * sizeof(float));
            if (cudaMalloc(&e->widen, need * sizeof(float)) != cudaSuccess) return -2;
            e->widenElems = need;
        }
        __nv_bfloat16* wb = reinterpret_cast<__nv_bfloat16*>(e->widen);
        bool decode = true;
        // Another engine can need memory between lookup and submission.
        // Keep its eviction barrier behind the GEMM that consumes this copy.
        std::unique_lock<std::mutex> pin(gDenseMutex, std::defer_lock);
        if (DenseCache* cache = dense_cache(e))
        {
            pin.lock();
            auto it = cache->byWeight.find(w);
            if (it != cache->byWeight.end())
            {
                wb = it->second.bf16;
                decode = false;
            }
            else if (need * 2 <= cache->budget && dense_cache_room(cache, need * 2))
            {
                __nv_bfloat16* buf = nullptr;
                if (cudaMalloc(&buf, need * 2) == cudaSuccess)
                {
                    cache->byWeight[w] = { w, buf, need * 2 };
                    cache->order.push_back(w);
                    cache->total += need * 2;
                    gDenseHeld += need * 2;
                    wb = buf;
                }
                else
                {
                    cudaGetLastError();
                }
            }
        }
        if (wb == reinterpret_cast<__nv_bfloat16*>(e->widen) && pin.owns_lock()) pin.unlock();
        if (decode)
        {
            if (wType == 2) launch(dequant_fp4_kernel<Fp4Nv, __nv_bfloat16>, blocks, 256, 0, e->stream, (const Fp4Nv*)w, wScales, (const float*)nullptr, k, count, wb);
            else if (wType == 4) launch(dequant_fp4_kernel<Fp8Mx, __nv_bfloat16>, blocks, 256, 0, e->stream, (const Fp8Mx*)w, wScales, (const float*)nullptr, k, count, wb);
            else launch(dequant_fp4_kernel<Fp4Mx, __nv_bfloat16>, blocks, 256, 0, e->stream, (const Fp4Mx*)w, wScales, (const float*)nullptr, k, count, wb);
        }
        size_t needX = (size_t)rows * k;
        if (needX > e->xbElems)
        {
            if (e->xb) cudaFree(e->xb);
            e->xb = nullptr;
            e->xbElems = 0;
            // No yield here: wb may be a cached copy this call is about to read.
            if (cudaMalloc(&e->xb, needX * sizeof(__nv_bfloat16)) != cudaSuccess) return -2;
            e->xbElems = needX;
        }
        long long pairs = (long long)rows * (k / 2);
        launch(to_bf16_kernel, (unsigned)((pairs + 255) / 256), 256, 0, e->stream, x, ldx, rows, k, e->xb);
        auto st = cublasGemmEx(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, outRows, rows, k,
            &alpha, wb, CUDA_R_16BF, k, e->xb, CUDA_R_16BF, k, &beta0, raw, CUDA_R_32F, outRows,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
        long long total = (long long)rows * n;
        launch(epilogue_kernel, (unsigned)((total + 255) / 256), 256, 0, e->stream,
            raw, outRows, rows, n, y, ldy, bias, residual, ldr, resScale, act, glu, rowScale);
        return ok(cudaGetLastError());
    }
    size_t need = (size_t)count;
    if (need > e->widenElems)
    {
        if (e->widen) cudaFree(e->widen);
        e->widen = nullptr;
        e->widenElems = 0;
        dense_cache_yield(need * sizeof(float));
        if (cudaMalloc(&e->widen, need * sizeof(float)) != cudaSuccess) return -2;
        e->widenElems = need;
    }
    if (wType == 2) launch(dequant_fp4_kernel<Fp4Nv, float>, blocks, 256, 0, e->stream, (const Fp4Nv*)w, wScales, rowScale, k, count, e->widen);
    else if (wType == 4) launch(dequant_fp4_kernel<Fp8Mx, float>, blocks, 256, 0, e->stream, (const Fp8Mx*)w, wScales, rowScale, k, count, e->widen);
    else launch(dequant_fp4_kernel<Fp4Mx, float>, blocks, 256, 0, e->stream, (const Fp4Mx*)w, wScales, rowScale, k, count, e->widen);
    auto st = cublasSgemm(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, outRows, rows, k,
        &alpha, e->widen, k, x, ldx, &beta0, raw, outRows);
    if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
    long long total = (long long)rows * n;
    launch(epilogue_kernel, (unsigned)((total + 255) / 256), 256, 0, e->stream,
        raw, outRows, rows, n, y, ldy, bias, residual, ldr, resScale, act, glu, (const float*)nullptr);
    return ok(cudaGetLastError());
}

// ── int8 rows: W8A8 for batched rows ───────────────────────────────────────
//
// A weight stored as int8 rows (an integer an element, an f32 scale an output
// row) multiplies batched rows on the int8 tensor cores: each activation row
// is rounded to int8 against its own peak (scale amax / 127, codes to nearest),
// cuBLAS sums the integer products exactly in int32, and the epilogue applies
// the token's scale and the weight row's. The weight is read as stored, never
// widened, so nothing is cached for it. One to eight rows take the GEMV, which
// reads the integers and keeps f32 activations.

__global__ void i8_quant_rows_kernel(const float* x, int ldx, int rows, int k, signed char* q, float* scale)
{
    pdl_enter();
    const int row = (int)((blockIdx.x * (long long)blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* xr = x + (long long)row * ldx;
    float m = 0.f;
    for (int c = lane; c < k; c += 32) m = fmaxf(m, fabsf(xr[c]));
    m = warp_max(m);
    const float inv = m > 0.f ? 127.f / m : 0.f;
    if (lane == 0) scale[row] = m / 127.f;
    signed char* qr = q + (long long)row * k;
    for (int c = lane * 4; c < k; c += 128)
    {
        char4 v;
        v.x = (signed char)__float2int_rn(fminf(fmaxf(xr[c] * inv, -127.f), 127.f));
        v.y = (signed char)__float2int_rn(fminf(fmaxf(xr[c + 1] * inv, -127.f), 127.f));
        v.z = (signed char)__float2int_rn(fminf(fmaxf(xr[c + 2] * inv, -127.f), 127.f));
        v.w = (signed char)__float2int_rn(fminf(fmaxf(xr[c + 3] * inv, -127.f), 127.f));
        *reinterpret_cast<char4*>(qr + c) = v;
    }
}

// epilogue_kernel's for int32 products: each one times its token's scale, then
// its weight row's.
__global__ void epilogue_i8_kernel(const int* raw, int ldraw, int rows, int n,
    float* y, int ldy, const float* bias, const float* residual, int ldr, float resScale, int act, int glu,
    const float* rowScale, const float* tokScale)
{
    pdl_enter();
    long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (idx >= (long long)rows * n) return;
    int r = (int)(idx / n), j = (int)(idx % n);
    const float ts = tokScale[r];
    float v;
    if (glu)
    {
        float g = (float)raw[(long long)r * ldraw + j] * ts * rowScale[j];
        float u = (float)raw[(long long)r * ldraw + n + j] * ts * rowScale[n + j];
        if (bias) { g += bias[j]; u += bias[n + j]; }
        v = activate(g, act) * u;
    }
    else
    {
        v = (float)raw[(long long)r * ldraw + j] * ts * rowScale[j];
        if (bias) v += bias[j];
        v = activate(v, act);
    }
    if (residual) v = residual[(long long)r * ldr + j] + resScale * v;
    y[(long long)r * ldy + j] = v;
}

static int linear_i8_gemm(Engine* e, const void* w, const float* rowScale,
    int n, int k, const float* x, int ldx, int rows, float* y, int ldy,
    const float* bias, const float* residual, int ldr, float resScale, int act, int glu, float* raw)
{
    const int outRows = glu ? 2 * n : n;
    if (e->prefillF32)
    {
        // Exact prompts: the weight widened to f32 with its row scales, f32 activations.
        const long long count = (long long)outRows * k;
        if ((size_t)count > e->widenElems)
        {
            if (e->widen) cudaFree(e->widen);
            e->widen = nullptr;
            e->widenElems = 0;
            dense_cache_yield((size_t)count * sizeof(float));
            if (cudaMalloc(&e->widen, (size_t)count * sizeof(float)) != cudaSuccess) return -2;
            e->widenElems = (size_t)count;
        }
        launch(dequant_fp4_kernel<I8Row, float>, (unsigned)((count / 8 + 255) / 256), 256, 0, e->stream,
            (const I8Row*)w, (const unsigned char*)nullptr, rowScale, k, count, e->widen);
        const float alpha = 1.f, beta0 = 0.f;
        auto st = cublasSgemm(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, outRows, rows, k,
            &alpha, e->widen, k, x, ldx, &beta0, raw, outRows);
        if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
        long long total = (long long)rows * n;
        launch(epilogue_kernel, (unsigned)((total + 255) / 256), 256, 0, e->stream,
            raw, outRows, rows, n, y, ldy, bias, residual, ldr, resScale, act, glu, (const float*)nullptr);
        return ok(cudaGetLastError());
    }
    if (outRows % 4 != 0) return -100;
    // The codes, then (256-byte aligned) the token scales, in the BF16 activation scratch.
    const size_t codes = ((size_t)rows * k + 255) & ~(size_t)255;
    const size_t bytes = codes + (size_t)rows * sizeof(float);
    const size_t need = (bytes + 1) / 2;
    if (need > e->xbElems)
    {
        if (e->xb) cudaFree(e->xb);
        e->xb = nullptr;
        e->xbElems = 0;
        dense_cache_yield(need * sizeof(__nv_bfloat16));
        if (cudaMalloc(&e->xb, need * sizeof(__nv_bfloat16)) != cudaSuccess) return -2;
        e->xbElems = need;
    }
    signed char* q = reinterpret_cast<signed char*>(e->xb);
    float* tok = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(e->xb) + codes);
    launch(i8_quant_rows_kernel, (unsigned)((rows + 7) / 8), 256, 0, e->stream, x, ldx, rows, k, q, tok);
    const int alpha = 1, beta = 0;
    int* acc = reinterpret_cast<int*>(raw);
    auto st = cublasGemmEx(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, outRows, rows, k,
        &alpha, w, CUDA_R_8I, k, q, CUDA_R_8I, k, &beta, acc, CUDA_R_32I, outRows,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
    long long total = (long long)rows * n;
    launch(epilogue_i8_kernel, (unsigned)((total + 255) / 256), 256, 0, e->stream,
        (const int*)acc, outRows, rows, n, y, ldy, bias, residual, ldr, resScale, act, glu, rowScale, (const float*)tok);
    return ok(cudaGetLastError());
}

/// Batched rows (prompts): 0 = BF16 tensor cores (default), 1 = FP32 SGEMM
/// over widened weights, which keeps activations at f32.
AMQE_EXPORT int amqe_set_prefill_f32(Engine* e, int f32)
{ AMQL_BIND_DEVICE();
    e->prefillF32 = f32 ? 1 : 0;
    return 0;
}

/// 0: KV caches hold f32 rows; 1: NVFP4 rows (amqe_kv_row_bytes). Set before
/// any cache is written; heads must be a multiple of 16 wide.
AMQE_EXPORT int amqe_set_kv_format(Engine* e, int fmt)
{ AMQL_BIND_DEVICE();
    if (fmt < 0 || fmt > 1) return -100;
    e->kvFp4 = fmt;
    return 0;
}

// ── embedding ──────────────────────────────────────────────────────────────

template <typename WT>
__global__ void embed_kernel(const WT* table, const unsigned char* scales, const float* rowScale, const int* tokens, int hidden,
    float scale, int hasScale, float* out)
{
    pdl_enter();
    int r = blockIdx.x;
    long long base = (long long)tokens[r] * hidden;
    const float rs = rowScale ? rowScale[tokens[r]] : 1.f;   // a 4-bit table's tensor scale
    for (int c = threadIdx.x; c < hidden; c += blockDim.x)
    {
        float v = loadw1(table, scales, base + c) * rs;
        out[(long long)r * hidden + c] = hasScale ? v * scale : v;
    }
}

/// wType as amqe_linear's; scales and rowScale are a 4-bit table's, null otherwise.
AMQE_EXPORT int amqe_embed(Engine* e, const void* table, int wType, const unsigned char* scales, const float* rowScale,
    const int* tokens, int rows, int hidden, float scale, int hasScale, float* out)
{ AMQL_BIND_DEVICE();
    switch (wType)
    {
        case 0: launch(embed_kernel<__nv_bfloat16>, rows, 256, 0, e->stream, static_cast<const __nv_bfloat16*>(table), scales, rowScale, tokens, hidden, scale, hasScale, out); break;
        case 1: launch(embed_kernel<float>, rows, 256, 0, e->stream, static_cast<const float*>(table), scales, rowScale, tokens, hidden, scale, hasScale, out); break;
        case 2: launch(embed_kernel<Fp4Nv>, rows, 256, 0, e->stream, static_cast<const Fp4Nv*>(table), scales, rowScale, tokens, hidden, scale, hasScale, out); break;
        case 3: launch(embed_kernel<Fp4Mx>, rows, 256, 0, e->stream, static_cast<const Fp4Mx*>(table), scales, rowScale, tokens, hidden, scale, hasScale, out); break;
        default: return -100;
    }
    return ok(cudaGetLastError());
}

// ── norms ──────────────────────────────────────────────────────────────────
// kind 0 = RMSNorm, 1 = LayerNorm. out = norm(x) · (w + wOff) (+ bias).
// out may equal x. Rows come from x with stride ldx (so a norm can read
// only the last row of a batch).

__global__ void norm_kernel(const float* x, long long ldx, float* out, long long ldo, const float* w, float wOff,
    const float* bias, float eps, int cols, int kind)
{
    pdl_enter();
    __shared__ float red[32];
    const float* xr = x + blockIdx.x * ldx;
    float* orow = out + blockIdx.x * ldo;
    float mean = 0.f;
    if (kind == 1)
    {
        float s = 0.f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) s += xr[c];
        mean = block_sum(s, red) / cols;
    }
    float ss = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) { float d = xr[c] - mean; ss += d * d; }
    float total = block_sum(ss, red);
    float inv = rsqrtf(total / cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
    {
        float v = (xr[c] - mean) * inv * (w[c] + wOff);
        if (bias) v += bias[c];
        orow[c] = v;
    }
}

AMQE_EXPORT int amqe_norm(Engine* e, const float* x, long long ldx, float* out, long long ldo, int rows, int cols,
    const float* w, float wOff, const float* bias, float eps, int kind)
{ AMQL_BIND_DEVICE();
    int threads = cols >= 1024 ? 1024 : (cols >= 512 ? 512 : 256);
    launch(norm_kernel, rows, threads, 0, e->stream, x, ldx, out, ldo, w, wOff, bias, eps, cols, kind);
    return ok(cudaGetLastError());
}

// y = y + scale · b (the generic residual join).
__global__ void add_scaled_kernel(float* y, const float* b, float scale, long long count)
{
    pdl_enter();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < count) y[i] += scale * b[i];
}

AMQE_EXPORT int amqe_add_scaled(Engine* e, float* y, const float* b, float scale, long long count)
{ AMQL_BIND_DEVICE();
    launch(add_scaled_kernel, (unsigned)((count + 255) / 256), 256, 0, e->stream, y, b, scale, count);
    return ok(cudaGetLastError());
}

// ── residual steering (docs/persona-vectors.md, sections 4 B and F) ────────
// One block a row of x (rows × cols, row stride ld). mode 0 adds v (the addend, already scaled on the host) to the
// row; mode 1 clamps the row's projection on the unit direction v to [lo, hi]: a row below lo is lifted to it, one
// above hi lowered to it, any other row is not written (bit for bit unchanged; Lu et al. Eq. 1 with a floor alone).
// With table set, a row is changed only at or past its sequence's response start: the table holds n entries of two
// 64-bit words, { const int* position, from | first << 32 }, the entry of row r being the last whose first row is at
// or before r; the row's position is *position + (r − first). The positions are read on the device, so a captured
// pass replays right as the sequence moves on.
__global__ void steer_rows_kernel(float* x, long long ld, int cols, const float* v, int mode, float lo, float hi,
    const long long* table, int n)
{
    pdl_enter();
    __shared__ float red[32];
    int r = blockIdx.x;
    if (table)
    {
        int e = n - 1;
        while (e > 0 && (int)(table[2 * e + 1] >> 32) > r) e--;
        const int* position = reinterpret_cast<const int*>(table[2 * e]);
        long long packed = table[2 * e + 1];
        int from = (int)(packed & 0xffffffffLL);
        int first = (int)(packed >> 32);
        if (*position + (r - first) < from) return;   // the whole block leaves together
    }
    float* xr = x + r * ld;
    if (mode == 0)
    {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) xr[c] += v[c];
        return;
    }
    float s = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += xr[c] * v[c];
    float p = block_sum(s, red);
    float lift = p < lo ? lo - p : (p > hi ? hi - p : 0.f);
    if (lift == 0.f) return;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) xr[c] += lift * v[c];
}

AMQE_EXPORT int amqe_steer_rows(Engine* e, float* x, long long ld, int rows, int cols, const float* v, int mode,
    float lo, float hi, const long long* table, int n)
{ AMQL_BIND_DEVICE();
    if (rows <= 0) return 0;
    int threads = cols >= 1024 ? 1024 : (cols >= 512 ? 512 : 256);
    launch(steer_rows_kernel, rows, threads, 0, e->stream, x, ld, cols, v, mode, lo, hi, table, n);
    return ok(cudaGetLastError());
}

// ── softmax attention: q/k prep (norm, rope, cache append) ────────────────

/// Writes one head's d key and value values into NVFP4 cache rows (all the
/// block's threads take part). k and v are in shared memory.
__device__ void kv4_write_head(const float* k, const float* v, unsigned char* kRow, unsigned char* vRow,
    int h, int d, int kvDim, float* red)
{
    float ka = 0.f, va = 0.f;
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        ka = fmaxf(ka, fabsf(k[c]));
        va = fmaxf(va, fabsf(v[c]));
    }
    ka = block_max(ka, red);
    va = block_max(va, red);
    const float kS = ka / (448.f * 6.f), vS = va / (448.f * 6.f);
    int blocks = d / 16;
    for (int t = threadIdx.x; t < 2 * blocks; t += blockDim.x)
    {
        bool isV = t >= blocks;
        int b = isV ? t - blocks : t;
        const float* src = (isV ? v : k) + b * 16;
        float s0 = isV ? vS : kS;
        unsigned char* row = isV ? vRow : kRow;
        int col0 = h * d + b * 16;
        float am = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; j++) am = fmaxf(am, fabsf(src[j]));
        unsigned char sb = s0 > 0.f ? (unsigned char)__nv_cvt_float_to_fp8(am / 6.f / s0, __NV_SATFINITE, __NV_E4M3) : 0;
        float s = e4m3_value(sb) * s0;
        float inv = s > 0.f ? 1.f / s : 0.f;
        #pragma unroll
        for (int j = 0; j < 8; j++)
        {
            unsigned int lo = s > 0.f ? e2m1_code(src[2 * j] * inv) : 0u;
            unsigned int hi = s > 0.f ? e2m1_code(src[2 * j + 1] * inv) : 0u;
            row[(col0 >> 1) + j] = (unsigned char)(lo | (hi << 4));
        }
        row[kvDim / 2 + (col0 >> 4)] = sb;
    }
    if (threadIdx.x == 0)
    {
        reinterpret_cast<float*>(kRow + kv4_head_off(kvDim))[h] = kS;
        reinterpret_cast<float*>(vRow + kv4_head_off(kvDim))[h] = vS;
    }
}

struct AttnPrepArgs
{
    const float* qkv; int ldqkv;     // [rows, qProjWidth + 2·kvDim]
    int rows, hq, hkv, d;
    int gated;                       // q_proj interleaves per head [q_h | gate_h]
    float* q;                        // [rows, hq·d]
    float* gate;                     // [rows, hq·d] when gated
    float* kCache; float* vCache;    // [cap, hkv·d]
    const int* pos;                  // position of row 0
    const float* qNormW; float qNormOff; float qNormEps;
    const float* kNormW; float kNormOff; float kNormEps;
    const float* invFreq; int pairs; double ropeScale; int interleaved; int rope;
    // A batch (null otherwise): row r is its own sequence, with its own caches and position.
    float* const* kCaches; float* const* vCaches; const int* const* poss;
    const float* const* invFreqs;    // a batch: row r's own rotary frequencies
    float vNormEps;                  // > 0: each head's value is RMS-normalised (no weight)
    // Multi-axis rotary (see Engine::ropeAxes): rows at absolute positions [axFirst, axFirst + axCount)
    // turn pair i by their axis pairAxis[i]'s position. Else every pair turns by the row's position
    // plus the sequence's rotary offset, pos[3].
    const int* axes; const signed char* pairAxis; int axFirst, axCount;
};

template <bool FP4>
__global__ void attn_prep_kernel(AttnPrepArgs a)
{
    pdl_enter();
    extern __shared__ float buf[];   // d floats (2·d with NVFP4 caches: the value row too)
    __shared__ float red[32];
    int r = blockIdx.x;
    int head = blockIdx.y;           // [0, hq) q heads, [hq, hq + hkv) kv heads
    int d = a.d;
    bool isQ = head < a.hq;
    int h = isQ ? head : head - a.hq;
    const float* row = a.qkv + (long long)r * a.ldqkv;
    int qw = a.hq * d * (a.gated ? 2 : 1);
    int kvDim = a.hkv * d;
    const float* src = isQ ? row + (long long)h * d * (a.gated ? 2 : 1) : row + qw + (long long)h * d;
    // The cache row, and the position it stands for: a windowed cache holds only
    // the rows its window can reach, from pos[2] on.
    int position = a.poss ? *a.poss[r] : *a.pos + r;
    int rowBase = a.poss ? a.poss[r][2] : a.pos[2];
    float* kCache = a.kCaches ? a.kCaches[r] : a.kCache;
    float* vCache = a.vCaches ? a.vCaches[r] : a.vCache;

    for (int c = threadIdx.x; c < d; c += blockDim.x) buf[c] = src[c];
    if (isQ && a.gated)
        for (int c = threadIdx.x; c < d; c += blockDim.x) a.gate[(long long)r * a.hq * d + h * d + c] = src[d + c];
    __syncthreads();

    const float* nw = isQ ? a.qNormW : a.kNormW;
    if (nw)
    {
        float off = isQ ? a.qNormOff : a.kNormOff, eps = isQ ? a.qNormEps : a.kNormEps;
        float ss = 0.f;
        for (int c = threadIdx.x; c < d; c += blockDim.x) ss += buf[c] * buf[c];
        float inv = rsqrtf(block_sum(ss, red) / d + eps);
        for (int c = threadIdx.x; c < d; c += blockDim.x) buf[c] = buf[c] * inv * (nw[c] + off);
        __syncthreads();
    }

    if (a.rope)
    {
        const float* invFreq = a.invFreqs ? a.invFreqs[r] : a.invFreq;
        int at = position + rowBase;
        int ropeAt = at + (a.poss ? a.poss[r][3] : a.pos[3]);
        const int* ax = a.axes && at >= a.axFirst && at < a.axFirst + a.axCount ? a.axes + 3LL * (at - a.axFirst) : nullptr;
        for (int i = threadIdx.x; i < a.pairs; i += blockDim.x)
        {
            int ia = a.interleaved ? 2 * i : i;
            int ib = a.interleaved ? ia + 1 : i + a.pairs;
            double angle = (double)(ax ? ax[a.pairAxis[i]] : ropeAt) * invFreq[i];
            double s, c;
            sincos(angle, &s, &c);
            c *= a.ropeScale; s *= a.ropeScale;
            double x1 = buf[ia], x2 = buf[ib];
            buf[ia] = (float)(x1 * c - x2 * s);
            buf[ib] = (float)(x1 * s + x2 * c);
        }
        __syncthreads();
    }

    float vInv = 1.f;
    if (!isQ && a.vNormEps > 0.f)
    {
        const float* vr = row + qw + kvDim + (long long)h * d;
        float ss = 0.f;
        for (int c = threadIdx.x; c < d; c += blockDim.x) ss += vr[c] * vr[c];
        vInv = rsqrtf(block_sum(ss, red) / d + a.vNormEps);
    }
    if (isQ)
    {
        for (int c = threadIdx.x; c < d; c += blockDim.x) a.q[(long long)r * a.hq * d + h * d + c] = buf[c];
    }
    else if constexpr (FP4)
    {
        int exact = a.poss ? a.poss[r][1] : a.pos[1];
        const float* vsrc = row + qw + kvDim + (long long)h * d;
        if (position < ex_rows(exact))
        {
            // The sequence's exact rows: f32, or FP16 (rounded to nearest).
            long long dst = (long long)position * kvDim + h * d;
            if (ex_f16(exact))
            {
                __half* kh = reinterpret_cast<__half*>(kCache);
                __half* vh = reinterpret_cast<__half*>(vCache);
                for (int c = threadIdx.x; c < d; c += blockDim.x)
                {
                    kh[dst + c] = __float2half_rn(buf[c]);
                    vh[dst + c] = __float2half_rn(vsrc[c] * vInv);
                }
            }
            else
            {
                for (int c = threadIdx.x; c < d; c += blockDim.x)
                {
                    kCache[dst + c] = buf[c];
                    vCache[dst + c] = vsrc[c] * vInv;
                }
            }
            return;
        }
        float* vb = buf + d;
        for (int c = threadIdx.x; c < d; c += blockDim.x) vb[c] = vsrc[c] * vInv;
        __syncthreads();
        long long at = kv4_row_at(position, exact, kvDim, a.hkv);
        kv4_write_head(buf, vb, reinterpret_cast<unsigned char*>(kCache) + at,
            reinterpret_cast<unsigned char*>(vCache) + at, h, d, kvDim, red);
    }
    else
    {
        long long dst = (long long)position * kvDim + h * d;
        const float* vsrc = row + qw + kvDim + (long long)h * d;
        for (int c = threadIdx.x; c < d; c += blockDim.x)
        {
            kCache[dst + c] = buf[c];
            vCache[dst + c] = vsrc[c] * vInv;
        }
    }
}

static int launch_attn_prep(Engine* e, dim3 grid, int d, const AttnPrepArgs& a)
{
    int threads = d >= 128 ? 128 : 64;
    if (e->kvFp4)
    {
        if (d % 16 != 0) return -100;
        launch(attn_prep_kernel<true>, grid, threads, 2 * d * sizeof(float), e->stream, a);
    }
    else
    {
        launch(attn_prep_kernel<false>, grid, threads, d * sizeof(float), e->stream, a);
    }
    return ok(cudaGetLastError());
}

AMQE_EXPORT int amqe_attn_prep(Engine* e, const float* qkv, int ldqkv, int rows, int hq, int hkv, int d, int gated,
    float* q, float* gate, float* kCache, float* vCache, const int* pos,
    const float* qNormW, float qNormOff, float qNormEps,
    const float* kNormW, float kNormOff, float kNormEps,
    const float* invFreq, int pairs, double ropeScale, int interleaved, int rope, float vNormEps)
{ AMQL_BIND_DEVICE();
    AttnPrepArgs a{ qkv, ldqkv, rows, hq, hkv, d, gated, q, gate, kCache, vCache, pos,
        qNormW, qNormOff, qNormEps, kNormW, kNormOff, kNormEps, invFreq, pairs, ropeScale, interleaved, rope,
        nullptr, nullptr, nullptr, nullptr, vNormEps,
        e->ropeAxes, e->ropePairAxis, e->ropeAxesFirst, e->ropeAxesCount };
    return launch_attn_prep(e, dim3(rows, hq + hkv), d, a);
}

// Multi-axis rotary positions for the prompt rows at absolute positions [first, first + count):
// axes [count x 3] and pairAxis [pairs], both device memory the caller keeps until it clears them
// (count 0). Single-sequence attention prep reads them; batched decode does not.
AMQE_EXPORT int amqe_rope_axes(Engine* e, const int* axes, const signed char* pairAxis, int first, int count)
{ AMQL_BIND_DEVICE();
    e->ropeAxes = count > 0 ? axes : nullptr;
    e->ropePairAxis = count > 0 ? pairAxis : nullptr;
    e->ropeAxesFirst = first; e->ropeAxesCount = count > 0 ? count : 0;
    return 0;
}

// One row's queries alone (norm and rotary at *pos), for attention over another layer's caches.
AMQE_EXPORT int amqe_attn_query(Engine* e, const float* proj, int hq, int d, float* q, const int* pos,
    const float* qNormW, float qNormOff, float qNormEps,
    const float* invFreq, int pairs, double ropeScale, int interleaved, int rope)
{ AMQL_BIND_DEVICE();
    AttnPrepArgs a{ proj, hq * d, 1, hq, 0, d, 0, q, nullptr, nullptr, nullptr, pos,
        qNormW, qNormOff, qNormEps, nullptr, 0.f, 0.f, invFreq, pairs, ropeScale, interleaved, rope,
        nullptr, nullptr, nullptr, nullptr, 0.f };
    launch(attn_prep_kernel<false>, dim3(1, hq), d >= 128 ? 128 : 64, d * sizeof(float), e->stream, a);
    return ok(cudaGetLastError());
}

// One decode row for each of `batch` sequences: row r appends to kCaches[r] and
// vCaches[r] at position *poss[r].
AMQE_EXPORT int amqe_attn_prep_batch(Engine* e, const float* qkv, int ldqkv, int batch, int hq, int hkv, int d, int gated,
    float* q, float* gate, float* const* kCaches, float* const* vCaches, const int* const* poss,
    const float* qNormW, float qNormOff, float qNormEps,
    const float* kNormW, float kNormOff, float kNormEps,
    const float* const* invFreqs, int pairs, double ropeScale, int interleaved, int rope, float vNormEps)
{ AMQL_BIND_DEVICE();
    AttnPrepArgs a{ qkv, ldqkv, batch, hq, hkv, d, gated, q, gate, nullptr, nullptr, nullptr,
        qNormW, qNormOff, qNormEps, kNormW, kNormOff, kNormEps, nullptr, pairs, ropeScale, interleaved, rope,
        kCaches, vCaches, poss, rope ? invFreqs : nullptr, vNormEps };
    return launch_attn_prep(e, dim3(batch, hq + hkv), d, a);
}

// ── softmax attention ──────────────────────────────────────────────────────
//
// Decode (a few query rows) splits the key span into fixed 64-key slices,
// one block each, and a second pass merges the slices' partial softmaxes —
// the grid is sized by the cache capacity so a captured graph stays valid
// as the sequence grows (slices past the query's position exit at once).
// Prefill tiles queries and keys through shared memory with an online
// softmax.

constexpr int SPLIT_KEYS = 32;
constexpr int SPLIT_THREADS = 256;

__device__ __forceinline__ float softcapped(float s, float softcap)
{
    return softcap > 0.f ? softcap * tanhf(s / softcap) : s;
}

template <int DPL, bool FP4>
__global__ void __launch_bounds__(SPLIT_THREADS) attention_split_kernel(const float* q, const float* kCache,
    const float* vCache, float* part, const int* pos, int hq, int hkv, int nsplit,
    float scale, float softcap, int window, int d,
    const float* const* kCaches, const float* const* vCaches, const int* const* poss, int split0)
{
    pdl_enter();
    const int D = d;   // DPL = ceil(d / 32) dims per lane
    constexpr int WARPS = SPLIT_THREADS / 32;
    __shared__ float sp[SPLIT_KEYS];
    __shared__ float red[32];
    int h = blockIdx.x, r = blockIdx.y, split = split0 + (int)blockIdx.z;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    // A batch: row r is its own sequence, with its own caches and position.
    if (kCaches) { kCache = kCaches[r]; vCache = vCaches[r]; }
    int qPos = poss ? *poss[r] : *pos + r;
    int first = window > 0 ? max(0, qPos - window + 1) : 0;
    int k0 = max(split * SPLIT_KEYS, first);
    int k1 = min(split * SPLIT_KEYS + SPLIT_KEYS, qPos + 1);
    float* out = part + (((long long)r * hq + h) * nsplit + (int)blockIdx.z) * (D + 2);
    if (k0 >= k1)
    {
        if (threadIdx.x == 0) { out[0] = -INFINITY; out[1] = 0.f; }
        return;
    }
    int n = k1 - k0;
    int kvh = h / (hq / hkv);
    int kvDim = hkv * D;
    int exact = FP4 ? (poss ? poss[r][1] : pos[1]) : 0;
    const float* qr = q + ((long long)r * hq + h) * D;
    float qv[DPL];
    #pragma unroll
    for (int i = 0; i < DPL; i++) qv[i] = lane + 32 * i < D ? qr[lane + 32 * i] : 0.f;

    // Scores: each warp takes every WARPS-th key, four keys in flight.
    for (int j0 = warp * 4; j0 < n; j0 += WARPS * 4)
    {
        float s[4] = { 0.f, 0.f, 0.f, 0.f };
        #pragma unroll
        for (int u = 0; u < 4; u++)
        {
            int j = j0 + u;
            if (j < n)
            {
                #pragma unroll
                for (int i = 0; i < DPL; i++)
                    if (lane + 32 * i < D) s[u] = fmaf(qv[i], kv_at<FP4>(kCache, k0 + j, kvh * D + lane + 32 * i, kvDim, D, exact), s[u]);
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; u++)
        {
            float t = warp_sum(s[u]) * scale;
            if (lane == 0 && j0 + u < n) sp[j0 + u] = softcapped(t, softcap);
        }
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, sp[j]);
    m = block_max(m, red);
    float l = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
    {
        float p = __expf(sp[j] - m);
        sp[j] = p;
        l += p;
    }
    l = block_sum(l, red);   // its barriers also publish sp
    for (int c = threadIdx.x; c < D; c += blockDim.x)
    {
        float acc = 0.f;
        #pragma unroll 16
        for (int j = 0; j < n; j++) acc = fmaf(sp[j], kv_at<FP4>(vCache, k0 + j, kvh * D + c, kvDim, D, exact), acc);
        out[2 + c] = acc;
    }
    if (threadIdx.x == 0) { out[0] = m; out[1] = l; }
}

// DPL contiguous NVFP4 values from a cache row, unscaled, and their scale
// (block E4M3 times the head's f32). DPL is 2, 4 or 8: one block scale covers them.
template <int DPL>
__device__ __forceinline__ float kv4_load(const unsigned char* row, int col0, int kvDim, int headOff, int head, float* v);

// The same from a mixed cache: an exact (f32 or FP16) row before the boundary, scale 1.
template <int DPL>
__device__ __forceinline__ float kv_load_mixed(const unsigned char* base, long long key, int exact, int col0, int kvDim,
    int hkv, int headOff, int head, float* v)
{
    if (key < ex_rows(exact))
    {
        if (ex_f16(exact))
        {
            const __half* f = reinterpret_cast<const __half*>(base) + key * kvDim + col0;
            #pragma unroll
            for (int i = 0; i < DPL; i++) v[i] = __half2float(f[i]);
        }
        else
        {
            const float* f = reinterpret_cast<const float*>(base) + key * kvDim + col0;
            #pragma unroll
            for (int i = 0; i < DPL; i++) v[i] = f[i];
        }
        return 1.f;
    }
    return kv4_load<DPL>(base + kv4_row_at(key, exact, kvDim, hkv), col0, kvDim, headOff, head, v);
}

template <int DPL>
__device__ __forceinline__ float kv4_load(const unsigned char* row, int col0, int kvDim, int headOff, int head, float* v)
{
    float s = e4m3_value(row[kvDim / 2 + (col0 >> 4)]) * reinterpret_cast<const float*>(row + headOff)[head];
    const unsigned char* codes = row + (col0 >> 1);
    if constexpr (DPL >= 8)
    {
        decode8_e2m1(*reinterpret_cast<const unsigned int*>(codes), v);
        if constexpr (DPL == 16) decode8_e2m1(reinterpret_cast<const unsigned int*>(codes)[1], v + 8);
    }
    else
    {
        #pragma unroll
        for (int i = 0; i < DPL / 2; i++)
        {
            float2 p = e2m1x2_value(codes[i]);
            v[2 * i] = p.x;
            v[2 * i + 1] = p.y;
        }
    }
    return s;
}

// Decode attention over NVFP4 caches for heads of 32·DPL (DPL 2, 4 or 8): each
// lane owns DPL contiguous dimensions, so a key costs a lane one code load, one
// block scale and one head scale (DPL 16 too: 512-wide heads). Scores as attention_split_kernel; values are
// summed per warp over every WARPS-th key, then across warps.
template <int DPL>
__global__ void __launch_bounds__(SPLIT_THREADS) attention_split_fp4_kernel(const float* q, const float* kCache,
    const float* vCache, float* part, const int* pos, int hq, int hkv, int nsplit,
    float scale, float softcap, int window,
    const float* const* kCaches, const float* const* vCaches, const int* const* poss, int split0)
{
    pdl_enter();
    constexpr int D = 32 * DPL;
    constexpr int WARPS = SPLIT_THREADS / 32;
    __shared__ float sp[SPLIT_KEYS];
    __shared__ float red[32];
    __shared__ float accs[WARPS][D];
    int h = blockIdx.x, r = blockIdx.y, split = split0 + (int)blockIdx.z;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (kCaches) { kCache = kCaches[r]; vCache = vCaches[r]; }
    int qPos = poss ? *poss[r] : *pos + r;
    int first = window > 0 ? max(0, qPos - window + 1) : 0;
    int k0 = max(split * SPLIT_KEYS, first);
    int k1 = min(split * SPLIT_KEYS + SPLIT_KEYS, qPos + 1);
    float* out = part + (((long long)r * hq + h) * nsplit + (int)blockIdx.z) * (D + 2);
    if (k0 >= k1)
    {
        if (threadIdx.x == 0) { out[0] = -INFINITY; out[1] = 0.f; }
        return;
    }
    int n = k1 - k0;
    int kvh = h / (hq / hkv);
    int kvDim = hkv * D;
    int exact = poss ? poss[r][1] : pos[1];
    int headOff = kv4_head_off(kvDim);
    const unsigned char* kb = reinterpret_cast<const unsigned char*>(kCache);
    const unsigned char* vb = reinterpret_cast<const unsigned char*>(vCache);
    int dim0 = lane * DPL;
    int col0 = kvh * D + dim0;
    const float* qr = q + ((long long)r * hq + h) * D;
    float qv[DPL];
    #pragma unroll
    for (int i = 0; i < DPL; i++) qv[i] = qr[dim0 + i];

    for (int j0 = warp * 4; j0 < n; j0 += WARPS * 4)
    {
        float s[4] = { 0.f, 0.f, 0.f, 0.f };
        #pragma unroll
        for (int u = 0; u < 4; u++)
        {
            int j = j0 + u;
            if (j < n)
            {
                float v[DPL];
                float sc = kv_load_mixed<DPL>(kb, k0 + j, exact, col0, kvDim, hkv, headOff, kvh, v);
                float t = 0.f;
                #pragma unroll
                for (int i = 0; i < DPL; i++) t = fmaf(qv[i], v[i], t);
                s[u] = t * sc;
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; u++)
        {
            float t = warp_sum(s[u]) * scale;
            if (lane == 0 && j0 + u < n) sp[j0 + u] = softcapped(t, softcap);
        }
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, sp[j]);
    m = block_max(m, red);
    float l = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
    {
        float p = __expf(sp[j] - m);
        sp[j] = p;
        l += p;
    }
    l = block_sum(l, red);   // its barriers also publish sp

    float acc[DPL];
    #pragma unroll
    for (int i = 0; i < DPL; i++) acc[i] = 0.f;
    for (int j = warp; j < n; j += WARPS)
    {
        float v[DPL];
        float pj = sp[j] * kv_load_mixed<DPL>(vb, k0 + j, exact, col0, kvDim, hkv, headOff, kvh, v);
        #pragma unroll
        for (int i = 0; i < DPL; i++) acc[i] = fmaf(pj, v[i], acc[i]);
    }
    #pragma unroll
    for (int i = 0; i < DPL; i++) accs[warp][dim0 + i] = acc[i];
    __syncthreads();
    for (int c = threadIdx.x; c < D; c += blockDim.x)
    {
        float t = 0.f;
        #pragma unroll
        for (int w = 0; w < WARPS; w++) t += accs[w][c];
        out[2 + c] = t;
    }
    if (threadIdx.x == 0) { out[0] = m; out[1] = l; }
}

// The same for G query heads of those that share one KV head: their rows are
// loaded and decoded once for the G. Each head's arithmetic is that of the kernel above, in the
// same order, so its result is the same to the bit.
template <int DPL, int G>
__global__ void __launch_bounds__(SPLIT_THREADS) attention_split_group_fp4_kernel(const float* q, const float* kCache,
    const float* vCache, float* part, const int* pos, int hq, int hkv, int nsplit,
    float scale, float softcap, int window,
    const float* const* kCaches, const float* const* vCaches, const int* const* poss, int split0)
{
    pdl_enter();
    constexpr int D = 32 * DPL;
    constexpr int WARPS = SPLIT_THREADS / 32;
    __shared__ float sp[G][SPLIT_KEYS];
    __shared__ float red[32];
    __shared__ float accs[WARPS][G][D];
    int h0 = blockIdx.x * G, r = blockIdx.y, split = split0 + (int)blockIdx.z;
    int kvh = h0 / (hq / hkv);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (kCaches) { kCache = kCaches[r]; vCache = vCaches[r]; }
    int qPos = poss ? *poss[r] : *pos + r;
    int first = window > 0 ? max(0, qPos - window + 1) : 0;
    int k0 = max(split * SPLIT_KEYS, first);
    int k1 = min(split * SPLIT_KEYS + SPLIT_KEYS, qPos + 1);
    float* outs[G];
    #pragma unroll
    for (int g = 0; g < G; g++)
        outs[g] = part + (((long long)r * hq + h0 + g) * nsplit + (int)blockIdx.z) * (D + 2);
    if (k0 >= k1)
    {
        if (threadIdx.x < G) { outs[threadIdx.x][0] = -INFINITY; outs[threadIdx.x][1] = 0.f; }
        return;
    }
    int n = k1 - k0;
    int kvDim = hkv * D;
    int exact = poss ? poss[r][1] : pos[1];
    int headOff = kv4_head_off(kvDim);
    const unsigned char* kb = reinterpret_cast<const unsigned char*>(kCache);
    const unsigned char* vb = reinterpret_cast<const unsigned char*>(vCache);
    int dim0 = lane * DPL;
    int col0 = kvh * D + dim0;
    float qv[G][DPL];
    #pragma unroll
    for (int g = 0; g < G; g++)
    {
        const float* qr = q + ((long long)r * hq + h0 + g) * D;
        #pragma unroll
        for (int i = 0; i < DPL; i++) qv[g][i] = qr[dim0 + i];
    }

    for (int j = warp; j < n; j += WARPS)
    {
        float v[DPL];
        float sc = kv_load_mixed<DPL>(kb, k0 + j, exact, col0, kvDim, hkv, headOff, kvh, v);
        #pragma unroll
        for (int g = 0; g < G; g++)
        {
            float t = 0.f;
            #pragma unroll
            for (int i = 0; i < DPL; i++) t = fmaf(qv[g][i], v[i], t);
            t = warp_sum(t * sc) * scale;
            if (lane == 0) sp[g][j] = softcapped(t, softcap);
        }
    }
    __syncthreads();
    float ms[G], ls[G];
    #pragma unroll
    for (int g = 0; g < G; g++)
    {
        float m = -INFINITY;
        for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, sp[g][j]);
        m = block_max(m, red);
        float l = 0.f;
        for (int j = threadIdx.x; j < n; j += blockDim.x)
        {
            float p = __expf(sp[g][j] - m);
            sp[g][j] = p;
            l += p;
        }
        ls[g] = block_sum(l, red);   // its barriers also publish sp
        ms[g] = m;
    }

    float acc[G][DPL];
    #pragma unroll
    for (int g = 0; g < G; g++)
        #pragma unroll
        for (int i = 0; i < DPL; i++) acc[g][i] = 0.f;
    for (int j = warp; j < n; j += WARPS)
    {
        float v[DPL];
        float sc = kv_load_mixed<DPL>(vb, k0 + j, exact, col0, kvDim, hkv, headOff, kvh, v);
        #pragma unroll
        for (int g = 0; g < G; g++)
        {
            float pj = sp[g][j] * sc;
            #pragma unroll
            for (int i = 0; i < DPL; i++) acc[g][i] = fmaf(pj, v[i], acc[g][i]);
        }
    }
    #pragma unroll
    for (int g = 0; g < G; g++)
        #pragma unroll
        for (int i = 0; i < DPL; i++) accs[warp][g][dim0 + i] = acc[g][i];
    __syncthreads();
    for (int c = threadIdx.x; c < G * D; c += blockDim.x)
    {
        int g = c / D, at = c % D;
        float t = 0.f;
        #pragma unroll
        for (int w = 0; w < WARPS; w++) t += accs[w][g][at];
        outs[g][2 + at] = t;
    }
    if (threadIdx.x < G) { outs[threadIdx.x][0] = ms[threadIdx.x]; outs[threadIdx.x][1] = ls[threadIdx.x]; }
}

template <int DPL>
static void launch_split_fp4(Engine* e, dim3 grid, const float* q, const float* kCache, const float* vCache, float* part,
    const int* pos, int hq, int hkv, int nsplit, float scale, float softcap, int window, int d,
    const float* const* kCaches, const float* const* vCaches, const int* const* poss, int split0)
{
    if constexpr (DPL == 16)
    {
        // Two heads a group: four would not fit a block's shared memory.
        if (d == 32 * DPL && (hq / hkv) % 2 == 0)
            launch(attention_split_group_fp4_kernel<DPL, 2>, dim3(hq / 2, grid.y, grid.z), SPLIT_THREADS, 0, e->stream, q, kCache, vCache, part, pos,
                hq, hkv, nsplit, scale, softcap, window, kCaches, vCaches, poss, split0);
        else
            launch(attention_split_fp4_kernel<DPL>, grid, SPLIT_THREADS, 0, e->stream, q, kCache, vCache, part, pos, hq, hkv, nsplit,
                scale, softcap, window, kCaches, vCaches, poss, split0);
        return;
    }
    if constexpr (DPL == 2 || DPL == 4 || DPL == 8)
    {
        if (d == 32 * DPL && (hq / hkv) % 4 == 0)
        {
            launch(attention_split_group_fp4_kernel<DPL, 4>, dim3(hq / 4, grid.y, grid.z), SPLIT_THREADS, 0, e->stream, q, kCache, vCache, part, pos,
                hq, hkv, nsplit, scale, softcap, window, kCaches, vCaches, poss, split0);
            return;
        }
        if (d == 32 * DPL && (hq / hkv) % 2 == 0)
        {
            launch(attention_split_group_fp4_kernel<DPL, 2>, dim3(hq / 2, grid.y, grid.z), SPLIT_THREADS, 0, e->stream, q, kCache, vCache, part, pos,
                hq, hkv, nsplit, scale, softcap, window, kCaches, vCaches, poss, split0);
            return;
        }
        if (d == 32 * DPL)
        {
            launch(attention_split_fp4_kernel<DPL>, grid, SPLIT_THREADS, 0, e->stream, q, kCache, vCache, part, pos, hq, hkv, nsplit,
                scale, softcap, window, kCaches, vCaches, poss, split0);
            return;
        }
    }
    launch(attention_split_kernel<DPL, true>, grid, SPLIT_THREADS, 0, e->stream, q, kCache, vCache, part, pos, hq, hkv, nsplit,
        scale, softcap, window, d, kCaches, vCaches, poss, split0);
}

// Merges a row and head's partial softmaxes. With segOut the result stays a
// partial (its max, sum and unnormalised values) at segment seg of nseg;
// otherwise it is normalised, gated and written to out.
__global__ void attention_combine_kernel(const float* part, const float* gate, float* out, int hq, int d, int nsplit,
    float* segOut, int seg, int nseg)
{
    pdl_enter();
    extern __shared__ float wts[];   // nsplit
    __shared__ float red[32];
    int h = blockIdx.x, r = blockIdx.y;
    const float* base = part + ((long long)r * hq + h) * nsplit * (d + 2);
    float m = -INFINITY;
    for (int s = threadIdx.x; s < nsplit; s += blockDim.x) m = fmaxf(m, base[(long long)s * (d + 2)]);
    m = block_max(m, red);
    float l = 0.f;
    for (int s = threadIdx.x; s < nsplit; s += blockDim.x)
    {
        float ms = base[(long long)s * (d + 2)];
        float w = ms == -INFINITY ? 0.f : __expf(ms - m);
        wts[s] = w;
        l += w * base[(long long)s * (d + 2) + 1];
    }
    l = block_sum(l, red);
    float inv = l > 0.f ? 1.f / l : 0.f;
    float* so = segOut ? segOut + (((long long)r * hq + h) * nseg + seg) * (d + 2) : nullptr;
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        float v = 0.f;
        for (int s = 0; s < nsplit; s++)
            if (wts[s] != 0.f) v = fmaf(wts[s], base[(long long)s * (d + 2) + 2 + c], v);
        if (so) { so[2 + c] = v; continue; }
        v *= inv;
        long long o = ((long long)r * hq + h) * d + c;
        if (gate) v *= sigmoidf_(gate[o]);
        out[o] = v;
    }
    if (so && threadIdx.x == 0) { so[0] = m; so[1] = l; }
}

// Splits run at once. A longer cache is taken in segments of this many, each
// merged to one partial before the next, so the scratch (and the merge's shared
// memory) stay the same size whatever the context. Shorter caches run in one.
constexpr int SEG_SPLITS_MAX = 2048;
static int SEG_SPLITS = SEG_SPLITS_MAX;   // amqe_set_attention_segments, for tests

// Keeps a segment's partial maxima and sums (they are overwritten by the next segment).
__global__ void mass_collect_kernel(const float* part, float* scratch, int d, int n, int split0, int total)
{
    pdl_enter();
    int h = blockIdx.x;
    const float* base = part + (long long)h * n * (d + 2);
    float* row = scratch + (long long)h * (2 * (long long)total + 2);
    for (int s = threadIdx.x; s < n; s += blockDim.x)
    {
        row[2 + 2 * (split0 + s)] = base[(long long)s * (d + 2)];
        row[2 + 2 * (split0 + s) + 1] = base[(long long)s * (d + 2) + 1];
    }
}

__global__ void mass_head_kernel(float* scratch, int splits, int total)
{
    pdl_enter();
    __shared__ float red[32];
    float* row = scratch + (long long)blockIdx.x * (2 * (long long)total + 2);
    float m = -INFINITY;
    for (int s = threadIdx.x; s < splits; s += blockDim.x) m = fmaxf(m, row[2 + 2 * s]);
    m = block_max(m, red);
    float l = 0.f;
    for (int s = threadIdx.x; s < splits; s += blockDim.x)
    {
        float ms = row[2 + 2 * s];
        if (ms != -INFINITY) l += __expf(ms - m) * row[2 + 2 * s + 1];
    }
    l = block_sum(l, red);
    if (threadIdx.x == 0) { row[0] = m; row[1] = l; }
}

// One thread per window, the heads in order: the same sum every run.
__global__ void mass_add_kernel(const float* scratch, float* out, int hq, int splits, int total)
{
    pdl_enter();
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= splits) return;
    float sum = 0.f;
    for (int h = 0; h < hq; h++)
    {
        const float* row = scratch + (long long)h * (2 * (long long)total + 2);
        float ms = row[2 + 2 * s];
        if (ms != -INFINITY && row[1] > 0.f) sum += __expf(ms - row[0]) * row[2 + 2 * s + 1] / row[1];
    }
    out[s] += sum;
}

template <int DPL, bool FP4>
static int launch_split_attention(Engine* e, const float* q, const float* kCache, const float* vCache,
    const float* gate, float* out, const int* pos, int rows, int hq, int hkv,
    float scale, float softcap, int window, float* part, int nsplit, int d,
    const float* const* kCaches, const float* const* vCaches, const int* const* poss)
{
    int nseg = (nsplit + SEG_SPLITS - 1) / SEG_SPLITS;
    int threads = d < 128 ? 128 : d;
    float* segs = nseg > 1 ? part + (long long)8 * hq * SEG_SPLITS * (d + 2) : nullptr;
    for (int seg = 0; seg < nseg; seg++)
    {
        int split0 = seg * SEG_SPLITS;
        int n = min(SEG_SPLITS, nsplit - split0);
        dim3 grid(hq, rows, n);
        if constexpr (FP4)
            launch_split_fp4<DPL>(e, grid, q, kCache, vCache, part, pos, hq, hkv, n, scale, softcap, window, d, kCaches, vCaches, poss, split0);
        else
            launch(attention_split_kernel<DPL, false>, grid, SPLIT_THREADS, 0, e->stream, q, kCache, vCache, part, pos, hq, hkv, n,
                scale, softcap, window, d, kCaches, vCaches, poss, split0);
        if (e->massOut && rows == 1 && !kCaches && nsplit <= e->massSplits)
            launch(mass_collect_kernel, hq, 256, 0, e->stream, part, e->massScratch, d, n, split0, e->massSplits);
        launch(attention_combine_kernel, dim3(hq, rows), threads, n * sizeof(float), e->stream, part, gate, out, hq, d, n, segs, seg, nseg);
    }
    if (e->massOut && rows == 1 && !kCaches && nsplit <= e->massSplits)
    {
        launch(mass_head_kernel, hq, 256, 0, e->stream, e->massScratch, nsplit, e->massSplits);
        launch(mass_add_kernel, (nsplit + 255) / 256, 256, 0, e->stream, e->massScratch, e->massOut, hq, nsplit, e->massSplits);
    }
    if (nseg > 1)
        launch(attention_combine_kernel, dim3(hq, rows), threads, nseg * sizeof(float), e->stream, segs, gate, out, hq, d, nseg,
            (float*)nullptr, 0, 0);
    return ok(cudaGetLastError());
}

constexpr int PF_QT = 16;   // query rows per block (4 per warp)
constexpr int PF_KT = 32;   // keys per tile (one per lane)

template <int DPL, bool FP4>
__global__ void __launch_bounds__(128) attention_prefill_kernel(const float* q, const float* kCache, const float* vCache,
    const float* gate, float* out, const int* pos, int rows, int hq, int hkv, float scale, float softcap, int window, int d)
{
    pdl_enter();
    const int D = d;   // DPL = ceil(d / 32) dims per lane
    extern __shared__ float smem[];
    float* sK = smem;                         // [KT][D + 1]
    float* sV = sK + PF_KT * (D + 1);         // [KT][D]
    float* sQ = sV + PF_KT * D;               // [QT][D]
    int h = blockIdx.x;
    int t0 = blockIdx.y * PF_QT;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int kvh = h / (hq / hkv);
    int kvDim = hkv * D;
    int pos0 = *pos;
    int exact = FP4 ? pos[1] : 0;
    int lastRow = min(t0 + PF_QT, rows) - 1;
    int maxQ = pos0 + lastRow;
    int minQ = pos0 + t0;
    int kStart = window > 0 ? max(0, minQ - window + 1) : 0;
    kStart -= kStart % PF_KT;

    for (int i = threadIdx.x; i < PF_QT * D; i += blockDim.x)
    {
        int rr = t0 + i / D;
        sQ[i] = rr < rows ? q[((long long)rr * hq + h) * D + i % D] : 0.f;
    }

    float m[4], l[4], acc[4][DPL];
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        m[i] = -INFINITY; l[i] = 0.f;
        #pragma unroll
        for (int c = 0; c < DPL; c++) acc[i][c] = 0.f;
    }

    for (int kt = kStart; kt <= maxQ; kt += PF_KT)
    {
        __syncthreads();
        for (int i = threadIdx.x; i < PF_KT * D; i += blockDim.x)
        {
            int j = i / D, c = i % D;
            int key = kt + j;
            bool valid = key <= maxQ;
            sK[j * (D + 1) + c] = valid ? kv_at<FP4>(kCache, key, kvh * D + c, kvDim, D, exact) : 0.f;
            sV[j * D + c] = valid ? kv_at<FP4>(vCache, key, kvh * D + c, kvDim, D, exact) : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; i++)
        {
            int rr = warp * 4 + i;
            int qPos = pos0 + t0 + rr;
            if (t0 + rr >= rows || kt > qPos) continue;   // warp-uniform
            const float* qrow = sQ + rr * D;
            const float* krow = sK + lane * (D + 1);
            float s = 0.f;
            #pragma unroll 16
            for (int c = 0; c < D; c++) s = fmaf(qrow[c], krow[c], s);
            s = softcapped(s * scale, softcap);
            int key = kt + lane;
            bool masked = key > qPos || (window > 0 && qPos - key >= window);
            if (masked) s = -INFINITY;
            float tmax = warp_max(s);
            float mNew = fmaxf(m[i], tmax);
            if (mNew == -INFINITY) continue;
            float corr = __expf(m[i] - mNew);
            float p = masked ? 0.f : __expf(s - mNew);
            l[i] = l[i] * corr + warp_sum(p);
            #pragma unroll
            for (int c = 0; c < DPL; c++) acc[i][c] *= corr;
            #pragma unroll 8
            for (int j = 0; j < PF_KT; j++)
            {
                float pj = __shfl_sync(0xffffffffu, p, j);
                #pragma unroll
                for (int c = 0; c < DPL; c++) if (lane + 32 * c < D) acc[i][c] = fmaf(pj, sV[j * D + lane + 32 * c], acc[i][c]);
            }
            m[i] = mNew;
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        int rr = t0 + warp * 4 + i;
        if (rr >= rows) continue;
        float inv = l[i] > 0.f ? 1.f / l[i] : 0.f;
        #pragma unroll
        for (int c = 0; c < DPL; c++)
        {
            if (lane + 32 * c >= D) continue;
            long long o = ((long long)rr * hq + h) * D + lane + 32 * c;
            float v = acc[i][c] * inv;
            if (gate) v *= sigmoidf_(gate[o]);
            out[o] = v;
        }
    }
}

template <int DPL, bool FP4>
static int launch_attention_as(Engine* e, const float* q, const float* kCache, const float* vCache,
    const float* gate, float* out, const int* pos, int rows, int hq, int hkv,
    float scale, float softcap, int window, float* part, int nsplit, int d)
{
    const int D = d;
    if (rows <= 8)
    {
        return launch_split_attention<DPL, FP4>(e, q, kCache, vCache, gate, out, pos, rows, hq, hkv, scale, softcap, window, part, nsplit, d,
            (const float* const*)nullptr, (const float* const*)nullptr, (const int* const*)nullptr);
    }
    size_t smem = (size_t)(PF_KT * (D + 1) + PF_KT * D + PF_QT * D) * sizeof(float);
    if constexpr (DPL > 8)
    {
        return -200;   // its tiles pass a block's shared memory: prompts of these heads go through cuBLAS
    }
    else
    {
    static bool configured[9] = {};
    if (!configured[DPL])
    {
        constexpr int DM = 32 * DPL;   // the widest head this instantiation serves
        size_t most = (size_t)(PF_KT * (DM + 1) + PF_KT * DM + PF_QT * DM) * sizeof(float);
        cudaFuncSetAttribute(attention_prefill_kernel<DPL, FP4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)most);
        configured[DPL] = true;
    }
    dim3 grid(hq, (rows + PF_QT - 1) / PF_QT);
    launch(attention_prefill_kernel<DPL, FP4>, grid, 128, smem, e->stream, q, kCache, vCache, gate, out, pos, rows, hq, hkv, scale, softcap, window, d);
    return ok(cudaGetLastError());
    }
}

template <int DPL>
static int launch_attention(Engine* e, const float* q, const float* kCache, const float* vCache,
    const float* gate, float* out, const int* pos, int rows, int hq, int hkv,
    float scale, float softcap, int window, float* part, int nsplit, int d)
{
    return e->kvFp4
        ? launch_attention_as<DPL, true>(e, q, kCache, vCache, gate, out, pos, rows, hq, hkv, scale, softcap, window, part, nsplit, d)
        : launch_attention_as<DPL, false>(e, q, kCache, vCache, gate, out, pos, rows, hq, hkv, scale, softcap, window, part, nsplit, d);
}

// An NVFP4 cache span widened to f32 rows for the prompt GEMMs: rows kStart..kStart+keys-1.
__global__ void kv4_widen_kernel(const float* cache, float* out, int kStart, int keys, int kvDim, int d, int exact)
{
    pdl_enter();
    int j = blockIdx.x;
    for (int c = threadIdx.x; c < kvDim; c += blockDim.x)
        out[(long long)j * kvDim + c] = kv_at<true>(cache, kStart + j, c, kvDim, d, exact);
}

// ── prompt attention as GEMMs ──────────────────────────────────────────────
//
// For a chunk of query rows at positions pos0.. over keys kStart..pos0+rows-1:
// per KV head, S = Q·Kᵀ for its group of query heads (one strided-batched
// GEMM), a masked softmax over each score row, then O = P·V. Tensor cores
// (TF32) unless the engine keeps prompts exact, where it is plain FP32.

// A row's block list (amqe_set_block_list) as a bitmap in shared memory: a key
// in a complete block is seen only when its block is listed; the tail after
// the last complete block is always seen (block-sparse prompts through the GEMMs).
constexpr int SEL_BLOCKS_MAX = 16384;   // 64K keys at a ratio of 4: 2 KB of bits
struct BlockMask
{
    const int* sel; int topK, ratio;
};

__device__ __forceinline__ void block_mask_load(const BlockMask& bm, unsigned* bits, int r, int nb)
{
    int words = (nb + 31) >> 5;
    for (int w = threadIdx.x; w < words; w += blockDim.x) bits[w] = 0u;
    __syncthreads();
    const int* s = bm.sel + (long long)r * bm.topK;
    for (int t = threadIdx.x; t < bm.topK; t += blockDim.x)
    {
        int b = s[t];
        if (b >= 0 && b < nb) atomicOr(&bits[b >> 5], 1u << (b & 31));
    }
    __syncthreads();
}

__device__ __forceinline__ bool block_unlisted(const BlockMask& bm, const unsigned* bits, int key, int nb)
{
    int b = key / bm.ratio;
    return b < nb && !((bits[b >> 5] >> (b & 31)) & 1u);
}

// One block per (row, head in group): scale, softcap, causal and window
// mask, softmax, written back in place as probabilities.
template <bool SEL>
__global__ void attn_softmax_rows_kernel(float* scores, int rows, int keys, int kStart, int pos0,
    float scale, float softcap, int window, const int* reach, BlockMask bm)
{
    pdl_enter();
    __shared__ float red[32];
    __shared__ unsigned bits[SEL ? SEL_BLOCKS_MAX / 32 : 1];
    int r = blockIdx.x;
    float* row = scores + ((long long)blockIdx.y * rows + r) * keys;
    int qPos = pos0 + r;
    int ahead = qPos + (reach ? reach[r] : 0);   // the last key this row sees
    int nb = SEL ? (qPos + 1) / bm.ratio : 0;
    if constexpr (SEL) block_mask_load(bm, bits, r, nb);
    float m = -INFINITY;
    for (int j = threadIdx.x; j < keys; j += blockDim.x)
    {
        int key = kStart + j;
        bool masked = key > ahead || (window > 0 && qPos - key >= window);
        if constexpr (SEL) masked = masked || block_unlisted(bm, bits, key, nb);
        float v = masked ? -INFINITY : softcapped(row[j] * scale, softcap);
        row[j] = v;
        m = fmaxf(m, v);
    }
    m = block_max(m, red);
    float sum = 0.f;
    for (int j = threadIdx.x; j < keys; j += blockDim.x)
    {
        float v = row[j];
        float ev = v == -INFINITY ? 0.f : __expf(v - m);
        row[j] = ev;
        sum += ev;
    }
    float inv = 1.f / block_sum(sum, red);
    for (int j = threadIdx.x; j < keys; j += blockDim.x) row[j] *= inv;
}

__global__ void attn_gate_kernel(float* out, const float* gate, long long count)
{
    pdl_enter();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < count) out[i] *= sigmoidf_(gate[i]);
}

// One segment's part of a score row: masked, softmaxed against the segment's
// own maximum, and its maximum and sum kept for the merge.
template <bool SEL>
__global__ void attn_seg_softmax_kernel(float* scores, float* segM, float* segS, int rows, int keys, int kStart, int pos0,
    float scale, float softcap, int window, int hq, int head0, const int* reach, BlockMask bm)
{
    pdl_enter();
    __shared__ float red[32];
    __shared__ unsigned bits[SEL ? SEL_BLOCKS_MAX / 32 : 1];
    int r = blockIdx.x;
    float* row = scores + ((long long)blockIdx.y * rows + r) * keys;
    int qPos = pos0 + r;
    int ahead = qPos + (reach ? reach[r] : 0);   // the last key this row sees
    int nb = SEL ? (qPos + 1) / bm.ratio : 0;
    if constexpr (SEL) block_mask_load(bm, bits, r, nb);
    float m = -INFINITY;
    for (int j = threadIdx.x; j < keys; j += blockDim.x)
    {
        int key = kStart + j;
        bool masked = key > ahead || (window > 0 && qPos - key >= window);
        if constexpr (SEL) masked = masked || block_unlisted(bm, bits, key, nb);
        float v = masked ? -INFINITY : softcapped(row[j] * scale, softcap);
        row[j] = v;
        m = fmaxf(m, v);
    }
    m = block_max(m, red);
    float sum = 0.f;
    for (int j = threadIdx.x; j < keys; j += blockDim.x)
    {
        float v = row[j];
        float ev = v == -INFINITY ? 0.f : __expf(v - m);
        row[j] = ev;
        sum += ev;
    }
    sum = block_sum(sum, red);
    if (threadIdx.x == 0)
    {
        int at = r * hq + head0 + (int)blockIdx.y;
        segM[at] = m;
        segS[at] = sum;
    }
}

// Adds a segment's values (relative to the segment's maximum) to the running
// output (relative to the running maximum), for every row and head.
__global__ void attn_seg_merge_kernel(float* out, const float* seg, float* runM, float* runS, const float* segM, const float* segS,
    int hq, int d, int first, int last)
{
    pdl_enter();
    int h = blockIdx.x, r = blockIdx.y;
    int at = r * hq + h;
    float M = first ? -INFINITY : runM[at], S = first ? 0.f : runS[at];
    float m = segM[at], s = segS[at];
    float top = fmaxf(M, m);
    float a = M == -INFINITY ? 0.f : __expf(M - top);
    float b = m == -INFINITY ? 0.f : __expf(m - top);
    float total = a * S + b * s;
    float norm = last ? (total > 0.f ? 1.f / total : 0.f) : 1.f;
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        long long o = (long long)at * d + c;
        float v = first ? 0.f : a * out[o];
        out[o] = (v + b * seg[o]) * norm;
    }
    __syncthreads();
    if (threadIdx.x == 0) { runM[at] = top; runS[at] = total; }
}

constexpr int SEG_KEYS_MAX = 32768;
constexpr int SEG_KEYS_DEFAULT = 8192;   // measured: reading 60K-190K on Qwen 3.5 4B is 12% faster than with 32,768
static int SEG_KEYS = SEG_KEYS_DEFAULT;   // amqe_set_attention_segments, for tests
static size_t ROWS_BUDGET = (size_t)1 << 28;   // 1 << 30 read 128K tokens on Qwen 3.5 4B 1.7x slower, and held 1.5 GB more

// The keys and values a prompt's cuBLAS products read, as f32 in the engine's
// scratch: K, then V, then g - 1 spans of room. The g heads of a group share
// one K (and one V), passed as a batch at stride 0, and cuBLAS documents a
// batch's A as lda x m x batchCount. It reads past the one span it is given:
// measured with cuBLAS 13.3, Kᵀ·Q for g = 2 and 512 keys read between 60 and
// 64 KB past a 64 KB span (V·P, the queries and the output were not seen to).
// Read from an f32 cache itself, that ran past the end of a cache whose rows
// end near its allocation's (a windowed layer's, a full one) and failed with an
// illegal address wherever nothing was mapped behind it. Here what is read past
// K is V and the room, and past V the room. An NVFP4 or FP16 cache is widened
// into the scratch, as before; an f32 one is now copied.
static int attention_span(Engine* e, const float* kCache, const float* vCache, int from, int n, int kvDim, int d, int g, int exact,
    const float** kSpan, const float** vSpan)
{
    size_t span = (size_t)n * kvDim;
    size_t need = span * (g + 1);
    if (need > e->kvWidenElems)
    {
        if (e->kvWiden)
        {
            cudaStreamSynchronize(e->stream);   // the product before may still read it
            cudaFree(e->kvWiden);
        }
        e->kvWiden = nullptr;
        e->kvWidenElems = 0;
        if (cudaMalloc(&e->kvWiden, need * sizeof(float)) != cudaSuccess) return -2;
        e->kvWidenElems = need;
    }
    float* kTo = e->kvWiden;
    float* vTo = kTo + span;
    if (e->kvFp4)
    {
        int threads = kvDim >= 256 ? 256 : 128;
        launch(kv4_widen_kernel, n, threads, 0, e->stream, kCache, kTo, from, n, kvDim, d, exact);
        launch(kv4_widen_kernel, n, threads, 0, e->stream, vCache, vTo, from, n, kvDim, d, exact);
    }
    else
    {
        cudaMemcpyAsync(kTo, kCache + (long long)from * kvDim, span * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
        cudaMemcpyAsync(vTo, vCache + (long long)from * kvDim, span * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
    }
    *kSpan = kTo;
    *vSpan = vTo;
    return 0;
}

// amqe_attention_rows for a span of keys too long to hold its scores at once:
// SEG_KEYS keys at a time, each segment softmaxed against its own maximum and
// merged into the running output. The scratch is the same size at any context.
static int attention_rows_segmented(Engine* e, const float* q, const float* kCache, const float* vCache,
    const float* gate, float* out, int pos0, int rows, int hq, int hkv, int d,
    float scale, float softcap, int window, int exact, int kStart, int keys)
{
    int g = hq / hkv, kvDim = hkv * d;
    size_t state = (size_t)rows * hq;
    size_t segScores = (size_t)g * rows * SEG_KEYS;
    size_t need = segScores + state * d + 4 * state;
    if (need > e->scoresElems)
    {
        if (e->scores) cudaFree(e->scores);
        e->scores = nullptr;
        e->scoresElems = 0;
        if (cudaMalloc(&e->scores, need * sizeof(float)) != cudaSuccess) return -200;
        e->scoresElems = need;
    }
    float* tmp = e->scores + segScores;
    float* runM = tmp + state * d;
    float* runS = runM + state;
    float* segM = runS + state;
    float* segS = segM + state;
    cublasComputeType_t ct = e->prefillF32 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_FAST_TF32;
    const float one = 1.f, zero = 0.f;
    for (int s0 = 0; s0 < keys; s0 += SEG_KEYS)
    {
        int n = min(SEG_KEYS, keys - s0);
        int from = kStart + s0;
        const float* kSpan = nullptr;
        const float* vSpan = nullptr;
        if (attention_span(e, kCache, vCache, from, n, kvDim, d, g, exact, &kSpan, &vSpan) != 0) return -200;
        long long strideS = (long long)rows * n;
        for (int kh = 0; kh < hkv; kh++)
        {
            auto st = cublasGemmStridedBatchedEx(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, d,
                &one, kSpan + kh * d, CUDA_R_32F, kvDim, 0, q + (long long)kh * g * d, CUDA_R_32F, hq * d, d,
                &zero, e->scores, CUDA_R_32F, n, strideS, g, ct, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
            if (e->blockSel)
                launch(attn_seg_softmax_kernel<true>, dim3(rows, g), 256, 0, e->stream, e->scores, segM, segS, rows, n, from, pos0,
                    scale, softcap, window, hq, kh * g, e->reach, BlockMask{ e->blockSel, e->selTopK, e->selRatio });
            else
                launch(attn_seg_softmax_kernel<false>, dim3(rows, g), 256, 0, e->stream, e->scores, segM, segS, rows, n, from, pos0,
                    scale, softcap, window, hq, kh * g, e->reach, BlockMask{});
            st = cublasGemmStridedBatchedEx(e->blas, CUBLAS_OP_N, CUBLAS_OP_N, d, rows, n,
                &one, vSpan + kh * d, CUDA_R_32F, kvDim, 0, e->scores, CUDA_R_32F, n, strideS,
                &zero, tmp + (long long)kh * g * d, CUDA_R_32F, hq * d, d, g, ct, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
        }
        launch(attn_seg_merge_kernel, dim3(hq, rows), d < 128 ? 64 : 128, 0, e->stream, out, tmp, runM, runS, segM, segS,
            hq, d, s0 == 0 ? 1 : 0, s0 + SEG_KEYS >= keys ? 1 : 0);
    }
    if (gate)
    {
        long long count = (long long)rows * hq * d;
        launch(attn_gate_kernel, (unsigned)((count + 255) / 256), 256, 0, e->stream, out, gate, count);
    }
    return ok(cudaGetLastError());
}

// ── prompt attention, fused (flash) ────────────────────────────────────────
//
// One block per (query head, 64 query rows): the rows' queries (times the
// score scale) as FP16 in shared memory, then keys and values FA_KT at a
// time, loaded while the tile before is in use. Each of the 4 warps takes 16
// rows: S = Q·Kᵀ on the tensor cores (FP16 in, f32 out), the mask and an
// online softmax in registers, then O += P·V from the same registers. The
// scores never reach memory, and nothing is widened: an FP16 cache's rows are
// copied into shared memory as they are; an f32 row is rounded to FP16 as it
// loads. Same masks as the GEMM path (causal, window, softcap, a block list:
// each row's listed blocks as a bitmap, fa_bits_kernel); NVFP4 rows and a
// reach still go through the GEMMs.

// CUDA only for now: on HIP flash_prefill declines and the GEMMs run.
#if !defined(AMQL_HIP)

constexpr int FA_QT = 64;   // query rows per block (16 per warp)
constexpr int FA_KT = 32;   // keys per tile

static bool flash_attention_off()
{
    static int off = -1;
    if (off < 0) { const char* v = getenv("AMQE_FLASH_ATTN"); off = v && v[0] == '0' ? 1 : 0; }
    return off == 1;
}

__device__ __forceinline__ unsigned int fa_pair(const __half* p) { return *reinterpret_cast<const unsigned int*>(p); }

// The B fragments of two adjacent n-tiles of V (keys k0.., dims n0..n0+15),
// from V held [key][dim]: ldmatrix's transposing load.
__device__ __forceinline__ void fa_load_v(const __half* sV, int ld, int k0, int n0, unsigned int* b)
{
    const int lane = threadIdx.x & 31;
    const __half* p = sV + (k0 + (lane & 7) + ((lane >> 3) & 1) * 8) * ld + n0 + (lane >> 4) * 8;
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(a));
}

// Keys kt..kt+FA_KT-1 of one KV head into sK and sV ([key][D + 8] FP16); keys
// past last are zeros. FP16 rows by cp.async, others through registers.
template <int D, bool FP4>
__device__ __forceinline__ void fa_load_kv(__half* sK, __half* sV, const float* kCache, const float* vCache,
    int kt, int last, int kvh, int kvDim, int exact, bool vec)
{
    constexpr int LD = D + 8;
    const bool f16 = FP4 && vec && ex_f16(exact) && kt + FA_KT <= ex_rows(exact);
    if (f16)
    {
        const __half* kh = reinterpret_cast<const __half*>(kCache);
        const __half* vh = reinterpret_cast<const __half*>(vCache);
        for (int i = threadIdx.x; i < FA_KT * D / 8; i += blockDim.x)
        {
            int j = i / (D / 8), c = (i % (D / 8)) * 8;
            int key = kt + j;
            __half* dk = sK + j * LD + c;
            __half* dv = sV + j * LD + c;
            if (key <= last)
            {
                long long src = (long long)key * kvDim + kvh * D + c;
                amql_cp_async16(dk, kh + src);
                amql_cp_async16(dv, vh + src);
            }
            else
            {
                *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
            }
        }
    }
    else
    {
        for (int i = threadIdx.x; i < FA_KT * D / 2; i += blockDim.x)
        {
            int j = i / (D / 2), c = (i % (D / 2)) * 2;
            int key = kt + j;
            unsigned int kb = 0u, vb = 0u;
            if (key <= last)
            {
                int col = kvh * D + c;
                if constexpr (!FP4)
                {
                    float2 kf = *reinterpret_cast<const float2*>(kCache + (long long)key * kvDim + col);
                    float2 vf = *reinterpret_cast<const float2*>(vCache + (long long)key * kvDim + col);
                    kb = half2_bits(kf.x, kf.y);
                    vb = half2_bits(vf.x, vf.y);
                }
                else
                {
                    kb = half2_bits(kv_at<FP4>(kCache, key, col, kvDim, D, exact), kv_at<FP4>(kCache, key, col + 1, kvDim, D, exact));
                    vb = half2_bits(kv_at<FP4>(vCache, key, col, kvDim, D, exact), kv_at<FP4>(vCache, key, col + 1, kvDim, D, exact));
                }
            }
            *reinterpret_cast<unsigned int*>(sK + j * LD + c) = kb;
            *reinterpret_cast<unsigned int*>(sV + j * LD + c) = vb;
        }
    }
}

// A block list ([rows x topK] block indices, -1 unused) as one bitmap per row
// of nbWords words.
__global__ void fa_bits_kernel(const int* sel, int topK, unsigned* bits, int nbWords)
{
    pdl_enter();
    int r = blockIdx.x;
    unsigned* row = bits + (long long)r * nbWords;
    for (int w = threadIdx.x; w < nbWords; w += blockDim.x) row[w] = 0u;
    __syncthreads();
    const int* s = sel + (long long)r * topK;
    for (int t = threadIdx.x; t < topK; t += blockDim.x)
    {
        int b = s[t];
        if (b >= 0 && b < nbWords * 32) atomicOr(&row[b >> 5], 1u << (b & 31));
    }
}

template <int D, bool FP4, bool SEL>
__global__ void __launch_bounds__(128) flash_prefill_kernel(const float* q, const float* kCache, const float* vCache,
    const float* gate, float* out, int pos0, int rows, int hq, int hkv, float scale, float softcap, int window,
    int exact, int stages, int vec, const unsigned* bits, int nbWords, int shift)
{
    pdl_enter();
    constexpr int LD = D + 8;
    constexpr int NT = D / 8;              // n-tiles of the output
    constexpr int ST = FA_KT / 8;          // n-tiles of a score tile
    constexpr float LOG2E = 1.4426950408889634f;
    extern __shared__ __align__(16) unsigned char fa_smem[];
    __half* sQ = reinterpret_cast<__half*>(fa_smem);
    __half* sKV = sQ + FA_QT * LD;         // stage s: K at sKV + 2s·KT·LD, V after it
    const int h = blockIdx.x, kvh = h / (hq / hkv), kvDim = hkv * D;
    const int t0 = blockIdx.y * FA_QT;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int lastRow = min(t0 + FA_QT, rows) - 1;
    const int maxQ = pos0 + lastRow, minQ = pos0 + t0;
    int kFirst = window > 0 ? max(0, minQ - window + 1) : 0;
    kFirst -= kFirst % FA_KT;

    for (int i = threadIdx.x; i < FA_QT * D / 2; i += blockDim.x)
    {
        int r = i / (D / 2), c = (i % (D / 2)) * 2;
        float2 v = make_float2(0.f, 0.f);
        if (t0 + r < rows) v = *reinterpret_cast<const float2*>(q + ((long long)(t0 + r) * hq + h) * D + c);
        *reinterpret_cast<unsigned int*>(sQ + r * LD + c) = half2_bits(v.x * scale, v.y * scale);
    }

    // This warp's rows: positions wLo..wHi (rows past the chunk see every key
    // up to maxQ and are never written).
    const int wLo = minQ + warp * 16, wHi = min(wLo + 15, maxQ);
    const int qLo = wLo + g, qHi = wLo + g + 8;
    float o[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float mLo = -INFINITY, mHi = -INFINITY, lLo = 0.f, lHi = 0.f;

    int it = 0;
    for (int kt = kFirst; kt <= maxQ; kt += FA_KT, it++)
    {
        int buf = stages == 2 ? (it & 1) : 0;
        __half* sK = sKV + (size_t)buf * 2 * FA_KT * LD;
        __half* sV = sK + FA_KT * LD;
        if (stages == 1 || it == 0)
        {
            fa_load_kv<D, FP4>(sK, sV, kCache, vCache, kt, maxQ, kvh, kvDim, exact, vec != 0);
            AMQL_CP_ASYNC_COMMIT();
        }
        if (stages == 2 && kt + FA_KT <= maxQ)
        {
            __half* nK = sKV + (size_t)(buf ^ 1) * 2 * FA_KT * LD;
            fa_load_kv<D, FP4>(nK, nK + FA_KT * LD, kCache, vCache, kt + FA_KT, maxQ, kvh, kvDim, exact, vec != 0);
            AMQL_CP_ASYNC_COMMIT();
            AMQL_CP_ASYNC_WAIT(1);
        }
        else
        {
            AMQL_CP_ASYNC_WAIT(0);
        }
        __syncthreads();

        // Warp-uniform: a tile wholly after this warp's rows, or wholly before
        // their window, adds nothing.
        bool skip = t0 + warp * 16 >= rows || kt > wHi || (window > 0 && kt + FA_KT - 1 <= wLo - window);
        // Under a block list: the tile's blocks (block size 1 << shift) of this
        // thread's two rows, from two bitmap words (bit i is block w0·32 + i),
        // and a key's block is seen when listed or past the row's complete ones.
        // Most tiles of a long span are listed by none of the warp's rows.
        unsigned long long selLo = 0ull, selHi = 0ull;
        int nbLo = 0, nbHi = 0;
        const int w0 = (kt >> shift) >> 5;
        if constexpr (SEL)
        {
            int rLo = t0 + warp * 16 + g, rHi = rLo + 8;
            nbLo = (qLo + 1) >> shift;
            nbHi = (qHi + 1) >> shift;
            if (!skip)
            {
                auto words = [&](int r) {
                    const unsigned* row = bits + (long long)r * nbWords;
                    unsigned long long lo = __ldg(row + w0);
                    unsigned long long hi = w0 + 1 < nbWords ? __ldg(row + w0 + 1) : 0u;
                    return lo | (hi << 32);
                };
                if (rLo < rows) selLo = words(rLo);
                if (rHi < rows) selHi = words(rHi);
            }
            int b0 = (kt >> shift) - (w0 << 5), b1 = ((kt + FA_KT - 1) >> shift) - (w0 << 5);
            auto seen = [&](unsigned long long sel, int nb, int r, int qp) {
                if (r >= rows || kt > qp) return false;
                if (kt + FA_KT - 1 >= (nb << shift)) return true;   // reaches the row's tail
                unsigned long long span = (b1 - b0 >= 63 ? ~0ull : ((2ull << (b1 - b0)) - 1ull)) << b0;
                return (sel & span) != 0ull;
            };
            int rLoV = t0 + warp * 16 + g;
            bool vis = !skip && (seen(selLo, nbLo, rLoV, qLo) || seen(selHi, nbHi, rLoV + 8, qHi));
            skip = skip || !__any_sync(0xffffffffu, vis);
        }
        if (!skip)
        {
            float s[ST][4];
            #pragma unroll
            for (int n = 0; n < ST; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
            const __half* qa = sQ + (warp * 16 + g) * LD + 2 * t;
            #pragma unroll
            for (int k0 = 0; k0 < D; k0 += 16)
            {
                unsigned int a[4] = { fa_pair(qa + k0), fa_pair(qa + 8 * LD + k0), fa_pair(qa + k0 + 8), fa_pair(qa + 8 * LD + k0 + 8) };
                #pragma unroll
                for (int n = 0; n < ST; n++)
                {
                    const __half* kb = sK + (n * 8 + g) * LD + k0 + 2 * t;
                    mma16816(s[n], a, fa_pair(kb), fa_pair(kb + 8));
                }
            }
            // Mask, softcap and the running maximum, in base 2.
            float tLo = -INFINITY, tHi = -INFINITY;
            #pragma unroll
            for (int n = 0; n < ST; n++)
            {
                #pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    int key = kt + n * 8 + 2 * t + (e & 1);
                    int qp = e < 2 ? qLo : qHi;
                    bool masked = key > qp || (window > 0 && qp - key >= window);
                    if constexpr (SEL)
                    {
                        int b = key >> shift;
                        unsigned long long sel = e < 2 ? selLo : selHi;
                        masked = masked || (b < (e < 2 ? nbLo : nbHi) && !((sel >> (b - (w0 << 5))) & 1ull));
                    }
                    float v = masked ? -INFINITY : softcapped(s[n][e], softcap) * LOG2E;
                    s[n][e] = v;
                    if (e < 2) tLo = fmaxf(tLo, v); else tHi = fmaxf(tHi, v);
                }
            }
            tLo = fmaxf(tLo, __shfl_xor_sync(0xffffffffu, tLo, 1));
            tLo = fmaxf(tLo, __shfl_xor_sync(0xffffffffu, tLo, 2));
            tHi = fmaxf(tHi, __shfl_xor_sync(0xffffffffu, tHi, 1));
            tHi = fmaxf(tHi, __shfl_xor_sync(0xffffffffu, tHi, 2));
            float nLo = fmaxf(mLo, tLo), nHi = fmaxf(mHi, tHi);
            float uLo = nLo == -INFINITY ? 0.f : nLo, uHi = nHi == -INFINITY ? 0.f : nHi;
            float cLo = exp2f(mLo - uLo), cHi = exp2f(mHi - uHi);
            mLo = nLo; mHi = nHi;
            float sumLo = 0.f, sumHi = 0.f;
            #pragma unroll
            for (int n = 0; n < ST; n++)
            {
                s[n][0] = exp2f(s[n][0] - uLo); s[n][1] = exp2f(s[n][1] - uLo);
                s[n][2] = exp2f(s[n][2] - uHi); s[n][3] = exp2f(s[n][3] - uHi);
                sumLo += s[n][0] + s[n][1];
                sumHi += s[n][2] + s[n][3];
            }
            lLo = lLo * cLo + sumLo;
            lHi = lHi * cHi + sumHi;
            #pragma unroll
            for (int n = 0; n < NT; n++) { o[n][0] *= cLo; o[n][1] *= cLo; o[n][2] *= cHi; o[n][3] *= cHi; }
            // O += P·V: P's accumulator layout is the A fragment's, 16 keys at a time.
            #pragma unroll
            for (int kk = 0; kk < FA_KT / 16; kk++)
            {
                unsigned int a[4] = { half2_bits(s[2 * kk][0], s[2 * kk][1]), half2_bits(s[2 * kk][2], s[2 * kk][3]),
                                      half2_bits(s[2 * kk + 1][0], s[2 * kk + 1][1]), half2_bits(s[2 * kk + 1][2], s[2 * kk + 1][3]) };
                #pragma unroll
                for (int np = 0; np < NT / 2; np++)
                {
                    unsigned int b[4];
                    fa_load_v(sV, LD, kk * 16, np * 16, b);
                    mma16816(o[2 * np], a, b[0], b[1]);
                    mma16816(o[2 * np + 1], a, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    lLo += __shfl_xor_sync(0xffffffffu, lLo, 1);
    lLo += __shfl_xor_sync(0xffffffffu, lLo, 2);
    lHi += __shfl_xor_sync(0xffffffffu, lHi, 1);
    lHi += __shfl_xor_sync(0xffffffffu, lHi, 2);
    float iLo = lLo > 0.f ? 1.f / lLo : 0.f, iHi = lHi > 0.f ? 1.f / lHi : 0.f;
    int rLo = t0 + warp * 16 + g, rHi = rLo + 8;
    #pragma unroll
    for (int n = 0; n < NT; n++)
    {
        int c = n * 8 + 2 * t;
        if (rLo < rows)
        {
            long long at = ((long long)rLo * hq + h) * D + c;
            float2 v = make_float2(o[n][0] * iLo, o[n][1] * iLo);
            if (gate) { v.x *= sigmoidf_(gate[at]); v.y *= sigmoidf_(gate[at + 1]); }
            *reinterpret_cast<float2*>(out + at) = v;
        }
        if (rHi < rows)
        {
            long long at = ((long long)rHi * hq + h) * D + c;
            float2 v = make_float2(o[n][2] * iHi, o[n][3] * iHi);
            if (gate) { v.x *= sigmoidf_(gate[at]); v.y *= sigmoidf_(gate[at + 1]); }
            *reinterpret_cast<float2*>(out + at) = v;
        }
    }
}

template <int D, bool FP4, bool SEL>
static int launch_flash_prefill(Engine* e, const float* q, const float* kCache, const float* vCache, const float* gate,
    float* out, int pos0, int rows, int hq, int hkv, float scale, float softcap, int window, int exact)
{
    constexpr int LD = D + 8;
    static int stages = -1;
    if (stages < 0)
    {
        int dev = 0, optin = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        stages = 0;
        for (int s = 2; s >= 1 && stages == 0; s--)
        {
            size_t bytes = (size_t)(FA_QT * LD + 2 * s * FA_KT * LD) * sizeof(__half);
            if ((int)bytes <= optin &&
                cudaFuncSetAttribute(flash_prefill_kernel<D, FP4, SEL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess)
                stages = s;
        }
        cudaGetLastError();
    }
    if (stages == 0) return -200;
    size_t smem = (size_t)(FA_QT * LD + 2 * stages * FA_KT * LD) * sizeof(__half);
    // FP16 rows go by 16-byte copies when every row starts 16-byte aligned.
    int vec = (((uintptr_t)kCache | (uintptr_t)vCache) & 15) == 0 && (hkv * D) % 8 == 0 ? 1 : 0;
    // A block list as bitmaps, in the scores scratch (this path keeps no scores).
    unsigned* bits = nullptr;
    int nbWords = 0, shift = 0;
    if constexpr (SEL)
    {
        while ((1 << shift) < e->selRatio) shift++;
        nbWords = ((pos0 + rows) >> shift) / 32 + 2;
        size_t need = (size_t)rows * nbWords;
        if (need > e->scoresElems)
        {
            if (e->scores)
            {
                cudaStreamSynchronize(e->stream);
                cudaFree(e->scores);
            }
            e->scores = nullptr;
            e->scoresElems = 0;
            if (cudaMalloc(&e->scores, need * sizeof(float)) != cudaSuccess) return -200;
            e->scoresElems = need;
        }
        bits = reinterpret_cast<unsigned*>(e->scores);
        launch(fa_bits_kernel, rows, 256, 0, e->stream, e->blockSel, e->selTopK, bits, nbWords);
    }
    dim3 grid(hq, (rows + FA_QT - 1) / FA_QT);
    launch(flash_prefill_kernel<D, FP4, SEL>, grid, 128, smem, e->stream, q, kCache, vCache, gate, out, pos0, rows, hq, hkv,
        scale, softcap, window, exact, stages, vec, (const unsigned*)bits, nbWords, shift);
    return ok(cudaGetLastError());
}

// -200: not a shape or mode this path takes (the GEMMs then run).
template <int D>
static int flash_prefill_d(Engine* e, bool fp4, bool sel, const float* q, const float* kCache, const float* vCache, const float* gate,
    float* out, int pos0, int rows, int hq, int hkv, float scale, float softcap, int window, int exact)
{
    if (fp4)
        return sel ? launch_flash_prefill<D, true, true>(e, q, kCache, vCache, gate, out, pos0, rows, hq, hkv, scale, softcap, window, exact)
                   : launch_flash_prefill<D, true, false>(e, q, kCache, vCache, gate, out, pos0, rows, hq, hkv, scale, softcap, window, exact);
    return sel ? launch_flash_prefill<D, false, true>(e, q, kCache, vCache, gate, out, pos0, rows, hq, hkv, scale, softcap, window, exact)
               : launch_flash_prefill<D, false, false>(e, q, kCache, vCache, gate, out, pos0, rows, hq, hkv, scale, softcap, window, exact);
}

#endif   // !AMQL_HIP

static int flash_prefill(Engine* e, const float* q, const float* kCache, const float* vCache, const float* gate,
    float* out, int pos0, int rows, int hq, int hkv, int d, float scale, float softcap, int window, int exact)
{
#if defined(AMQL_HIP)
    return -200;
#else
    if (flash_attention_off() || e->prefillF32 || e->reach) return -200;
    bool fp4 = e->kvFp4 != 0, sel = e->blockSel != nullptr;
    if (sel && (e->selRatio < 1 || e->selRatio > 32 || (e->selRatio & (e->selRatio - 1)) != 0 || e->selTopK < 1)) return -200;   // power-of-two blocks
    // Of the NVFP4 layouts, only a span of FP16 rows (the FP16 format): NVFP4
    // rows would be decoded a value at a time here, not yet measured.
    if (fp4 && !(ex_f16(exact) && ex_rows(exact) >= pos0 + rows)) return -200;
    if (!fp4 && (((uintptr_t)kCache | (uintptr_t)vCache) & 7) != 0) return -200;   // f32 rows load in pairs
    switch (d)
    {
        case 64:  return flash_prefill_d<64>(e, fp4, sel, q, kCache, vCache, gate, out, pos0, rows, hq, hkv, scale, softcap, window, exact);
        case 128: return flash_prefill_d<128>(e, fp4, sel, q, kCache, vCache, gate, out, pos0, rows, hq, hkv, scale, softcap, window, exact);
        case 256: return flash_prefill_d<256>(e, fp4, sel, q, kCache, vCache, gate, out, pos0, rows, hq, hkv, scale, softcap, window, exact);
        default:  return -200;
    }
#endif
}

/// Prompt attention through cuBLAS; pos0 is the chunk's first position (the
/// host's copy of the device counter). A span whose scores would pass the
/// scratch budget runs in segments. Returns -200 when there is no memory for
/// those either, and the caller falls back to amqe_attention.
AMQE_EXPORT int amqe_attention_rows(Engine* e, const float* q, const float* kCache, const float* vCache,
    const float* gate, float* out, int pos0, int rows, int hq, int hkv, int d,
    float scale, float softcap, int window, int exact)
{ AMQL_BIND_DEVICE();
    if (rows <= 0 || hkv <= 0 || hq % hkv != 0) return -100;
    int g = hq / hkv;
    int kvDim = hkv * d;
    int last = pos0 + rows - 1;
    if (e->blockSel && (last + 1) / e->selRatio > SEL_BLOCKS_MAX) return -100;
    {
        int rc = flash_prefill(e, q, kCache, vCache, gate, out, pos0, rows, hq, hkv, d, scale, softcap, window, exact);
        if (rc != -200) return rc;
    }
    int kStart = window > 0 ? max(0, pos0 - window + 1) : 0;
    int keys = last + 1 - kStart;
    size_t need = (size_t)g * rows * keys;
    // Past a budget (32K keys for a group of 4 heads, or for a widened
    // 1,024-wide cache) the span runs in segments.
    size_t widened = e->kvFp4 ? (size_t)2 * keys * kvDim : 0;
    size_t largest = need > widened ? need : widened;
    if (largest * sizeof(float) > ROWS_BUDGET)
        return attention_rows_segmented(e, q, kCache, vCache, gate, out, pos0, rows, hq, hkv, d, scale, softcap, window, exact, kStart, keys);
    if (need > e->scoresElems)
    {
        if (e->scores) cudaFree(e->scores);
        e->scores = nullptr;
        e->scoresElems = 0;
        if (cudaMalloc(&e->scores, need * sizeof(float)) != cudaSuccess) return -2;
        e->scoresElems = need;
    }
    // The span as f32 in the scratch (attention_span), then the GEMMs over it.
    const float* kSpan = nullptr;
    const float* vSpan = nullptr;
    if (attention_span(e, kCache, vCache, kStart, keys, kvDim, d, g, exact, &kSpan, &vSpan) != 0) return -2;
    cublasComputeType_t ct = e->prefillF32 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_FAST_TF32;
    const float one = 1.f, zero = 0.f;
    long long strideS = (long long)rows * keys;
    for (int kh = 0; kh < hkv; kh++)
    {
        const float* K = kSpan + kh * d;
        const float* V = vSpan + kh * d;
        const float* Q = q + (long long)kh * g * d;
        float* O = out + (long long)kh * g * d;
        // Column-major: S[keys x rows] = K^T . Q, per head of the group.
        auto st = cublasGemmStridedBatchedEx(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, keys, rows, d,
            &one, K, CUDA_R_32F, kvDim, 0, Q, CUDA_R_32F, hq * d, d,
            &zero, e->scores, CUDA_R_32F, keys, strideS, g, ct, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
        if (e->blockSel)
            launch(attn_softmax_rows_kernel<true>, dim3(rows, g), 256, 0, e->stream, e->scores, rows, keys, kStart, pos0,
                scale, softcap, window, e->reach, BlockMask{ e->blockSel, e->selTopK, e->selRatio });
        else
            launch(attn_softmax_rows_kernel<false>, dim3(rows, g), 256, 0, e->stream, e->scores, rows, keys, kStart, pos0,
                scale, softcap, window, e->reach, BlockMask{});
        // O[d x rows] = V . P.
        st = cublasGemmStridedBatchedEx(e->blas, CUBLAS_OP_N, CUBLAS_OP_N, d, rows, keys,
            &one, V, CUDA_R_32F, kvDim, 0, e->scores, CUDA_R_32F, keys, strideS,
            &zero, O, CUDA_R_32F, hq * d, d, g, ct, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) return -(1000 + (int)st);
    }
    if (gate)
    {
        long long count = (long long)rows * hq * d;
        launch(attn_gate_kernel, (unsigned)((count + 255) / 256), 256, 0, e->stream, out, gate, count);
    }
    return ok(cudaGetLastError());
}

/// Until it is set to null: how far past its own position each row of amqe_attention_rows
/// sees ([rows]; the keys of the rows ahead are in the cache, being the same chunk's).
AMQE_EXPORT int amqe_set_reach(Engine* e, const int* reach) { AMQL_BIND_DEVICE(); e->reach = reach; return 0; }

/// Until it is set to null: each row of amqe_attention_rows sees, of the complete blocks
/// before it, only those in its list ([rows x topK] as amqe_index_select writes it), and
/// its whole tail. The span must hold at most amqe_block_list_keys() keys (-100 otherwise).
AMQE_EXPORT int amqe_set_block_list(Engine* e, const int* sel, int topK, int ratio)
{ AMQL_BIND_DEVICE();
    if (sel && (topK < 1 || ratio < 1)) return -100;
    e->blockSel = sel;
    e->selTopK = sel ? topK : 0;
    e->selRatio = sel ? ratio : 0;
    return 0;
}

/// The most positions (from 0) a block-listed amqe_attention_rows span may end at, for a ratio.
AMQE_EXPORT int amqe_block_list_keys(int ratio) { AMQL_BIND_DEVICE(); return SEL_BLOCKS_MAX * ratio; }

/// For tests: how many splits (decode) and keys (prompts) a segment takes, and
/// the scratch bytes past which a prompt runs in segments. 0 is the default.
/// Set before any sequence grows its cache: the scratch is sized by it.
AMQE_EXPORT int amqe_set_attention_segments(int splits, int keys, long long budget)
{ AMQL_BIND_DEVICE();
    SEG_SPLITS = splits > 0 ? min(splits, SEG_SPLITS_MAX) : SEG_SPLITS_MAX;
    SEG_KEYS = keys > 0 ? min(keys, SEG_KEYS_MAX) : SEG_KEYS_DEFAULT;
    ROWS_BUDGET = budget > 0 ? (size_t)budget : (size_t)1 << 28;
    return 0;
}

/// While set, every one-row attention adds the share of its attention each
/// window of amqe_attention_split_keys keys takes to out[splits], summed over
/// its heads. scratch: heads x (2 x splits + 2) floats. Null turns it off.
AMQE_EXPORT int amqe_set_attention_mass(Engine* e, float* out, float* scratch, int splits)
{ AMQL_BIND_DEVICE();
    e->massOut = out;
    e->massScratch = scratch;
    e->massSplits = out ? splits : 0;
    return 0;
}

/// part: scratch of [8 x hq x amqe_attention_part_slots(nsplit) x (d + 2)] floats
/// for the decode split; nsplit = ceil(cache capacity / SPLIT_KEYS), see
/// amqe_attention_split_keys.
AMQE_EXPORT int amqe_attention_split_keys(void) { AMQL_BIND_DEVICE(); return SPLIT_KEYS; }
AMQE_EXPORT int amqe_attention_part_slots(int nsplit)
{ AMQL_BIND_DEVICE();
    return nsplit <= SEG_SPLITS ? nsplit : SEG_SPLITS + (nsplit + SEG_SPLITS - 1) / SEG_SPLITS;
}

AMQE_EXPORT int amqe_attention(Engine* e, const float* q, const float* kCache, const float* vCache,
    const float* gate, float* out, const int* pos, int rows, int hq, int hkv, int d,
    float scale, float softcap, int window, float* part, int nsplit)
{ AMQL_BIND_DEVICE();
    if (d < 1 || (d > 256 && d != 512)) return -100;
    switch ((d + 31) / 32)
    {
#define ATTN_CASE(n) case n: return launch_attention<n>(e, q, kCache, vCache, gate, out, pos, rows, hq, hkv, scale, softcap, window, part, nsplit, d);
        ATTN_CASE(1) ATTN_CASE(2) ATTN_CASE(3) ATTN_CASE(4) ATTN_CASE(5) ATTN_CASE(6) ATTN_CASE(7) ATTN_CASE(8) ATTN_CASE(16)
#undef ATTN_CASE
        default: return -100;
    }
}

template <int DPL>
static int launch_attention_batch(Engine* e, const float* q, const float* const* kCaches, const float* const* vCaches,
    const float* gate, float* out, const int* const* poss, int batch, int hq, int hkv,
    float scale, float softcap, int window, float* part, int nsplit, int d)
{
    return e->kvFp4
        ? launch_split_attention<DPL, true>(e, q, (const float*)nullptr, (const float*)nullptr, gate, out, (const int*)nullptr, batch,
            hq, hkv, scale, softcap, window, part, nsplit, d, kCaches, vCaches, poss)
        : launch_split_attention<DPL, false>(e, q, (const float*)nullptr, (const float*)nullptr, gate, out, (const int*)nullptr, batch,
            hq, hkv, scale, softcap, window, part, nsplit, d, kCaches, vCaches, poss);
}

// One decode row for each of up to 8 sequences: row r attends over its own
// caches up to *poss[r]. nsplit covers the longest cache; a slice past a row's
// position exits at once.
AMQE_EXPORT int amqe_attention_batch(Engine* e, const float* q, const float* const* kCaches, const float* const* vCaches,
    const float* gate, float* out, const int* const* poss, int batch, int hq, int hkv, int d,
    float scale, float softcap, int window, float* part, int nsplit)
{ AMQL_BIND_DEVICE();
    if (d < 1 || (d > 256 && d != 512) || batch < 1 || batch > 8) return -100;
    switch ((d + 31) / 32)
    {
#define ATTN_CASE(n) case n: return launch_attention_batch<n>(e, q, kCaches, vCaches, gate, out, poss, batch, hq, hkv, scale, softcap, window, part, nsplit, d);
        ATTN_CASE(1) ATTN_CASE(2) ATTN_CASE(3) ATTN_CASE(4) ATTN_CASE(5) ATTN_CASE(6) ATTN_CASE(7) ATTN_CASE(8) ATTN_CASE(16)
#undef ATTN_CASE
        default: return -100;
    }
}

// ── Gated DeltaNet ─────────────────────────────────────────────────────────

// Depthwise causal conv + SiLU over the qkv stream. history[c·(K−1) + i] is
// the input i + 1 steps before row 0. Many rows: every (row, channel) at
// once, then the history advances in a second pass (a few rows go through
// gdn_conv_prep_kernel instead).
__global__ void gdn_conv_rows_kernel(const float* proj, int ldp, int rows, int channels, const float* w, int kernel,
    const float* history, float* out)
{
    pdl_enter();
    long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (idx >= (long long)rows * channels) return;
    int r = (int)(idx / channels), c = (int)(idx % channels);
    int hl = kernel - 1;
    float acc = 0.f;
    for (int i = 0; i < kernel; i++)
    {
        int p = r - hl + i;
        float x = p >= 0 ? proj[(long long)p * ldp + c] : history[(long long)c * hl + (-p - 1)];
        acc += w[(long long)c * kernel + i] * x;
    }
    out[idx] = silu(acc);
}

__global__ void gdn_conv_advance_kernel(const float* proj, int ldp, int rows, int channels, int kernel, float* history)
{
    pdl_enter();   // the conv before it still reads the history this overwrites
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    int hl = kernel - 1;
    // New entry i is the input i + 1 steps before the next row: row rows-1-i,
    // or an older history entry when the batch is shorter than the window.
    for (int i = hl - 1; i >= 0; i--)
    {
        int p = rows - 1 - i;
        history[(long long)c * hl + i] = p >= 0 ? proj[(long long)p * ldp + c] : history[(long long)c * hl + (i - rows)];
    }
}

// A few rows (decode): the conv, the q/k L2 norm and decay/β in one launch.
// Blocks are KD channels wide, so each q or k block is exactly one key
// head and normalises its own outputs; the last block computes decay and β.
__global__ void gdn_conv_prep_kernel(const float* proj, int ldp, int rows, int channels, int keyDim, int nk,
    const float* w, int kernel, float* history, float* conv, float* qk,
    int bOff, int aOff, int nv, const float* aLog, const float* dtBias, float* gb, float* histSnap)
{
    pdl_enter();
    __shared__ float red[32];
    if (blockIdx.x == gridDim.x - 1)
    {
        for (int i = threadIdx.x; i < rows * nv; i += blockDim.x)
        {
            int r = i / nv, v = i % nv;
            const float* pr = proj + (long long)r * ldp;
            float x = pr[aOff + v] + dtBias[v];
            float sp = x > 20.f ? x : log1pf(expf(x));
            gb[(long long)r * 2 * nv + v] = expf(-expf(aLog[v]) * sp);
            gb[(long long)r * 2 * nv + nv + v] = sigmoidf_(pr[bOff + v]);
        }
        return;
    }
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    bool live = c < channels;
    bool isQk = blockIdx.x < 2 * nk;   // block-uniform
    int hl = kernel - 1;
    float hist[8];
    float wc[9];
    if (live)
    {
        for (int i = 0; i < hl; i++) hist[i] = history[(long long)c * hl + i];
        for (int i = 0; i < kernel; i++) wc[i] = w[(long long)c * kernel + i];
    }
    for (int r = 0; r < rows; r++)
    {
        float y = 0.f, x = 0.f;
        if (live)
        {
            x = proj[(long long)r * ldp + c];
            float acc = 0.f;
            for (int i = 0; i < hl; i++) acc += wc[i] * hist[hl - 1 - i];
            acc += wc[hl] * x;
            y = silu(acc);
            conv[(long long)r * channels + c] = y;
            for (int i = hl - 1; i >= 1; i--) hist[i] = hist[i - 1];
            if (hl > 0) hist[0] = x;
            // The history after row r, for a verify that keeps only rows 0..r.
            if (histSnap && r < rows - 1)
                for (int i = 0; i < hl; i++) histSnap[((long long)r * channels + c) * hl + i] = hist[i];
        }
        if (isQk)
        {
            float ss = block_sum(y * y, red);
            qk[(long long)r * 2 * keyDim + c] = y * rsqrtf(ss + 1e-6f);
        }
    }
    if (live)
        for (int i = 0; i < hl; i++) history[(long long)c * hl + i] = hist[i];
}

// Per (row, key head): q and k L2-normalised (eps 1e-6) into qk [rows,
// 2·keyDim]; per (row, value head): decay exp(g), g = −exp(A_log)·
// softplus(a + dt_bias), and β = sigmoid(b) into gb [rows, 2·nv]. With
// logDecay, g itself instead of exp(g) (the chunked recurrence's input).
__global__ void gdn_prep_kernel(const float* conv, int keyDim, int convDim, int kd,
    const float* proj, int ldp, int bOff, int aOff, int nv,
    const float* aLog, const float* dtBias, float* qk, float* gb, int logDecay)
{
    pdl_enter();
    __shared__ float red[32];
    int r = blockIdx.x, kh = blockIdx.y;
    const float* cr = conv + (long long)r * convDim;
    float qss = 0.f, kss = 0.f;
    for (int i = threadIdx.x; i < kd; i += blockDim.x)
    {
        float qv = cr[kh * kd + i], kv = cr[keyDim + kh * kd + i];
        qss += qv * qv; kss += kv * kv;
    }
    qss = block_sum(qss, red);
    kss = block_sum(kss, red);
    float qInv = rsqrtf(qss + 1e-6f);
    float kInv = rsqrtf(kss + 1e-6f);
    float* out = qk + (long long)r * 2 * keyDim;
    for (int i = threadIdx.x; i < kd; i += blockDim.x)
    {
        out[kh * kd + i] = cr[kh * kd + i] * qInv;
        out[keyDim + kh * kd + i] = cr[keyDim + kh * kd + i] * kInv;
    }
    if (kh == 0)
    {
        const float* pr = proj + (long long)r * ldp;
        for (int v = threadIdx.x; v < nv; v += blockDim.x)
        {
            float x = pr[aOff + v] + dtBias[v];
            float sp = x > 20.f ? x : log1pf(expf(x));
            float g = -expf(aLog[v]) * sp;
            gb[(long long)r * 2 * nv + v] = logDecay ? g : expf(g);
            gb[(long long)r * 2 * nv + nv + v] = sigmoidf_(pr[bOff + v]);
        }
    }
}

// The recurrence over every row, sequential in position: block (head, 32
// value columns); four lanes share a column, each holding a quarter of its
// key rows of the state in registers, so no barrier sits inside the loop.
//   S ← decay·S;  δ = β·(v − Sᵀk);  S ← S + k ⊗ δ;  o = Sᵀq / √K
template <int KD>
__global__ void __launch_bounds__(128) gdn_scan_kernel(const float* conv, const float* qk, const float* gb,
    int rows, int keyDim, int convDim, int nk, int nv, int vd, float* state, float* out, int valueDim)
{
    pdl_enter();
    constexpr int KP = KD / 4;
    int h = blockIdx.x;
    int col = blockIdx.y * 32 + (threadIdx.x >> 2);
    int part = threadIdx.x & 3;
    int kh = h / (nv / nk);
    float S[KP];
    float* st = state + (long long)h * KD * vd;
    #pragma unroll
    for (int i = 0; i < KP; i++) S[i] = st[(long long)(part * KP + i) * vd + col];
    const float qScale = rsqrtf((float)KD);

    for (int r = 0; r < rows; r++)
    {
        const float* qr = qk + (long long)r * 2 * keyDim + kh * KD + part * KP;
        const float* kr = qr + keyDim;
        float decay = gb[(long long)r * 2 * nv + h];
        float beta = gb[(long long)r * 2 * nv + nv + h];
        float v = conv[(long long)r * convDim + 2 * keyDim + h * vd + col];
        float kv[KP], qv[KP];
        #pragma unroll
        for (int i = 0; i < KP; i += 4)
        {
            float4 a = *reinterpret_cast<const float4*>(kr + i);
            float4 b = *reinterpret_cast<const float4*>(qr + i);
            kv[i] = a.x; kv[i + 1] = a.y; kv[i + 2] = a.z; kv[i + 3] = a.w;
            qv[i] = b.x; qv[i + 1] = b.y; qv[i + 2] = b.z; qv[i + 3] = b.w;
        }
        float m0 = 0.f, m1 = 0.f;
        #pragma unroll
        for (int i = 0; i < KP; i += 2)
        {
            S[i] *= decay; S[i + 1] *= decay;
            m0 = fmaf(S[i], kv[i], m0);
            m1 = fmaf(S[i + 1], kv[i + 1], m1);
        }
        float kvMem = m0 + m1;
        kvMem += __shfl_xor_sync(0xffffffffu, kvMem, 1);
        kvMem += __shfl_xor_sync(0xffffffffu, kvMem, 2);
        float delta = (v - kvMem) * beta;
        float o0 = 0.f, o1 = 0.f;
        #pragma unroll
        for (int i = 0; i < KP; i += 2)
        {
            S[i] = fmaf(kv[i], delta, S[i]);
            S[i + 1] = fmaf(kv[i + 1], delta, S[i + 1]);
            o0 = fmaf(S[i], qv[i], o0);
            o1 = fmaf(S[i + 1], qv[i + 1], o1);
        }
        float o = o0 + o1;
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        o *= qScale;
        if (part == 0) out[(long long)r * valueDim + h * vd + col] = o;
    }
    #pragma unroll
    for (int i = 0; i < KP; i++) st[(long long)(part * KP + i) * vd + col] = S[i];
}

// A few rows (decode, a verify): the recurrence with the z-gated RMSNorm in it, one block a head.
// Every row's q, k, v and gate are staged in shared memory at the start, so no row waits on
// global memory, and the rows' z-gated RMS norms, which nothing in the recurrence reads, are
// formed together after the last row: one set of barriers for the pass, not one a row. Every
// sum keeps its order, so each value is the same bits at any row count (a verify's rows match one-row steps).
static_assert(kGdnFewRows == 8, "amqe_gdn takes 8 rows");
struct GdnFewArgs
{
    const float* conv; const float* qk; const float* gb;
    int rows, keyDim, convDim, nk, nv, vd;
    float* state; float* out; int valueDim;
    const float* proj; int ldp, zOff;
    const float* normW; float normEps; float* stateSnap; int gateAct;
};

template <int KD>
__global__ void __launch_bounds__(512) gdn_scan_few_kernel(GdnFewArgs a)
{
    pdl_enter();
    constexpr int KP = KD / 4, VM = 128;             // the launch's vd * 4 <= 512
    __shared__ float4 ks[kGdnFewRows][KP], qs[kGdnFewRows][KP];
    __shared__ float vs[kGdnFewRows][VM], os[kGdnFewRows][VM], sums[kGdnFewRows][32], db[kGdnFewRows][2];
    const int rows = a.rows, vd = a.vd, nv = a.nv;
    const int h = blockIdx.x, col = threadIdx.x >> 2, part = threadIdx.x & 3;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int kh = h / (nv / a.nk);
    for (int i = threadIdx.x; i < rows * KP; i += blockDim.x)
    {
        const int r = i / KP, c = i % KP;
        const float* qr = a.qk + (long long)r * 2 * a.keyDim + kh * KD;
        ks[r][c] = reinterpret_cast<const float4*>(qr + a.keyDim)[c];
        qs[r][c] = reinterpret_cast<const float4*>(qr)[c];
    }
    for (int i = threadIdx.x; i < rows * vd; i += blockDim.x)
    {
        const int r = i / vd, c = i % vd;
        vs[r][c] = a.conv[(long long)r * a.convDim + 2 * a.keyDim + h * vd + c];
    }
    if (threadIdx.x < 2 * rows) db[threadIdx.x >> 1][threadIdx.x & 1] = a.gb[(long long)(threadIdx.x >> 1) * 2 * nv + (threadIdx.x & 1) * nv + h];
    float S[KP];
    float* st = a.state + (long long)h * KD * vd;
    #pragma unroll
    for (int i = 0; i < KP; i++) S[i] = st[(long long)(part * KP + i) * vd + col];
    const float qScale = rsqrtf((float)KD);
    __syncthreads();
    // For a verify that keeps only some of its rows: the state before them, and what each row does to
    // it (its key, its decay and, below, its Δ). amqe_gdn_restore works a kept row's state out from those.
    float* deltas = nullptr;
    if (a.stateSnap && rows > 1)
    {
        float* sn = a.stateSnap + (long long)h * KD * vd;
        #pragma unroll
        for (int i = 0; i < KP; i++) sn[(long long)(part * KP + i) * vd + col] = S[i];
        const GdnSnap at{ a.nk, nv, KD, vd };
        deltas = a.stateSnap + at.deltas();
        if (h % (nv / a.nk) == 0)
            for (int i = threadIdx.x; i < rows * KP; i += blockDim.x)
                reinterpret_cast<float4*>(a.stateSnap + at.keys() + (long long)(i / KP) * a.keyDim + kh * KD)[i % KP] = ks[i / KP][i % KP];
        if (threadIdx.x < rows) a.stateSnap[at.decays() + (long long)threadIdx.x * nv + h] = db[threadIdx.x][0];
    }
    for (int r = 0; r < rows; r++)
    {
        const float decay = db[r][0], beta = db[r][1];
        float kv[KP];
        #pragma unroll
        for (int i = 0; i < KP; i += 4)
        {
            const float4 x = ks[r][(part * KP + i) >> 2];
            kv[i] = x.x; kv[i + 1] = x.y; kv[i + 2] = x.z; kv[i + 3] = x.w;
        }
        float m0 = 0.f, m1 = 0.f;
        #pragma unroll
        for (int i = 0; i < KP; i += 2)
        {
            S[i] *= decay; S[i + 1] *= decay;
            m0 = fmaf(S[i], kv[i], m0);
            m1 = fmaf(S[i + 1], kv[i + 1], m1);
        }
        float kvMem = m0 + m1;
        kvMem += __shfl_xor_sync(0xffffffffu, kvMem, 1);
        kvMem += __shfl_xor_sync(0xffffffffu, kvMem, 2);
        const float delta = (vs[r][col] - kvMem) * beta;
        if (deltas && part == 0) deltas[(long long)r * nv * vd + h * vd + col] = delta;
        float o0 = 0.f, o1 = 0.f;
        #pragma unroll
        for (int i = 0; i < KP; i += 4)
        {
            const float4 q = qs[r][(part * KP + i) >> 2];
            S[i] = fmaf(kv[i], delta, S[i]); S[i + 1] = fmaf(kv[i + 1], delta, S[i + 1]);
            S[i + 2] = fmaf(kv[i + 2], delta, S[i + 2]); S[i + 3] = fmaf(kv[i + 3], delta, S[i + 3]);
            o0 = fmaf(S[i], q.x, o0); o1 = fmaf(S[i + 1], q.y, o1);
            o0 = fmaf(S[i + 2], q.z, o0); o1 = fmaf(S[i + 3], q.w, o1);
        }
        float o = o0 + o1;
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        o *= qScale;
        if (part == 0) os[r][col] = o;
        const float ss = warp_sum(part == 0 ? o * o : 0.f);
        if (lane == 0) sums[r][warp] = ss;
    }
    #pragma unroll
    for (int i = 0; i < KP; i++) st[(long long)(part * KP + i) * vd + col] = S[i];
    __syncthreads();
    // block_sum's second half for every row at once: a warp a row.
    const int warps = (blockDim.x + 31) >> 5;
    for (int r = warp; r < rows; r += warps)
    {
        const float t = warp_sum(lane < warps ? sums[r][lane] : 0.f);
        if (lane == 0) sums[r][0] = t;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < rows * vd; i += blockDim.x)
    {
        const int r = i / vd, c = i % vd;
        const float z = a.proj[(long long)r * a.ldp + a.zOff + h * vd + c];
        a.out[(long long)r * a.valueDim + h * vd + c] =
            os[r][c] * rsqrtf(sums[r][0] / vd + a.normEps) * a.normW[c] * (a.gateAct ? sigmoidf_(z) : silu(z));
    }
}

// The recurrence over a prompt: the same arithmetic as gdn_scan_kernel, laid
// out for latency. LANES = KD/16 lanes share a value column (16 key rows of
// state each, so the dependent FMA chains are half as long), a block is 8
// columns (so 4x the blocks reach the SMs), and the next row's q, k, v, decay
// and β are loaded before this row's arithmetic, so the loads' latency hides
// behind it instead of opening every step.
template <int KD>
__global__ void __launch_bounds__(8 * (KD / 16)) gdn_scan_rows_kernel(const float* __restrict__ qk,
    const float* __restrict__ conv, const float* __restrict__ gb,
    int rows, int keyDim, int convDim, int nk, int nv, int vd, float* __restrict__ state, float* __restrict__ out, int valueDim)
{
    pdl_enter();
    constexpr int KP = 16, LANES = KD / KP;
    int h = blockIdx.x;
    int col = blockIdx.y * 8 + threadIdx.x / LANES;
    int part = threadIdx.x % LANES;
    int kh = h / (nv / nk);
    float S[KP];
    float* st = state + (long long)h * KD * vd;
    #pragma unroll
    for (int i = 0; i < KP; i++) S[i] = st[(long long)(part * KP + i) * vd + col];
    const float qScale = rsqrtf((float)KD);
    const long long qkStride = 2LL * keyDim;
    const float* qBase = qk + kh * KD + part * KP;
    const float* vBase = conv + 2 * keyDim + h * vd + col;

    float kv[KP], qv[KP], v, decay, beta;
    auto load = [&](int r, float* kd_, float* qd_, float& v_, float& dc_, float& bt_)
    {
        const float* qr = qBase + r * qkStride;
        const float* kr = qr + keyDim;
        #pragma unroll
        for (int i = 0; i < KP; i += 4)
        {
            float4 a = __ldg(reinterpret_cast<const float4*>(kr + i));
            float4 b = __ldg(reinterpret_cast<const float4*>(qr + i));
            kd_[i] = a.x; kd_[i + 1] = a.y; kd_[i + 2] = a.z; kd_[i + 3] = a.w;
            qd_[i] = b.x; qd_[i + 1] = b.y; qd_[i + 2] = b.z; qd_[i + 3] = b.w;
        }
        v_ = __ldg(vBase + (long long)r * convDim);
        dc_ = __ldg(gb + (long long)r * 2 * nv + h);
        bt_ = __ldg(gb + (long long)r * 2 * nv + nv + h);
    };
    load(0, kv, qv, v, decay, beta);
    for (int r = 0; r < rows; r++)
    {
        float kn[KP], qn[KP], vn = 0.f, dn = 0.f, bn = 0.f;
        if (r + 1 < rows) load(r + 1, kn, qn, vn, dn, bn);
        float m0 = 0.f, m1 = 0.f;
        #pragma unroll
        for (int i = 0; i < KP; i += 2)
        {
            S[i] *= decay; S[i + 1] *= decay;
            m0 = fmaf(S[i], kv[i], m0);
            m1 = fmaf(S[i + 1], kv[i + 1], m1);
        }
        float kvMem = m0 + m1;
        #pragma unroll
        for (int o = 1; o < LANES; o <<= 1) kvMem += __shfl_xor_sync(0xffffffffu, kvMem, o);
        float delta = (v - kvMem) * beta;
        float o0 = 0.f, o1 = 0.f;
        #pragma unroll
        for (int i = 0; i < KP; i += 2)
        {
            S[i] = fmaf(kv[i], delta, S[i]);
            S[i + 1] = fmaf(kv[i + 1], delta, S[i + 1]);
            o0 = fmaf(S[i], qv[i], o0);
            o1 = fmaf(S[i + 1], qv[i + 1], o1);
        }
        float o = o0 + o1;
        #pragma unroll
        for (int x = 1; x < LANES; x <<= 1) o += __shfl_xor_sync(0xffffffffu, o, x);
        if (part == 0) out[(long long)r * valueDim + h * vd + col] = o * qScale;
        #pragma unroll
        for (int i = 0; i < KP; i++) { kv[i] = kn[i]; qv[i] = qn[i]; }
        v = vn; decay = dn; beta = bn;
    }
    #pragma unroll
    for (int i = 0; i < KP; i++) st[(long long)(part * KP + i) * vd + col] = S[i];
}

// ── the recurrence over a prompt, in chunks (WY form) ──────────────────────
//
// Over a chunk of C rows with state S₀ at its start and G_t the running sum
// of log-decays inside it, the delta rule unrolls to
//   (I + A)·Δ = diag(β)·V − diag(β·e^G)·K·S₀,   A_ts = β_t·e^(G_t−G_s)·k_t·k_s  (s < t)
// so with W = (I+A)⁻¹·diag(β·e^G)·K and U = (I+A)⁻¹·diag(β)·V, Δ = U − W·S₀,
//   S_C = e^(G_C)·S₀ + Σ_s e^(G_C−G_s)·k_s ⊗ Δ_s
//   o_t = (e^(G_t)·q_tᵀ·S₀ + Σ_{s≤t} e^(G_t−G_s)·(q_t·k_s)·Δ_s) / √K.
// Three kernels: W, U, the decayed keys and the masked, decayed Q·Kᵀ depend
// only on the chunk, so they are built for every chunk at once; the state is
// then carried chunk to chunk (two products per chunk, not a step per row);
// and the outputs, which need only each chunk's starting state and Δ, are
// formed for every chunk at once again. Decays stay in log space, so no
// ratio of two underflowed products ever forms.
//
// Scratch, with rows padded to whole chunks (Rp = chunks·C, padded rows 0):
//   WT [nv × chunks × KD × C]   W, transposed per chunk
//   QT [nv × chunks × KD × C]   e^(G_t)·q_t, transposed per chunk
//   U  [nv × Rp × vd]            U, then Δ in place
//   KT [nv × Rp × KD]            e^(G_C−G_t)·k_t
//   G  [nv × Rp]                 running log-decay
//   PT [nv × chunks × C × C]     P_ts = e^(G_t−G_s)·q_t·k_s (s ≤ t) at [s][t]
//   S0 [nv × chunks × KD × vd]   the state at each chunk's start

constexpr int GDN_CHUNK = 64;
constexpr int GDN_LD = GDN_CHUNK + 4;   // padded row of a transposed chunk in shared memory

// The prep kernel's first region: q and k transposed, later the solved rows.
template <int KD> __host__ __device__ constexpr int gdn_prep_region()
{
    return 2 * KD * GDN_LD > (GDN_CHUNK - 16) * 256 ? 2 * KD * GDN_LD : (GDN_CHUNK - 16) * 256;
}

// Block (value head, chunk), 256 threads. gb holds log-decays here.
template <int KD>
__global__ void __launch_bounds__(256) gdn_chunk_prep_kernel(const float* __restrict__ qk,
    const float* __restrict__ conv, const float* __restrict__ gb, int rows, int keyDim, int convDim,
    int nk, int nv, int vd, float* __restrict__ WT, float* __restrict__ QT, float* __restrict__ U, float* __restrict__ KT,
    float* __restrict__ G, float* __restrict__ PT)
{
    pdl_enter();
    constexpr int C = GDN_CHUNK, LD = GDN_LD;
    extern __shared__ float sm[];
    float* kT = sm;                  // [KD][LD]: k_t[i] at i·LD + t
    float* qT = kT + KD * LD;        // [KD][LD]
    float* A = sm + gdn_prep_region<KD>(); // [C][LD]: A_ts at s·LD + t
    float* g = A + C * LD;           // [C] running log-decay
    float* bt = g + C;               // [C] β
    int h = blockIdx.x, c = blockIdx.y, nC = gridDim.y;
    int r0 = c * C, L = min(C, rows - r0), Rp = nC * C;
    int kh = h / (nv / nk);
    int tid = threadIdx.x;

    // q and k as float4s, every load issued before the first store (few
    // warps per SM, so nothing else would hide their latency).
    {
        constexpr int N = C * KD / 4 / 256;
        float4 kv[N], qv[N];
        #pragma unroll
        for (int n = 0; n < N; n++)
        {
            int idx = tid + n * 256, t = idx / (KD / 4), i = (idx % (KD / 4)) * 4;
            const float* row = qk + (long long)(r0 + t) * 2 * keyDim + kh * KD + i;
            float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
            kv[n] = t < L ? __ldg(reinterpret_cast<const float4*>(row + keyDim)) : z;
            qv[n] = t < L ? __ldg(reinterpret_cast<const float4*>(row)) : z;
        }
        #pragma unroll
        for (int n = 0; n < N; n++)
        {
            int idx = tid + n * 256, t = idx / (KD / 4), i = (idx % (KD / 4)) * 4;
            kT[i * LD + t] = kv[n].x; kT[(i + 1) * LD + t] = kv[n].y; kT[(i + 2) * LD + t] = kv[n].z; kT[(i + 3) * LD + t] = kv[n].w;
            qT[i * LD + t] = qv[n].x; qT[(i + 1) * LD + t] = qv[n].y; qT[(i + 2) * LD + t] = qv[n].z; qT[(i + 3) * LD + t] = qv[n].w;
        }
    }
    if (tid < C)
    {
        g[tid] = tid < L ? gb[(long long)(r0 + tid) * 2 * nv + h] : 0.f;
        bt[tid] = tid < L ? gb[(long long)(r0 + tid) * 2 * nv + nv + h] : 0.f;
    }
    __syncthreads();
    if (tid < 32)
    {
        // Running sum over 64 entries: two per lane, then a warp scan.
        float a = g[2 * tid], b = a + g[2 * tid + 1];
        float run = b;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            float n = __shfl_up_sync(0xffffffffu, run, o);
            if (tid >= o) run += n;
        }
        float before = run - b;
        g[2 * tid] = before + a;
        g[2 * tid + 1] = run;
    }
    __syncthreads();
    if (tid < C) G[(long long)h * Rp + r0 + tid] = g[tid];
    float gL = g[L - 1];
    for (int idx = tid; idx < C * KD; idx += blockDim.x)
    {
        int t = idx / KD, i = idx % KD;
        KT[((long long)h * Rp + r0 + t) * KD + i] = kT[i * LD + t] * expf(gL - g[t]);
    }
    float* qt = QT + ((long long)h * nC + c) * KD * C;
    for (int idx = tid; idx < C * KD; idx += blockDim.x)
    {
        int i = idx / C, t = idx % C;
        qt[idx] = qT[i * LD + t] * expf(g[t]);
    }

    // K·Kᵀ and Q·Kᵀ, a 4×4 tile of (t, s) per thread.
    {
        int ty = tid / 16, tx = tid % 16;
        float kk[4][4] = {}, qq[4][4] = {};
        #pragma unroll 4
        for (int i = 0; i < KD; i++)
        {
            float4 kt = *reinterpret_cast<const float4*>(kT + i * LD + ty * 4);
            float4 qt = *reinterpret_cast<const float4*>(qT + i * LD + ty * 4);
            float4 ks = *reinterpret_cast<const float4*>(kT + i * LD + tx * 4);
            float a[4] = { kt.x, kt.y, kt.z, kt.w }, q[4] = { qt.x, qt.y, qt.z, qt.w }, b[4] = { ks.x, ks.y, ks.z, ks.w };
            #pragma unroll
            for (int x = 0; x < 4; x++)
            #pragma unroll
            for (int y = 0; y < 4; y++)
            {
                kk[x][y] = fmaf(a[x], b[y], kk[x][y]);
                qq[x][y] = fmaf(q[x], b[y], qq[x][y]);
            }
        }
        float* pt = PT + ((long long)h * nC + c) * C * C;
        #pragma unroll
        for (int x = 0; x < 4; x++)
        #pragma unroll
        for (int y = 0; y < 4; y++)
        {
            int t = ty * 4 + x, s = tx * 4 + y;
            float d = s <= t ? expf(g[t] - g[s]) : 0.f;
            A[s * LD + t] = s < t ? bt[t] * d * kk[x][y] : 0.f;
            pt[s * C + t] = d * qq[x][y];
        }
    }
    __syncthreads();

    // Forward substitution through (I + A), one column of [β·e^G·K | β·V] per
    // thread (KD + vd ≤ 256). Padded rows have β = 0, so their A rows and
    // right-hand sides are 0 and they solve to 0. Rows go in blocks of 16:
    // a block takes its earlier blocks' share as 16 independent FMAs per
    // earlier row, then solves its own 16×16 triangle; solved rows wait in
    // shared memory (the keys' space, free once every right-hand side is
    // read), each thread reading back only its own column.
    int j = tid;
    int nj = KD + vd;
    bool active = j < nj;
    bool isW = j < KD;
    float rhs[C];
    {
        const float* vcol = conv + (long long)r0 * convDim + 2 * keyDim + h * vd + (j - KD);
        #pragma unroll
        for (int t = 0; t < C; t++)
            rhs[t] = !active ? 0.f : isW ? bt[t] * expf(g[t]) * kT[j * LD + t]
                : (t < L ? bt[t] * __ldg(vcol + (long long)t * convDim) : 0.f);
    }
    __syncthreads();
    float* X = kT;                   // [C][nj], rows of earlier blocks
    #pragma unroll
    for (int b = 0; b < C / 16; b++)
    {
        float x[16];
        #pragma unroll
        for (int r = 0; r < 16; r++) x[r] = rhs[16 * b + r];
        #pragma unroll 4
        for (int s = 0; s < 16 * b; s++)
        {
            float xs = active ? X[s * nj + j] : 0.f;
            const float4* a = reinterpret_cast<const float4*>(A + s * LD + 16 * b);
            #pragma unroll
            for (int q = 0; q < 4; q++)
            {
                float4 v = a[q];
                x[4 * q] = fmaf(-v.x, xs, x[4 * q]);
                x[4 * q + 1] = fmaf(-v.y, xs, x[4 * q + 1]);
                x[4 * q + 2] = fmaf(-v.z, xs, x[4 * q + 2]);
                x[4 * q + 3] = fmaf(-v.w, xs, x[4 * q + 3]);
            }
        }
        #pragma unroll
        for (int s = 0; s < 15; s++)
        {
            const float* a = A + (16 * b + s) * LD + 16 * b;
            #pragma unroll
            for (int t = s + 1; t < 16; t++) x[t] = fmaf(-a[t], x[s], x[t]);
        }
        if (active)
        {
            if (b + 1 < C / 16)
            {
                #pragma unroll
                for (int r = 0; r < 16; r++) X[(16 * b + r) * nj + j] = x[r];
            }
            if (isW)
            {
                float4* dst = reinterpret_cast<float4*>(WT + (((long long)h * nC + c) * KD + j) * C + 16 * b);
                #pragma unroll
                for (int q = 0; q < 4; q++) dst[q] = make_float4(x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]);
            }
            else
            {
                float* dst = U + ((long long)h * Rp + r0 + 16 * b) * vd + (j - KD);
                #pragma unroll
                for (int r = 0; r < 16; r++) dst[(long long)r * vd] = x[r];
            }
        }
    }
}

// Block (value head, VT value columns), 256 threads, sequential over chunks;
// the block's slice of the state stays in shared memory throughout. Per
// chunk it records the starting state, turns U into Δ = U − W·S and moves S
// on. Each chunk's keys load (cp.async) while its W·S runs, and the next
// chunk's W while its state update runs.
template <int KD, int VT>
__global__ void __launch_bounds__(256) gdn_chunk_state_kernel(const float* __restrict__ WT, float* __restrict__ U,
    const float* __restrict__ KT, const float* __restrict__ G, int rows, int nv, int vd,
    float* __restrict__ state, float* __restrict__ S0)
{
    pdl_enter();
    constexpr int C = GDN_CHUNK;
    constexpr int TY = 256 / VT, RPT = C / TY, SPT = KD / TY;
    extern __shared__ float sm[];
    float* w = sm;                   // [KD][C]: W transposed
    float* k = w + KD * C;           // [C][KD]: decayed keys
    float* S = k + C * KD;           // [KD][VT]
    float* dv = S + KD * VT;         // [C][VT]
    int h = blockIdx.x;
    int tid = threadIdx.x, tx = tid % VT, ty = tid / VT;
    int col = blockIdx.y * VT + tx;
    int nC = (rows + C - 1) / C, Rp = nC * C;
    float* st = state + (long long)h * KD * vd;
    #pragma unroll
    for (int j = 0; j < SPT; j++) S[(ty * SPT + j) * VT + tx] = st[(long long)(ty * SPT + j) * vd + col];

    // Both blocks are KD·C contiguous floats.
    auto stage = [&](float* dst, const float* src)
    {
        for (int idx = tid; idx < KD * C / 4; idx += blockDim.x)
        {
            amql_cp_async16(dst + idx * 4, src + idx * 4);
        }
        AMQL_CP_ASYNC_COMMIT();
    };
    stage(w, WT + (long long)h * nC * KD * C);

    for (int c = 0; c < nC; c++)
    {
        int r0 = c * C, L = min(C, rows - r0);
        stage(k, KT + ((long long)h * Rp + r0) * KD);
        float eL = expf(__ldg(G + (long long)h * Rp + r0 + L - 1));
        AMQL_CP_ASYNC_WAIT(1);
        __syncthreads();
        float* s0 = S0 + ((long long)h * nC + c) * KD * vd;
        #pragma unroll
        for (int j = 0; j < SPT; j++) s0[(long long)(ty * SPT + j) * vd + col] = S[(ty * SPT + j) * VT + tx];

        float* u = U + ((long long)h * Rp + r0) * vd + col;
        float uv[RPT];
        #pragma unroll
        for (int a = 0; a < RPT; a++) uv[a] = u[(long long)(ty * RPT + a) * vd];
        float aw[RPT] = {};
        #pragma unroll 4
        for (int i = 0; i < KD; i++)
        {
            float s = S[i * VT + tx];
            #pragma unroll
            for (int a = 0; a < RPT; a += 4)
            {
                float4 w4 = *reinterpret_cast<const float4*>(w + i * C + ty * RPT + a);
                aw[a] = fmaf(w4.x, s, aw[a]); aw[a + 1] = fmaf(w4.y, s, aw[a + 1]);
                aw[a + 2] = fmaf(w4.z, s, aw[a + 2]); aw[a + 3] = fmaf(w4.w, s, aw[a + 3]);
            }
        }
        #pragma unroll
        for (int a = 0; a < RPT; a++)
        {
            int t = ty * RPT + a;
            float d = uv[a] - aw[a];
            dv[t * VT + tx] = d;
            u[(long long)t * vd] = d;
        }
        __syncthreads();
        if (c + 1 < nC)
        {
            stage(w, WT + ((long long)h * nC + c + 1) * KD * C);
            AMQL_CP_ASYNC_WAIT(1);
        }
        else
        {
            AMQL_CP_ASYNC_WAIT(0);
        }
        __syncthreads();

        // S ← e^(G_C)·S + K̃ᵀ·Δ over this thread's own SPT rows.
        float acc[SPT];
        #pragma unroll
        for (int j = 0; j < SPT; j++) acc[j] = S[(ty * SPT + j) * VT + tx] * eL;
        #pragma unroll 4
        for (int t = 0; t < C; t++)
        {
            float d = dv[t * VT + tx];
            #pragma unroll
            for (int j = 0; j < SPT; j += 4)
            {
                float4 k4 = *reinterpret_cast<const float4*>(k + t * KD + ty * SPT + j);
                acc[j] = fmaf(k4.x, d, acc[j]); acc[j + 1] = fmaf(k4.y, d, acc[j + 1]);
                acc[j + 2] = fmaf(k4.z, d, acc[j + 2]); acc[j + 3] = fmaf(k4.w, d, acc[j + 3]);
            }
        }
        #pragma unroll
        for (int j = 0; j < SPT; j++) S[(ty * SPT + j) * VT + tx] = acc[j];
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < SPT; j++) st[(long long)(ty * SPT + j) * vd + col] = S[(ty * SPT + j) * VT + tx];
}

// Block (value head, chunk, VT value columns), 256 threads: o for the chunk's
// rows from its starting state and Δ, written before the gated norm like
// gdn_scan_rows_kernel.
template <int KD, int VT>
__global__ void __launch_bounds__(256) gdn_chunk_out_kernel(const float* __restrict__ QT,
    const float* __restrict__ U, const float* __restrict__ PT, const float* __restrict__ S0,
    int rows, int nv, int vd, float* __restrict__ out, int valueDim)
{
    pdl_enter();
    constexpr int C = GDN_CHUNK;
    constexpr int TY = 256 / VT, RPT = C / TY;
    extern __shared__ float sm[];
    float* qT = sm;                  // [KD][C]: e^(G_t)·q_t
    float* pT = qT + KD * C;         // [C][C]
    float* S = pT + C * C;           // [KD][VT]
    float* dv = S + KD * VT;         // [C][VT]
    int h = blockIdx.x, c = blockIdx.y, nC = gridDim.y;
    int tid = threadIdx.x, tx = tid % VT, ty = tid / VT;
    int col = blockIdx.z * VT + tx;
    int r0 = c * C, L = min(C, rows - r0), Rp = nC * C;

    // Everything through cp.async, so the loads are all in flight at once.
    auto copy = [&](float* dst, const float* src)
    {
        amql_cp_async16(dst, src);
    };
    const float* qg = QT + ((long long)h * nC + c) * KD * C;
    for (int idx = tid; idx < KD * C / 4; idx += blockDim.x) copy(qT + idx * 4, qg + idx * 4);
    const float* pg = PT + ((long long)h * nC + c) * C * C;
    for (int idx = tid; idx < C * C / 4; idx += blockDim.x) copy(pT + idx * 4, pg + idx * 4);
    const float* s0 = S0 + ((long long)h * nC + c) * KD * vd + blockIdx.z * VT;
    for (int idx = tid; idx < KD * VT / 4; idx += blockDim.x)
        copy(S + idx * 4, s0 + (long long)(idx / (VT / 4)) * vd + (idx % (VT / 4)) * 4);
    const float* u = U + ((long long)h * Rp + r0) * vd + blockIdx.z * VT;
    for (int idx = tid; idx < C * VT / 4; idx += blockDim.x)
        copy(dv + idx * 4, u + (long long)(idx / (VT / 4)) * vd + (idx % (VT / 4)) * 4);
    AMQL_CP_ASYNC_COMMIT();
    AMQL_CP_ASYNC_WAIT(0);
    __syncthreads();

    float o[RPT] = {};
    #pragma unroll 4
    for (int i = 0; i < KD; i++)
    {
        float s = S[i * VT + tx];
        #pragma unroll
        for (int a = 0; a < RPT; a += 4)
        {
            float4 q4 = *reinterpret_cast<const float4*>(qT + i * C + ty * RPT + a);
            o[a] = fmaf(q4.x, s, o[a]); o[a + 1] = fmaf(q4.y, s, o[a + 1]);
            o[a + 2] = fmaf(q4.z, s, o[a + 2]); o[a + 3] = fmaf(q4.w, s, o[a + 3]);
        }
    }
    #pragma unroll 4
    for (int s = 0; s < C; s++)
    {
        float d = dv[s * VT + tx];
        #pragma unroll
        for (int a = 0; a < RPT; a += 4)
        {
            float4 p4 = *reinterpret_cast<const float4*>(pT + s * C + ty * RPT + a);
            o[a] = fmaf(p4.x, d, o[a]); o[a + 1] = fmaf(p4.y, d, o[a + 1]);
            o[a + 2] = fmaf(p4.z, d, o[a + 2]); o[a + 3] = fmaf(p4.w, d, o[a + 3]);
        }
    }
    const float qScale = rsqrtf((float)KD);
    #pragma unroll
    for (int a = 0; a < RPT; a++)
    {
        int t = ty * RPT + a;
        if (t < L) out[(long long)(r0 + t) * valueDim + h * vd + col] = o[a] * qScale;
    }
}

template <int KD> static size_t gdn_chunk_prep_smem()
{
    return sizeof(float) * (gdn_prep_region<KD>() + GDN_CHUNK * GDN_LD + 2 * GDN_CHUNK);
}

template <int KD, int VT> static size_t gdn_chunk_state_smem()
{
    return sizeof(float) * (2 * KD * GDN_CHUNK + KD * VT + GDN_CHUNK * VT);
}

template <int KD, int VT> static size_t gdn_chunk_out_smem()
{
    return sizeof(float) * (KD * GDN_CHUNK + GDN_CHUNK * GDN_CHUNK + KD * VT + GDN_CHUNK * VT);
}

template <int KD>
static int gdn_chunked(Engine* e, const float* qk, const float* conv, const float* gb, int rows, int keyDim, int convDim,
    int nk, int nv, int vd, float* state, float* out, int valueDim, int vt)
{
    constexpr int C = GDN_CHUNK;
    int nC = (rows + C - 1) / C, Rp = nC * C;
    size_t nWT = (size_t)nv * Rp * KD, nU = (size_t)nv * Rp * vd, nG = (size_t)nv * Rp;
    size_t nP = (size_t)nv * nC * C * C, nS = (size_t)nv * nC * KD * vd;
    size_t need = 3 * nWT + nU + nG + nP + nS;
    if (need > e->chunkElems)
    {
        if (e->chunk) cudaFree(e->chunk);
        e->chunk = nullptr;
        e->chunkElems = 0;
        if (cudaMalloc(&e->chunk, need * sizeof(float)) != cudaSuccess) return -2;
        e->chunkElems = need;
    }
    float* WT = e->chunk;
    float* KT = WT + nWT;
    float* QT = KT + nWT;
    float* U = QT + nWT;
    float* PT = U + nU;
    float* S0 = PT + nP;
    float* G = S0 + nS;
    static bool ready = false;
    if (!ready)
    {
        cudaFuncSetAttribute(gdn_chunk_prep_kernel<KD>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)gdn_chunk_prep_smem<KD>());
        cudaFuncSetAttribute(gdn_chunk_state_kernel<KD, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)gdn_chunk_state_smem<KD, 16>());
        cudaFuncSetAttribute(gdn_chunk_state_kernel<KD, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)gdn_chunk_state_smem<KD, 32>());
        cudaFuncSetAttribute(gdn_chunk_out_kernel<KD, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)gdn_chunk_out_smem<KD, 32>());
        ready = true;
    }
    launch(gdn_chunk_prep_kernel<KD>, dim3(nv, nC), 256, gdn_chunk_prep_smem<KD>(), e->stream,
        qk, conv, gb, rows, keyDim, convDim, nk, nv, vd, WT, QT, U, KT, G, PT);
    if (vt == 16)
        launch(gdn_chunk_state_kernel<KD, 16>, dim3(nv, vd / 16), 256, gdn_chunk_state_smem<KD, 16>(), e->stream,
            WT, U, KT, G, rows, nv, vd, state, S0);
    else
        launch(gdn_chunk_state_kernel<KD, 32>, dim3(nv, vd / 32), 256, gdn_chunk_state_smem<KD, 32>(), e->stream,
            WT, U, KT, G, rows, nv, vd, state, S0);
    launch(gdn_chunk_out_kernel<KD, 32>, dim3(nv, nC, vd / 32), 256, gdn_chunk_out_smem<KD, 32>(), e->stream,
        QT, U, PT, S0, rows, nv, vd, out, valueDim);
    return 0;
}

// z-gated RMSNorm over each value head, in place: y = ô · w · gate(z)
// (silu, or sigmoid where the model's output_gate_type says so).
__global__ void gdn_gate_norm_kernel(float* o, int valueDim, int vd, const float* proj, int ldp, int zOff,
    const float* normW, float eps, int gateAct)
{
    pdl_enter();
    __shared__ float red[32];
    int r = blockIdx.x, h = blockIdx.y;
    float* row = o + (long long)r * valueDim + h * vd;
    float ss = 0.f;
    for (int d = threadIdx.x; d < vd; d += blockDim.x) ss += row[d] * row[d];
    float inv = rsqrtf(block_sum(ss, red) / vd + eps);
    const float* z = proj + (long long)r * ldp + zOff + h * vd;
    for (int d = threadIdx.x; d < vd; d += blockDim.x)
    {
        float g = gateAct ? sigmoidf_(z[d]) : silu(z[d]);
        row[d] = row[d] * inv * normW[d] * g;
    }
}

/// The whole Gated DeltaNet mixer after its in-projection: proj holds
/// [qkv | z | b | a] per row; out receives the gated, normalised [rows ×
/// valueDim]. conv, qk and gb are scratch ([rows × convDim], [rows ×
/// 2·keyDim], [rows × 2·nv]); state and history advance in place.
AMQE_EXPORT int amqe_gdn(Engine* e, const float* proj, int ldp, int rows, int keyDim, int valueDim,
    int nk, int nv, int kd, int vd, const float* convW, int kernel, float* history,
    const float* aLog, const float* dtBias, const float* normW, float normEps,
    float* state, float* conv, float* qk, float* gb, float* out, float* stateSnap, float* histSnap, int gateAct)
{ AMQL_BIND_DEVICE();
    if (vd % 32 != 0 || (kd != 64 && kd != 128) || kernel < 1 || kernel > 9) return -100;
    int convDim = 2 * keyDim + valueDim;
    int zOff = convDim, bOff = convDim + valueDim, aOff = convDim + valueDim + nv;
    // Up to 8 rows (decode, and a speculative verify) take the one-launch
    // conv and the fused scan, whose arithmetic per row does not depend on
    // how many rows there are.
    bool few = rows <= 8;
    static int chunkMin = -1, chunkVt = -1;
    if (chunkMin < 0)
    {
        const char* v = getenv("AMQE_GDN_CHUNK");     // 0 disables; else the fewest rows it runs for
        chunkMin = v ? atoi(v) : 256;
        if (chunkMin == 0) chunkMin = 1 << 30;
        const char* t = getenv("AMQE_GDN_VT");
        chunkVt = t ? atoi(t) : 0;
    }
    bool chunked = !few && rows >= chunkMin && vd % 32 == 0 && kd + vd <= 256;
    if (few)
    {
        int blocks = (convDim + kd - 1) / kd + 1;
        launch(gdn_conv_prep_kernel, blocks, kd, 0, e->stream, proj, ldp, rows, convDim, keyDim, nk, convW, kernel,
            history, conv, qk, bOff, aOff, nv, aLog, dtBias, gb, histSnap);
    }
    else if (stateSnap || histSnap) return -100;
    else
    {
        long long total = (long long)rows * convDim;
        launch(gdn_conv_rows_kernel, (unsigned)((total + 255) / 256), 256, 0, e->stream, proj, ldp, rows, convDim, convW, kernel, history, conv);
        launch(gdn_conv_advance_kernel, (convDim + 127) / 128, 128, 0, e->stream, proj, ldp, rows, convDim, kernel, history);
        launch(gdn_prep_kernel, dim3(rows, nk), kd, 0, e->stream, conv, keyDim, convDim, kd, proj, ldp, bOff, aOff, nv, aLog, dtBias, qk, gb, chunked ? 1 : 0);
    }
    bool fused = few && vd * 4 <= 512;
    if ((stateSnap || histSnap) && !fused) return -100;
    static int rowsScan = -1;
    if (rowsScan < 0) { const char* v = getenv("AMQE_GDN_ROWS_SCAN"); rowsScan = v ? atoi(v) : 1; }
    if (chunked)
    {
        // Narrower column slices when the heads alone would leave SMs idle.
        static int sms = amqe_sm_count();
        int vt = chunkVt == 16 || chunkVt == 32 ? chunkVt : (nv * (vd / 32) < sms / 2 ? 16 : 32);
        int rc = kd == 128
            ? gdn_chunked<128>(e, qk, conv, gb, rows, keyDim, convDim, nk, nv, vd, state, out, valueDim, vt)
            : gdn_chunked<64>(e, qk, conv, gb, rows, keyDim, convDim, nk, nv, vd, state, out, valueDim, vt);
        if (rc) return rc;
        launch(gdn_gate_norm_kernel, dim3(rows, nv), vd < 64 ? 64 : (vd > 256 ? 256 : vd), 0, e->stream, out, valueDim, vd, proj, ldp, zOff, normW, normEps, gateAct);
        return ok(cudaGetLastError());
    }
    if (!few && rowsScan && vd % 8 == 0)
    {
        dim3 g(nv, vd / 8);
        if (kd == 128) launch(gdn_scan_rows_kernel<128>, g, 64, 0, e->stream, qk, conv, gb, rows, keyDim, convDim, nk, nv, vd, state, out, valueDim);
        else launch(gdn_scan_rows_kernel<64>, g, 32, 0, e->stream, qk, conv, gb, rows, keyDim, convDim, nk, nv, vd, state, out, valueDim);
        launch(gdn_gate_norm_kernel, dim3(rows, nv), vd < 64 ? 64 : (vd > 256 ? 256 : vd), 0, e->stream, out, valueDim, vd, proj, ldp, zOff, normW, normEps, gateAct);
        return ok(cudaGetLastError());
    }
    if (fused)
    {
        const GdnFewArgs a{ conv, qk, gb, rows, keyDim, convDim, nk, nv, vd, state, out, valueDim, proj, ldp, zOff, normW, normEps, stateSnap, gateAct };
        if (kd == 128) launch(gdn_scan_few_kernel<128>, nv, vd * 4, 0, e->stream, a);
        else launch(gdn_scan_few_kernel<64>, nv, vd * 4, 0, e->stream, a);
        return ok(cudaGetLastError());
    }
    const dim3 grid(nv, vd / 32);
    if (kd == 128) launch(gdn_scan_kernel<128>, grid, 128, 0, e->stream, conv, qk, gb, rows, keyDim, convDim, nk, nv, vd, state, out, valueDim);
    else launch(gdn_scan_kernel<64>, grid, 128, 0, e->stream, conv, qk, gb, rows, keyDim, convDim, nk, nv, vd, state, out, valueDim);
    launch(gdn_gate_norm_kernel, dim3(rows, nv), vd < 64 ? 64 : (vd > 256 ? 256 : vd), 0, e->stream, out, valueDim, vd, proj, ldp, zOff, normW, normEps, gateAct);
    return ok(cudaGetLastError());
}

// ── Gated DeltaNet, a batch of sequences ───────────────────────────────────
//
// One decode token for each of B independent sequences (row r of proj, conv,
// qk, gb and out is sequence r), each with its own conv history and recurrent
// state: histories[r] and states[r]. The arithmetic is gdn_conv_prep_kernel's
// and gdn_scan_kernel's for one row; the sequence is the grid's last
// dimension, so the whole batch is two launches instead of two per sequence.

__global__ void gdn_conv_prep_batch_kernel(const float* proj, int ldp, int channels, int keyDim, int nk,
    const float* w, int kernel, float* const* histories, float* conv, float* qk,
    int bOff, int aOff, int nv, const float* aLog, const float* dtBias, float* gb)
{
    pdl_enter();
    __shared__ float red[32];
    int r = blockIdx.y;
    const float* pr = proj + (long long)r * ldp;
    if (blockIdx.x == gridDim.x - 1)
    {
        for (int v = threadIdx.x; v < nv; v += blockDim.x)
        {
            float x = pr[aOff + v] + dtBias[v];
            float sp = x > 20.f ? x : log1pf(expf(x));
            gb[(long long)r * 2 * nv + v] = expf(-expf(aLog[v]) * sp);
            gb[(long long)r * 2 * nv + nv + v] = sigmoidf_(pr[bOff + v]);
        }
        return;
    }
    float* history = histories[r];
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    bool live = c < channels;
    bool isQk = blockIdx.x < 2 * nk;   // block-uniform
    int hl = kernel - 1;
    float y = 0.f;
    if (live)
    {
        float x = pr[c];
        float acc = 0.f;
        float* hc = history + (long long)c * hl;
        for (int i = 0; i < hl; i++) acc += w[(long long)c * kernel + i] * hc[hl - 1 - i];
        acc += w[(long long)c * kernel + hl] * x;
        y = silu(acc);
        conv[(long long)r * channels + c] = y;
        for (int i = hl - 1; i >= 1; i--) hc[i] = hc[i - 1];
        if (hl > 0) hc[0] = x;
    }
    if (isQk)
    {
        float ss = block_sum(y * y, red);
        qk[(long long)r * 2 * keyDim + c] = y * rsqrtf(ss + 1e-6f);
    }
}

template <int KD, bool FUSED>
__global__ void __launch_bounds__(FUSED ? 512 : 128) gdn_scan_batch_kernel(const float* conv, const float* qk, const float* gb,
    int keyDim, int convDim, int nk, int nv, int vd, float* const* states, float* out, int valueDim,
    const float* proj, int ldp, int zOff, const float* normW, float normEps, int gateAct)
{
    pdl_enter();
    constexpr int KP = KD / 4;
    __shared__ float red[32];
    int r = blockIdx.z;
    int h = blockIdx.x;
    int col = blockIdx.y * 32 + (threadIdx.x >> 2);
    int part = threadIdx.x & 3;
    int kh = h / (nv / nk);
    float S[KP];
    float* st = states[r] + (long long)h * KD * vd;
    #pragma unroll
    for (int i = 0; i < KP; i++) S[i] = st[(long long)(part * KP + i) * vd + col];
    const float qScale = rsqrtf((float)KD);

    const float* qr = qk + (long long)r * 2 * keyDim + kh * KD + part * KP;
    const float* kr = qr + keyDim;
    float decay = gb[(long long)r * 2 * nv + h];
    float beta = gb[(long long)r * 2 * nv + nv + h];
    float v = conv[(long long)r * convDim + 2 * keyDim + h * vd + col];
    float kv[KP], qv[KP];
    #pragma unroll
    for (int i = 0; i < KP; i += 4)
    {
        float4 a = *reinterpret_cast<const float4*>(kr + i);
        float4 b = *reinterpret_cast<const float4*>(qr + i);
        kv[i] = a.x; kv[i + 1] = a.y; kv[i + 2] = a.z; kv[i + 3] = a.w;
        qv[i] = b.x; qv[i + 1] = b.y; qv[i + 2] = b.z; qv[i + 3] = b.w;
    }
    float m0 = 0.f, m1 = 0.f;
    #pragma unroll
    for (int i = 0; i < KP; i += 2)
    {
        S[i] *= decay; S[i + 1] *= decay;
        m0 = fmaf(S[i], kv[i], m0);
        m1 = fmaf(S[i + 1], kv[i + 1], m1);
    }
    float kvMem = m0 + m1;
    kvMem += __shfl_xor_sync(0xffffffffu, kvMem, 1);
    kvMem += __shfl_xor_sync(0xffffffffu, kvMem, 2);
    float delta = (v - kvMem) * beta;
    float o0 = 0.f, o1 = 0.f;
    #pragma unroll
    for (int i = 0; i < KP; i += 2)
    {
        S[i] = fmaf(kv[i], delta, S[i]);
        S[i + 1] = fmaf(kv[i + 1], delta, S[i + 1]);
        o0 = fmaf(S[i], qv[i], o0);
        o1 = fmaf(S[i + 1], qv[i + 1], o1);
    }
    float o = o0 + o1;
    o += __shfl_xor_sync(0xffffffffu, o, 1);
    o += __shfl_xor_sync(0xffffffffu, o, 2);
    o *= qScale;
    if (FUSED)
    {
        float ss = block_sum(part == 0 ? o * o : 0.f, red);
        if (part == 0)
        {
            float z = proj[(long long)r * ldp + zOff + h * vd + col];
            out[(long long)r * valueDim + h * vd + col] = o * rsqrtf(ss / vd + normEps) * normW[col] * (gateAct ? sigmoidf_(z) : silu(z));
        }
    }
    else if (part == 0)
    {
        out[(long long)r * valueDim + h * vd + col] = o;
    }
    #pragma unroll
    for (int i = 0; i < KP; i++) st[(long long)(part * KP + i) * vd + col] = S[i];
}

AMQE_EXPORT int amqe_gdn_batch(Engine* e, const float* proj, int ldp, int batch, int keyDim, int valueDim,
    int nk, int nv, int kd, int vd, const float* convW, int kernel, float* const* histories,
    const float* aLog, const float* dtBias, const float* normW, float normEps,
    float* const* states, float* conv, float* qk, float* gb, float* out, int gateAct)
{ AMQL_BIND_DEVICE();
    if (vd % 32 != 0 || (kd != 64 && kd != 128) || kernel < 1 || kernel > 9 || batch < 1) return -100;
    int convDim = 2 * keyDim + valueDim;
    int zOff = convDim, bOff = convDim + valueDim, aOff = convDim + valueDim + nv;
    int blocks = (convDim + kd - 1) / kd + 1;
    launch(gdn_conv_prep_batch_kernel, dim3(blocks, batch), kd, 0, e->stream, proj, ldp, convDim, keyDim, nk, convW, kernel,
        histories, conv, qk, bOff, aOff, nv, aLog, dtBias, gb);
    bool fused = vd * 4 <= 512;
    dim3 grid(nv, fused ? 1 : vd / 32, batch);
    int threads = fused ? vd * 4 : 128;
    if (kd == 128)
    {
        if (fused) launch(gdn_scan_batch_kernel<128, true>, grid, threads, 0, e->stream, conv, qk, gb, keyDim, convDim, nk, nv, vd, states, out, valueDim, proj, ldp, zOff, normW, normEps, gateAct);
        else launch(gdn_scan_batch_kernel<128, false>, grid, threads, 0, e->stream, conv, qk, gb, keyDim, convDim, nk, nv, vd, states, out, valueDim, proj, ldp, zOff, normW, normEps, gateAct);
    }
    else
    {
        if (fused) launch(gdn_scan_batch_kernel<64, true>, grid, threads, 0, e->stream, conv, qk, gb, keyDim, convDim, nk, nv, vd, states, out, valueDim, proj, ldp, zOff, normW, normEps, gateAct);
        else launch(gdn_scan_batch_kernel<64, false>, grid, threads, 0, e->stream, conv, qk, gb, keyDim, convDim, nk, nv, vd, states, out, valueDim, proj, ldp, zOff, normW, normEps, gateAct);
    }
    if (!fused)
        launch(gdn_gate_norm_kernel, dim3(batch, nv), vd < 64 ? 64 : (vd > 256 ? 256 : vd), 0, e->stream, out, valueDim, vd, proj, ldp, zOff, normW, normEps, gateAct);
    return ok(cudaGetLastError());
}

// ── head epilogue and position counter ─────────────────────────────────────

__global__ void logit_post_kernel(float* logits, long long count, float mult, int hasMult, float cap)
{
    pdl_enter();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = logits[i];
    if (hasMult) v = (float)((double)v * mult);
    if (cap > 0.f) v = (float)(cap * tanh((double)v / cap));
    logits[i] = v;
}

AMQE_EXPORT int amqe_logit_post(Engine* e, float* logits, long long count, float mult, int hasMult, float cap)
{ AMQL_BIND_DEVICE();
    launch(logit_post_kernel, (unsigned)((count + 255) / 256), 256, 0, e->stream, logits, count, mult, hasMult, cap);
    return ok(cudaGetLastError());
}

__global__ void advance_kernel(int* pos, int by) { pdl_enter(); *pos += by; }

AMQE_EXPORT int amqe_advance(Engine* e, int* pos, int by)
{ AMQL_BIND_DEVICE();
    launch(advance_kernel, 1, 1, 0, e->stream, pos, by);
    return ok(cudaGetLastError());
}

__global__ void set_int_kernel(int* p, int v) { pdl_enter(); *p = v; }

/// *p = v, in stream order (a position a captured graph or a later kernel reads).
AMQE_EXPORT int amqe_set_int(Engine* e, int* p, int v)
{ AMQL_BIND_DEVICE();
    launch(set_int_kernel, 1, 1, 0, e->stream, p, v);
    return ok(cudaGetLastError());
}

// The index of the largest of n values (the lowest index on a tie), written
// to out and, when given, to out2: a draft token the next kernel embeds.
__global__ void __launch_bounds__(1024) argmax_kernel(const float* x, int n, int* out, int* out2)
{
    pdl_enter();
    __shared__ float bv[32];
    __shared__ int bi[32];
    float best = -INFINITY;
    int at = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        float v = x[i];
        if (v > best) { best = v; at = i; }
    }
    for (int o = 16; o > 0; o >>= 1)
    {
        float ov = __shfl_xor_sync(0xffffffffu, best, o);
        int oi = __shfl_xor_sync(0xffffffffu, at, o);
        if (ov > best || (ov == best && oi < at)) { best = ov; at = oi; }
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { bv[warp] = best; bi[warp] = at; }
    __syncthreads();
    if (warp == 0)
    {
        int warps = blockDim.x >> 5;
        best = lane < warps ? bv[lane] : -INFINITY;
        at = lane < warps ? bi[lane] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1)
        {
            float ov = __shfl_xor_sync(0xffffffffu, best, o);
            int oi = __shfl_xor_sync(0xffffffffu, at, o);
            if (ov > best || (ov == best && oi < at)) { best = ov; at = oi; }
        }
        if (lane == 0)
        {
            if (at == 0x7fffffff) at = 0;
            *out = at;
            if (out2) *out2 = at;
        }
    }
}

AMQE_EXPORT int amqe_argmax(Engine* e, const float* x, int n, int* out, int* out2)
{ AMQL_BIND_DEVICE();
    launch(argmax_kernel, 1, 1024, 0, e->stream, x, n, out, out2);
    return ok(cudaGetLastError());
}

/// 1: every decode GEMV sums each row in the order one-row decode does, so a
/// row's values do not depend on how many rows run with it.
AMQE_EXPORT int amqe_set_row_invariant(Engine* e, int on)
{ AMQL_BIND_DEVICE();
    e->rowInvariant = on ? 1 : 0;
    return 0;
}

// ── 4-bit quantisation with calibration (GPTQ) ─────────────────────────────
//
// Rounding a weight to the nearest 4-bit value ignores what the rounding
// costs the layer's output. GPTQ (Frantar et al., 2022) rounds a row's columns
// one at a time and moves each column's error onto the columns still to come,
// weighted by how the layer's inputs correlate (H = XᵀX over calibration
// tokens), so the output error, not the weight error, is what stays small.
// Rows are independent: each thread takes one row of a 32-column block, with
// the block's piece of U (the upper Cholesky factor of H⁻¹) in shared memory;
// a cuBLAS rank-32 update then carries the block's errors to the rest of the
// row. The block scale of each group (16 for NVFP4, 32 for MXFP4) is chosen
// when the group is reached, from its error-corrected values, by trying the
// scales near the peak's and keeping the one with the least weighted error.

/// H += XᵀX over the rows of x (row-major [rows × k], stride ldx); H is k × k.
AMQE_EXPORT int amqe_gram(Engine* e, const float* x, int ldx, int rows, int k, float* h)
{ AMQL_BIND_DEVICE();
    if (rows <= 0) return 0;
    const float one = 1.f;
    auto st = cublasSgemm(e->blas, CUBLAS_OP_N, CUBLAS_OP_T, k, k, rows, &one, x, ldx, x, ldx, &one, h, k);
    return st == CUBLAS_STATUS_SUCCESS ? 0 : -1000 - (int)st;
}

/// From a damped H (k × k, symmetric, device; overwritten), U: the upper
/// Cholesky factor of H⁻¹, into u (column-major; only the upper triangle is
/// meaningful). Returns 0, or a positive cuSOLVER info when a factorisation
/// fails (the caller damps more and tries again).
AMQE_EXPORT int amqe_gptq_prepare(Engine* e, float* h, int k, float* u)
{ AMQL_BIND_DEVICE();
    cusolverDnHandle_t s = nullptr;
    if (cusolverDnCreate(&s) != CUSOLVER_STATUS_SUCCESS) return -1;
    cusolverDnSetStream(s, e->stream);
    int lwork = 0, lwork2 = 0, info = 0, rc = 0;
    int* dInfo = nullptr;
    float* work = nullptr;
    const float one = 1.f;
    cusolverDnSpotrf_bufferSize(s, CUBLAS_FILL_MODE_LOWER, k, h, k, &lwork);
    cusolverDnSpotrf_bufferSize(s, CUBLAS_FILL_MODE_UPPER, k, u, k, &lwork2);
    if (lwork2 > lwork) lwork = lwork2;
    if (cudaMalloc(&dInfo, sizeof(int)) != cudaSuccess || cudaMalloc(&work, (size_t)lwork * 4 + 16) != cudaSuccess)
    {
        rc = -2;
    }
    // H = L Lᵀ; H⁻¹ by solving against the identity; H⁻¹ = Uᵀ U.
    if (rc == 0 && cusolverDnSpotrf(s, CUBLAS_FILL_MODE_LOWER, k, h, k, work, lwork, dInfo) != CUSOLVER_STATUS_SUCCESS) rc = -3;
    if (rc == 0)
    {
        cudaMemcpyAsync(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);
        if (info != 0) rc = info;
    }
    if (rc == 0)
    {
        cudaMemsetAsync(u, 0, (size_t)k * k * 4, e->stream);
        cudaMemcpyAsync(work, &one, 4, cudaMemcpyHostToDevice, e->stream);
        if (cublasScopy(e->blas, k, work, 0, u, k + 1) != CUBLAS_STATUS_SUCCESS) rc = -4;
        cudaStreamSynchronize(e->stream);
    }
    if (rc == 0 && cusolverDnSpotrs(s, CUBLAS_FILL_MODE_LOWER, k, k, h, k, u, k, dInfo) != CUSOLVER_STATUS_SUCCESS) rc = -5;
    if (rc == 0 && cusolverDnSpotrf(s, CUBLAS_FILL_MODE_UPPER, k, u, k, work, lwork, dInfo) != CUSOLVER_STATUS_SUCCESS) rc = -6;
    if (rc == 0)
    {
        cudaMemcpyAsync(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);
        if (info != 0) rc = info;
    }
    if (dInfo) cudaFree(dInfo);
    if (work) cudaFree(work);
    {
        AmqlNoCapture quiet;   // cusolverDnDestroy waits for the whole device too (measured, as for cublasDestroy)
        cusolverDnDestroy(s);
    }
    if (rc == 0) rc = ok(cudaGetLastError());
    return rc;
}

constexpr int GPTQ_B = 32;   // columns a block takes; both group sizes divide it

template <int G>
__global__ void gptq_block_kernel(float* __restrict__ w, int n, int k, const float* __restrict__ u, int c0,
    float global, int mx, unsigned char* __restrict__ packed, unsigned char* __restrict__ scales, float* __restrict__ err)
{
    __shared__ float su[GPTQ_B][GPTQ_B + 1];
    for (int t = threadIdx.x; t < GPTQ_B * GPTQ_B; t += blockDim.x)
    {
        int i = t / GPTQ_B, j = t % GPTQ_B;
        su[i][j] = j >= i ? u[(size_t)(c0 + i) + (size_t)(c0 + j) * k] : 0.f;
    }
    __syncthreads();
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    float* row = w + (size_t)r * k + c0;
    float v[GPTQ_B];
    #pragma unroll
    for (int j = 0; j < GPTQ_B; j++) v[j] = row[j];
    unsigned int codes[GPTQ_B];
    #pragma unroll
    for (int g = 0; g < GPTQ_B / G; g++)
    {
        // The group's scale, from its values as corrected so far.
        float amax = 0.f;
        #pragma unroll
        for (int j = g * G; j < g * G + G; j++) amax = fmaxf(amax, fabsf(v[j]));
        float best = 0.f, bestErr = INFINITY;
        unsigned char bestByte = mx ? 127 : 0;   // a zero group: any scale serves
        if (amax > 0.f)
        {
            int first, last;   // the candidate scale codes
            if (mx)
            {
                int e0 = (int)ceilf(log2f(amax / 6.f));
                last = min(max(e0 + 127, 2), 254);
                first = last - 1;
            }
            else
            {
                int c = (int)__nv_cvt_float_to_fp8(amax / 6.f / global, __NV_SATFINITE, __NV_E4M3);
                first = max(c - 4, 1); last = min(c + 1, 0x7E);
            }
            for (int c = first; c <= last; c++)
            {
                float s = mx ? e8m0_value((unsigned char)c) : e4m3_value((unsigned char)c) * global;
                if (!(s > 0.f)) continue;
                float inv = 1.f / s, se = 0.f;
                #pragma unroll
                for (int j = g * G; j < g * G + G; j++)
                {
                    float d = v[j] - e2m1_of(e2m1_code(v[j] * inv)) * s;
                    se = fmaf(d * d, 1.f / (su[j][j] * su[j][j]), se);
                }
                if (se < bestErr) { bestErr = se; best = s; bestByte = (unsigned char)c; }
            }
        }
        scales[(size_t)r * (k / G) + (c0 + g * G) / G] = bestByte;
        float inv = best > 0.f ? 1.f / best : 0.f;
        #pragma unroll
        for (int j = g * G; j < g * G + G; j++)
        {
            unsigned int code = best > 0.f ? e2m1_code(v[j] * inv) : 0u;
            codes[j] = code;
            float e = (v[j] - e2m1_of(code) * best) / su[j][j];
            err[(size_t)r * GPTQ_B + j] = e;
            #pragma unroll
            for (int l = j + 1; l < GPTQ_B; l++) v[l] = fmaf(-e, su[j][l], v[l]);
        }
    }
    unsigned char* out = packed + ((size_t)r * k + c0) / 2;
    #pragma unroll
    for (int j = 0; j < GPTQ_B; j += 2) out[j / 2] = (unsigned char)(codes[j] | (codes[j + 1] << 4));
}

/// GPTQ over W (row-major [n × k] f32, device, overwritten) with U from
/// amqe_gptq_prepare: FP4 codes into packed ([n × k/2]) and block scales into
/// scales (E4M3 per 16 for NVFP4, with the tensor scale global; E8M0 per 32
/// for MXFP4). err is scratch of n × 32 floats. With U the identity this is
/// rounding to nearest, each group at its best scale.
AMQE_EXPORT int amqe_gptq(Engine* e, float* w, int n, int k, const float* u, int mx, float global,
    unsigned char* packed, unsigned char* scales, float* err)
{ AMQL_BIND_DEVICE();
    if (k % GPTQ_B != 0) return -1;
    const float one = 1.f, minus = -1.f;
    for (int c0 = 0; c0 < k; c0 += GPTQ_B)
    {
        int threads = 128, blocks = (n + threads - 1) / threads;
        if (mx) gptq_block_kernel<32><<<blocks, threads, 0, e->stream>>>(w, n, k, u, c0, global, 1, packed, scales, err);
        else gptq_block_kernel<16><<<blocks, threads, 0, e->stream>>>(w, n, k, u, c0, global, 0, packed, scales, err);
        int rest = k - c0 - GPTQ_B;
        if (rest > 0)
        {
            // Wᵀ[c0+B.., :] -= U[c0..c0+B, c0+B..]ᵀ · Errᵀ, column-major views of the row-major W and Err.
            auto st = cublasSgemm(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, rest, n, GPTQ_B, &minus,
                u + c0 + (size_t)(c0 + GPTQ_B) * k, k, err, GPTQ_B, &one, w + c0 + GPTQ_B, k);
            if (st != CUBLAS_STATUS_SUCCESS) return -1000 - (int)st;
        }
    }
    cudaStreamSynchronize(e->stream);
    return ok(cudaGetLastError());
}
