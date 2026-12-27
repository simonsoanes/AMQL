// amql_engine.h — what the engine's sources share: the context, the launch
// helper and the weight readers.

#pragma once

#include "amql_gpu.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <utility>
#include <type_traits>

#if defined(_WIN32)
  #define AMQE_EXPORT extern "C" __declspec(dllexport)
#else
  #define AMQE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// ── engine context ─────────────────────────────────────────────────────────

struct MoePrompt;

struct Engine
{
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    float* widen = nullptr;     // f32 scratch a BF16 weight widens into for a GEMM
    size_t widenElems = 0;
    __nv_bfloat16* xb = nullptr; // BF16 copy of a GEMM's activations
    size_t xbElems = 0;
    int tpNvfp4 = 0;            // enable native prompt products only on this shard
    int prefillF32 = 0;          // 1: batched rows use FP32 SGEMM over widened weights
    float* scores = nullptr;     // prompt attention's [group x rows x keys] scores
    size_t scoresElems = 0;
    float* chunk = nullptr;      // chunked Gated DeltaNet's W, U, G and P
    size_t chunkElems = 0;
    int rowInvariant = 0;        // 1: a decode GEMV computes each row the same for 1 to 8 rows
    int kvFp4 = 0;               // 1: KV caches hold NVFP4 rows (see kv4_row_bytes), else f32
    // Multi-axis rotary positions for a span of a sequence (images in a prompt): for absolute
    // positions [ropeAxesFirst, +ropeAxesCount), ropeAxes holds each row's three axis positions and
    // ropePairAxis[i] names the axis rotary pair i turns by. Null outside such a prompt.
    const int* ropeAxes = nullptr;
    const signed char* ropePairAxis = nullptr;
    int ropeAxesFirst = 0, ropeAxesCount = 0;
    float* kvWiden = nullptr;    // prompt attention's f32 copy of a key/value span, with room after it (attention_span)
    size_t kvWidenElems = 0;
    // Where one-row attention lands: when set, each decode-path attention adds the
    // share every SPLIT_KEYS-key window takes, summed over heads (amqe_set_attention_mass).
    float* massOut = nullptr;       // [massSplits]
    float* massScratch = nullptr;   // [heads x (2 x massSplits + 2)]
    int massSplits = 0;
    MoePrompt* moe = nullptr;       // routed prompts' scratch (amql_moe.cu)
    size_t denseCap = (size_t)-1;   // bytes its dense cache may hold: what --gpu-memory leaves beside the process's holding and a working reserve (amqe_dense_cache_cap)
    const int* reach = nullptr;     // how far ahead a prompt's rows see (amqe_set_reach)
    const int* blockSel = nullptr;  // each prompt row's block list [rows x selTopK] (amqe_set_block_list)
    int selTopK = 0, selRatio = 0;
};

void moe_prompt_free(Engine* e);

// amql_moe.cu: a prompt chunk's dense NVFP4 projection with NVFP4 activations (W4A4).
// The current device's local video memory under WDDM: the process's usage and the OS's budget
// for it (amql_memory.cu). False off Windows, under TCC, or when the query fails.
bool amql_wddm_memory(size_t* usage, size_t* budget);

bool w4a4_dense_takes(Engine* e, int wType, const void* w, const unsigned char* wScales, int n, int k, int rows);
size_t w4a4_dense_scratch(int rows, int k);
int w4a4_dense(Engine* e, const void* w, const unsigned char* wScales, int n, int k,
    const float* x, int ldx, int rows, float* raw, void* scratch);

static int ok(cudaError_t e) { return e == cudaSuccess ? 0 : -(int)e; }

// ── programmatic dependent launch ─────────────────────────────────────────
//
// Every kernel here is launched with programmatic stream serialisation: the
// next kernel in the stream may start as soon as every block of this one
// has started, and waits (griddepcontrol.wait) for this one to finish before
// it touches anything this one writes. What a kernel may do before its wait
// is read data no kernel writes — the weights — so a projection streams its
// weights into L2 while the norm, attention or recurrence before it runs,
// and DRAM stays busy across kernel boundaries. A kernel's wait returns
// only once its predecessor has completed, and that one waited on its own,
// so the ordering is the stream's, transitively.

// BF16 and f32 weights gain from it. 4-bit weights lose (4 to 9% of a decode step
// on Qwen 3.5 0.8B and 4B, RTX 5090): the engine says which it holds
// (amqe_set_pdl), and AMQE_PDL=0 or 1 settles it.
extern int gPdlWanted;   // amql_engine.cu
void amql_cache_yield(size_t need);   // amql_engine.cu: cached decoded weights give way to an allocation of `need` bytes

// ── stream captures and device-wide waits (amql_engine.cu) ─────────────────
//
// cudaDeviceSynchronize is refused (status 900) while any stream of the context is being
// captured, on any thread, and the capture is then invalid: its cudaStreamEndCapture answers
// 901 and the pass it recorded is lost. So a capture and a device-wide wait never overlap:
// every capture is bracketed by amql_capture_enter / amql_capture_leave, and a device-wide
// wait is made only while an AmqlNoCapture lives, which first lets the captures under way end
// and holds new ones off. Work on the legacy default stream needs none of this: the streams
// captured here are all non-blocking, so the legacy stream does not take them in.
void amql_capture_enter();   // before cudaStreamBeginCapture, on the capturing thread
void amql_capture_leave();   // after cudaStreamEndCapture (or a begin that failed), on the same thread

// While it lives no stream is being captured, so cudaDeviceSynchronize may be called. Take it
// before any mutex a capture under way may need. On a thread with a capture of its own open it
// holds nothing (the runtime refuses that thread's device-wide wait, as it always did).
struct AmqlNoCapture
{
    AmqlNoCapture();
    ~AmqlNoCapture();
    AmqlNoCapture(const AmqlNoCapture&) = delete;
    AmqlNoCapture& operator=(const AmqlNoCapture&) = delete;
private:
    bool held;
};

static bool pdl_enabled()
{
    static int forced = -2;
    if (forced == -2)
    {
        const char* v = getenv("AMQE_PDL");
        forced = v ? (v[0] == '0' ? 0 : 1) : -1;
    }
    return (forced >= 0 ? forced : gPdlWanted) == 1;
}

template <typename... KArgs, typename... Args>
static void launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args&&... args)
{
#if defined(AMQL_HIP)
    // No programmatic dependent launch on HIP: an ordinary stream-ordered launch.
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
#else
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl_enabled() ? 1 : 0;
    cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
#endif
}

// Let the next kernel launch, then wait for the previous one's results.
#if defined(AMQL_HIP)
__device__ __forceinline__ void pdl_trigger() {}
__device__ __forceinline__ void pdl_wait() {}
#else
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
#endif
__device__ __forceinline__ void pdl_enter() { pdl_trigger(); pdl_wait(); }

// ── helpers ────────────────────────────────────────────────────────────────

__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

__device__ __forceinline__ float warp_sum(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Block-wide sum; every thread gets the total. `shared` holds ≥ 32 floats.
__device__ __forceinline__ float block_sum(float v, float* shared)
{
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int warps = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    float t = 0.f;
    if (threadIdx.x < 32)
    {
        t = threadIdx.x < warps ? shared[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) shared[0] = t;
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float gelu_tanh(float x)
{
    return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// Activation codes shared with the managed side.
enum { ACT_NONE = 0, ACT_SILU = 1, ACT_GELU = 2, ACT_RELU = 3, ACT_SIGMOID = 4, ACT_GELU_ERF = 5 };

__device__ __forceinline__ float activate(float x, int act)
{
    switch (act)
    {
        case ACT_SILU: return silu(x);
        case ACT_GELU: return gelu_tanh(x);
        case ACT_RELU: return x > 0.f ? x : 0.f;
        case ACT_SIGMOID: return sigmoidf_(x);
        case ACT_GELU_ERF: return 0.5f * x * (1.f + erff(x * 0.7071067811865476f));
        default: return x;
    }
}

// Eight weights of row `row` starting at column c (c % 8 == 0, row 16-byte aligned).
__device__ __forceinline__ void load8(const __nv_bfloat16* w, long long idx, float* o)
{
    uint4 v = __ldg(reinterpret_cast<const uint4*>(w + idx));
    o[0] = bf16_lo(v.x); o[1] = bf16_hi(v.x);
    o[2] = bf16_lo(v.y); o[3] = bf16_hi(v.y);
    o[4] = bf16_lo(v.z); o[5] = bf16_hi(v.z);
    o[6] = bf16_lo(v.w); o[7] = bf16_hi(v.w);
}
__device__ __forceinline__ void load8(const float* w, long long idx, float* o)
{
    float4 a = __ldg(reinterpret_cast<const float4*>(w + idx));
    float4 b = __ldg(reinterpret_cast<const float4*>(w + idx + 4));
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
    o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ float load1(const __nv_bfloat16* w, long long idx) { return __bfloat162float(w[idx]); }
__device__ __forceinline__ float load1(const float* w, long long idx) { return w[idx]; }

// ── 4-bit weights ──────────────────────────────────────────────────────────
//
// FP4 E2M1 elements two to a byte (low nibble first), row-major [rows × k],
// then a block scale per 16 elements (NVFP4: an E4M3 byte) or per 32 (MXFP4:
// an E8M0 exponent byte), row-major [rows × k/block]. A tensor scale (NVFP4's
// weight_scale_2) is not folded in: it is one f32 per output row, applied to
// the dot product (rows of stacked weights keep their own tensor's). Element
// times block scale is exact in f32 (and in BF16): at most 6 significant bits.
#ifndef FP4_UNROLL
#define FP4_UNROLL 1   // past one activation row the 4-bit step loop is long already: unrolling it thrashed the instruction cache
#endif
// A #pragma's expression is not macro-expanded, so the unroll count must be a
// real constant for nvcc to evaluate it (CUDA 13.0 rejects the bare macro).
constexpr int kFp4Unroll = FP4_UNROLL;
struct Fp4Nv { unsigned char b; };   // tags: the pointer type picks the reader
struct Fp4Mx { unsigned char b; };
struct Fp8Mx { unsigned char b; };   // MXFP8: E4M3 elements, an E8M0 scale per 32
struct I8Row { signed char b; };     // int8 elements; each output row's scale is the matrix's rowScale

template <typename WT> struct WTraits
{
    static constexpr bool fp4 = false;
    static constexpr int block = 1;
    __host__ __device__ static long long rowBytes(int k) { return (long long)k * sizeof(WT); }
};
template <> struct WTraits<Fp4Nv>
{
    static constexpr bool fp4 = true;
    static constexpr int block = 16;
    __host__ __device__ static long long rowBytes(int k) { return k / 2; }
};
template <> struct WTraits<Fp4Mx>
{
    static constexpr bool fp4 = true;
    static constexpr int block = 32;
    __host__ __device__ static long long rowBytes(int k) { return k / 2; }
};

__device__ __forceinline__ float e4m3_value(unsigned char b)
{
    __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(*reinterpret_cast<__half*>(&h));
}

__device__ __forceinline__ float e8m0_value(unsigned char b)
{
    // 2^(b − 127); b = 0 is 2^−127, below f32's normals.
    return b == 0 ? __int_as_float(0x00400000) : __int_as_float((int)b << 23);
}

__device__ __forceinline__ float fp4_block_scale(const Fp4Nv*, const unsigned char* scales, long long idx)
{
    return e4m3_value(__ldg(scales + (idx >> 4)));
}
__device__ __forceinline__ float fp4_block_scale(const Fp4Mx*, const unsigned char* scales, long long idx)
{
    return e8m0_value(__ldg(scales + (idx >> 5)));
}

__device__ __forceinline__ float2 e2m1x2_value(unsigned char pair)
{
    __half2_raw raw = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)pair, __NV_E2M1);
    return __half22float2(*reinterpret_cast<__half2*>(&raw));
}

/// The E2M1 code nearest to x (ties to the smaller magnitude, as the managed
/// encoder rounds).
__device__ __forceinline__ unsigned int e2m1_code(float x)
{
    float a = fabsf(x);
    unsigned int m = a <= 0.25f ? 0u : a < 0.75f ? 1u : a <= 1.25f ? 2u : a < 1.75f ? 3u
                   : a <= 2.5f ? 4u : a < 3.5f ? 5u : a <= 5.f ? 6u : 7u;
    return m | (x < 0.f ? 8u : 0u);
}

__device__ __forceinline__ float e2m1_of(unsigned int code)
{
    unsigned int m = code & 7u;
    float v = m < 4 ? 0.5f * m : m == 4 ? 2.f : m == 5 ? 3.f : m == 6 ? 4.f : 6.f;
    return (code & 8u) ? -v : v;
}

// Eight E2M1 elements packed in one word, as f32, unscaled. Integer work
// only (conversion instructions run at a fraction of the integer rate): the
// magnitudes 0, ½, 1, 1½, 2, 3, 4, 6 are f32s whose low two bytes are zero,
// so a byte permute looks up their top two bytes for four elements at once,
// and the element's sign bit moves to bit 31.
__device__ __forceinline__ void decode8_e2m1(unsigned int word, float* o)
{
    const unsigned int topLo = 0x3F3F3F00u, topHi = 0x40404040u;   // byte 3, magnitudes 0..3 and 4..7
    const unsigned int midLo = 0xC0800000u, midHi = 0xC0804000u;   // byte 2
    #pragma unroll
    for (int half = 0; half < 2; half++)
    {
        unsigned int nib = word >> (16 * half);
        unsigned int sel = nib & 0x7777u;
        unsigned int top = __byte_perm(topLo, topHi, sel);
        unsigned int mid = __byte_perm(midLo, midHi, sel);
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int bits = __byte_perm(mid, top, j | ((4 + j) << 4)) << 16;
            bits |= (nib << (28 - 4 * j)) & 0x80000000u;
            o[4 * half + j] = __uint_as_float(bits);
        }
    }
}

// Eight elements packed in one word, times their block scale.
__device__ __forceinline__ void decode8_fp4(unsigned int word, float s, float* o)
{
    decode8_e2m1(word, o);
    #pragma unroll
    for (int i = 0; i < 8; i++) o[i] *= s;
}

// Eight elements from idx (a multiple of 8, so one block scale covers them).
template <typename F>
__device__ __forceinline__ void load8_fp4(const F* w, const unsigned char* scales, long long idx, float* o)
{
    unsigned int word = __ldg(reinterpret_cast<const unsigned int*>(reinterpret_cast<const unsigned char*>(w) + (idx >> 1)));
    float s = fp4_block_scale(w, scales, idx);
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        float2 p = e2m1x2_value((unsigned char)(word >> (8 * i)));
        o[2 * i] = p.x * s;
        o[2 * i + 1] = p.y * s;
    }
}

template <typename F>
__device__ __forceinline__ float load1_fp4(const F* w, const unsigned char* scales, long long idx)
{
    unsigned char pair = __ldg(reinterpret_cast<const unsigned char*>(w) + (idx >> 1));
    float2 p = e2m1x2_value(pair);
    return ((idx & 1) ? p.y : p.x) * fp4_block_scale(w, scales, idx);
}

__device__ __forceinline__ void loadw(const __nv_bfloat16* w, const unsigned char*, long long idx, float* o) { load8(w, idx, o); }
__device__ __forceinline__ void loadw(const float* w, const unsigned char*, long long idx, float* o) { load8(w, idx, o); }
__device__ __forceinline__ void loadw(const Fp4Nv* w, const unsigned char* sc, long long idx, float* o) { load8_fp4(w, sc, idx, o); }
__device__ __forceinline__ void loadw(const Fp4Mx* w, const unsigned char* sc, long long idx, float* o) { load8_fp4(w, sc, idx, o); }
__device__ __forceinline__ float loadw1(const __nv_bfloat16* w, const unsigned char*, long long idx) { return load1(w, idx); }
__device__ __forceinline__ float loadw1(const float* w, const unsigned char*, long long idx) { return load1(w, idx); }
__device__ __forceinline__ float loadw1(const Fp4Nv* w, const unsigned char* sc, long long idx) { return load1_fp4(w, sc, idx); }
__device__ __forceinline__ float loadw1(const Fp4Mx* w, const unsigned char* sc, long long idx) { return load1_fp4(w, sc, idx); }
// MXFP8: E4M3 bytes, each times its block's E8M0 scale (eight from idx, a multiple of 8).
__device__ __forceinline__ void loadw(const Fp8Mx* w, const unsigned char* sc, long long idx, float* o)
{
    const uint2 q = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const unsigned char*>(w) + idx));
    const float s = e8m0_value(__ldg(sc + (idx >> 5)));
    const unsigned int words[2] = { q.x, q.y };
    #pragma unroll
    for (int k = 0; k < 2; k++)
    {
        __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(words[k] & 0xffffu), __NV_E4M3);
        __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(words[k] >> 16), __NV_E4M3);
        const float2 a = __half22float2(*reinterpret_cast<__half2*>(&lo)), b = __half22float2(*reinterpret_cast<__half2*>(&hi));
        o[4 * k] = a.x * s; o[4 * k + 1] = a.y * s; o[4 * k + 2] = b.x * s; o[4 * k + 3] = b.y * s;
    }
}

__device__ __forceinline__ float loadw1(const Fp8Mx* w, const unsigned char* sc, long long idx)
{
    __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)__ldg(reinterpret_cast<const unsigned char*>(w) + idx), __NV_E4M3);
    return __half2float(*reinterpret_cast<__half*>(&h)) * e8m0_value(__ldg(sc + (idx >> 5)));
}

// int8 rows: the integers as they are (eight from idx, a multiple of 8); the
// caller applies each output row's scale (rowScale) to the row's sum.
__device__ __forceinline__ void loadw(const I8Row* w, const unsigned char*, long long idx, float* o)
{
    const uint2 q = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const signed char*>(w) + idx));
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        o[i] = (float)(signed char)(q.x >> (8 * i));
        o[4 + i] = (float)(signed char)(q.y >> (8 * i));
    }
}

__device__ __forceinline__ float loadw1(const I8Row* w, const unsigned char*, long long idx)
{
    return (float)__ldg(reinterpret_cast<const signed char*>(w) + idx);
}


__device__ __forceinline__ float warp_max(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_max(float v, float* shared)
{
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int warps = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    if (threadIdx.x < 32)
    {
        float t = threadIdx.x < warps ? shared[threadIdx.x] : -INFINITY;
        t = warp_max(t);
        if (threadIdx.x == 0) shared[0] = t;
    }
    __syncthreads();
    return shared[0];
}

static int gSms = 0;

static int sm_count()
{
    if (gSms == 0)
    {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&gSms, cudaDevAttrMultiProcessorCount, dev);
        if (gSms <= 0) gSms = 64;
    }
    return gSms;
}

// What a verify's Gated DeltaNet leaves in its layer's snapshot (floats): the state before its rows
// [nv, kd, vd], then for up to kGdnFewRows rows the unit keys [rows, nk·kd], Δ [rows, nv·vd] and the decays
// [rows, nv]. Row r turns S into decay·S + k·Δ, so the state after any row follows from these with the
// kernel's own arithmetic (amqe_gdn_restore), where a state a row was 2 MB a layer to write.
constexpr int kGdnFewRows = 8;
struct GdnSnap
{
    int nk, nv, kd, vd;
    __host__ __device__ long long keys() const { return (long long)nv * kd * vd; }
    __host__ __device__ long long deltas() const { return keys() + (long long)kGdnFewRows * nk * kd; }
    __host__ __device__ long long decays() const { return deltas() + (long long)kGdnFewRows * nv * vd; }
    __host__ __device__ long long floats() const { return (decays() + (long long)kGdnFewRows * nv + 3) & ~3LL; }
};
