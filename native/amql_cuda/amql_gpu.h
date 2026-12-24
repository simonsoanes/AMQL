// amql_gpu.h — the GPU platform the engine's sources compile against.
//
// One source tree, two vendors. Built by nvcc it is CUDA: the CUDA runtime,
// cuBLAS, cuSOLVER and cuBLASLt, and nothing below the first #else matters.
// Built by hipcc (AMQL_HIP, set by build-hip.cmd / build-hip.sh) it is HIP on
// AMD: the CUDA names the sources use are mapped onto HIP, hipBLAS and
// hipSOLVER, and the few NVIDIA-only pieces get portable versions:
//
//   - FP8 (E4M3) and FP4 (E2M1) conversions: in software, bit-exact with
//     the CUDA intrinsics they stand in for (round to nearest even, satfinite).
//   - Warp shuffles and ballots: HIP's own, without the CUDA mask. The
//     kernels assume a 32-lane warp, so HIP builds target wave32 GPUs only
//     (RDNA: gfx10xx, gfx11xx, gfx12xx); a wave64 target is refused below.
//   - Programmatic dependent launch, L2 prefetch hints, cp.async: no-ops or
//     plain loads (see amql_cp_async16 and the pdl_* helpers).
//   - mma.sync (amql_depth.cu's tiled attention): emulated with shuffles.
//   - cuBLASLt's FP4 tensor-core GEMM: absent; that path reports "not
//     available" and the caller takes the FP16 GEMM it already falls back to.

#pragma once

#if defined(AMQL_HIP) || defined(__HIP_PLATFORM_AMD__)
  #ifndef AMQL_HIP
    #define AMQL_HIP 1
  #endif
#endif

#if !defined(AMQL_HIP)

// ── CUDA ───────────────────────────────────────────────────────────────────
//
// (Device selection, shared by both platforms, is at the end of this file.)

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cusolverDn.h>

#define AMQL_GPU_BACKEND "cuda"

// A best-effort L2 prefetch of the line holding p.
#define AMQL_PREFETCH_L2(p) asm volatile("prefetch.global.L2 [%0];" :: "l"(p))
#define AMQL_PREFETCH_L2_EVICT_LAST(p) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p))

// 16 bytes global → shared, asynchronously; commit/wait as cp.async's.
__device__ __forceinline__ void amql_cp_async16(void* sharedDst, const void* globalSrc)
{
    unsigned a = (unsigned)__cvta_generic_to_shared(sharedDst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(globalSrc));
}
#define AMQL_CP_ASYNC_COMMIT() asm volatile("cp.async.commit_group;")
#define AMQL_CP_ASYNC_WAIT(n) asm volatile("cp.async.wait_group " #n ";")

#else

// ── HIP (AMD) ──────────────────────────────────────────────────────────────

#ifndef HIPBLAS_V2
#define HIPBLAS_V2   // hipDataType / hipblasComputeType_t in the Ex GEMMs, as cuBLAS
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hipblas/hipblas.h>
#include <hipsolver/hipsolver.h>
#include <stdint.h>

#define AMQL_GPU_BACKEND "hip"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-pragma"
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "amql kernels assume 32-lane warps: build for a wave32 GPU (RDNA, gfx10xx and later), not wave64"
#endif
#pragma clang diagnostic pop

// Runtime.
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetLastError hipGetLastError
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaDeviceProp hipDeviceProp_t
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMallocHost(p, n) hipHostMalloc((p), (n), hipHostMallocDefault)
#define cudaFreeHost hipHostFree
#define cudaHostAlloc hipHostMalloc
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostAllocPortable hipHostMallocPortable
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaDevAttrPageableMemoryAccessUsesHostPageTables hipDeviceAttributePageableMemoryAccessUsesHostPageTables
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyKind hipMemcpyKind
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaStream_t hipStream_t
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamGetPriority hipStreamGetPriority
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaEvent_t hipEvent_t
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaGraph_t hipGraph_t
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphInstantiate(exec, graph, flags) hipGraphInstantiateWithFlags((exec), (graph), (flags))
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize

// A function, not a macro: the kernels named are often templates whose
// argument lists hold commas.
template <typename F>
static inline hipError_t cudaFuncSetAttribute(F* kernel, hipFuncAttribute attr, int value)
{
    return hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), attr, value);
}

// hipBLAS.
#define cublasHandle_t hipblasHandle_t
#define cublasStatus_t hipblasStatus_t
#define cublasOperation_t hipblasOperation_t
#define cublasComputeType_t hipblasComputeType_t
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
// No TF32 on these GPUs: the "fast" FP32 GEMM is the exact one.
#define CUBLAS_COMPUTE_32F_FAST_TF32 HIPBLAS_COMPUTE_32F
#define CUDA_R_32F HIP_R_32F
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasSetStream hipblasSetStream
#define cublasSgemm hipblasSgemm
#define cublasDgemm hipblasDgemm
#define cublasScopy hipblasScopy
#define cublasSgemmStridedBatched hipblasSgemmStridedBatched
#define cublasGemmEx hipblasGemmEx
#define cublasGemmBatchedEx hipblasGemmBatchedEx
#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx
// Math mode only chooses TF32 on NVIDIA; there is nothing to choose here.
#define CUBLAS_DEFAULT_MATH 0
#define CUBLAS_TF32_TENSOR_OP_MATH 1
#define cublasSetMathMode(handle, mode) ((void)(handle), (void)(mode), HIPBLAS_STATUS_SUCCESS)

// hipSOLVER (its cuSOLVER-compatible Dn API). The fill modes only ever reach
// the solver in these sources.
#define cusolverDnHandle_t hipsolverDnHandle_t
#define cusolverStatus_t hipsolverStatus_t
#define CUSOLVER_STATUS_SUCCESS HIPSOLVER_STATUS_SUCCESS
#define CUBLAS_FILL_MODE_LOWER HIPSOLVER_FILL_MODE_LOWER
#define CUBLAS_FILL_MODE_UPPER HIPSOLVER_FILL_MODE_UPPER
#define cusolverDnCreate hipsolverDnCreate
#define cusolverDnDestroy hipsolverDnDestroy
#define cusolverDnSetStream hipsolverDnSetStream
#define cusolverDnSpotrf_bufferSize hipsolverDnSpotrf_bufferSize
#define cusolverDnDpotrf_bufferSize hipsolverDnDpotrf_bufferSize

// rocSOLVER builds without kernels for some GPUs (HIP SDK 7.2 for Windows:
// none for gfx1032 or gfx1035), and then its calls launch nothing yet report
// success. A solve also checks that its kernels launched, so the callers see
// a failure and fall back instead of reading their inputs back as results.
static inline hipsolverStatus_t amql_solver_launched(hipsolverStatus_t status)
{
    if (status != HIPSOLVER_STATUS_SUCCESS) return status;
    return hipGetLastError() == hipSuccess ? status : HIPSOLVER_STATUS_EXECUTION_FAILED;
}
#define cusolverDnSpotrf(...) ((void)hipGetLastError(), amql_solver_launched(hipsolverDnSpotrf(__VA_ARGS__)))
#define cusolverDnSpotrs(...) ((void)hipGetLastError(), amql_solver_launched(hipsolverDnSpotrs(__VA_ARGS__)))
#define cusolverDnDpotrf(...) ((void)hipGetLastError(), amql_solver_launched(hipsolverDnDpotrf(__VA_ARGS__)))
#define cusolverDnDpotrs(...) ((void)hipGetLastError(), amql_solver_launched(hipsolverDnDpotrs(__VA_ARGS__)))
// QR and the symmetric eigendecomposition of SOAP-Muon (amql_train.cu).
#define CUSOLVER_EIG_MODE_VECTOR HIPSOLVER_EIG_MODE_VECTOR
#define cusolverDnSgeqrf_bufferSize hipsolverDnSgeqrf_bufferSize
#define cusolverDnSorgqr_bufferSize hipsolverDnSorgqr_bufferSize
#define cusolverDnSsyevd_bufferSize hipsolverDnSsyevd_bufferSize
#define cusolverDnDsyevd_bufferSize hipsolverDnDsyevd_bufferSize
#define cusolverDnSgeqrf(...) ((void)hipGetLastError(), amql_solver_launched(hipsolverDnSgeqrf(__VA_ARGS__)))
#define cusolverDnSorgqr(...) ((void)hipGetLastError(), amql_solver_launched(hipsolverDnSorgqr(__VA_ARGS__)))
#define cusolverDnSsyevd(...) ((void)hipGetLastError(), amql_solver_launched(hipsolverDnSsyevd(__VA_ARGS__)))
#define cusolverDnDsyevd(...) ((void)hipGetLastError(), amql_solver_launched(hipsolverDnDsyevd(__VA_ARGS__)))

// The batched Ex GEMM: hipBLAS takes the pointer arrays as const void*[] and
// void*[], where cuBLAS (and the callers) have const void* const*.
static inline hipblasStatus_t amql_hipblasGemmBatchedEx(hipblasHandle_t handle,
    hipblasOperation_t transA, hipblasOperation_t transB, int m, int n, int k,
    const void* alpha, const void* const* A, hipDataType aType, int lda,
    const void* const* B, hipDataType bType, int ldb,
    const void* beta, void* const* C, hipDataType cType, int ldc,
    int batchCount, hipblasComputeType_t computeType, hipblasGemmAlgo_t algo)
{
    return hipblasGemmBatchedEx(handle, transA, transB, m, n, k, alpha,
        const_cast<const void**>(A), aType, lda, const_cast<const void**>(B), bType, ldb,
        beta, const_cast<void**>(C), cType, ldc, batchCount, computeType, algo);
}
#undef cublasGemmBatchedEx
#define cublasGemmBatchedEx amql_hipblasGemmBatchedEx

// BF16. HIP's __float2bfloat16 rounds to nearest even, as CUDA's _rn forms do.
#define __nv_bfloat16 __hip_bfloat16
#define __nv_bfloat162 __hip_bfloat162
__host__ __device__ __forceinline__ __hip_bfloat16 amql_float2bfloat16_rn(float f) { return __float2bfloat16(f); }
__host__ __device__ __forceinline__ __hip_bfloat162 amql_floats2bfloat162_rn(float lo, float hi)
{
    return __float22bfloat162_rn(make_float2(lo, hi));
}
#define __float2bfloat16_rn amql_float2bfloat16_rn
#define __floats2bfloat162_rn amql_floats2bfloat162_rn

// __ldcg: a load that sees other blocks' writes (CUDA caches it in L2 only).
// Here a relaxed device-scope atomic load, which bypasses the non-coherent
// per-CU caches the same way.
template <typename T>
__device__ __forceinline__ T amql_ldcg(const T* p)
{
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#define __ldcg amql_ldcg

// Warp primitives. HIP's take no mask; the lanes taking part are all of them
// in every use here.
#define __shfl_sync(mask, ...) __shfl(__VA_ARGS__)
#define __shfl_xor_sync(mask, ...) __shfl_xor(__VA_ARGS__)
#define __shfl_up_sync(mask, ...) __shfl_up(__VA_ARGS__)
#define __shfl_down_sync(mask, ...) __shfl_down(__VA_ARGS__)
#define __ballot_sync(mask, pred) ((unsigned int)__ballot(pred))

#define AMQL_PREFETCH_L2(p) ((void)(p))
#define AMQL_PREFETCH_L2_EVICT_LAST(p) ((void)(p))

// cp.async as a plain 16-byte copy: every wait is then already satisfied.
__device__ __forceinline__ void amql_cp_async16(void* sharedDst, const void* globalSrc)
{
    *reinterpret_cast<float4*>(sharedDst) = *reinterpret_cast<const float4*>(globalSrc);
}
#define AMQL_CP_ASYNC_COMMIT() ((void)0)
#define AMQL_CP_ASYNC_WAIT(n) ((void)0)

// ── FP8 / FP4 (the cuda_fp8.h / cuda_fp4.h subset the engine uses) ─────────

typedef unsigned char __nv_fp8_storage_t;
typedef unsigned short __nv_fp8x2_storage_t;
typedef unsigned char __nv_fp4x2_storage_t;
enum __nv_fp8_interpretation_t { __NV_E4M3, __NV_E5M2 };
enum __nv_fp4_interpretation_t { __NV_E2M1 };
enum __nv_saturation_t { __NV_NOSAT, __NV_SATFINITE };
enum cudaRoundMode { cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf };

// E4M3 (OCP: bias 7, no infinities, S.1111.111 is NaN) as f32. Exact.
__host__ __device__ __forceinline__ float amql_e4m3_to_float(unsigned char b)
{
    unsigned int e = (b >> 3) & 15u, m = b & 7u;
    float v;
    if ((b & 0x7Fu) == 0x7Fu) v = __builtin_nanf("");
    else if (e == 0) v = (float)m * 0.001953125f;                  // m·2^−9
    else v = __builtin_ldexpf((float)(8u | m), (int)e - 10);        // 1.m·2^(e−7)
    return (b & 0x80u) ? -v : v;
}

// E2M1 (bias 1, no infinities or NaN) as f32. Exact.
__host__ __device__ __forceinline__ float amql_e2m1_to_float(unsigned int code)
{
    unsigned int m = code & 7u;
    float v = m < 4 ? 0.5f * (float)m : m == 4 ? 2.f : m == 5 ? 3.f : m == 6 ? 4.f : 6.f;
    return (code & 8u) ? -v : v;
}

// The raw types' members are _Float16 on HIP, not CUDA's unsigned short:
// they are filled bit for bit from the __half results (exact for every E4M3
// and E2M1 value).
__host__ __device__ __forceinline__ __half_raw amql_float_to_half_raw(float f)
{
    __half h = __float2half_rn(f);
    __half_raw r;
    __builtin_memcpy(&r, &h, sizeof(r));
    return r;
}

__host__ __device__ __forceinline__ __half2_raw amql_floats_to_half2_raw(float lo, float hi)
{
    __half2 h = __floats2half2_rn(lo, hi);
    __half2_raw r;
    __builtin_memcpy(&r, &h, sizeof(r));
    return r;
}

__device__ __forceinline__ __half_raw __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t b, __nv_fp8_interpretation_t)
{
    return amql_float_to_half_raw(amql_e4m3_to_float(b));
}

__device__ __forceinline__ __half2_raw __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t pair, __nv_fp8_interpretation_t)
{
    return amql_floats_to_half2_raw(amql_e4m3_to_float((unsigned char)(pair & 0xFFu)),
                                    amql_e4m3_to_float((unsigned char)(pair >> 8)));
}

__device__ __forceinline__ __half2_raw __nv_cvt_fp4x2_to_halfraw2(__nv_fp4x2_storage_t pair, __nv_fp4_interpretation_t)
{
    return amql_floats_to_half2_raw(amql_e2m1_to_float(pair & 15u), amql_e2m1_to_float(pair >> 4));
}

// f32 → E4M3, round to nearest even; satfinite clamps to ±448, NaN → NaN.
__device__ __forceinline__ __nv_fp8_storage_t __nv_cvt_float_to_fp8(float x, __nv_saturation_t sat, __nv_fp8_interpretation_t)
{
    if (x != x) return 0x7F;
    unsigned char sign = signbit(x) ? 0x80 : 0;
    float a = fabsf(x);
    unsigned char bits;
    if (a < 0.015625f)                         // below 2^−6: subnormal codes m·2^−9
    {
        bits = (unsigned char)rintf(a * 512.f); // 8 rounds up into the smallest normal, 0x08
    }
    else
    {
        int e;
        frexpf(a, &e);
        e -= 1;                                 // a ∈ [2^e, 2^(e+1))
        float m = rintf(ldexpf(a, 3 - e));      // 8..16
        if (m >= 16.f) { m = 8.f; e++; }
        if (e > 8 || (e == 8 && m > 14.f))
            bits = sat == __NV_SATFINITE ? 0x7E : 0x7F;   // 448, or NaN (E4M3 has no infinity)
        else
            bits = (unsigned char)(((e + 7) << 3) | ((int)m - 8));
    }
    return (__nv_fp8_storage_t)(sign | bits);
}

// Two f32s → E2M1 codes (x low nibble), round to nearest even, saturating.
__device__ __forceinline__ unsigned int amql_float_to_e2m1(float x)
{
    float a = fabsf(x);
    unsigned int m = a <= 0.25f ? 0u : a < 0.75f ? 1u : a <= 1.25f ? 2u : a < 1.75f ? 3u
                   : a <= 2.5f ? 4u : a < 3.5f ? 5u : a <= 5.f ? 6u : 7u;
    return m | (signbit(x) ? 8u : 0u);
}

__device__ __forceinline__ __nv_fp4x2_storage_t __nv_cvt_float2_to_fp4x2(float2 v, __nv_fp4_interpretation_t, cudaRoundMode)
{
    return (__nv_fp4x2_storage_t)(amql_float_to_e2m1(v.x) | (amql_float_to_e2m1(v.y) << 4));
}

#endif

// ── device selection (both platforms) ──────────────────────────────────────
//
// The runtime's current device is per host thread, and the managed side
// calls in from many threads. amql_gpu_set_device records the device the
// process uses; every exported function then starts with AMQL_BIND_DEVICE,
// which makes it current on the calling thread the first time that thread
// calls in (a thread-local compare afterwards). Until a device is chosen
// nothing is bound and the runtime's default, device 0, is used, as before.

inline int gAmqlDevice = -1;                 // -1: none chosen (C++17: one per library)
inline thread_local int tAmqlBoundDevice = -1;

static inline void amql_bind_device()
{
    int want = gAmqlDevice;
    if (want >= 0 && tAmqlBoundDevice != want)
    {
        if (cudaSetDevice(want) == cudaSuccess)
        {
            tAmqlBoundDevice = want;
        }
    }
}

#define AMQL_BIND_DEVICE() amql_bind_device()

// ── stream priority (both platforms) ───────────────────────────────────────
// Micromodels (native/amql_micro) are made at the device's highest priority:
// their work is tiny and something waits on every tick. The language models'
// and speech's streams come one level below, the trainer's (amql_train.cu) at
// the lowest, so as SMs come free waiting blocks are scheduled in that order.
// On CUDA a stream made without a priority gets the lowest (HIP's default is in
// the middle of its range). A priority orders only waiting blocks: one that has
// started runs to its end. A device with fewer than three levels has none to
// spare between the two: there both are at the highest, so that serving stays
// ahead of training. With no range the stream is made as before.
static inline cudaError_t amql_priority_stream(cudaStream_t* s, bool micro)
{
    int least = 0, greatest = 0;   // a lower number is a higher priority
    if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess)
    {
        (void)cudaGetLastError();
        least = greatest = 0;
    }
    int priority = !micro && least - greatest >= 2 ? greatest + 1 : greatest;
    return cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, priority);
}

static inline cudaError_t amql_serving_stream(cudaStream_t* s) { return amql_priority_stream(s, false); }
static inline cudaError_t amql_micro_stream(cudaStream_t* s) { return amql_priority_stream(s, true); }

// ── tensor-core fragments ──────────────────────────────────────────────────
// mma.sync m16n8k16 (FP16 in, f32 accumulate) and the FP16 pair it takes; on
// HIP the same product from the same fragment layout, with shuffles.

__device__ __forceinline__ unsigned int half2_bits(float lo, float hi)
{
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned int*>(&h);
}

__device__ __forceinline__ void mma16816(float* c, const unsigned int* a, unsigned int b0, unsigned int b1)
{
#if defined(AMQL_HIP)
    // mma.sync's m16n8k16 (row-major A, column-major B, f32 accumulate) from
    // its own fragment layout, with shuffles. Lane l = 4g + t holds A rows g
    // and g + 8 at columns 2t, 2t + 1 (a[0], a[1]) and 2t + 8, 2t + 9 (a[2],
    // a[3]); B column g at rows 2t, 2t + 1 (b0) and 2t + 8, 2t + 9 (b1); and
    // gets C rows g, g + 8 at columns 2t, 2t + 1. Every lane takes part.
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    auto h2f2 = [](unsigned int bits) { return __half22float2(*reinterpret_cast<const __half2*>(&bits)); };
    float c00 = c[0], c01 = c[1], c10 = c[2], c11 = c[3];
    #pragma unroll
    for (int s = 0; s < 4; s++)
    {
        // A rows g and g + 8, columns 2s, 2s + 1, 2s + 8, 2s + 9: held by lane 4g + s.
        const int src = 4 * g + s;
        float2 r0lo = h2f2(__shfl(a[0], src));
        float2 r1lo = h2f2(__shfl(a[1], src));
        float2 r0hi = h2f2(__shfl(a[2], src));
        float2 r1hi = h2f2(__shfl(a[3], src));
        // B columns 2t, 2t + 1 at the same rows: held by lanes 4(2t) + s, 4(2t + 1) + s.
        float2 b0lo = h2f2(__shfl(b0, 8 * t + s));
        float2 b0hi = h2f2(__shfl(b1, 8 * t + s));
        float2 b1lo = h2f2(__shfl(b0, 8 * t + 4 + s));
        float2 b1hi = h2f2(__shfl(b1, 8 * t + 4 + s));
        c00 = fmaf(r0lo.x, b0lo.x, fmaf(r0lo.y, b0lo.y, fmaf(r0hi.x, b0hi.x, fmaf(r0hi.y, b0hi.y, c00))));
        c01 = fmaf(r0lo.x, b1lo.x, fmaf(r0lo.y, b1lo.y, fmaf(r0hi.x, b1hi.x, fmaf(r0hi.y, b1hi.y, c01))));
        c10 = fmaf(r1lo.x, b0lo.x, fmaf(r1lo.y, b0lo.y, fmaf(r1hi.x, b0hi.x, fmaf(r1hi.y, b0hi.y, c10))));
        c11 = fmaf(r1lo.x, b1lo.x, fmaf(r1lo.y, b1lo.y, fmaf(r1hi.x, b1hi.x, fmaf(r1hi.y, b1hi.y, c11))));
    }
    c[0] = c00; c[1] = c01; c[2] = c10; c[3] = c11;
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
