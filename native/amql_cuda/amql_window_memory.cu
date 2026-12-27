// amql_window_memory.cu — what a stack of mixed residual streams with
// window-and-memory attention needs beside the engine's own kernels. The CPU
// references are src/Amql.Inference/GenericRuntime.WindowMemory.cs,
// StreamMixKernel.cs, IndexScoreKernel.cs and ActivationQuant.cs; the P/Invoke
// declarations GpuEngine.WindowMemory.cs.
//
//   amqe_mix_coefficients       a row's read, write and doubly-stochastic mix coefficients
//   amqe_stream_read_rows       out[r] = Σ_s read[r][s] · x[r][s]
//   amqe_stream_mix_write       y[r][k] = write[r][k] · branch[r] + Σ_j mix[r][j][k] · x[r][j]
//   amqe_round_blocks           rows rounded in place to a block-scaled FP8 or FP4 grid
//   amqe_rotate_pairs           trailing pairs of every group rotated by the row's position
//   amqe_attend_rows            attention over a window of rows and a list of others, with a sink
//   amqe_select_keys            each row's best keys (and best blocks of keys) by Σ_h w_h · relu(q_h · key)
//   amqe_pool_softmax           groups of rows pooled by a softmax a channel
//   amqe_route_sqrt_softplus    top-k experts by √softplus + bias, weights normalised over the chosen
//   amqe_values_to_ints         whole numbers held as f32, as int32
//   amqe_clamped_experts_up     w · silu(min(gate·x, c)) · clamp(up·x, ±c) of each chosen expert
//   amqe_clamped_experts_down   its down projection, a part a (row, expert) pair
//   amqe_sum_parts              the parts of a row's experts summed in order
//   amqe_clamped_swiglu         silu(min(g, c)) · clamp(u, ±c)
//
// Nothing here knows a model: every width, count and layout is the caller's.
// No kernel keeps state, and a row's arithmetic never depends on which other
// rows share its launch. Positions, key numbers and block numbers are whole
// numbers held as f32 (exact to 2^24), −1 for none.

#include "amql_engine.h"
#include <math.h>

namespace {

unsigned wm_grid(long long total, int threads) { return (unsigned)((total + threads - 1) / threads); }

// ── residual streams ────────────────────────────────────────────────────────

constexpr int kMaxStreams = 8;

struct MixArgs
{
    const float* x; const float* projected; const float* base; const float* scale;
    int streams, hidden, iterations; float normEps, eps;
    float* read; float* write; float* mix;
};

__device__ void mix_columns(float* m, int s, float eps)
{
    for (int k = 0; k < s; k++)
    {
        float sum = 0.f;
        for (int j = 0; j < s; j++) sum += m[j * s + k];
        for (int j = 0; j < s; j++) m[j * s + k] /= sum + eps;
    }
}

// One block a row: the block sums the row's squares, one thread does the rest.
__global__ void mix_coefficients_kernel(MixArgs a)
{
    pdl_enter();
    __shared__ float red[32];
    const int r = blockIdx.x, s = a.streams;
    const long long width = (long long)s * a.hidden;
    const float* x = a.x + r * width;
    float squares = 0.f;
    for (long long i = threadIdx.x; i < width; i += blockDim.x) squares = fmaf(x[i], x[i], squares);
    squares = block_sum(squares, red);
    if (threadIdx.x != 0) return;
    const float inv = rsqrtf(squares / (float)width + a.normEps);
    const float* p = a.projected + (long long)r * (2 + s) * s;
    float* read = a.read + (long long)r * s;
    float* write = a.write + (long long)r * s;
    for (int j = 0; j < s; j++)
    {
        read[j] = sigmoidf_(p[j] * inv * a.scale[0] + a.base[j]) + a.eps;
        write[j] = 2.f * sigmoidf_(p[s + j] * inv * a.scale[1] + a.base[s + j]);
    }
    float m[kMaxStreams * kMaxStreams];
    for (int j = 0; j < s; j++)
    {
        float top = -INFINITY, sum = 0.f;
        for (int k = 0; k < s; k++)
        {
            const int at = 2 * s + j * s + k;
            m[j * s + k] = p[at] * inv * a.scale[2] + a.base[at];
            top = fmaxf(top, m[j * s + k]);
        }
        for (int k = 0; k < s; k++)
        {
            m[j * s + k] = expf(m[j * s + k] - top);
            sum += m[j * s + k];
        }
        for (int k = 0; k < s; k++) m[j * s + k] = m[j * s + k] / sum + a.eps;
    }
    mix_columns(m, s, a.eps);
    for (int it = 1; it < a.iterations; it++)
    {
        for (int j = 0; j < s; j++)
        {
            float sum = 0.f;
            for (int k = 0; k < s; k++) sum += m[j * s + k];
            for (int k = 0; k < s; k++) m[j * s + k] /= sum + a.eps;
        }
        mix_columns(m, s, a.eps);
    }
    float* mix = a.mix + (long long)r * s * s;
    for (int i = 0; i < s * s; i++) mix[i] = m[i];
}

__global__ void stream_read_rows_kernel(const float* x, const float* read, float* out, int streams, int hidden, long long total)
{
    pdl_enter();
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const long long r = idx / hidden;
    const float* row = x + r * streams * hidden + idx % hidden;
    float v = 0.f;
    for (int s = 0; s < streams; s++) v = fmaf(read[r * streams + s], row[(long long)s * hidden], v);
    out[idx] = v;
}

__global__ void stream_mix_write_kernel(const float* branch, const float* x, const float* write, const float* mix, float* y,
    int streams, int hidden, long long total)
{
    pdl_enter();
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const long long r = idx / hidden;
    const long long at = r * streams * hidden + idx % hidden;
    const float b = branch[idx];
    float in[kMaxStreams];
    for (int j = 0; j < streams; j++) in[j] = x[at + (long long)j * hidden];
    for (int k = 0; k < streams; k++)
    {
        float v = write[r * streams + k] * b;
        for (int j = 0; j < streams; j++) v = fmaf(mix[(r * streams + j) * streams + k], in[j], v);
        y[at + (long long)k * hidden] = v;
    }
}

// ── block-scaled rounding ───────────────────────────────────────────────────

// 2^ceil(log2 v) for a positive normal f32, from its bits.
__device__ __forceinline__ float pow2_ceil(float v)
{
    const int bits = __float_as_int(v);
    const int exponent = ((bits >> 23) & 0xff) + ((bits & 0x7fffff) != 0 ? 1 : 0);
    return exponent > 0 ? __int_as_float(exponent << 23) : __int_as_float(0x00400000);
}

// The E4M3 value nearest to v (|v| <= 448), ties to even.
__device__ __forceinline__ float round_e4m3(float v)
{
    const float a = fabsf(v);
    int exponent = ((__float_as_int(a) >> 23) & 0xff) - 127;
    if (exponent < -6) exponent = -6;
    const float up = __int_as_float((127 + 3 - exponent) << 23), down = __int_as_float((127 - 3 + exponent) << 23);
    return copysignf(rintf(a * up) * down, v);
}

// One thread a block of elements. kind 0: E4M3 with a power-of-two scale; 1: E2M1
// with a power-of-two scale; 2: E2M1 with an E4M3 scale.
__global__ void round_blocks_kernel(float* x, long long blocks, int block, int kind)
{
    pdl_enter();
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    float* v = x + b * block;
    float amax = 0.f;
    for (int i = 0; i < block; i++) amax = fmaxf(amax, fabsf(v[i]));
    if (kind == 0)
    {
        const float s = pow2_ceil(fmaxf(amax, 1e-4f) * (1.f / 448.f));
        for (int i = 0; i < block; i++) v[i] = round_e4m3(fminf(fmaxf(v[i] / s, -448.f), 448.f)) * s;
        return;
    }
    const float s = kind == 1 ? pow2_ceil(fmaxf(amax, 6.f * 1.17549435e-38f) * (1.f / 6.f))
                              : round_e4m3(fminf(fmaxf(amax, 6.f * 0.001953125f) / 6.f, 448.f));
    for (int i = 0; i < block; i++) v[i] = e2m1_of(e2m1_code(fminf(fmaxf(v[i] / s, -6.f), 6.f))) * s;
}

// ── rotary pairs ────────────────────────────────────────────────────────────

struct RotateArgs
{
    float* x; const float* frequencies; const float* positions;
    int groups, groupWidth, pairs, inverse; long long total;
};

__global__ void rotate_pairs_kernel(RotateArgs a)
{
    pdl_enter();
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= a.total) return;
    const int p = (int)(idx % a.pairs);
    const long long group = idx / a.pairs, r = group / a.groups;
    // The angle is reduced in f64: at position 2^20 an f32 product has lost the turn's low bits.
    const double angle = (double)a.positions[r] * (double)a.frequencies[p];
    const float t = (float)(angle - rint(angle * 0.15915494309189535) * 6.283185307179586);
    float sn, cs;
    sincosf(t, &sn, &cs);
    if (a.inverse) sn = -sn;
    float* v = a.x + (group + 1) * a.groupWidth - 2 * a.pairs + 2 * p;
    const float c = v[0], d = v[1];
    v[0] = c * cs - d * sn;
    v[1] = c * sn + d * cs;
}

// ── attention over a window and a list ──────────────────────────────────────

struct AttendArgs
{
    const float* q; const float* window; const float* memory; const float* lists; const float* sink;
    int heads, dim, first, span, listed; float scale; float* out;
};

// One block a row and head. A warp scores a key, its lanes across the key's
// elements; then a thread sums one output element over the keys.
__global__ void attend_rows_kernel(AttendArgs a)
{
    pdl_enter();
    __shared__ float red[32];
    extern __shared__ float prob[];
    const int h = blockIdx.x, r = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int last = a.first + r, from = last - a.span + 1 > 0 ? last - a.span + 1 : 0, near = last - from + 1;
    const int total = near + a.listed;
    const float* q = a.q + ((long long)r * a.heads + h) * a.dim;
    const float* list = a.lists + (long long)r * a.listed;   // read only when listed > 0
    const float sink = a.sink[h];
    float top = sink;
    for (int j = warp; j < total; j += warps)
    {
        const float entry = j < near ? 0.f : list[j - near];
        float dot = -INFINITY;
        if (entry >= 0.f)
        {
            const float* key = j < near ? a.window + (long long)(from + j) * a.dim : a.memory + (long long)entry * a.dim;
            dot = 0.f;
            for (int c = lane; c < a.dim; c += 32) dot = fmaf(q[c], key[c], dot);
            dot = warp_sum(dot) * a.scale;
        }
        top = fmaxf(top, dot);
        if (lane == 0) prob[j] = dot;
    }
    top = block_max(top, red);
    float sum = 0.f;
    for (int j = threadIdx.x; j < total; j += blockDim.x)
    {
        const float p = expf(prob[j] - top);   // −inf, a list's empty place, gives 0
        prob[j] = p;
        sum += p;
    }
    const float inv = 1.f / (block_sum(sum, red) + expf(sink - top));
    float* out = a.out + ((long long)r * a.heads + h) * a.dim;
    for (int c = threadIdx.x; c < a.dim; c += blockDim.x)
    {
        float v = 0.f;
        for (int j = 0; j < near; j++) v = fmaf(prob[j], a.window[(long long)(from + j) * a.dim + c], v);
        for (int j = near; j < total; j++)
        {
            const float entry = list[j - near];
            if (entry >= 0.f) v = fmaf(prob[j], a.memory[(long long)entry * a.dim + c], v);
        }
        out[c] = v * inv;
    }
}

// ── choosing keys ───────────────────────────────────────────────────────────

struct SelectKeysArgs
{
    const float* q; const float* w; const float* keys; const float* within;
    int heads, d, withinBlocks, blockSize, ratio; long long position; float wScale;
    float* scores; long long places;   // a row's places: the keys, or the listed blocks' keys

    __device__ long long visible(int r) const { return (position + r + 1) / ratio; }

    // The key a place stands for, or −1.
    __device__ long long key(int r, long long place, long long seen) const
    {
        long long k = place;
        if (within)
        {
            const float b = within[(long long)r * withinBlocks + place / blockSize];
            if (b < 0.f) return -1;
            k = (long long)b * blockSize + place % blockSize;
        }
        return k < seen ? k : -1;
    }
};

constexpr int kKeysAWarp = 16;

// A warp scores a key: a lane a head (32 heads at a time), the query held
// transposed in shared memory so the lanes read it side by side.
__global__ void key_scores_kernel(SelectKeysArgs a)
{
    pdl_enter();
    extern __shared__ float turned[];   // [d][heads]
    const int r = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const long long first = (long long)blockIdx.x * warps * kKeysAWarp, seen = a.visible(r);
    if (first >= a.places || (!a.within && first >= seen)) return;
    const float* q = a.q + (long long)r * a.heads * a.d;
    for (int i = threadIdx.x; i < a.heads * a.d; i += blockDim.x) turned[(i % a.d) * a.heads + i / a.d] = q[i];
    __syncthreads();
    for (int n = 0; n < kKeysAWarp; n++)
    {
        const long long place = first + (long long)n * warps + warp;
        if (place >= a.places) break;
        const long long k = a.key(r, place, seen);
        if (k < 0) continue;
        const float* key = a.keys + k * a.d;
        float total = 0.f;
        for (int h = lane; h < a.heads; h += 32)
        {
            float dot = 0.f;
            for (int c = 0; c < a.d; c++) dot = fmaf(turned[c * a.heads + h], key[c], dot);
            if (dot > 0.f) total = fmaf(dot, a.w[(long long)r * a.heads + h] * a.wScale, total);
        }
        total = warp_sum(total);
        if (lane == 0) a.scores[(long long)r * a.places + place] = total;
    }
}

// best[r][b] = the best score among block b's keys; the block of the newest key counts as the best of all.
__global__ void block_scores_kernel(SelectKeysArgs a, float* best, long long blocks)
{
    pdl_enter();
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    const long long seen = a.visible(r), from = b * a.blockSize;
    if (b >= blocks || from >= seen) return;
    float top = -INFINITY;
    if (from + a.blockSize >= seen) top = INFINITY;
    else for (int i = 0; i < a.blockSize; i++) top = fmaxf(top, a.scores[(long long)r * a.places + from + i]);
    best[(long long)r * blocks + b] = top;
}

// Orders floats as unsigned integers from 1 up (the two zeros alike); 0 is kept for a place that holds no key.
__device__ __forceinline__ unsigned int rank_of(float f)
{
    if (f == 0.f) return 0x80000000u;
    const unsigned int b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// One block a row: the k-th best score by bisection on the ordered bits, then the
// kept keys in ascending order, a tie at the threshold to the earlier key. With
// `block` > 0 the values are blocks' scores and the numbers written are blocks.
__global__ void choose_kernel(SelectKeysArgs a, const float* values, long long places, int block, int k, float* out)
{
    pdl_enter();
    __shared__ int count;
    __shared__ int gtc[256], eqc[256], start[256], eqStart[256];
    const int r = blockIdx.x, tid = threadIdx.x, T = blockDim.x;
    float* list = out + (long long)r * k;
    const float* v = values + (long long)r * places;
    const long long seen = a.visible(r);
    const long long n = block > 0 ? (seen + block - 1) / block : a.within ? places : (seen < places ? seen : places);
    auto number = [&](long long j) -> long long { return block > 0 || !a.within ? j : a.key(r, j, seen); };
    auto rank = [&](long long j) -> unsigned int { return block > 0 || !a.within || a.key(r, j, seen) >= 0 ? rank_of(v[j]) : 0u; };
    for (int t = tid; t < k; t += T) list[t] = -1.f;
    if (tid == 0) count = 0;
    __syncthreads();
    int held = 0;
    if (block > 0 || !a.within) held = tid == 0 ? (int)n : 0;
    else for (long long j = tid; j < n; j += T) held += number(j) >= 0 ? 1 : 0;
    atomicAdd(&count, held);
    __syncthreads();
    unsigned int thr = 1u;   // every held key, when no more than k are
    if (count > k)
    {
        __syncthreads();
        thr = 0u;
        for (int bit = 31; bit >= 0; bit--)
        {
            const unsigned int cand = thr | (1u << bit);
            if (tid == 0) count = 0;
            __syncthreads();
            int c = 0;
            for (long long j = tid; j < n; j += T) c += rank(j) >= cand ? 1 : 0;
            atomicAdd(&count, c);
            __syncthreads();
            if (count >= k) thr = cand;
            __syncthreads();
        }
    }
    else __syncthreads();
    const bool all = thr == 1u;
    const long long chunk = (n + T - 1) / T;
    const long long j0 = tid * chunk < n ? tid * chunk : n, j1 = j0 + chunk < n ? j0 + chunk : n;
    int gt = 0, eq = 0;
    for (long long j = j0; j < j1; j++)
    {
        const unsigned int key = rank(j);
        gt += (all ? key >= 1u : key > thr) ? 1 : 0;
        eq += !all && key == thr ? 1 : 0;
    }
    gtc[tid] = gt;
    eqc[tid] = eq;
    __syncthreads();
    if (tid == 0)
    {
        int above = 0;
        for (int i = 0; i < T; i++) above += gtc[i];
        const int need = k - above;
        int o = 0, before = 0;
        for (int i = 0; i < T; i++)
        {
            start[i] = o;
            eqStart[i] = before;
            const int room = need - before;
            o += gtc[i] + min(eqc[i], room > 0 ? room : 0);
            before += eqc[i];
        }
        count = need;
    }
    __syncthreads();
    const int need = count;
    int o = start[tid], before = eqStart[tid];
    for (long long j = j0; j < j1; j++)
    {
        const unsigned int key = rank(j);
        if (all ? key >= 1u : key > thr) list[o++] = (float)number(j);
        else if (!all && key == thr)
        {
            if (before < need) list[o++] = (float)number(j);
            before++;
        }
    }
}

// ── pooling ─────────────────────────────────────────────────────────────────

__global__ void pool_softmax_kernel(const float* values, const float* gates, int ratio, int width, float* out, long long total)
{
    pdl_enter();
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const long long at = idx / width * ratio * width + idx % width;
    float top = -INFINITY, weight = 0.f, sum = 0.f;
    for (int i = 0; i < ratio; i++) top = fmaxf(top, gates[at + (long long)i * width]);
    for (int i = 0; i < ratio; i++)
    {
        const float p = expf(gates[at + (long long)i * width] - top);
        weight += p;
        sum += p * values[at + (long long)i * width];
    }
    out[idx] = sum / weight;
}

// ── routed experts with a clamped gate ──────────────────────────────────────

constexpr int kMaxExperts = 2048;

// One block a row. The best expert is taken k times, a tie to the lower number.
__global__ void route_sqrt_softplus_kernel(const float* logits, const float* bias, int experts, int topK, float routeScale, float* idx, float* wt)
{
    pdl_enter();
    __shared__ float key[kMaxExperts];
    __shared__ int best[128];
    const int r = blockIdx.x, tid = threadIdx.x, T = blockDim.x;
    const float* row = logits + (long long)r * experts;
    float* chosen = idx + (long long)r * topK;
    float* weights = wt + (long long)r * topK;
    auto score = [&](int e) { const float v = row[e]; return sqrtf(fmaxf(v, 0.f) + log1pf(expf(-fabsf(v)))); };
    for (int e = tid; e < experts; e += T) key[e] = score(e) + (bias ? bias[e] : 0.f);
    float total = 0.f;   // thread 0's
    for (int k = 0; k < topK; k++)
    {
        __syncthreads();
        int b = -1;
        for (int e = tid; e < experts; e += T)
            if (key[e] != -INFINITY && (b < 0 || key[e] > key[b])) b = e;
        best[tid] = b;
        __syncthreads();
        if (tid == 0)
        {
            int top = -1;
            for (int t = 0; t < T; t++)
            {
                const int e = best[t];
                if (e >= 0 && (top < 0 || key[e] > key[top] || (key[e] == key[top] && e < top))) top = e;
            }
            chosen[k] = (float)top;
            weights[k] = score(top);
            total += weights[k];
            key[top] = -INFINITY;
        }
    }
    if (tid == 0)
        for (int k = 0; k < topK; k++) weights[k] = weights[k] / (total + 1e-20f) * routeScale;
}

__global__ void values_to_ints_kernel(const float* x, int* out, long long total)
{
    pdl_enter();
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) out[idx] = (int)x[idx];
}

__device__ __forceinline__ float clamped_glu(float gate, float up, float limit)
{
    return silu(fminf(gate, limit)) * fminf(fmaxf(up, -limit), limit);
}

__global__ void clamped_swiglu_kernel(const float* gate, const float* up, float* out, long long total, float limit)
{
    pdl_enter();
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) out[idx] = clamped_glu(gate[idx], up[idx], limit);
}

// 32 weights from idx (a multiple of 32).
template <typename WT>
__device__ __forceinline__ void load32(const WT* w, const unsigned char* scales, long long idx, float* o)
{
    #pragma unroll
    for (int i = 0; i < 32; i += 8) loadw(w, scales, idx + i, o + i);
}
__device__ __forceinline__ void load32(const Fp4Mx* w, const unsigned char* scales, long long idx, float* o)
{
    const uint4 q = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const unsigned char*>(w) + (idx >> 1)));
    const float s = fp4_block_scale(w, scales, idx);
    decode8_fp4(q.x, s, o);
    decode8_fp4(q.y, s, o + 8);
    decode8_fp4(q.z, s, o + 16);
    decode8_fp4(q.w, s, o + 24);
}

// Pairs of a row and an expert, those of one expert read together: a group is
// [expert, pairs, pair 0..7] ints, and its rows share one read of the weights.
// Without groups, pair p's expert is idx[p].
constexpr int kGroupInts = 10;

struct ClampedExperts
{
    const void* w; const unsigned char* scales;
    const float* in;        // up: rows [rows x hidden]; down: the middle [pairs x inter]
    const float* weights;   // up: [pairs]
    const int* idx; const int* groups;
    int topK, inter, hidden; float limit;
    float* out;             // up: the middle [pairs x inter]; down: the parts [pairs x hidden]
};

template <int R>
__device__ __forceinline__ int group_of(const ClampedExperts& a, int g, int* pair)
{
    if (!a.groups)
    {
        pair[0] = g;
        return a.idx[g];
    }
    const int* e = a.groups + (long long)g * kGroupInts;
    #pragma unroll
    for (int i = 0; i < R; i++) pair[i] = i < e[1] ? e[2 + i] : -1;
    return e[0];
}

// A thread an element of the middle: its gate row and its up row.
template <typename WT, int R>
__global__ void clamped_up_kernel(ClampedExperts a)
{
    pdl_enter();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= a.inter) return;
    int pair[R];
    const long long e = group_of<R>(a, blockIdx.y, pair);
    const WT* w = static_cast<const WT*>(a.w);
    const long long gate = (e * 2 * a.inter + j) * a.hidden, up = gate + (long long)a.inter * a.hidden;
    const float* x[R];
    float g[R], u[R];
    #pragma unroll
    for (int i = 0; i < R; i++)
    {
        x[i] = a.in + (long long)((pair[i] < 0 ? pair[0] : pair[i]) / a.topK) * a.hidden;
        g[i] = u[i] = 0.f;
    }
    float gw[32], uw[32];
    for (int c = 0; c < a.hidden; c += 32)
    {
        load32(w, a.scales, gate + c, gw);
        load32(w, a.scales, up + c, uw);
        #pragma unroll
        for (int i = 0; i < R; i++)
        {
            #pragma unroll
            for (int k = 0; k < 32; k += 4)
            {
                const float4 v = *reinterpret_cast<const float4*>(x[i] + c + k);
                g[i] = fmaf(gw[k], v.x, g[i]); g[i] = fmaf(gw[k + 1], v.y, g[i]);
                g[i] = fmaf(gw[k + 2], v.z, g[i]); g[i] = fmaf(gw[k + 3], v.w, g[i]);
                u[i] = fmaf(uw[k], v.x, u[i]); u[i] = fmaf(uw[k + 1], v.y, u[i]);
                u[i] = fmaf(uw[k + 2], v.z, u[i]); u[i] = fmaf(uw[k + 3], v.w, u[i]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < R; i++)
        if (pair[i] >= 0) a.out[(long long)pair[i] * a.inter + j] = a.weights[pair[i]] * clamped_glu(g[i], u[i], a.limit);
}

template <typename WT, int R>
__global__ void clamped_down_kernel(ClampedExperts a)
{
    pdl_enter();
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= a.hidden) return;
    int pair[R];
    const long long e = group_of<R>(a, blockIdx.y, pair);
    const WT* w = static_cast<const WT*>(a.w);
    const long long base = (e * a.hidden + o) * a.inter;
    const float* x[R];
    float acc[R];
    #pragma unroll
    for (int i = 0; i < R; i++)
    {
        x[i] = a.in + (long long)(pair[i] < 0 ? pair[0] : pair[i]) * a.inter;
        acc[i] = 0.f;
    }
    float dw[32];
    for (int c = 0; c < a.inter; c += 32)
    {
        load32(w, a.scales, base + c, dw);
        #pragma unroll
        for (int i = 0; i < R; i++)
        {
            #pragma unroll
            for (int k = 0; k < 32; k += 4)
            {
                const float4 v = *reinterpret_cast<const float4*>(x[i] + c + k);
                acc[i] = fmaf(dw[k], v.x, acc[i]); acc[i] = fmaf(dw[k + 1], v.y, acc[i]);
                acc[i] = fmaf(dw[k + 2], v.z, acc[i]); acc[i] = fmaf(dw[k + 3], v.w, acc[i]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < R; i++)
        if (pair[i] >= 0) a.out[(long long)pair[i] * a.hidden + o] = acc[i];
}

template <typename WT, int R>
int launch_clamped(Engine* e, bool up, int count, const ClampedExperts& a)
{
    if (up) launch(clamped_up_kernel<WT, R>, dim3(wm_grid(a.inter, 128), count), 128, 0, e->stream, a);
    else launch(clamped_down_kernel<WT, R>, dim3(wm_grid(a.hidden, 128), count), 128, 0, e->stream, a);
    return ok(cudaGetLastError());
}

template <typename WT>
int launch_clamped_sizes(Engine* e, bool up, ClampedExperts a, const int* sizes)
{
    int rc = 0;
    const int* groups = a.groups;
    if (sizes[0] > 0) rc = launch_clamped<WT, 1>(e, up, sizes[0], a);
    if (!groups) return rc;
    a.groups += (long long)sizes[0] * kGroupInts;
    if (!rc && sizes[1] > 0) rc = launch_clamped<WT, 2>(e, up, sizes[1], a);
    a.groups += (long long)sizes[1] * kGroupInts;
    if (!rc && sizes[2] > 0) rc = launch_clamped<WT, 4>(e, up, sizes[2], a);
    a.groups += (long long)sizes[2] * kGroupInts;
    if (!rc && sizes[3] > 0) rc = launch_clamped<WT, 8>(e, up, sizes[3], a);
    return rc;
}

// Weight types as the managed side numbers them (GpuEngine: BF16 0, F32 1, MXFP4 3, MXFP8 4).
int clamped_experts(Engine* e, bool up, int type, const ClampedExperts& a, const int* sizes)
{
    if (a.hidden % 32 != 0 || a.inter % 32 != 0 || (type >= 2 && !a.scales)) return -100;
    switch (type)
    {
        case 0: return launch_clamped_sizes<__nv_bfloat16>(e, up, a, sizes);
        case 1: return launch_clamped_sizes<float>(e, up, a, sizes);
        case 3: return launch_clamped_sizes<Fp4Mx>(e, up, a, sizes);
        case 4: return launch_clamped_sizes<Fp8Mx>(e, up, a, sizes);
        default: return -100;
    }
}

__global__ void sum_parts_kernel(const float* parts, int count, int width, float* out, long long total)
{
    pdl_enter();
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float* p = parts + idx / width * count * width + idx % width;
    float v = 0.f;
    for (int k = 0; k < count; k++) v += p[(long long)k * width];
    out[idx] = v;
}

}  // namespace

/// Each row's coefficients at a doubly-stochastic site (StreamMixKernel.Coefficients).
/// x [rows, streams · hidden]; projected [rows, (2 + streams) · streams]; base the same width once;
/// scale [3]. read, write [rows, streams], mix [rows, streams, streams]. -100: more than 8 streams.
AMQE_EXPORT int amqe_mix_coefficients(Engine* e, const float* x, const float* projected, const float* base, const float* scale,
    int rows, int streams, int hidden, float normEps, int iterations, float eps, float* read, float* write, float* mix)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || streams < 1 || hidden < 1 || iterations < 1 || !x || !projected || !base || !scale || !read || !write || !mix) return -4301;
    if (streams > kMaxStreams) return -100;
    MixArgs a{ x, projected, base, scale, streams, hidden, iterations, normEps, eps, read, write, mix };
    launch(mix_coefficients_kernel, rows, 256, 0, e->stream, a);
    return ok(cudaGetLastError());
}

/// out [rows, hidden] = Σ_s read[r][s] · x[r][s].
AMQE_EXPORT int amqe_stream_read_rows(Engine* e, const float* x, const float* read, float* out, int rows, int streams, int hidden)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || streams < 1 || hidden < 1 || !x || !read || !out) return -4302;
    const long long total = (long long)rows * hidden;
    launch(stream_read_rows_kernel, wm_grid(total, 256), 256, 0, e->stream, x, read, out, streams, hidden, total);
    return ok(cudaGetLastError());
}

/// y[r][k] = write[r][k] · branch[r] + Σ_j mix[r][j][k] · x[r][j]. y may be x: a column of the streams is read before it is written.
AMQE_EXPORT int amqe_stream_mix_write(Engine* e, const float* branch, const float* x, const float* write, const float* mix, float* y,
    int rows, int streams, int hidden)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || streams < 1 || hidden < 1 || !branch || !x || !write || !mix || !y) return -4303;
    if (streams > kMaxStreams) return -100;
    const long long total = (long long)rows * hidden;
    launch(stream_mix_write_kernel, wm_grid(total, 256), 256, 0, e->stream, branch, x, write, mix, y, streams, hidden, total);
    return ok(cudaGetLastError());
}

/// count floats (whole blocks) rounded in place: a scale a block from its largest magnitude, then every
/// element to the nearest value of the element type at that scale, ties to even (ActivationQuant.Round).
/// kind 0: E4M3, power-of-two scale; 1: E2M1, power-of-two scale; 2: E2M1, E4M3 scale.
AMQE_EXPORT int amqe_round_blocks(Engine* e, float* x, long long count, int block, int kind)
{ AMQL_BIND_DEVICE();
    if (count < 1 || block < 1 || count % block != 0 || !x) return -4304;
    if (kind < 0 || kind > 2) return -100;
    launch(round_blocks_kernel, wm_grid(count / block, 128), 128, 0, e->stream, x, count / block, block, kind);
    return ok(cudaGetLastError());
}

/// The trailing `tail` elements (adjacent pairs) of each of a row's groups turned by
/// positions[r] · frequencies[pair], or back when inverse. x [rows, groups · groupWidth].
AMQE_EXPORT int amqe_rotate_pairs(Engine* e, float* x, int rows, int groups, int groupWidth, int tail, const float* frequencies,
    const float* positions, int inverse)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || groups < 1 || tail < 0 || tail % 2 != 0 || tail > groupWidth || !x || !frequencies || !positions) return -4305;
    if (tail == 0) return 0;
    const RotateArgs a{ x, frequencies, positions, groups, groupWidth, tail / 2, inverse, (long long)rows * groups * (tail / 2) };
    launch(rotate_pairs_kernel, wm_grid(a.total, 256), 256, 0, e->stream, a);
    return ok(cudaGetLastError());
}

/// Row r of q [rows, heads · dim] over rows max(0, first + r − span + 1)..first + r of window
/// [.., dim] and the rows of memory its list names (lists [rows, listed], −1 for none; memory null:
/// none). A row is key and value of every head; sink [heads] is one more logit a head, with no value.
AMQE_EXPORT int amqe_attend_rows(Engine* e, const float* q, int rows, int heads, int dim, const float* window, int first, int span,
    const float* memory, const float* lists, int listed, const float* sink, float scale, float* out)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || heads < 1 || dim < 1 || first < 0 || span < 1 || !q || !window || !sink || !out) return -4306;
    if (!memory || !lists) listed = 0;
    if (listed < 0) return -4306;
    const int seen = span < first + rows ? span : first + rows;
    const size_t bytes = (size_t)(seen + listed) * 4;
    if (bytes > 40 * 1024) return -100;
    const AttendArgs a{ q, window, memory, lists, sink, heads, dim, first, span, listed, scale, out };
    launch(attend_rows_kernel, dim3(heads, rows), 256, bytes, e->stream, a);
    return ok(cudaGetLastError());
}

/// Each row's best topK keys, ascending, −1 past its count, as f32. Row r sees the first
/// (position + r + 1) / ratio keys of keys [.., d], scored Σ_h w[r][h] · wScale · relu(q[r][h] · key).
/// within [rows, withinBlocks] (or null) limits the choice to the keys of the blocks it lists.
/// blocks [rows, topBlocks] (or null) receives the best blocks of blockSize keys by their best key, the
/// newest visible key's always among them; not with within. scores is scratch of `room` floats: a
/// row takes a float a place (the most keys any row sees, or withinBlocks · blockSize) and, with
/// blocks, one a block; the rows run in as many launches as it takes, and -4309 says one does not fit.
AMQE_EXPORT int amqe_select_keys(Engine* e, const float* q, const float* w, int rows, int heads, int d, const float* keys,
    long long position, int ratio, float wScale, const float* within, int withinBlocks, float* blocks, int topBlocks, int blockSize,
    float* scores, long long room, int topK, float* lists)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || heads < 1 || d < 1 || ratio < 1 || position < 0 || topK < 1 || !q || !w || !scores || !lists) return -4307;
    if ((within || blocks) && blockSize < 1) return -4307;
    if (within && blocks) return -4308;
    if ((size_t)heads * d * 4 > 40 * 1024) return -100;
    const long long most = (position + rows) / ratio;
    if (most > 0 && !keys) return -4307;
    long long places = within ? (long long)withinBlocks * blockSize : most;
    if (places < 1) places = 1;
    const long long blockPlaces = blocks ? (places + blockSize - 1) / blockSize : 0;
    const long long tile = room / (places + blockPlaces);
    if (tile < 1) return -4309;
    for (int r0 = 0; r0 < rows; r0 += (int)(tile < rows ? tile : rows))
    {
        const int n = (int)(rows - r0 < tile ? rows - r0 : tile);
        const SelectKeysArgs a{ q + (long long)r0 * heads * d, w + (long long)r0 * heads, keys, within ? within + (long long)r0 * withinBlocks : nullptr,
            heads, d, withinBlocks, blockSize, ratio, position + r0, wScale, scores, places };
        if (most > 0)
            launch(key_scores_kernel, dim3(wm_grid(places, 8 * kKeysAWarp), n), 256, (size_t)heads * d * 4, e->stream, a);
        launch(choose_kernel, n, 256, 0, e->stream, a, (const float*)scores, places, 0, topK, lists + (long long)r0 * topK);
        if (blocks)
        {
            float* best = scores + places * n;
            if (most > 0) launch(block_scores_kernel, dim3(wm_grid(blockPlaces, 256), n), 256, 0, e->stream, a, best, blockPlaces);
            launch(choose_kernel, n, 256, 0, e->stream, a, (const float*)best, blockPlaces, blockSize, topBlocks, blocks + (long long)r0 * topBlocks);
        }
        if (int rc = ok(cudaGetLastError())) return rc;
    }
    return 0;
}

/// out[g] = Σ_i softmax_i(gates[g · ratio + i]) · values[g · ratio + i], a softmax a channel.
AMQE_EXPORT int amqe_pool_softmax(Engine* e, const float* values, const float* gates, int groups, int ratio, int width, float* out)
{ AMQL_BIND_DEVICE();
    if (groups < 1 || ratio < 1 || width < 1 || !values || !gates || !out) return -4310;
    const long long total = (long long)groups * width;
    launch(pool_softmax_kernel, wm_grid(total, 256), 256, 0, e->stream, values, gates, ratio, width, out, total);
    return ok(cudaGetLastError());
}

/// Each row's topK experts by √softplus(logit) + bias (null: none), best first: idx [rows, topK] as
/// f32, wt = √softplus / (the chosen ones' sum + 1e-20) · routeScale.
AMQE_EXPORT int amqe_route_sqrt_softplus(Engine* e, const float* logits, const float* bias, int rows, int experts, int topK, float routeScale,
    float* idx, float* wt)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || topK < 1 || experts < topK || !logits || !idx || !wt) return -4311;
    if (experts > kMaxExperts) return -100;
    launch(route_sqrt_softplus_kernel, rows, 128, 0, e->stream, logits, bias, experts, topK, routeScale, idx, wt);
    return ok(cudaGetLastError());
}

/// out[i] = (int)x[i].
AMQE_EXPORT int amqe_values_to_ints(Engine* e, const float* x, int* out, long long n)
{ AMQL_BIND_DEVICE();
    if (n < 1 || !x || !out) return -4312;
    launch(values_to_ints_kernel, wm_grid(n, 256), 256, 0, e->stream, x, out, n);
    return ok(cudaGetLastError());
}

/// middle[pair][j] = wt[pair] · silu(min(gate_e[j] · x, limit)) · clamp(up_e[j] · x, ±limit), x the pair's
/// row (pair / topK) of x [rows, hidden], e its expert of w [experts, 2 · inter, hidden] (gate rows,
/// then up rows). Without groups sizes[0] is the pairs, pair p's expert idx[p]. With them, groups of
/// [expert, count, 8 pairs] ints in order of size: sizes[0..3] groups of up to 1, 2, 4 and 8 pairs; a group reads
/// its expert once. w is BF16 (type 0), f32 (1), MXFP4 (3) or MXFP8 (4). -100: a form it does not take.
AMQE_EXPORT int amqe_clamped_experts_up(Engine* e, const void* w, const unsigned char* scales, int type, const float* x, const float* wt,
    const int* idx, const int* groups, const int* sizes, int topK, int inter, int hidden, float limit, float* middle)
{ AMQL_BIND_DEVICE();
    if (!w || !x || !wt || (!idx && !groups) || !sizes || topK < 1 || inter < 1 || hidden < 1 || !middle) return -4313;
    return clamped_experts(e, true, type, ClampedExperts{ w, scales, x, wt, idx, groups, topK, inter, hidden, limit, middle }, sizes);
}

/// parts[pair] = down_e · middle[pair], w [experts, hidden, inter]; pairs and groups as above.
AMQE_EXPORT int amqe_clamped_experts_down(Engine* e, const void* w, const unsigned char* scales, int type, const float* middle,
    const int* idx, const int* groups, const int* sizes, int inter, int hidden, float* parts)
{ AMQL_BIND_DEVICE();
    if (!w || !middle || (!idx && !groups) || !sizes || inter < 1 || hidden < 1 || !parts) return -4314;
    return clamped_experts(e, false, type, ClampedExperts{ w, scales, middle, nullptr, idx, groups, 1, inter, hidden, 0.f, parts }, sizes);
}

/// out[r] = Σ_k parts[r · count + k], in order; parts [rows · count, width].
AMQE_EXPORT int amqe_sum_parts(Engine* e, const float* parts, int rows, int count, int width, float* out)
{ AMQL_BIND_DEVICE();
    if (rows < 1 || count < 1 || width < 1 || !parts || !out) return -4315;
    const long long total = (long long)rows * width;
    launch(sum_parts_kernel, wm_grid(total, 256), 256, 0, e->stream, parts, count, width, out, total);
    return ok(cudaGetLastError());
}

/// out = silu(min(gate, limit)) · clamp(up, ±limit), n values.
AMQE_EXPORT int amqe_clamped_swiglu(Engine* e, const float* gate, const float* up, float* out, long long n, float limit)
{ AMQL_BIND_DEVICE();
    if (n < 1 || !gate || !up || !out) return -4316;
    launch(clamped_swiglu_kernel, wm_grid(n, 256), 256, 0, e->stream, gate, up, out, n, limit);
    return ok(cudaGetLastError());
}
