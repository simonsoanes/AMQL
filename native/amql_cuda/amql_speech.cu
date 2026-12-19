// amql_speech.cu — the ops a convolutional signal program runs beside the
// engine's linear, norm and prompt attention (TowerStep ops over rows
// [time × channels], row-major): conv1d as im2col (then amqe_linear), depthwise
// conv1d, the overlap-add of a transposed conv1d (after a linear to k·c'
// columns), elementwise steps, reductions over time, the codebook gather and
// rotary positions on rows.

#include "amql_engine.h"

// Activation codes of these kernels (the managed side's SpeechAct).
enum { SACT_NONE = 0, SACT_SILU = 1, SACT_GELU_TANH = 2, SACT_RELU = 3, SACT_TANH = 4, SACT_GELU_ERF = 5, SACT_SIGMOID = 6, SACT_ELU = 7 };

__device__ __forceinline__ float speech_act(float x, int act)
{
    switch (act)
    {
        case SACT_SILU: return x / (1.f + expf(-x));
        case SACT_GELU_TANH: return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        case SACT_RELU: return x > 0.f ? x : 0.f;
        case SACT_TANH: return tanhf(x);
        case SACT_GELU_ERF: return 0.5f * x * (1.f + erff(x * 0.7071067811865476f));
        case SACT_SIGMOID: return 1.f / (1.f + expf(-x));
        case SACT_ELU: return x > 0.f ? x : expf(x) - 1.f;
        default: return x;
    }
}

// The input row a tap reads: padMode 0 zeros outside (−1), 1 reflected.
__device__ __forceinline__ int speech_src(int src, int rows, int padMode)
{
    if (src >= 0 && src < rows) return src;
    if (padMode != 1) return -1;
    return src < 0 ? -src : 2 * (rows - 1) - src;
}

// ── conv1d as a GEMM: cols [outRows × c·k], column (ci, t) — a [c', c, k] weight's order ──
__global__ void conv1d_im2col_kernel(const float* x, int rows, int c, int k, int stride, int dilation, int left, int padMode,
    int row0, float* cols)
{
    pdl_enter();
    const long long r = blockIdx.x;               // output row, relative to row0
    const int width = c * k;
    float* out = cols + r * width;
    const int base = (int)(row0 + r) * stride - left;
    for (int col = threadIdx.x; col < width; col += blockDim.x)
    {
        const int ci = col / k, t = col % k;
        const int src = speech_src(base + t * dilation, rows, padMode);
        out[col] = src < 0 ? 0.f : x[(long long)src * c + ci];
    }
}

AMQE_EXPORT int amqe_conv1d_im2col(Engine* e, const float* x, int rows, int c, int k, int stride, int dilation, int left,
    int padMode, int row0, int outRows, float* cols)
{ AMQL_BIND_DEVICE();
    if (outRows <= 0) return 0;
    int threads = c * k >= 256 ? 256 : 128;
    launch(conv1d_im2col_kernel, (unsigned)outRows, threads, 0, e->stream, x, rows, c, k, stride, dilation, left, padMode, row0, cols);
    return ok(cudaGetLastError());
}

// ── depthwise conv1d (one input channel per output channel), stride 1 ──
__global__ void conv1d_depthwise_kernel(const float* x, int rows, int c, const float* w, const float* bias, int k, int dilation,
    int left, int padMode, int outRows, int act, float* y)
{
    pdl_enter();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)outRows * c) return;
    const int r = (int)(i / c), ch = (int)(i % c);
    float acc = bias ? bias[ch] : 0.f;
    for (int t = 0; t < k; t++)
    {
        const int src = speech_src(r - left + t * dilation, rows, padMode);
        if (src >= 0) acc += w[(long long)ch * k + t] * x[(long long)src * c + ch];
    }
    y[i] = speech_act(acc, act);
}

AMQE_EXPORT int amqe_conv1d_depthwise(Engine* e, const float* x, int rows, int c, const float* w, const float* bias, int k,
    int dilation, int left, int padMode, int outRows, int act, float* y)
{ AMQL_BIND_DEVICE();
    long long n = (long long)outRows * c;
    if (n <= 0) return 0;
    launch(conv1d_depthwise_kernel, (unsigned)((n + 255) / 256), 256, 0, e->stream, x, rows, c, w, bias, k, dilation, left,
        padMode, outRows, act, y);
    return ok(cudaGetLastError());
}

// ── transposed conv1d: cols [rows × k·c'] (column t·c' + o, the products of input row r for tap t)
// summed into output row p from every r with p = r·stride + t ──
__global__ void overlap_add_kernel(const float* cols, int rows, int co, int k, int stride, int outRows, const float* bias,
    int act, float* y)
{
    pdl_enter();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)outRows * co) return;
    const int p = (int)(i / co), o = (int)(i % co);
    float acc = bias ? bias[o] : 0.f;
    int hi = p / stride;
    if (hi > rows - 1) hi = rows - 1;
    for (int r = hi; r >= 0; r--)
    {
        const int t = p - r * stride;
        if (t >= k) break;
        acc += cols[(long long)r * k * co + (long long)t * co + o];
    }
    y[i] = speech_act(acc, act);
}

AMQE_EXPORT int amqe_overlap_add(Engine* e, const float* cols, int rows, int co, int k, int stride, int outRows,
    const float* bias, int act, float* y)
{ AMQL_BIND_DEVICE();
    long long n = (long long)outRows * co;
    if (n <= 0) return 0;
    launch(overlap_add_kernel, (unsigned)((n + 255) / 256), 256, 0, e->stream, cols, rows, co, k, stride, outRows, bias, act, y);
    return ok(cudaGetLastError());
}

// ── elementwise ──
// kind 0: act(x); 1: snake-beta with log-stored a (alpha) and b (beta); 2: x · a[col];
// 3: clamp to [lo, hi]; 4: x · b-row (b has bRows rows, 1 = broadcast; x has xRows, 1 = broadcast).
__global__ void speech_elementwise_kernel(const float* x, int xRows, int rows, int cols, int kind, int act, const float* a,
    const float* b, int bRows, float lo, float hi, float* y)
{
    pdl_enter();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)rows * cols) return;
    const int r = (int)(i / cols), c = (int)(i % cols);
    const float v = x[(long long)(xRows == 1 ? 0 : r) * cols + c];
    float out;
    switch (kind)
    {
        case 0: out = speech_act(v, act); break;
        case 1:
        {
            const float s = sinf(v * expf(a[c]));
            out = v + s * s / (expf(b[c]) + lo);
            break;
        }
        case 2: out = v * a[c]; break;
        case 3: out = fminf(fmaxf(v, lo), hi); break;
        default: out = v * b[(long long)(bRows == 1 ? 0 : r) * cols + c]; break;
    }
    y[i] = out;
}

AMQE_EXPORT int amqe_speech_elementwise(Engine* e, const float* x, int xRows, int rows, int cols, int kind, int act,
    const float* a, const float* b, int bRows, float lo, float hi, float* y)
{ AMQL_BIND_DEVICE();
    long long n = (long long)rows * cols;
    if (n <= 0) return 0;
    launch(speech_elementwise_kernel, (unsigned)((n + 255) / 256), 256, 0, e->stream, x, xRows, rows, cols, kind, act, a, b, bRows,
        lo, hi, y);
    return ok(cudaGetLastError());
}

// ── columns: dst[r, dcol + j] = src[(srcRows == 1 ? 0 : r), scol + j] ──
__global__ void copy_cols_kernel(float* dst, int dld, int dcol, const float* src, int sld, int scol, int srcRows, int width,
    int rows)
{
    pdl_enter();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)rows * width) return;
    const int r = (int)(i / width), j = (int)(i % width);
    dst[(long long)r * dld + dcol + j] = src[(long long)(srcRows == 1 ? 0 : r) * sld + scol + j];
}

AMQE_EXPORT int amqe_copy_cols(Engine* e, float* dst, int dld, int dcol, const float* src, int sld, int scol, int srcRows,
    int width, int rows)
{ AMQL_BIND_DEVICE();
    long long n = (long long)rows * width;
    if (n <= 0) return 0;
    launch(copy_cols_kernel, (unsigned)((n + 255) / 256), 256, 0, e->stream, dst, dld, dcol, src, sld, scol, srcRows, width, rows);
    return ok(cudaGetLastError());
}

// ── reductions over rows, one block per column ──
// kind 0: mean → y[c]; 1: softmax over rows → y[r, c]; 2: weighted mean and
// sqrt(max(var, eps)) → y[c], y[cols + c] (weights w [rows × cols], or 1/rows when null).
__global__ void column_reduce_kernel(const float* x, int rows, int cols, int kind, const float* w, float eps, float* y)
{
    pdl_enter();
    __shared__ float red[32];
    const int c = blockIdx.x;
    if (kind == 0)
    {
        float s = 0.f;
        for (int r = threadIdx.x; r < rows; r += blockDim.x) s += x[(long long)r * cols + c];
        s = block_sum(s, red);
        if (threadIdx.x == 0) y[c] = s / rows;
        return;
    }
    if (kind == 1)
    {
        float m = -INFINITY;
        for (int r = threadIdx.x; r < rows; r += blockDim.x) m = fmaxf(m, x[(long long)r * cols + c]);
        m = block_max(m, red);
        float s = 0.f;
        for (int r = threadIdx.x; r < rows; r += blockDim.x) s += expf(x[(long long)r * cols + c] - m);
        s = block_sum(s, red);
        for (int r = threadIdx.x; r < rows; r += blockDim.x) y[(long long)r * cols + c] = expf(x[(long long)r * cols + c] - m) / s;
        return;
    }
    float s = 0.f;
    for (int r = threadIdx.x; r < rows; r += blockDim.x)
        s += (w ? w[(long long)r * cols + c] : 1.f / rows) * x[(long long)r * cols + c];
    const float mean = block_sum(s, red);
    float v = 0.f;
    for (int r = threadIdx.x; r < rows; r += blockDim.x)
    {
        const float d = x[(long long)r * cols + c] - mean;
        v += (w ? w[(long long)r * cols + c] : 1.f / rows) * d * d;
    }
    v = block_sum(v, red);
    if (threadIdx.x == 0)
    {
        y[c] = mean;
        y[cols + c] = sqrtf(fmaxf(v, eps));
    }
}

AMQE_EXPORT int amqe_column_reduce(Engine* e, const float* x, int rows, int cols, int kind, const float* w, float eps, float* y)
{ AMQL_BIND_DEVICE();
    if (rows <= 0 || cols <= 0) return 0;
    launch(column_reduce_kernel, (unsigned)cols, 256, 0, e->stream, x, rows, cols, kind, w, eps, y);
    return ok(cudaGetLastError());
}

// ── codebooks: y[r, :] = Σ_j tables[j][code[r, first + j], :] (tables already divided by their usage) ──
__global__ void codebook_sum_kernel(const float* codes, int ldc, int first, int count, const float* tables, int entries,
    int dim, int rows, float* y)
{
    pdl_enter();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)rows * dim) return;
    const int r = (int)(i / dim), d = (int)(i % dim);
    float acc = 0.f;
    for (int j = 0; j < count; j++)
    {
        int code = (int)codes[(long long)r * ldc + first + j];
        code = code < 0 ? 0 : (code >= entries ? entries - 1 : code);
        acc += tables[((long long)j * entries + code) * dim + d];
    }
    y[i] = acc;
}

AMQE_EXPORT int amqe_codebook_sum(Engine* e, const float* codes, int ldc, int first, int count, const float* tables, int entries,
    int dim, int rows, float* y)
{ AMQL_BIND_DEVICE();
    long long n = (long long)rows * dim;
    if (n <= 0) return 0;
    launch(codebook_sum_kernel, (unsigned)((n + 255) / 256), 256, 0, e->stream, codes, ldc, first, count, tables, entries, dim, rows, y);
    return ok(cudaGetLastError());
}

// ── rotary positions on rows: each head of width d, pairs (i, i + d/2), position pos0 + row ──
__global__ void rope_rows_kernel(float* x, int rows, int width, int d, float theta, int pos0)
{
    pdl_enter();
    const int half = d / 2;
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const int perRow = width / 2;
    if (i >= (long long)rows * perRow) return;
    const int r = (int)(i / perRow), p = (int)(i % perRow);
    const int head = p / half, j = p % half;
    // As the reference: f32 inverse frequency, f32 angle, f32 cos and sin.
    const float inv = 1.f / powf(theta, (float)(2 * j) / (float)d);
    const float angle = (float)(pos0 + r) * inv;
    const float cs = cosf(angle), sn = sinf(angle);
    float* row = x + (long long)r * width + head * d;
    const float x1 = row[j], x2 = row[j + half];
    row[j] = x1 * cs - x2 * sn;
    row[j + half] = x2 * cs + x1 * sn;
}

AMQE_EXPORT int amqe_rope_rows(Engine* e, float* x, int rows, int width, int d, float theta, int pos0)
{ AMQL_BIND_DEVICE();
    long long n = (long long)rows * (width / 2);
    if (n <= 0) return 0;
    launch(rope_rows_kernel, (unsigned)((n + 255) / 256), 256, 0, e->stream, x, rows, width, d, theta, pos0);
    return ok(cudaGetLastError());
}
