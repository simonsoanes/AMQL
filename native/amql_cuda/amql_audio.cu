// amql_audio.cu — what an audio encoder needs beside the projections, norms and
// prompt attention the text engine already has: the log-mel front end, and the
// layout changes around a 2-D convolution run as a GEMM (im2col).

#include "amql_engine.h"

// ── log-mel front end ─────────────────────────────────────────────────────
// One block per frame: the frame windowed into shared memory (the clip read
// through a reflected grid of `length` samples, zero past `samples`),
// its spectrum by direct DFT against a cos/sin table, then the mel filters and
// the log. mel is [bins × frames], bin by bin.

__device__ __forceinline__ float audio_sample(const float* clip, int samples, int length, int i)
{
    if (i < 0) i = -i;
    if (i >= length) i = 2 * (length - 1) - i;
    return i < samples ? clip[i] : 0.f;
}

__global__ void log_mel_frames_kernel(const float* clip, int samples, int length, int fft, int hop,
    const float* window, const float* cosTab, const float* sinTab, const float* filters, int bins,
    int frames, float floorV, int natural, int power1, int start, float specEps, float* mel)
{
    pdl_enter();
    extern __shared__ float sh[];
    float* frame = sh;                 // [fft]
    float* spec = sh + fft;            // [fft/2 + 1]
    const int f = blockIdx.x, freqs = fft / 2 + 1;
    for (int j = threadIdx.x; j < fft; j += blockDim.x)
        frame[j] = window[j] * audio_sample(clip, samples, length, f * hop - start + j);
    __syncthreads();
    for (int k = threadIdx.x; k < freqs; k += blockDim.x)
    {
        const float* c = cosTab + (long long)k * fft;
        const float* s = sinTab + (long long)k * fft;
        double re = 0.0, im = 0.0;
        for (int j = 0; j < fft; j++) { re += (double)(frame[j] * c[j]); im += (double)(frame[j] * s[j]); }
        double p = re * re + im * im + (double)specEps;
        spec[k] = (float)(power1 ? sqrt(p) : p);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < bins; b += blockDim.x)
    {
        const float* w = filters + (long long)b * freqs;
        double v = 0.0;
        for (int k = 0; k < freqs; k++) v += (double)w[k] * spec[k];
        v = v > floorV ? v : floorV;
        mel[(long long)b * frames + f] = natural ? (float)log(v) : (float)log10(v);
    }
}

AMQE_EXPORT int amqe_log_mel_frames(Engine* e, const float* clip, int samples, int length, int fft, int hop,
    const float* window, const float* cosTab, const float* sinTab, const float* filters, int bins, int frames,
    float floorV, int natural, int power1, float* mel)
{ AMQL_BIND_DEVICE();
    if (frames <= 0) return 0;
    size_t smem = (size_t)(fft + fft / 2 + 1) * sizeof(float);
    launch(log_mel_frames_kernel, frames, 256, smem, e->stream, clip, samples, length, fft, hop, window, cosTab, sinTab,
        filters, bins, frames, floorV, natural, power1, fft / 2, 0.f, mel);
    return ok(cudaGetLastError());
}

// The same with frame f starting at sample f·hop − start (fft/2 for centred frames,
// the reflected pad for uncentred ones) and specEps added to re² + im².
AMQE_EXPORT int amqe_log_mel_frames_at(Engine* e, const float* clip, int samples, int length, int fft, int hop,
    const float* window, const float* cosTab, const float* sinTab, const float* filters, int bins, int frames,
    float floorV, int natural, int power1, int start, float specEps, float* mel)
{ AMQL_BIND_DEVICE();
    if (frames <= 0) return 0;
    size_t smem = (size_t)(fft + fft / 2 + 1) * sizeof(float);
    launch(log_mel_frames_kernel, frames, 256, smem, e->stream, clip, samples, length, fft, hop, window, cosTab, sinTab,
        filters, bins, frames, floorV, natural, power1, start, specEps, mel);
    return ok(cudaGetLastError());
}

// The clip's largest value (one block), the floor below it, the offset and
// divisor; frames at or past `total` are zero. mel is [bins × computed], out
// [bins × frames].
__global__ void log_mel_finish_kernel(const float* mel, int bins, int computed, int frames, int total,
    float extra, int hasExtra, float range, float offset, float divisor, float* out)
{
    pdl_enter();
    __shared__ float red[32];
    float top = hasExtra ? extra : -INFINITY;
    long long n = (long long)bins * computed;
    for (long long i = threadIdx.x; i < n; i += blockDim.x) top = fmaxf(top, mel[i]);
    top = block_max(top, red);
    const float lowest = range > 0.f ? top - range : -INFINITY;
    long long m = (long long)bins * frames;
    for (long long i = threadIdx.x; i < m; i += blockDim.x)
    {
        int b = (int)(i / frames), f = (int)(i % frames);
        out[i] = f < total ? (fmaxf(mel[(long long)b * computed + f], lowest) + offset) / divisor : 0.f;
    }
}

AMQE_EXPORT int amqe_log_mel_finish(Engine* e, const float* mel, int bins, int computed, int frames, int total,
    float extra, int hasExtra, float range, float offset, float divisor, float* out)
{ AMQL_BIND_DEVICE();
    launch(log_mel_finish_kernel, 1, 1024, 0, e->stream, mel, bins, computed, frames, total, extra, hasExtra, range,
        offset, divisor, out);
    return ok(cudaGetLastError());
}

// ── 2-D convolution as a GEMM ─────────────────────────────────────────────
// x is [n, h, w, c] (channels last). cols is [n·ho·wo, c·kh·kw], row (n, y, t),
// column (ci, dy, dx): the order of a [c', c, kh, kw] weight, so the GEMM with
// the weight gives [n, ho, wo, c'], channels last again.

__global__ void im2col_nhwc_kernel(const float* x, int n, int h, int w, int c, int kh, int kw, int stride, int pad,
    int ho, int wo, float* cols)
{
    pdl_enter();
    const long long row = blockIdx.x;
    const int k = (int)(row / ((long long)ho * wo)), rem = (int)(row % ((long long)ho * wo));
    const int y = rem / wo, t = rem % wo;
    const int width = c * kh * kw;
    float* out = cols + row * width;
    for (int col = threadIdx.x; col < width; col += blockDim.x)
    {
        const int ci = col / (kh * kw), r = col % (kh * kw), dy = r / kw, dx = r % kw;
        const int iy = y * stride - pad + dy, it = t * stride - pad + dx;
        out[col] = (iy >= 0 && iy < h && it >= 0 && it < w) ? x[(((long long)k * h + iy) * w + it) * c + ci] : 0.f;
    }
}

AMQE_EXPORT int amqe_im2col_nhwc(Engine* e, const float* x, int n, int h, int w, int c, int kh, int kw, int stride,
    int pad, int ho, int wo, float* cols)
{ AMQL_BIND_DEVICE();
    long long rows = (long long)n * ho * wo;
    if (rows <= 0) return 0;
    if (rows > 0x7fffffffLL) return -100;
    launch(im2col_nhwc_kernel, (unsigned)rows, 128, 0, e->stream, x, n, h, w, c, kh, kw, stride, pad, ho, wo, cols);
    return ok(cudaGetLastError());
}

// [n, h, w, c] → rows [n·w, c·h]: row (k, t) holds column ch·h + y.
__global__ void flatten_nhwc_kernel(const float* x, int h, int w, int c, float* out)
{
    pdl_enter();
    const long long row = blockIdx.x;
    const int k = (int)(row / w), t = (int)(row % w);
    const int width = c * h;
    for (int col = threadIdx.x; col < width; col += blockDim.x)
    {
        const int ch = col / h, y = col % h;
        out[row * width + col] = x[(((long long)k * h + y) * w + t) * c + ch];
    }
}

AMQE_EXPORT int amqe_flatten_nhwc(Engine* e, const float* x, int n, int h, int w, int c, float* out)
{ AMQL_BIND_DEVICE();
    long long rows = (long long)n * w;
    if (rows <= 0) return 0;
    launch(flatten_nhwc_kernel, (unsigned)rows, 256, 0, e->stream, x, h, w, c, out);
    return ok(cudaGetLastError());
}
