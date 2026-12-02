// gpu_smoke.cpp — a few of amql_cuda's exports against CPU references, for a
// freshly built library on a new platform (HIP on AMD, or CUDA). Loads the
// library at run time, so it builds with any host C++ compiler:
//
//   clang++ -O2 -std=c++17 gpu_smoke.cpp -o bin\gpu_smoke.exe        (Windows)
//   g++ -O2 -std=c++17 gpu_smoke.cpp -ldl -o bin/gpu_smoke           (Linux)
//
// and runs from bin (next to the library): gpu_smoke [library path].
// Exit code 0 when every check passes.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
static void* open_lib(const char* path) { return (void*)LoadLibraryA(path); }
static void* find(void* lib, const char* name) { return (void*)GetProcAddress((HMODULE)lib, name); }
static const char* kDefaults[] = {"amql_cuda.dll", "amql_hip.dll"};
#else
#include <dlfcn.h>
static void* open_lib(const char* path) { return dlopen(path, RTLD_NOW); }
static void* find(void* lib, const char* name) { return dlsym(lib, name); }
static const char* kDefaults[] = {"./libamql_cuda.so", "./libamql_hip.so"};
#endif

static int gFailures = 0;

static void check(const char* what, bool ok, const char* detail = "")
{
    std::printf("%-44s %s %s\n", what, ok ? "ok  " : "FAIL", detail);
    if (!ok) gFailures++;
}

// Largest |got − want| over the scale of the products that formed them.
static double rel_error(const std::vector<float>& got, const std::vector<double>& want, double scale)
{
    double worst = 0;
    for (size_t i = 0; i < got.size(); i++) worst = std::fmax(worst, std::fabs(got[i] - want[i]) / scale);
    return worst;
}

static float e4m3(unsigned char b)
{
    int e = (b >> 3) & 15, m = b & 7;
    float v = e == 0 ? m * std::ldexp(1.f, -9) : std::ldexp((float)(8 | m), e - 10);
    return (b & 0x80) ? -v : v;
}

static float e2m1(unsigned code)
{
    static const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (code & 8) ? -mag[code & 7] : mag[code & 7];
}

int main(int argc, char** argv)
{
    // gpu_smoke [library] [device]: the library defaults to NVIDIA's, else AMD's,
    // beside the program; device is an ordinal of that library's GPUs (default 0).
    const char* path = argc > 1 ? argv[1] : nullptr;
    void* lib = nullptr;
    if (path)
    {
        lib = open_lib(path);
    }
    else
    {
        for (const char* candidate : kDefaults)
        {
            if ((lib = open_lib(candidate)) != nullptr) { path = candidate; break; }
        }
        if (!lib) path = kDefaults[0];
    }
    int device = argc > 2 ? std::atoi(argv[2]) : 0;
    if (!lib)
    {
        std::printf("cannot load %s\n", path);
        return 2;
    }
#define FN(name, type) auto name = (type)find(lib, #name); if (!name) { std::printf("missing export %s\n", #name); return 2; }
    FN(amql_gpu_backend, const char* (*)());
    FN(amql_cuda_available, int (*)());
    FN(amql_cuda_init, int (*)());
    FN(amql_cuda_malloc, int (*)(void**, size_t));
    FN(amql_cuda_free, int (*)(void*));
    FN(amql_cuda_host_to_device, int (*)(void*, const void*, size_t));
    FN(amql_cuda_gemm_transposed_b_f32, int (*)(const float*, const float*, float*, int, int, int, int, int));
    FN(amql_cuda_nvfp4_upload, int (*)(const unsigned char*, const unsigned char*, int, int, void**));
    FN(amql_cuda_nvfp4_gemm, int (*)(const float*, const void*, float*, int, int, int, float));
    FN(amql_cuda_rms_norm_f32_host, int (*)(float*, const float*, float, float, int, int, int));
    FN(amql_cuda_cholesky_solve_f64, int (*)(double*, int, double*, int, int));
    FN(amql_cuda_shutdown, void (*)());
    FN(amql_gpu_device_count, int (*)());
    FN(amql_gpu_device_info, int (*)(int, char*, int, char*, int, long long*, int*, char*, int));
    FN(amql_gpu_set_device, int (*)(int));
    FN(amql_gpu_get_device, int (*)());
#undef FN

    std::printf("backend: %s (%s)\n", amql_gpu_backend(), path);
    int count = amql_gpu_device_count();
    for (int i = 0; i < count; i++)
    {
        char name[256], arch[64], pci[64];
        long long bytes = 0;
        int integrated = 0;
        if (amql_gpu_device_info(i, name, sizeof name, arch, sizeof arch, &bytes, &integrated, pci, sizeof pci) == 0)
        {
            std::printf("  %c %d: %s, %s, %.1f GiB%s, %s\n", i == device ? '*' : ' ', i, name, arch,
                        bytes / 1073741824.0, integrated ? ", integrated" : "", pci);
        }
    }
    check("select device", amql_gpu_set_device(device) == 0);
    if (gFailures) return 1;
    check("device available", amql_cuda_available() == 1);
    int rc = amql_cuda_init();
    char buf[64];
    std::snprintf(buf, sizeof buf, "rc=%d", rc);
    check("context", rc == 0, buf);
    check("device in use", amql_gpu_get_device() == device);
    if (gFailures) return 1;

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);

    // f32 GEMM, C[m,n] = A[m,k] · W[n,k]ᵀ (cuBLAS / hipBLAS SGEMM).
    {
        const int m = 37, k = 96, n = 50;
        std::vector<float> a(m * k), w(n * k), c(m * n);
        for (auto& v : a) v = uni(rng);
        for (auto& v : w) v = uni(rng);
        std::vector<double> want(m * n);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double s = 0;
                for (int t = 0; t < k; t++) s += (double)a[i * k + t] * w[j * k + t];
                want[i * n + j] = s;
            }
        void* dw = nullptr;
        rc = amql_cuda_malloc(&dw, w.size() * 4);
        if (rc == 0) rc = amql_cuda_host_to_device(dw, w.data(), w.size() * 4);
        if (rc == 0) rc = amql_cuda_gemm_transposed_b_f32(a.data(), (const float*)dw, c.data(), m, k, n, 0, 0);
        double err = rc == 0 ? rel_error(c, want, std::sqrt((double)k)) : 1;
        std::snprintf(buf, sizeof buf, "rc=%d err=%.2e", rc, err);
        check("f32 GEMM vs CPU", rc == 0 && err < 1e-5, buf);
        if (dw) amql_cuda_free(dw);
    }

    // NVFP4 products: one row (the GEMV kernels, FP4/FP8 decode in the kernel)
    // and 40 rows (the prefill: FP16 tiles through GemmEx, or the tensor cores).
    {
        const int k = 128, n = 72;
        const float global = 0.75f;
        std::vector<unsigned char> packed(n * k / 2), scales(n * k / 16);
        for (auto& b : packed) b = (unsigned char)(rng() & 0xFF);
        for (auto& s : scales) s = (unsigned char)(0x28 + rng() % 0x20);   // E4M3 0.125 .. 2
        std::vector<float> wf(n * k);
        for (int r = 0; r < n; r++)
            for (int t = 0; t < k; t++)
            {
                unsigned char pair = packed[(r * k + t) / 2];
                unsigned code = (t & 1) ? pair >> 4 : pair & 15;
                wf[r * k + t] = e2m1(code) * e4m3(scales[r * (k / 16) + t / 16]);
            }
        void* dw = nullptr;
        rc = amql_cuda_nvfp4_upload(packed.data(), scales.data(), n, k, &dw);
        std::snprintf(buf, sizeof buf, "rc=%d", rc);
        check("NVFP4 upload", rc == 0, buf);
        for (int m : {1, 40})
        {
            std::vector<float> a(m * k), c(m * n);
            for (auto& v : a) v = uni(rng);
            std::vector<double> want(m * n);
            double scale = 0;
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                {
                    double s = 0, mag = 0;
                    for (int t = 0; t < k; t++) { s += (double)a[i * k + t] * wf[j * k + t]; mag += std::fabs(a[i * k + t] * wf[j * k + t]); }
                    want[i * n + j] = s * global;
                    scale = std::fmax(scale, mag * global);
                }
            rc = dw ? amql_cuda_nvfp4_gemm(a.data(), dw, c.data(), m, k, n, global) : -100;
            double err = rc == 0 ? rel_error(c, want, scale) : 1;
            // One row is exact up to f32 sums; the prefill rounds activations to FP16.
            double tol = m == 1 ? 1e-5 : 2e-3;
            std::snprintf(buf, sizeof buf, "rc=%d err=%.2e", rc, err);
            char what[64];
            std::snprintf(what, sizeof what, "NVFP4 GEMM m=%d vs CPU", m);
            check(what, rc == 0 && err < tol, buf);
        }
        if (dw) amql_cuda_free(dw);
    }

    // RMSNorm, x ← x / rms(x) · (w + wOff).
    {
        const int rows = 5, cols = 300;
        const float eps = 1e-6f, wOff = 1.f;
        std::vector<float> x(rows * cols), w(cols);
        for (auto& v : x) v = uni(rng) * 3;
        for (auto& v : w) v = uni(rng) * 0.1f;
        std::vector<double> want(rows * cols);
        for (int r = 0; r < rows; r++)
        {
            double ss = 0;
            for (int c = 0; c < cols; c++) ss += (double)x[r * cols + c] * x[r * cols + c];
            double inv = 1 / std::sqrt(ss / cols + eps);
            for (int c = 0; c < cols; c++) want[r * cols + c] = x[r * cols + c] * inv * (w[c] + wOff);
        }
        rc = amql_cuda_rms_norm_f32_host(x.data(), w.data(), wOff, eps, rows, cols, 0);
        double err = rc == 0 ? rel_error(x, want, 1) : 1;
        std::snprintf(buf, sizeof buf, "rc=%d err=%.2e", rc, err);
        check("RMSNorm vs CPU", rc == 0 && err < 1e-5, buf);
    }

    // Cholesky solve in f64 (cuSOLVER / hipSOLVER potrf + potrs).
    {
        const int n = 24, nrhs = 3;
        std::vector<double> m0(n * n), A(n * n), B(n * nrhs), B0;
        for (auto& v : m0) v = uni(rng);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                double s = i == j ? n : 0;
                for (int t = 0; t < n; t++) s += m0[t * n + i] * m0[t * n + j];
                A[j * n + i] = s;   // column-major, symmetric positive definite
            }
        for (auto& v : B) v = uni(rng);
        B0 = B;
        std::vector<double> A0 = A;
        rc = amql_cuda_cholesky_solve_f64(A.data(), n, B.data(), nrhs, 0);
        double worst = 0;
        for (int c = 0; c < nrhs && rc == 0; c++)
            for (int i = 0; i < n; i++)
            {
                double s = 0;
                for (int j = 0; j < n; j++) s += A0[j * n + i] * B[c * n + j];
                worst = std::fmax(worst, std::fabs(s - B0[c * n + i]));
            }
        if (rc < 0)
        {
            // No solver on this device (rocSOLVER ships without kernels for
            // some GPUs): the export must say so, and its callers fall back.
            std::snprintf(buf, sizeof buf, "rc=%d: solver unavailable, reported", rc);
            check("Cholesky solve f64 (A·x = b)", true, buf);
        }
        else
        {
            std::snprintf(buf, sizeof buf, "rc=%d residual=%.2e", rc, worst);
            check("Cholesky solve f64 (A·x = b)", rc == 0 && worst < 1e-9, buf);
        }
    }

    amql_cuda_shutdown();
    std::printf("%s\n", gFailures ? "FAILED" : "all passed");
    return gFailures ? 1 : 0;
}
