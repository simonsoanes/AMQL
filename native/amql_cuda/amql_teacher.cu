// Read a vocabulary tile straight from the serving head. One block per row.
// Use the same scalar decoders as amqe_embed, including for unaligned row widths.
#include "amql_engine.h"

template <typename WT>
static __global__ void teacher_rows_kernel(const WT* w, const unsigned char* scales, const float* rowScale,
    int first, int cols, float* out)
{
    pdl_enter();
    int row = first + blockIdx.x;
    float gain = rowScale ? rowScale[row] : 1.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        out[(long long)blockIdx.x * cols + c] = loadw1(w, scales, (long long)row * cols + c) * gain;
}

AMQE_EXPORT int amqe_teacher_rows(Engine* e, const void* w, int type, const unsigned char* scales,
    const float* rowScale, int first, int count, int cols, float* output)
{
    AMQL_BIND_DEVICE();
    if (!w || !output || first < 0 || count < 1 || cols < 1) return -100;
    auto read = [&](auto ptr) {
        using WT = typename std::remove_pointer<decltype(ptr)>::type;
        launch(teacher_rows_kernel<WT>, count, 256, 0, e->stream, ptr, scales, rowScale, first, cols, output);
    };
    switch (type)
    {
        case 0: read(static_cast<const __nv_bfloat16*>(w)); break;
        case 1: read(static_cast<const float*>(w)); break;
        case 2: read(static_cast<const Fp4Nv*>(w)); break;
        case 3: read(static_cast<const Fp4Mx*>(w)); break;
        case 4: read(static_cast<const Fp8Mx*>(w)); break;
        case 5: read(static_cast<const I8Row*>(w)); break;
        default: return -100;
    }
    return ok(cudaGetLastError());
}
