#include "core/cpu/registration.h"
#include "core/ggml_extensions.h"

#ifndef SD_USE_UPSTREAM_GGML
#include <cmath>
#include <cstring>

namespace sd_cpu {
    static bool deform_supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        SDDeformIm2ColParams params;
        return sd_ggml_deform_im2col_describe(node, &params);
    }

    static float deform_at(const ggml_tensor* t, int64_t i0, int64_t i1, int64_t i2) {
        return *reinterpret_cast<const float*>(static_cast<const char*>(t->data) + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2]);
    }

    // One task per output pixel row; matches torchvision's modulated bilinear sampling.
    static void deform_compute(ggml_tensor* dst, int ith, int nth, void* user_data) {
        const auto* x      = dst->src[0];
        const auto* offset = dst->src[1];
        const auto* mask   = dst->src[2];
        const SDDeformIm2ColParams p = *static_cast<const SDDeformIm2ColParams*>(user_data);
        const int64_t width = x->ne[0], height = x->ne[1], channels = x->ne[2];
        const int64_t taps = int64_t(p.kernel_h) * p.kernel_w;
        const int64_t ow = dst->ne[1], rows = dst->ne[2];
        auto* output = static_cast<float*>(dst->data);
        for (int64_t row = ith; row < rows; row += nth) {
            const int64_t oy = p.row0 + row;
            for (int64_t ox = 0; ox < ow; ++ox) {
                float* out = output + (row * ow + ox) * channels * taps;
                for (int64_t k = 0; k < taps; ++k) {
                    const int64_t ky = k / p.kernel_w, kx = k % p.kernel_w;
                    const float y    = float(oy - p.pad_h + ky) + deform_at(offset, ox, row, 2 * k);
                    const float xf   = float(ox - p.pad_w + kx) + deform_at(offset, ox, row, 2 * k + 1);
                    const float m    = deform_at(mask, ox, row, k);
                    if (y <= -1.f || y >= float(height) || xf <= -1.f || xf >= float(width)) {
                        for (int64_t c = 0; c < channels; ++c)
                            out[c * taps + k] = 0.f;
                        continue;
                    }
                    const int64_t y0 = int64_t(std::floor(y)), x0 = int64_t(std::floor(xf));
                    const int64_t y1 = y0 + 1, x1 = x0 + 1;
                    const float ly = y - float(y0), lx = xf - float(x0), hy = 1.f - ly, hx = 1.f - lx;
                    const bool v00 = y0 >= 0 && x0 >= 0, v01 = y0 >= 0 && x1 <= width - 1;
                    const bool v10 = y1 <= height - 1 && x0 >= 0, v11 = y1 <= height - 1 && x1 <= width - 1;
                    const float w00 = hy * hx, w01 = hy * lx, w10 = ly * hx, w11 = ly * lx;
                    for (int64_t c = 0; c < channels; ++c) {
                        const float a = v00 ? deform_at(x, x0, y0, c) : 0.f;
                        const float b = v01 ? deform_at(x, x1, y0, c) : 0.f;
                        const float d = v10 ? deform_at(x, x0, y1, c) : 0.f;
                        const float e = v11 ? deform_at(x, x1, y1, c) : 0.f;
                        out[c * taps + k] = m * (w00 * a + w01 * b + w10 * d + w11 * e);
                    }
                }
            }
        }
    }

    static ggml_status deform_prepare(ggml_backend_t, ggml_tensor* const*, int, void**, size_t* bytes, void*) {
        *bytes = 0;
        return GGML_STATUS_SUCCESS;
    }

    static void deform_destroy(void*, void*) {}

    static ggml_status deform_execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int, void*, void*) {
        auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(context->backend));
        auto run = reinterpret_cast<ggml_ext_cpu_parallel_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_cpu_parallel_v1"));
        GGML_ASSERT(run);
        SDDeformIm2ColParams params;
        if (!sd_ggml_deform_im2col_describe(nodes[0], &params))
            return GGML_STATUS_FAILED;
        return run(context->backend, nodes[0], deform_compute, &params);
    }

    void register_deform(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.deform_im2col.cpu.v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_deform_im2col_op();
        desc.priority             = 100;
        desc.supports             = deform_supports;
        desc.prepare              = deform_prepare;
        desc.destroy              = deform_destroy;
        desc.execute              = deform_execute;
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    }
}
#endif
