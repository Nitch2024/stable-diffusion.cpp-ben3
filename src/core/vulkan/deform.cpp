#include "deform_im2col.h"
#include <algorithm>
#include <climits>
#include "core/ggml_extensions.h"
#include "ggml-ext-vulkan.h"

namespace sd_vulkan_deform {
    struct Parameters {
        uint32_t width, height, channels, out_width, rows;
        uint32_t kernel_w, taps, row0;
        int32_t pad_h, pad_w;
        uint32_t x_stride[3], offset_stride[3], mask_stride[3];
        uint32_t offsets[4];
        uint32_t count;
    };
    static_assert(sizeof(Parameters) == 96, "Deform push constant layout mismatch");

    static const ggml_ext_vulkan_api* api(ggml_backend_dev_t device) {
        auto query = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(device), "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }

    static bool supports(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        SDDeformIm2ColParams params;
        if (!service || !service->device_info(device, &info) || !sd_ggml_deform_im2col_describe(node, &params) ||
            info.max_group_size[0] < 256 || info.max_group_invocations < 256 || info.max_push_constants < sizeof(Parameters)) {
            return false;
        }
        const uint64_t count = uint64_t(node->ne[1]) * node->ne[2] * params.kernel_h * params.kernel_w;
        if (count > UINT32_MAX - 255 || (count + 255) / 256 > uint64_t(info.max_group_count[0]) * info.max_group_count[1]) {
            return false;
        }
        const ggml_tensor* tensors[] = {node, node->src[0], node->src[1], node->src[2]};
        for (const auto* t : tensors) {
            if (ggml_nbytes(t) > info.max_buffer_range - (info.buffer_alignment - 1) || ggml_nelements(t) > UINT32_MAX) {
                return false;
            }
            for (int d = 0; d < 4; ++d) {
                if (t->nb[d] / 4 > UINT32_MAX) {
                    return false;
                }
            }
        }
        return true;
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const*, int, void**, size_t* bytes, void*) {
        *bytes = 0;
        return GGML_STATUS_SUCCESS;
    }

    static void destroy(void*, void*) {}

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        auto device         = ggml_backend_get_device(e->backend);
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        SDDeformIm2ColParams params;
        const auto* dst = nodes[0];
        if (!service || !service->device_info(device, &info) || !sd_ggml_deform_im2col_describe(dst, &params)) {
            return GGML_STATUS_FAILED;
        }
        const auto* x                      = dst->src[0];
        const auto* offset                 = dst->src[1];
        const auto* mask                   = dst->src[2];
        ggml_ext_vulkan_binding bindings[] = {{x}, {offset}, {mask}, {dst}};
        ggml_ext_vulkan_buffer_info buffers[4];
        for (int i = 0; i < 4; ++i) {
            if (!service->buffer_info(e->backend, &bindings[i], &buffers[i])) {
                return GGML_STATUS_FAILED;
            }
        }
        Parameters p = {};
        p.width      = uint32_t(x->ne[0]);
        p.height     = uint32_t(x->ne[1]);
        p.channels   = uint32_t(x->ne[2]);
        p.out_width  = uint32_t(dst->ne[1]);
        p.rows       = uint32_t(dst->ne[2]);
        p.kernel_w   = uint32_t(params.kernel_w);
        p.taps       = uint32_t(params.kernel_h * params.kernel_w);
        p.row0       = uint32_t(params.row0);
        p.pad_h      = params.pad_h;
        p.pad_w      = params.pad_w;
        for (int d = 0; d < 3; ++d) {
            p.x_stride[d]      = uint32_t(x->nb[d] / 4);
            p.offset_stride[d] = uint32_t(offset->nb[d] / 4);
            p.mask_stride[d]   = uint32_t(mask->nb[d] / 4);
        }
        for (int d = 0; d < 4; ++d) {
            p.offsets[d] = buffers[d].shader_offset / 4;
        }
        p.count                           = p.out_width * p.rows * p.taps;
        const uint32_t count              = (p.count + 255) / 256;
        const uint32_t width              = std::min(count, info.max_group_count[0]);
        const uint32_t groups[]           = {width, (count + width - 1) / width, 1};
        ggml_ext_vulkan_pipeline pipeline = {};
        pipeline.name                     = "sd.deform_im2col.vulkan";
        pipeline.spirv                    = sd_vulkan_shaders::deform_im2col;
        pipeline.spirv_size               = sizeof(sd_vulkan_shaders::deform_im2col);
        pipeline.binding_count            = 4;
        pipeline.push_constant_size       = sizeof(Parameters);
        return service->dispatch(e->backend, &pipeline, bindings, &p, groups);
    }
}

void sd_ggml_register_vulkan_deform(ggml_backend_dev_t device) {
    if (!sd_vulkan_deform::api(device)) {
        return;
    }
    ggml_ext_kernel_desc desc = {};
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.name                 = "sd.deform_im2col.vulkan.v1";
    desc.op                   = GGML_OP_CUSTOM;
    desc.custom_op            = sd_ggml_deform_im2col_op();
    desc.priority             = 100;
    desc.supports             = sd_vulkan_deform::supports;
    desc.prepare              = sd_vulkan_deform::prepare;
    desc.destroy              = sd_vulkan_deform::destroy;
    desc.execute              = sd_vulkan_deform::execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
}
