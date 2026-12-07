#ifndef __SD_MODEL_MATTING_BIREFNET_HPP__
#define __SD_MODEL_MATTING_BIREFNET_HPP__

#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "core/ggml_extensions.h"
#include "core/ggml_runner.h"
#include "core/util.h"
#include "model/common/ggml_block.hpp"
#include "model/matting/ben3.hpp"

// BiRefNet: Swin Transformer backbone (run at full and half resolution, features
// concatenated), encoder context fusion, and a decoder with deformable ASPP
// attention, gradient attention gates and image-patch inputs at every stage.
struct BiRefNetConfig {
    int embed_dim                   = 192;
    std::array<int, 4> depths       = {2, 2, 18, 2};
    int window_size                 = 12;
    int head_dim                    = 32;
    bool multi_scale_cat            = true;
    int cxt_num                     = 3;
    int squeeze_blocks              = 1;
    std::array<int, 4> channels     = {3072, 1536, 768, 384};  // decoder lateral channels, deepest first
    std::array<int, 5> ipt_channels = {48, 96, 192, 384, 384};  // ipt_blk1..5 outputs
    bool valid                      = false;

    static BiRefNetConfig detect_from_weights(const String2TensorStorage& tensor_storage_map,
                                              const std::string& prefix = "") {
        BiRefNetConfig config;
        auto find_weight = [&](const std::string& name) -> const TensorStorage* {
            auto iter = tensor_storage_map.find(prefix.empty() ? name : prefix + "." + name);
            return iter == tensor_storage_map.end() ? nullptr : &iter->second;
        };
        const TensorStorage* patch = find_weight("bb.patch_embed.proj.weight");
        const TensorStorage* table = find_weight("bb.layers.0.blocks.0.attn.relative_position_bias_table");
        const TensorStorage* lat   = find_weight("decoder.lateral_block2.conv.weight");
        if (patch == nullptr || patch->n_dims != 4 || table == nullptr || lat == nullptr ||
            find_weight("decoder.decoder_block1.dec_att.aspp1.atrous_conv.offset_conv.weight") == nullptr) {
            return config;
        }
        config.embed_dim   = static_cast<int>(patch->ne[3]);
        const int heads    = static_cast<int>(table->ne[0]);
        config.head_dim    = config.embed_dim / heads;
        const int span     = static_cast<int>(std::lround(std::sqrt(static_cast<double>(table->ne[1]))));
        config.window_size = (span + 1) / 2;
        for (int i = 0; i < 4; ++i) {
            int depth = 0;
            while (find_weight("bb.layers." + std::to_string(i) + ".blocks." + std::to_string(depth) + ".norm1.weight") != nullptr) {
                ++depth;
            }
            config.depths[i] = depth;
        }
        const int lat_channels = static_cast<int>(lat->ne[3]);
        config.multi_scale_cat = lat_channels == 2 * config.embed_dim;
        for (int i = 0; i < 4; ++i) {
            config.channels[3 - i] = lat_channels << i;
        }
        for (int i = 0; i < 5; ++i) {
            const TensorStorage* out = find_weight("decoder.ipt_blk" + std::to_string(i + 1) + ".conv_out.weight");
            if (out == nullptr) {
                return config;
            }
            config.ipt_channels[i] = static_cast<int>(out->ne[3]);
        }
        config.squeeze_blocks = 0;
        while (find_weight("squeeze_module." + std::to_string(config.squeeze_blocks) + ".conv_in.weight") != nullptr) {
            ++config.squeeze_blocks;
        }
        config.cxt_num = 0;
        if (config.squeeze_blocks > 0) {
            const TensorStorage* squeeze = find_weight("squeeze_module.0.conv_in.weight");
            int extra                    = static_cast<int>(squeeze->ne[2]) - config.channels[0];
            for (int i = 1; i < 4 && extra > 0; ++i) {
                extra -= config.channels[i];
                ++config.cxt_num;
            }
        }
        config.valid = config.depths[0] > 0 && config.depths[3] > 0 && config.embed_dim % config.head_dim == 0 &&
                       config.window_size > 0 && config.squeeze_blocks > 0;
        if (config.valid) {
            LOG_VERBOSE("birefnet: embed_dim = %d, depths = %d/%d/%d/%d, window = %d, multi-scale cat = %d, cxt = %d",
                        config.embed_dim,
                        config.depths[0], config.depths[1], config.depths[2], config.depths[3],
                        config.window_size,
                        config.multi_scale_cat ? 1 : 0,
                        config.cxt_num);
        }
        return config;
    }
};

// Per-resolution tensors for windowed attention, shared by all blocks of a stage.
struct BiRefNetStageInputs {
    ggml_tensor* rel_index = nullptr;  // I32 [window^2 * window^2]
    ggml_tensor* shift_mask = nullptr; // F32 [N, N, 1, num_windows]
};

static ggml_tensor* birefnet_to_tokens(ggml_context* c, ggml_tensor* x) {
    // [W, H, C, 1] -> [C, W*H]
    x = ggml_reshape_2d(c, x, x->ne[0] * x->ne[1], x->ne[2]);
    return ggml_cont(c, ggml_transpose(c, x));
}

static ggml_tensor* birefnet_to_image(ggml_context* c, ggml_tensor* x, int64_t w, int64_t h) {
    // [C, W*H] -> [W, H, C, 1]
    const int64_t channels = x->ne[0];
    x                      = ggml_cont(c, ggml_transpose(c, x));
    return ggml_reshape_4d(c, x, w, h, channels, 1);
}

static ggml_tensor* birefnet_resize(ggml_context* c, ggml_tensor* x, int64_t w, int64_t h) {
    if (x->ne[0] == w && x->ne[1] == h) {
        return x;
    }
    return ggml_interpolate(c, x, w, h, x->ne[2], x->ne[3], GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
}

class BiRefNetWindowAttention : public GGMLBlock {
    int64_t dim_;
    int64_t heads_;
    int window_;

    void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
        const int span                           = 2 * window_ - 1;
        params["relative_position_bias_table"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, heads_, span * span);
    }

public:
    BiRefNetWindowAttention(int64_t dim, int64_t heads, int window)
        : dim_(dim), heads_(heads), window_(window) {
        blocks["qkv"]  = std::make_shared<Linear>(dim, dim * 3, true);
        blocks["proj"] = std::make_shared<Linear>(dim, dim, true);
    }

    // x: [C, N, nW]; mask: [N, N, 1, nW] or null.
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* rel_index, ggml_tensor* mask) {
        auto c              = ctx->ggml_ctx;
        auto qkv_proj       = std::dynamic_pointer_cast<Linear>(blocks["qkv"]);
        auto out_proj       = std::dynamic_pointer_cast<Linear>(blocks["proj"]);
        const int64_t n     = x->ne[1];
        const int64_t nw    = x->ne[2];
        const int64_t hd    = dim_ / heads_;
        auto qkv            = qkv_proj->forward(ctx, x);  // [3C, N, nW]
        auto view           = [&](int index) {
            auto t = ggml_view_4d(c, qkv, hd, heads_, n, nw, hd * qkv->nb[0], qkv->nb[1], qkv->nb[2], index * dim_ * qkv->nb[0]);
            return ggml_permute(c, t, 0, 2, 1, 3);  // [hd, N, heads, nW] (strided)
        };
        auto split = [&](int index) { return ggml_cont(c, view(index)); };
        auto rel_bias = [&]() {
            auto rel = ggml_get_rows(c, params["relative_position_bias_table"], rel_index);  // [heads, N*N]
            return ggml_reshape_4d(c, ggml_cont(c, ggml_transpose(c, rel)), n, n, heads_, 1);
        };
        if (ctx->flash_attn_enabled) {
            // Relative-position bias (and the shift mask) become the additive attention mask.
            auto bias = rel_bias();
            if (mask != nullptr) {
                bias = ggml_add(c, ggml_repeat_4d(c, bias, n, n, heads_, nw), mask);
            }
            bias     = ggml_cast(c, bias, GGML_TYPE_F16);
            auto k16 = ggml_cast(c, view(1), GGML_TYPE_F16);
            auto v16 = ggml_cast(c, view(2), GGML_TYPE_F16);
            auto out = ggml_flash_attn_ext(c, view(0), k16, v16, bias, 1.f / std::sqrt(static_cast<float>(hd)), 0.f, 0.f);
            out = ggml_reshape_3d(c, out, dim_, n, nw);  // result is [hd, heads, N, nW]
            return out_proj->forward(ctx, out);
        }
        auto q   = split(0);
        auto k   = split(1);
        auto v   = split(2);
        auto kq  = ggml_mul_mat(c, k, q);  // [N_k, N_q, heads, nW]
        kq       = ggml_scale(c, kq, 1.f / std::sqrt(static_cast<float>(hd)));
        kq       = ggml_add(c, kq, rel_bias());
        if (mask != nullptr) {
            kq = ggml_add(c, kq, mask);
        }
        kq       = ggml_soft_max(c, kq);
        auto vt  = ggml_cont(c, ggml_permute(c, v, 1, 0, 2, 3));  // [N, hd, heads, nW]
        auto out = ggml_mul_mat(c, vt, kq);                        // [hd, N_q, heads, nW]
        out      = ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3)); // [hd, heads, N, nW]
        out      = ggml_reshape_3d(c, out, dim_, n, nw);
        return out_proj->forward(ctx, out);
    }
};

class BiRefNetSwinBlock : public GGMLBlock {
    int64_t dim_;
    int window_;
    int shift_;

public:
    BiRefNetSwinBlock(int64_t dim, int64_t heads, int window, int shift)
        : dim_(dim), window_(window), shift_(shift) {
        blocks["norm1"]   = std::make_shared<LayerNorm>(dim, 1e-5f);
        blocks["attn"]    = std::make_shared<BiRefNetWindowAttention>(dim, heads, window);
        blocks["norm2"]   = std::make_shared<LayerNorm>(dim, 1e-5f);
        blocks["mlp.fc1"] = std::make_shared<Linear>(dim, dim * 4, true);
        blocks["mlp.fc2"] = std::make_shared<Linear>(dim * 4, dim, true);
    }

    // x: [C, W*H]
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, int64_t w, int64_t h, const BiRefNetStageInputs& inputs) {
        auto c     = ctx->ggml_ctx;
        auto norm1 = std::dynamic_pointer_cast<LayerNorm>(blocks["norm1"]);
        auto norm2 = std::dynamic_pointer_cast<LayerNorm>(blocks["norm2"]);
        auto attn  = std::dynamic_pointer_cast<BiRefNetWindowAttention>(blocks["attn"]);
        auto fc1   = std::dynamic_pointer_cast<Linear>(blocks["mlp.fc1"]);
        auto fc2   = std::dynamic_pointer_cast<Linear>(blocks["mlp.fc2"]);

        const int64_t ws  = window_;
        const int64_t wp  = (w + ws - 1) / ws * ws;
        const int64_t hp  = (h + ws - 1) / ws * ws;
        const int64_t nww = wp / ws;
        const int64_t nwh = hp / ws;

        auto shortcut = x;
        auto t        = ggml_reshape_3d(c, norm1->forward(ctx, x), dim_, w, h);
        if (wp != w || hp != h) {
            t = ggml_pad(c, t, 0, static_cast<int>(wp - w), static_cast<int>(hp - h), 0);
        }
        if (shift_ > 0) {
            t = ggml_roll(c, t, 0, -shift_, -shift_, 0);
        }
        // Window partition: [C, Wp, Hp] -> [C, ws*ws, nW] with window index wy * nWw + wx.
        t = ggml_reshape_4d(c, t, dim_ * ws, nww, ws, nwh);
        t = ggml_cont(c, ggml_permute(c, t, 0, 2, 1, 3));
        t = ggml_reshape_3d(c, t, dim_, ws * ws, nww * nwh);
        t = attn->forward(ctx, t, inputs.rel_index, shift_ > 0 ? inputs.shift_mask : nullptr);
        // Window reverse.
        t = ggml_reshape_4d(c, t, dim_ * ws, ws, nww, nwh);
        t = ggml_cont(c, ggml_permute(c, t, 0, 2, 1, 3));
        t = ggml_reshape_3d(c, t, dim_, wp, hp);
        if (shift_ > 0) {
            t = ggml_roll(c, t, 0, shift_, shift_, 0);
        }
        if (wp != w || hp != h) {
            t = ggml_cont(c, ggml_view_3d(c, t, dim_, w, h, t->nb[1], t->nb[2], 0));
        }
        x      = ggml_add(c, shortcut, ggml_reshape_2d(c, t, dim_, w * h));
        auto m = fc2->forward(ctx, ggml_gelu_erf(c, fc1->forward(ctx, norm2->forward(ctx, x))));
        return ggml_add(c, x, m);
    }
};

class BiRefNetPatchMerging : public GGMLBlock {
    int64_t dim_;

public:
    explicit BiRefNetPatchMerging(int64_t dim)
        : dim_(dim) {
        blocks["norm"]      = std::make_shared<LayerNorm>(dim * 4, 1e-5f);
        blocks["reduction"] = std::make_shared<Linear>(dim * 4, dim * 2, false);
    }

    // x: [C, W*H] with even W and H -> [2C, W/2*H/2]
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, int64_t w, int64_t h) {
        auto c          = ctx->ggml_ctx;
        const size_t es = ggml_element_size(x);
        auto part       = [&](int py, int px) {
            auto v = ggml_view_3d(c, x, dim_, w / 2, h / 2, 2 * dim_ * es, 2 * w * dim_ * es, (py * w + px) * dim_ * es);
            return ggml_cont(c, v);
        };
        // Reference order: (even y, even x), (odd y, even x), (even y, odd x), (odd y, odd x).
        auto merged = ggml_concat(c, ggml_concat(c, part(0, 0), part(1, 0), 0), ggml_concat(c, part(0, 1), part(1, 1), 0), 0);
        merged      = ggml_reshape_2d(c, merged, dim_ * 4, (w / 2) * (h / 2));
        auto norm   = std::dynamic_pointer_cast<LayerNorm>(blocks["norm"]);
        auto reduce = std::dynamic_pointer_cast<Linear>(blocks["reduction"]);
        return reduce->forward(ctx, norm->forward(ctx, merged));
    }
};

class BiRefNetSwin : public GGMLBlock {
    BiRefNetConfig config_;

public:
    explicit BiRefNetSwin(const BiRefNetConfig& config)
        : config_(config) {
        using P                    = std::pair<int, int>;
        const int dim              = config.embed_dim;
        blocks["patch_embed.proj"] = std::make_shared<Conv2d>(3, dim, P{4, 4}, P{4, 4});
        blocks["patch_embed.norm"] = std::make_shared<LayerNorm>(dim, 1e-5f);
        for (int i = 0; i < 4; ++i) {
            const int64_t stage_dim = int64_t(dim) << i;
            const std::string base  = "layers." + std::to_string(i);
            for (int j = 0; j < config.depths[i]; ++j) {
                const int shift = (j % 2 == 0) ? 0 : config.window_size / 2;
                blocks[base + ".blocks." + std::to_string(j)] =
                    std::make_shared<BiRefNetSwinBlock>(stage_dim, stage_dim / config.head_dim, config.window_size, shift);
            }
            if (i < 3) {
                blocks[base + ".downsample"] = std::make_shared<BiRefNetPatchMerging>(stage_dim);
            }
            blocks["norm" + std::to_string(i)] = std::make_shared<LayerNorm>(stage_dim, 1e-5f);
        }
    }

    // x: [W, H, 3, 1] with W and H multiples of 32. stage_inputs is indexed by stage.
    std::array<ggml_tensor*, 4> forward(GGMLRunnerContext* ctx, ggml_tensor* x, const std::array<BiRefNetStageInputs, 4>& stage_inputs) {
        auto c     = ctx->ggml_ctx;
        auto proj  = std::dynamic_pointer_cast<Conv2d>(blocks["patch_embed.proj"]);
        auto pnorm = std::dynamic_pointer_cast<LayerNorm>(blocks["patch_embed.norm"]);
        auto y     = proj->forward(ctx, x);
        int64_t w  = y->ne[0];
        int64_t h  = y->ne[1];
        auto t     = pnorm->forward(ctx, birefnet_to_tokens(c, y));
        std::array<ggml_tensor*, 4> outs{};
        for (int i = 0; i < 4; ++i) {
            const std::string base = "layers." + std::to_string(i);
            for (int j = 0; j < config_.depths[i]; ++j) {
                auto block = std::dynamic_pointer_cast<BiRefNetSwinBlock>(blocks[base + ".blocks." + std::to_string(j)]);
                t          = block->forward(ctx, t, w, h, stage_inputs[i]);
            }
            auto norm = std::dynamic_pointer_cast<LayerNorm>(blocks["norm" + std::to_string(i)]);
            outs[i]   = birefnet_to_image(c, norm->forward(ctx, t), w, h);
            if (i < 3) {
                auto down = std::dynamic_pointer_cast<BiRefNetPatchMerging>(blocks[base + ".downsample"]);
                t         = down->forward(ctx, t, w, h);
                w /= 2;
                h /= 2;
            }
        }
        return outs;
    }
};

// Modulated deformable convolution (DCNv2) with stride 1.
class BiRefNetDeformConv : public UnaryBlock {
    int64_t in_channels_;
    int64_t out_channels_;
    int kernel_;

    void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
        params["regular_conv.weight"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kernel_, kernel_, in_channels_, out_channels_);
    }

public:
    BiRefNetDeformConv(int64_t in_channels, int64_t out_channels, int kernel)
        : in_channels_(in_channels), out_channels_(out_channels), kernel_(kernel) {
        using P                  = std::pair<int, int>;
        const int pad            = kernel / 2;
        blocks["offset_conv"]    = std::make_shared<Conv2d>(in_channels, 2 * kernel * kernel, P{kernel, kernel}, P{1, 1}, P{pad, pad});
        blocks["modulator_conv"] = std::make_shared<Conv2d>(in_channels, kernel * kernel, P{kernel, kernel}, P{1, 1}, P{pad, pad});
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        auto c            = ctx->ggml_ctx;
        auto offset_conv  = std::dynamic_pointer_cast<Conv2d>(blocks["offset_conv"]);
        auto modulator    = std::dynamic_pointer_cast<Conv2d>(blocks["modulator_conv"]);
        auto offset       = offset_conv->forward(ctx, x);
        auto mask         = ggml_scale(c, ggml_sigmoid(c, modulator->forward(ctx, x)), 2.f);
        const int64_t w   = x->ne[0];
        const int64_t h   = x->ne[1];
        const int64_t ck  = in_channels_ * kernel_ * kernel_;
        auto weight       = ggml_reshape_2d(c, params["regular_conv.weight"], ck, out_channels_);
        const int pad     = kernel_ / 2;
        // Bound the column buffer to about 64M floats per tile.
        const int64_t max_rows = std::max<int64_t>(1, (int64_t(64) << 20) / std::max<int64_t>(1, ck * w));
        ggml_tensor* out       = nullptr;
        for (int64_t row0 = 0; row0 < h; row0 += max_rows) {
            const int64_t rows    = std::min(max_rows, h - row0);
            auto offset_tile      = ggml_view_4d(c, offset, w, rows, offset->ne[2], 1, offset->nb[1], offset->nb[2], offset->nb[3], row0 * offset->nb[1]);
            auto mask_tile        = ggml_view_4d(c, mask, w, rows, mask->ne[2], 1, mask->nb[1], mask->nb[2], mask->nb[3], row0 * mask->nb[1]);
            SDDeformIm2ColParams p = {kernel_, kernel_, pad, pad, static_cast<int32_t>(row0)};
            ggml_tensor* inputs[]  = {x, offset_tile, mask_tile};
            auto cols              = ggml_ext_op_create(c, sd_ggml_deform_im2col_op(), inputs, 3, &p);  // [ck, W, rows]
            cols                   = ggml_reshape_2d(c, cols, ck, w * rows);
            auto tile              = ggml_mul_mat(c, cols, weight);  // [W*rows, OC]
            tile                   = ggml_reshape_4d(c, tile, w, rows, out_channels_, 1);
            out                    = out == nullptr ? tile : ggml_concat(c, out, tile, 1);
        }
        return out;
    }
};

class BiRefNetASPPBranch : public UnaryBlock {
public:
    BiRefNetASPPBranch(int64_t in_channels, int64_t planes, int kernel) {
        blocks["atrous_conv"] = std::make_shared<BiRefNetDeformConv>(in_channels, planes, kernel);
        blocks["bn"]          = std::make_shared<BEN3BatchNorm>(planes);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        auto conv = std::dynamic_pointer_cast<UnaryBlock>(blocks["atrous_conv"]);
        auto bn   = std::dynamic_pointer_cast<UnaryBlock>(blocks["bn"]);
        return ggml_relu(ctx->ggml_ctx, bn->forward(ctx, conv->forward(ctx, x)));
    }
};

class BiRefNetASPPDeformable : public UnaryBlock {
    static constexpr int planes_ = 256;
    std::array<int, 3> kernels_  = {1, 3, 7};

public:
    explicit BiRefNetASPPDeformable(int64_t in_channels) {
        using P          = std::pair<int, int>;
        blocks["aspp1"] = std::make_shared<BiRefNetASPPBranch>(in_channels, planes_, 1);
        for (int i = 0; i < 3; ++i) {
            blocks["aspp_deforms." + std::to_string(i)] = std::make_shared<BiRefNetASPPBranch>(in_channels, planes_, kernels_[i]);
        }
        blocks["global_avg_pool.1"] = std::make_shared<Conv2d>(in_channels, planes_, P{1, 1}, P{1, 1}, P{0, 0}, P{1, 1}, false);
        blocks["global_avg_pool.2"] = std::make_shared<BEN3BatchNorm>(planes_);
        blocks["conv1"]             = std::make_shared<Conv2d>(planes_ * 5, in_channels, P{1, 1}, P{1, 1}, P{0, 0}, P{1, 1}, false);
        blocks["bn1"]               = std::make_shared<BEN3BatchNorm>(in_channels);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        auto c   = ctx->ggml_ctx;
        auto run = [&](const std::string& name, ggml_tensor* input) {
            return std::dynamic_pointer_cast<UnaryBlock>(blocks[name])->forward(ctx, input);
        };
        const int64_t w = x->ne[0];
        const int64_t h = x->ne[1];
        auto cat        = run("aspp1", x);
        for (int i = 0; i < 3; ++i) {
            cat = ggml_concat(c, cat, run("aspp_deforms." + std::to_string(i), x), 2);
        }
        auto pooled = ggml_mean(c, ggml_reshape_2d(c, x, w * h, x->ne[2]));  // [1, C]
        pooled      = ggml_reshape_4d(c, pooled, 1, 1, x->ne[2], 1);
        pooled      = ggml_relu(c, run("global_avg_pool.2", run("global_avg_pool.1", pooled)));
        pooled      = ggml_repeat_4d(c, pooled, w, h, planes_, 1);
        cat         = ggml_concat(c, cat, pooled, 2);
        return ggml_relu(c, run("bn1", run("conv1", cat)));
    }
};

class BiRefNetDecBlock : public UnaryBlock {
public:
    BiRefNetDecBlock(int64_t in_channels, int64_t out_channels, int64_t inter_channels = 64) {
        using P             = std::pair<int, int>;
        blocks["conv_in"]   = std::make_shared<Conv2d>(in_channels, inter_channels, P{3, 3}, P{1, 1}, P{1, 1});
        blocks["bn_in"]     = std::make_shared<BEN3BatchNorm>(inter_channels);
        blocks["dec_att"]   = std::make_shared<BiRefNetASPPDeformable>(inter_channels);
        blocks["conv_out"]  = std::make_shared<Conv2d>(inter_channels, out_channels, P{3, 3}, P{1, 1}, P{1, 1});
        blocks["bn_out"]    = std::make_shared<BEN3BatchNorm>(out_channels);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        auto run = [&](const char* name, ggml_tensor* input) {
            return std::dynamic_pointer_cast<UnaryBlock>(blocks[name])->forward(ctx, input);
        };
        x = ggml_relu(ctx->ggml_ctx, run("bn_in", run("conv_in", x)));
        x = run("dec_att", x);
        return run("bn_out", run("conv_out", x));
    }
};

class BiRefNetSimpleConvs : public UnaryBlock {
public:
    BiRefNetSimpleConvs(int64_t in_channels, int64_t out_channels, int64_t inter_channels = 64) {
        using P            = std::pair<int, int>;
        blocks["conv1"]    = std::make_shared<Conv2d>(in_channels, inter_channels, P{3, 3}, P{1, 1}, P{1, 1});
        blocks["conv_out"] = std::make_shared<Conv2d>(inter_channels, out_channels, P{3, 3}, P{1, 1}, P{1, 1});
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        auto conv1 = std::dynamic_pointer_cast<UnaryBlock>(blocks["conv1"]);
        auto out   = std::dynamic_pointer_cast<UnaryBlock>(blocks["conv_out"]);
        return out->forward(ctx, conv1->forward(ctx, x));
    }
};

// decoder.conv_out1.0 (1x1, one output channel) over cat(upsample(p1), ipt). The
// conv is applied to p1 before the bilinear upsample, which is equivalent and avoids
// materializing the full-resolution concatenation.
class BiRefNetOutConv : public GGMLBlock {
    int64_t p1_channels_;
    int64_t ipt_channels_;

    void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
        params["weight"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, p1_channels_ + ipt_channels_, 1);
        params["bias"]   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    }

public:
    BiRefNetOutConv(int64_t p1_channels, int64_t ipt_channels)
        : p1_channels_(p1_channels), ipt_channels_(ipt_channels) {}

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* p1, ggml_tensor* ipt) {
        auto c   = ctx->ggml_ctx;
        auto w   = params["weight"];
        auto w_a = ggml_view_4d(c, w, 1, 1, p1_channels_, 1, w->nb[1], w->nb[2], w->nb[3], 0);
        auto w_b = ggml_view_4d(c, w, 1, 1, ipt_channels_, 1, w->nb[1], w->nb[2], w->nb[3], p1_channels_ * w->nb[2]);
        auto a   = ggml_ext_conv_2d(ctx, p1, w_a, nullptr);
        a        = birefnet_resize(c, a, ipt->ne[0], ipt->ne[1]);
        auto b   = ggml_ext_conv_2d(ctx, ipt, w_b, params["bias"]);
        return ggml_add(c, a, b);
    }
};

class BiRefNetModel : public GGMLBlock {
    BiRefNetConfig config_;

    std::shared_ptr<UnaryBlock> unary(const std::string& name) {
        return std::dynamic_pointer_cast<UnaryBlock>(blocks[name]);
    }

    // 'b c (hg h) (wg w) -> b (c hg wg) h w' with grid = image size / target size.
    static ggml_tensor* image_to_patches(ggml_context* c, ggml_tensor* image, int64_t w, int64_t h) {
        const int64_t gw = image->ne[0] / w;
        const int64_t gh = image->ne[1] / h;
        if (gw == 1 && gh == 1) {
            return birefnet_resize(c, image, w, h);
        }
        ggml_tensor* out = nullptr;
        for (int64_t ch = 0; ch < image->ne[2]; ++ch) {
            auto plane = ggml_view_2d(c, image, image->ne[0], image->ne[1], image->nb[1], ch * image->nb[2]);
            plane      = ggml_reshape_4d(c, ggml_cont(c, plane), w, gw, h, gh);
            plane      = ggml_cont(c, ggml_permute(c, plane, 0, 2, 1, 3));  // [w, h, gw, gh]
            plane      = ggml_reshape_4d(c, plane, w, h, gw * gh, 1);
            out        = out == nullptr ? plane : ggml_concat(c, out, plane, 2);
        }
        return out;
    }

    ggml_tensor* gate(GGMLRunnerContext* ctx, int level, ggml_tensor* p) {
        auto c     = ctx->ggml_ctx;
        auto l     = std::to_string(level);
        auto g     = unary("decoder.gdt_convs_" + l + ".0")->forward(ctx, p);
        g          = ggml_relu(c, unary("decoder.gdt_convs_" + l + ".1")->forward(ctx, g));
        auto attn  = ggml_sigmoid(c, unary("decoder.gdt_convs_attn_" + l + ".0")->forward(ctx, g));
        return ggml_mul(c, p, attn);
    }

public:
    explicit BiRefNetModel(const BiRefNetConfig& config)
        : config_(config) {
        using P        = std::pair<int, int>;
        const auto& ch = config.channels;
        const auto& ip = config.ipt_channels;
        blocks["bb"]   = std::make_shared<BiRefNetSwin>(config);
        int cxt_sum    = 0;
        for (int i = 0; i < config.cxt_num; ++i) {
            cxt_sum += ch[3 - i];
        }
        for (int i = 0; i < config.squeeze_blocks; ++i) {
            blocks["squeeze_module." + std::to_string(i)] = std::make_shared<BiRefNetDecBlock>(ch[0] + cxt_sum, ch[0]);
        }
        const int ipt_in[5] = {3, 3 * 16, 3 * 64, 3 * 256, 3 * 1024};
        for (int i = 0; i < 5; ++i) {
            blocks["decoder.ipt_blk" + std::to_string(i + 1)] = std::make_shared<BiRefNetSimpleConvs>(ipt_in[i], ip[i]);
        }
        blocks["decoder.decoder_block4"] = std::make_shared<BiRefNetDecBlock>(ch[0] + ip[4], ch[1]);
        blocks["decoder.decoder_block3"] = std::make_shared<BiRefNetDecBlock>(ch[1] + ip[3], ch[2]);
        blocks["decoder.decoder_block2"] = std::make_shared<BiRefNetDecBlock>(ch[2] + ip[2], ch[3]);
        blocks["decoder.decoder_block1"] = std::make_shared<BiRefNetDecBlock>(ch[3] + ip[1], ch[3] / 2);
        blocks["decoder.conv_out1.0"]    = std::make_shared<BiRefNetOutConv>(ch[3] / 2, ip[0]);
        blocks["decoder.lateral_block4.conv"] = std::make_shared<Conv2d>(ch[1], ch[1], P{1, 1});
        blocks["decoder.lateral_block3.conv"] = std::make_shared<Conv2d>(ch[2], ch[2], P{1, 1});
        blocks["decoder.lateral_block2.conv"] = std::make_shared<Conv2d>(ch[3], ch[3], P{1, 1});
        for (int level = 2; level <= 4; ++level) {
            const auto l                              = std::to_string(level);
            const int64_t in                          = ch[5 - level];
            blocks["decoder.gdt_convs_" + l + ".0"]   = std::make_shared<Conv2d>(in, 16, P{3, 3}, P{1, 1}, P{1, 1});
            blocks["decoder.gdt_convs_" + l + ".1"]   = std::make_shared<BEN3BatchNorm>(16);
            blocks["decoder.gdt_convs_attn_" + l + ".0"] = std::make_shared<Conv2d>(16, 1, P{1, 1});
        }
    }

    // x: normalized [W, H, 3, 1], W and H multiples of 32. Returns logits [W, H, 1, 1].
    ggml_tensor* forward(GGMLRunnerContext* ctx,
                         ggml_tensor* x,
                         const std::array<BiRefNetStageInputs, 4>& full,
                         const std::array<BiRefNetStageInputs, 4>& half) {
        auto c          = ctx->ggml_ctx;
        const int64_t w = x->ne[0];
        const int64_t h = x->ne[1];
        auto bb         = std::dynamic_pointer_cast<BiRefNetSwin>(blocks["bb"]);
        auto f          = bb->forward(ctx, x, full);
        auto xh         = birefnet_resize(c, x, w / 2, h / 2);
        auto fh         = bb->forward(ctx, xh, half);
        for (int i = 0; i < 4; ++i) {
            auto up = birefnet_resize(c, fh[i], f[i]->ne[0], f[i]->ne[1]);
            f[i]    = config_.multi_scale_cat ? ggml_concat(c, f[i], up, 2) : ggml_add(c, f[i], up);
        }
        auto x1 = f[0], x2 = f[1], x3 = f[2], x4 = f[3];
        if (config_.cxt_num > 0) {
            std::array<ggml_tensor*, 3> lower = {x1, x2, x3};
            ggml_tensor* cxt                  = nullptr;
            for (int i = 3 - config_.cxt_num; i < 3; ++i) {
                auto r = birefnet_resize(c, lower[i], x4->ne[0], x4->ne[1]);
                cxt    = cxt == nullptr ? r : ggml_concat(c, cxt, r, 2);
            }
            x4 = ggml_concat(c, cxt, x4, 2);
        }
        for (int i = 0; i < config_.squeeze_blocks; ++i) {
            x4 = unary("squeeze_module." + std::to_string(i))->forward(ctx, x4);
        }

        auto ipt = [&](int index, ggml_tensor* ref) {
            auto patches = image_to_patches(c, x, ref->ne[0], ref->ne[1]);
            return unary("decoder.ipt_blk" + std::to_string(index))->forward(ctx, patches);
        };

        auto p4 = unary("decoder.decoder_block4")->forward(ctx, ggml_concat(c, x4, ipt(5, x4), 2));
        p4      = gate(ctx, 4, p4);
        auto p3 = ggml_add(c, birefnet_resize(c, p4, x3->ne[0], x3->ne[1]), unary("decoder.lateral_block4.conv")->forward(ctx, x3));
        p3      = unary("decoder.decoder_block3")->forward(ctx, ggml_concat(c, p3, ipt(4, p3), 2));
        p3      = gate(ctx, 3, p3);
        auto p2 = ggml_add(c, birefnet_resize(c, p3, x2->ne[0], x2->ne[1]), unary("decoder.lateral_block3.conv")->forward(ctx, x2));
        p2      = unary("decoder.decoder_block2")->forward(ctx, ggml_concat(c, p2, ipt(3, p2), 2));
        p2      = gate(ctx, 2, p2);
        auto p1 = ggml_add(c, birefnet_resize(c, p2, x1->ne[0], x1->ne[1]), unary("decoder.lateral_block2.conv")->forward(ctx, x1));
        p1      = unary("decoder.decoder_block1")->forward(ctx, ggml_concat(c, p1, ipt(2, p1), 2));
        auto out_conv = std::dynamic_pointer_cast<BiRefNetOutConv>(blocks["decoder.conv_out1.0"]);
        return out_conv->forward(ctx, p1, ipt(1, x));
    }
};

struct BiRefNetRunner : public GGMLRunner {
    BiRefNetConfig config;
    std::unique_ptr<BiRefNetModel> model;
    std::vector<int32_t> rel_index;
    std::array<sd::Tensor<float>, 4> masks_full;
    std::array<sd::Tensor<float>, 4> masks_half;

    BiRefNetRunner(ggml_backend_t backend,
                   const String2TensorStorage& tensor_storage_map,
                   std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : GGMLRunner(backend, weight_manager),
          config(BiRefNetConfig::detect_from_weights(tensor_storage_map)) {
        if (config.valid) {
            model = std::make_unique<BiRefNetModel>(config);
            model->init(params_ctx, tensor_storage_map, "");
            build_rel_index();
        }
    }

    std::string get_desc() override {
        return "birefnet";
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
        if (model) {
            model->get_param_tensors(tensors);
        }
    }

    void build_rel_index() {
        const int ws = config.window_size;
        const int n  = ws * ws;
        rel_index.resize(size_t(n) * n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                const int dy                 = (i / ws) - (j / ws) + ws - 1;
                const int dx                 = (i % ws) - (j % ws) + ws - 1;
                rel_index[size_t(i) * n + j] = dy * (2 * ws - 1) + dx;
            }
        }
    }

    // Shifted-window attention mask for a stage of size w x h (tokens), as in the reference BasicLayer.
    sd::Tensor<float> build_shift_mask(int64_t w, int64_t h) const {
        const int64_t ws    = config.window_size;
        const int64_t shift = ws / 2;
        const int64_t wp    = (w + ws - 1) / ws * ws;
        const int64_t hp    = (h + ws - 1) / ws * ws;
        auto region         = [&](int64_t v, int64_t size) { return v < size - ws ? 0 : (v < size - shift ? 1 : 2); };
        std::vector<int> label(size_t(wp * hp));
        for (int64_t y = 0; y < hp; ++y) {
            for (int64_t x = 0; x < wp; ++x) {
                label[size_t(y * wp + x)] = region(y, hp) * 3 + region(x, wp);
            }
        }
        const int64_t nww = wp / ws, nwh = hp / ws, n = ws * ws;
        sd::Tensor<float> mask({n, n, 1, nww * nwh});
        for (int64_t wy = 0; wy < nwh; ++wy) {
            for (int64_t wx = 0; wx < nww; ++wx) {
                float* out = mask.data() + (wy * nww + wx) * n * n;
                for (int64_t i = 0; i < n; ++i) {
                    const int li = label[size_t((wy * ws + i / ws) * wp + wx * ws + i % ws)];
                    for (int64_t j = 0; j < n; ++j) {
                        const int lj  = label[size_t((wy * ws + j / ws) * wp + wx * ws + j % ws)];
                        out[i * n + j] = li == lj ? 0.f : -100.f;
                    }
                }
            }
        }
        return mask;
    }

    ggml_cgraph* build_graph(const sd::Tensor<float>& input) {
        if (!model) {
            return nullptr;
        }
        ggml_cgraph* graph = new_graph_custom(1 << 16);
        auto x             = make_input(input);
        auto index         = ggml_new_tensor_1d(compute_ctx, GGML_TYPE_I32, int64_t(rel_index.size()));
        set_backend_tensor_data(index, rel_index.data());
        std::array<BiRefNetStageInputs, 4> full, half;
        for (int i = 0; i < 4; ++i) {
            full[i].rel_index  = index;
            half[i].rel_index  = index;
            full[i].shift_mask = make_input(masks_full[i]);
            half[i].shift_mask = make_input(masks_half[i]);
        }
        auto runner_ctx = get_context();
        auto output     = model->forward(&runner_ctx, x, full, half);
        ggml_build_forward_expand(graph, output);
        return graph;
    }

    sd::Tensor<float> compute(int n_threads, const sd::Tensor<float>& input) {
        const int64_t w = input.shape()[0];
        const int64_t h = input.shape()[1];
        for (int i = 0; i < 4; ++i) {
            masks_full[i] = build_shift_mask(w >> (i + 2), h >> (i + 2));
            masks_half[i] = build_shift_mask(w >> (i + 3), h >> (i + 3));
        }
        auto get_graph = [&]() { return build_graph(input); };
        return take_or_empty(GGMLRunner::compute(get_graph, n_threads, false));
    }
};

#endif  // __SD_MODEL_MATTING_BIREFNET_HPP__
