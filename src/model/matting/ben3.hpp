#ifndef __SD_MODEL_MATTING_BEN3_HPP__
#define __SD_MODEL_MATTING_BEN3_HPP__

#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "core/ggml_runner.h"
#include "core/util.h"
#include "model/common/ggml_block.hpp"

// BEN3: DINOv3 ViT-B/16 encoder with a DPT multi-mask head.
struct BEN3Config {
    int hidden_size                   = 768;
    int num_heads                     = 12;
    int intermediate_size             = 3072;
    int patch_size                    = 16;
    int num_register_tokens           = 4;
    int features                      = 256;
    int num_masks                     = 3;
    std::array<int, 4> out_channels   = {256, 512, 1024, 1024};
    std::array<int, 4> feature_layers = {2, 5, 8, 11};
    float rope_theta                  = 100.f;
    bool valid                        = false;

    static BEN3Config detect_from_weights(const String2TensorStorage& tensor_storage_map,
                                          const std::string& prefix = "") {
        BEN3Config config;
        auto find_weight = [&](const std::string& name) -> const TensorStorage* {
            auto iter = tensor_storage_map.find(prefix.empty() ? name : prefix + "." + name);
            return iter == tensor_storage_map.end() ? nullptr : &iter->second;
        };
        const TensorStorage* patch = find_weight("encoder.embeddings.patch_embeddings.weight");
        const TensorStorage* regs  = find_weight("encoder.embeddings.register_tokens");
        const TensorStorage* up    = find_weight("encoder.layer.0.mlp.up_proj.weight");
        const TensorStorage* conv  = find_weight("seg_head.scratch.layer1_rn.weight");
        if (patch == nullptr || patch->n_dims != 4 || up == nullptr || conv == nullptr || conv->n_dims != 4) {
            return config;
        }
        config.patch_size          = static_cast<int>(patch->ne[0]);
        config.hidden_size         = static_cast<int>(patch->ne[3]);
        config.intermediate_size   = static_cast<int>(up->ne[1]);
        config.num_heads           = config.hidden_size / 64;
        config.features            = static_cast<int>(conv->ne[3]);
        config.num_register_tokens = regs != nullptr ? static_cast<int>(regs->ne[1]) : 0;
        for (int i = 0; i < 4; ++i) {
            const TensorStorage* project = find_weight("seg_head.projects." + std::to_string(i) + ".weight");
            if (project == nullptr || project->n_dims < 2) {
                return config;
            }
            config.out_channels[i] = static_cast<int>(project->ne[project->n_dims - 1]);
        }
        int masks = 0;
        while (find_weight("seg_head.mask_head.mask_heads." + std::to_string(masks) + ".0.weight") != nullptr) {
            ++masks;
        }
        config.num_masks = masks;
        config.valid     = masks > 0 && config.hidden_size % 64 == 0 && config.patch_size > 0 &&
                       find_weight("encoder.layer." + std::to_string(config.feature_layers[3] - 1) + ".norm1.weight") != nullptr;
        if (config.valid) {
            LOG_VERBOSE("ben3: hidden_size = %d, heads = %d, patch_size = %d, registers = %d, features = %d, masks = %d",
                        config.hidden_size,
                        config.num_heads,
                        config.patch_size,
                        config.num_register_tokens,
                        config.features,
                        config.num_masks);
        }
        return config;
    }
};

class BEN3BatchNorm : public UnaryBlock {
    int64_t channels_;

    void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
        params["weight"]       = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels_);
        params["bias"]         = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels_);
        params["running_mean"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels_);
        params["running_var"]  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels_);
    }

public:
    explicit BEN3BatchNorm(int64_t channels)
        : channels_(channels) {}

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        auto c     = ctx->ggml_ctx;
        auto shape = [&](ggml_tensor* t) { return ggml_reshape_4d(c, t, 1, 1, channels_, 1); };
        auto inv   = ggml_div(c, params["weight"], ggml_sqrt(c, ggml_scale_bias(c, params["running_var"], 1.f, 1e-5f)));
        auto shift = ggml_sub(c, params["bias"], ggml_mul(c, params["running_mean"], inv));
        return ggml_add(c, ggml_mul(c, x, shape(inv)), shape(shift));
    }
};

class BEN3ConvTranspose2d : public UnaryBlock {
    int64_t in_channels_;
    int64_t out_channels_;
    int kernel_;
    int stride_;
    int padding_;

    void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
        params["weight"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kernel_, kernel_, out_channels_, in_channels_);
        params["bias"]   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_channels_);
    }

public:
    BEN3ConvTranspose2d(int64_t in_channels, int64_t out_channels, int kernel, int stride, int padding = 0)
        : in_channels_(in_channels), out_channels_(out_channels), kernel_(kernel), stride_(stride), padding_(padding) {}

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        auto c = ctx->ggml_ctx;
        auto y = ggml_conv_transpose_2d_p0(c, params["weight"], x, stride_);
        if (padding_ > 0) {
            y = ggml_view_4d(c, y, y->ne[0] - 2 * padding_, y->ne[1] - 2 * padding_, y->ne[2], y->ne[3],
                             y->nb[1], y->nb[2], y->nb[3], padding_ * y->nb[0] + padding_ * y->nb[1]);
            y = ggml_cont(c, y);
        }
        return ggml_add(c, y, ggml_reshape_4d(c, params["bias"], 1, 1, out_channels_, 1));
    }
};

class BEN3LayerScale : public UnaryBlock {
    int64_t dim_;

    void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
        params["lambda1"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dim_);
    }

public:
    explicit BEN3LayerScale(int64_t dim)
        : dim_(dim) {}

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        return ggml_mul(ctx->ggml_ctx, x, params["lambda1"]);
    }
};

class BEN3Embeddings : public GGMLBlock {
    int64_t dim_;
    int registers_;

    void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
        params["cls_token"] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim_, 1, 1);
        if (registers_ > 0) {
            params["register_tokens"] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim_, registers_, 1);
        }
        params["mask_token"] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim_, 1, 1);
    }

public:
    BEN3Embeddings(const BEN3Config& config)
        : dim_(config.hidden_size), registers_(config.num_register_tokens) {
        blocks["patch_embeddings"] = std::make_shared<Conv2d>(3,
                                                              config.hidden_size,
                                                              std::pair<int, int>{config.patch_size, config.patch_size},
                                                              std::pair<int, int>{config.patch_size, config.patch_size});
    }

    // x: [W, H, 3, 1] -> [hidden, prefix + patches, 1]
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
        auto c       = ctx->ggml_ctx;
        auto patch   = std::dynamic_pointer_cast<Conv2d>(blocks["patch_embeddings"]);
        auto patches = patch->forward(ctx, x);
        patches      = ggml_reshape_2d(c, patches, patches->ne[0] * patches->ne[1], dim_);
        patches      = ggml_cont(c, ggml_transpose(c, patches));
        auto tokens  = ggml_reshape_2d(c, params["cls_token"], dim_, 1);
        if (registers_ > 0) {
            tokens = ggml_concat(c, tokens, ggml_reshape_2d(c, params["register_tokens"], dim_, registers_), 1);
        }
        return ggml_concat(c, tokens, patches, 1);
    }
};

class BEN3Attention : public GGMLBlock {
    int64_t dim_;
    int64_t heads_;

public:
    BEN3Attention(int64_t dim, int64_t heads)
        : dim_(dim), heads_(heads) {
        blocks["q_proj"] = std::make_shared<Linear>(dim, dim, true);
        blocks["k_proj"] = std::make_shared<Linear>(dim, dim, false);
        blocks["v_proj"] = std::make_shared<Linear>(dim, dim, true);
        blocks["o_proj"] = std::make_shared<Linear>(dim, dim, true);
    }

    // Rotates patch tokens only; the class and register tokens keep their values.
    ggml_tensor* apply_rope(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* cos, ggml_tensor* sin, int64_t prefix) {
        auto c          = ctx->ggml_ctx;
        const int64_t d = dim_ / heads_;
        const int64_t n = x->ne[1];
        x               = ggml_reshape_3d(c, x, d, heads_, n);
        auto head       = ggml_view_3d(c, x, d, heads_, prefix, x->nb[1], x->nb[2], 0);
        auto body       = ggml_cont(c, ggml_view_3d(c, x, d, heads_, n - prefix, x->nb[1], x->nb[2], prefix * x->nb[2]));
        auto x1         = ggml_cont(c, ggml_view_3d(c, body, d / 2, heads_, n - prefix, body->nb[1], body->nb[2], 0));
        auto x2         = ggml_cont(c, ggml_view_3d(c, body, d / 2, heads_, n - prefix, body->nb[1], body->nb[2], (d / 2) * body->nb[0]));
        auto rotated    = ggml_concat(c, ggml_neg(c, x2), x1, 0);
        body            = ggml_add(c, ggml_mul(c, body, cos), ggml_mul(c, rotated, sin));
        x               = ggml_concat(c, ggml_cont(c, head), body, 2);
        return ggml_reshape_2d(c, x, dim_, n);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* cos, ggml_tensor* sin, int64_t prefix) {
        auto q_proj = std::dynamic_pointer_cast<Linear>(blocks["q_proj"]);
        auto k_proj = std::dynamic_pointer_cast<Linear>(blocks["k_proj"]);
        auto v_proj = std::dynamic_pointer_cast<Linear>(blocks["v_proj"]);
        auto o_proj = std::dynamic_pointer_cast<Linear>(blocks["o_proj"]);
        auto q      = apply_rope(ctx, q_proj->forward(ctx, x), cos, sin, prefix);
        auto k      = apply_rope(ctx, k_proj->forward(ctx, x), cos, sin, prefix);
        auto v      = v_proj->forward(ctx, x);
        auto out    = ggml_ext_attention_ext(ctx, q, k, v, heads_, nullptr, false, ctx->flash_attn_enabled);
        return o_proj->forward(ctx, out);
    }
};

class BEN3Layer : public GGMLBlock {
public:
    explicit BEN3Layer(const BEN3Config& config) {
        blocks["norm1"]         = std::make_shared<LayerNorm>(config.hidden_size, 1e-5f);
        blocks["attention"]     = std::make_shared<BEN3Attention>(config.hidden_size, config.num_heads);
        blocks["layer_scale1"]  = std::make_shared<BEN3LayerScale>(config.hidden_size);
        blocks["norm2"]         = std::make_shared<LayerNorm>(config.hidden_size, 1e-5f);
        blocks["mlp.up_proj"]   = std::make_shared<Linear>(config.hidden_size, config.intermediate_size, true);
        blocks["mlp.down_proj"] = std::make_shared<Linear>(config.intermediate_size, config.hidden_size, true);
        blocks["layer_scale2"]  = std::make_shared<BEN3LayerScale>(config.hidden_size);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* cos, ggml_tensor* sin, int64_t prefix) {
        auto c         = ctx->ggml_ctx;
        auto norm1     = std::dynamic_pointer_cast<LayerNorm>(blocks["norm1"]);
        auto attention = std::dynamic_pointer_cast<BEN3Attention>(blocks["attention"]);
        auto scale1    = std::dynamic_pointer_cast<BEN3LayerScale>(blocks["layer_scale1"]);
        auto norm2     = std::dynamic_pointer_cast<LayerNorm>(blocks["norm2"]);
        auto up        = std::dynamic_pointer_cast<Linear>(blocks["mlp.up_proj"]);
        auto down      = std::dynamic_pointer_cast<Linear>(blocks["mlp.down_proj"]);
        auto scale2    = std::dynamic_pointer_cast<BEN3LayerScale>(blocks["layer_scale2"]);

        x      = ggml_add(c, x, scale1->forward(ctx, attention->forward(ctx, norm1->forward(ctx, x), cos, sin, prefix)));
        auto h = ggml_gelu_erf(c, up->forward(ctx, norm2->forward(ctx, x)));
        return ggml_add(c, x, scale2->forward(ctx, down->forward(ctx, h)));
    }
};

class BEN3ResidualConvUnit : public UnaryBlock {
public:
    explicit BEN3ResidualConvUnit(int features) {
        blocks["conv1"] = std::make_shared<Conv2d>(features, features, std::pair<int, int>{3, 3}, std::pair<int, int>{1, 1}, std::pair<int, int>{1, 1});
        blocks["conv2"] = std::make_shared<Conv2d>(features, features, std::pair<int, int>{3, 3}, std::pair<int, int>{1, 1}, std::pair<int, int>{1, 1});
        blocks["bn1"]   = std::make_shared<BEN3BatchNorm>(features);
        blocks["bn2"]   = std::make_shared<BEN3BatchNorm>(features);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        auto c   = ctx->ggml_ctx;
        auto run = [&](const char* name, ggml_tensor* input) {
            return std::dynamic_pointer_cast<UnaryBlock>(blocks[name])->forward(ctx, input);
        };
        auto out = run("bn1", run("conv1", ggml_relu(c, x)));
        out      = run("bn2", run("conv2", ggml_relu(c, out)));
        return ggml_add(c, out, x);
    }
};

class BEN3FusionBlock : public GGMLBlock {
public:
    explicit BEN3FusionBlock(int features) {
        blocks["resConfUnit1"] = std::make_shared<BEN3ResidualConvUnit>(features);
        blocks["resConfUnit2"] = std::make_shared<BEN3ResidualConvUnit>(features);
        blocks["out_conv"]     = std::make_shared<Conv2d>(features, features, std::pair<int, int>{1, 1});
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* skip, int64_t width, int64_t height) {
        auto c   = ctx->ggml_ctx;
        auto run = [&](const char* name, ggml_tensor* input) {
            return std::dynamic_pointer_cast<UnaryBlock>(blocks[name])->forward(ctx, input);
        };
        if (skip != nullptr) {
            x = ggml_add(c, x, run("resConfUnit1", skip));
        }
        x = run("resConfUnit2", x);
        x = ggml_interpolate(c, x, width, height, x->ne[2], x->ne[3], GGML_SCALE_MODE_BILINEAR);
        return run("out_conv", x);
    }
};

class BEN3Model : public GGMLBlock {
    BEN3Config config_;

    std::shared_ptr<UnaryBlock> unary(const std::string& name) {
        return std::dynamic_pointer_cast<UnaryBlock>(blocks[name]);
    }

public:
    explicit BEN3Model(BEN3Config config)
        : config_(std::move(config)) {
        const int dim      = config_.hidden_size;
        const int features = config_.features;
        const auto& oc     = config_.out_channels;
        using P            = std::pair<int, int>;

        blocks["encoder.embeddings"] = std::make_shared<BEN3Embeddings>(config_);
        for (int i = 0; i < config_.feature_layers[3]; ++i) {
            blocks["encoder.layer." + std::to_string(i)] = std::make_shared<BEN3Layer>(config_);
        }
        for (int i = 0; i < 4; ++i) {
            blocks["seg_head.projects." + std::to_string(i)] = std::make_shared<Conv2d>(dim, oc[i], P{1, 1});
            blocks["seg_head.scratch.layer" + std::to_string(i + 1) + "_rn"] =
                std::make_shared<Conv2d>(oc[i], features, P{3, 3}, P{1, 1}, P{1, 1}, P{1, 1}, false);
            blocks["seg_head.scratch.refinenet" + std::to_string(i + 1)] = std::make_shared<BEN3FusionBlock>(features);
        }
        blocks["seg_head.resize_layers.0"] = std::make_shared<BEN3ConvTranspose2d>(oc[0], oc[0], 4, 4);
        blocks["seg_head.resize_layers.1"] = std::make_shared<BEN3ConvTranspose2d>(oc[1], oc[1], 2, 2);
        blocks["seg_head.resize_layers.3"] = std::make_shared<Conv2d>(oc[3], oc[3], P{3, 3}, P{2, 2}, P{1, 1});

        const int half                             = features / 2;
        const int inter                            = 32;
        blocks["seg_head.mask_head.output_conv1"]  = std::make_shared<Conv2d>(features, half, P{3, 3}, P{1, 1}, P{1, 1});
        blocks["seg_head.mask_head.upsample_2x.0"] = std::make_shared<BEN3ConvTranspose2d>(half, inter * 2, 4, 2, 1);
        blocks["seg_head.mask_head.upsample_2x.2"] = std::make_shared<Conv2d>(inter * 2, inter * 2, P{3, 3}, P{1, 1}, P{1, 1});
        for (int i = 0; i < config_.num_masks; ++i) {
            const std::string head = "seg_head.mask_head.mask_heads." + std::to_string(i);
            blocks[head + ".0"]    = std::make_shared<Conv2d>(inter * 2, inter, P{3, 3}, P{1, 1}, P{1, 1});
            blocks[head + ".2"]    = std::make_shared<Conv2d>(inter, 1, P{1, 1});
        }
        blocks["seg_head.classifier_head.2"] = std::make_shared<Linear>(features, 64, true);
        blocks["seg_head.classifier_head.4"] = std::make_shared<Linear>(64, config_.num_masks, true);
    }

    // x: normalized [W, H, 3, 1] with W and H multiples of the patch size.
    // Returns mask logits [W*H*num_masks] followed by num_masks selection scores.
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* cos, ggml_tensor* sin) {
        auto c               = ctx->ggml_ctx;
        const int64_t width  = x->ne[0];
        const int64_t height = x->ne[1];
        const int64_t pw     = width / config_.patch_size;
        const int64_t ph     = height / config_.patch_size;
        const int64_t prefix = 1 + config_.num_register_tokens;
        const int64_t dim    = config_.hidden_size;

        auto embeddings = std::dynamic_pointer_cast<BEN3Embeddings>(blocks["encoder.embeddings"]);
        auto h          = embeddings->forward(ctx, x);

        std::array<ggml_tensor*, 4> features{};
        int next = 0;
        for (int i = 0; i < config_.feature_layers[3]; ++i) {
            auto layer = std::dynamic_pointer_cast<BEN3Layer>(blocks["encoder.layer." + std::to_string(i)]);
            h          = layer->forward(ctx, h, cos, sin, prefix);
            // hidden_states[k] in the reference is the output of layer k - 1.
            if (next < 4 && i + 1 == config_.feature_layers[next]) {
                auto patches     = ggml_view_2d(c, h, dim, pw * ph, h->nb[1], prefix * h->nb[1]);
                patches          = ggml_cont(c, ggml_transpose(c, patches));
                features[next++] = ggml_reshape_4d(c, patches, pw, ph, dim, 1);
            }
        }

        std::array<ggml_tensor*, 4> rn{};
        for (int i = 0; i < 4; ++i) {
            auto f = unary("seg_head.projects." + std::to_string(i))->forward(ctx, features[i]);
            if (i != 2) {
                f = unary("seg_head.resize_layers." + std::to_string(i))->forward(ctx, f);
            }
            rn[i] = unary("seg_head.scratch.layer" + std::to_string(i + 1) + "_rn")->forward(ctx, f);
        }
        auto refine = [&](int index) {
            return std::dynamic_pointer_cast<BEN3FusionBlock>(blocks["seg_head.scratch.refinenet" + std::to_string(index)]);
        };
        auto path = refine(4)->forward(ctx, rn[3], nullptr, rn[2]->ne[0], rn[2]->ne[1]);
        path      = refine(3)->forward(ctx, path, rn[2], rn[1]->ne[0], rn[1]->ne[1]);
        path      = refine(2)->forward(ctx, path, rn[1], rn[0]->ne[0], rn[0]->ne[1]);
        path      = refine(1)->forward(ctx, path, rn[0], rn[0]->ne[0] * 2, rn[0]->ne[1] * 2);

        auto pooled = ggml_mean(c, ggml_reshape_2d(c, path, path->ne[0] * path->ne[1], path->ne[2]));
        pooled      = ggml_reshape_2d(c, pooled, path->ne[2], 1);
        auto scores = unary("seg_head.classifier_head.2")->forward(ctx, pooled);
        scores      = unary("seg_head.classifier_head.4")->forward(ctx, ggml_relu(c, scores));

        auto feat = unary("seg_head.mask_head.output_conv1")->forward(ctx, path);
        feat      = ggml_relu(c, unary("seg_head.mask_head.upsample_2x.0")->forward(ctx, feat));
        feat      = ggml_relu(c, unary("seg_head.mask_head.upsample_2x.2")->forward(ctx, feat));
        if (feat->ne[0] != width || feat->ne[1] != height) {
            feat = ggml_interpolate(c, feat, width, height, feat->ne[2], feat->ne[3], GGML_SCALE_MODE_BILINEAR);
        }
        ggml_tensor* masks = nullptr;
        for (int i = 0; i < config_.num_masks; ++i) {
            const std::string head = "seg_head.mask_head.mask_heads." + std::to_string(i);
            auto mask              = ggml_relu(c, unary(head + ".0")->forward(ctx, feat));
            mask                   = unary(head + ".2")->forward(ctx, mask);
            masks                  = masks == nullptr ? mask : ggml_concat(c, masks, mask, 2);
        }
        masks = ggml_reshape_1d(c, masks, ggml_nelements(masks));
        return ggml_concat(c, masks, ggml_reshape_1d(c, scores, config_.num_masks), 0);
    }
};

struct BEN3Runner : public GGMLRunner {
    BEN3Config config;
    std::unique_ptr<BEN3Model> model;
    sd::Tensor<float> rope_cos;
    sd::Tensor<float> rope_sin;

    BEN3Runner(ggml_backend_t backend,
               const String2TensorStorage& tensor_storage_map,
               std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : GGMLRunner(backend, weight_manager),
          config(BEN3Config::detect_from_weights(tensor_storage_map)) {
        if (config.valid) {
            model = std::make_unique<BEN3Model>(config);
            model->init(params_ctx, tensor_storage_map, "");
        }
    }

    std::string get_desc() override {
        return "ben3";
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
        if (model) {
            model->get_param_tensors(tensors);
        }
    }

    // Axial RoPE over patch centers normalized to [-1, 1]; y frequencies precede x frequencies.
    void build_rope(int64_t pw, int64_t ph) {
        const int64_t head_dim = config.hidden_size / config.num_heads;
        const int64_t quarter  = head_dim / 4;
        rope_cos               = sd::Tensor<float>({head_dim, 1, pw * ph});
        rope_sin               = sd::Tensor<float>({head_dim, 1, pw * ph});
        for (int64_t y = 0; y < ph; ++y) {
            for (int64_t x = 0; x < pw; ++x) {
                const double coords[2] = {2.0 * ((y + 0.5) / ph) - 1.0, 2.0 * ((x + 0.5) / pw) - 1.0};
                const int64_t token    = y * pw + x;
                for (int64_t i = 0; i < head_dim; ++i) {
                    const int64_t j                       = i % (head_dim / 2);
                    const float freq                      = static_cast<float>(1.0 / std::pow(static_cast<double>(config.rope_theta), static_cast<double>(j % quarter) * 4.0 / head_dim));
                    const float coord                     = static_cast<float>(coords[j / quarter]);
                    const float angle                     = static_cast<float>(2.0 * 3.14159265358979323846) * coord * freq;
                    rope_cos.data()[token * head_dim + i] = std::cos(angle);
                    rope_sin.data()[token * head_dim + i] = std::sin(angle);
                }
            }
        }
    }

    ggml_cgraph* build_graph(const sd::Tensor<float>& input) {
        if (!model) {
            return nullptr;
        }
        ggml_cgraph* graph = new_graph_custom(1 << 14);
        auto x             = make_input(input);
        auto cos           = make_input(rope_cos);
        auto sin           = make_input(rope_sin);
        auto runner_ctx    = get_context();
        auto output        = model->forward(&runner_ctx, x, cos, sin);
        ggml_build_forward_expand(graph, output);
        return graph;
    }

    sd::Tensor<float> compute(int n_threads, const sd::Tensor<float>& input) {
        build_rope(input.shape()[0] / config.patch_size, input.shape()[1] / config.patch_size);
        auto get_graph = [&]() { return build_graph(input); };
        return take_or_empty(GGMLRunner::compute(get_graph, n_threads, false));
    }
};

#endif  // __SD_MODEL_MATTING_BEN3_HPP__
