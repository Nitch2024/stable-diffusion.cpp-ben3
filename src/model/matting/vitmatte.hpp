#ifndef __SD_MODEL_MATTING_VITMATTE_HPP__
#define __SD_MODEL_MATTING_VITMATTE_HPP__

#include "model/matting/ben3.hpp"

class ViTMatteBlock : public GGMLBlock {
    static constexpr int head_size = 64;
    int dim_;
    int positions_;
    bool local_;

    void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
        params["attention.rel_pos_h"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_size, positions_);
        params["attention.rel_pos_w"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_size, positions_);
    }

    ggml_tensor* apply(const std::string& name, GGMLRunnerContext* ctx, ggml_tensor* x) {
        return std::static_pointer_cast<UnaryBlock>(blocks.at(name))->forward(ctx, x);
    }

    static ggml_tensor* relative_scores(ggml_context* c, ggml_tensor* query, ggml_tensor* table, ggml_tensor* indices, int64_t size) {
        const int64_t span = 2 * size - 1;
        if (table->ne[1] != span) {
            auto rows = ggml_cont(c, ggml_transpose(c, table));
            rows      = ggml_interpolate(c, rows, span, head_size, 1, 1, GGML_SCALE_MODE_BILINEAR);
            table     = ggml_cont(c, ggml_transpose(c, rows));
        }
        // Project each query onto the offset table, then gather by query/key displacement.
        auto scores = ggml_mul_mat(c, table, query);
        scores      = ggml_reshape_4d(c, scores, 1, span * query->ne[1], query->ne[2], query->ne[3]);
        return ggml_get_rows(c, scores, indices);
    }

    ggml_tensor* attention(GGMLRunnerContext* ctx, ggml_tensor* x, int64_t w, int64_t h, ggml_tensor* ix, ggml_tensor* iy) {
        auto c              = ctx->ggml_ctx;
        const int64_t heads = dim_ / head_size, n = w * h, windows = x->ne[2];
        auto qkv   = apply("attention.qkv", ctx, x);
        auto split = [&](int index) {
            auto view = ggml_view_4d(c, qkv, head_size, heads, n, windows, head_size * qkv->nb[0],
                                     qkv->nb[1], qkv->nb[2], index * dim_ * qkv->nb[0]);
            return ggml_cont(c, ggml_permute(c, view, 0, 2, 1, 3));
        };
        auto q      = split(0);
        auto k      = split(1);
        auto v      = split(2);
        auto scores = ggml_scale(c, ggml_mul_mat(c, k, q), 1.f / std::sqrt(float(head_size)));
        auto rx     = relative_scores(c, q, params.at("attention.rel_pos_w"), ix, w);
        auto ry     = relative_scores(c, q, params.at("attention.rel_pos_h"), iy, h);
        scores      = ggml_reshape_4d(c, scores, w, h, n, heads * windows);
        scores      = ggml_add(c, scores, ggml_reshape_4d(c, ry, 1, h, n, heads * windows));
        scores      = ggml_add(c, scores, ggml_reshape_4d(c, rx, w, 1, n, heads * windows));
        scores      = ggml_soft_max(c, ggml_reshape_4d(c, scores, n, n, heads, windows));
        auto vt     = ggml_cont(c, ggml_permute(c, v, 1, 0, 2, 3));
        auto out    = ggml_mul_mat(c, vt, scores);
        out         = ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3));
        return apply("attention.proj", ctx, ggml_reshape_3d(c, out, dim_, n, windows));
    }

public:
    static constexpr int window_size = 14;

    ViTMatteBlock(int dim, bool local)
        : dim_(dim), positions_(local ? 27 : 63), local_(local) {
        blocks["norm1"]          = std::make_shared<LayerNorm>(dim, 1e-6f);
        blocks["norm2"]          = std::make_shared<LayerNorm>(dim, 1e-6f);
        blocks["attention.qkv"]  = std::make_shared<Linear>(dim, dim * 3, true);
        blocks["attention.proj"] = std::make_shared<Linear>(dim, dim, true);
        blocks["mlp.fc1"]        = std::make_shared<Linear>(dim, dim * 4, true);
        blocks["mlp.fc2"]        = std::make_shared<Linear>(dim * 4, dim, true);
        if (!local) {
            const int mid            = dim / 2;
            blocks["residual.conv1"] = std::make_shared<Conv2d>(dim, mid, std::make_pair(1, 1), std::make_pair(1, 1), std::make_pair(0, 0), std::make_pair(1, 1), false);
            blocks["residual.conv2"] = std::make_shared<Conv2d>(mid, mid, std::make_pair(3, 3), std::make_pair(1, 1), std::make_pair(1, 1), std::make_pair(1, 1), false);
            blocks["residual.conv3"] = std::make_shared<Conv2d>(mid, dim, std::make_pair(1, 1), std::make_pair(1, 1), std::make_pair(0, 0), std::make_pair(1, 1), false);
            blocks["residual.norm1"] = std::make_shared<LayerNorm>(mid, 1e-6f);
            blocks["residual.norm2"] = std::make_shared<LayerNorm>(mid, 1e-6f);
            blocks["residual.norm3"] = std::make_shared<LayerNorm>(dim, 1e-6f);
        }
    }

    static ggml_tensor* to_tokens(ggml_context* c, ggml_tensor* x) {
        return ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, x, x->ne[0] * x->ne[1], x->ne[2])));
    }

    static ggml_tensor* to_image(ggml_context* c, ggml_tensor* x, int64_t w, int64_t h) {
        return ggml_reshape_3d(c, ggml_cont(c, ggml_transpose(c, x)), w, h, x->ne[0]);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, int64_t w, int64_t h, ggml_tensor* ix, ggml_tensor* iy) {
        auto c = ctx->ggml_ctx;
        auto t = apply("norm1", ctx, x);
        if (local_) {
            constexpr int ws = window_size;
            const int64_t nw = (w + ws - 1) / ws, nh = (h + ws - 1) / ws;
            const int64_t wp = nw * ws, hp = nh * ws;
            t = ggml_reshape_3d(c, t, dim_, w, h);
            if (wp != w || hp != h)
                t = ggml_pad(c, t, 0, int(wp - w), int(hp - h), 0);
            t = ggml_reshape_4d(c, t, dim_ * ws, nw, ws, nh);
            t = ggml_cont(c, ggml_permute(c, t, 0, 2, 1, 3));
            t = attention(ctx, ggml_reshape_3d(c, t, dim_, ws * ws, nw * nh), ws, ws, ix, iy);
            t = ggml_reshape_4d(c, t, dim_ * ws, ws, nw, nh);
            t = ggml_cont(c, ggml_permute(c, t, 0, 2, 1, 3));
            t = ggml_reshape_3d(c, t, dim_, wp, hp);
            if (wp != w || hp != h)
                t = ggml_cont(c, ggml_view_3d(c, t, dim_, w, h, t->nb[1], t->nb[2], 0));
            t = ggml_reshape_2d(c, t, dim_, w * h);
        } else {
            t = attention(ctx, t, w, h, ix, iy);
        }
        x = ggml_add(c, x, t);
        t = apply("mlp.fc1", ctx, apply("norm2", ctx, x));
        x = ggml_add(c, x, apply("mlp.fc2", ctx, ggml_gelu_erf(c, t)));
        if (!local_) {
            t = x;
            for (int i = 1; i <= 3; ++i) {
                const auto suffix = std::to_string(i);
                t                 = to_tokens(c, apply("residual.conv" + suffix, ctx, to_image(c, t, w, h)));
                t                 = apply("residual.norm" + suffix, ctx, t);
                if (i < 3)
                    t = ggml_gelu_erf(c, t);
            }
            x = ggml_add(c, x, t);
        }
        return x;
    }
};

class ViTMatteModel : public GGMLBlock {
    static constexpr int position_side = 14;
    static constexpr int depth         = 12;
    int dim_;

    void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
        params["backbone.embeddings.position_embeddings"] =
            ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim_, position_side * position_side + 1);
    }

    ggml_tensor* apply(const std::string& name, GGMLRunnerContext* ctx, ggml_tensor* x) {
        return std::static_pointer_cast<UnaryBlock>(blocks.at(name))->forward(ctx, x);
    }

    void add_detail_conv(const std::string& name, int in, int out, int stride) {
        blocks[name + ".conv"]       = std::make_shared<Conv2d>(in, out, std::make_pair(3, 3),
                                                                std::make_pair(stride, stride), std::make_pair(1, 1), std::make_pair(1, 1), false);
        blocks[name + ".batch_norm"] = std::make_shared<BEN3BatchNorm>(out);
    }

    ggml_tensor* detail_conv(const std::string& name, GGMLRunnerContext* ctx, ggml_tensor* x) {
        return ggml_relu(ctx->ggml_ctx, apply(name + ".batch_norm", ctx, apply(name + ".conv", ctx, x)));
    }

public:
    explicit ViTMatteModel(int dim) : dim_(dim) {
        blocks["backbone.embeddings.projection"] =
            std::make_shared<Conv2d>(4, dim, std::make_pair(16, 16), std::make_pair(16, 16));
        for (int i = 0; i < depth; ++i)
            blocks["backbone.encoder.layer." + std::to_string(i)] = std::make_shared<ViTMatteBlock>(dim, i % 3 != 2);
        const int detail[] = {4, 48, 96, 192};
        const int fusion[] = {dim, 256, 128, 64, 32};
        for (int i = 0; i < 3; ++i)
            add_detail_conv("decoder.convstream.convs." + std::to_string(i), detail[i], detail[i + 1], 2);
        for (int i = 0; i < 4; ++i)
            add_detail_conv("decoder.fusion_blocks." + std::to_string(i) + ".conv", detail[3 - i] + fusion[i], fusion[i + 1], 1);
        blocks["decoder.matting_head.matting_convs.0"] = std::make_shared<Conv2d>(32, 16, std::make_pair(3, 3), std::make_pair(1, 1), std::make_pair(1, 1));
        blocks["decoder.matting_head.matting_convs.1"] = std::make_shared<BEN3BatchNorm>(16);
        blocks["decoder.matting_head.matting_convs.3"] = std::make_shared<Conv2d>(16, 1, std::make_pair(1, 1));
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* input, const std::array<ggml_tensor*, 2>& global, const std::array<ggml_tensor*, 2>& local) {
        auto c          = ctx->ggml_ctx;
        auto x          = apply("backbone.embeddings.projection", ctx, input);
        const int64_t w = x->ne[0], h = x->ne[1];
        auto pos = params.at("backbone.embeddings.position_embeddings");
        pos      = ggml_view_2d(c, pos, dim_, position_side * position_side, pos->nb[1], pos->nb[1]);
        if (w != position_side || h != position_side) {
            pos = ViTMatteBlock::to_image(c, pos, position_side, position_side);
            pos = ggml_interpolate(c, pos, w, h, dim_, 1, GGML_SCALE_MODE_BICUBIC);
            pos = ViTMatteBlock::to_tokens(c, pos);
        }
        x = ggml_add(c, ViTMatteBlock::to_tokens(c, x), pos);
        for (int i = 0; i < depth; ++i) {
            auto block          = std::static_pointer_cast<ViTMatteBlock>(blocks.at("backbone.encoder.layer." + std::to_string(i)));
            const auto& indices = i % 3 == 2 ? global : local;
            x                   = block->forward(ctx, x, w, h, indices[0], indices[1]);
        }
        x = ViTMatteBlock::to_image(c, x, w, h);
        std::array<ggml_tensor*, 4> detail{input};
        for (int i = 0; i < 3; ++i)
            detail[i + 1] = detail_conv("decoder.convstream.convs." + std::to_string(i), ctx, detail[i]);
        for (int i = 0; i < 4; ++i) {
            auto skip = detail[3 - i];
            x         = ggml_interpolate(c, x, skip->ne[0], skip->ne[1], x->ne[2], 1, GGML_SCALE_MODE_BILINEAR);
            x         = detail_conv("decoder.fusion_blocks." + std::to_string(i) + ".conv", ctx, ggml_concat(c, skip, x, 2));
        }
        x = apply("decoder.matting_head.matting_convs.0", ctx, x);
        x = apply("decoder.matting_head.matting_convs.1", ctx, x);
        return apply("decoder.matting_head.matting_convs.3", ctx, ggml_relu(c, x));
    }
};

struct ViTMatteRunner : public GGMLRunner {
    int dim;
    ViTMatteModel model;

    static int detect(const String2TensorStorage& weights) {
        auto patch = weights.find("backbone.embeddings.projection.weight");
        if (patch == weights.end() || weights.count("decoder.matting_head.matting_convs.3.weight") == 0)
            return 0;
        const auto& shape = patch->second;
        if (shape.n_dims != 4 || shape.ne[0] != 16 || shape.ne[1] != 16 || shape.ne[2] != 4)
            return 0;
        return shape.ne[3] == 384 || shape.ne[3] == 768 ? int(shape.ne[3]) : 0;
    }

    ViTMatteRunner(ggml_backend_t backend, const String2TensorStorage& weights, const std::shared_ptr<RunnerWeightManager>& manager, int hidden)
        : GGMLRunner(backend, manager), dim(hidden), model(hidden) {
        model.init(params_ctx, weights, "");
    }

    std::string get_desc() override { return "vitmatte"; }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
        model.get_param_tensors(tensors);
    }

    sd::Tensor<float> compute(int threads, const sd::Tensor<float>& input) {
        const int64_t w = input.shape()[0] / 16, h = input.shape()[1] / 16;
        const int64_t heads = dim / 64, ws = ViTMatteBlock::window_size;
        const int64_t windows = ((w + ws - 1) / ws) * ((h + ws - 1) / ws);
        auto offsets          = [&](int64_t width, int64_t height, int64_t count, bool horizontal) {
            const int64_t size   = horizontal ? width : height;
            const int64_t tokens = width * height;
            std::vector<int32_t> result(size * tokens * heads * count);
            for (int64_t q = 0; q < tokens; ++q) {
                const int64_t axis = horizontal ? q % width : q / width;
                for (int64_t k = 0; k < size; ++k)
                    result[q * size + k] = int32_t(q * (2 * size - 1) + axis - k + size - 1);
            }
            const auto stride = tokens * size;
            for (int64_t b = 1; b < heads * count; ++b)
                std::copy_n(result.data(), stride, result.data() + b * stride);
            return result;
        };
        const auto gx = offsets(w, h, 1, true), gy = offsets(w, h, 1, false);
        const auto lx = offsets(ws, ws, windows, true), ly = offsets(ws, ws, windows, false);
        auto get_graph = [&]() {
            auto graph   = new_graph_custom(1 << 15);
            auto indices = [&](const std::vector<int32_t>& values, int64_t count) {
                auto t = ggml_new_tensor_3d(compute_ctx, GGML_TYPE_I32, values.size() / (heads * count), heads, count);
                set_backend_tensor_data(t, values.data());
                return t;
            };
            auto ctx = get_context();
            auto out = model.forward(&ctx, make_input(input),
                                     {indices(gx, 1), indices(gy, 1)},
                                     {indices(lx, windows), indices(ly, windows)});
            ggml_build_forward_expand(graph, out);
            return graph;
        };
        return take_or_empty(GGMLRunner::compute(get_graph, threads, false));
    }
};

#endif  // __SD_MODEL_MATTING_VITMATTE_HPP__
