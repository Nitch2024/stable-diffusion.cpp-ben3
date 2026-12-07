#include "dgl/models/matting.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/util.h"
#include "model/matting/ben3.hpp"
#include "model/matting/birefnet.hpp"
#include "model/matting/vitmatte.hpp"
#include "model_loader.h"
#include "model_manager.h"

namespace sd::dgl::models {

    static constexpr int lanczos_taps      = 8;
    static constexpr int resize_coef_bits  = 11;
    static constexpr int resize_coef_scale = 1 << resize_coef_bits;

    struct LanczosAxis {
        std::vector<int> index;
        std::vector<int> weight;
    };

    // Matches OpenCV INTER_LANCZOS4 on 8-bit images, which the reference preprocessing uses.
    static void lanczos4_coefficients(float x, float* coeffs) {
        static const double s45      = 0.70710678118654752440084436210485;
        static const double cs[8][2] = {{1, 0}, {-s45, -s45}, {0, 1}, {s45, -s45}, {-1, 0}, {s45, s45}, {0, -1}, {-s45, s45}};
        const double pi              = 3.14159265358979323846;
        if (x < FLT_EPSILON) {
            for (int i = 0; i < lanczos_taps; ++i)
                coeffs[i] = 0.f;
            coeffs[3] = 1.f;
            return;
        }
        float sum       = 0.f;
        const double y0 = -(x + 3) * pi * 0.25;
        const double s0 = std::sin(y0);
        const double c0 = std::cos(y0);
        for (int i = 0; i < lanczos_taps; ++i) {
            const double y = -(x + 3 - i) * pi * 0.25;
            coeffs[i]      = static_cast<float>((cs[i][0] * s0 + cs[i][1] * c0) / (y * y));
            sum += coeffs[i];
        }
        sum = 1.f / sum;
        for (int i = 0; i < lanczos_taps; ++i)
            coeffs[i] *= sum;
    }

    static LanczosAxis lanczos4_axis(int source, int target) {
        LanczosAxis axis;
        axis.index.resize(static_cast<size_t>(target) * lanczos_taps);
        axis.weight.resize(static_cast<size_t>(target) * lanczos_taps);
        const double scale = static_cast<double>(source) / target;
        for (int d = 0; d < target; ++d) {
            float fx = static_cast<float>((d + 0.5) * scale - 0.5);
            int sx   = static_cast<int>(std::floor(fx));
            fx -= sx;
            float coeffs[lanczos_taps];
            lanczos4_coefficients(fx, coeffs);
            for (int k = 0; k < lanczos_taps; ++k) {
                const size_t slot  = static_cast<size_t>(d) * lanczos_taps + k;
                axis.index[slot]   = std::clamp(sx + k - 3, 0, source - 1);
                const float scaled = std::nearbyint(coeffs[k] * resize_coef_scale);
                axis.weight[slot]  = static_cast<int>(std::clamp(scaled, -32768.f, 32767.f));
            }
        }
        return axis;
    }

    static sd::Tensor<float> make_ben3_input(const sd::Image& image, int size) {
        static const float mean[3] = {0.485f, 0.456f, 0.406f};
        static const float stdv[3] = {0.229f, 0.224f, 0.225f};
        const int width            = static_cast<int>(image.width);
        const int height           = static_cast<int>(image.height);
        const int channels         = static_cast<int>(image.channel);
        const auto columns         = lanczos4_axis(width, size);
        const auto rows            = lanczos4_axis(height, size);

        // Planar [3][height][size] so the vertical pass reads contiguous rows.
        std::vector<int> horizontal(static_cast<size_t>(height) * size * 3);
        for (int y = 0; y < height; ++y) {
            const uint8_t* line = image.data + static_cast<size_t>(y) * width * channels;
            for (int x = 0; x < size; ++x) {
                const int* index  = columns.index.data() + static_cast<size_t>(x) * lanczos_taps;
                const int* weight = columns.weight.data() + static_cast<size_t>(x) * lanczos_taps;
                for (int c = 0; c < 3; ++c) {
                    const uint8_t* source = line + (channels < 3 ? 0 : c);
                    int sum               = 0;
                    for (int k = 0; k < lanczos_taps; ++k)
                        sum += source[static_cast<size_t>(index[k]) * channels] * weight[k];
                    horizontal[(static_cast<size_t>(c) * height + y) * size + x] = sum;
                }
            }
        }

        sd::Tensor<float> input({size, size, 3, 1});
        constexpr int shift     = resize_coef_bits * 2;
        constexpr int64_t round = int64_t(1) << (shift - 1);
        std::vector<int64_t> accum(static_cast<size_t>(size));
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < size; ++y) {
                std::fill(accum.begin(), accum.end(), 0);
                for (int k = 0; k < lanczos_taps; ++k) {
                    const size_t slot = static_cast<size_t>(y) * lanczos_taps + k;
                    const int* row    = horizontal.data() + (static_cast<size_t>(c) * height + rows.index[slot]) * size;
                    const int64_t w   = rows.weight[slot];
                    for (int x = 0; x < size; ++x)
                        accum[x] += row[x] * w;
                }
                float* out = input.data() + (static_cast<size_t>(c) * size + y) * size;
                for (int x = 0; x < size; ++x) {
                    const int value = static_cast<int>(std::clamp<int64_t>((accum[x] + round) >> shift, 0, 255));
                    out[x]          = (value / 255.f - mean[c]) / stdv[c];
                }
            }
        }
        return input;
    }

    // Matches PIL Image.resize(BILINEAR) on 8-bit RGB, with antialiasing when shrinking.
    struct PilAxis {
        std::vector<int> start;
        std::vector<int> count;
        std::vector<int> weight;  // taps entries per output sample
        int taps = 0;
    };

    static constexpr int pil_precision_bits = 32 - 8 - 2;

    static PilAxis pil_bilinear_axis(int source, int target) {
        PilAxis axis;
        const double scale       = static_cast<double>(source) / target;
        const double filterscale = std::max(scale, 1.0);
        const double support     = 1.0 * filterscale;
        axis.taps                = static_cast<int>(std::ceil(support)) * 2 + 1;
        axis.start.resize(target);
        axis.count.resize(target);
        axis.weight.assign(static_cast<size_t>(target) * axis.taps, 0);
        std::vector<double> k(static_cast<size_t>(axis.taps));
        const double ss = 1.0 / filterscale;
        for (int xx = 0; xx < target; ++xx) {
            const double center = (xx + 0.5) * scale;
            int xmin            = static_cast<int>(center - support + 0.5);
            if (xmin < 0)
                xmin = 0;
            int xmax = static_cast<int>(center + support + 0.5);
            if (xmax > source)
                xmax = source;
            xmax -= xmin;
            double ww = 0.0;
            for (int x = 0; x < xmax; ++x) {
                double t = (x + xmin - center + 0.5) * ss;
                t        = t < 0 ? -t : t;
                k[x]     = t < 1.0 ? 1.0 - t : 0.0;
                ww += k[x];
            }
            for (int x = 0; x < xmax; ++x) {
                const double v = ww != 0.0 ? k[x] / ww : k[x];
                axis.weight[static_cast<size_t>(xx) * axis.taps + x] =
                    static_cast<int>(v * (1 << pil_precision_bits) + (v < 0 ? -0.5 : 0.5));
            }
            axis.start[xx] = xmin;
            axis.count[xx] = xmax;
        }
        return axis;
    }

    static inline uint8_t pil_clip8(int64_t v) {
        v >>= pil_precision_bits;
        return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
    }

    static sd::Tensor<float> make_pil_rgb_input(const sd::Image& image, int out_w, int out_h, bool imagenet = true) {
        static const float mean[3] = {0.485f, 0.456f, 0.406f};
        static const float stdv[3] = {0.229f, 0.224f, 0.225f};
        const int width            = static_cast<int>(image.width);
        const int height           = static_cast<int>(image.height);
        const int channels         = static_cast<int>(image.channel);
        auto pixel                 = [&](int x, int y, int c) -> int {
            return image.data[(static_cast<size_t>(y) * width + x) * channels + (channels < 3 ? 0 : c)];
        };
        // Horizontal pass first (only the rows the vertical pass reads), as PIL does.
        const bool do_h  = out_w != width;
        const bool do_v  = out_h != height;
        const auto horiz = pil_bilinear_axis(width, out_w);
        const auto vert  = pil_bilinear_axis(height, out_h);
        int row_first = 0, row_last = height;
        if (do_v) {
            row_first = vert.start[0];
            row_last  = vert.start[out_h - 1] + vert.count[out_h - 1];
        }
        const int mid_w = do_h ? out_w : width;
        std::vector<uint8_t> mid(static_cast<size_t>(row_last - row_first) * mid_w * 3);
        for (int y = row_first; y < row_last; ++y) {
            for (int x = 0; x < mid_w; ++x) {
                for (int c = 0; c < 3; ++c) {
                    uint8_t value;
                    if (do_h) {
                        int64_t acc     = int64_t(1) << (pil_precision_bits - 1);
                        const int* w    = horiz.weight.data() + static_cast<size_t>(x) * horiz.taps;
                        const int start = horiz.start[x];
                        for (int t = 0; t < horiz.count[x]; ++t)
                            acc += int64_t(pixel(start + t, y, c)) * w[t];
                        value = pil_clip8(acc);
                    } else {
                        value = static_cast<uint8_t>(pixel(x, y, c));
                    }
                    mid[(static_cast<size_t>(y - row_first) * mid_w + x) * 3 + c] = value;
                }
            }
        }
        sd::Tensor<float> input({out_w, out_h, 3, 1});
        for (int y = 0; y < out_h; ++y) {
            for (int x = 0; x < out_w; ++x) {
                for (int c = 0; c < 3; ++c) {
                    uint8_t value;
                    if (do_v) {
                        int64_t acc     = int64_t(1) << (pil_precision_bits - 1);
                        const int* w    = vert.weight.data() + static_cast<size_t>(y) * vert.taps;
                        const int start = vert.start[y];
                        for (int t = 0; t < vert.count[y]; ++t)
                            acc += int64_t(mid[(static_cast<size_t>(start + t - row_first) * mid_w + x) * 3 + c]) * w[t];
                        value = pil_clip8(acc);
                    } else {
                        value = mid[(static_cast<size_t>(y - row_first) * mid_w + x) * 3 + c];
                    }
                    const float unit = value / 255.f;
                    input.data()[(static_cast<size_t>(c) * out_h + y) * out_w + x] =
                        imagenet ? (unit - mean[c]) / stdv[c] : (unit - 0.5f) / 0.5f;
                }
            }
        }
        return input;
    }

    MattingModel::MattingModel(std::shared_ptr<ModelManager> manager, std::shared_ptr<SDBackendPool> backends)
        : Model(std::move(manager)), backend_manager(std::move(backends)) {
        params_placement_ = [this](const std::string& name) {
            std::string error;
            if (!backend_manager.init(params_.backend.c_str(), name.c_str(), nullptr, &error))
                throw std::runtime_error(error);
            params_.params_backend = name;
            return true;
        };
    }

    MattingModel::~MattingModel() {
        if (ben3 || birefnet || vitmatte) {
            if (ben3)
                ben3->runner_end();
            if (birefnet)
                birefnet->runner_end();
            if (vitmatte)
                vitmatte->runner_end();
            set_weight_adapter(nullptr);
        }
        release_weights();
    }

    bool MattingModel::init(MattingParams params) {
        params_ = std::move(params);
        ModelLoader loader;
        if (!loader.init_from_file(params_.path)) {
            LOG_ERROR("failed to load matting model: '%s'", params_.path.c_str());
            return false;
        }
        return build(std::move(loader));
    }

    bool MattingModel::build_variant(const Model& source, ModelLoader loader) {
        params_ = static_cast<const MattingModel&>(source).params_;
        return build(std::move(loader));
    }

    bool MattingModel::build(ModelLoader loader) {
        std::string error;
        if (!backend_manager.init(params_.backend.c_str(), params_.params_backend.c_str(), nullptr, &error)) {
            LOG_ERROR("matting backend config failed: %s", error.c_str());
            return false;
        }
        ggml_backend_t backend        = backend_manager.runtime_backend(SDBackendModule::MATTING);
        ggml_backend_t params_backend = backend_manager.params_backend(SDBackendModule::MATTING);
        if (backend == nullptr || params_backend == nullptr) {
            LOG_ERROR("failed to initialize matting backend");
            return false;
        }

        if (!model_weights->set_loader(std::move(loader)))
            return false;
        const auto& catalog = model_weights->loader();
        const auto& tensors_map = catalog.get_tensor_storage_map();
        std::map<std::string, ggml_tensor*> tensors;
        auto configure = [&](auto& runner) {
            runner->set_linear_i8_enabled(params_.linear_i8);
            runner->set_flash_attention_enabled(sd_backend_is(backend, "CUDA") || sd_backend_is(backend, "Vulkan"));
            runner->set_conv2d_direct_enabled(!sd_backend_is_cpu(backend));
            runner->get_param_tensors(tensors);
        };
        if (BEN3Config::detect_from_weights(tensors_map).valid) {
            ben3 = std::make_shared<BEN3Runner>(backend, tensors_map, model_weights);
            configure(ben3);
        } else if (BiRefNetConfig::detect_from_weights(tensors_map).valid) {
            birefnet = std::make_shared<BiRefNetRunner>(backend, tensors_map, model_weights);
            configure(birefnet);
        } else if (const int hidden = ViTMatteRunner::detect(tensors_map)) {
            vitmatte = std::make_shared<ViTMatteRunner>(backend, tensors_map, model_weights, hidden);
            configure(vitmatte);
        } else {
            LOG_ERROR("unsupported matting weights (expected BEN3, BiRefNet, or ViTMatte): '%s'", params_.path.c_str());
            return false;
        }
        if (!model_weights->register_param_tensors(ModelComponent::Matting,
                                                   std::move(tensors),
                                                   backend_manager.params_backend_is_disk(SDBackendModule::MATTING)
                                                       ? ModelManager::ResidencyMode::Disk
                                                       : ModelManager::ResidencyMode::ParamBackend,
                                                   backend,
                                                   params_backend) ||
            !model_weights->validate_registered_tensors()) {
            LOG_ERROR("failed to register matting tensors");
            return false;
        }
        return load_weights_eagerly();
    }

    bool MattingModel::attach_loras() {
        const auto mode = resolve_lora_mode(lora_mode(), model_weights->loader(), backend_manager, SDBackendModule::MATTING);
        return prepare_loras(VERSION_COUNT, backend_manager, SDBackendModule::MATTING,
                             n_threads, mode == LORA_APPLY_IMMEDIATELY);
    }

    void MattingModel::set_weight_adapter(const std::shared_ptr<WeightAdapter>& adapter) {
        if (ben3)
            ben3->set_weight_adapter(adapter);
        if (birefnet)
            birefnet->set_weight_adapter(adapter);
        if (vitmatte)
            vitmatte->set_weight_adapter(adapter);
    }

    static sd::Image alpha_to_mask(const sd::Image& image, sd::Tensor<float> alpha, int width, int height) {
        if (int(image.width) != width || int(image.height) != height)
            alpha = sd::ops::interpolate(alpha, {int64_t(image.width), int64_t(image.height), 1, 1}, sd::ops::InterpolateMode::Bilinear, false, false);
        sd::Image mask{image.width, image.height, 1, static_cast<uint8_t*>(malloc(size_t(image.width) * image.height))};
        if (mask.data == nullptr)
            throw std::runtime_error("matting mask allocation failed");
        for (size_t i = 0; i < size_t(image.width) * image.height; ++i)
            mask.data[i] = static_cast<uint8_t>(std::nearbyint(std::clamp(alpha.data()[i], 0.f, 1.f) * 255.f));
        return mask;
    }

    static sd::Image predict_vitmatte(ViTMatteRunner& runner, int threads, const sd::Image& image,
                                     const sd::Image& trimap, int max_width, int max_height) {
        if (trimap.data == nullptr || trimap.channel != 1 ||
            trimap.width != image.width || trimap.height != image.height)
            throw std::runtime_error("ViTMatte requires a one-channel trimap the same size as the image");
        const double scale = std::min({1.0, double(max_width) / image.width, double(max_height) / image.height});
        const int width = std::max(1, int(std::round(image.width * scale)));
        const int height = std::max(1, int(std::round(image.height * scale)));
        const int padded_w = (width + 31) / 32 * 32, padded_h = (height + 31) / 32 * 32;
        if (int64_t(padded_w) * padded_h > 1024 * 1024)
            throw std::runtime_error("ViTMatte supports at most 1,048,576 padded pixels; reduce --matting-size or --matting-height");

        const auto rgb = make_pil_rgb_input(image, width, height, false);
        sd::Tensor<float> input({padded_w, padded_h, 4, 1});
        std::fill_n(input.data(), input.numel(), 0.f);
        const int64_t plane = int64_t(padded_w) * padded_h;
        for (int y = 0; y < height; ++y) {
            for (int c = 0; c < 3; ++c)
                std::copy_n(rgb.data() + (int64_t(c) * height + y) * width, width,
                            input.data() + c * plane + int64_t(y) * padded_w);
            const auto sy = ((2 * int64_t(y) + 1) * image.height) / (2 * height);
            for (int x = 0; x < width; ++x) {
                const auto sx = ((2 * int64_t(x) + 1) * image.width) / (2 * width);
                const auto value = trimap.data[sy * image.width + sx];
                input.data()[3 * plane + int64_t(y) * padded_w + x] =
                    value == 0 ? 0.f : value == 255 ? 1.f : 128.f / 255.f;
            }
        }

        const int64_t t0 = ggml_time_ms();
        const auto logits = runner.compute(threads, input);
        if (logits.empty() || logits.numel() != plane)
            throw std::runtime_error("ViTMatte inference failed");
        sd::Tensor<float> alpha({width, height, 1, 1});
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const float logit = logits.data()[int64_t(y) * padded_w + x];
                alpha.data()[int64_t(y) * width + x] = 1.f / (1.f + std::exp(-logit));
            }
        }
        auto mask = alpha_to_mask(image, std::move(alpha), width, height);
        for (size_t i = 0; i < size_t(image.width) * image.height; ++i) {
            if (trimap.data[i] == 0 || trimap.data[i] == 255)
                mask.data[i] = trimap.data[i];
        }
        LOG_INFO("ViTMatte matting: %ux%u at %dx%d, %.2fs",
                 image.width, image.height, padded_w, padded_h, (ggml_time_ms() - t0) / 1000.f);
        return mask;
    }

    sd::Image MattingModel::predict(sd::Image image, int input_size, int input_height, sd::Image trimap) {
        const int patch = ben3 ? ben3->config.patch_size : 32;
        if (input_height <= 0)
            input_height = input_size;
        if (input_size < patch || input_size > 4096 || input_height < patch || input_height > 4096)
            throw std::runtime_error("input size must be between " + std::to_string(patch) + " and 4096");
        if (image.data == nullptr || image.width == 0 || image.height == 0 || image.channel == 0)
            throw std::runtime_error("matting requires a non-empty image");
        if (vitmatte) {
            Model::ExecutionScope scope(*this);
            scope.require_ready();
            return predict_vitmatte(*vitmatte, n_threads, image, trimap, input_size, input_height);
        }

        if (trimap.data != nullptr)
            throw std::runtime_error("a trimap requires ViTMatte weights");

        const int width  = input_size / patch * patch;
        const int height = input_height / patch * patch;
        if (width != input_size || height != input_height)
            LOG_VERBOSE("matting: aligning input size from %dx%d to %dx%d", input_size, input_height, width, height);

        Model::ExecutionScope scope(*this);
        scope.require_ready();
        const int64_t t0     = ggml_time_ms();
        const int64_t pixels = int64_t(width) * height;
        sd::Tensor<float> alpha({width, height, 1, 1});

        if (birefnet) {
            sd::Tensor<float> raw = birefnet->compute(n_threads, make_pil_rgb_input(image, width, height));
            if (raw.empty() || raw.numel() != pixels)
                throw std::runtime_error("BiRefNet inference failed");
            for (int64_t i = 0; i < pixels; ++i)
                alpha.data()[i] = 1.f / (1.f + std::exp(-raw.data()[i]));
            auto mask = alpha_to_mask(image, std::move(alpha), width, height);
            LOG_INFO("BiRefNet matting: %ux%u at %dx%d, %.2fs",
                     image.width, image.height, width, height, (ggml_time_ms() - t0) / 1000.f);
            return mask;
        }

        if (width != height)
            throw std::runtime_error("BEN3 requires a square input size");
        sd::Tensor<float> raw = ben3->compute(n_threads, make_ben3_input(image, width));
        const int masks       = ben3->config.num_masks;
        if (raw.empty() || raw.numel() != pixels * masks + masks)
            throw std::runtime_error("BEN3 inference failed");

        const float* scores = raw.data() + pixels * masks;
        const int best      = int(std::max_element(scores, scores + masks) - scores);
        const float* logits = raw.data() + pixels * best;
        for (int64_t i = 0; i < pixels; ++i)
            alpha.data()[i] = 1.f / (1.f + std::exp(-logits[i]));
        auto mask = alpha_to_mask(image, std::move(alpha), width, height);
        LOG_INFO("BEN3 matting: %ux%u at %dx%d, hypothesis %d of %d, %.2fs",
                 image.width, image.height, width, height, best + 1, masks, (ggml_time_ms() - t0) / 1000.f);
        return mask;
    }

    // Apply the square erosion and dilation as two separable sliding windows.
    static void trimap_pass(const uint8_t* input, uint8_t* output, int lines, int length,
                            size_t line_stride, size_t pixel_stride, int radius) {
        for (int line = 0; line < lines; ++line) {
            const size_t base = size_t(line) * line_stride;
            int possible = 0, uncertain = 0;
            auto update = [&](int pixel, int delta) {
                const uint8_t value = input[base + size_t(pixel) * pixel_stride];
                possible += value > 20 ? delta : 0;
                uncertain += value < 235 ? delta : 0;
            };
            for (int i = 0; i < std::min(radius, length); ++i)
                update(i, 1);
            for (int i = 0; i < length; ++i) {
                if (i + radius < length)
                    update(i + radius, 1);
                output[base + size_t(i) * pixel_stride] = uncertain == 0 ? 255 : possible > 0 ? 128 : 0;
                if (i >= radius)
                    update(i - radius, -1);
            }
        }
    }

    sd::Image MattingModel::predict_refined(MattingModel& refiner, sd::Image image, int input_size, int height, int radius) {
        if (!refiner.vitmatte)
            throw std::runtime_error("matting refinement requires ViTMatte refiner weights");
        if (vitmatte)
            throw std::runtime_error("matting refinement requires BEN3 or BiRefNet coarse weights");

        auto coarse = predict(image, input_size, height);
        std::unique_ptr<uint8_t, decltype(&free)> owner(coarse.data, free);
        const size_t pixels = size_t(coarse.width) * coarse.height;
        std::vector<uint8_t> horizontal(pixels), trimap(pixels);
        trimap_pass(coarse.data, horizontal.data(), int(coarse.height), int(coarse.width), coarse.width, 1, radius);
        trimap_pass(horizontal.data(), trimap.data(), int(coarse.width), int(coarse.height), 1, coarse.width, radius);
        return refiner.predict(image, 1024, 0, {coarse.width, coarse.height, 1, trimap.data()});
    }

}  // namespace sd::dgl::models
