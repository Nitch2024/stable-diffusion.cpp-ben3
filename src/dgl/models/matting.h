#ifndef __SD_DGL_MODELS_MATTING_H__
#define __SD_DGL_MODELS_MATTING_H__

#include <memory>
#include <string>

#include "config.h"
#include "core/ggml_extend_backend.h"
#include "dgl/models/model_base.h"
#include "stable-diffusion.h"

struct BEN3Runner;
struct BiRefNetRunner;
struct ViTMatteRunner;

namespace sd::dgl::models {

    struct MattingParams {
        std::string path;
        std::string backend;
        std::string params_backend;
        bool linear_i8 = false;
    };

    // Foreground matting with BEN3, BiRefNet, or ViTMatte (picked from the weights). predict()
    // returns a one-channel U8 alpha mask at the input image size.
    struct MattingModel final : public Model {
        SDBackendManager backend_manager;
        std::shared_ptr<BEN3Runner> ben3;
        std::shared_ptr<BiRefNetRunner> birefnet;
        std::shared_ptr<ViTMatteRunner> vitmatte;

        MattingModel(std::shared_ptr<ModelManager> manager, std::shared_ptr<SDBackendPool> backends);
        ~MattingModel() override;

        bool init(MattingParams params);
        // height <= 0 uses input_size for both sides.
        sd::Image predict(sd::Image image, int input_size, int height = 0, sd::Image trimap = {});

        sd::Image predict_refined(MattingModel& refiner, sd::Image image, int input_size, int height, int radius);

    private:
        MattingParams params_;
        bool build(ModelLoader loader);
        bool build_variant(const Model& base, ModelLoader loader) override;
        bool attach_loras() override;
        void set_weight_adapter(const std::shared_ptr<WeightAdapter>& adapter) override;
    };

}  // namespace sd::dgl::models

#endif  // __SD_DGL_MODELS_MATTING_H__
