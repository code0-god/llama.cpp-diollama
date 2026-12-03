#pragma once
#include "ggml.h"
#include "../ggml-npu-common/quantization/activation/preparation-cache.hpp"
struct ggml_backend_gemmini_context {
    std::string model_arch;
    ggml::npu::quants::PreparationCache preparation_cache;
};
void ggml_backend_gemmini_mul_mat(ggml_backend_gemmini_context *, ggml_tensor *);
