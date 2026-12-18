#pragma once
#include "ggml.h"
namespace ggml::gemmini {
bool supports(const ggml_tensor * op);
bool mul_mat(ggml_tensor * op);
}
#ifdef GGML_GEMMINI_FP_WEIGHTS
#include "ggml-backend.h"
namespace ggml::gemmini {
ggml_backend_buffer_type_t weight_type(ggml_backend_dev_t dev);
bool is_weight(const ggml_tensor * tensor);
}
#endif
