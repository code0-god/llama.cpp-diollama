#include "matmul.hpp"
#include "npu_config.h"
#include <cstring>
#include <vector>

// Native test: no RoCC instructions. Inspect the bytes DMA will read.
static void check(ggml_type kind, bool scale_first) {
    constexpr int k = 256;
    constexpr int rows = NPU_D + 1;
    auto * ctx = ggml_init({4*ggml_tensor_overhead(), nullptr, true});
    auto * w = ggml_new_tensor_2d(ctx, kind, k, rows);
    ggml_set_name(w, "projection.weight");
    auto * scale = kind == GGML_TYPE_Q8_T ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : nullptr;
    if (scale) { ggml_set_name(scale, "projection.scale"); }
    auto * type = ggml::gemmini::weight_type(nullptr);
    auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, type);
    GGML_ASSERT(buf && ggml::gemmini::is_weight(w));
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    auto * op = ggml_mul_mat_ext(ctx, w, x, scale, nullptr);
    GGML_ASSERT(ggml::gemmini::supports(op));
    const float factor = 0.003971f;
    std::vector<float> values(k*rows);
    std::vector<unsigned char> raw(ggml_nbytes(w));
    for (int i = 0; i < k*rows; ++i) { values[i] = (i%251 - 125)*0.03125f; }
    if (scale) {
        for (int i = 0; i < k*rows; ++i) {
            raw[i] = static_cast<unsigned char>(i%251 - 125);
            values[i] = (i%251 - 125)*factor;
        }
    } else if (kind == GGML_TYPE_F32) {
        std::memcpy(raw.data(), values.data(), raw.size());
    } else {
        const auto * traits = ggml_get_type_traits(kind);
        traits->from_float_ref(values.data(), raw.data(), k*rows);
        traits->to_float(raw.data(), values.data(), k*rows);
    }
    if (scale && scale_first) { ggml_backend_tensor_set(scale, &factor, 0, sizeof(factor)); }
    ggml_backend_tensor_set(w, raw.data(), 0, raw.size());
    if (scale && !scale_first) { ggml_backend_tensor_set(scale, &factor, 0, sizeof(factor)); }
    values.resize(k*2*NPU_D, 0);
    for (size_t i = 0; i < values.size(); ++i) {
#if defined(NPU_PRECISION_FP16)
        const auto expected = ggml_fp32_to_fp16(values[i]);
#elif defined(NPU_PRECISION_BF16)
        const auto expected = ggml_fp32_to_bf16(values[i]);
#else
        const auto expected = values[i];
#endif
        GGML_ASSERT(!std::memcmp(static_cast<char *>(w->data) + i*sizeof(expected), &expected, sizeof(expected)));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    check(GGML_TYPE_Q8_T, true);
    for (auto t : {GGML_TYPE_Q8_T, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        check(t, false);
    }
}
