#include "matmul.hpp"
#include "stage-span.hpp"
#include "matmul/tiling.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace ggml::gemmini {
namespace {
float element(const ggml_tensor & t, size_t k, size_t row, size_t i2, size_t i3) {
    const char * p = static_cast<const char *>(t.data) + k*t.nb[0] + row*t.nb[1] + i2*t.nb[2] + i3*t.nb[3];
    if (t.type == GGML_TYPE_F16) return ggml_fp16_to_fp32(*reinterpret_cast<const ggml_fp16_t *>(p));
    return *reinterpret_cast<const float *>(p);
}

float operand_scale(const ggml_tensor & t) {
    DIO_SPAN("quant.scale");
    double max_abs = 0.0;
    const int64_t rows = t.ne[1]*t.ne[2]*t.ne[3];  // a maximum: any split of the rows gives the same
#if defined(GGML_GEMMINI_HAS_OPENMP)
#pragma omp parallel reduction(max : max_abs)
    {
#if DIO_EVENTS
        DIO_SPAN(DIO_TEAM_NAME("quant.scale"));
#endif
#pragma omp for nowait
#endif
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t k = 0; k < t.ne[0]; ++k) {
                const float x = element(t, k, r % t.ne[1], (r / t.ne[1]) % t.ne[2], r / (t.ne[1]*t.ne[2]));
                if (std::isfinite(x)) max_abs = std::max(max_abs, std::fabs(double(x)));
            }
#if defined(GGML_GEMMINI_HAS_OPENMP)
    }
#endif
    return max_abs == 0.0 ? 1.0f : float(max_abs / 127.0);
}


int8_t quantize(float value, float scale) {
    return std::isfinite(value) ? int8_t(std::lrint(std::clamp(double(value)/scale, -128.0, 127.0))) : 0;
}

} // namespace

bool attention_node(const ggml_tensor * op) {
#if GGML_GEMMINI_TENSOR_ATTENTION
    // These names are assigned by llama's attention graph callback, before scheduling.
    return !strncmp(op->name, "kq-", 3) || !strncmp(op->name, "kqv-", 4);
#else
    (void) op;
    return false;
#endif
}

bool supports(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) { return false; }
    const auto & w = *op->src[0];
    const auto & x = *op->src[1];
    const ggml_tensor * scale = op->src[2];  // the weight's scale, from ggml_mul_mat_ext
    if (x.type != GGML_TYPE_F32 || op->src[3]) { return false; }
    if (attention_node(op)) { return !scale && (w.type == GGML_TYPE_F32 || w.type == GGML_TYPE_F16); }
    // Q8_T: the int8 weight is the array's operand as it is, its one scale applied to the result.
    return w.type == GGML_TYPE_Q8_T && ggml_is_matrix(&w) && ggml_is_contiguous(&w) &&
           scale && scale->type == GGML_TYPE_F32 && ggml_is_scalar(scale);
}

bool mul_mat(ggml_tensor * op) {
    if (!supports(op)) { return false; }
    const auto & w = *op->src[0];
    const auto & x = *op->src[1];
    const size_t I = x.ne[1], J = w.ne[1], K = w.ne[0];
    const bool packed = attention_node(op);
    const auto * transport = gemmini_rocc_transport();
    const auto & cfg = *gemmini_hw_config_build();
    const gemmini_flush_desc_t flush{false};
    gemmini_command_t cmd;
    StageSpan flush_span("npu.flush");
    if (gemmini_encode_flush(&flush, &cmd) != GEMMINI_OK || gemmini_issue(transport, &cmd, nullptr) != GEMMINI_OK) { return false; }
    flush_span.end();
    const float ws = packed ? operand_scale(w) : *static_cast<const float *>(op->src[2]->data);
    const float xs = operand_scale(x);
    StageSpan buffers("npu.alloc");
    std::vector<int8_t> a(I*K), b(packed ? K*J : 0);
    std::vector<int32_t> c(I*J);

    const size_t r2 = x.ne[2]/w.ne[2], r3 = x.ne[3]/w.ne[3];
    buffers.end();
    size_t last = SIZE_MAX;
    for (size_t h3 = 0; h3 < size_t(x.ne[3]); ++h3) {
        for (size_t h2 = 0; h2 < size_t(x.ne[2]); ++h2) {
            const size_t head = (h3/r3)*w.ne[2] + h2/r2;
            if (packed && last != head) {
                DIO_SPAN("quant.weights");
#ifdef GGML_GEMMINI_HAS_OPENMP
#pragma omp parallel
                {
#if DIO_EVENTS
                    DIO_SPAN(DIO_TEAM_NAME("quant.weights"));
#endif
#pragma omp for nowait
#endif
                    for (size_t k = 0; k < K; ++k) {
                        for (size_t j = 0; j < J; ++j) { b[k*J+j] = quantize(element(w,k,j,h2/r2,h3/r3),ws); }
                    }
#ifdef GGML_GEMMINI_HAS_OPENMP
                }
#endif
                last = head;
            }
            StageSpan quant("quant.activation");
#ifdef GGML_GEMMINI_HAS_OPENMP
#pragma omp parallel
            {
#if DIO_EVENTS
                DIO_SPAN(DIO_TEAM_NAME("quant.activation"));
#endif
#pragma omp for nowait
#endif
                for (size_t i = 0; i < I; ++i) {
                    for (size_t k = 0; k < K; ++k) { a[i*K+k] = quantize(element(x,k,i,h2,h3),xs); }
                }
#ifdef GGML_GEMMINI_HAS_OPENMP
            }
#endif
            quant.end();
            StageSpan issue(submit_span);
            tiling::Matmul mm;
            mm.dim_i = I; mm.dim_j = J; mm.dim_k = K;
            mm.a = uintptr_t(a.data()); mm.b = uintptr_t(packed ? b.data() : w.data); mm.c = uintptr_t(c.data());
            mm.stride_a = K; mm.stride_b = packed ? J : K; mm.stride_c = J;
            mm.b_transpose = !packed;
            mm.full_c = true;
            mm.a_scale_bits = mm.b_scale_bits = mm.d_scale_bits = mm.acc_scale_bits = mm.config_ex_acc_scale_bits = 0x3f800000;
            auto tiles = tiling::select_ws_tiles(cfg, I, J, K, mm.act);
            if (tiling::run_ws(transport, cfg, mm, tiles) != GEMMINI_OK) { return false; }
            issue.end();
            DIO_SPAN("npu.dequant");
            auto * out = reinterpret_cast<float *>(static_cast<char *>(op->data) + h2*op->nb[2] + h3*op->nb[3]);
#ifdef GGML_GEMMINI_HAS_OPENMP
#pragma omp parallel
            {
#if DIO_EVENTS
                DIO_SPAN(DIO_TEAM_NAME("npu.dequant"));
#endif
#pragma omp for nowait
#endif
                for (size_t i = 0; i < I; ++i) {
                    for (size_t j = 0; j < J; ++j) {
                        out[i*J+j] = packed ? float(c[i*J+j]) * (ws*xs) : float(double(c[i*J+j])*ws*xs);
                    }
                }
#ifdef GGML_GEMMINI_HAS_OPENMP
            }
#endif
        }
    }
    return true;
}
} // namespace ggml::gemmini
