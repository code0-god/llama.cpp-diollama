#include "matmul.hpp"
#include "stage-span.hpp"
#include "matmul/tiling.hpp"
#include "npu_config.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace ggml::gemmini {
namespace {
#if NPU_PRECISION_CODE == 0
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
#else
#if defined(NPU_PRECISION_FP32)
using Input = float;
constexpr ggml_type input_type = GGML_TYPE_F32;
Input from_float(float x) { return x; }
#elif defined(NPU_PRECISION_FP16)
using Input = ggml_fp16_t;
constexpr ggml_type input_type = GGML_TYPE_F16;
Input from_float(float x) { return ggml_fp32_to_fp16(x); }
#elif defined(NPU_PRECISION_BF16)
using Input = ggml_bf16_t;
constexpr ggml_type input_type = GGML_TYPE_BF16;
Input from_float(float x) { return ggml_fp32_to_bf16(x); }
#endif
static_assert(sizeof(Input) == NPU_INPUT_STORAGE_BYTES && NPU_ACC_BITS == 32);
constexpr uint32_t mvin_one = input_type == GGML_TYPE_F16 ? 0x3c00 : 0x3f800000;

Input element(const ggml_tensor & t, size_t k, size_t row, size_t i2, size_t i3) {
    const char * p = static_cast<const char *>(t.data) + k*t.nb[0] + row*t.nb[1] + i2*t.nb[2] + i3*t.nb[3];
    if (t.type == input_type) return *reinterpret_cast<const Input *>(p);
    if (t.type == GGML_TYPE_F16) return from_float(ggml_fp16_to_fp32(*reinterpret_cast<const ggml_fp16_t *>(p)));
    if (t.type == GGML_TYPE_BF16) return from_float(ggml_bf16_to_fp32(*reinterpret_cast<const ggml_bf16_t *>(p)));
    return from_float(*reinterpret_cast<const float *>(p));
}

// Only mismatched, contiguous weights need conversion. Use one row of scratch for F16 <-> BF16.
void convert_weights(const ggml_tensor & w, Input * dst) {
    DIO_SPAN("quant.weights");
    const int64_t n = ggml_nelements(&w);
#if defined(NPU_PRECISION_FP32)
    if (w.type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t *>(w.data), dst, n);
    } else {
        ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t *>(w.data), dst, n);
    }
#else
#if defined(NPU_PRECISION_FP16)
    const auto narrow = ggml_fp32_to_fp16_row;
    const auto widen = ggml_bf16_to_fp32_row;
    using Source = ggml_bf16_t;
#else
    const auto narrow = ggml_fp32_to_bf16_row;
    const auto widen = ggml_fp16_to_fp32_row;
    using Source = ggml_fp16_t;
#endif
    if (w.type == GGML_TYPE_F32) {
        narrow(static_cast<const float *>(w.data), dst, n);
        return;
    }
    const int64_t k = w.ne[0];
    std::vector<float> row(k);
    for (int64_t j = 0; j < w.ne[1]; ++j) {
        widen(static_cast<const Source *>(w.data) + j*k, row.data(), k);
        narrow(row.data(), dst + j*k, k);
    }
#endif
}
#endif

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
#ifdef GGML_GEMMINI_CPU_MATMUL
    (void) op;
    return false;
#else
    if (op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) { return false; }
    const auto & w = *op->src[0];
    const auto & x = *op->src[1];
#if NPU_PRECISION_CODE == 0
    const ggml_tensor * scale = op->src[2];  // the weight's scale, from ggml_mul_mat_ext
    if (x.type != GGML_TYPE_F32 || op->src[3]) { return false; }
    if (attention_node(op)) { return !scale && (w.type == GGML_TYPE_F32 || w.type == GGML_TYPE_F16); }
    // Q8_T: the int8 weight is the array's operand as it is, its one scale applied to the result.
    return w.type == GGML_TYPE_Q8_T && ggml_is_matrix(&w) && ggml_is_contiguous(&w) &&
           scale && scale->type == GGML_TYPE_F32 && ggml_is_scalar(scale);
#else
    if (x.type != GGML_TYPE_F32 || op->src[2] || op->src[3]) { return false; }
    if (w.type != GGML_TYPE_F32 && w.type != GGML_TYPE_F16 && w.type != GGML_TYPE_BF16) { return false; }
    return attention_node(op) || (ggml_is_matrix(&w) && ggml_is_contiguous(&w) &&
                                  ggml_is_matrix(&x) && ggml_is_contiguous(&x));
#endif
#endif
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
#if NPU_PRECISION_CODE == 0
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
#else
    StageSpan buffers("npu.alloc");
    const bool convert = w.type != input_type;
    const bool direct = op->nb[1] == J*sizeof(float);
    // LOOP_WS loads whole DIM-row blocks of B: packed B has K rows, transposed B has J rows.
    const size_t b_rows = packed ? K : J;
    const size_t b_rows_padded = (b_rows + cfg.dim - 1) / cfg.dim * cfg.dim;
    const bool stage_b = packed || convert || b_rows != b_rows_padded;
    std::vector<Input> a(I*K), b(stage_b ? b_rows_padded*(packed ? J : K) : 0);
    std::vector<float> c(direct ? 0 : I*J);
    if (direct) {
        // DMA cannot fault in pages. The NPU overwrites the entire contiguous output.
        constexpr size_t page_size = 4096;
        auto * out = static_cast<volatile unsigned char *>(op->data);
        const size_t bytes = ggml_nbytes(op);
        for (size_t offset = 0; offset < bytes; offset += page_size - uintptr_t(out + offset) % page_size) {
            out[offset] = 0;
        }
    }
    const size_t r2 = x.ne[2]/w.ne[2], r3 = x.ne[3]/w.ne[3];
    buffers.end();
    if (!packed && convert) {
        convert_weights(w, b.data());
    } else if (!packed && stage_b) {
        StageSpan weights("npu.pack");
        std::memcpy(b.data(), w.data, J*K*sizeof(Input));
    }

    tiling::Matmul mm;
    mm.dim_i = I; mm.dim_j = J; mm.dim_k = K;
    mm.a = uintptr_t(a.data()); mm.b = uintptr_t(stage_b ? b.data() : w.data);
    mm.stride_a = K; mm.stride_b = packed ? J : K; mm.stride_c = J;
    mm.b_transpose = !packed;
    mm.full_c = true;
    mm.a_scale_bits = mm.b_scale_bits = mm.d_scale_bits = mvin_one;
    mm.acc_scale_bits = mm.config_ex_acc_scale_bits = 0x3f800000;
    size_t last = SIZE_MAX;
    for (size_t h3 = 0; h3 < size_t(x.ne[3]); ++h3) {
        for (size_t h2 = 0; h2 < size_t(x.ne[2]); ++h2) {
            const size_t head = (h3/r3)*w.ne[2] + h2/r2;
            if (packed && last != head) {
                StageSpan weights(convert ? "quant.weights" : "npu.pack");
                for (size_t k = 0; k < K; ++k) {
                    for (size_t j = 0; j < J; ++j) { b[k*J+j] = element(w,k,j,h2/r2,h3/r3); }
                }
                last = head;
            }
            StageSpan activation(input_type == GGML_TYPE_F32 ? "npu.pack" : "quant.activation");
            for (size_t i = 0; i < I; ++i) {
                for (size_t k = 0; k < K; ++k) { a[i*K+k] = element(x,k,i,h2,h3); }
            }
            activation.end();
            auto * out = static_cast<char *>(op->data) + h2*op->nb[2] + h3*op->nb[3];
            mm.c = direct ? uintptr_t(out) : uintptr_t(c.data());
            StageSpan issue(submit_span);
            auto tiles = tiling::select_ws_tiles(cfg, I, J, K, mm.act);
            if (tiling::run_ws(transport, cfg, mm, tiles) != GEMMINI_OK) { return false; }
            issue.end();
            if (!direct) {
                for (size_t i = 0; i < I; ++i) {
                    std::memcpy(out + i*op->nb[1], c.data() + i*J, J*sizeof(float));
                }
            }
        }
    }
#endif
    return true;
}
} // namespace ggml::gemmini
