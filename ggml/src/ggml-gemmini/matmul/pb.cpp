#include "../matmul.hpp"
#include "../stage-span.hpp"
#include "tiling.hpp"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace ggml::gemmini {

bool supports(const ggml_tensor * op) {
    // Comparison mode: never silently substitute a CPU dot product.
    return op->op == GGML_OP_MUL_MAT;
}

static bool read_blocks(const ggml_tensor & t, size_t h, size_t b, std::vector<block_q8_0> & blocks) {
    const size_t k = t.ne[0];
    blocks.resize(t.ne[1] * (k / QK8_0));
    std::vector<float> row(k);
    for (int64_t j = 0; j < t.ne[1]; ++j) {
        const char * p = static_cast<const char *>(t.data) + b*t.nb[3] + h*t.nb[2] + j*t.nb[1];
        for (size_t i = 0; i < k; ++i) {
            if (t.type == GGML_TYPE_F32) {
                memcpy(&row[i], p + i*t.nb[0], sizeof(float));
            } else {
                ggml_fp16_t x;
                memcpy(&x, p + i*t.nb[0], sizeof(x));
                row[i] = ggml_fp16_to_fp32(x);
            }
            if (!std::isfinite(row[i])) { return false; }
        }
        quantize_row_q8_0_ref(row.data(), blocks.data() + j*(k/QK8_0), k);
    }
    return true;
}

bool mul_mat(ggml_tensor * op) {
    const auto & w = *op->src[0];
    const auto & x = *op->src[1];
    const bool attention = !strncmp(op->name, "kq-", 3) || !strncmp(op->name, "kqv-", 4);
    if (x.type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) ||
        (attention ? (w.type != GGML_TYPE_F16 && w.type != GGML_TYPE_F32) :
                     (w.type != GGML_TYPE_Q8_0 || !ggml_is_contiguous(&w))) ||
        w.ne[0] != x.ne[0] || w.ne[0] % QK8_0 || x.ne[2] % w.ne[2] || x.ne[3] % w.ne[3]) {
        GGML_LOG_ERROR("Gemmini-PB: unsupported %s (%s, %s); need Q8_0 linear weights and K divisible by 32\n",
                       op->name, w.name, ggml_type_name(w.type));
        return false;
    }
    const size_t m = x.ne[1], n = w.ne[1], nb = w.ne[0]/QK8_0;
    const auto & cfg = *gemmini_hw_config_build();
    const auto * transport = gemmini_rocc_transport();
    std::vector<block_q8_0> activations, weights;
    std::vector<int8_t> a(m*QK8_0), b(n*QK8_0);
    std::vector<int32_t> c(m*n);
    const auto tiles = tiling::select_ws_tiles(cfg, m, n, QK8_0, GEMMINI_ACT_NONE);
    tiling::Matmul mm;
    mm.dim_i = m; mm.dim_j = n; mm.dim_k = QK8_0;
    mm.a = uintptr_t(a.data()); mm.b = uintptr_t(b.data()); mm.c = uintptr_t(c.data());
    mm.stride_a = QK8_0; mm.stride_b = mm.stride_c = n; mm.full_c = true;
    mm.a_scale_bits = mm.b_scale_bits = mm.d_scale_bits = mm.acc_scale_bits = mm.config_ex_acc_scale_bits = 0x3f800000;
    for (int64_t z = 0; z < x.ne[3]; ++z) {
        for (int64_t h = 0; h < x.ne[2]; ++h) {
            const size_t wz = z/(x.ne[3]/w.ne[3]), wh = h/(x.ne[2]/w.ne[2]);
            StageSpan quant("quant.activation");
            if (!read_blocks(x, h, z, activations)) { return false; }
            quant.end();
            StageSpan prep("npu.prepare.weights");
            const auto * wp = reinterpret_cast<const block_q8_0 *>(static_cast<const char *>(w.data) + wz*w.nb[3] + wh*w.nb[2]);
            if (attention) {
                if (!read_blocks(w, wh, wz, weights)) { return false; }
                wp = weights.data();
            }
            prep.end();
            float * out = static_cast<float *>(op->data) + (z*x.ne[2] + h)*m*n;
            std::fill_n(out, m*n, 0.f);
            gemmini_command_t cmd;
            const gemmini_flush_desc_t flush{false};
            StageSpan issue_flush("npu.issue");
            if (gemmini_encode_flush(&flush, &cmd) != GEMMINI_OK ||
                gemmini_issue(transport, &cmd, nullptr) != GEMMINI_OK) { return false; }
            issue_flush.end();
            for (size_t block = 0; block < nb; ++block) {
                StageSpan pack("npu.prepare");
                for (size_t i = 0; i < m; ++i) {
                    const auto & v = activations[i*nb + block];
                    if (!std::isfinite(ggml_fp16_to_fp32(v.d))) { return false; }
                    std::copy_n(v.qs, QK8_0, &a[i*QK8_0]);
                }
                for (size_t j = 0; j < n; ++j) {
                    const auto & v = wp[j*nb + block];
                    if (!std::isfinite(ggml_fp16_to_fp32(v.d))) { return false; }
                    for (size_t k = 0; k < QK8_0; ++k) {
                        if (v.qs[k] == -128) { return false; }
                        b[k*n+j] = v.qs[k];
                    }
                }
                pack.end();
                StageSpan issue("npu.issue");
                if (tiling::run_ws(transport, cfg, mm, tiles) != GEMMINI_OK) { return false; }
                issue.end();
                DIO_SPAN("npu.post");
                for (size_t i = 0; i < m; ++i) {
                    const float sa = ggml_fp16_to_fp32(activations[i*nb+block].d);
                    for (size_t j = 0; j < n; ++j) {
                        out[i*n+j] += float(c[i*n+j]) * (sa * ggml_fp16_to_fp32(wp[j*nb+block].d));
                    }
                }
            }
        }
    }
    return true;
}
}
