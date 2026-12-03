#include "../matmul.hpp"
#include "../stage-span.hpp"
#include "gemmini.h"
#include <algorithm>
#include <cstring>
#include <vector>

namespace ggml::gemmini {

bool supports(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) { return false; }
    const auto & w = *op->src[0];
    const auto & x = *op->src[1];
    return (w.type == GGML_TYPE_F32 || w.type == GGML_TYPE_F16) && x.type == GGML_TYPE_F32 &&
        w.ne[0] == x.ne[0] && x.ne[2] % w.ne[2] == 0 && x.ne[3] % w.ne[3] == 0 &&
        w.ne[1] <= int64_t(UINT32_MAX/sizeof(float));
}

static float value(const ggml_tensor & t, size_t k, size_t row, size_t h, size_t z) {
    const char * p = static_cast<const char *>(t.data) + k*t.nb[0] + row*t.nb[1] + h*t.nb[2] + z*t.nb[3];
    if (t.type == GGML_TYPE_F16) {
        ggml_fp16_t v;
        memcpy(&v, p, sizeof(v));
        return ggml_fp16_to_fp32(v);
    }
    float v;
    memcpy(&v, p, sizeof(v));
    return v;
}

// DIM8 FP32 hardware uses primitive WS commands, not the INT8 LOOP_WS engine.
static bool product(const float * a, const float * b, float * c, size_t m, size_t n, size_t k) {
    DIO_SPAN("npu.issue");
    constexpr uint32_t dim = 8, one = 0x3f800000, acc = 1u << 31, add = 1u << 30, full = 1u << 29;
    const auto * transport = gemmini_rocc_transport();
    auto send = [transport](auto encode, auto desc) {
        gemmini_command_t cmd;
        return encode(&desc, &cmd) == GEMMINI_OK && gemmini_issue(transport, &cmd, nullptr) == GEMMINI_OK;
    };
    if (!send(gemmini_encode_flush, gemmini_flush_desc_t{false}) ||
        !send(gemmini_encode_config_ex, gemmini_config_ex_desc_t{GEMMINI_DATAFLOW_WS,0,0,one,1,1,false,false,false}) ||
        !send(gemmini_encode_config_st, gemmini_config_st_desc_t{uint32_t(n*sizeof(float)),0,one})) { return false; }
    for (uint32_t id = 0; id < 3; ++id) {
        if (!send(gemmini_encode_config_ld, gemmini_config_ld_desc_t{
                    (id == 0 ? k : id == 1 ? n : 0)*sizeof(float),one,false,dim,1,id})) { return false; }
    }
    for (size_t i = 0; i < m; i += dim) {
        const uint32_t rows = std::min<size_t>(dim, m-i);
        for (size_t j = 0; j < n; j += dim) {
            const uint32_t cols = std::min<size_t>(dim, n-j);
            for (size_t p = 0; p < k; p += dim) {
                const uint32_t width = std::min<size_t>(dim, k-p);
                if (!send(gemmini_encode_mvin, gemmini_mvin_desc_t{0,uintptr_t(a+i*k+p),0,width,rows}) ||
                    !send(gemmini_encode_mvin, gemmini_mvin_desc_t{1,uintptr_t(b+p*n+j),dim,cols,width}) ||
                    !send(gemmini_encode_preload, gemmini_preload_desc_t{dim,acc|(p ? add : 0),cols,width,cols,rows}) ||
                    !send(gemmini_encode_compute, gemmini_compute_desc_t{false,0,UINT32_MAX,width,rows,cols,rows})) { return false; }
            }
            if (!send(gemmini_encode_mvout, gemmini_mvout_desc_t{uintptr_t(c+i*n+j),acc|add|full,cols,rows})) { return false; }
        }
    }
    return gemmini_drain(transport) == GEMMINI_OK;
}

bool mul_mat(ggml_tensor * op) {
    if (!supports(op)) { return false; }
    const auto & w = *op->src[0];
    const auto & x = *op->src[1];
    const size_t m = x.ne[1], n = w.ne[1], k = w.ne[0];
    std::vector<float> a(m*k), b(k*n);
    for (int64_t z = 0; z < x.ne[3]; ++z) {
        for (int64_t h = 0; h < x.ne[2]; ++h) {
            StageSpan prep("npu.prepare");
            for (size_t i = 0; i < m; ++i)
                for (size_t p = 0; p < k; ++p) { a[i*k+p] = value(x,p,i,h,z); }
            for (size_t j = 0; j < n; ++j)
                for (size_t p = 0; p < k; ++p) { b[p*n+j] = value(w,p,j,h/(x.ne[2]/w.ne[2]),z/(x.ne[3]/w.ne[3])); }
            prep.end();
            float * out = static_cast<float *>(op->data) + (z*x.ne[2]+h)*m*n;
            if (!product(a.data(), b.data(), out, m, n, k)) { return false; }
        }
    }
    return true;
}
}
