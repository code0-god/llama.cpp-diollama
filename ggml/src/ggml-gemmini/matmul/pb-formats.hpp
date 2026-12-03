#pragma once

#include "ggml.h"

// Format, stored block (signed qs and FP16 d), K per block, activation quantizer.
// Keep the default format for quantizing both attention operands first.
#define GGML_GEMMINI_PB_FORMATS(X) \
    X(Q8_0, block_q8_0, QK8_0, quantize_row_q8_0_ref)

namespace ggml::gemmini {

inline bool pb_supports_weight_type(ggml_type type) {
    switch (type) {
#define PB_TYPE(name, block, k, quantize) case GGML_TYPE_##name: return true;
        GGML_GEMMINI_PB_FORMATS(PB_TYPE)
#undef PB_TYPE
        default: return false;
    }
}

}
