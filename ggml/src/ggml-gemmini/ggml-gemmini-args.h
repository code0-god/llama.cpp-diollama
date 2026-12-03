#pragma once

#include "../ggml-npu-common/types/matmul.hpp"
#include <gemmini_params.h>

#if defined(GGML_GEMMINI_CONFIGURED_DIM)
static_assert(DIM == GGML_GEMMINI_CONFIGURED_DIM,
              "Gemmini parameter header DIM does not match configured DIM");
#endif

static_assert(sizeof(elem_t) == GGML_GEMMINI_ACTIVATION_STORAGE_BYTES,
              "elem_t must match configured activation transport storage");
static_assert(sizeof(elem_t) == GGML_GEMMINI_WEIGHT_STORAGE_BYTES,
              "elem_t must match configured weight transport storage");
static_assert(GGML_GEMMINI_ACTIVATION_BITS == 16 ? std::is_same_v<elem_t, int16_t>
                                                 : std::is_same_v<elem_t, int8_t>,
              "elem_t must be int16_t only for A16/W16, otherwise int8_t");


enum tiled_matmul_type_t : int { OS, WS, CPU };
struct gemmini_transport;

namespace ggml::gemmini { using namespace ggml::npu; }

// Hardware invocation state stays with the Gemmini executor.
struct ggml_gemmini_args_t : npu_matmul_args {
    // Optional owned command context. Copies/slices retain it until their final drain.
    // An aliasing shared_ptr must retain the transport context and its backing buffers.
    // Empty selects the immutable RoCC transport; it never selects another invocation.
    std::shared_ptr<const gemmini_transport> transport;
    // scales, gemmini input val.
    scale_t     scale_B    = 1.f;
    scale_acc_t scale_D    = 1;
    int         act        = 0; // default NO_ACTIVATION
    acc_scale_t scale      = 1.0f;
    acc_scale_t bert_scale = 1.0f;
    bool repeating_bias = false;
    bool transpose_A    = false;
    bool full_C         = true;
    bool low_D          = false;
    // for weight checking
    uint8_t             weightA           = 0;
    tiled_matmul_type_t tiled_matmul_type = static_cast<tiled_matmul_type_t>(0);
};
