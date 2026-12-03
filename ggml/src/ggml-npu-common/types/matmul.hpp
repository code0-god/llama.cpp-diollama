// ggml-gemmini/ggml-gemmini-args.h
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <tuple>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "../config/software.hpp"
#include "../profiling/include/npu/evaluation_metrics.hpp"
#include "geometry.hpp"
#include "../buffer/activation.hpp"
#include "../quantization/activation/meta.hpp"
#include "../quantization/activation/types.hpp"

namespace act = ggml::npu::quants::act;

namespace ggml::npu::quants::act::exsia {
struct StripeReadySink;
}

#include <ggml.h>
#ifndef GGML_COMMON_DECL
#define GGML_GEMMINI_ARGS_DEFINE_GGML_COMMON
#define GGML_COMMON_DECL_CPP
#endif
#include "../../ggml-common.h"
#ifdef GGML_GEMMINI_ARGS_DEFINE_GGML_COMMON
#undef GGML_COMMON_DECL_CPP
#undef GGML_GEMMINI_ARGS_DEFINE_GGML_COMMON
#endif
#include "storage.hpp"


/*
    Gemmini 호출 인자를 한 데 모은 구조체 + Q8_0 전처리 헬퍼
    기존에는 GemminiTensor가 ggml 텐서를 INT8 버퍼로 변환했으나, 정확도 측정을 위한 Q8_0 지원을 위해
    변환된 버퍼와 블록별 스케일을 명시적으로 관리할 필요 */
typedef struct npu_matmul_args {
    enum class weight_format_t : uint8_t {
        q8_0_unpacked_to_h1 = 0,
        q8_h0               = 1,
        q4_h0                    = 8,
        // 9 is retired.
    };


    // Geometry and format-dependent strides remain in their ABI field order.
    size_t I = 0;
    size_t J = 0;
    size_t K = 0;

    // A shares its backing with copies/slices; other raw input/output views borrow storage.
    act::QuantizedActivationBuffer A;
    npu_element_t *                       B      = nullptr;
    const float *                  A_fp32 = nullptr;
    const float *                  B_fp32 = nullptr;
    void *                         C      = nullptr;
    const void *                   D      = nullptr;

    size_t sA = 0;
    size_t sB = 0;
    size_t sC = 0;
    size_t sD = 0;

    size_t activation_row_offset      = 0;
    size_t activation_rows_per_stripe = 0;


    // setiing flags
    bool transpose_B    = false;

    // Metadata values own their containers; residual handles share payloads and the sink is
    // borrowed.
    act::Meta          act_quant{};
    int folding_anchor = GGML_GEMMINI_EXSIA_STRIPE_ANCHOR;
    act::ResidualRoute residual_route = act::ResidualRoute::ws_packet;
    const ggml::npu::quants::act::exsia::StripeReadySink * exsia_stripe_ready_sink = nullptr;


    // Unpacked vectors own backing; descriptor copies do not rebase raw aliases into those vectors.
    struct unpacked_weight {
        // Dense affine path (default): row-wise double-quantized planar weights
        std::vector<int8_t>   q_qs; // [logical_rows * K] dense int8 weights
        std::vector<uint8_t>  c_b;  // [logical_rows][blocks_per_row]
        std::vector<float>    s_rf; // [logical_rows]
        std::vector<uint16_t> R;    // [logical_rows]

        // Stripe-wise scale metadata (stripe_J logical output columns per shared stripe)
        std::vector<float>    s_rf_stripe; // [num_stripes_J] per-stripe float scale
        std::vector<uint16_t> R_stripe;    // [num_stripes_J] per-stripe offset
        size_t                stripe_J =
            0; // producer stripe width used for unpacked stripe metadata (0 or 1 = row-wise)
        size_t logical_stripe_J = 1;

        // Legacy Q8_0 path (preserved, not used by default)
        std::vector<int8_t> q;
        std::vector<float>  scales; // [logical_rows][blocks_K] row-major
        const block_q8_0 *  blocks = nullptr;

        int64_t dim_k = 0;
        int64_t dim_j = 0;
        int64_t dim_z = 0;
        int64_t dim_w = 0;

        size_t   logical_cols = 0; // logical rows (J * Z * W) [legacy name]
        size_t   blocks_K     = 0;
        size_t   blocks_J     = 0; // logical rows (J * Z * W) for scale rows
        size_t   blocks_I     = 0; // legacy alias for logical rows (keep for ABI)
        uint32_t block_size_k = GGML_GEMMINI_BLOCK_SIZE;
        size_t   stride       = 0;
        bool     transpose_b  = true;
    };

    unpacked_weight unpacked;

    // Borrowed weight blocks/scales must outlive every consumer of this descriptor.
    const block_q8_0 * B_blocks = nullptr;
    const float *      B_scales = nullptr; // [blocks_J][blocks_K] row-major (row = J*Z*W)

    bool                 weight_i8_scale_active = false;
    float                weight_scale           = 1.0f;
    weight_format_t weight_format          = weight_format_t::q8_0_unpacked_to_h1;

    // Native matched-width FULL-provider formats. Each block spans 32 K
    // elements; Q4 callbacks unpack signed nibbles for the typed provider ABI.
    const block_q4_0 *   q4_h0_blocks          = nullptr;
    size_t                native_block_count    = 0;
    size_t                native_blocks_per_row = 0;
    // Checked available backing extent for native block readers. Native
    // dispatch requires a nonzero extent covering every declared block.
    size_t native_weight_bytes = 0;

    // Dense affine weight fields (default path, no mode flag needed)
    const uint8_t *  c_b            = nullptr; // [J * blocks_per_row] per-block effective code
    const float *    s_rf           = nullptr; // [J] per-row float scale
    const uint16_t * R              = nullptr; // [J] per-row offset
    size_t           blocks_per_row = 0;       // K / 32

    size_t           stripe_J    = 0; // logical output-column element count per shared scale stripe
    const float *    s_rf_stripe = nullptr; // [num_stripes_J] per-stripe float scale
    const uint16_t * R_stripe    = nullptr; // [num_stripes_J] per-stripe offset

    size_t blocks_K = 0; // number of Q8_0 blocks along the K dimension
    size_t blocks_J = 0; // number of logical rows covered by scale table (J * Z * W)
    size_t blocks_I = 0; // legacy alias for rows (kept for ABI)

    uint32_t block_size_k = GGML_GEMMINI_BLOCK_SIZE;

    // Borrowed destination; execution may redirect this view to an owned stage, then restore it.
    float * f_out            = nullptr;
    size_t  col_stride_f_out = 0;
    size_t  stride_f_out     = 0;

    // model_arch is borrowed; the matmul_layer string below owns its identity.
    uint8_t      reserved_layer_metadata = 0;
    const char * model_arch              = nullptr;

    // Gemmini auto-tiling counts in NPU_D units (multiply by NPU_D to get element counts).
    size_t tile_I = 0;
    size_t tile_J = 0;
    size_t tile_K = 0;

    inline ggml::npu::NpuGeometryResult activation_geometry() const {
        return ggml::npu::make_npu_geometry({{I, J, K}, {tile_I, tile_J, tile_K}, NPU_D});
    }

    inline bool activation_geometry_matches(ggml::npu::NpuGeometry & geometry) const {
        const auto result = activation_geometry();
        if (!result.ok() || activation_rows_per_stripe != result.geometry.stripe_rows)
            return false;
        geometry = result.geometry;
        return true;
    }

    inline ggml::npu::NpuGeometryResult activation_quant_geometry() const {
        const size_t array_dim = NPU_D;
        if (array_dim == 0)
            return activation_geometry();
        const auto tile_or_full_extent = [](size_t tile, size_t extent, size_t dimension) {
            if (tile != 0)
                return tile;
            return extent / dimension + static_cast<size_t>(extent % dimension != 0);
        };
        return ggml::npu::make_npu_geometry({{I, J, K},
                                                     {tile_or_full_extent(tile_I, I, array_dim),
                                                      tile_or_full_extent(tile_J, J, array_dim),
                                                      tile_or_full_extent(tile_K, K, array_dim)},
                                                     array_dim});
    }

    inline bool activation_quant_geometry_matches(ggml::npu::NpuGeometry & geometry) const {
        const auto result = activation_quant_geometry();
        if (!result.ok() || (activation_rows_per_stripe != 0 &&
                             activation_rows_per_stripe != result.geometry.stripe_rows))
            return false;
        geometry = result.geometry;
        return true;
    }

    inline size_t stripe_J_or_rowwise_elems() const {
        return stripe_J > 0 ? stripe_J : 1;
    }
    inline bool stripe_mode_matches_tile_j(size_t tile_J_elems) const {
        return stripe_J <= 1 || (tile_J_elems > 0 && stripe_J == tile_J_elems);
    }
    // Gemmini call metadata (for debugging/validation)
    size_t gemmini_call_k_logical    = 0;
    size_t gemmini_call_k_aligned    = 0;
    size_t gemmini_call_tile_k_elems = 0;

    // Owned identity and shared immutable observation contexts survive asynchronous consumers.
    std::string matmul_layer;
    // Optional immutable driver provenance, explicitly owned by asynchronous
    // native/RMD work. No process-global phase and no allocation when off.
#if GGML_GEMMINI_ACT_QUANT_METRICS || GGML_GEMMINI_RESIDUAL_METRICS || GGML_GEMMINI_SCALE_METRICS
    std::shared_ptr<ggml::npu::evaluation::Invocation> evaluation_context;
#endif

    inline bool has_native_matched_width_contract() const {
        if (J == 0 || K == 0 || K % 32 != 0 || native_blocks_per_row != K / 32 ||
            J > std::numeric_limits<size_t>::max() / native_blocks_per_row ||
            native_block_count != J * native_blocks_per_row) {
            return false;
        }

        const void * blocks      = nullptr;
        size_t       alignment   = 1;
        size_t       block_bytes = 0;
        switch (weight_format) {
        case weight_format_t::q4_h0:
            blocks      = q4_h0_blocks;
            alignment   = alignof(block_q4_0);
            block_bytes = sizeof(block_q4_0);
            break;
        default:
            return false;
        }
        return blocks != nullptr &&
               native_block_count <= std::numeric_limits<size_t>::max() / block_bytes &&
               native_weight_bytes >= native_block_count * block_bytes &&
               reinterpret_cast<uintptr_t>(blocks) % alignment == 0;
    }

    // GGUF Q8_0 blocks used as stored (H0): fp16 d is the floating block scale.
    inline bool has_q8_h0_contract() const {
        return weight_format == weight_format_t::q8_h0 && B_blocks != nullptr && J != 0 &&
               K != 0 && K % QK8_0 == 0 && blocks_K == K / QK8_0 && blocks_J == J &&
               J <= std::numeric_limits<size_t>::max() / blocks_K &&
               J * blocks_K <= std::numeric_limits<size_t>::max() / sizeof(block_q8_0) &&
               native_weight_bytes >= J * blocks_K * sizeof(block_q8_0) &&
               reinterpret_cast<uintptr_t>(B_blocks) % alignof(block_q8_0) == 0;
    }

} npu_matmul_args;
