#include "../ggml-npu-common/profiling/include/npu/trace-context.hpp"
#include "stage-span.hpp"
// ggml-gemmini.cpp

#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <new>
#include <cstdlib>

#include <limits>
#include <stdexcept>

#include <atomic>
#include <memory>
#include <mutex>
#include <set>
#include <tuple>
#include "ggml-impl.h"
#include "ggml-dio.h"
#include "ggml-gemmini.h"
#include "../ggml-npu-common/config/software.hpp"
#include "ggml-backend-impl.h"
#include "ggml-quants.h"

#include "../ggml-npu-common/profiling/include/npu/log.hpp"
#include "../ggml-npu-common/profiling/include/npu/performance.hpp"
#if LOG_CYCLE
#include "../ggml-npu-common/profiling/include/npu/semantic.hpp"
#endif
#if LOG_CYCLE
#include "json.hpp"
#include "../ggml-npu-common/profiling/src/trace-metadata.hpp"
#endif
#include "dump/dump_tensor.hpp"

#include <gemmini_params.h>
#include "matmul/baseline.hpp"
#include "../ggml-npu-common/profiling/include/npu/layer.hpp"
#include "matmul/execution.hpp"
#include "ggml-gemmini-args.h"
#include "ggml-gemmini-matmul.hpp"
#include "../ggml-npu-common/quantization/activation/quantize.hpp"
// #include "quantization/ggml-gemmini-quantize.h"

#if LOG_DUMP
#include <atomic>
#endif

#ifndef TRANSPOSE_B
#define TRANSPOSE_B 1
#endif
#ifndef FULL_C
#define FULL_C 1
#endif
#ifndef LOW_D
#define LOW_D 0
#endif
#ifndef OPTION
#define OPTION CPU
#endif

#include "ops.hpp"
#if defined(GGML_GEMMINI_HAS_OPENMP)
#include <omp.h>
#endif

namespace {

void log_outer_cpu_interval(const ggml_gemmini_args_t & args,
                            uint64_t                    invocation_id,
                            const char *                op,
                            const gemmini_cpu_sample &  start,
                            const gemmini_cpu_sample &  end,
                            bool                        cpu_work = true,
                            bool                        success  = true) noexcept {
#if LOG_CYCLE
    using namespace ggml::gemmini;
    try {
        gemmini_cpu_totals totals{};
        gemmini_cpu_timing_add(&totals, &start, &end);
#if CYCLE_DETAIL
        if (cpu_work)
            performance::record_cpu_wall(start.ns, end.ns);
#endif
        ggml::npu::log::CycleRecord record{args.matmul_layer.c_str(), op, start.counter, end.counter};
        record.source = start.native_source == GEMMINI_CPU_COUNTER_THREAD_PERF
                            ? "linux_perf_cpu_cycles"
                            : "unavailable";
        record.unit   = "cycle";
        project_matmul_cpu_identity(record, nullptr, matmul_cpu_run_id(args));
#if CYCLE_DETAIL
        std::string tail =
            ",\"matmul_invocation_id\":" + std::to_string(invocation_id) +
            ",\"cpu_measurement_version\":1,\"additive\":false,\"aggregation_role\":\"" +
            (cpu_work ? "cpu_stage" : "caller_envelope") +
            "\",\"operation_success\":" + (success ? "true" : "false") +
            ",\"native_cycles\":" + cycle::serialize_cpu_native(start, end) + ",\"host_timing\":" +
            cycle::serialize_host_timing(start.ns, end.ns, start.tid, end.tid) +
            ",\"thread_cpu_timing\":" +
            cycle::serialize_thread_cpu_timing(
                {start.ns, start.tid, start.thread_cpu_ns, start.thread_cpu_valid != 0},
                {end.ns, end.tid, end.thread_cpu_ns, end.thread_cpu_valid != 0});
#else
        std::string tail = ",\"matmul_invocation_id\":" + std::to_string(invocation_id) +
                           ",\"aggregation_role\":\"" +
                           (cpu_work ? std::string("cpu_stage") : std::string("caller_envelope")) +
                           "\",\"operation_success\":" + (success ? "true" : "false") +
                           ",\"ns_start\":" + std::to_string(start.ns) +
                           ",\"ns_end\":" + std::to_string(end.ns);
        if (start.tid != 0 && start.tid == end.tid) {
            tail += ",\"tid\":" + std::to_string(start.tid);
        } else {
            tail += ",\"tid_start\":" + std::to_string(start.tid) +
                    ",\"tid_end\":" + std::to_string(end.tid);
        }
#endif
        nlohmann::json facts;
#if CYCLE_DETAIL
        facts                = trace::cpu_timing_facts(start, end);
        facts["record_type"] = "CYCLE_INTERVAL";
        facts["source"]      = record.source;
#else
        const auto correlation =
            record.correlation.captured ? record.correlation : ggml::npu::log::current_cpu_correlation();
        facts = correlation.present || correlation.semantic_context
                    ? nlohmann::json{{"record_type", "CYCLE_INTERVAL"}}
                    : nlohmann::json{{"kind", "cycle"}};
#endif
        const auto origin =
            start.trace.flags & GEMMINI_TRACE_CAPTURED ? start.trace : gemmini_trace_capture();
        tail += trace::metadata_suffix(
            trace::origin_fields(facts, origin, gemmini_trace_reserve_ids(1)),
            facts.contains("kind"));
        ggml::npu::log::cycle.write_decorated(ggml::npu::log::serialize_checked_cycle_record(
            record,
            totals.cycles_valid_count == 1 && totals.cycles_reason == nullptr,
            totals.cycles_reason,
            nullptr,
            tail));
    } catch (...) {
        ggml::npu::log::cycle.report_failure("Gemmini outer CPU interval");
    }
#else
    (void)args;
    (void)invocation_id;
    (void)op;
    (void)start;
    (void)end;
    (void)cpu_work;
    (void)success;
#endif
}

bool gemmini_is_extended_dequant_weight_type(ggml_type type) {
    return type == GGML_TYPE_Q4_0;
}

std::uint8_t gemmini_product_weight_bits(ggml_type type) {
    switch (type) {
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q4_K:
        return 4;
    default:
        return 8;
    }
}


void gemmini_matmul_fp_facade(size_t              I,
                              size_t              J,
                              size_t              K,
                              const float *       activation,
                              const float *       weights,
                              float *             output,
                              const std::string & matmul_layer) {
    ggml_gemmini_args_t args{};
    args.matmul_layer = matmul_layer;
    args.I                 = I;
    args.J                 = J;
    args.K                 = K;
    args.A_fp32            = activation;
    args.B_fp32            = weights;
    args.sA                = K;
    args.sB                = K;
    args.f_out             = output;
    args.col_stride_f_out  = 0;
    args.stride_f_out      = J;
    args.tiled_matmul_type = CPU;

    ggml::gemmini::MatMul facade(args);
    const auto            result = facade.run_full();
    if (result.status != ggml::gemmini::MatMulStatus::success) {
        GGML_ABORT("Gemmini FP32 facade execution failed");
    }
}

bool gemmini_dim_to_size(int64_t dim, size_t & out) {
    if (dim <= 0)
        return false;

    out = static_cast<size_t>(dim);
    return true;
}

bool gemmini_checked_mul(size_t lhs, size_t rhs, size_t & out) {
    if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs)
        return false;

    out = lhs * rhs;
    return true;
}

bool gemmini_set_native_matched_weight_args(const ggml_tensor *   weight,
                                            ggml_gemmini_args_t & args) {
    if (weight == nullptr || weight->data == nullptr || weight->view_src != nullptr ||
        weight->view_offs != 0 || weight->ne[0] <= 0 || weight->ne[0] % 32 != 0 ||
        weight->ne[1] <= 0 || weight->ne[2] != 1 || weight->ne[3] != 1) {
        return false;
    }

    const bool q4  = weight->type == GGML_TYPE_Q4_0;
    if (q4 && GGML_GEMMINI_WEIGHT_BITS != 4) {
        return false;
    }

    size_t block_size      = 0;
    size_t block_alignment = 1;
    switch (weight->type) {
    case GGML_TYPE_Q4_0:
        args.weight_format = ggml_gemmini_args_t::weight_format_t::q4_h0;
        block_size         = sizeof(block_q4_0);
        block_alignment    = alignof(block_q4_0);
        break;
    default:
        return false;
    }

    const size_t rows           = static_cast<size_t>(weight->ne[1]);
    const size_t k              = static_cast<size_t>(weight->ne[0]);
    const size_t blocks_per_row = k / 32;
    size_t       row_bytes      = 0;
    size_t       total_bytes    = 0;
    size_t       block_count    = 0;
    if (!gemmini_checked_mul(blocks_per_row, block_size, row_bytes) ||
        !gemmini_checked_mul(row_bytes, rows, total_bytes) ||
        !gemmini_checked_mul(blocks_per_row, rows, block_count) || weight->nb[0] != block_size ||
        weight->nb[1] != row_bytes || weight->nb[2] != total_bytes ||
        weight->nb[3] != total_bytes ||
        reinterpret_cast<uintptr_t>(weight->data) % block_alignment != 0 ||
        (args.J != 0 && args.J != rows) || (args.K != 0 && args.K != k)) {
        return false;
    }

    args.J                      = rows;
    args.K                      = k;
    args.B                      = nullptr;
    args.B_blocks               = nullptr;
    args.B_scales               = nullptr;
    args.weight_i8_scale_active = false;
    args.weight_scale           = 1.0f;
    args.blocks_per_row         = 0;
    args.blocks_K               = blocks_per_row;
    args.blocks_J               = rows;
    args.blocks_I               = rows;
    args.block_size_k           = 32;
    args.sB                     = k;
    args.native_blocks_per_row  = blocks_per_row;
    args.native_block_count     = block_count;
    args.native_weight_bytes    = total_bytes;
    switch (weight->type) {
    case GGML_TYPE_Q4_0:
        args.q4_h0_blocks = static_cast<const block_q4_0 *>(weight->data);
        break;
    default:
        return false;
    }
    return args.has_native_matched_width_contract();
}

bool gemmini_q4_0_q8_0_layout_contract(const ggml_tensor * weight) {
    if (weight == nullptr || (weight->type != GGML_TYPE_Q4_0 && weight->type != GGML_TYPE_Q8_0) ||
        weight->data == nullptr || weight->ne[0] <= 0 ||
        weight->ne[0] % ggml_blck_size(weight->type) != 0 || weight->ne[1] <= 0 ||
        weight->ne[2] != 1 || weight->ne[3] != 1 || weight->view_src != nullptr ||
        weight->view_offs != 0) {
        return false;
    }

    const size_t block_bytes = ggml_type_size(weight->type);
    const size_t block_alignment =
        weight->type == GGML_TYPE_Q4_0 ? alignof(block_q4_0) : alignof(block_q8_0);
    const size_t blocks_per_row = static_cast<size_t>(weight->ne[0]) / ggml_blck_size(weight->type);
    const size_t rows           = static_cast<size_t>(weight->ne[1]);
    size_t       row_bytes      = 0;
    size_t       storage_bytes  = 0;
    return gemmini_checked_mul(blocks_per_row, block_bytes, row_bytes) &&
           gemmini_checked_mul(row_bytes, rows, storage_bytes) && weight->nb[0] == block_bytes &&
           weight->nb[1] == row_bytes && weight->nb[2] == storage_bytes &&
           weight->nb[3] == storage_bytes && ggml_nbytes(weight) == storage_bytes &&
           reinterpret_cast<uintptr_t>(weight->data) % block_alignment == 0;
}

// Q4_0/Q8_0 never convert to H1. BLOCK activation runs int x int (block x
// block, then dequantize) on the CPU route at the independent operand widths;
// every other mode computes FP32 from the dequantized weight.
bool gemmini_q4_0_q8_0_supported(const ggml_tensor * weight) {
    if (weight == nullptr || (weight->type != GGML_TYPE_Q4_0 && weight->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    if constexpr (ggml::npu::config::CURRENT_COMPUTE_TYPE ==
                      ggml::npu::config::ComputeType::INT &&
                  ggml::npu::config::CURRENT_ACTIVATION_QUANT ==
                      ggml::npu::config::ActivationQuantAlgo::BLOCK) {
        const std::uint8_t bits = gemmini_product_weight_bits(weight->type);
        if (OPTION != CPU || bits != GGML_GEMMINI_WEIGHT_BITS) {
            return false;
        }
        // H0 block scales do not factor into integers: residuals need CPU-direct.
        const auto options = ggml::npu::resolve_matmul_options();
        return options.ok() &&
               (GGML_GEMMINI_ENABLE_RMD == 0 ||
                options.options.rmd_backend == ggml::npu::RmdBackend::cpu_direct);
    }
    return true;
}

struct ggml_tensor * gemmini_i8_scale_tensor(const struct ggml_tensor * weight) {
    if (weight == nullptr || weight->type != GGML_TYPE_I8)
        return nullptr;

    return weight->src[GGML_MAX_SRC - 1];
}

bool gemmini_i8_scale_tensor_is_valid(const struct ggml_tensor * scale) {
    return scale != nullptr && scale->type == GGML_TYPE_F32 && ggml_nelements(scale) == 1;
}

const float * gemmini_i8_weight_scale_data(const struct ggml_tensor * weight) {
    const struct ggml_tensor * scale = gemmini_i8_scale_tensor(weight);
    if (!gemmini_i8_scale_tensor_is_valid(scale) || scale->data == nullptr)
        return nullptr;

    return static_cast<const float *>(scale->data);
}

bool gemmini_i8_weight_layout_is_supported(const struct ggml_tensor * weight, bool transpose_b) {
    return transpose_b && weight != nullptr && weight->type == GGML_TYPE_I8 && weight->ne[0] > 0 &&
           weight->nb[0] == sizeof(int8_t) && weight->nb[1] == static_cast<size_t>(weight->ne[0]);
}

const float * gemmini_i8_supported_scale_data(const struct ggml_tensor * weight, bool transpose_b) {
    if (!gemmini_i8_weight_layout_is_supported(weight, transpose_b))
        return nullptr;

    return gemmini_i8_weight_scale_data(weight);
}

} // namespace



void ggml_backend_gemmini_mul_mat(ggml_backend_gemmini_context * ctx,
                                  struct ggml_tensor *           dst) // FP32 output (I×J)
{
    if (dst == nullptr || dst->src[0] == nullptr || dst->src[1] == nullptr) {
        GGML_ABORT("Gemmini mul_mat received null tensor pointers");
    }
    if (ggml_is_empty(dst)) {
        return;
    }
    if (!ggml_is_contiguous(dst->src[0]) || !ggml_is_contiguous(dst->src[1])) {
        GGML_ABORT("Gemmini MUL_MAT shared-weight contract failed");
    }
    ggml::npu::log::setup_default_outputs();
#if LOG_CYCLE
    const auto rmd_telemetry_invocation_start = ggml::npu::read_matmul_cpu_sample();
#endif
    const auto *        src0 = dst->src[0]; // src0: weight (J x K), row-major, 전치 상태
    const auto *        src1 = dst->src[1]; // src1: activation (I x K) -> 전치 없음 (A)
    ggml_gemmini_args_t args;
    args.folding_anchor = GGML_GEMMINI_EXSIA_STRIPE_ANCHOR;
    args.model_arch = ctx->model_arch.c_str();
    args.matmul_layer =
        src0->name;
#if GGML_GEMMINI_ACT_QUANT_METRICS || GGML_GEMMINI_RESIDUAL_METRICS || GGML_GEMMINI_SCALE_METRICS
#endif
    const char * layer = args.matmul_layer.c_str();
    ggml::npu::log::debug(layer, "ggml_backend_gemmini_mul_mat called");

    gemmini_cpu_sample start{}, end{};
#if LOG_CYCLE
    static std::atomic<uint64_t> next_matmul_invocation_id{0};
    const uint64_t               matmul_invocation_id = next_matmul_invocation_id.fetch_add(1);
#else
    constexpr uint64_t matmul_invocation_id = 0;
#endif

    /* _______________________ 2. Gemmini용 dimension _____________________ */
    size_t I = 0;
    size_t J = 0;
    size_t K = 0;
    if (!gemmini_dim_to_size(ggml_nrows(src1), I) || !gemmini_dim_to_size(src0->ne[1], J) ||
        !gemmini_dim_to_size(src1->ne[0], K)) {
        ggml::npu::log::debug(layer,
                                  "invalid dimensions: src1(nrows=%lld, ne0=%lld) src0(ne1=%lld)",
                                  (long long)ggml_nrows(src1),
                                  (long long)src1->ne[0],
                                  (long long)src0->ne[1]);
        GGML_ABORT("Gemmini mul_mat received invalid dimensions");
    }

    size_t ik_count = 0;
    size_t jk_count = 0;
    size_t ij_count = 0;
    if (!gemmini_checked_mul(I, K, ik_count) || !gemmini_checked_mul(J, K, jk_count) ||
        !gemmini_checked_mul(I, J, ij_count)) {
        ggml::npu::log::debug(layer, "dimension overflow: I=%zu J=%zu K=%zu", I, J, K);
        GGML_ABORT("Gemmini mul_mat size overflow");
    }

#if LOG_DUMP
    ggml::gemmini::log::dump(ggml::npu::log::file("log/tensor_data/act.jsonl"), layer, src1);
#endif

    ggml::npu::log::debug(layer,
                              "I=%zu, J=%zu, K=%zu, src1_ne=(%lld,%lld,%lld,%lld), "
                              "dst_ne=(%lld,%lld,%lld,%lld), src1_nrows=%lld",
                              I,
                              J,
                              K,
                              (long long)src1->ne[0],
                              (long long)src1->ne[1],
                              (long long)src1->ne[2],
                              (long long)src1->ne[3],
                              (long long)dst->ne[0],
                              (long long)dst->ne[1],
                              (long long)dst->ne[2],
                              (long long)dst->ne[3],
                              (long long)ggml_nrows(src1));

    if constexpr (ggml::npu::config::CURRENT_COMPUTE_TYPE ==
                      ggml::npu::config::ComputeType::FLOAT &&
                  !ggml::npu::config::DEQUANT_FP_TEST) {
        if (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) {
            std::vector<float> src0_f32;
            const float *      src0_f = (const float *)src0->data;
            if (src0->type == GGML_TYPE_F16) {
                src0_f32.resize(jk_count);
                const ggml_fp16_t * src0_f16 = (const ggml_fp16_t *)src0->data;
                for (size_t j = 0; j < J; j++) {
                    for (size_t k = 0; k < K; k++)
                        src0_f32[j * K + k] = ggml_fp16_to_fp32(src0_f16[j * K + k]);
                }
                src0_f = src0_f32.data();
            }
            gemmini_matmul_fp_facade(
                I, J, K, (const float *)src1->data, src0_f, (float *)dst->data, args.matmul_layer);
            return;
        } else if (src0->type == GGML_TYPE_Q8_0) {
            std::vector<float> src0_f32(jk_count);
            dequantize_row_q8_0((const block_q8_0 *)src0->data, src0_f32.data(), jk_count);
            gemmini_matmul_fp_facade(I,
                                     J,
                                     K,
                                     (const float *)src1->data,
                                     src0_f32.data(),
                                     (float *)dst->data,
                                     args.matmul_layer);
            return;
        } else if (gemmini_is_extended_dequant_weight_type(src0->type)) {
            std::vector<float> src0_f32(jk_count);
            ggml_get_type_traits(src0->type)->to_float(src0->data, src0_f32.data(), jk_count);
            gemmini_matmul_fp_facade(I,
                                     J,
                                     K,
                                     (const float *)src1->data,
                                     src0_f32.data(),
                                     (float *)dst->data,
                                     args.matmul_layer);
            return;
        } else {
            ggml::npu::log::debug(
                layer, "FLOAT path unsupported weight type=%d", (int)src0->type);
            GGML_ABORT("FLOAT compute type: unsupported weight type");
        }
    }

    // Q4_0/Q8_0 outside BLOCK activation: no activation quantization, FP32 from
    // the GGUF-dequantized weight (any build width).
    if constexpr (ggml::npu::config::CURRENT_COMPUTE_TYPE ==
                      ggml::npu::config::ComputeType::INT &&
                  ggml::npu::config::CURRENT_ACTIVATION_QUANT !=
                      ggml::npu::config::ActivationQuantAlgo::BLOCK) {
        if (src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q8_0) {
            static thread_local std::vector<float> src0_f32;
            src0_f32.resize(jk_count);
            ggml_get_type_traits(src0->type)->to_float(src0->data, src0_f32.data(), jk_count);
            gemmini_matmul_fp_facade(I,
                                     J,
                                     K,
                                     static_cast<const float *>(src1->data),
                                     src0_f32.data(),
                                     static_cast<float *>(dst->data),
                                     args.matmul_layer);
            return;
        }
    }

    ggml::gemmini::StageSpan prepare_inputs("npu.prepare");
    const std::uint8_t product_weight_bits = gemmini_product_weight_bits(src0->type);
    if (product_weight_bits != GGML_GEMMINI_WEIGHT_BITS) {
        ggml::npu::log::debug(layer,
                                  "[matmul.route] status=unsupported_route activation_bits=%d "
                                  "weight_bits=%u artifact_weight_bits=%d",
                                  GGML_GEMMINI_ACTIVATION_BITS,
                                  static_cast<unsigned>(product_weight_bits),
                                  GGML_GEMMINI_WEIGHT_BITS);
        GGML_ABORT("Gemmini weight artifact does not match the configured weight width");
    }

    std::unique_ptr<ggml::gemmini::MatmulStripeCollector> pipeline_collector;
    std::unique_ptr<ggml::gemmini::MatmulExecution>       pipeline_execution;
    const auto matmul_resolution = ggml::npu::resolve_matmul_options();
    if (!matmul_resolution.ok()) {
        ggml::npu::log::debug(layer,
                                  "[matmul.invocation] status=invalid_invocation error=%d",
                                  static_cast<int>(matmul_resolution.error));
        GGML_ABORT("Gemmini invalid matmul options");
    }
    auto matmul_options      = matmul_resolution.options;
    matmul_options.profiling = CYCLE_DETAIL != 0;
#if !defined(__riscv)
    if (matmul_options.rmd_backend == ggml::npu::RmdBackend::npu_compact) {
        ggml::npu::log::debug(layer, "[matmul.rmd] status=unsupported_backend backend=WS");
        GGML_ABORT("Gemmini unsupported_backend: RMD WS is unavailable on this host");
    }
#endif
    const bool pipeline_requested =
        matmul_options.mode == ggml::npu::MatmulInvocationMode::stripe_pipeline;
    const bool full_requested = matmul_options.mode == ggml::npu::MatmulInvocationMode::full;
    constexpr bool exsia_pipeline_supported = ggml::npu::config::CURRENT_ACTIVATION_QUANT ==
                                              ggml::npu::config::ActivationQuantAlgo::EXSIA;
    const bool     pipeline_enabled =
        pipeline_requested && exsia_pipeline_supported && I > 1;
    const bool decode_full_dispatch =
        pipeline_requested && exsia_pipeline_supported && I <= 1;
    const bool facade_full_dispatch =
        (full_requested || decode_full_dispatch);
#if GGML_GEMMINI_ACT_QUANT_METRICS || GGML_GEMMINI_RESIDUAL_METRICS || GGML_GEMMINI_SCALE_METRICS
#endif
    const size_t pipeline_job_capacity = matmul_options.job_capacity;
    if (pipeline_requested && !exsia_pipeline_supported) {
        ggml::npu::log::debug(layer,
                                  "[matmul.pipeline] status=unsupported_invocation dispatch=fatal "
                                  "reason=%s",
                                  "stripe-pipeline requires EXSIA activation");
        GGML_ABORT("Gemmini unsupported_invocation: stripe-pipeline requires "
                   "EXSIA activation");
    }
    if (decode_full_dispatch) {
        ggml::npu::log::debug(
            layer, "[matmul.pipeline] dispatch=full reason=single-row decode I=%zu", I);
    }
    // set args
    start            = gemmini_cpu_timing_read();
    args.transpose_B = (TRANSPOSE_B != 0);
    ggml::npu::log::debug(layer, "model_arch=%s\n", args.model_arch ? args.model_arch : "");
    args.full_C = FULL_C;
    args.low_D  = LOW_D;

    args.I                 = I;
    args.J                 = J;
    args.K                 = K;
    args.tiled_matmul_type = OPTION;
    args.residual_route    = matmul_options.rmd_backend == ggml::npu::RmdBackend::cpu_direct
                                 ? ggml::npu::residual::ResidualRoute::cpu_direct
                                 : ggml::npu::residual::ResidualRoute::ws_packet;

    /* _____ 3. Gemmini용 stride _____ */
    args.sA = K;
    args.sC = J;

    end = gemmini_cpu_timing_read();
    log_outer_cpu_interval(args, matmul_invocation_id, "gemmini.prepare_args", start, end);

    // set tile size
    start = gemmini_cpu_timing_read();
    ggml::gemmini::gemmini_set_tile_ws(&args);
    const auto gemmini_geometry = ggml::npu::make_npu_geometry(
        {{args.I, args.J, args.K}, {args.tile_I, args.tile_J, args.tile_K}, DIM});
    if (!gemmini_geometry.ok()) {
        GGML_ABORT("Gemmini geometry is invalid");
    }
    args.activation_rows_per_stripe = gemmini_geometry.geometry.stripe_rows;
    end                             = gemmini_cpu_timing_read();
    log_outer_cpu_interval(args, matmul_invocation_id, "gemmini.select_tile", start, end);

    start = gemmini_cpu_timing_read();
    if (!args.A.allocate(args.I, args.K, GGML_GEMMINI_ACTIVATION_BITS)) {
        ggml::npu::log::debug(args.matmul_layer.c_str(),
                                  "failed to allocate activation buffer (I=%zu, K=%zu, bits=%d)",
                                  args.I,
                                  args.K,
                                  GGML_GEMMINI_ACTIVATION_BITS);
        GGML_ABORT("Gemmini failed to allocate activation buffer");
    }
    if (pipeline_enabled) {
        pipeline_collector =
            std::make_unique<ggml::gemmini::MatmulStripeCollector>(pipeline_job_capacity);
        args.exsia_stripe_ready_sink = pipeline_collector->sink();
    }
    end = gemmini_cpu_timing_read();
    log_outer_cpu_interval(
        args, matmul_invocation_id, "gemmini.activation_buffer_preparation", start, end);
    ggml::npu::log::debug(args.matmul_layer.c_str(),
                              "[%s] final cfg model_arch=%s",
                              GGML_GEMMINI_ACTIVATION_QUANT_NAME,
                              args.model_arch ? args.model_arch : "");

    bool       quantize_ok           = false;
    const bool deferred_quantization = pipeline_enabled;
    const auto log_configuration     = [&]() noexcept {
#if LOG_CYCLE
        using namespace ggml::gemmini;
        try {
            const auto   route              = ggml::gemmini::detail::normalize_route(args);
            const char * dense_backend      = ggml::gemmini::detail::backend_route_name(route.backend);
            const char * packet_backend     = "gemmini_ws";
            using WeightFormat              = ggml_gemmini_args_t::weight_format_t;
            const bool native_q8_cpu_helper = false;
            if (args.tiled_matmul_type == WS && native_q8_cpu_helper)
                dense_backend = "cpu";
            const bool dense_cpu        = std::strcmp(dense_backend, "cpu") == 0;
            const bool host_block_scale = native_q8_cpu_helper || product_weight_bits != 8;
            const bool residual_enabled =
                GGML_GEMMINI_ENABLE_RMD != 0 && exsia_pipeline_supported && true;
            const bool residual_direct  = matmul_options.rmd_backend == RmdBackend::cpu_direct;
            const char * residual_backend = !residual_enabled ? "disabled"
                                            : residual_direct ? "cpu_direct"
                                                              : packet_backend;
            const auto   run_id           = matmul_cpu_run_id(args);
            std::string  json             = "{\"schema\":\"gemmini.cycle\",\"version\":2,"
                                            "\"record_type\":\"MATMUL_CONFIGURATION\",\"op\":\"gemmini."
                                            "configuration\",\"layer\":";
            json += nlohmann::json(layer).dump();
            json += ",\"execution_id\":" + nlohmann::json(cycle::host_execution_id()).dump();
            json += ",\"matmul_invocation_id\":" + std::to_string(matmul_invocation_id) +
                    ",\"run_id\":" + (run_id ? std::to_string(*run_id) : "null") +
                    ",\"configured_dense_backend\":\"" + ggml::gemmini::detail::backend_route_name(route.backend) +
                    "\",\"dense_scu_mode\":" + (dense_cpu ? "\"not_executed_cpu\"" : "null") +
                    ",\"dense_scale_mode\":" +
                    (dense_cpu
                         ? (host_block_scale ? "\"host_fp64_block_scale\"" : "\"host_final_scale\"")
                         : "null") +
                    ",\"dense_scale_mode_source\":\"" +
                    (dense_cpu ? "host_route" : "device_telemetry") + '"' +
                    ",\"dense_backend\":\"" + dense_backend + "\",\"residual_backend\":\"" +
                    residual_backend + "\",\"residual_route\":\"" +
                    (!residual_enabled ? "disabled"
                     : residual_direct ? "cpu_direct"
                                       : "ws_packet") +
                    "\",\"dense_cpu_matmul_emulation\":" + (dense_cpu ? "true" : "false") +
                    ",\"dense_activation_bits\":" + std::to_string(GGML_GEMMINI_ACTIVATION_BITS) +
                    ",\"dense_weight_bits\":" + std::to_string(product_weight_bits) +
                    ",\"residual_activation_bits\":" +
                    (!residual_enabled
                         ? "null"
                         : std::to_string(residual_direct ? 32 : GGML_GEMMINI_ACTIVATION_BITS)) +
                    ",\"residual_weight_bits\":" +
                    (!residual_enabled ? "null" : std::to_string(product_weight_bits)) +
                    ",\"I\":" + std::to_string(I) + ",\"J\":" + std::to_string(J) +
                    ",\"K\":" + std::to_string(K) + ",\"array_dim\":" + std::to_string(DIM) +
                    ",\"stripe_rows\":" + std::to_string(args.activation_rows_per_stripe) +
                    ",\"tile_I\":" + std::to_string(args.tile_I) +
                    ",\"tile_J\":" + std::to_string(args.tile_J) +
                    ",\"tile_K\":" + std::to_string(args.tile_K) +
                    ",\"tile_K_elements\":" + std::to_string(args.tile_K * DIM) +
                    ",\"weight_block_K\":" + std::to_string(args.block_size_k) +
                    ",\"activation_block_K\":" +
                    ((exsia_pipeline_supported) ? "32" : "null") +
                    ",\"source_weight_type\":\"" + ggml_type_name(src0->type) +
                    "\",\"resolved_weight_format\":" +
                    std::to_string(static_cast<int>(args.weight_format)) +
                    ",\"activation_quantization\":\"" +
                    std::string(GGML_GEMMINI_ACTIVATION_QUANT_NAME) +
                    "\",\"pipeline_requested\":" +
                    (pipeline_requested ? "true" : "false") + ",\"pipeline_enabled\":" +
                    ((pipeline_enabled)
                         ? "true"
                         : "false") +
                    ",\"requested_job_capacity\":" + std::to_string(pipeline_job_capacity) +
                    ",\"weight_preparation\":\"loaded_artifact\",\"openmp_max_threads\":" +
#if defined(GGML_GEMMINI_HAS_OPENMP)
                    std::to_string(omp_get_max_threads());
#else
                    "null";
#endif
            const auto origin = gemmini_trace_capture();
            json += trace::metadata_suffix(
                        trace::origin_fields({{"record_type", "MATMUL_CONFIGURATION"}},
                                             origin,
                                             gemmini_trace_reserve_ids(1))) +
                    '}';
            ggml::npu::log::cycle.write_decorated(json);
        } catch (...) {
            ggml::npu::log::cycle.report_failure("Gemmini matmul configuration");
        }
#endif
    };
    const auto quantize_activation = [&]() {
        const auto quantize_start = gemmini_cpu_timing_read();
        const auto preparation    = ctx->preparation_cache.prepare(dst, args, [] {
            return false;
        });
        const bool result         = preparation.ok;
        const auto quantize_end   = gemmini_cpu_timing_read();
        // This caller envelope can contain queue waits and nested worker work.
        // Its wall span is not CPU work time; actual overlap uses the endpoints.
        log_outer_cpu_interval(args,
                               matmul_invocation_id,
                               preparation.reused ? "gemmini.reuse_activation" : "gemmini.quantize_activation",
                               quantize_start,
                               quantize_end,
                               false,
                               result);
        if (deferred_quantization)
            log_configuration();
        return result;
    };
    prepare_inputs.end();
    if (!deferred_quantization) {
        DIO_SPAN("quant.activation");
        quantize_ok = quantize_activation();
    }
#if GGML_GEMMINI_COMPUTE_TYPE == 0 && GGML_GEMMINI_ACTIVATION_BITS == 8
    static_assert(sizeof(elem_t) == 1, "Q8_0 path assumes elem_t is int8 (1 byte).");
#endif

    if (!deferred_quantization && !quantize_ok) {
        if (pipeline_collector && !pipeline_collector->status()) {
            ggml::npu::log::debug(layer,
                                      "[matmul.pipeline] capture status=%d message=%s",
                                      static_cast<int>(pipeline_collector->status().code),
                                      pipeline_collector->status().message);
        }
        ggml::npu::log::debug(layer, "activation quantize failed");
        GGML_ABORT("Gemmini activation quantization failed");
    }

    const auto run_dequant_fp_test = [&]() -> bool {
        if constexpr (ggml::npu::config::CURRENT_COMPUTE_TYPE ==
                          ggml::npu::config::ComputeType::FLOAT &&
                      ggml::npu::config::DEQUANT_FP_TEST) {
            std::vector<float> activation_f32(ik_count);
            const bool         dequant_ok = ggml::npu::quants::dequantize_activation(
                activation_f32.data(), K, 1, I, K, args);
            if (!dequant_ok) {
                ggml::npu::log::debug(layer, "DEQUANT_FP_TEST activation dequantize failed");
            }
            GGML_ASSERT(dequant_ok && "DEQUANT_FP_TEST: activation dequantization failed");
            if (!dequant_ok)
                return true;

            std::vector<float> src0_f32;
            const float *      src0_f = reinterpret_cast<const float *>(src0->data);
            if (src0->type == GGML_TYPE_F16) {
                src0_f32.resize(jk_count);
                const ggml_fp16_t * src0_f16 = reinterpret_cast<const ggml_fp16_t *>(src0->data);
                for (size_t j = 0; j < J; j++) {
                    for (size_t k = 0; k < K; k++)
                        src0_f32[j * K + k] = ggml_fp16_to_fp32(src0_f16[j * K + k]);
                }
                src0_f = src0_f32.data();
            } else if (src0->type == GGML_TYPE_Q8_0) {
                src0_f32.resize(jk_count);
                dequantize_row_q8_0(
                    reinterpret_cast<const block_q8_0 *>(src0->data), src0_f32.data(), jk_count);
                src0_f = src0_f32.data();
            } else if (gemmini_is_extended_dequant_weight_type(src0->type)) {
                src0_f32.resize(jk_count);
                ggml_get_type_traits(src0->type)->to_float(src0->data, src0_f32.data(), jk_count);
                src0_f = src0_f32.data();
            } else if (src0->type == GGML_TYPE_I8) {
                const float * scale = gemmini_i8_supported_scale_data(src0, args.transpose_B);
                if (scale == nullptr) {
                    GGML_ABORT("DEQUANT_FP_TEST compute type: dense I8 weight is missing a loaded "
                               "F32 scalar scale sidecar or has unsupported layout");
                }

                src0_f32.resize(jk_count);
                const int8_t * src0_i8 = reinterpret_cast<const int8_t *>(src0->data);
                for (size_t idx = 0; idx < jk_count; ++idx) {
                    src0_f32[idx] = static_cast<float>(src0_i8[idx]) * *scale;
                }
                src0_f = src0_f32.data();
            } else if (src0->type != GGML_TYPE_F32) {
                ggml::npu::log::debug(
                    layer, "DEQUANT_FP_TEST unsupported weight type=%d", (int)src0->type);
                GGML_ABORT("DEQUANT_FP_TEST compute type: unsupported weight type");
            }

            gemmini_matmul_fp_facade(I,
                                     J,
                                     K,
                                     activation_f32.data(),
                                     src0_f,
                                     static_cast<float *>(dst->data),
                                     args.matmul_layer);
            return true;
        }
        return false;
    };
    if (!deferred_quantization && run_dequant_fp_test())
        return;

    ggml::gemmini::StageSpan prepare_weights("npu.prepare.weights");
    const auto weight_prepare_start = gemmini_cpu_timing_read();
    start                           = weight_prepare_start;
    const int64_t dim_k             = src0->ne[0];
    const int64_t dim_j             = src0->ne[1] ? src0->ne[1] : 1;
    const int64_t dim_z             = src0->ne[2] ? src0->ne[2] : 1;
    const int64_t dim_w             = src0->ne[3] ? src0->ne[3] : 1;

    // Overflow guard for logical_rows and subsequent allocations.
    const __int128 logical_rows_128 =
        static_cast<__int128>(dim_j) * static_cast<__int128>(dim_z) * static_cast<__int128>(dim_w);
    if (logical_rows_128 <= 0 ||
        logical_rows_128 > static_cast<__int128>(std::numeric_limits<size_t>::max())) {
        ggml::npu::log::debug(layer,
                                  "logical_rows overflow: logical_rows_128=%lld dim_k=%lld "
                                  "dim_j=%lld dim_z=%lld dim_w=%lld",
                                  (long long)logical_rows_128,
                                  (long long)dim_k,
                                  (long long)dim_j,
                                  (long long)dim_z,
                                  (long long)dim_w);
        GGML_ABORT("Gemmini logical_rows overflow");
    }
    const size_t logical_rows = static_cast<size_t>(logical_rows_128);

    // Weight matrix layout follows TRANSPOSE_B:
    // - true:  JxK row-major (stride = K)
    // - false: KxJ row-major (stride = J_flat)
    args.sB = args.transpose_B ? static_cast<size_t>(dim_k) : logical_rows;

    if (src0->type == GGML_TYPE_I8) {
        const float * scale = gemmini_i8_supported_scale_data(src0, args.transpose_B);
        if (scale == nullptr) {
            ggml::npu::log::debug(
                layer,
                "[weight] I8 scale tensor missing or unsupported for transpose_b=%d",
                args.transpose_B ? 1 : 0);
            GGML_ABORT("Gemmini dense I8 weight is missing a loaded F32 scalar scale sidecar or "
                       "has unsupported layout");
        }

        args.B                      = static_cast<elem_t *>(src0->data);
        args.B_blocks               = nullptr;
        args.B_scales               = nullptr;
        args.weight_i8_scale_active = true;
        args.weight_scale           = *scale;
        args.c_b                    = nullptr;
        args.s_rf                   = nullptr;
        args.R                      = nullptr;
        args.blocks_per_row         = 0;
        args.blocks_K               = 0;
        args.blocks_J               = logical_rows;
        args.blocks_I               = logical_rows;
        args.block_size_k           = 1;
        args.sB                     = static_cast<size_t>(dim_k);
        args.stripe_J               = 0;
        args.s_rf_stripe            = nullptr;
        args.R_stripe               = nullptr;

        end = gemmini_cpu_timing_read();
        log_outer_cpu_interval(
            args, matmul_invocation_id, "gemmini.prepare_dense_i8_weight", start, end);
    } else {
        if (src0->type == GGML_TYPE_Q4_0) {
            if (!gemmini_set_native_matched_weight_args(src0, args)) {
                GGML_ABORT("Gemmini native matched-width weight contract failed");
            }
        } else if (src0->type == GGML_TYPE_Q8_0) {
            // H0: GGUF Q8_0 blocks as stored; fp16 d is the floating block scale.
            args.weight_format          = ggml_gemmini_args_t::weight_format_t::q8_h0;
            args.B                      = nullptr;
            args.B_blocks               = static_cast<const block_q8_0 *>(src0->data);
            args.B_scales               = nullptr;
            args.weight_i8_scale_active = false;
            args.weight_scale           = 1.0f;
            args.c_b                    = nullptr;
            args.s_rf                   = nullptr;
            args.R                      = nullptr;
            args.blocks_per_row         = static_cast<size_t>(dim_k) / QK8_0;
            args.blocks_K               = args.blocks_per_row;
            args.blocks_J               = logical_rows;
            args.blocks_I               = logical_rows;
            args.block_size_k           = QK8_0;
            args.sB                     = static_cast<size_t>(dim_k);
            args.stripe_J               = 0;
            args.s_rf_stripe            = nullptr;
            args.R_stripe               = nullptr;
            args.native_weight_bytes    = ggml_nbytes(src0);
            if (!args.has_q8_h0_contract()) {
                GGML_ABORT("Gemmini Q8_0 H0 contract failed");
            }
            ggml::npu::log::debug(layer,
                                      "[Q8_0 direct] blocks=%p blocks_per_row=%zu logical_rows=%zu",
                                      (const void *)args.B_blocks,
                                      args.blocks_per_row,
                                      logical_rows);
        } else {
            ggml::npu::log::debug(
                layer, "int compute unsupported weight type=%d", (int)src0->type);
            GGML_ABORT("Gemmini int mul_mat received unsupported weight type");
        }
    }

    end = gemmini_cpu_timing_read();
    log_outer_cpu_interval(
        args, matmul_invocation_id, "gemmini.prepare_weight", weight_prepare_start, end);
    prepare_weights.end();

    ggml::gemmini::StageSpan prepare_output("npu.prepare");
    start = gemmini_cpu_timing_read();
    /* ______________________________ 4. bias 텐서 처리 _________________________________ */
    std::vector<int32_t> zero_bias(J, 0);

    const int32_t * bias_data = zero_bias.data();
    const size_t    sD        = 0;

    args.sD             = sD;
    args.D              = bias_data;
    args.repeating_bias = true;

    // output 버퍼
    [[maybe_unused]] static thread_local std::vector<int8_t> c_i8;
    c_i8.resize(ij_count);

    args.C                = c_i8.data();
    args.f_out            = static_cast<float *>(dst->data);
    args.col_stride_f_out = dst->nb[0] / sizeof(float);
    args.stride_f_out     = dst->nb[1] / sizeof(float);
    end                   = gemmini_cpu_timing_read();
    // This preparation ends before any quantization, submission or execution.
    log_outer_cpu_interval(args, matmul_invocation_id, "gemmini.output_preparation", start, end);
    if (!deferred_quantization)
        log_configuration();
    prepare_output.end();


    if (pipeline_enabled) {
        DIO_SPAN("npu.stripe");
        const auto pipeline_route = ggml::gemmini::detail::normalize_route(args);
        ggml::npu::log::debug(layer,
                                  "[matmul.pipeline] schedule=%s",
                                  pipeline_route.backend == ggml::gemmini::detail::BackendRoute::cpu
                                      ? "matmul-then-rmd"
                                      : "matmul-rmd-overlap");
        ggml::npu::log::debug(layer, "[matmul.pipeline] job_slots=%zu", pipeline_job_capacity);
        pipeline_execution = std::make_unique<ggml::gemmini::MatmulExecution>(
            ggml::gemmini::prepare_execution(&args, matmul_options));
        if (!pipeline_execution->status() || !pipeline_collector->start(*pipeline_execution)) {
            ggml::npu::log::debug(layer, "[matmul.pipeline] staged worker start failed");
            return;
        }
    }

    if (pipeline_enabled) {
        {
            DIO_SPAN("quant.activation");
            quantize_ok = quantize_activation();
        }
        if (!quantize_ok) {
            const auto pipeline_status = pipeline_collector->finish();
            ggml::npu::log::debug(
                layer,
                "[matmul.pipeline] quantization failure collector_status=%d message=%s",
                static_cast<int>(pipeline_status.code),
                pipeline_status.message);
            ggml::npu::log::debug(layer, "activation quantize failed");
            GGML_ABORT("Gemmini activation quantization failed");
        }
    }


    // ggml::npu::log::debug("[Gemmini debug] layer=%s A=%p B=%p C=%p D=%p I=%zu J=%zu K=%zu
    // sA=%zu sB=%zu sC=%zu stride_f_out(row)=%zu stride_f_out(col)=%zu nb1=%zu nb0=%zu",
    //                  layer, args.A, args.B, args.C, args.D,
    //                  args.I, args.J, args.K, args.sA, args.sB, args.sC,
    //                  args.stride_f_out, args.col_stride_f_out, dst->nb[1], dst->nb[0]);

    // ggml::npu::log::debug("[Gemmini addr] layer=%s f_out=%p stride_f_out=%zu
    // col_stride_f_out=%zu",
    //                  layer, (void *)args.f_out, args.stride_f_out, args.col_stride_f_out);

    if (facade_full_dispatch) {
        ggml::gemmini::MatMul facade(args);
        const auto            facade_result = facade.run_full();
        if (facade_result.status != ggml::gemmini::MatMulStatus::success) {
            GGML_ABORT("Gemmini full facade execution failed: status=%d", static_cast<int>(facade_result.status));
        }
    }

    if (pipeline_enabled) {
        DIO_SPAN("npu.stripe");
        const auto pipeline_status = pipeline_collector->finish();
        ggml::npu::log::debug(layer,
                                  "[matmul.pipeline] mode=live-staged status=%d message=%s",
                                  static_cast<int>(pipeline_status.code),
                                  pipeline_status.message);
        if (!pipeline_status) {
            return;
        }
        const auto execution_status = ggml::gemmini::finish_execution(*pipeline_execution);
        if (!execution_status) {
            ggml::npu::log::debug(layer,
                                      "[matmul.pipeline] execution status=%d message=%s",
                                      static_cast<int>(execution_status.code),
                                      execution_status.message);
            return;
        }
        if (run_dequant_fp_test())
            return;
        const auto         route         = ggml::gemmini::detail::normalize_route(args);
        const auto         capabilities  = ggml::gemmini::detail::route_capabilities(args);
        const char * const backend_route = ggml::gemmini::detail::backend_route_name(route.backend);
        ggml::npu::log::debug(layer,
                                  "[matmul.route] invocation=stripe-pipeline full_or_slice=slice "
                                  "activation_route=%s weight_route=%s backend_route=%s "
                                  "supports_live_pipeline=%d deprecated=%d",
                                  ggml::gemmini::detail::activation_route_name(route.activation),
                                  ggml::gemmini::detail::weight_route_name(route.weight),
                                  backend_route,
                                  capabilities.live_stripe_producer ? 1 : 0,
                                  capabilities.deprecated ? 1 : 0);
        const auto telemetry_profiles = pipeline_collector->profiles();
#if LOG_CYCLE
        for (const auto & profile : telemetry_profiles) {
            ggml::npu::emit_cycle_telemetry(
                ggml::npu::detail::pipeline_stripe_telemetry(layer, profile));
        }
        const auto   rmd_telemetry_invocation_end = ggml::npu::read_matmul_cpu_sample();
        const char * bundle_id                    = std::getenv("GGML_GEMMINI_RUNTIME_BUNDLE_ID");
        const char * model_id                     = std::getenv("GGML_GEMMINI_MODEL_ID");
        const auto   invocation_total             = ggml::npu::evaluate_matmul_cpu_interval(
            rmd_telemetry_invocation_start, rmd_telemetry_invocation_end);
        const uint64_t telemetry_run_id =
            telemetry_profiles.empty() ? 0 : telemetry_profiles.front().run_id;
        const auto telemetry = ggml::npu::make_rmd_telemetry_record(
            matmul_options.rmd_backend,
            matmul_resolution.rmd_backend_source,
            bundle_id != nullptr ? bundle_id : "unbundled",
            ggml::npu::resolve_rmd_model_id(model_id, ctx->model_arch),
            layer,
            telemetry_run_id,
            invocation_total,
            telemetry_profiles);
        ggml::npu::emit_cycle_telemetry(telemetry);
#endif
    }
}
