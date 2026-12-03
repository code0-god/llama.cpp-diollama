ggml_add_backend_library(ggml-gemmini
    ggml-gemmini.cpp matmul/tiling.cpp
    api/encode.c api/gemmini.c api/validate.c api/counter.c api/transport/rocc.c)
target_compile_features(ggml-gemmini PRIVATE cxx_std_17)
target_include_directories(ggml-gemmini PRIVATE api/include ${CMAKE_CURRENT_BINARY_DIR})
include(${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/ggml-gemmini-config.cmake)

if(GGML_GEMMINI_PB)
    target_compile_definitions(ggml-gemmini PUBLIC GGML_GEMMINI_PB=1 GGML_GEMMINI_TENSOR_ATTENTION=1)
    target_sources(ggml-gemmini PRIVATE matmul/pb.cpp)
    target_compile_options(ggml-gemmini PRIVATE -fno-fast-math -ffp-contract=off)
    return()
endif()
if(GGML_GEMMINI_FP32)
    target_compile_definitions(ggml-gemmini PUBLIC GGML_GEMMINI_FP32=1 GGML_GEMMINI_TENSOR_ATTENTION=1)
    target_sources(ggml-gemmini PRIVATE matmul/fp32.cpp)
    target_compile_options(ggml-gemmini PRIVATE -fno-fast-math -ffp-contract=off)
    return()
endif()

target_sources(ggml-gemmini PRIVATE
    matmul.cpp
    dump/dump_common.cpp
    dump/dump_tensor.cpp
    dump/scale/scale_dump_block.cpp
    dump/scale/scale_dump_dispatch.cpp
    dump/scale/scale_dump_stub.cpp
    matmul/baseline.cpp
    matmul/block-quantized.cpp
    matmul/dense.cpp
    matmul/execution.cpp
    reference/cpu.cpp
    residual/rmd/rmd-executor.cpp
    ../ggml-npu-common/matmul/options.cpp
    ../ggml-npu-common/profiling/src/cycle.cpp
    ../ggml-npu-common/profiling/src/cycle_reader-capi.cpp
    ../ggml-npu-common/profiling/src/debug.cpp
    ../ggml-npu-common/profiling/src/evaluation_metrics.cpp
    ../ggml-npu-common/profiling/src/log-capi.cpp
    ../ggml-npu-common/profiling/src/performance.cpp
    ../ggml-npu-common/profiling/src/semantic.cpp
    ../ggml-npu-common/profiling/src/trace-context.cpp
    ../ggml-npu-common/profiling/telemetry.cpp
    ../ggml-npu-common/quantization/activation/block/block.cpp
    ../ggml-npu-common/quantization/activation/dispatch.cpp
    ../ggml-npu-common/quantization/activation/exsia/exsia-profile.cpp
    ../ggml-npu-common/quantization/activation/exsia/exsia.cpp
    ../ggml-npu-common/quantization/activation/exsia/folding.cpp
    ../ggml-npu-common/quantization/activation/exsia/local.cpp
    ../ggml-npu-common/quantization/activation/preparation-cache.cpp
    ../ggml-npu-common/quantization/activation/quantize.cpp
    ../ggml-npu-common/quantization/activation/stripe/stripe.cpp
    ../ggml-npu-common/quantization/activation/tensor/tensor.cpp
    ../ggml-npu-common/quantization/activation/token/token.cpp
    ../ggml-npu-common/quantization/common/dequant.cpp
    ../ggml-npu-common/quantization/common/fp16_util.cpp
    ../ggml-npu-common/quantization/common/weight_reader.cpp
    ../ggml-npu-common/residual/direct/direct-executor.cpp
    ../ggml-npu-common/residual/rmd/rmd-bitmap-builder.cpp
    ../ggml-npu-common/residual/rmd/rmd-builder.cpp
    ../ggml-npu-common/residual/rmd/rmd-compose.cpp
    ops.cpp
)
target_include_directories(ggml-gemmini PRIVATE ../ggml-npu-common/profiling/include ${CMAKE_SOURCE_DIR}/vendor/nlohmann ${CMAKE_CURRENT_SOURCE_DIR} dump dump/scale residual/rmd)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(ggml-gemmini PRIVATE ../ggml-npu-common/profiling/src/cycle_reader_aarch64.cpp)
endif()

# Original integer kernels use fast math; attention retains finite checks and IEEE rounding.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv")
    target_compile_options(ggml-gemmini PRIVATE -fno-common -ffast-math)
    set_source_files_properties(matmul.cpp PROPERTIES COMPILE_OPTIONS -fno-fast-math)
endif()
