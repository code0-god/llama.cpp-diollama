ggml_add_backend_library(ggml-gemmini
    ggml-gemmini.cpp matmul.cpp matmul/tiling.cpp
    api/encode.c api/gemmini.c api/validate.c api/counter.c api/transport/rocc.c)
target_compile_features(ggml-gemmini PRIVATE cxx_std_17)
target_include_directories(ggml-gemmini PRIVATE api/include ${CMAKE_CURRENT_BINARY_DIR})
include(${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/ggml-gemmini-config.cmake)

if(GGML_GEMMINI_DEDICATED_ISSUER)
    if(NOT (GGML_GEMMINI_ENABLE_OPENMP AND GGML_OPENMP_ENABLED AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
            AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv" AND NOT BUILD_SHARED_LIBS))
        message(FATAL_ERROR "Dedicated issuer requires static RISC-V Linux and shared CPU/Gemmini OpenMP")
    endif()
    target_sources(ggml-gemmini PRIVATE issuer.cpp issuer-main.cpp)
    target_compile_definitions(ggml-gemmini PRIVATE GGML_GEMMINI_DEDICATED_ISSUER)
    target_compile_definitions(ggml-cpu PRIVATE GGML_GEMMINI_DEDICATED_ISSUER)
    target_compile_definitions(ggml-base PRIVATE GGML_GEMMINI_DEDICATED_ISSUER)
    target_link_options(ggml-gemmini INTERFACE "LINKER:--wrap=main")
endif()
