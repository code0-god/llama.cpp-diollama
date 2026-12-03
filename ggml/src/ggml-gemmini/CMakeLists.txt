ggml_add_backend_library(ggml-gemmini
    ggml-gemmini.cpp matmul.cpp matmul/tiling.cpp
    api/encode.c api/gemmini.c api/validate.c api/counter.c api/transport/rocc.c)
target_compile_features(ggml-gemmini PRIVATE cxx_std_17)
target_include_directories(ggml-gemmini PRIVATE api/include ${CMAKE_CURRENT_BINARY_DIR})
include(${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/ggml-gemmini-config.cmake)
