# Cache help strings are Studio labels; groups and advanced flags control display.
option(GGML_GEMMINI_OFFLOAD_ATTENTION "Offload attention to NPU" OFF)
option(GGML_GEMMINI_ENABLE_OPENMP "OpenMP for host kernels" ON)
option(GGML_GEMMINI_DIO_STRUCTURE "SDK structure names" ON)
option(GGML_GEMMINI_DIO "DioLlama SDK instrumentation" OFF)
set(DIOLLAMA_SDK_INCLUDE "${CMAKE_CURRENT_LIST_DIR}/../diollama-sdk/include" CACHE PATH "DioLlama SDK include directory")
set(DIOLLAMA_GROUP_GGML_GEMMINI_OFFLOAD_ATTENTION "Execution")
set(DIOLLAMA_GROUP_GGML_GEMMINI_ENABLE_OPENMP "Execution")
set(DIOLLAMA_GROUP_GGML_GEMMINI_DIO_STRUCTURE "Debug and profiling")
mark_as_advanced(GGML_GEMMINI_DIO_STRUCTURE GGML_GEMMINI_DIO DIOLLAMA_SDK_INCLUDE)

option(GGML_GEMMINI_DEDICATED_ISSUER "Reserve hart 0 for RoCC" ON)
set(DIOLLAMA_GROUP_GGML_GEMMINI_DEDICATED_ISSUER "Execution")
