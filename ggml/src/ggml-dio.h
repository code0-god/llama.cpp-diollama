#pragma once
#include "ggml.h"
#ifdef DIO_INSTRUMENTATION
#include "diollama.h"
#ifdef __cplusplus
extern "C" {
#endif
GGML_API void ggml_dio_enter(const struct ggml_tensor * node);
GGML_API bool ggml_dio_begin(const struct ggml_tensor * node, int index);
GGML_API void ggml_dio_end(const struct ggml_tensor * node);
GGML_API void ggml_dio_reset(void);
GGML_API void ggml_dio_close(void);
#ifdef __cplusplus
}
#endif
#else
#define ggml_dio_enter(node) ((void)0)
#define ggml_dio_begin(node,index) false
#define ggml_dio_end(node) ((void)0)
#define ggml_dio_reset() ((void)0)
#define ggml_dio_close() ((void)0)
#define DIO_SPAN(name)
#endif
