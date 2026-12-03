// Include in instrumented applications linked with the dedicated issuer.
// Only coordinator markers cross harts. Op, node and stage spans stay local.
#pragma once
#include "diollama.h"
#if DIO_EVENTS
#ifdef __cplusplus
extern "C" {
#endif
void ggml_gemmini_issuer_call(void (*fn)(void *), void * arg);
#ifdef __cplusplus
}
#endif

static inline void issuer_version(void * v) { dio_version((uint32_t)(uintptr_t)v); }
static inline void issuer_begin(void * v) { (void)v; dio_roi_begin(); }
static inline void issuer_end(void * v) { (void)v; dio_roi_end(); }
static inline void issuer_step(void * v) { dio_step((uint32_t)(uintptr_t)v); }
static inline void issuer_layer(void * v) { dio_layer((uint32_t)(uintptr_t)v); }
static inline void issuer_part_begin(void * v) { dio_span_begin((const char *)v); }
static inline void issuer_part_end(void * v) { dio_span_end((const char *)v); }

#define dio_version(v) ggml_gemmini_issuer_call(issuer_version, (void *)(uintptr_t)(v))
#define dio_roi_begin() ggml_gemmini_issuer_call(issuer_begin, 0)
#define dio_roi_end() ggml_gemmini_issuer_call(issuer_end, 0)
#define dio_step(v) ggml_gemmini_issuer_call(issuer_step, (void *)(uintptr_t)(v))
#define dio_layer(v) ggml_gemmini_issuer_call(issuer_layer, (void *)(uintptr_t)(v))
#undef DIO_PART_BEGIN
#undef DIO_PART_END
#define DIO_PART_BEGIN(v) ggml_gemmini_issuer_call(issuer_part_begin, (void *)DIO_PART_NAME(v))
#define DIO_PART_END(v) ggml_gemmini_issuer_call(issuer_part_end, (void *)DIO_PART_NAME(v))
#endif
