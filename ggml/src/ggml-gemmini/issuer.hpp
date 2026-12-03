#pragma once

#include "gemmini.h"

#ifdef __cplusplus
extern "C" {
#endif

void ggml_gemmini_issuer_call(void (*fn)(void *), void * arg);
int ggml_gemmini_issuer_main(int (*entry)(int, char **, char **), int argc, char ** argv, char ** envp);
const gemmini_transport_t * ggml_gemmini_issuer_transport(void);
const gemmini_transport_t * ggml_gemmini_direct_transport(void);

#ifdef __cplusplus
}
#endif
