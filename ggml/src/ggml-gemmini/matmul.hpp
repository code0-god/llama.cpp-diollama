#pragma once
#include "ggml.h"
namespace ggml::gemmini {
bool attention_node(const ggml_tensor * op);
bool supports(const ggml_tensor * op);
bool mul_mat(ggml_tensor * op);
}
