#include "matmul.hpp"
#include "ggml-backend-impl.h"
#include "npu_config.h"

#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace ggml::gemmini {
namespace {

bool matrix(const ggml_tensor * t) {
    const char * suffix = std::strrchr(t->name, '.');
    return !suffix || (std::strcmp(suffix, ".scale") != 0 && std::strcmp(suffix, ".input_scale") != 0);
}

size_t storage(const ggml_tensor * t) {
    if (!matrix(t)) { return ggml_nbytes(t); }
    const size_t rows = (t->ne[1] + NPU_D - 1) / NPU_D * NPU_D;
    return rows * t->ne[0] * NPU_INPUT_STORAGE_BYTES;
}

void convert(ggml_tensor * w, const void * data, const ggml_tensor * scale) {
    const auto * scales = scale ? static_cast<const float *>(scale->data) : nullptr;
    const auto unpack = ggml_get_type_traits(w->type)->to_float;
    const int64_t k = w->ne[0];
    std::vector<float> row(k);
    auto * dst = static_cast<unsigned char *>(w->data);
    for (int64_t j = 0; j < w->ne[1]; ++j) {
        const auto * src = static_cast<const unsigned char *>(data) + j*w->nb[1];
        if (unpack) { unpack(src, row.data(), k); }
        else { std::memcpy(row.data(), src, k*sizeof(float)); }
        if (scales) {
            const float factor = scales[ggml_is_scalar(scale) ? 0 : j];
            for (float & value : row) { value *= factor; }
        }
#if defined(NPU_PRECISION_FP32)
        std::memcpy(dst, row.data(), k*sizeof(float));
#elif defined(NPU_PRECISION_FP16)
        ggml_fp32_to_fp16_row(row.data(), reinterpret_cast<ggml_fp16_t *>(dst), k);
#else
        ggml_fp32_to_bf16_row(row.data(), reinterpret_cast<ggml_bf16_t *>(dst), k);
#endif
        dst += k*NPU_INPUT_STORAGE_BYTES;
    }
    // LOOP_WS reads complete blocks, including the last partial block of rows.
    const size_t used = ggml_nelements(w)*NPU_INPUT_STORAGE_BYTES;
    std::memset(dst, 0, storage(w) - used);
}

// The loader can deliver the scale after the weight (largest tensors first).
// Stage compressed bytes at the end of the final allocation until both arrive.
struct Pair {
    ggml_tensor * weight = nullptr;
    ggml_tensor * scale = nullptr;
    const void * pending = nullptr;
    std::vector<unsigned char> wide;
};

struct Buffer {
    ggml_backend_buffer_t cpu;
    std::unordered_map<std::string, Pair> pairs;
    ~Buffer() { ggml_backend_buffer_free(cpu); }
};

void set_tensor(ggml_backend_buffer_t /*buffer*/, ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0 && size == ggml_nbytes(t));
    auto * pair = static_cast<Pair *>(t->extra);
    if (!matrix(t)) {
        std::memcpy(t->data, data, size);
        if (pair) {
            pair->scale = t;
            if (pair->pending) {
                convert(pair->weight, pair->pending, t);
                pair->pending = nullptr;
                std::vector<unsigned char>().swap(pair->wide);
            }
        }
    } else if (!pair || pair->scale) {
        convert(t, data, pair ? pair->scale : nullptr);
    } else {
        pair->weight = t;
        if (size <= storage(t)) {
            pair->pending = std::memcpy(static_cast<unsigned char *>(t->data) + (storage(t) - size), data, size);
        } else {
            pair->wide.resize(size);
            pair->pending = std::memcpy(pair->wide.data(), data, size);
        }
    }
}

size_t alignment(ggml_backend_buffer_type_t /*type*/) {
    return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
}

// ggml's default linear allocator requires at least the wire size even for F32 -> F16.
size_t layout(ggml_backend_buffer_type_t type, ggml_tensor ** tensors, int count, ggml_backend_buffer_t buf) {
    const size_t align = alignment(type);
    size_t bytes = 0;
    for (int i = 0; i < count; ++i) {
        auto * t = tensors[i];
        GGML_ASSERT(!t->data && !t->view_src);
        if (buf) {
            t->buffer = buf;
            t->data = static_cast<unsigned char *>(ggml_backend_buffer_get_base(buf)) + bytes;
        }
        bytes += (storage(t) + align - 1) / align * align;
    }
    return bytes;
}

ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t type, size_t size) {
    auto * cpu = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    if (!cpu) { return nullptr; }
    ggml_backend_buffer_i iface{};
    iface.free_buffer = [](ggml_backend_buffer_t b) { delete static_cast<Buffer *>(b->context); };
    iface.get_base = [](ggml_backend_buffer_t b) {
        return ggml_backend_buffer_get_base(static_cast<Buffer *>(b->context)->cpu);
    };
    iface.clear = [](ggml_backend_buffer_t b, uint8_t value) {
        ggml_backend_buffer_clear(static_cast<Buffer *>(b->context)->cpu, value);
    };
    iface.set_tensor = set_tensor;
    return ggml_backend_buffer_init(type, iface, new Buffer{cpu, {}}, size);
}

ggml_backend_buffer_t allocate_weights(ggml_backend_buffer_type_t type, ggml_tensor ** tensors, int count) {
    auto * buf = allocate(type, layout(type, tensors, count, nullptr));
    if (!buf) { return nullptr; }
    layout(type, tensors, count, buf);
    auto & pairs = static_cast<Buffer *>(buf->context)->pairs;
    for (int i = 0; i < count; ++i) {
        auto * t = tensors[i];
        const std::string name(t->name);
        const auto dot = name.rfind('.');
        if (dot != std::string::npos && name.compare(dot, std::string::npos, ".scale") == 0) {
            t->extra = &pairs[name.substr(0, dot) + ".weight"];
        }
    }
    for (int i = 0; i < count; ++i) {
        auto * t = tensors[i];
        const auto it = pairs.find(t->name);
        if (it != pairs.end()) { t->extra = &it->second; }
    }
    return buf;
}

} // namespace

bool is_weight(const ggml_tensor * tensor) {
    return tensor->buffer && tensor->buffer->buft->iface.alloc_buffer_n == allocate_weights;
}

ggml_backend_buffer_type_t weight_type(ggml_backend_dev_t dev) {
    static ggml_backend_buffer_type type = [dev] {
        ggml_backend_buffer_type_i iface{};
        iface.get_name = [](ggml_backend_buffer_type_t) { return "GemminiWeights"; };
        iface.alloc_buffer = allocate;
        iface.alloc_buffer_n = allocate_weights;
        iface.get_alignment = alignment;
        iface.get_alloc_size = [](ggml_backend_buffer_type_t, const ggml_tensor * t) { return storage(t); };
        iface.get_alloc_size_n = [](ggml_backend_buffer_type_t b, ggml_tensor ** tensors, int n) {
            return layout(b, tensors, n, nullptr);
        };
        return ggml_backend_buffer_type{iface, dev, nullptr};
    }();
    return &type;
}

} // namespace ggml::gemmini
