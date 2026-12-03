#include "ggml-gemmini.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "matmul.hpp"
#if !defined(GGML_GEMMINI_PB) && !defined(GGML_GEMMINI_FP32)
#include "ops.hpp"
#endif
#include "../ggml-dio.h"
#include <new>

static bool ggml_backend_gemmini_device_supports_op(ggml_backend_dev_t, const ggml_tensor * node) {
    return ggml::gemmini::supports(node);
}

static ggml_status compute(ggml_backend_t backend, ggml_cgraph * graph) {
    try {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * node = ggml_graph_node(graph, i);
            ggml_dio_enter(node);
            const bool span = ggml_dio_begin(node, i);
            bool ok = true;
            if (!ggml_op_is_empty(node->op)) {
#if defined(GGML_GEMMINI_PB) || defined(GGML_GEMMINI_FP32)
                GGML_UNUSED(backend);
                ok = ggml::gemmini::mul_mat(node);
#else
                if (ggml::gemmini::attention_node(node)) {
                    ok = ggml::gemmini::mul_mat(node);
                } else {
                    ggml_backend_gemmini_mul_mat(static_cast<ggml_backend_gemmini_context *>(backend->context), node);
                }
#endif
            }
            if (span) { ggml_dio_end(node); }
            if (!ok) { return GGML_STATUS_FAILED; }
        }
    } catch (const std::bad_alloc &) {
        return GGML_STATUS_ALLOC_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

ggml_backend_t ggml_backend_gemmini_init(void) {
    static ggml_guid guid = {0x10,0xa8,0xae,0xf4,0xc0,0x1e,0x61,0x97,0x8f,0xeb,0x33,0x04,0xa1,0x33,0x51,0x2d};
    ggml_backend_i iface{};
    iface.get_name = [](ggml_backend_t) { return "GEMMINI"; };
    iface.graph_compute = compute;
#if defined(GGML_GEMMINI_PB) || defined(GGML_GEMMINI_FP32)
    iface.free = [](ggml_backend_t backend) { delete backend; };
    return new ggml_backend{&guid, iface, ggml_backend_reg_dev_get(ggml_backend_gemmini_reg(), 0), nullptr};
#else
    iface.free = [](ggml_backend_t backend) { delete static_cast<ggml_backend_gemmini_context *>(backend->context); delete backend; };
    return new ggml_backend{&guid, iface, ggml_backend_reg_dev_get(ggml_backend_gemmini_reg(), 0), new ggml_backend_gemmini_context{}};
#endif
}

// device interface

static const char * ggml_backend_gemmini_device_get_name(ggml_backend_dev_t dev) {
    return "GEMMINI";

    GGML_UNUSED(dev);
}

static const char * ggml_backend_gemmini_device_get_description(ggml_backend_dev_t dev) {
    return "GEMMINI";

    GGML_UNUSED(dev);
}

static void
ggml_backend_gemmini_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    // TODO
    *free  = 0;
    *total = 0;

    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_gemmini_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;

    GGML_UNUSED(dev);
}

static void ggml_backend_gemmini_device_get_props(ggml_backend_dev_t              dev,
                                                  struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_gemmini_device_get_name(dev);
    props->description = ggml_backend_gemmini_device_get_description(dev);
    props->type        = ggml_backend_gemmini_device_get_type(dev);
    ggml_backend_gemmini_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
    };
}

static ggml_backend_t ggml_backend_gemmini_device_init_backend(ggml_backend_dev_t dev,
                                                               const char *       params) {
    GGML_UNUSED(params);
    return ggml_backend_gemmini_init();

    GGML_UNUSED(dev);
}

static ggml_backend_buffer_type_t
ggml_backend_gemmini_device_get_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_cpu_buffer_type();

    GGML_UNUSED(dev);
}

static ggml_backend_buffer_t ggml_backend_gemmini_device_buffer_from_host_ptr(
    ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);

    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
}

static bool ggml_backend_gemmini_device_supports_buft(ggml_backend_dev_t         dev,
                                                      ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft);

    GGML_UNUSED(dev);
}

static const struct ggml_backend_device_i ggml_backend_gemmini_device_i = {
    /* .get_name             = */ ggml_backend_gemmini_device_get_name,
    /* .get_description      = */ ggml_backend_gemmini_device_get_description,
    /* .get_memory           = */ ggml_backend_gemmini_device_get_memory,
    /* .get_type             = */ ggml_backend_gemmini_device_get_type,
    /* .get_props            = */ ggml_backend_gemmini_device_get_props,
    /* .init_backend         = */ ggml_backend_gemmini_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_gemmini_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_gemmini_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_gemmini_device_supports_op,
    /* .supports_buft        = */ ggml_backend_gemmini_device_supports_buft,
    /* .offload_op           = */ ggml_backend_gemmini_device_supports_op,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// backend reg interface

static const char * ggml_backend_gemmini_reg_get_name(ggml_backend_reg_t reg) {
    return "GEMMINI";

    GGML_UNUSED(reg);
}

static size_t ggml_backend_gemmini_reg_get_device_count(ggml_backend_reg_t reg) {
    return 1;

    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_gemmini_reg_get_device(ggml_backend_reg_t reg,
                                                              size_t             index) {
    GGML_ASSERT(index == 0);

    static ggml_backend_device ggml_backend_gemmini_device = {
        /* .iface   = */ ggml_backend_gemmini_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };

    return &ggml_backend_gemmini_device;

    GGML_UNUSED(reg);
    GGML_UNUSED(index);
}

static const struct ggml_backend_reg_i ggml_backend_gemmini_reg_i = {
    /* .get_name         = */ ggml_backend_gemmini_reg_get_name,
    /* .get_device_count = */ ggml_backend_gemmini_reg_get_device_count,
    /* .get_device       = */ ggml_backend_gemmini_reg_get_device,
    /* .get_proc_address = */ nullptr,
};

ggml_backend_reg_t ggml_backend_gemmini_reg(void) {
    static struct ggml_backend_reg ggml_backend_gemmini_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_gemmini_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_gemmini_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_gemmini_reg)
