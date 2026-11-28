#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_XDNA_NAME "XDNA"
#define GGML_XDNA_MAX_DEVICES 4

// Public C API for ggml-xdna backend (also dynamically discoverable via GGML_BACKEND_DL_IMPL)
GGML_BACKEND_API ggml_backend_t ggml_backend_xdna_init(int32_t dev_num);
GGML_BACKEND_API bool           ggml_backend_is_xdna(ggml_backend_t backend);
GGML_BACKEND_API int32_t        ggml_backend_xdna_get_device_count(void);
GGML_BACKEND_API void           ggml_backend_xdna_get_device_description(int32_t device, char * description, size_t description_size);
GGML_BACKEND_API void           ggml_backend_xdna_get_device_memory(int32_t device, size_t * free, size_t * total);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_xdna_host_buffer_type(int32_t dev_num);
GGML_BACKEND_API ggml_backend_reg_t         ggml_backend_xdna_reg(void);

// Testing & diagnostics hooks (exported via get_proc_address and symbol table)
GGML_BACKEND_API bool     ggml_backend_xdna_is_healthy(int32_t dev_num);
GGML_BACKEND_API uint32_t ggml_backend_xdna_get_fault_count(int32_t dev_num);
GGML_BACKEND_API void     ggml_backend_xdna_reset_health(int32_t dev_num);

#ifdef __cplusplus
}
#endif
