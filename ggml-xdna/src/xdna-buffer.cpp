#include "xdna_common.hpp"
#include "v2/xdna-buffer-hook.hpp"

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <sys/mman.h>

namespace xdna {

namespace {

struct XdnaBuftContext {
    XdnaDeviceContext * dev_ctx = nullptr;
    bool                is_excl = false;
};

static size_t align_up_page(size_t size) noexcept {
    if (size == 0) {
        return 0;
    }
    if (size > std::numeric_limits<size_t>::max() - (XDNA_PAGE_ALIGNMENT - 1)) {
        return 0;
    }
    return (size + XDNA_PAGE_ALIGNMENT - 1) & ~(XDNA_PAGE_ALIGNMENT - 1);
}

static bool is_host_accessible_buffer(ggml_backend_buffer_t buf) noexcept {
    if (!buf) {
        return false;
    }
    if (ggml_backend_buffer_is_host(buf)) {
        return true;
    }
    const ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    return xdna_is_xdna_host_buft(buft) || xdna_is_xdna_excl_buft(buft);
}

// ============================================================================
// ggml_backend_buffer_i callbacks (all noexcept at C ABI boundary)
// ============================================================================

static void xdna_buffer_free_buffer(ggml_backend_buffer_t buffer) noexcept {
    if (!buffer) {
        return;
    }
    auto * ctx = static_cast<XdnaBufferContext *>(buffer->context);
    if (!ctx) {
        return;
    }

    try {
        if (ctx->dev_ctx && ctx->mapped_bytes > 0) {
            ctx->dev_ctx->allocated_bytes.fetch_sub(ctx->mapped_bytes, std::memory_order_relaxed);
        }

        if (ctx->base_ptr && ctx->mapped_bytes > 0) {
            xdna::v2::buffer_free_notify(ctx->base_ptr, ctx->mapped_bytes);
        }

#if defined(GGML_XDNA_HAS_XRT)
        // CRITICAL: Destroy xrt::bo BEFORE munmap so XRT unpins userptr pages first.
        ctx->bo.reset();
#endif

        if (ctx->owns_mmap && ctx->base_ptr && ctx->mapped_bytes > 0) {
            if (::munmap(ctx->base_ptr, ctx->mapped_bytes) != 0) {
                XDNA_LOG(LogLevel::WARN, "munmap(%p, %zu) failed: %s",
                         ctx->base_ptr, ctx->mapped_bytes, std::strerror(errno));
            }
        }
        ctx->base_ptr = nullptr;
        delete ctx;
        buffer->context = nullptr;
    } catch (...) {
        // Never allow C++ exceptions to unwind across C ABI boundary
    }
}

static void * xdna_buffer_get_base(ggml_backend_buffer_t buffer) noexcept {
    if (!buffer || !buffer->context) {
        return nullptr;
    }
    return static_cast<XdnaBufferContext *>(buffer->context)->base_ptr;
}

static enum ggml_status xdna_buffer_init_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor *  tensor) noexcept {
    (void)buffer;
    (void)tensor;
    return GGML_STATUS_SUCCESS;
}

static void xdna_buffer_memset_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor *  tensor,
    uint8_t               value,
    size_t                offset,
    size_t                size) noexcept {
    if (!buffer || !tensor) {
        return;
    }
    if (size > 0 && tensor->data) {
        std::memset(static_cast<char *>(tensor->data) + offset, value, size);
    }
    if (auto * ctx = static_cast<XdnaBufferContext *>(buffer->context)) {
        if (ctx->size > 0) {
            ctx->weights_dirty.store(true, std::memory_order_release);
        }
    }
}

static void xdna_buffer_set_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor *  tensor,
    const void *          data,
    size_t                offset,
    size_t                size) noexcept {
    if (!buffer || !tensor) {
        return;
    }
    if (size > 0 && tensor->data && data) {
        std::memcpy(static_cast<char *>(tensor->data) + offset, data, size);
    }
    if (auto * ctx = static_cast<XdnaBufferContext *>(buffer->context)) {
        if (ctx->size > 0) {
            ctx->weights_dirty.store(true, std::memory_order_release);
        }
    }
}

static void xdna_buffer_get_tensor(
    ggml_backend_buffer_t       buffer,
    const struct ggml_tensor *  tensor,
    void *                      data,
    size_t                      offset,
    size_t                      size) noexcept {
    (void)buffer;
    if (!tensor || !data) {
        return;
    }
    if (size > 0 && tensor->data) {
        std::memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
    }
}

static bool xdna_buffer_cpy_tensor(
    ggml_backend_buffer_t      buffer,
    const struct ggml_tensor * src,
    struct ggml_tensor *       dst) noexcept {
    if (!buffer || !src || !dst || !src->data || !dst->data || !src->buffer) {
        return false;
    }
    try {
        if (!is_host_accessible_buffer(src->buffer)) {
            return false;
        }
        const size_t nbytes = ggml_nbytes(src);
        if (nbytes > 0) {
            std::memcpy(dst->data, src->data, nbytes);
        }
        if (auto * dst_ctx = static_cast<XdnaBufferContext *>(buffer->context)) {
            if (dst_ctx->size > 0) {
                dst_ctx->weights_dirty.store(true, std::memory_order_release);
            }
        }
        return true;
    } catch (...) {
        return false;
    }
}

static void xdna_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) noexcept {
    if (!buffer || !buffer->context) {
        return;
    }
    auto * ctx = static_cast<XdnaBufferContext *>(buffer->context);
    if (ctx->size > 0) {
        if (ctx->base_ptr) {
            std::memset(ctx->base_ptr, value, ctx->size);
        }
        ctx->weights_dirty.store(true, std::memory_order_release);
    }
}

static const struct ggml_backend_buffer_i g_xdna_buffer_iface = {
    /* .free_buffer   = */ xdna_buffer_free_buffer,
    /* .get_base      = */ xdna_buffer_get_base,
    /* .init_tensor   = */ xdna_buffer_init_tensor,
    /* .memset_tensor = */ xdna_buffer_memset_tensor,
    /* .set_tensor    = */ xdna_buffer_set_tensor,
    /* .get_tensor    = */ xdna_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ xdna_buffer_cpy_tensor,
    /* .clear         = */ xdna_buffer_clear,
    /* .reset         = */ nullptr,
#if GGML_BACKEND_API_VERSION >= 3
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
#endif
};

// ============================================================================
// ggml_backend_buffer_type_i callbacks
// ============================================================================

static const char * xdna_host_buft_get_name(ggml_backend_buffer_type_t buft) noexcept {
    (void)buft;
    return "XDNA_Host";
}

static const char * xdna_excl_buft_get_name(ggml_backend_buffer_type_t buft) noexcept {
    (void)buft;
    return "XDNA_Excl";
}

static size_t xdna_buft_get_alignment(ggml_backend_buffer_type_t buft) noexcept {
    (void)buft;
    return XDNA_BUF_ALIGNMENT;
}

static size_t xdna_buft_get_max_size(ggml_backend_buffer_type_t buft) noexcept {
    (void)buft;
    return XDNA_SOFT_MAX_BUF_BYTES;
}

static bool xdna_host_buft_is_host(ggml_backend_buffer_type_t buft) noexcept {
    (void)buft;
    return true;
}

static bool xdna_excl_buft_is_host(ggml_backend_buffer_type_t buft) noexcept {
    (void)buft;
    return false;
}

static ggml_backend_buffer_t xdna_buft_alloc_buffer(
    ggml_backend_buffer_type_t buft,
    size_t                     size) noexcept {
    if (!buft || !buft->context) {
        return nullptr;
    }

    auto * buft_ctx = static_cast<XdnaBuftContext *>(buft->context);
    XdnaDeviceContext * dev_ctx = buft_ctx->dev_ctx;

    if (size == 0) {
        std::unique_ptr<XdnaBufferContext> ctx(new (std::nothrow) XdnaBufferContext());
        if (!ctx) {
            return nullptr;
        }
        ctx->dev_ctx        = dev_ctx;
        ctx->base_ptr       = nullptr;
        ctx->size           = 0;
        ctx->mapped_bytes   = 0;
        ctx->bo_kind        = XdnaBoKind::ANON_MMAP_FALLBACK;
        ctx->bo_dev_addr    = 0;
        ctx->usage          = GGML_BACKEND_BUFFER_USAGE_ANY;
        ctx->is_excl_repack = buft_ctx->is_excl;
        ctx->owns_mmap      = false;
        ctx->weights_dirty.store(false, std::memory_order_release);

        try {
            ggml_backend_buffer_t buf = ggml_backend_buffer_init(
                buft,
                g_xdna_buffer_iface,
                ctx.get(),
                0);
            if (!buf) {
                return nullptr;
            }
            ctx.release();
            return buf;
        } catch (...) {
            return nullptr;
        }
    }

    const size_t aligned_size = align_up_page(size);
    if (aligned_size == 0) {
        XDNA_LOG(LogLevel::ERROR, "alloc_buffer size overflow (%zu)", size);
        return nullptr;
    }

    std::unique_ptr<XdnaBufferContext> ctx(new (std::nothrow) XdnaBufferContext());
    if (!ctx) {
        return nullptr;
    }

    ctx->dev_ctx        = dev_ctx;
    ctx->base_ptr       = nullptr;
    ctx->size           = size;
    ctx->mapped_bytes   = aligned_size;
    ctx->bo_kind        = XdnaBoKind::ANON_MMAP_FALLBACK;
    ctx->bo_dev_addr    = 0;
    ctx->usage          = GGML_BACKEND_BUFFER_USAGE_ANY;
    ctx->is_excl_repack = buft_ctx->is_excl;
    ctx->owns_mmap      = false;
    // R-3: llama-model-loader.cpp fills non-mmap is_host buffers via read_raw without set_tensor
    ctx->weights_dirty.store(true, std::memory_order_release);

    void * ptr = nullptr;

#if defined(GGML_XDNA_HAS_XRT)
    static std::atomic<bool> s_userptr_unsupported{false};
    if (dev_ctx && dev_ctx->xrt_available && dev_ctx->xrt_dev) {
        bool allocated = false;

        if (!s_userptr_unsupported.load(std::memory_order_relaxed)) {
            ptr = ::mmap(nullptr, aligned_size, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (ptr != MAP_FAILED) {
                (void)::madvise(ptr, aligned_size, MADV_HUGEPAGE);
                ctx->base_ptr  = ptr;
                ctx->owns_mmap = true;
                try {
                    xrt::ext::bo ext_bo(
                        *dev_ctx->xrt_dev,
                        ptr,
                        aligned_size,
                        xrt::ext::bo::access_mode::read | xrt::ext::bo::access_mode::write);
                    ctx->bo      = std::make_unique<xrt::bo>(std::move(ext_bo));
                    ctx->bo_kind = XdnaBoKind::USERPTR_EXT;
                    try {
                        ctx->bo_dev_addr = ctx->bo->address();
                    } catch (...) {
                        ctx->bo_dev_addr = 0;
                    }
                    allocated = true;
                } catch (const std::exception &) {
                    try {
                        xrt::ext::bo ext_bo(
                            *dev_ctx->xrt_dev,
                            ptr,
                            aligned_size,
                            xrt::ext::bo::access_mode::read);
                        ctx->bo      = std::make_unique<xrt::bo>(std::move(ext_bo));
                        ctx->bo_kind = XdnaBoKind::USERPTR_EXT;
                        try {
                            ctx->bo_dev_addr = ctx->bo->address();
                        } catch (...) {
                            ctx->bo_dev_addr = 0;
                        }
                        allocated = true;
                    } catch (const std::exception & e_ro) {
                        const bool prev = s_userptr_unsupported.exchange(true, std::memory_order_relaxed);
                        XDNA_LOG(prev ? LogLevel::DEBUG : LogLevel::INFO,
                                 "xrt::ext::bo userptr import unsupported on kernel (%s); using host_only BO_SHARE",
                                 e_ro.what());
                    }
                } catch (...) {
                    s_userptr_unsupported.store(true, std::memory_order_relaxed);
                }
            } else {
                ptr = nullptr;
            }
        }

        if (!allocated) {
            try {
                auto host_bo = std::make_unique<xrt::bo>(
                    *dev_ctx->xrt_dev,
                    aligned_size,
                    xrt::bo::flags::host_only,
                    0);
                void * mapped = host_bo->map<void *>();
                if (!mapped) {
                    throw std::runtime_error("xrt::bo::map<void *>() returned nullptr");
                }
                if (ptr && ctx->owns_mmap) {
                    ::munmap(ptr, aligned_size);
                }
                ptr            = mapped;
                ctx->base_ptr  = mapped;
                ctx->owns_mmap = false;
                ctx->bo        = std::move(host_bo);
                ctx->bo_kind   = XdnaBoKind::HOST_ONLY_SHARE;
                try {
                    ctx->bo_dev_addr = ctx->bo->address();
                } catch (...) {
                    ctx->bo_dev_addr = 0;
                }
                allocated = true;
            } catch (const std::exception & e_host) {
                XDNA_LOG(LogLevel::WARN,
                         "xrt::bo host_only fallback failed (%zu bytes): %s; using anonymous mmap fallback",
                         aligned_size, e_host.what());
                ctx->bo.reset();
                ctx->bo_kind     = XdnaBoKind::ANON_MMAP_FALLBACK;
                ctx->bo_dev_addr = 0;
            } catch (...) {
                XDNA_LOG(LogLevel::WARN,
                         "xrt::bo host_only fallback failed (%zu bytes); using anonymous mmap fallback",
                         aligned_size);
                ctx->bo.reset();
                ctx->bo_kind     = XdnaBoKind::ANON_MMAP_FALLBACK;
                ctx->bo_dev_addr = 0;
            }
        }
    }
#endif

    if (!ctx->base_ptr) {
        ptr = ::mmap(nullptr, aligned_size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) {
            XDNA_LOG(LogLevel::ERROR, "mmap(%zu bytes) failed: %s",
                     aligned_size, std::strerror(errno));
            return nullptr;
        }
        (void)::madvise(ptr, aligned_size, MADV_HUGEPAGE);
        ctx->base_ptr  = ptr;
        ctx->owns_mmap = true;
        ctx->bo_kind   = XdnaBoKind::ANON_MMAP_FALLBACK;
    }

    if (dev_ctx) {
        dev_ctx->allocated_bytes.fetch_add(ctx->mapped_bytes, std::memory_order_relaxed);
    }

    try {
        ggml_backend_buffer_t buf = ggml_backend_buffer_init(
            buft,
            g_xdna_buffer_iface,
            ctx.get(),
            size);
        if (!buf) {
            throw std::runtime_error("ggml_backend_buffer_init returned nullptr");
        }
        ctx.release();
        return buf;
    } catch (...) {
        if (dev_ctx) {
            dev_ctx->allocated_bytes.fetch_sub(ctx->mapped_bytes, std::memory_order_relaxed);
        }
#if defined(GGML_XDNA_HAS_XRT)
        ctx->bo.reset();
#endif
        if (ctx->owns_mmap && ctx->base_ptr && ctx->mapped_bytes > 0) {
            ::munmap(ctx->base_ptr, ctx->mapped_bytes);
        }
        return nullptr;
    }
}

static ggml_backend_buffer_type_t create_buft_common(
    XdnaDeviceContext * dev_ctx,
    ggml_backend_dev_t  dev,
    bool                is_excl) {
    auto * bctx = new XdnaBuftContext{dev_ctx, is_excl};
    auto * buft = new ggml_backend_buffer_type{
        /* .iface = */ {
            /* .get_name       = */ is_excl ? xdna_excl_buft_get_name : xdna_host_buft_get_name,
            /* .alloc_buffer   = */ xdna_buft_alloc_buffer,
#if GGML_BACKEND_API_VERSION >= 3
            /* .alloc_buffer_n = */ nullptr,
#endif
            /* .get_alignment  = */ xdna_buft_get_alignment,
            /* .get_max_size   = */ xdna_buft_get_max_size,
            /* .get_alloc_size = */ nullptr, // R-2: native GGUF bytes (or size-preserving SoA)
#if GGML_BACKEND_API_VERSION >= 3
            /* .get_alloc_size_n = */ nullptr,
#endif
            /* .is_host        = */ is_excl ? xdna_excl_buft_is_host : xdna_host_buft_is_host,
        },
        /* .device  = */ dev,
        /* .context = */ bctx,
    };
    return buft;
}

} // namespace

// ============================================================================
// Public Module 1 Functions (declared in xdna_common.hpp)
// ============================================================================

ggml_backend_buffer_type_t xdna_create_host_buft(XdnaDeviceContext * dev_ctx, ggml_backend_dev_t dev) {
    return create_buft_common(dev_ctx, dev, false);
}

ggml_backend_buffer_type_t xdna_create_excl_buft(XdnaDeviceContext * dev_ctx, ggml_backend_dev_t dev) {
    return create_buft_common(dev_ctx, dev, true);
}

bool xdna_is_xdna_host_buft(ggml_backend_buffer_type_t buft) noexcept {
    return buft != nullptr && buft->iface.get_name == xdna_host_buft_get_name;
}

bool xdna_is_xdna_excl_buft(ggml_backend_buffer_type_t buft) noexcept {
    return buft != nullptr && buft->iface.get_name == xdna_excl_buft_get_name;
}

XdnaBufferContext * xdna_get_buffer_ctx(
    const struct ggml_tensor * t,
    size_t *                   out_byte_offset) noexcept {
    if (out_byte_offset) {
        *out_byte_offset = 0;
    }
    if (!t) {
        return nullptr;
    }

    ggml_backend_buffer_t buf = t->buffer;
    if (!buf && t->view_src) {
        buf = t->view_src->buffer;
    }
    if (!buf || buf->iface.get_base != xdna_buffer_get_base || !buf->context) {
        return nullptr;
    }

    const ggml_backend_buffer_type_t buft = buf->buft;
    if (!xdna_is_xdna_host_buft(buft) && !xdna_is_xdna_excl_buft(buft)) {
        return nullptr;
    }

    auto * ctx = static_cast<XdnaBufferContext *>(buf->context);
    if (out_byte_offset) {
        if (t->data && ctx->base_ptr &&
            reinterpret_cast<uintptr_t>(t->data) >= reinterpret_cast<uintptr_t>(ctx->base_ptr)) {
            *out_byte_offset = static_cast<size_t>(
                reinterpret_cast<const uint8_t *>(t->data) -
                reinterpret_cast<const uint8_t *>(ctx->base_ptr));
        } else {
            *out_byte_offset = 0;
        }
    }
    return ctx;
}

bool xdna_sync_buffer_if_dirty(XdnaBufferContext * buf_ctx) noexcept {
    if (!buf_ctx) {
        return false;
    }
    if (!buf_ctx->weights_dirty.load(std::memory_order_acquire)) {
        return true;
    }

    try {
        std::lock_guard<std::mutex> lk(buf_ctx->sync_mutex);
        if (!buf_ctx->weights_dirty.load(std::memory_order_acquire)) {
            return true;
        }

#if defined(GGML_XDNA_HAS_XRT)
        if (buf_ctx->dev_ctx && !buf_ctx->dev_ctx->skip_weight_sync && buf_ctx->bo) {
            try {
                const size_t sync_bytes = (buf_ctx->mapped_bytes > 0)
                    ? buf_ctx->mapped_bytes
                    : buf_ctx->bo->size();
                if (sync_bytes > 0) {
                    buf_ctx->bo->sync(XCL_BO_SYNC_BO_TO_DEVICE, sync_bytes, 0);
                }
            } catch (const std::exception & e) {
                XDNA_LOG(LogLevel::ERROR, "bo.sync(TO_DEVICE) failed (%zu bytes): %s",
                         buf_ctx->mapped_bytes, e.what());
                return false;
            } catch (...) {
                XDNA_LOG(LogLevel::ERROR, "bo.sync(TO_DEVICE) failed with unknown exception (%zu bytes)",
                         buf_ctx->mapped_bytes);
                return false;
            }
        }
#endif

        buf_ctx->weights_dirty.store(false, std::memory_order_release);
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace xdna
