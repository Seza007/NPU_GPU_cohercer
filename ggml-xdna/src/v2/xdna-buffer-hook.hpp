#pragma once
#include <cstddef>

namespace xdna::v2 {

using BufferFreeFn = void (*)(void * user, const void * base, size_t size);

// Returns a token > 0; 0 on failure. Thread-safe.
int  buffer_free_listener_add(BufferFreeFn fn, void * user);
// After remove() returns, the callback is not running on any other thread and will
// not be called again. A callback must not block on another thread that calls
// into this registry or frees an XDNA buffer.
void buffer_free_listener_remove(int token);

// Called by xdna-buffer.cpp free_buffer for every non-empty XDNA_Host/XDNA_Excl buffer,
// before the XRT BO is destroyed and before munmap.
void buffer_free_notify(const void * base, size_t size) noexcept;

} // namespace xdna::v2
