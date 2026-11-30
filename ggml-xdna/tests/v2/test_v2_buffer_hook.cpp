#include "xdna-buffer-hook.hpp"
#include "ggml-xdna.h"
#include "ggml-backend.h"

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace xdna::v2;

namespace {

int g_checks   = 0;
int g_failures = 0;

void check(bool cond, const char * msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
    }
}

bool read_vm_status(size_t & vm_peak_kb, size_t & vm_hwm_kb) {
    vm_peak_kb = 0;
    vm_hwm_kb  = 0;
    std::FILE * f = std::fopen("/proc/self/status", "r");
    if (!f) {
        return false;
    }
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "VmPeak:", 7) == 0) {
            vm_peak_kb = static_cast<size_t>(std::strtoull(line + 7, nullptr, 10));
        } else if (std::strncmp(line, "VmHWM:", 6) == 0) {
            vm_hwm_kb = static_cast<size_t>(std::strtoull(line + 6, nullptr, 10));
        }
    }
    std::fclose(f);
    return true;
}

struct HookCapture {
    int          calls      = 0;
    const void * got_base   = nullptr;
    size_t       got_size   = 0;
    uint8_t      first_byte = 0;
};

void on_buffer_free(void * user, const void * base, size_t size) {
    auto * cap = static_cast<HookCapture *>(user);
    ++cap->calls;
    cap->got_base = base;
    cap->got_size = size;
    if (base && size > 0) {
        // Must still be mapped and readable when the hook fires
        cap->first_byte = *static_cast<const volatile uint8_t *>(base);
    }
}

struct SlowCapture {
    std::atomic<bool> entered{false};
    std::atomic<bool> left{false};
};

void on_slow_free(void * user, const void *, size_t) {
    auto * c = static_cast<SlowCapture *>(user);
    c->entered = true;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    c->left = true;
}

struct SelfRemove {
    int token = 0;
    int calls = 0;
};

void on_self_remove(void * user, const void *, size_t) {
    auto * c = static_cast<SelfRemove *>(user);
    ++c->calls;
    buffer_free_listener_remove(c->token);
}

void on_throw(void *, const void *, size_t) { throw std::runtime_error("listener"); }

void registry_tests() {
    char byte = 0;
    // remove() must not return while the callback runs on another thread
    SlowCapture slow;
    const int t = buffer_free_listener_add(on_slow_free, &slow);
    std::thread notifier([&] { buffer_free_notify(&byte, 1); });
    while (!slow.entered) {
        std::this_thread::yield();
    }
    buffer_free_listener_remove(t);
    check(slow.left.load(), "remove() waits for an in-flight callback");
    notifier.join();

    // a callback may remove itself; a throwing listener does not hide later ones
    const int thrower = buffer_free_listener_add(on_throw, nullptr);
    SelfRemove self;
    self.token = buffer_free_listener_add(on_self_remove, &self);
    buffer_free_notify(&byte, 1);
    buffer_free_notify(&byte, 1);
    check(self.calls == 1, "self-removing listener runs exactly once, after a throwing one");
    buffer_free_listener_remove(thrower);
}

} // namespace

int main() {
    ggml_backend_reg_t reg = ggml_backend_xdna_reg();
    check(reg != nullptr, "ggml_backend_xdna_reg() non-null");
    if (!reg) return 1;

    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    check(dev != nullptr, "ggml_backend_reg_dev_get(reg, 0) non-null");
    if (!dev) return 1;

    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    check(buft != nullptr, "ggml_backend_dev_buffer_type(dev) non-null");
    if (!buft) return 1;

    check(buffer_free_listener_add(nullptr, nullptr) == 0, "null listener returns 0");

    constexpr size_t kBufSize = 1u << 20; // 1 MiB
    HookCapture cap;
    int token = buffer_free_listener_add(on_buffer_free, &cap);
    check(token > 0, "buffer_free_listener_add returns token > 0");

    // 1. Allocate 1 MiB XDNA_Host buffer, write sentinel byte, free it -> listener fires
    {
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, kBufSize);
        check(buf != nullptr, "alloc 1 MiB XDNA_Host buffer");
        if (buf) {
            void * base = ggml_backend_buffer_get_base(buf);
            check(base != nullptr, "buffer base non-null");
            if (base) {
                static_cast<volatile uint8_t *>(base)[0] = 0x5A;
            }
            ggml_backend_buffer_free(buf);
            check(cap.calls == 1, "listener called once on free");
            check(cap.got_base == base, "listener received exact base");
            check(cap.got_size >= kBufSize, "listener received size >= 1 MiB");
            check(cap.first_byte == 0x5A, "memory still readable in listener");
        }
    }

    // 2. Zero-size buffer does not notify
    {
        ggml_backend_buffer_t zbuf = ggml_backend_buft_alloc_buffer(buft, 0);
        if (zbuf) {
            ggml_backend_buffer_free(zbuf);
        }
        check(cap.calls == 1, "zero-size buffer does not trigger listener");
    }

    // 3. Remove listener -> subsequent free does not notify
    buffer_free_listener_remove(token);
    {
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, kBufSize);
        check(buf != nullptr, "alloc second 1 MiB XDNA_Host buffer");
        if (buf) {
            ggml_backend_buffer_free(buf);
            check(cap.calls == 1, "after remove, listener does not fire");
        }
    }

    size_t vm_peak_kb = 0, vm_hwm_kb = 0;
    check(read_vm_status(vm_peak_kb, vm_hwm_kb), "/proc/self/status readable");
    std::fprintf(stderr, "  [mem] VmPeak=%.1f MiB, VmHWM=%.1f MiB\n",
                 static_cast<double>(vm_peak_kb) / 1024.0,
                 static_cast<double>(vm_hwm_kb) / 1024.0);
    check(vm_peak_kb <= 250u * 1024u, "VmPeak <= 250 MiB");

    // after the memory ceiling: thread stacks and arenas inflate VmPeak
    registry_tests();

    std::fprintf(stderr, "test_v2_buffer_hook: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
