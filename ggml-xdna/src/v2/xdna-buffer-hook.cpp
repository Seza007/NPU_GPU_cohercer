#include "xdna-buffer-hook.hpp"

#include <algorithm>
#include <limits>
#include <mutex>
#include <vector>

namespace xdna::v2 {

namespace {

struct Listener {
    int          token = 0;
    BufferFreeFn fn    = nullptr;
    void *       user  = nullptr;
};

struct Registry {
    // Held while callbacks run, so remove() returning means the callback is not
    // running on another thread. Recursive: a callback may add or remove listeners.
    // A callback must not wait for a thread that adds, removes or frees.
    std::recursive_mutex  mu;
    std::vector<Listener> listeners;
    int                   next_token = 1;
    int                   notifying  = 0; // > 0: removed entries are tombstoned, not erased
};

Registry & registry() {
    static Registry * s_reg = new Registry();
    return *s_reg;
}

void erase_removed(Registry & reg) {
    reg.listeners.erase(
        std::remove_if(reg.listeners.begin(), reg.listeners.end(),
                       [](const Listener & l) { return l.fn == nullptr; }),
        reg.listeners.end());
}

} // namespace

int buffer_free_listener_add(BufferFreeFn fn, void * user) {
    if (!fn) {
        return 0;
    }
    try {
        Registry & reg = registry();
        std::lock_guard<std::recursive_mutex> lk(reg.mu);

        int tok = reg.next_token;
        if (tok <= 0) {
            tok = 1;
        }
        // Ensure uniqueness even on wrap-around
        for (;;) {
            bool used = false;
            for (const auto & l : reg.listeners) {
                if (l.token == tok) {
                    used = true;
                    break;
                }
            }
            if (!used) {
                break;
            }
            tok = (tok == std::numeric_limits<int>::max()) ? 1 : tok + 1;
        }

        reg.next_token = (tok == std::numeric_limits<int>::max()) ? 1 : tok + 1;
        reg.listeners.push_back(Listener{tok, fn, user});
        return tok;
    } catch (...) {
        return 0;
    }
}

void buffer_free_listener_remove(int token) {
    if (token <= 0) {
        return;
    }
    try {
        Registry & reg = registry();
        std::lock_guard<std::recursive_mutex> lk(reg.mu);
        for (auto & l : reg.listeners) {
            if (l.token == token) {
                l.fn = nullptr;
            }
        }
        if (reg.notifying == 0) {
            erase_removed(reg);
        }
    } catch (...) {
    }
}

void buffer_free_notify(const void * base, size_t size) noexcept {
    if (!base || size == 0) {
        return;
    }
    // No allocation here: a skipped notification would leave stale cache entries.
    Registry & reg = registry();
    std::lock_guard<std::recursive_mutex> lk(reg.mu);
    ++reg.notifying;
    // Listeners added by a callback are not called for this buffer.
    const size_t count = reg.listeners.size();
    for (size_t i = 0; i < count; ++i) {
        const Listener l = reg.listeners[i]; // copy: add() may reallocate
        if (l.fn) {
            try {
                l.fn(l.user, base, size);
            } catch (...) {
                // one failing listener must not hide the free from the others
            }
        }
    }
    if (--reg.notifying == 0) {
        erase_removed(reg);
    }
}

} // namespace xdna::v2
