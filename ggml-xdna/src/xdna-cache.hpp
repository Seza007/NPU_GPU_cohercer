// ggml-xdna -- host-side caches for the XRT execution engine (V3-D4, V3-D5).
//
// Header-only and XRT-free so the policies can be unit-tested without a device:
//   * xdna_t1_lru_acquire(): T1 hw_context LRU policy. A cap or slot-exhaustion failure evicts
//     the least-recently-used context only; evict-all is the explicit last resort.
//   * XdnaT2StreamCache:     memoized T2 instruction sequences and the patched + BD-validated
//     stream per (sequence, A/B/C device address). A hit skips the disk load, the patch and both
//     BD validations; the ring slot additionally skips the bo_inst copy + sync when it already
//     holds the stream (see xdna_t2_install()).
//   * XdnaBackendCounters:   process-wide event counters, reported in the stats JSON only behind
//     the staging gate (v2 co-execution or GGML_XDNA_STATS_STAGING=1), so the default document
//     stays byte-identical.
#pragma once

#include "xdna_common.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Everything below is host-internal: keep it out of libggml-xdna.so's dynamic symbol table so the
// plugin's exported surface does not grow (weak inline/template definitions are otherwise exported
// and interposable). Tests link the object library, so they do not need the symbols exported.
#pragma GCC visibility push(hidden)

namespace xdna {

struct XdnaBackendCounters {
    std::atomic<uint64_t> t1_ctx_evictions{ 0 };        // single LRU victims dropped
    std::atomic<uint64_t> t1_evict_all_calls{ 0 };      // full T1 context flushes (fault / backstop)
    std::atomic<uint64_t> t1_xclbin_registrations{ 0 }; // register_xclbin calls (all xclbins, not only T1)
    std::atomic<uint64_t> t1_scan_calls{ 0 };           // t1_scan_bundles filesystem scans
    std::atomic<uint64_t> t2_seq_hits{ 0 };
    std::atomic<uint64_t> t2_seq_misses{ 0 };
    std::atomic<uint64_t> t2_stream_hits{ 0 };
    std::atomic<uint64_t> t2_stream_misses{ 0 };
    std::atomic<uint64_t> t2_inst_sync_skips{ 0 };      // bo_inst copy + sync avoided
};

inline XdnaBackendCounters & xdna_counters() noexcept {
    static XdnaBackendCounters c;
    return c;
}

// ---------------------------------------------------------------------------
// V3-D4: T1 hw_context LRU policy.
//
// `lru` lists the live T1 contexts, oldest first. On return `path` is the most recently used
// entry. `open()` must make the context for `path` usable or throw. Sequence:
//   1. drop the LRU victims needed to stay within `cap` (one at a time, never all);
//   2. open; on failure (the device is out of hw_context slots, often because FA/T2 contexts
//      live outside the LRU) evict ONE more victim and retry;
//   3. if that fails too, evict every T1 context (`evict_all`, the explicit backstop) and retry
//      once more; the final exception propagates.
// A bad xclbin therefore costs at most three open attempts, not one per resident context.
// ---------------------------------------------------------------------------
template <class Open, class EvictOne, class EvictAll>
void xdna_t1_lru_acquire(
    std::vector<std::string> & lru,
    const std::string &        path,
    size_t                     cap,
    Open &&                    open,
    EvictOne &&                evict_one,
    EvictAll &&                evict_all) {
    const auto drop_front = [&]() {
        const std::string victim = std::move(lru.front());
        lru.erase(lru.begin());
        evict_one(victim);
        xdna_counters().t1_ctx_evictions.fetch_add(1, std::memory_order_relaxed);
    };

    const auto pos = std::find(lru.begin(), lru.end(), path);
    if (pos != lru.end()) {
        lru.erase(pos);
    }
    while (!lru.empty() && lru.size() >= std::max<size_t>(cap, 1)) {
        drop_front();
    }
    try {
        open();
        lru.push_back(path);
        return;
    } catch (const std::exception &) {
    }
    if (!lru.empty()) {
        drop_front();
        try {
            open();
            lru.push_back(path);
            return;
        } catch (const std::exception &) {
        }
    }
    evict_all(); // counts itself (t1_evict_all_calls): fault recovery calls it too
    lru.clear();
    open();
    lru.push_back(path);
}

// ---------------------------------------------------------------------------
// V3-D5: T2 sequence + patched-stream cache.
// ---------------------------------------------------------------------------
struct XdnaT2Seq {
    uint64_t         id = 0; // unique per cached sequence; never reused
    XdnaInstSequence seq;
};

struct XdnaT2Patched {
    uint64_t              id = 0; // unique per patched stream; never reused
    std::vector<uint32_t> words;  // patched and BD-validated
};

class XdnaT2StreamCache {
public:
    // `max_bytes` bounds the resident patched streams (strictly: a single stream larger than it
    // is returned to the caller but never cached). Tests pass a small value.
    explicit XdnaT2StreamCache(size_t max_bytes = DEFAULT_MAX_BYTES) : max_bytes_(max_bytes) {}

    using BuildFn = std::function<bool(XdnaInstSequence &, std::string &)>;

    // Process-lifetime memo of `build`, keyed by (scope, shape key). `scope` must capture
    // everything the build depends on besides the key (artifact directories, device columns).
    // `build` must also validate the stream: only successes are cached, a failure is re-tried
    // (and re-reported) on the next call. Returns null on failure with *err set.
    std::shared_ptr<const XdnaT2Seq> sequence(
        const std::string &        scope,
        const XdnaKernelShapeKey & key,
        const BuildFn &            build,
        std::string *              err = nullptr) {
        const std::string k = seq_key(scope, key);
        if (enabled_) {
            std::lock_guard<std::mutex> lk(mu_);
            const auto it = seqs_.find(k);
            if (it != seqs_.end()) {
                xdna_counters().t2_seq_hits.fetch_add(1, std::memory_order_relaxed);
                return it->second;
            }
        }
        xdna_counters().t2_seq_misses.fetch_add(1, std::memory_order_relaxed);
        auto entry = std::make_shared<XdnaT2Seq>();
        std::string why;
        if (!build(entry->seq, why)) {
            if (err) {
                *err = std::move(why);
            }
            return nullptr;
        }
        std::lock_guard<std::mutex> lk(mu_);
        entry->id = ++next_id_;
        if (!enabled_) {
            return entry;
        }
        if (seqs_.size() >= MAX_SEQS) {
            seqs_.clear(); // bounded: shapes are few, so this is a runaway guard only
            patched_.clear();
            lru_.clear();
            bytes_ = 0;
        }
        return seqs_.emplace(k, std::move(entry)).first->second;
    }

    // The stream with A/B/C patched in and BD-validated, or null (with *err = the validator's
    // message) when validation rejects it. Pure in (sequence id, a, b, c), so a changed BO
    // address can never hit an entry built for another address.
    std::shared_ptr<const XdnaT2Patched> patched(
        const XdnaT2Seq & s,
        uint64_t          addr_a,
        uint64_t          addr_b,
        uint64_t          addr_c,
        std::string *     err = nullptr) {
        const PKey pk{ s.id, addr_a, addr_b, addr_c };
        if (enabled_) {
            std::lock_guard<std::mutex> lk(mu_);
            apply_generation_locked();
            const auto it = patched_.find(pk);
            if (it != patched_.end()) {
                lru_.splice(lru_.end(), lru_, it->second.pos);
                xdna_counters().t2_stream_hits.fetch_add(1, std::memory_order_relaxed);
                return it->second.entry;
            }
        }
        xdna_counters().t2_stream_misses.fetch_add(1, std::memory_order_relaxed);
        auto entry   = std::make_shared<XdnaT2Patched>();
        entry->words = s.seq.words;
        xdna_patch_sequence_addresses(entry->words, s.seq.patches, addr_a, addr_b, addr_c);
        const XdnaBdValidationResult v = xdna_validate_inst_stream(
            entry->words.data(), entry->words.size(),
            s.seq.expected_a_bytes, s.seq.expected_b_bytes, s.seq.expected_c_bytes);
        if (!v.ok) {
            if (err) {
                *err = v.error_msg;
            }
            return nullptr;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) {
            entry->id = ++next_id_;
            return entry;
        }
        // Another thread may have inserted this key (or the generation moved) while the lock was
        // dropped for patching: recheck, so the key has exactly one list node and one byte charge.
        apply_generation_locked();
        const auto dup = patched_.find(pk);
        if (dup != patched_.end()) {
            lru_.splice(lru_.end(), lru_, dup->second.pos);
            return dup->second.entry;
        }
        entry->id = ++next_id_;
        const size_t sz = entry->words.size() * sizeof(uint32_t);
        if (sz > max_bytes_) {
            return entry; // never resident: the byte budget is strict, the caller still gets its stream
        }
        while (!lru_.empty() && bytes_ + sz > max_bytes_) {
            const auto victim = patched_.find(lru_.front());
            if (victim != patched_.end()) {
                bytes_ -= victim->second.entry->words.size() * sizeof(uint32_t);
                patched_.erase(victim);
            }
            lru_.pop_front();
        }
        lru_.push_back(pk);
        patched_.emplace(pk, Slot{ entry, std::prev(lru_.end()) });
        bytes_ += sz;
        return entry;
    }

    // Lock-free (called from the XDNA buffer-free hook): the next patched() lookup drops every
    // patched stream. Not needed for correctness, because the key holds the addresses; it only
    // bounds how long streams for freed buffers stay resident.
    void note_buffer_freed() noexcept { gen_.fetch_add(1, std::memory_order_release); }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        seqs_.clear();
        patched_.clear();
        lru_.clear();
        bytes_ = 0;
    }

    // false: every call rebuilds (ids stay unique, so the per-slot instruction tag never skips).
    void set_enabled(bool on) {
        std::lock_guard<std::mutex> lk(mu_);
        enabled_.store(on);
        if (!on) {
            seqs_.clear();
            patched_.clear();
            lru_.clear();
            bytes_ = 0;
        }
    }

    size_t seq_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        return seqs_.size();
    }
    size_t patched_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        return patched_.size();
    }
    size_t patched_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return bytes_;
    }
    // Internal-consistency check for tests: one list node per map entry, bytes_ equals the sum.
    bool invariants_ok() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (lru_.size() != patched_.size()) {
            return false;
        }
        size_t sum = 0;
        for (const PKey & k : lru_) {
            const auto it = patched_.find(k);
            if (it == patched_.end() || *it->second.pos != k) {
                return false;
            }
            sum += it->second.entry->words.size() * sizeof(uint32_t);
        }
        return sum == bytes_ && bytes_ <= max_bytes_;
    }

private:
    static constexpr size_t MAX_SEQS  = 4096;
    static constexpr size_t DEFAULT_MAX_BYTES = 64ull * 1024 * 1024;

    struct PKey {
        uint64_t seq_id, a, b, c;
        bool operator==(const PKey & o) const noexcept {
            return seq_id == o.seq_id && a == o.a && b == o.b && c == o.c;
        }
    };
    struct PKeyHash {
        size_t operator()(const PKey & k) const noexcept {
            uint64_t h = 1469598103934665603ull;
            for (const uint64_t v : { k.seq_id, k.a, k.b, k.c }) {
                h = (h ^ v) * 1099511628211ull;
                h ^= h >> 29;
            }
            return static_cast<size_t>(h);
        }
    };
    struct Slot {
        std::shared_ptr<XdnaT2Patched> entry;
        std::list<PKey>::iterator      pos;
    };

    static std::string seq_key(const std::string & scope, const XdnaKernelShapeKey & k) {
        std::string s;
        s.reserve(scope.size() + 48);
        s.append(scope).push_back('\x1f');
        s.append(std::to_string(static_cast<int>(k.wtype))).push_back(':');
        s.append(std::to_string(k.M_padded)).push_back(':');
        s.append(std::to_string(k.N_padded)).push_back(':');
        s.append(std::to_string(k.K)).push_back(':');
        s.append(std::to_string(static_cast<int>(k.num_cols))).push_back(':');
        s.push_back(k.coalesce_2r ? '1' : '0');
        s.push_back(k.accumulate_c ? '1' : '0');
        return s;
    }

    void apply_generation_locked() {
        const uint64_t g = gen_.load(std::memory_order_acquire);
        if (g != gen_seen_) {
            gen_seen_ = g;
            patched_.clear();
            lru_.clear();
            bytes_ = 0;
        }
    }

    const size_t                                                max_bytes_;
    mutable std::mutex                                          mu_;
    std::atomic<bool>                                           enabled_{ true };
    uint64_t                                                    next_id_  = 0;
    std::atomic<uint64_t>                                       gen_{ 0 };
    uint64_t                                                    gen_seen_ = 0;
    size_t                                                      bytes_    = 0;
    std::unordered_map<std::string, std::shared_ptr<XdnaT2Seq>> seqs_;
    std::unordered_map<PKey, Slot, PKeyHash>                    patched_;
    std::list<PKey>                                             lru_; // oldest first
};

// Makes the instruction BO hold `p`, skipping `write` when it already does.
//   t2_tag / t1_tag: the ring slot's record of what bo_inst currently holds (0 / empty = unknown).
//   write(words, bytes) copies into the mapped BO and syncs it; it may throw. The tags are
//   cleared before it runs and set only after it returns, so a throw never leaves a valid-looking
//   tag over a half-written stream. Every other writer of bo_inst must clear both tags.
template <class Write>
bool xdna_t2_install(
    uint64_t &            t2_tag,
    std::string &         t1_tag,
    const XdnaT2Patched & p,
    Write &&              write) {
    if (p.id != 0 && t2_tag == p.id) {
        xdna_counters().t2_inst_sync_skips.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    t2_tag = 0;
    t1_tag.clear();
    write(p.words.data(), p.words.size() * sizeof(uint32_t));
    t2_tag = p.id;
    return true;
}

} // namespace xdna

#pragma GCC visibility pop
