// ggml-xdna — CTest suite: test_t2_stream_cache
//
// V3-D5. Needs no NPU and no model. Real T2 instruction sequences are generated on the host
// (xdna_build_or_load_sequence) into a private temporary cache directory.
//   (a) sequences are memoized per (scope, shape key); failures are never cached;
//   (b) a patched-stream hit is byte-identical to a fresh patch + validation;
//   (c) a miss occurs when any one of the A, B or C addresses changes, or the cache is cleared
//       or told a buffer was freed;
//   (d) the per-slot instruction tag skips the bo_inst copy only when the slot already holds
//       that exact stream, and a throwing write never leaves a valid-looking tag;
//   (e) the disabled cache rebuilds every call and never lets the tag skip;
//   (f) the patched cache is byte-bounded; concurrent use is safe;
//   (g) concurrent misses on the same key insert one entry (one LRU node, one byte charge);
//   (h) a single stream larger than the cap is returned but never cached (the cap is strict).

#include "ggml-xdna.h"
#include "xdna-cache.hpp"
#include "xdna_common.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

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

constexpr uint64_t ADDR_A = 0x00007F0000000000ull;
constexpr uint64_t ADDR_B = 0x00007E0000000000ull;
constexpr uint64_t ADDR_C = 0x00007D0000000000ull;

xdna::XdnaKernelShapeKey shape(uint32_t M, uint32_t N, uint32_t K) {
    xdna::XdnaKernelShapeKey k;
    k.wtype    = GGML_TYPE_Q4_K;
    k.M_padded = M;
    k.N_padded = N;
    k.K        = K;
    return k;
}

struct Builder {
    xdna::XdnaDeviceContext dev;
    int                     calls = 0;
    bool                    fail  = false;

    xdna::XdnaT2StreamCache::BuildFn fn(const xdna::XdnaKernelShapeKey & key) {
        return [this, key](xdna::XdnaInstSequence & out, std::string & why) {
            ++calls;
            if (fail) {
                why = "forced failure";
                return false;
            }
            if (!xdna::xdna_build_or_load_sequence(dev, key, out, &why)) {
                return false;
            }
            const xdna::XdnaBdValidationResult v = xdna::xdna_validate_inst_stream(
                out.words.data(), out.words.size(), out.expected_a_bytes, out.expected_b_bytes, out.expected_c_bytes);
            if (!v.ok) {
                why = v.error_msg;
                return false;
            }
            return true;
        };
    }
};

std::vector<uint32_t> reference_patch(const xdna::XdnaInstSequence & s, uint64_t a, uint64_t b, uint64_t c) {
    std::vector<uint32_t> w = s.words;
    xdna::xdna_patch_sequence_addresses(w, s.patches, a, b, c);
    return w;
}

uint64_t ctr(const std::atomic<uint64_t> & a) {
    return a.load();
}

void test_sequence_memo(Builder & bld) {
    std::fprintf(stderr, "[test] sequences are memoized per scope + shape key\n");
    xdna::XdnaT2StreamCache cache;
    const auto k1 = shape(64, 256, 512);
    const auto k2 = shape(64, 256, 1024);

    const uint64_t h0 = ctr(xdna::xdna_counters().t2_seq_hits);
    const uint64_t m0 = ctr(xdna::xdna_counters().t2_seq_misses);
    std::string err;
    const auto s1 = cache.sequence("scope", k1, bld.fn(k1), &err);
    check(s1 != nullptr, "first sequence builds");
    const auto s1b = cache.sequence("scope", k1, bld.fn(k1), &err);
    check(s1b == s1, "second lookup returns the same memoized sequence");
    check(bld.calls == 1, "built exactly once");
    check(ctr(xdna::xdna_counters().t2_seq_hits) - h0 == 1 && ctr(xdna::xdna_counters().t2_seq_misses) - m0 == 1,
          "one hit, one miss counted");

    const auto s2 = cache.sequence("scope", k2, bld.fn(k2), &err);
    check(s2 && s2 != s1 && s2->id != s1->id, "different shape key is a separate entry");
    const auto s3 = cache.sequence("other-scope", k1, bld.fn(k1), &err);
    check(s3 && s3 != s1, "different scope (config / device) is a separate entry");
    check(bld.calls == 3, "three builds for three distinct keys");

    bld.fail = true;
    const int before = bld.calls;
    const auto k3 = shape(64, 256, 2048);
    check(cache.sequence("scope", k3, bld.fn(k3), &err) == nullptr, "failed build returns null");
    check(err == "forced failure", "failure reason is passed through");
    check(cache.sequence("scope", k3, bld.fn(k3), &err) == nullptr && bld.calls == before + 2,
          "a failure is never cached: it is rebuilt every time");
    bld.fail = false;
    check(cache.sequence("scope", k3, bld.fn(k3), &err) != nullptr, "and succeeds once the cause is gone");
}

void test_patched_hit_and_misses(Builder & bld) {
    std::fprintf(stderr, "[test] patched stream: hit is byte-identical, any address change misses\n");
    xdna::XdnaT2StreamCache cache;
    const auto key = shape(64, 256, 512);
    std::string err;
    const auto seq = cache.sequence("scope", key, bld.fn(key), &err);
    check(seq != nullptr, "sequence available");
    if (!seq) {
        return;
    }

    const auto & X = xdna::xdna_counters();
    const uint64_t h0 = ctr(X.t2_stream_hits), m0 = ctr(X.t2_stream_misses);

    const auto p1 = cache.patched(*seq, ADDR_A, ADDR_B, ADDR_C, &err);
    check(p1 != nullptr, "first patch succeeds");
    if (!p1) {
        return;
    }
    check(p1->words == reference_patch(seq->seq, ADDR_A, ADDR_B, ADDR_C), "miss result equals a fresh patch");
    const auto p2 = cache.patched(*seq, ADDR_A, ADDR_B, ADDR_C, &err);
    check(p2 == p1, "same (sequence, A, B, C) hits the cached stream");
    check(p2->words == reference_patch(seq->seq, ADDR_A, ADDR_B, ADDR_C), "hit is byte-identical to a fresh patch");
    check(ctr(X.t2_stream_hits) - h0 == 1 && ctr(X.t2_stream_misses) - m0 == 1, "one hit and one miss counted");

    // The source sequence must not be modified by patching.
    check(seq->seq.words != p1->words, "the memoized source words stay unpatched");

    const uint64_t step = 0x1000;
    const auto pa = cache.patched(*seq, ADDR_A + step, ADDR_B, ADDR_C, &err);
    check(pa && pa != p1 && pa->id != p1->id, "changed A address misses");
    check(pa && pa->words == reference_patch(seq->seq, ADDR_A + step, ADDR_B, ADDR_C), "A-changed stream is correct");
    const auto pb = cache.patched(*seq, ADDR_A, ADDR_B + step, ADDR_C, &err);
    check(pb && pb != p1 && pb->id != p1->id, "changed B address misses");
    check(pb && pb->words == reference_patch(seq->seq, ADDR_A, ADDR_B + step, ADDR_C), "B-changed stream is correct");
    const auto pc = cache.patched(*seq, ADDR_A, ADDR_B, ADDR_C + step, &err);
    check(pc && pc != p1 && pc->id != p1->id, "changed C address misses");
    check(pc && pc->words == reference_patch(seq->seq, ADDR_A, ADDR_B, ADDR_C + step), "C-changed stream is correct");
    check(ctr(X.t2_stream_misses) - m0 == 4, "four misses in total");
    check(cache.patched(*seq, ADDR_A, ADDR_B, ADDR_C, &err) == p1, "the original entry is still cached");

    // A different sequence with identical addresses is a different entry.
    const auto key2 = shape(64, 256, 1024);
    const auto seq2 = cache.sequence("scope", key2, bld.fn(key2), &err);
    const auto q    = seq2 ? cache.patched(*seq2, ADDR_A, ADDR_B, ADDR_C, &err) : nullptr;
    check(q && q != p1 && q->words == reference_patch(seq2->seq, ADDR_A, ADDR_B, ADDR_C),
          "another shape at the same addresses does not reuse the stream");

    // Freed buffers: the next lookup rebuilds, and the result is still correct.
    cache.note_buffer_freed();
    const uint64_t m1 = ctr(X.t2_stream_misses);
    const auto p3 = cache.patched(*seq, ADDR_A, ADDR_B, ADDR_C, &err);
    check(p3 && p3 != p1 && ctr(X.t2_stream_misses) - m1 == 1, "buffer-free notification drops patched streams");
    check(p3 && p3->words == p1->words, "the rebuilt stream is byte-identical");
    check(cache.patched_entries() == 1, "only the rebuilt entry is resident after the drop");
    check(cache.sequence("scope", key, bld.fn(key), &err) == seq, "sequences survive a buffer-free notification");

    cache.clear();
    check(cache.patched_entries() == 0 && cache.seq_entries() == 0, "clear() empties both caches");
}

void test_validator_rejection_not_cached(Builder & bld) {
    std::fprintf(stderr, "[test] a stream the validator rejects is never cached\n");
    xdna::XdnaT2StreamCache cache;
    const auto key = shape(64, 256, 512);
    std::string err;
    const auto seq = cache.sequence("scope", key, bld.fn(key), &err);
    if (!seq) {
        check(false, "sequence available");
        return;
    }
    // Find an A address the validator rejects. If it accepts every candidate, this check is
    // vacuous and skipped.
    uint64_t bad = 0;
    xdna::XdnaBdValidationResult v;
    for (const uint64_t cand : { ADDR_A + 1ull, ADDR_A + 0x20ull, 0ull, 0xFFFF000000000000ull, ~0ull }) {
        const std::vector<uint32_t> w = reference_patch(seq->seq, cand, ADDR_B, ADDR_C);
        v = xdna::xdna_validate_inst_stream(
            w.data(), w.size(), seq->seq.expected_a_bytes, seq->seq.expected_b_bytes, seq->seq.expected_c_bytes);
        if (!v.ok) {
            bad = cand;
            break;
        }
    }
    if (v.ok) {
        std::fprintf(stderr, "  (validator accepts every probe address; rejection check skipped)\n");
        return;
    }
    const auto p = cache.patched(*seq, bad, ADDR_B, ADDR_C, &err);
    check(p == nullptr, "rejected stream returns null");
    check(err == v.error_msg, "the validator's message is reported");
    check(cache.patched_entries() == 0, "nothing was cached");
    const uint64_t m0 = ctr(xdna::xdna_counters().t2_stream_misses);
    check(cache.patched(*seq, bad, ADDR_B, ADDR_C, &err) == nullptr &&
              ctr(xdna::xdna_counters().t2_stream_misses) - m0 == 1,
          "and it is re-validated (a miss) every time");
}

void test_install_tag(Builder & bld) {
    std::fprintf(stderr, "[test] instruction tag: skip only when the slot holds that exact stream\n");
    xdna::XdnaT2StreamCache cache;
    const auto key = shape(64, 256, 512);
    std::string err;
    const auto seq = cache.sequence("scope", key, bld.fn(key), &err);
    if (!seq) {
        check(false, "sequence available");
        return;
    }
    const auto p1 = cache.patched(*seq, ADDR_A, ADDR_B, ADDR_C, &err);
    const auto p2 = cache.patched(*seq, ADDR_A + 0x1000, ADDR_B, ADDR_C, &err);
    if (!p1 || !p2) {
        check(false, "patched streams available");
        return;
    }

    std::vector<uint8_t> bo(p1->words.size() * 4, 0); // stands in for the mapped bo_inst
    int                  writes  = 0;
    uint64_t             t2_tag  = 0;
    std::string          t1_tag  = "/some/bundle.insts.bin";
    auto write = [&](const uint32_t * w, size_t bytes) {
        ++writes;
        std::memcpy(bo.data(), w, bytes);
    };
    const auto bo_equals = [&](const xdna::XdnaT2Patched & p) {
        return std::memcmp(bo.data(), p.words.data(), p.words.size() * 4) == 0;
    };
    const uint64_t k0 = ctr(xdna::xdna_counters().t2_inst_sync_skips);

    check(xdna::xdna_t2_install(t2_tag, t1_tag, *p1, write) && writes == 1, "first install writes");
    check(t1_tag.empty() && t2_tag == p1->id, "T1 tag cleared, T2 tag set");
    check(bo_equals(*p1), "BO holds the stream");
    check(!xdna::xdna_t2_install(t2_tag, t1_tag, *p1, write) && writes == 1, "same stream: write skipped");
    check(ctr(xdna::xdna_counters().t2_inst_sync_skips) - k0 == 1, "skip counted");
    check(xdna::xdna_t2_install(t2_tag, t1_tag, *p2, write) && writes == 2 && bo_equals(*p2),
          "another stream (changed address) is written");
    check(xdna::xdna_t2_install(t2_tag, t1_tag, *p1, write) && writes == 3 && bo_equals(*p1),
          "going back rewrites: only the last stream is remembered");

    // Another writer (T1 / FA / BO reallocation) invalidates the tags.
    t2_tag = 0;
    check(xdna::xdna_t2_install(t2_tag, t1_tag, *p1, write) && writes == 4, "after the tag is cleared it rewrites");

    // A throwing write must not leave a valid-looking tag.
    auto bad_write = [&](const uint32_t *, size_t) { throw std::runtime_error("sync failed"); };
    bool threw = false;
    try {
        xdna::xdna_t2_install(t2_tag, t1_tag, *p2, bad_write);
    } catch (const std::exception &) {
        threw = true;
    }
    check(threw && t2_tag == 0, "a throwing write leaves the tag cleared");
    check(xdna::xdna_t2_install(t2_tag, t1_tag, *p2, write) && writes == 5 && bo_equals(*p2),
          "the retry writes the stream again");
}

void test_disabled(Builder & bld) {
    std::fprintf(stderr, "[test] a disabled cache rebuilds every call and never skips the write\n");
    xdna::XdnaT2StreamCache cache;
    cache.set_enabled(false);
    const auto key = shape(64, 256, 512);
    std::string err;
    const int before = bld.calls;
    const auto a = cache.sequence("scope", key, bld.fn(key), &err);
    const auto b = cache.sequence("scope", key, bld.fn(key), &err);
    check(a && b && a != b && a->id != b->id && bld.calls == before + 2, "sequence rebuilt each call with a fresh id");
    check(a && b && a->seq.words == b->seq.words, "rebuilt sequences are identical");
    const auto p = cache.patched(*a, ADDR_A, ADDR_B, ADDR_C, &err);
    const auto q = cache.patched(*a, ADDR_A, ADDR_B, ADDR_C, &err);
    check(p && q && p != q && p->id != q->id && p->words == q->words, "patched stream rebuilt each call, same bytes");
    check(cache.seq_entries() == 0 && cache.patched_entries() == 0, "nothing is stored");

    int         writes = 0;
    uint64_t    t2_tag = 0;
    std::string t1_tag;
    auto        write  = [&](const uint32_t *, size_t) { ++writes; };
    xdna::xdna_t2_install(t2_tag, t1_tag, *p, write);
    xdna::xdna_t2_install(t2_tag, t1_tag, *q, write);
    check(writes == 2, "the tag never skips when the cache is off");
}

void test_bounded_and_threads(Builder & bld) {
    std::fprintf(stderr, "[test] patched cache is byte-bounded; concurrent use is safe\n");
    xdna::XdnaT2StreamCache cache;
    const auto key = shape(64, 256, 512);
    std::string err;
    const auto seq = cache.sequence("scope", key, bld.fn(key), &err);
    if (!seq) {
        check(false, "sequence available");
        return;
    }
    const size_t one      = seq->seq.words.size() * sizeof(uint32_t);
    const size_t n_insert = (80ull * 1024 * 1024) / std::max<size_t>(one, 1) + 64; // > 64 MiB worth
    for (size_t i = 0; i < n_insert; ++i) {
        cache.patched(*seq, ADDR_A + 0x1000ull * i, ADDR_B, ADDR_C, &err);
    }
    check(cache.patched_entries() * one <= 64ull * 1024 * 1024, "resident patched bytes stay within 64 MiB");
    check(cache.patched_entries() > 0 && cache.patched_entries() < n_insert, "old entries were evicted, recent ones kept");
    const uint64_t last_a = ADDR_A + 0x1000ull * (n_insert - 1);
    const uint64_t h0     = ctr(xdna::xdna_counters().t2_stream_hits);
    check(cache.patched(*seq, last_a, ADDR_B, ADDR_C, &err) != nullptr &&
              ctr(xdna::xdna_counters().t2_stream_hits) - h0 == 1,
          "the most recent entry is still a hit");

    std::atomic<int>         bad{ 0 };
    std::vector<std::thread> ts;
    const std::vector<uint32_t> ref = reference_patch(seq->seq, ADDR_A, ADDR_B, ADDR_C);
    for (int t = 0; t < 4; ++t) {
        ts.emplace_back([&, t]() {
            for (int i = 0; i < 2000; ++i) {
                if (t == 0 && i % 50 == 0) {
                    cache.note_buffer_freed();
                }
                std::string e;
                const auto  p = cache.patched(*seq, ADDR_A, ADDR_B, ADDR_C, &e);
                if (!p || p->words != ref) {
                    bad.fetch_add(1);
                }
            }
        });
    }
    for (auto & th : ts) {
        th.join();
    }
    check(bad.load() == 0, "concurrent patched() always returns the correct stream");
    check(cache.invariants_ok(), "cache bookkeeping consistent after the threaded run");
}

// Spin barrier: releases all threads at (nearly) the same instant, so they miss on one key together.
struct SpinBarrier {
    explicit SpinBarrier(int n) : n_(n) {}
    void wait() {
        const int gen = gen_.load(std::memory_order_acquire);
        if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_) {
            arrived_.store(0, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_acq_rel);
        } else {
            while (gen_.load(std::memory_order_acquire) == gen) {
                std::this_thread::yield();
            }
        }
    }

private:
    const int        n_;
    std::atomic<int> arrived_{ 0 };
    std::atomic<int> gen_{ 0 };
};

void test_concurrent_misses(Builder & bld) {
    std::fprintf(stderr, "[test] concurrent misses on the same key insert exactly one entry\n");
    const auto key = shape(64, 256, 512);
    std::string err;
    size_t      one = 0;
    {
        xdna::XdnaT2StreamCache probe;
        const auto s = probe.sequence("scope", key, bld.fn(key), &err);
        if (!s) {
            check(false, "sequence available");
            return;
        }
        one = s->seq.words.size() * sizeof(uint32_t);
    }
    constexpr int THREADS = 8;
    constexpr int ROUNDS  = 1500;
    const size_t  cap     = 3 * one + one / 2; // room for 3 streams: constant eviction pressure
    xdna::XdnaT2StreamCache cache(cap);
    const auto seq = cache.sequence("scope", key, bld.fn(key), &err);
    if (!seq) {
        check(false, "sequence available (small cap)");
        return;
    }

    SpinBarrier       bar(THREADS);
    std::atomic<int>  bad{ 0 };
    std::atomic<int>  inv_bad{ 0 };
    std::atomic<int>  cap_bad{ 0 };
    std::vector<std::thread> ts;
    for (int t = 0; t < THREADS; ++t) {
        ts.emplace_back([&, t]() {
            for (int r = 0; r < ROUNDS; ++r) {
                // Even threads share one fresh key, odd threads another: same-key and
                // different-key misses race in every round.
                const uint64_t a = ADDR_A + 0x1000ull * (2 * r + (t & 1));
                bar.wait();
                const auto p = cache.patched(*seq, a, ADDR_B, ADDR_C, nullptr);
                if (!p || p->words != reference_patch(seq->seq, a, ADDR_B, ADDR_C)) {
                    bad.fetch_add(1);
                }
                bar.wait();
                if (t == 0) { // quiescent point: every other thread is parked at the barrier above
                    if (!cache.invariants_ok()) {
                        inv_bad.fetch_add(1);
                    }
                    if (cache.patched_bytes() > cap) {
                        cap_bad.fetch_add(1);
                    }
                    if (r % 97 == 0) {
                        cache.note_buffer_freed();
                    }
                }
            }
        });
    }
    for (auto & th : ts) {
        th.join();
    }
    check(bad.load() == 0, "every concurrent miss returned the correct patched stream");
    check(inv_bad.load() == 0, "one LRU node per map entry and bytes_ == sum, after every round");
    check(cap_bad.load() == 0, "resident bytes never exceed the cap");
    check(cache.patched_entries() <= 3, "at most 3 streams resident at the 3.5-stream cap");
}

void test_oversized_stream(Builder & bld) {
    std::fprintf(stderr, "[test] a single stream larger than the cap is never cached\n");
    const auto key = shape(64, 256, 512);
    std::string err;
    size_t      one = 0;
    {
        xdna::XdnaT2StreamCache probe;
        const auto s = probe.sequence("scope", key, bld.fn(key), &err);
        if (!s) {
            check(false, "sequence available");
            return;
        }
        one = s->seq.words.size() * sizeof(uint32_t);
    }
    {
        xdna::XdnaT2StreamCache cache(one - 1); // every stream is oversized
        const auto seq = cache.sequence("scope", key, bld.fn(key), &err);
        const std::vector<uint32_t> ref = reference_patch(seq->seq, ADDR_A, ADDR_B, ADDR_C);
        const uint64_t m0 = ctr(xdna::xdna_counters().t2_stream_misses);
        const auto p1 = cache.patched(*seq, ADDR_A, ADDR_B, ADDR_C, &err);
        const auto p2 = cache.patched(*seq, ADDR_A, ADDR_B, ADDR_C, &err);
        check(p1 && p2 && p1->words == ref && p2->words == ref, "oversized stream is still returned, correct");
        check(cache.patched_entries() == 0 && cache.patched_bytes() == 0, "oversized stream is not resident");
        check(ctr(xdna::xdna_counters().t2_stream_misses) - m0 == 2, "oversized stream misses every time");
        check(p1->id != 0 && p2->id != 0 && p1->id != p2->id, "each uncached stream gets a fresh nonzero id");
        check(cache.invariants_ok(), "bookkeeping consistent");
    }
    {
        xdna::XdnaT2StreamCache cache(one); // exactly one stream fits; equal-to-cap is cached
        const auto seq = cache.sequence("scope", key, bld.fn(key), &err);
        cache.patched(*seq, ADDR_A, ADDR_B, ADDR_C, &err);
        check(cache.patched_entries() == 1 && cache.patched_bytes() == one, "a stream equal to the cap is cached");
        cache.patched(*seq, ADDR_A + 0x1000, ADDR_B, ADDR_C, &err);
        check(cache.patched_entries() == 1 && cache.patched_bytes() == one, "the next stream evicts the first");
        check(cache.invariants_ok(), "bookkeeping consistent at cap == one stream");
    }
    {
        // An oversized stream must not flush a populated cache.
        xdna::XdnaT2StreamCache probe;
        auto big_key = shape(64, 256, 512);
        size_t big_sz = 0;
        for (const auto & cand : { shape(512, 256, 512), shape(64, 1024, 512), shape(512, 1024, 1024), shape(1024, 2048, 2048) }) {
            const auto b = probe.sequence("scope", cand, bld.fn(cand), &err);
            const size_t sz = b ? b->seq.words.size() * sizeof(uint32_t) : 0;
            std::fprintf(stderr, "  candidate M=%u N=%u K=%u: %zu bytes (small: %zu)\n", cand.M_padded, cand.N_padded, cand.K, sz, one);
            if (sz > big_sz) {
                big_sz  = sz;
                big_key = cand;
            }
        }
        if (big_sz > 2 * one) {
            xdna::XdnaT2StreamCache cache(2 * one);
            const auto small = cache.sequence("scope", key, bld.fn(key), &err);
            const auto large = cache.sequence("scope", big_key, bld.fn(big_key), &err);
            cache.patched(*small, ADDR_A, ADDR_B, ADDR_C, &err);
            cache.patched(*small, ADDR_A + 0x1000, ADDR_B, ADDR_C, &err);
            const auto lp = cache.patched(*large, ADDR_A, ADDR_B, ADDR_C, &err);
            check(lp != nullptr, "oversized stream returned");
            check(cache.patched_entries() == 2 && cache.patched_bytes() == 2 * one,
                  "an oversized stream does not evict the resident streams");
            check(cache.invariants_ok(), "bookkeeping consistent");
        } else {
            std::fprintf(stderr, "  (skipped: no candidate shape yields a stream larger than 2 small streams)\n");
        }
    }
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / ("xdna_t2_cache_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::create_directories(tmp, ec);
    ::setenv("GGML_XDNA_CACHE_DIR", tmp.c_str(), 1);
    ::unsetenv("GGML_XDNA_XCLBIN_DIR");
    xdna::XdnaConfig::reload_from_env();

    Builder bld;
    bld.dev.num_cols = 8;
    test_sequence_memo(bld);
    test_patched_hit_and_misses(bld);
    test_validator_rejection_not_cached(bld);
    test_install_tag(bld);
    test_disabled(bld);
    test_bounded_and_threads(bld);
    test_concurrent_misses(bld);
    test_oversized_stream(bld);

    fs::remove_all(tmp, ec);
    std::fprintf(stderr, "\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
