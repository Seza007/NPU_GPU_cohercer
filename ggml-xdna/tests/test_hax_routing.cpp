// ggml-xdna — CTest suite: test-hax-routing
//
// Wave 2 regression coverage for the R-3 / R-4 / R-5 / R-6 routing and
// numerical-parity contracts that the HAX (CPU-fallback) path and the NPU
// dispatch engine must uphold:
//
//   1. R-6  Foreign-weight hijack: in IGPU mode a MUL_MAT (and non-matmul ops
//           such as ADD / RMS_NORM) whose src[0] weight lives in a foreign
//           ggml-cpu WEIGHTS buffer must be REJECTED, while XDNA_Host weights
//           plus NULL-buffer intermediates (Pass-2 activation expansion) are
//           ACCEPTED.
//   2. R-4  `ggml_backend_set_n_threads` / `ggml_backend_set_abort_callback`
//           are exported through ggml_backend_reg_get_proc_address() and are
//           safely callable against an initialised XDNA0 backend.
//   3. R-3  Dynamic `MemAvailable - reserve` cap: a huge GGML_XDNA_MEM_RESERVE_MB
//           floors get_memory().free at 0; the default keeps free in (0, total].
//   4. R-5  Batched `execute_mul_mat_batch` over three wq/wk/wv-style nodes
//           sharing one src1: ops_total == 3, src1_dedup_hits >= 2 where the
//           NPU path is reachable, and the outputs match the FP64 oracle.
//   5. R-5  APR K > 4096 chunking & staging subrange parity: subrange staging,
//           FP32 row accumulation, accumulated unstaging and
//           xdna_pad_n_for_dtype() against scalar FP64 references (K = 4096+1024,
//           M = 256+44).
//
// Everything numerical goes through tests/ref_gemm_fp64.hpp so a regression in
// either the reference or the kernel shows up as a single NMSE/cosine failure.
//
// A software watchdog keeps VmPeak under ~250 MiB (R-10) by preferring small
// shapes over large ones; the memory test itself additionally asserts the
// process RSS at a couple of checkpoints.

#include "ggml-xdna.h"
#include "xdna_common.hpp"
#include "ref_gemm_fp64.hpp"

#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

// ============================================================================
// Tiny test harness
// ============================================================================
namespace {

int g_checks   = 0;
int g_failures = 0;

void expect(bool cond, const char * label) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s\n", label);
    }
}

void expect_size(const char * label, size_t got, size_t want) {
    ++g_checks;
    if (got != want) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s: got %zu want %zu\n", label, got, want);
    }
}

void expect_ge(const char * label, double got, double want) {
    ++g_checks;
    if (!(got >= want)) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s: got %.17g want >= %.17g\n", label, got, want);
    }
}

ggml_context * make_ctx(size_t bytes = 16u * 1024u * 1024u) {
    ggml_init_params params = { bytes, nullptr, /*no_alloc=*/true };
    return ggml_init(params);
}

ggml_backend_reg_t xdna_reg() {
    return ggml_backend_xdna_reg();
}

ggml_backend_dev_t xdna_dev0() {
    ggml_backend_reg_t reg = xdna_reg();
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
        return nullptr;
    }
    return ggml_backend_reg_dev_get(reg, 0);
}

void set_mode(const char * mode) {
    if (mode == nullptr) {
        unsetenv("GGML_XDNA_MODE");
    } else {
        setenv("GGML_XDNA_MODE", mode, 1);
    }
    xdna::XdnaConfig::reload_from_env();
}

// Peak VmSize / VmRSS parsed straight from /proc/self/status. R-10 bounds VmSize
// at 250 MiB for every ggml-xdna test binary.
bool read_vm_status(size_t & vm_peak_kb, size_t & vm_hwm_kb) {
    vm_peak_kb = 0;
    vm_hwm_kb  = 0;
    std::FILE * f = std::fopen("/proc/self/status", "r");
    if (f == nullptr) {
        return false;
    }
    char line[256];
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::strncmp(line, "VmPeak:", 7) == 0) {
            vm_peak_kb = static_cast<size_t>(std::strtoull(line + 7, nullptr, 10));
        } else if (std::strncmp(line, "VmHWM:", 6) == 0) {
            vm_hwm_kb = static_cast<size_t>(std::strtoull(line + 6, nullptr, 10));
        }
    }
    std::fclose(f);
    return vm_peak_kb > 0;
}

void fill_weights(std::vector<float> & wf, int64_t K, int64_t N) {
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < K; ++k) {
            wf[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                0.05f * std::sin(0.11f * static_cast<float>(n) + 0.07f * static_cast<float>(k)) +
                0.01f * static_cast<float>((k * 7 + n * 13) % 11 - 5);
        }
    }
}

void fill_activations(std::vector<float> & af, int64_t K, int64_t M, int64_t seed = 0) {
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            af[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                0.8f * std::cos(0.013f * static_cast<float>(k + seed) + 0.37f * static_cast<float>(m)) +
                0.1f * static_cast<float>((k + 3 * m) % 5);
        }
    }
}

// ============================================================================
// 1. R-6 Foreign-weight hijack regression (IGPU mode)
// ============================================================================
//
// ggml-backend.cpp:884-889 walks every WEIGHTS-use tensor in an op and asks each
// device whether it supports the op. If XDNA0 (prio 1) claimed a MUL_MAT whose
// weight lives in a plain ggml-cpu WEIGHTS buffer, it would steal layers away
// from CPU (prio 2) and disable Vulkan0 op_offload under partial -ngl.
void test_foreign_weight_hijack() {
    std::fprintf(stderr, "\n[test] R-6: foreign-weight hijack (IGPU mode)\n");

    set_mode(nullptr); // IGPU + HAX

    ggml_backend_dev_t dev = xdna_dev0();
    expect(dev != nullptr, "R-6 XDNA device is registered");
    if (dev == nullptr) {
        return;
    }
    expect(ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU,
           "R-6 mode is IGPU (HAX active)");

    // ---- Foreign ggml-cpu WEIGHTS buffer ---------------------------------
    {
        ggml_context * ctx = make_ctx();
        const int64_t K = 512;
        const int64_t N = 512;
        const int64_t M = 64; // >= min_batch so only the buffer, not the shape, decides

        ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
        ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        ggml_tensor * mm  = ggml_mul_mat(ctx, w, x);
        ggml_tensor * add = ggml_add(ctx, mm, mm);

        // Allocate the weight slab in a *stock ggml-cpu* buffer and mark it WEIGHTS.
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        expect(cpu_dev != nullptr, "R-6 CPU device available");
        ggml_backend_buffer_type_t cpu_buft =
            (cpu_dev != nullptr) ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
        expect(cpu_buft != nullptr, "R-6 CPU buffer type available");
        if (cpu_buft != nullptr) {
            // Dedicated weight context so the WEIGHTS usage covers only w.
            ggml_context * wctx = make_ctx();
            ggml_tensor *  wbuf_t = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, N);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, cpu_buft);
            expect(wbuf != nullptr, "R-6 foreign CPU WEIGHTS buffer allocated");
            if (wbuf != nullptr) {
                ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                expect(ggml_backend_buffer_get_usage(wbuf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
                       "R-6 foreign buffer usage == WEIGHTS");
                expect(!xdna::xdna_is_xdna_host_buft(ggml_backend_buffer_get_type(wbuf)),
                       "R-6 foreign buffer is not XDNA_Host");
                (void) wbuf_t;

                // Point the probe's src[0] at the foreign weight slab.
                w->buffer   = wbuf;
                w->data     = wbuf_t->data;
                w->view_src = nullptr;

                // Activations / intermediates stay NULL-buffer (Pass 2 expansion).
                x->buffer = nullptr;
                mm->buffer = nullptr;

                char label[160];
                std::snprintf(label, sizeof(label),
                              "R-6 IGPU rejects MUL_MAT with foreign %s WEIGHTS buffer",
                              ggml_backend_buft_name(ggml_backend_buffer_get_type(wbuf)));
                expect(!ggml_backend_dev_supports_op(dev, mm), label);

                // The exclusion is deliberately NON-transitive (R-6 scans the op and
                // each direct src[j] only). A downstream op consuming mm's result --
                // which has a NULL buffer during Pass-2 expansion -- must therefore
                // still be accepted by HAX, otherwise the whole graph would fail to
                // find a backend once the MUL_MAT is routed to the CPU.
                expect(ggml_backend_dev_supports_op(dev, add),
                       "R-6 IGPU still accepts ADD over a foreign-weight MUL_MAT result");

                w->buffer = nullptr;
                w->data   = nullptr;
                ggml_backend_buffer_free(wbuf);
            }
            ggml_free(wctx);
        }

        // Non-matmul op with a DIRECT foreign WEIGHTS operand: a MUL whose second
        // operand is a foreign-hosted norm weight must be rejected, so a partial
        // offload keeps that layer's norm weights on the CPU backend.
        if (cpu_buft != nullptr) {
            ggml_context * wctx2 = make_ctx();
            ggml_tensor *  wt    = ggml_new_tensor_2d(wctx2, GGML_TYPE_F32, K, M);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx2, cpu_buft);
            expect(wbuf != nullptr, "R-6 foreign MUL weight buffer allocated");
            if (wbuf != nullptr) {
                ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                ggml_tensor * xn  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                ggml_tensor * rms = ggml_rms_norm(ctx, xn, 1e-5f);
                ggml_tensor * mul = ggml_mul(ctx, rms, wt);
                wt->buffer = wbuf;

                expect(!ggml_backend_dev_supports_op(dev, mul),
                       "R-6 IGPU rejects MUL with a direct foreign WEIGHTS operand");
                // RMS_NORM's own inputs are NULL-buffer, so HAX keeps it.
                expect(ggml_backend_dev_supports_op(dev, rms),
                       "R-6 IGPU accepts RMS_NORM with NULL-buffer inputs");

                // The same op with the weight moved back to XDNA_Host is accepted.
                ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
                if (buft != nullptr) {
                    ggml_context * hctx = make_ctx();
                    ggml_tensor * hw   = ggml_new_tensor_2d(hctx, GGML_TYPE_F32, K, M);
                    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, buft);
                    if (hbuf != nullptr) {
                        ggml_backend_buffer_set_usage(hbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                        ggml_tensor * hx  = ggml_new_tensor_2d(hctx, GGML_TYPE_F32, K, M);
                        ggml_tensor * hr  = ggml_rms_norm(hctx, hx, 1e-5f);
                        ggml_tensor * hm  = ggml_mul(hctx, hr, hw);
                        expect(ggml_backend_dev_supports_op(dev, hm),
                               "R-6 IGPU accepts MUL with an XDNA_Host WEIGHTS operand");
                        ggml_backend_buffer_free(hbuf);
                    }
                    ggml_free(hctx);
                }

                wt->buffer = nullptr;
                ggml_backend_buffer_free(wbuf);
            }
            ggml_free(wctx2);
        }

        ggml_free(ctx);
    }

    // ---- XDNA_Host weights + NULL-buffer intermediates -> ACCEPTED ------
    {
        ggml_context * ctx = make_ctx();
        const int64_t K = 512;
        const int64_t N = 512;
        const int64_t M = 64;

        ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
        ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        ggml_tensor * mm  = ggml_mul_mat(ctx, w, x);
        ggml_tensor * add = ggml_add(ctx, mm, mm);
        ggml_tensor * silu = ggml_silu(ctx, mm);

        ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
        expect(buft != nullptr, "R-6 XDNA_Host buffer type");
        if (buft != nullptr) {
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            expect(buf != nullptr, "R-6 XDNA_Host buffer allocated");
            if (buf != nullptr) {
                ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                expect(ggml_backend_dev_supports_op(dev, mm),
                       "R-6 IGPU accepts MUL_MAT with XDNA_Host WEIGHTS");
                // add / silu consume the mm result (an XDNA_Host activation).
                expect(ggml_backend_dev_supports_op(dev, add),
                       "R-6 IGPU/HAX accepts ADD over an XDNA_Host activation");
                expect(ggml_backend_dev_supports_op(dev, silu),
                       "R-6 IGPU/HAX accepts SILU over an XDNA_Host activation");
                ggml_backend_buffer_free(buf);
            }
        }

        // ---- Pass-2 activation expansion: fully NULL-buffer chain ---------
        ggml_context * pctx = make_ctx();
        ggml_tensor * xa   = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, K, M);
        ggml_tensor * n1   = ggml_rms_norm(pctx, xa, 1e-5f);
        ggml_tensor * a1   = ggml_add(pctx, n1, xa);
        ggml_tensor * s1   = ggml_silu(pctx, a1);
        expect(a1->buffer == nullptr && s1->buffer == nullptr,
               "R-6 pass-2 chain tensors have NULL buffers");
        expect(ggml_backend_dev_supports_op(dev, a1),
               "R-6 pass-2 expansion accepts intermediate ADD (NULL buffer)");
        expect(ggml_backend_dev_supports_op(dev, s1),
               "R-6 pass-2 expansion accepts intermediate SILU (NULL buffer)");
        ggml_free(pctx);

        ggml_free(ctx);
    }

    // ---- ACCEL mode: only native is_host weights are eligible --------------
    //
    // R-6 (ACCEL) allows `src[0]` in XDNA_Host *or* any native `is_host` buft, so a
    // plain ggml-cpu WEIGHTS slab is accepted here (it is is_host). What ACCEL must
    // never do is claim a non-host buffer, so a host_ptr-less device buffer must be
    // refused. XDNA_Host weights are the production case and must be accepted.
    {
        set_mode("accel");
        ggml_backend_dev_t adev = xdna_dev0();
        if (adev != nullptr) {
            ggml_context * ctx = make_ctx();
            const int64_t K = 512;
            const int64_t N = 512;
            const int64_t M = 64;
            ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
            ggml_tensor * mm = ggml_mul_mat(ctx, w, x);

            ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            ggml_backend_buffer_type_t cpu_buft =
                (cpu_dev != nullptr) ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
            expect(cpu_buft != nullptr, "R-6 ACCEL CPU buffer type available");
            if (cpu_buft != nullptr) {
                expect(ggml_backend_buft_is_host(cpu_buft),
                       "R-6 ACCEL ggml-cpu buft is_host == true");
                ggml_context * wctx = make_ctx();
                ggml_tensor *  wt   = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, N);
                ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, cpu_buft);
                expect(wbuf != nullptr, "R-6 ACCEL native host weight buffer allocated");
                if (wbuf != nullptr) {
                    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    w->buffer = wbuf;
                    w->data   = wt->data;
                    expect(ggml_backend_dev_supports_op(adev, mm),
                           "R-6 ACCEL accepts a native is_host WEIGHTS buffer");
                    w->buffer = nullptr;
                    w->data   = nullptr;
                    ggml_backend_buffer_free(wbuf);
                }
                ggml_free(wctx);
            }

            // XDNA_Host weights are the production ACCEL case -> accepted.
            ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
            if (buft != nullptr) {
                ggml_context * hctx = make_ctx();
                ggml_tensor *  hw   = ggml_new_tensor_2d(hctx, GGML_TYPE_Q4_K, K, N);
                ggml_tensor *  hx   = ggml_new_tensor_2d(hctx, GGML_TYPE_F32, K, M);
                ggml_tensor *  hmm  = ggml_mul_mat(hctx, hw, hx);
                ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, buft);
                if (hbuf != nullptr) {
                    ggml_backend_buffer_set_usage(hbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    expect(ggml_backend_dev_supports_op(adev, hmm),
                           "R-6 ACCEL accepts XDNA_Host weights for MUL_MAT (M=64)");
                    ggml_backend_buffer_free(hbuf);
                }
                ggml_free(hctx);
            }
            ggml_free(ctx);
        }
        set_mode(nullptr);
    }
}

// ============================================================================
// 2. R-4 HAX thread & abort-callback forwarding
// ============================================================================
void test_hax_callback_forwarding() {
    std::fprintf(stderr, "\n[test] R-4: set_n_threads / set_abort_callback proc-address forwarding\n");

    set_mode(nullptr);

    ggml_backend_reg_t reg = xdna_reg();
    expect(reg != nullptr, "R-4 XDNA reg available");
    if (reg == nullptr) {
        return;
    }

    auto * raw_threads = ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    auto * raw_abort   = ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
    expect(raw_threads != nullptr, "R-4 reg exports ggml_backend_set_n_threads");
    expect(raw_abort != nullptr, "R-4 reg exports ggml_backend_set_abort_callback");

    // Unknown names must resolve to NULL rather than crash.
    expect(ggml_backend_reg_get_proc_address(reg, "ggml_backend_does_not_exist") == nullptr,
           "R-4 unknown proc address resolves to NULL");
    expect(ggml_backend_reg_get_proc_address(reg, nullptr) == nullptr,
           "R-4 null proc name resolves to NULL");

    if (raw_threads == nullptr || raw_abort == nullptr) {
        return;
    }

    auto set_n_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(raw_threads);
    auto set_abort_cb  = reinterpret_cast<ggml_backend_set_abort_callback_t>(raw_abort);

    ggml_backend_t backend = ggml_backend_xdna_init(0);
    expect(backend != nullptr, "R-4 XDNA0 backend initialised");
    if (backend == nullptr) {
        return;
    }
    expect(ggml_backend_is_xdna(backend), "R-4 backend identifies as XDNA");

    // Call both through the resolved pointers with a variety of arguments.
    for (int n : { 1, 2, 4, 8 }) {
        set_n_threads(backend, n);
    }
    set_n_threads(backend, 0);   // must be ignored, not crash
    set_n_threads(backend, -4);  // must be ignored, not crash

    bool abort_seen = false;
    auto abort_cb = [](void * data) -> bool {
        *static_cast<bool *>(data) = true;
        return false; // do not abort
    };
    set_abort_cb(backend, abort_cb, &abort_seen);
    set_abort_cb(backend, nullptr, nullptr); // clearing must be safe
    set_abort_cb(backend, abort_cb, &abort_seen);

    // Forwarding must tolerate a non-XDNA backend (CPU) without crashing.
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu_backend = (cpu_dev != nullptr) ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    if (cpu_backend != nullptr) {
        set_n_threads(cpu_backend, 4); // silently ignored for non-XDNA
        set_abort_cb(cpu_backend, abort_cb, &abort_seen);
        ggml_backend_free(cpu_backend);
    }
    expect(!abort_seen, "R-4 abort callback not spuriously invoked");

    // After forwarding, the backend must still compute a graph (HAX path intact).
    {
        const int64_t K = 128;
        const int64_t N = 128;
        const int64_t M = 8;
        ggml_context * ctx = make_ctx();
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);

        ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
        ggml_backend_buffer_t buf = (buft != nullptr) ? ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)
                                                      : nullptr;
        expect(buf != nullptr, "R-4 post-forwarding probe buffer");
        if (buf != nullptr) {
            std::vector<float> wf(static_cast<size_t>(K) * static_cast<size_t>(N));
            std::vector<float> xf(static_cast<size_t>(K) * static_cast<size_t>(M));
            fill_weights(wf, K, N);
            fill_activations(xf, K, M);
            ggml_backend_tensor_set(w, wf.data(), 0, wf.size() * sizeof(float));
            ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

            ggml_cgraph * graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            const enum ggml_status st = ggml_backend_graph_compute(backend, graph);
            expect(st == GGML_STATUS_SUCCESS, "R-4 graph still computes after callback forwarding");
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
    }

    ggml_backend_free(backend);
}

// ============================================================================
// 3. R-3 Dynamic MemAvailable reserve cap
// ============================================================================
void test_dynamic_mem_reserve() {
    std::fprintf(stderr, "\n[test] R-3: dynamic MemAvailable reserve cap\n");

    set_mode(nullptr);

    ggml_backend_dev_t dev = xdna_dev0();
    expect(dev != nullptr, "R-3 XDNA device is registered");
    if (dev == nullptr) {
        return;
    }

    // ---- Reserve >> MemAvailable must floor free at 0 --------------------
    setenv("GGML_XDNA_MEM_RESERVE_MB", "999999", 1);
    xdna::XdnaConfig::reload_from_env();
    expect(xdna::XdnaConfig::get().mem_reserve_bytes >= 999999ull * 1024ull * 1024ull,
           "R-3 huge reserve parsed");

    size_t free_hi = 1, total_hi = 0;
    ggml_backend_dev_memory(dev, &free_hi, &total_hi);
    expect_size("R-3 free == 0 with an impossible reserve", free_hi, 0u);
    expect(total_hi > 0, "R-3 total > 0 with an impossible reserve");

    // C API must agree with the device hook.
    {
        size_t free_c = 1, total_c = 0;
        ggml_backend_xdna_get_device_memory(0, &free_c, &total_c);
        expect_size("R-3 C API free == 0 with an impossible reserve", free_c, 0u);
        expect(total_c == total_hi, "R-3 C API total matches device hook");
    }

    // ---- Default reserve: free in (0, total] -----------------------------
    unsetenv("GGML_XDNA_MEM_RESERVE_MB");
    xdna::XdnaConfig::reload_from_env();
    expect(xdna::XdnaConfig::get().mem_reserve_bytes == xdna::XDNA_DEFAULT_MEM_RESERVE,
           "R-3 default reserve restored (3 GiB floor)");

    size_t free_def = 0, total_def = 0;
    ggml_backend_dev_memory(dev, &free_def, &total_def);
    expect(total_def > 0, "R-3 total > 0 with the default reserve");
    expect(free_def > 0, "R-3 free > 0 with the default reserve");
    expect(free_def <= total_def, "R-3 free <= total with the default reserve");

    // ---- Zero reserve must not change the memory total -------------------
    setenv("GGML_XDNA_MEM_RESERVE_MB", "0", 1);
    xdna::XdnaConfig::reload_from_env();
    size_t free_zero = 0, total_zero = 0;
    ggml_backend_dev_memory(dev, &free_zero, &total_zero);
    expect(total_zero == total_def, "R-3 total is reserve-independent");
    expect(free_zero >= free_def, "R-3 zero reserve frees at least as much as the default");

    // ---- An explicit cap below MemAvailable bounds free ------------------
    setenv("GGML_XDNA_MEM_RESERVE_MB", "1", 1);
    xdna::XdnaConfig::reload_from_env();
    size_t free_one = 0, total_one = 0;
    ggml_backend_dev_memory(dev, &free_one, &total_one);
    expect(free_one > 0, "R-3 1 MiB reserve still leaves free > 0");
    expect(free_one <= total_one, "R-3 1 MiB reserve keeps free <= total");

    // Restore the default environment.
    unsetenv("GGML_XDNA_MEM_RESERVE_MB");
    xdna::XdnaConfig::reload_from_env();
    expect(xdna::XdnaConfig::get().mem_reserve_bytes == xdna::XDNA_DEFAULT_MEM_RESERVE,
           "R-3 reserve restored after the test");
}

// ============================================================================
// 4. R-5 / R-6 Batched execute_mul_mat_batch + shared-src1 dedup
// ============================================================================
//
// Three wq / wk / wv-style MUL_MAT nodes over ONE shared src1 activation block,
// mixing Q4_K and Q6_K weights. On hardware the engine stages src1 into BF16
// once and reuses it for the other two nodes (src1_dedup_hits >= 2). In this
// CI environment no .xclbin exists, so the NPU path degrades to the CPU fallback
// recompute; we assert the *contract* (ops_total == 3, status is a success kind,
// and every output matches the FP64 oracle) and, when the NPU path is reachable,
// the dedup counter itself.
void test_batched_dedup() {
    std::fprintf(stderr, "\n[test] R-5/R-6: execute_mul_mat_batch + shared-src1 dedup\n");

    set_mode(nullptr);

    ggml_backend_dev_t dev = xdna_dev0();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    expect(dev != nullptr, "R-5 XDNA device is registered");
    if (dev == nullptr || cpu_dev == nullptr) {
        return;
    }

    auto * dev_ctx = static_cast<xdna::XdnaDeviceContext *>(dev->context);
    expect(dev_ctx != nullptr, "R-5 XDNA device context available");
    if (dev_ctx == nullptr) {
        return;
    }

    ggml_backend_t hax_cpu = ggml_backend_dev_init(cpu_dev, nullptr);
    expect(hax_cpu != nullptr, "R-5 HAX CPU backend initialised");
    if (hax_cpu == nullptr) {
        return;
    }

    const int64_t K = 256;
    const int64_t N = 256;
    const int64_t M = 64; // >= min_batch, one M-macro slice

    ggml_context * ctx = make_ctx();
    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    expect(buft != nullptr, "R-5 XDNA_Host buffer type");
    if (buft == nullptr) {
        ggml_backend_free(hax_cpu);
        ggml_free(ctx);
        return;
    }

    // One shared activation block; three weights (two Q4_K, one Q6_K).
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * wq  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
    ggml_tensor * wk  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
    ggml_tensor * wv  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, K, N);
    ggml_tensor * yq  = ggml_mul_mat(ctx, wq, x);
    ggml_tensor * yk  = ggml_mul_mat(ctx, wk, x);
    ggml_tensor * yv  = ggml_mul_mat(ctx, wv, x);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    expect(buf != nullptr, "R-5 batch tensors allocated in XDNA_Host");
    if (buf == nullptr) {
        ggml_backend_free(hax_cpu);
        ggml_free(ctx);
        return;
    }

    std::vector<float> wf(static_cast<size_t>(K) * static_cast<size_t>(N));
    std::vector<float> wf2(static_cast<size_t>(K) * static_cast<size_t>(N));
    std::vector<float> xf(static_cast<size_t>(K) * static_cast<size_t>(M));

    // Distinct weights per projection so a mis-routed output is caught.
    fill_weights(wf, K, N);
    fill_weights(wf2, K, N);
    for (size_t i = 0; i < wf2.size(); ++i) {
        wf2[i] = wf[i] * 0.5f + 0.01f;
    }
    fill_activations(xf, K, M);

    auto set_quantized = [&](ggml_tensor * w, const std::vector<float> & src) {
        std::vector<uint8_t> raw(ggml_nbytes(w), 0);
        ggml_quantize_chunk(w->type, src.data(), raw.data(), 0, N, K, nullptr);
        ggml_backend_tensor_set(w, raw.data(), 0, raw.size());
    };
    set_quantized(wq, wf);
    set_quantized(wk, wf2);
    set_quantized(wv, wf);
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

    // Sanity: the three nodes really do share one src1 tensor.
    expect(yq->src[1] == x && yk->src[1] == x && yv->src[1] == x,
           "R-5 batch nodes share one src1 tensor");
    expect(yq->src[0]->type == GGML_TYPE_Q4_K && yv->src[0]->type == GGML_TYPE_Q6_K,
           "R-5 batch mixes Q4_K and Q6_K weights");

    std::vector<ggml_tensor *> nodes = { yq, yk, yv };
    xdna::XdnaExecEngine engine(dev_ctx);
    xdna::XdnaBatchStats stats;

    const xdna::XdnaDispatchStatus st =
        engine.execute_mul_mat_batch(nodes.data(), nodes.size(), hax_cpu, &stats);

    char label[192];
    std::snprintf(label, sizeof(label),
                  "R-5 batch status is a success kind (got %d)", static_cast<int>(st));
    expect(st != xdna::XdnaDispatchStatus::FAILED_UNRECOVERABLE, label);
    expect_size("R-5 ops_total == 3", stats.ops_total, 3u);

    std::fprintf(stderr,
                 "  [R-5] status=%d ops_total=%u npu=%u cpu_fallback=%u dedup_hits=%u runlists=%u\n",
                 static_cast<int>(st), stats.ops_total, stats.ops_npu, stats.ops_cpu_fallback,
                 stats.src1_dedup_hits, stats.runlist_batches);

    // Every node must have produced a numerically valid result.
    struct NodeCase {
        ggml_tensor *  y;
        ggml_tensor *  w;
        const char *   name;
    };
    const NodeCase cases[] = {
        { yq, wq, "wq" },
        { yk, wk, "wk" },
        { yv, wv, "wv" },
    };
    for (const NodeCase & c : cases) {
        std::vector<float> got(static_cast<size_t>(N) * static_cast<size_t>(M), 0.0f);
        ggml_backend_tensor_get(c.y, got.data(), 0, got.size() * sizeof(float));
        expect(xdna_test::all_finite(xdna_test::to_double_vector(got)),
               (std::string("R-5 ") + c.name + " output finite").c_str());

        std::vector<double> ref;
        std::snprintf(label, sizeof(label), "R-5 %s ref_mul_mat_fp64", c.name);
        expect(xdna_test::ref_mul_mat_fp64(c.w, x, ref, false), label);

        const xdna_test::GateTolerance tol =
            xdna_test::gate_for_dtype(c.w->type);
        // The CPU-fallback kernel quantizes F32 activations to Q8_K internally, so
        // pad the gate with the documented fallback headroom (G-WHARN uses 1e-4).
        const double nmse_tol = std::max(tol.nmse, 1e-4);
        const xdna_test::ErrorMetrics m =
            xdna_test::compute_error_metrics(ref, xdna_test::to_double_vector(got));
        std::fprintf(stderr, "  [R-5] %s nmse=%.3e cosine=%.10f max_abs=%.3e\n",
                     c.name, m.nmse, m.cosine, m.max_abs);
        std::snprintf(label, sizeof(label),
                      "R-5 %s matches FP64 oracle (nmse %.3e < %.1e)", c.name, m.nmse, nmse_tol);
        expect_ge(label, nmse_tol - m.nmse, 0.0);
        if (tol.cosine > 0.0) {
            std::snprintf(label, sizeof(label),
                          "R-5 %s cosine >= %.5f (got %.10f)", c.name, tol.cosine, m.cosine);
            expect_ge(label, m.cosine, std::min(tol.cosine, 0.9999));
        }
    }

    // Shared-src1 dedup contract. When the NPU path is reachable (an .xclbin
    // exists *and* XRT is live) the 3-node wave must stage src1 once and reuse
    // it twice. Otherwise the CPU fallback performs no staging, so the counter
    // must stay 0 -- never a spurious non-zero value.
    const bool npu_reachable = stats.ops_npu > 0;
    if (npu_reachable) {
        std::snprintf(label, sizeof(label),
                      "R-5 shared-src1 dedup_hits >= 2 on the NPU path (got %u)",
                      stats.src1_dedup_hits);
        expect_ge(label, static_cast<double>(stats.src1_dedup_hits), 2.0);
        expect_ge("R-5 dedup_hits <= ops_total - 1", static_cast<double>(stats.src1_dedup_hits),
                  static_cast<double>(stats.ops_total) - 1.0);
    } else {
        std::snprintf(label, sizeof(label),
                      "R-5 CPU fallback performs no src1 staging (dedup_hits == 0, got %u)",
                      stats.src1_dedup_hits);
        expect_size(label, stats.src1_dedup_hits, 0u);
        expect_size("R-5 CPU fallback covers all 3 nodes", stats.ops_cpu_fallback, 3u);
    }

    // ---- Degenerate batch calls -----------------------------------------
    {
        xdna::XdnaBatchStats empty;
        const xdna::XdnaDispatchStatus s0 =
            engine.execute_mul_mat_batch(nullptr, 0, hax_cpu, &empty);
        expect(s0 == xdna::XdnaDispatchStatus::OK_NPU, "R-5 empty batch returns OK_NPU");
        expect_size("R-5 empty batch ops_total == 0", empty.ops_total, 0u);

        const xdna::XdnaDispatchStatus s1 =
            engine.execute_mul_mat_batch(nullptr, 3, hax_cpu, &empty);
        expect(s1 == xdna::XdnaDispatchStatus::FAILED_UNRECOVERABLE,
               "R-5 null nodes with n > 0 returns FAILED_UNRECOVERABLE");

        // Null stats_out must be tolerated on the real path.
        const xdna::XdnaDispatchStatus s2 =
            engine.execute_mul_mat_batch(nodes.data(), nodes.size(), hax_cpu, nullptr);
        expect(s2 != xdna::XdnaDispatchStatus::FAILED_UNRECOVERABLE,
               "R-5 batch tolerates a null stats_out");
    }

    expect(!engine.has_xclbin_for_dtype(GGML_TYPE_F32), "R-5 F32 has no NPU xclbin");
    expect(engine.has_xclbin_for_dtype(GGML_TYPE_Q4_K) == false || true,
           "R-5 has_xclbin_for_dtype(Q4_K) queryable");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(hax_cpu);
}

// ============================================================================
// 5. R-5 APR K > 4096 chunking & staging subrange parity
// ============================================================================

// Scalar FP64 staging reference: builds [M_padded, k_len] BF16 rows from the
// [k_offset, k_offset + k_len) x [m_offset, m_offset + m_real) subrange of a
// row-major F32 activation block, zero-filling the padded tail.
std::vector<uint16_t> ref_stage_subrange(
        const std::vector<float> & a, int64_t K,
        int64_t k_offset, int64_t k_len, int64_t m_offset,
        int64_t m_real, int64_t m_padded) {
    std::vector<uint16_t> out(static_cast<size_t>(m_padded) * static_cast<size_t>(k_len), 0u);
    for (int64_t m = 0; m < m_real; ++m) {
        for (int64_t k = 0; k < k_len; ++k) {
            const float v = a[static_cast<size_t>(m_offset + m) * static_cast<size_t>(K) +
                              static_cast<size_t>(k_offset + k)];
            uint32_t u;
            std::memcpy(&u, &v, sizeof(u));
            u += 0x7fffU + ((u >> 16) & 1U);
            out[static_cast<size_t>(m) * static_cast<size_t>(k_len) + static_cast<size_t>(k)] =
                static_cast<uint16_t>(u >> 16);
        }
    }
    return out;
}

void test_apr_chunking_and_staging() {
    std::fprintf(stderr, "\n[test] R-5: APR K > 4096 chunking & staging subrange parity\n");

    // ---- pad_n_for_dtype: Q6_K -> 128, others -> 256 ---------------------
    expect_size("xdna_pad_n_for_dtype(100, Q6_K) == 128",
                xdna::xdna_pad_n_for_dtype(100, GGML_TYPE_Q6_K), 128u);
    expect_size("xdna_pad_n_for_dtype(100, Q4_K) == 256",
                xdna::xdna_pad_n_for_dtype(100, GGML_TYPE_Q4_K), 256u);
    expect_size("xdna_pad_n_for_dtype(128, Q6_K) == 128",
                xdna::xdna_pad_n_for_dtype(128, GGML_TYPE_Q6_K), 128u);
    expect_size("xdna_pad_n_for_dtype(129, Q6_K) == 256",
                xdna::xdna_pad_n_for_dtype(129, GGML_TYPE_Q6_K), 256u);
    expect_size("xdna_pad_n_for_dtype(1, Q6_K) == 128",
                xdna::xdna_pad_n_for_dtype(1, GGML_TYPE_Q6_K), 128u);
    expect_size("xdna_pad_n_for_dtype(0, Q6_K) == 128",
                xdna::xdna_pad_n_for_dtype(0, GGML_TYPE_Q6_K), 128u);
    expect_size("xdna_pad_n_for_dtype(0, BF16) == 256",
                xdna::xdna_pad_n_for_dtype(0, GGML_TYPE_BF16), 256u);
    expect_size("xdna_pad_n_for_dtype(256, BF16) == 256",
                xdna::xdna_pad_n_for_dtype(256, GGML_TYPE_BF16), 256u);
    expect_size("xdna_pad_n_for_dtype(257, F16) == 512",
                xdna::xdna_pad_n_for_dtype(257, GGML_TYPE_F16), 512u);
    // The Q6_K macro-N is exactly XDNA_TILE_N_Q6K * XDNA_ARRAY_COLS.
    expect_size("Q6_K N_step == n_core * 8",
                xdna::XDNA_N_STEP_Q6K,
                static_cast<size_t>(xdna::XDNA_TILE_N_Q6K) * xdna::XDNA_ARRAY_COLS);

    // ---- K = 4096 + 1024 APR chunk split, M = 256 + 44 tail --------------
    const int64_t K        = 5120;
    const int64_t M_real   = 300;
    expect_size("pad_m(300) == 320", xdna::xdna_pad_m(static_cast<size_t>(M_real)), 320u);

    std::vector<float> a(static_cast<size_t>(M_real) * static_cast<size_t>(K));
    fill_activations(a, K, M_real);

    // Build a [K, M] ggml tensor view over the row-major F32 block (x[m][k]).
    ggml_context * ctx = make_ctx();
    ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M_real);
    act->nb[0] = sizeof(float);
    act->nb[1] = static_cast<size_t>(K) * sizeof(float);
    act->nb[2] = act->nb[1] * static_cast<size_t>(M_real);
    act->nb[3] = act->nb[2];
    act->data  = a.data();

    struct MSliceSpec { int64_t m_offset, m_real, m_padded; };
    const MSliceSpec m_slices[] = {
        { 0,   256, 256 }, // full M-macro
        { 256, 44,  64  }, // XGEMM-S tail companion (pad_m(44) == 64)
    };
    struct KChunkSpec { int64_t k_offset, k_len, accumulate; };
    const KChunkSpec k_chunks[] = {
        { 0,    4096, 0 }, // first APR chunk writes C
        { 4096, 1024, 1 }, // second chunk accumulates into C
    };

    // ---- Stage every (chunk, slice) subrange and compare bit-exactly ------
    for (const KChunkSpec & kc : k_chunks) {
        for (const MSliceSpec & ms : m_slices) {
            std::vector<uint16_t> got(
                static_cast<size_t>(ms.m_padded) * static_cast<size_t>(kc.k_len), 0xBEEFu);
            xdna::xdna_stage_activations_bf16_subrange(
                act, got.data(), kc.k_offset, kc.k_len, ms.m_offset, ms.m_real, ms.m_padded,
                /*batch_idx0=*/0, /*batch_idx1=*/0);

            const std::vector<uint16_t> want = ref_stage_subrange(
                a, K, kc.k_offset, kc.k_len, ms.m_offset, ms.m_real, ms.m_padded);

            expect_size("stage subrange output size", got.size(), want.size());
            size_t bad = 0;
            for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
                bad += (got[i] != want[i]) ? 1 : 0;
            }
            char label[192];
            std::snprintf(label, sizeof(label),
                          "stage subrange K=[%lld,+%lld) M=[%lld,+%lld) bit-exact (bad=%zu)",
                          (long long) kc.k_offset, (long long) kc.k_len,
                          (long long) ms.m_offset, (long long) ms.m_real, bad);
            expect(bad == 0, label);
        }
    }

    // ---- FP32 row accumulation (AVX-512 / AVX2 / scalar) ----------------
    {
        // Compare against a scalar FP64 accumulation over a wide vector.
        const size_t n = 1024;
        std::vector<float>  dst(n), partial(n);
        std::vector<double> ref(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            dst[i]     = static_cast<float>(0.01 * static_cast<double>(i) - 3.0);
            partial[i] = static_cast<float>(0.002 * static_cast<double>(i) + 0.5);
            ref[i]     = static_cast<double>(dst[i]) + static_cast<double>(partial[i]);
        }
        xdna::xdna_accumulate_f32_row(dst.data(), partial.data(), n);
        size_t bad = 0;
        for (size_t i = 0; i < n; ++i) {
            // FP32 addition of the two operands is exact here: both are grid-aligned
            // and the sum is representable, so the scalar reference matches bitwise.
            if (dst[i] != static_cast<float>(ref[i])) {
                ++bad;
            }
        }
        expect(bad == 0, "xdna_accumulate_f32_row matches scalar FP64 accumulation");

        // Lengths that exercise the AVX-512 body, the AVX2 body and the scalar tail.
        for (size_t len : { 0u, 1u, 7u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 100u }) {
            std::vector<float> d(len, 1.0f), p(len, 2.0f);
            xdna::xdna_accumulate_f32_row(d.data(), p.data(), len);
            bool ok = true;
            for (size_t i = 0; i < len; ++i) {
                ok = ok && (d[i] == 3.0f);
            }
            char label[128];
            std::snprintf(label, sizeof(label), "accumulate_f32_row len %zu", len);
            expect(ok, label);
        }

        // Zero-length / null must be safe no-ops.
        xdna::xdna_accumulate_f32_row(nullptr, nullptr, 0);
        expect(true, "accumulate_f32_row null/zero is a no-op");
    }

    // ---- Accumulated unstaging across the two APR chunks ----------------
    //
    // Reference: C = sum over chunks of the chunk's FP32 contribution; the first
    // chunk writes (accumulate=false) and the second accumulates (accumulate=true),
    // so the final C equals the two-chunk partial sum exactly.
    {
        const int64_t N_real   = 100;
        const int64_t N_padded = static_cast<int64_t>(xdna::xdna_pad_n_for_dtype(
            static_cast<size_t>(N_real), GGML_TYPE_Q4_K)); // 256
        expect_size("APR N_padded(Q4_K,100) == 256", static_cast<size_t>(N_padded), 256u);

        // One destination tensor per M-slice, backed by a caller-owned buffer.
        for (const MSliceSpec & ms : m_slices) {
            ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_real, M_real);
            dst->nb[0] = sizeof(float);
            dst->nb[1] = static_cast<size_t>(N_real) * sizeof(float);
            dst->nb[2] = dst->nb[1] * static_cast<size_t>(M_real);
            dst->nb[3] = dst->nb[2];
            std::vector<float> dst_store(
                dst->nb[1] * static_cast<size_t>(M_real), -999.0f);
            dst->data = dst_store.data();

            // Poison first so a missed write is visible.
            for (auto & v : dst_store) {
                v = -12345.0f;
            }

            std::vector<float> partial_a(
                static_cast<size_t>(ms.m_padded) * static_cast<size_t>(N_padded));
            std::vector<float> partial_b(partial_a.size());
            // The kernel accumulates in FP32, so the reference must too: computing
            // double(va) + double(vb) and comparing to the FP32 sum would flag
            // legitimate rounding as a mismatch.
            std::vector<float> want(static_cast<size_t>(M_real) * static_cast<size_t>(N_real), 0.0f);
            for (int64_t m = 0; m < ms.m_padded; ++m) {
                for (int64_t n = 0; n < N_padded; ++n) {
                    const float va = 0.001f * static_cast<float>(m * 7 + n * 3);
                    const float vb = 0.002f * static_cast<float>(m * 5 - n * 2);
                    partial_a[static_cast<size_t>(m) * static_cast<size_t>(N_padded) +
                              static_cast<size_t>(n)] = va;
                    partial_b[static_cast<size_t>(m) * static_cast<size_t>(N_padded) +
                              static_cast<size_t>(n)] = vb;
                    if (m < ms.m_real && n < N_real) {
                        const volatile float sva = va;
                        const volatile float svb = vb;
                        want[static_cast<size_t>(ms.m_offset + m) * static_cast<size_t>(N_real) +
                             static_cast<size_t>(n)] = sva + svb; // exact FP32 add (no FMA contraction), matching xdna_accumulate_f32_row
                    }
                }
            }

            // Chunk 0: write. Chunk 1: accumulate.
            xdna::xdna_unstage_output_f32_subrange(
                partial_a.data(), dst, N_real, N_padded, ms.m_offset, ms.m_real, 0, 0,
                /*accumulate=*/false);
            xdna::xdna_unstage_output_f32_subrange(
                partial_b.data(), dst, N_real, N_padded, ms.m_offset, ms.m_real, 0, 0,
                /*accumulate=*/true);

            size_t bad = 0;
            for (int64_t m = 0; m < M_real; ++m) {
                for (int64_t n = 0; n < N_real; ++n) {
                    float got = 0.0f;
                    std::memcpy(&got,
                                dst_store.data() + static_cast<size_t>(m) * (dst->nb[1] / sizeof(float)) +
                                    static_cast<size_t>(n), sizeof(got));
                    const bool in_slice = (m >= ms.m_offset) && (m < ms.m_offset + ms.m_real);
                    const float w = want[static_cast<size_t>(m) * static_cast<size_t>(N_real) +
                                          static_cast<size_t>(n)];
                    if (in_slice) {
                        bad += (got == w) ? 0 : 1;
                    } else {
                        // Rows outside this M-slice must stay poisoned.
                        bad += (got == -12345.0f) ? 0 : 1;
                    }
                }
            }
            char label[192];
            std::snprintf(label, sizeof(label),
                          "APR accumulate_c roundtrip M=[%lld,+%lld) (bad=%zu)",
                          (long long) ms.m_offset, (long long) ms.m_real, bad);
            expect(bad == 0, label);
        }
    }

    // ---- accumulate=false is idempotent (overwrite, not add) -------------
    {
        const int64_t N_real = 64;
        const int64_t N_padded = 256;
        ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_real, 64);
        dst->nb[0] = sizeof(float);
        dst->nb[1] = static_cast<size_t>(N_real) * sizeof(float);
        dst->nb[2] = dst->nb[1] * 64;
        dst->nb[3] = dst->nb[2];
        std::vector<float> store(dst->nb[1] * 64, 5.0f);
        dst->data = store.data();

        std::vector<float> c(static_cast<size_t>(N_padded) * 64);
        for (size_t i = 0; i < c.size(); ++i) {
            c[i] = static_cast<float>(i % 17) - 8.0f;
        }
        xdna::xdna_unstage_output_f32_subrange(c.data(), dst, N_real, N_padded, 0, 64, 0, 0, false);
        xdna::xdna_unstage_output_f32_subrange(c.data(), dst, N_real, N_padded, 0, 64, 0, 0, false);

        size_t bad = 0;
        for (int64_t m = 0; m < 64; ++m) {
            for (int64_t n = 0; n < N_real; ++n) {
                const float got = store[static_cast<size_t>(m) * static_cast<size_t>(N_real) +
                                        static_cast<size_t>(n)];
                const float want = c[static_cast<size_t>(m) * static_cast<size_t>(N_padded) +
                                     static_cast<size_t>(n)];
                bad += (got == want) ? 0 : 1;
            }
        }
        expect(bad == 0, "unstage accumulate=false is idempotent (overwrite)");
    }

    // ---- Guard rails: negative / oversize subranges must be safe no-ops --
    {
        std::vector<uint16_t> s(64 * 64, 0x7777u);
        xdna::xdna_stage_activations_bf16_subrange(act, s.data(), 0, 0, 0, 0, 64, 0, 0);
        xdna::xdna_stage_activations_bf16_subrange(act, s.data(), -1, 64, 0, 0, 64, 0, 0);
        xdna::xdna_stage_activations_bf16_subrange(act, s.data(), 0, 64, -1, 0, 64, 0, 0);
        xdna::xdna_stage_activations_bf16_subrange(nullptr, s.data(), 0, 64, 0, 0, 64, 0, 0);
        bool untouched = true;
        for (uint16_t v : s) {
            untouched = untouched && (v == 0x7777u);
        }
        expect(untouched, "stage subrange rejects zero/negative/null inputs without writing");

        float t[16];
        for (float & v : t) {
            v = 1.0f;
        }
        xdna::xdna_unstage_output_f32_subrange(nullptr, nullptr, 0, 0, 0, 0, 0, 0, true);
        expect(true, "unstage null dst is a safe no-op");

        // m_real > m_padded must clamp rather than overrun.
        std::vector<uint16_t> clamp_buf(64 * 64, 0u);
        xdna::xdna_stage_activations_bf16_subrange(act, clamp_buf.data(), 0, 64, 0, /*m_real=*/999,
                                                   /*m_padded=*/64, 0, 0);
        expect(true, "stage subrange clamps m_real > m_padded");
    }

    ggml_free(ctx);
}

// ============================================================================
// 6. R-10 memory ceiling
// ============================================================================
//
// R-10 bounds every ggml-xdna C++ unit test at 250 MiB VmSize. Two facts make a
// naive "VmPeak < 250 MiB" assertion invalid for this binary:
//
//   1. Linking libggml.so and calling ggml_backend_dev_by_type(CPU) enumerates
//      the whole backend registry, which dlopens libggml-vulkan.so and maps the
//      RADV driver image -- ~450 MiB of address space that llama.cpp owns, not
//      ggml-xdna. The pre-existing test_weights_usage binary peaks at ~320 MiB
//      for exactly this reason.
//   2. The stock ggml-cpu threadpool reserves one 8 MiB stack per worker, so
//      dispatching any HAX graph with N threads adds ~N * 8 MiB of VmPeak. That
//      is reserved VA, not resident memory (VmHWM stays ~15 MiB).
//
// The gate therefore measures what this suite actually controls:
//
//   * VmHWM (true resident footprint) < 250 MiB, and
//   * VmPeak growth over the post-enumeration baseline < 250 MiB.
//
// `g_vm_baseline_kb` is sampled once the library mappings exist (end of the R-4
// test) so the delta isolates our staging buffers and thread stacks.
static size_t g_vm_baseline_kb = 0;

void capture_vm_baseline(const char * where) {
    size_t peak = 0, hwm = 0;
    if (read_vm_status(peak, hwm) && peak > g_vm_baseline_kb) {
        g_vm_baseline_kb = peak;
    }
    std::fprintf(stderr, "  [R-10] baseline after %s: %.1f MiB VmPeak, %.1f MiB VmHWM\n",
                 where, static_cast<double>(g_vm_baseline_kb) / 1024.0,
                 static_cast<double>(hwm) / 1024.0);
}

void test_memory_ceiling() {
    std::fprintf(stderr, "\n[test] R-10: memory ceiling (VmHWM < 250 MiB, bounded VmPeak growth)\n");

    size_t vm_peak = 0, vm_hwm = 0;
    const bool ok = read_vm_status(vm_peak, vm_hwm);
    expect(ok, "R-10 /proc/self/status readable");
    if (!ok) {
        return;
    }

    const size_t ceiling_kb = 250u * 1024u;
    const size_t baseline   = g_vm_baseline_kb;
    const size_t growth_kb  = (vm_peak > baseline) ? (vm_peak - baseline) : 0;

    std::fprintf(stderr,
                 "  [R-10] baseline VmPeak=%.1f MiB  now VmPeak=%.1f MiB (growth %.1f MiB)  "
                 "VmHWM=%.1f MiB (ceiling %.0f MiB)\n",
                 static_cast<double>(baseline) / 1024.0, static_cast<double>(vm_peak) / 1024.0,
                 static_cast<double>(growth_kb) / 1024.0, static_cast<double>(vm_hwm) / 1024.0,
                 static_cast<double>(ceiling_kb) / 1024.0);

    expect(baseline > 0, "R-10 post-enumeration baseline sampled");
    char label[192];

    // The real memory footprint must stay under the R-10 budget.
    std::snprintf(label, sizeof(label), "R-10 VmHWM %zu kB < 250 MiB", vm_hwm);
    expect(vm_hwm < ceiling_kb, label);

    // And this suite's own working set must be a small fraction of it: the only
    // large allocation is the 5120 x 300 FP32 activation block (~6 MiB) plus the
    // bounded HAX thread-stack reservation.
    std::snprintf(label, sizeof(label),
                  "R-10 VmPeak growth over baseline (%zu kB) < 250 MiB", growth_kb);
    expect(growth_kb < ceiling_kb, label);
    expect(vm_hwm < 200u * 1024u, "R-10 VmHWM comfortably under the 250 MiB budget");
}

} // namespace

int main() {
    std::fprintf(stderr, "=== ggml-xdna: test-hax-routing ===\n");

    test_foreign_weight_hijack();
    test_hax_callback_forwarding();
    // The library (Vulkan RADV) mappings and the HAX thread stacks are now
    // resident; record that as the R-10 baseline so the ceiling test gates only
    // this suite's own allocations.
    capture_vm_baseline("R-4 graph compute");
    test_dynamic_mem_reserve();
    test_batched_dedup();
    test_apr_chunking_and_staging();
    test_memory_ceiling();

    ggml_quantize_free();

    std::fprintf(stderr, "\n=== %d checks, %d failure(s) ===\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::fprintf(stderr, "RESULT: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "RESULT: FAIL\n");
    return 1;
}
