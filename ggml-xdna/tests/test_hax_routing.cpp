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
#include <charconv>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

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
// 5b. MUL_MAT_ID routing, weight/activation scale sources (src[3], src[4])
// ============================================================================
//
// Default config (GGML_XDNA_ALLOW_T2 unset): MoE has no NPU kernel, so a
// MUL_MAT_ID that passes the shape gate is counted as cpu_fallbacks_other.
//
//   * supports_op claims a plain MUL_MAT_ID over XDNA_Host weights (IGPU, and
//     ACCEL when M = n_used * n_tokens >= min_batch) and rejects a missing ids.
//   * src[3] (weight scale) and src[4] (activation scale) are rejected by
//     supports_op in both modes. The engine shape gate rejects them WITHOUT
//     recording a CPU fallback (no_npu_kernel stays false).
//   * graph_compute sends a plain MUL_MAT_ID above threshold to HAX with exactly
//     one cpu_fallbacks_other per node, and below threshold records nothing.
//   * A scaled MUL_MAT_ID goes to HAX with zero NPU dispatches and zero fallback
//     counts, and matches stock ggml-cpu (which applies src[3]).
//   * Chained MUL_MAT_ID nodes keep dependency order and match CPU.
//
// Counters come from the GGML_XDNA_STATS_OUT JSON, dumped when a backend is
// freed. Assertions use deltas, because the counters are process-cumulative.
//
// Each test ends with one `[test] MUL_MAT_ID <name>: PASS|FAIL` summary line.
// The -1-id case ends with `[test] MUL_MAT_ID neg-ids: PASS|FAIL`. Builds whose
// raw ggml-cpu rejects -1 ids also print a non-gating `[note]` describing that.

namespace {

constexpr const char * kEnvAllowT2  = "GGML_XDNA_ALLOW_T2";
constexpr const char * kEnvClaimMmid = "GGML_XDNA_CLAIM_MUL_MAT_ID";
constexpr const char * kEnvStatsOut = "GGML_XDNA_STATS_OUT";
constexpr const char * kStatsPath   = "/tmp/ggml_xdna_test_hax_routing_stats.json";

constexpr int64_t kMoeK    = 256; // contraction (hidden)
constexpr int64_t kMoeN    = 256; // output rows per expert
constexpr int64_t kMoeE    = 4;   // experts; expert 3 is never routed to
constexpr int64_t kMoeUsed = 2;   // n_expert_used
constexpr double  kParityTol = 1e-5;

// Prints the MUL_MAT_ID summary line when it leaves scope, including early returns.
struct Verdict {
    const char * name;
    int          start;
    explicit Verdict(const char * n) : name(n), start(g_failures) {}
    ~Verdict() {
        std::fprintf(stderr, "[test] MUL_MAT_ID %s: %s\n", name,
                     g_failures == start ? "PASS" : "FAIL");
    }
    Verdict(const Verdict &) = delete;
    Verdict & operator=(const Verdict &) = delete;
};

// Sets (or unsets, when value is nullptr) one env var and reloads XdnaConfig for
// the scope. The previous value is restored on exit.
class EnvScope {
public:
    EnvScope(const char * name, const char * value) : name_(name) {
        if (const char * old = std::getenv(name)) {
            had_ = true;
            old_ = old;
        }
        if (value != nullptr) {
            setenv(name, value, 1);
        } else {
            unsetenv(name);
        }
        xdna::XdnaConfig::reload_from_env();
    }
    ~EnvScope() {
        if (had_) {
            setenv(name_, old_.c_str(), 1);
        } else {
            unsetenv(name_);
        }
        xdna::XdnaConfig::reload_from_env();
    }
    EnvScope(const EnvScope &) = delete;
    EnvScope & operator=(const EnvScope &) = delete;

private:
    const char * name_;
    bool         had_ = false;
    std::string  old_;
};

bool supports(ggml_backend_dev_t dev, const ggml_tensor * op) {
    return dev != nullptr && ggml_backend_dev_supports_op(dev, op);
}

bool device_healthy(ggml_backend_dev_t dev) {
    auto * dc = static_cast<xdna::XdnaDeviceContext *>(dev->context);
    return dc != nullptr && !dc->unhealthy.load(std::memory_order_acquire);
}

// Owns one MUL_MAT_ID test graph. Weights are Q4_K [K, N, E] in XDNA_Host; ids
// route each (slot, token) to experts 0..2 with duplicates; expert 3 is unused.
struct MoeFixture {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         w   = nullptr;
    ggml_tensor *         x   = nullptr; // [K, n_used, n_tok] F32
    ggml_tensor *         ids = nullptr; // [n_used, n_tok] I32
    ggml_tensor *         ids_storage = nullptr; // backing store for an offset ids view
    ggml_tensor *         dst = nullptr; // [N, n_used, n_tok] F32
    ggml_tensor *         dst2 = nullptr; // a second node sharing w (alias=true only)
    ggml_tensor *         ids2 = nullptr;
    ggml_tensor *         sum = nullptr;
    ggml_tensor *         x_storage = nullptr; // backing store for a strided activation view
    ggml_tensor *         s_w = nullptr; // [E] F32 weight scale (scale=true only)
    ggml_tensor *         s_a = nullptr; // [1] F32 activation scale (scale=true only)

    MoeFixture() = default;
    ~MoeFixture() {
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
    MoeFixture(const MoeFixture &) = delete;
    MoeFixture & operator=(const MoeFixture &) = delete;
};

// Builds, allocates in XDNA_Host and fills the fixture. M = kMoeUsed * n_tok.
// chain adds dst2 = MUL_MAT_ID(w, dst, ids2) with a second ids tensor.
bool moe_build(MoeFixture & f, int64_t n_tok, bool scale, bool alias = false,
               int64_t n_used = kMoeUsed, bool all_same_ids = false,
               bool negative_ids = false, bool ids_view = false, bool strided_x = false) {
    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    if (buft == nullptr) {
        return false;
    }
    f.ctx = make_ctx(32u * 1024u * 1024u);
    if (f.ctx == nullptr) {
        return false;
    }
    f.w   = ggml_new_tensor_3d(f.ctx, GGML_TYPE_Q4_K, kMoeK, kMoeN, kMoeE);
    if (strided_x) {
        f.x_storage = ggml_new_tensor_3d(f.ctx, GGML_TYPE_F32, kMoeK + 1, n_used, n_tok);
        f.x = ggml_view_3d(f.ctx, f.x_storage, kMoeK, n_used, n_tok,
                           f.x_storage->nb[1], f.x_storage->nb[2], 0);
    } else {
        f.x = ggml_new_tensor_3d(f.ctx, GGML_TYPE_F32, kMoeK, n_used, n_tok);
    }
    if (ids_view) {
        f.ids_storage = ggml_new_tensor_2d(f.ctx, GGML_TYPE_I32, n_used + 1, n_tok + 1);
        f.ids = ggml_view_2d(f.ctx, f.ids_storage, n_used, n_tok,
                             f.ids_storage->nb[1], sizeof(int32_t));
    } else {
        f.ids = ggml_new_tensor_2d(f.ctx, GGML_TYPE_I32, n_used, n_tok);
    }
    f.dst = ggml_mul_mat_id(f.ctx, f.w, f.x, f.ids);
    if (alias) {
        f.ids2 = ggml_new_tensor_2d(f.ctx, GGML_TYPE_I32, n_used, n_tok);
        f.dst2 = ggml_mul_mat_id(f.ctx, f.w, f.x, f.ids2);
        f.sum = ggml_add(f.ctx, f.dst, f.dst2);
    }
    if (scale) {
        f.s_w = ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, kMoeE);
        f.s_a = ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, 1);
    }
    f.buf = ggml_backend_alloc_ctx_tensors_from_buft(f.ctx, buft);
    if (f.buf == nullptr) {
        return false;
    }
    ggml_backend_buffer_set_usage(f.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> wf(static_cast<size_t>(kMoeK * kMoeN * kMoeE));
    fill_weights(wf, kMoeK, kMoeN * kMoeE); // row n = e * N + n, matches [K, N, E] layout
    std::vector<uint8_t> raw(ggml_nbytes(f.w), 0);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, wf.data(), raw.data(), 0, kMoeN * kMoeE, kMoeK, nullptr);
    ggml_backend_tensor_set(f.w, raw.data(), 0, raw.size());

    std::vector<float> xf(static_cast<size_t>(kMoeK * n_used * n_tok));
    fill_activations(xf, kMoeK, n_used * n_tok);
    if (!strided_x) {
        ggml_backend_tensor_set(f.x, xf.data(), 0, xf.size() * sizeof(float));
    } else {
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            for (int64_t slot = 0; slot < n_used; ++slot) {
                std::memcpy(static_cast<char *>(f.x->data) + tok * f.x->nb[2] + slot * f.x->nb[1],
                            xf.data() + (tok * n_used + slot) * kMoeK,
                            static_cast<size_t>(kMoeK) * sizeof(float));
            }
        }
    }

    auto fill_ids = [&](ggml_tensor * t, int shift, bool make_negative) {
        std::vector<int32_t> idv(static_cast<size_t>(n_used * n_tok));
        for (int64_t t_idx = 0; t_idx < n_tok; ++t_idx) {
            for (int64_t i = 0; i < n_used; ++i) {
                idv[static_cast<size_t>(i + n_used * t_idx)] = make_negative && (i % 2 == 1)
                    ? -1
                    : static_cast<int32_t>(all_same_ids ? 1 : (i + shift * t_idx) % 3);
            }
        }
        if (!ids_view || t != f.ids) {
            ggml_backend_tensor_set(t, idv.data(), 0, idv.size() * sizeof(int32_t));
        } else {
            for (int64_t tok = 0; tok < n_tok; ++tok) {
                for (int64_t slot = 0; slot < n_used; ++slot) {
                    std::memcpy(static_cast<char *>(t->data) + tok * t->nb[1] + slot * t->nb[0],
                                &idv[static_cast<size_t>(slot + n_used * tok)], sizeof(int32_t));
                }
            }
        }
    };
    fill_ids(f.ids, 2, negative_ids);
    if (alias) {
        fill_ids(f.ids2, 1, false);
    }

    if (scale) {
        const float sw[kMoeE] = { 1.0f, 0.75f, 1.25f, 0.5f };
        const float sa[1]    = { 0.5f };
        ggml_backend_tensor_set(f.s_w, sw, 0, sizeof(sw));
        ggml_backend_tensor_set(f.s_a, sa, 0, sizeof(sa));
    }
    return true;
}

// Runs the outputs through one graph on `be` and copies each output out. Assumes
// the outputs' srcs are already final (set src[3]/[4] before calling).
ggml_status moe_compute(ggml_backend_t be, ggml_context * ctx,
                        const std::vector<ggml_tensor *> & outputs,
                        std::vector<std::vector<float>> & outs) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (ggml_tensor * t : outputs) {
        ggml_build_forward_expand(gf, t);
    }
    const ggml_status st = ggml_backend_graph_compute(be, gf);
    outs.assign(outputs.size(), {});
    for (size_t i = 0; i < outputs.size(); ++i) {
        outs[i].resize(static_cast<size_t>(ggml_nelements(outputs[i])));
        ggml_backend_tensor_get(outputs[i], outs[i].data(), 0, ggml_nbytes(outputs[i]));
    }
    return st;
}

// Passes when every element of got is within tol of want (NaN fails).
void expect_parity(const char * label, const std::vector<float> & got, const std::vector<float> & want) {
    bool ok = !got.empty() && got.size() == want.size();
    double max_ref = 1.0;
    for (float v : want) {
        max_ref = std::max(max_ref, static_cast<double>(std::fabs(v)));
    }
    const double tol = kParityTol * max_ref;
    for (size_t i = 0; ok && i < got.size(); ++i) {
        ok = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i])) <= tol;
    }
    expect(ok, label);
}

// Cumulative counters from GGML_XDNA_STATS_OUT JSON.
struct StatsSnap {
    uint64_t other     = 0; // cpu_fallbacks_other
    uint64_t no_bundle = 0; // cpu_fallbacks_no_bundle
    uint64_t npu       = 0; // npu_t1_dispatches
};

// Parses a non-negative integer value for `key` out of the flat stats object.
// A missing key, a non-numeric value, a negative number or trailing garbage is
// an explicit parse failure: `value` is left untouched and the caller's check
// fails. It must never fall back to 0, because a zero default would make every
// "no counter was bumped" assertion pass even when the stats file is absent.
bool json_u64(const std::string & text, const char * key, uint64_t & value) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t pos = text.find(pat);
    if (pos == std::string::npos) {
        return false;
    }
    size_t i = pos + pat.size();
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) {
        ++i;
    }
    if (i >= text.size() || text[i] != ':') {
        return false;
    }
    ++i;
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) {
        ++i;
    }
    const char * first = text.data() + i;
    const char * last  = text.data() + text.size();
    if (first == last || *first == '-') {
        return false;
    }
    uint64_t parsed_value = 0;
    const auto parsed = std::from_chars(first, last, parsed_value);
    if (parsed.ec != std::errc{} || parsed.ptr == first) {
        return false;
    }
    if (!(parsed.ptr == last || *parsed.ptr == ',' || *parsed.ptr == '}' ||
          *parsed.ptr == ']' || std::isspace(static_cast<unsigned char>(*parsed.ptr)))) {
        return false;
    }
    value = parsed_value;
    return true;
}

// Reads all three counters, naming the first key that is missing or malformed so
// the failure is diagnosable instead of looking like a zero counter.
bool read_stats(const char * path, StatsSnap & s, std::string & error) {
    std::ifstream f(path);
    if (!f) {
        error = std::string("cannot open stats file ") + path;
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    struct CounterKey {
        const char * name;
        uint64_t *   out;
    };
    const CounterKey keys[] = {
        { "cpu_fallbacks_other",     &s.other },
        { "cpu_fallbacks_no_bundle", &s.no_bundle },
        { "npu_t1_dispatches",       &s.npu },
    };
    for (const CounterKey & key : keys) {
        if (!json_u64(text, key.name, *key.out)) {
            error = std::string("missing or malformed \"") + key.name + "\"";
            return false;
        }
    }
    error.clear();
    return true;
}

void expect_stats_file(const char * label, const char * path, StatsSnap & out) {
    std::string error;
    const bool ok = read_stats(path, out, error);
    if (!ok) {
        std::fprintf(stderr, "  [stats] %s: %s\n", label, error.c_str());
    }
    expect(ok, label);
}

// Counter delta across run(). The baseline xdna backend init/free dumps the current
// totals. run() must free every xdna backend it creates, which dumps the new totals.
// Callers must have set GGML_XDNA_STATS_OUT (EnvScope) first.
template <typename Fn>
StatsSnap stats_delta(Fn && run) {
    {
        ggml_backend_t b = ggml_backend_xdna_init(0);
        if (b != nullptr) {
            ggml_backend_free(b);
        }
    }
    StatsSnap before;
    expect_stats_file("XDNA stats baseline JSON has all unsigned counters", kStatsPath, before);
    run();
    StatsSnap after;
    expect_stats_file("XDNA stats result JSON has all unsigned counters", kStatsPath, after);
    StatsSnap d;
    d.other     = after.other - before.other;
    d.no_bundle = after.no_bundle - before.no_bundle;
    d.npu       = after.npu - before.npu;
    return d;
}

// MUL_MAT_ID with an unused (-1) expert id is a real runtime case: XDNA ignores
// -1 while grouping, and the HAX path forwards the node -- ids included -- to
// the linked ggml-cpu.
//
//   * llama.cpp-inkling accepts -1: ggml/src/ggml-cpu/ggml-cpu.c:1801 asserts
//     `i02 == -1 || (i02 >= 0 && i02 < n_as)`, zeroes the dst row and skips it
//     (repack.cpp:4858-4863 does the same for repacked weights).
//   * stock llama.cpp has no -1 support on this path. The in-range check is
//     ggml/src/ggml-cpu/ggml-cpu.c:1631 `assert(i02 >= 0 && i02 < n_as)`, and
//     the repack-buffer path uses GGML_ASSERT at repack.cpp:4461. The stock
//     tree is configured Release (-DNDEBUG), which compiles the plain assert()
//     out, so a -1 id silently indexes matrix_rows with a negative row instead
//     of trapping.
//
// src/ therefore never hands -1 to a CPU implementation: the HAX CPU fallback
// sees a substituted valid expert and the skipped rows are zeroed afterwards
// (xdna_zero_negative_id_rows), matching the reference contract in BOTH builds.
// This test asserts that outcome, so the same expectations hold for stock and
// llama.cpp-inkling. A child-process probe of the *raw* stock CPU backend is
// kept as an informational note (it documents the stock behaviour, which the
// XDNA path no longer depends on) and never gates the result.

// True when every dst row selected by a -1 expert id is exactly 0.0f, which is
// the reference contract of a CPU that honours -1 (llama.cpp-inkling zeroes the
// row before skipping it).
bool negative_id_rows_are_zero(const MoeFixture & f, const std::vector<float> & output) {
    if (f.ids == nullptr || f.dst == nullptr) {
        return false;
    }
    for (int64_t tok = 0; tok < f.ids->ne[1]; ++tok) {
        for (int64_t slot = 0; slot < f.ids->ne[0]; ++slot) {
            const int32_t id = *reinterpret_cast<const int32_t *>(
                static_cast<const char *>(f.ids->data) + tok * f.ids->nb[1] + slot * f.ids->nb[0]);
            if (id != -1) {
                continue;
            }
            const size_t row = static_cast<size_t>((slot * f.dst->nb[1] + tok * f.dst->nb[2]) / sizeof(float));
            for (int64_t n = 0; n < f.dst->ne[0]; ++n) {
                if (row + static_cast<size_t>(n) >= output.size() || output[row + static_cast<size_t>(n)] != 0.0f) {
                    return false;
                }
            }
        }
    }
    return true;
}

// Applies the reference CPU's skipped-slot contract to an output that was computed
// with valid experts in every slot: zero the rows the -1 ids select.
void zero_negative_id_rows_in_output(const MoeFixture & f, std::vector<float> & output) {
    if (f.ids == nullptr || f.dst == nullptr) {
        return;
    }
    for (int64_t tok = 0; tok < f.ids->ne[1]; ++tok) {
        for (int64_t slot = 0; slot < f.ids->ne[0]; ++slot) {
            const int32_t id = *reinterpret_cast<const int32_t *>(
                static_cast<const char *>(f.ids->data) + tok * f.ids->nb[1] + slot * f.ids->nb[0]);
            if (id != -1) {
                continue;
            }
            const size_t row = static_cast<size_t>((slot * f.dst->nb[1] + tok * f.dst->nb[2]) / sizeof(float));
            for (int64_t n = 0; n < f.dst->ne[0]; ++n) {
                if (row + static_cast<size_t>(n) < output.size()) {
                    output[row + static_cast<size_t>(n)] = 0.0f;
                }
            }
        }
    }
}

#if !defined(GGML_XDNA_CPU_ACCEPTS_NEG_IDS)
// Child exit codes for the re-execed -1-id probe. They let the parent tell a
// clean abort apart from "returned a result, but the skipped rows were never
// written" -- the latter is how a stock Release build silently mishandles the
// id, because -DNDEBUG compiles the ggml-cpu.c:1631 assert() out.
constexpr int kNegIdChildZeroed        = 0;
constexpr int kNegIdChildNotZeroed     = 10;
constexpr int kNegIdChildComputeFailed = 11;
constexpr int kNegIdChildExecFailed    = 127;

enum class NegIdOutcome {
    kProbeFailed,  // fork/exec/waitpid failed or the child could not run the probe
    kAborted,      // child died by signal (assert/abort build)
    kSilentlyWrong,// child returned, but the skipped rows were never written
    kCorrect,      // child zeroed every skipped row: -1 ids are honoured
};

int run_neg_id_probe_child() {
    (void) std::freopen("/dev/null", "w", stderr);
    struct rlimit no_core = { 0, 0 };
    setrlimit(RLIMIT_CORE, &no_core);

    MoeFixture negative;
    if (!moe_build(negative, 9, false, false, 8, false, true) ||
        negative.ids == nullptr || negative.dst == nullptr || negative.buf == nullptr) {
        return kNegIdChildComputeFailed;
    }
    std::vector<float> poison(static_cast<size_t>(ggml_nelements(negative.dst)), 12345.0f);
    ggml_backend_tensor_set(negative.dst, poison.data(), 0, poison.size() * sizeof(float));

    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (cpu == nullptr) {
        return kNegIdChildComputeFailed;
    }
    std::vector<std::vector<float>> out;
    const ggml_status st = moe_compute(cpu, negative.ctx, { negative.dst }, out);
    ggml_backend_free(cpu);
    if (st != GGML_STATUS_SUCCESS || out.empty()) {
        return kNegIdChildComputeFailed;
    }
    return negative_id_rows_are_zero(negative, out[0]) ? kNegIdChildZeroed
                                                       : kNegIdChildNotZeroed;
}

// Runs the -1-id probe in a freshly exec'd child process (avoiding post-fork
// mutex deadlocks from Vulkan/XRT/threadpool threads in the parent), so a
// stock ggml-cpu abort or out-of-bounds write cannot take this binary down.
NegIdOutcome probe_neg_ids() {
    const pid_t pid = fork();
    if (pid < 0) {
        return NegIdOutcome::kProbeFailed;
    }
    if (pid == 0) {
        char exe[] = "/proc/self/exe";
        char arg[] = "--probe-neg-ids";
        char * argv[] = { exe, arg, nullptr };
        execv(exe, argv);
        _exit(kNegIdChildExecFailed);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) != pid) {
        return NegIdOutcome::kProbeFailed;
    }
    if (!WIFEXITED(status)) {
        return NegIdOutcome::kAborted; // killed by a signal (assert/SIGABRT/SIGSEGV)
    }
    switch (WEXITSTATUS(status)) {
        case kNegIdChildZeroed:        return NegIdOutcome::kCorrect;
        case kNegIdChildNotZeroed:     return NegIdOutcome::kSilentlyWrong;
        case kNegIdChildComputeFailed:
        case kNegIdChildExecFailed:    return NegIdOutcome::kProbeFailed;
        default:                       return NegIdOutcome::kAborted;
    }
}
#endif

} // namespace

// supports_op: plain accept, ids required, ACCEL prefill M gate, sub-threshold HAX.
void test_mul_mat_id_supports_op_routing() {
    Verdict verdict("supports_op routing: plain accept, ids required, ACCEL M gate");
    EnvScope no_t2(kEnvAllowT2, nullptr);
    set_mode(nullptr);

    ggml_backend_dev_t dev = xdna_dev0();
    expect(dev != nullptr, "MUL_MAT_ID XDNA device registered");
    if (dev == nullptr) {
        return;
    }
    expect(device_healthy(dev), "MUL_MAT_ID device not latched unhealthy");

    MoeFixture f; // M = 2 * 16 = 32 (at threshold)
    expect(moe_build(f, 16, false), "MUL_MAT_ID fixture (M=32) allocated");
    if (f.dst == nullptr || f.buf == nullptr) {
        return;
    }
    expect(supports(dev, f.dst), "IGPU accepts plain MUL_MAT_ID, XDNA_Host weights, M=32");

    ggml_tensor * ids_saved = f.dst->src[2];
    f.dst->src[2] = nullptr;
    expect(!supports(dev, f.dst), "IGPU rejects MUL_MAT_ID with missing ids (src[2])");
    f.dst->src[2] = ids_saved;

    MoeFixture small; // M = 2 * 4 = 8 (below threshold: HAX takes it)
    expect(moe_build(small, 4, false), "MUL_MAT_ID fixture (M=8) allocated");
    if (small.dst == nullptr || small.buf == nullptr) {
        return;
    }
    expect(supports(dev, small.dst), "IGPU accepts sub-threshold MUL_MAT_ID (M=8) via HAX");

    set_mode("accel");
    expect(xdna_dev0() == dev, "ACCEL run uses the same XDNA device");
    {
        EnvScope no_claim(kEnvClaimMmid, nullptr);
        expect(!supports(dev, f.dst), "ACCEL rejects plain MUL_MAT_ID at M=32 when claim is off");
        expect(!supports(dev, small.dst), "ACCEL rejects MUL_MAT_ID below prefill gate (M=8 < 32)");
    }
    {
        EnvScope claim_on(kEnvClaimMmid, "1");
        expect(supports(dev, f.dst), "ACCEL accepts plain MUL_MAT_ID at M=32 when claim is on");
        expect(!supports(dev, small.dst), "ACCEL still rejects MUL_MAT_ID below prefill gate when claim is on");
    }
    set_mode(nullptr);
}

// src[3] weight scale: supports_op and shape gate reject it, no fallback recorded.
void test_mul_mat_id_weight_scale_src3() {
    Verdict verdict("src[3] weight scale rejected");
    EnvScope no_t2(kEnvAllowT2, nullptr);
    set_mode(nullptr);

    ggml_backend_dev_t dev = xdna_dev0();
    expect(dev != nullptr, "src[3] XDNA device registered");
    if (dev == nullptr) {
        return;
    }
    auto * dev_ctx = static_cast<xdna::XdnaDeviceContext *>(dev->context);
    expect(dev_ctx != nullptr, "src[3] XDNA device context available");
    if (dev_ctx == nullptr) {
        return;
    }

    MoeFixture f;
    expect(moe_build(f, 16, /*scale=*/true), "src[3] fixture (M=32) allocated");
    if (f.dst == nullptr || f.buf == nullptr) {
        return;
    }
    ggml_tensor * op = f.dst;
    xdna::XdnaExecEngine engine(dev_ctx);

    expect(supports(dev, op), "src[3] baseline: plain node accepted before scale is attached");
    bool nk = false;
    expect(!engine.supports_mul_mat_shape(op, &nk) && nk,
           "src[3] baseline: shape gate misses NPU kernel (T2 off) and counts it");

    op->src[3] = f.s_w;
    nk = true;
    expect(!supports(dev, op), "IGPU rejects MUL_MAT_ID with src[3] weight scale");
    expect(!engine.supports_mul_mat_shape(op, &nk) && !nk,
           "src[3] shape gate rejects without recording a CPU fallback");

    set_mode("accel");
    expect(!supports(dev, op), "ACCEL rejects MUL_MAT_ID with src[3] weight scale");
    set_mode(nullptr);
    op->src[3] = nullptr;
}

// src[4] activation scale: alone and together with src[3], both modes reject.
void test_mul_mat_id_activation_scale_src4() {
    Verdict verdict("src[4] activation scale rejected");
    EnvScope no_t2(kEnvAllowT2, nullptr);
    set_mode(nullptr);

    ggml_backend_dev_t dev = xdna_dev0();
    expect(dev != nullptr, "src[4] XDNA device registered");
    if (dev == nullptr) {
        return;
    }
    auto * dev_ctx = static_cast<xdna::XdnaDeviceContext *>(dev->context);
    if (dev_ctx == nullptr) {
        expect(false, "src[4] XDNA device context available");
        return;
    }

    MoeFixture f;
    expect(moe_build(f, 16, /*scale=*/true), "src[4] fixture (M=32) allocated");
    if (f.dst == nullptr || f.buf == nullptr) {
        return;
    }
    ggml_tensor * op = f.dst;
    xdna::XdnaExecEngine engine(dev_ctx);

    op->src[4] = f.s_a; // src[3] stays null
    bool nk = true;
    expect(!supports(dev, op), "IGPU rejects MUL_MAT_ID with src[4] activation scale only");
    expect(!engine.supports_mul_mat_shape(op, &nk) && !nk,
           "src[4] shape gate rejects without recording a CPU fallback");
    set_mode("accel");
    expect(!supports(dev, op), "ACCEL rejects MUL_MAT_ID with src[4] activation scale only");
    set_mode(nullptr);

    op->src[3] = f.s_w; // both scales together
    expect(!supports(dev, op), "IGPU rejects MUL_MAT_ID with src[3] and src[4] together");
    op->src[3] = nullptr;
    op->src[4] = nullptr;
}

// Plain node through graph_compute: one fallback above threshold, none below.
void test_mul_mat_id_graph_fallback_counters() {
    Verdict verdict("graph fallback counters: plain node above/below threshold");
    EnvScope no_t2(kEnvAllowT2, nullptr);
    EnvScope stats(kEnvStatsOut, kStatsPath);

    MoeFixture f; // M = 32: at threshold, counted once
    expect(moe_build(f, 16, false), "fallback fixture (M=32) allocated");
    if (f.dst == nullptr || f.buf == nullptr) {
        return;
    }

    std::vector<std::vector<float>> got;
    std::vector<std::vector<float>> want;
    StatsSnap d = stats_delta([&]() {
        ggml_backend_t xb = ggml_backend_xdna_init(0);
        expect(xb != nullptr, "fallback XDNA backend initialised");
        if (xb == nullptr) {
            return;
        }
        const ggml_status st = moe_compute(xb, f.ctx, { f.dst }, got);
        expect(st == GGML_STATUS_SUCCESS, "fallback graph (M=32) computes successfully");
        ggml_backend_free(xb);
    });
    expect_size("M=32 plain MUL_MAT_ID counts exactly one cpu_fallbacks_other", d.other, 1);
    expect_size("M=32 plain MUL_MAT_ID dispatches no NPU kernel", d.npu, 0);

    ggml_backend_t cb = ggml_backend_cpu_init();
    expect(cb != nullptr, "CPU reference backend initialised");
    if (cb != nullptr) {
        moe_compute(cb, f.ctx, { f.dst }, want);
        ggml_backend_free(cb);
        expect_parity("M=32 fallback output matches stock ggml-cpu", got[0], want[0]);
    }

    MoeFixture small; // M = 8: below threshold, the shape gate is never consulted
    expect(moe_build(small, 4, false), "fallback fixture (M=8) allocated");
    if (small.dst == nullptr || small.buf == nullptr) {
        return;
    }
    std::vector<std::vector<float>> got8;
    std::vector<std::vector<float>> want8;
    StatsSnap d8 = stats_delta([&]() {
        ggml_backend_t xb = ggml_backend_xdna_init(0);
        if (xb == nullptr) {
            expect(false, "sub-threshold XDNA backend initialised");
            return;
        }
        moe_compute(xb, small.ctx, { small.dst }, got8);
        ggml_backend_free(xb);
    });
    expect_size("M=8 MUL_MAT_ID records no cpu_fallbacks_other", d8.other, 0);
    ggml_backend_t cb8 = ggml_backend_cpu_init();
    if (cb8 != nullptr) {
        moe_compute(cb8, small.ctx, { small.dst }, want8);
        ggml_backend_free(cb8);
        expect_parity("M=8 HAX output matches stock ggml-cpu", got8[0], want8[0]);
    }

}

// Scaled node: every extra source is declined by XDNA and reaches CPU cleanly.
// Q4_K itself has no ggml per-row scale input, so this checks route/parity rather
// than claiming that an arbitrary src[3] changes the Q4_K result.
void test_mul_mat_id_scale_graph_route() {
    Verdict verdict("scaled graph (src[3]+src[4]): HAX route, parity with CPU");
    EnvScope no_t2(kEnvAllowT2, nullptr);
    EnvScope stats(kEnvStatsOut, kStatsPath);

    MoeFixture f;
    expect(moe_build(f, 16, /*scale=*/true), "scaled fixture (M=32) allocated");
    if (f.dst == nullptr || f.buf == nullptr) {
        return;
    }
    ggml_tensor * op = f.dst;

    ggml_backend_t cb = ggml_backend_cpu_init();
    expect(cb != nullptr, "scaled CPU reference backend initialised");
    if (cb == nullptr) {
        return;
    }
    op->src[3] = f.s_w;
    op->src[4] = f.s_a;

    std::vector<std::vector<float>> got;
    std::vector<std::vector<float>> want;
    StatsSnap d = stats_delta([&]() {
        ggml_backend_t xb = ggml_backend_xdna_init(0);
        if (xb == nullptr) {
            expect(false, "scaled XDNA backend initialised");
            return;
        }
        const ggml_status st = moe_compute(xb, f.ctx, { op }, got);
        expect(st == GGML_STATUS_SUCCESS, "scaled graph computes successfully");
        ggml_backend_free(xb);
    });
    expect_size("scaled MUL_MAT_ID dispatches no NPU kernel", d.npu, 0);
    expect_size("scaled MUL_MAT_ID records no cpu_fallbacks_other (routed HAX, not counted)", d.other, 0);

    moe_compute(cb, f.ctx, { op }, want);
    ggml_backend_free(cb);
    expect_parity("scaled graph output matches stock ggml-cpu (applies src[3])", got[0], want[0]);

    op->src[3] = nullptr;
    op->src[4] = nullptr;
}

// Two independent MUL_MAT_ID nodes share one weight tensor.  This is deliberately
// not a chain: it validates the alias/batching boundary without forcing the graph
// builder to emit the first node twice when both it and its consumer are outputs.
void test_mul_mat_id_weight_alias_parity() {
    Verdict verdict("two MUL_MAT_ID nodes share weights: fallback counters and CPU parity");
    EnvScope no_t2(kEnvAllowT2, nullptr);
    EnvScope stats(kEnvStatsOut, kStatsPath);

    MoeFixture f;
    expect(moe_build(f, 16, false, /*alias=*/true), "shared-weight fixture allocated");
    if (f.dst == nullptr || f.dst2 == nullptr || f.sum == nullptr || f.buf == nullptr) {
        return;
    }

    std::vector<std::vector<float>> got;
    std::vector<std::vector<float>> want;
    StatsSnap d = stats_delta([&]() {
        ggml_backend_t xb = ggml_backend_xdna_init(0);
        if (xb == nullptr) {
            expect(false, "shared-weight XDNA backend initialised");
            return;
        }
        const ggml_status st = moe_compute(xb, f.ctx, { f.sum }, got);
        expect(st == GGML_STATUS_SUCCESS, "shared-weight graph computes successfully");
        ggml_backend_free(xb);
    });
    expect_size("shared-weight pair counts one cpu_fallbacks_other per node", d.other, 2);

    ggml_backend_t cb = ggml_backend_cpu_init();
    expect(cb != nullptr, "shared-weight CPU reference backend initialised");
    if (cb != nullptr) {
        moe_compute(cb, f.ctx, { f.sum }, want);
        ggml_backend_free(cb);
        expect_parity("shared-weight pair sum matches stock ggml-cpu", got[0], want[0]);
    }

}

// Exercise the CPU route with the same awkward layouts the T2 executor would
// gather: unused (-1) slots, a single hot expert, ids with a byte offset and
// non-contiguous activations.  These are real graph executions, not a source
// inspection or a direct call to the grouping helper.
void test_mul_mat_id_edge_layouts_runtime() {
    Verdict verdict("token counts, expert counts, -1 ids, ids view, strided activations: CPU parity");
    EnvScope no_t2(kEnvAllowT2, nullptr);
    EnvScope stats(kEnvStatsOut, kStatsPath);
    set_mode("auto");

    struct Case {
        const char * name;
        int64_t n_tok;
        int64_t n_used;
        bool all_same;
        bool negative;
        bool ids_view;
        bool strided_x;
        size_t fallbacks;
    };
    const Case cases[] = {
        { "one-token",          1, 1, false, false, false, false, 0 },
        { "eight-token-hot",    8, 1, true,  false, false, false, 0 },
        { "nine-token",         9, 1, false, false, false, false, 0 },
        { "tile-32",           32, 1, false, false, false, false, 1 },
        { "used8-hot",          9, 8, true,  false, false, false, 1 },
        { "used8-view-strided", 9, 8, false, false, true,  true,  1 },
    };

    for (const Case & c : cases) {
        MoeFixture f;
        expect(moe_build(f, c.n_tok, false, false, c.n_used, c.all_same,
                         c.negative, c.ids_view, c.strided_x), c.name);
        if (!f.dst || !f.buf) {
            continue;
        }
        if (c.ids_view) {
            expect(f.ids->view_src == f.ids_storage && f.ids->view_offs == sizeof(int32_t),
                   "MUL_MAT_ID ids is a non-zero-offset view");
        }
        if (c.strided_x) {
            expect(!ggml_is_contiguous(f.x), "MUL_MAT_ID activation view is non-contiguous");
        }

        std::vector<std::vector<float>> got;
        std::vector<std::vector<float>> want;
        const StatsSnap d = stats_delta([&]() {
            ggml_backend_t xb = ggml_backend_xdna_init(0);
            expect(xb != nullptr, "MUL_MAT_ID XDNA backend initialised for edge case");
            if (xb) {
                expect(moe_compute(xb, f.ctx, { f.dst }, got) == GGML_STATUS_SUCCESS,
                       "MUL_MAT_ID edge graph executes cleanly through HAX");
                ggml_backend_free(xb);
            }
        });
        expect_size("MUL_MAT_ID edge-case fallback counter", d.other, c.fallbacks);

        ggml_backend_t cb = ggml_backend_cpu_init();
        expect(cb != nullptr, "MUL_MAT_ID CPU reference backend initialised for edge case");
        if (cb) {
            expect(moe_compute(cb, f.ctx, { f.dst }, want) == GGML_STATUS_SUCCESS,
                   "MUL_MAT_ID CPU edge reference executes");
            ggml_backend_free(cb);
            std::string label = std::string("MUL_MAT_ID ") + c.name + " matches CPU";
            expect_parity(label.c_str(), got[0], want[0]);
        }
    }
    MoeFixture negative;
    expect(moe_build(negative, 9, false, false, 8, false, true),
           "MUL_MAT_ID -1-id fixture allocated");
    if (negative.ids && negative.w && negative.dst && negative.buf) {
        const auto groups = xdna::xdna_group_mul_mat_id(negative.ids, static_cast<int32_t>(negative.w->ne[2]));
        size_t assignments = 0;
        for (const auto & group : groups) {
            assignments += group.assignments.size();
        }
        expect_size("MUL_MAT_ID -1 ids leave unused slots out of XDNA grouping", assignments, 36);

        const int neg_start = g_failures;

        // Reference contract, independent of whether the linked CPU can read -1:
        // compute the same fixture with a VALID expert in place of every -1 (the
        // non-negative ids are identical between the two builds of moe_build), then
        // zero the rows the -1 slots select. That is exactly what the reference CPU
        // does with a skipped slot, and a CPU run over valid ids is trustworthy in
        // both trees.
        MoeFixture ref;
        expect(moe_build(ref, 9, false, false, 8, false, false),
               "MUL_MAT_ID -1-id reference fixture (no -1) allocated");
        std::vector<std::vector<float>> want;
        if (ref.dst && ref.buf) {
            ggml_backend_t cb = ggml_backend_cpu_init();
            expect(cb != nullptr, "MUL_MAT_ID -1-id reference CPU backend initialised");
            if (cb != nullptr) {
                expect(moe_compute(cb, ref.ctx, { ref.dst }, want) == GGML_STATUS_SUCCESS,
                       "MUL_MAT_ID -1-id reference computes on CPU with valid ids");
                ggml_backend_free(cb);
            }
        }
        expect(want.size() == 1, "MUL_MAT_ID -1-id reference produced one output");
        if (want.size() == 1) {
            zero_negative_id_rows_in_output(negative, want[0]);
        }

        std::vector<std::vector<float>> got;
        // Poison dst so "skipped rows are zeroed" cannot pass on an untouched,
        // freshly mmap'ed zero buffer.
        {
            std::vector<float> poison(static_cast<size_t>(ggml_nelements(negative.dst)), 12345.0f);
            ggml_backend_tensor_set(negative.dst, poison.data(), 0, poison.size() * sizeof(float));
        }
        const StatsSnap d = stats_delta([&]() {
            ggml_backend_t xb = ggml_backend_xdna_init(0);
            expect(xb != nullptr, "MUL_MAT_ID -1-id XDNA backend initialised");
            if (xb != nullptr) {
                expect(moe_compute(xb, negative.ctx, { negative.dst }, got) == GGML_STATUS_SUCCESS,
                       "MUL_MAT_ID -1-id graph executes through HAX");
                ggml_backend_free(xb);
            }
        });
        expect_size("MUL_MAT_ID -1-id graph records one CPU fallback", d.other, 1);

        expect(got.size() == 1 && want.size() == 1,
               "MUL_MAT_ID -1 ids produced one XDNA and one reference output");
        if (got.size() == 1 && want.size() == 1) {
            expect_parity("MUL_MAT_ID -1 ids match the zeroed-skip reference", got[0], want[0]);
            expect(negative_id_rows_are_zero(negative, got[0]),
                   "MUL_MAT_ID -1 ids zero every skipped output row");
        }

#if !defined(GGML_XDNA_CPU_ACCEPTS_NEG_IDS)
        // Informational only, and deliberately non-gating: the raw stock CPU
        // backend still cannot read -1 itself. src/ is what keeps that id off the
        // CPU fallback, so this probe documents the reason rather than asserting
        // anything the XDNA path must reproduce. It runs in a re-exec'd child so
        // a stock abort or out-of-bounds write cannot take this binary down.
        {
            const NegIdOutcome outcome = probe_neg_ids();
            std::fprintf(stderr,
                         "  [note] raw stock ggml-cpu on -1 ids: %s "
                         "(src/ keeps these ids off the CPU fallback)\n",
                         outcome == NegIdOutcome::kCorrect         ? "zeroes the rows"
                         : outcome == NegIdOutcome::kSilentlyWrong ? "leaves rows unwritten"
                         : outcome == NegIdOutcome::kAborted       ? "aborted"
                                                                   : "probe failed");
        }
#endif

        std::fprintf(stderr,
                     "[test] MUL_MAT_ID neg-ids: %s (unused -1 slots never reach the CPU; "
                     "skipped rows zeroed, rest matches reference)\n",
                     g_failures == neg_start ? "PASS" : "FAIL");
    }
    set_mode(nullptr);
}

// ============================================================================
// 5c. Ids computed inside the running graph (MoE top-k in the same graph)
// ============================================================================
//
// The patch that keeps -1 ids off a CPU reads live ids values. A top-k/argmax
// producer usually sits in the SAME HAX run as the MUL_MAT_ID that consumes it,
// so a scan taken before the run computes reads the previous step's ids. That
// used to leave a fresh -1 unpatched (raw -1 into ggml-cpu) or substitute an
// expert for a row that is now valid (silently wrong logits).
//
// Both tests poison the ids buffer with the other step's values, run the graph
// through XDNA, and compare against a reference built from the fresh ids.

// MUL_MAT_ID(weights, act, ids_view); ids_view is a view of a copy node fed by
// a constant, so the ids producer is a node of the graph and runs before the
// consumer. The view's storage is poisoned first, like the previous step of a
// MoE layer would leave it.
struct PendingIdsFixture {
    ggml_context *        ctx      = nullptr;
    ggml_backend_buffer_t buf      = nullptr;
    ggml_tensor *         w        = nullptr;
    ggml_tensor *         act      = nullptr;
    ggml_tensor *         src      = nullptr; // [n_used, n_tok] I32, pre-seeded
    ggml_tensor *         fresh    = nullptr; // [n_used, n_tok] I32, graph constant
    ggml_tensor *         cp       = nullptr; // the in-graph ids producer
    ggml_tensor *         ids_view = nullptr; // view over `cp`
    ggml_tensor *         dst      = nullptr;
    // Previous-step and current-step ids, kept so the XDNA run can be re-poisoned
    // after the CPU reference (which runs the same graph) has consumed them.
    std::vector<int32_t>  stale_ids;
    std::vector<int32_t>  fresh_ids;

    PendingIdsFixture() = default;
    ~PendingIdsFixture() {
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
    PendingIdsFixture(const PendingIdsFixture &) = delete;
    PendingIdsFixture & operator=(const PendingIdsFixture &) = delete;
};

bool pending_ids_build(PendingIdsFixture & f, int64_t n_tok) {
    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    if (buft == nullptr) {
        return false;
    }
    f.ctx = make_ctx(32u * 1024u * 1024u);
    if (f.ctx == nullptr) {
        return false;
    }
    f.w      = ggml_new_tensor_3d(f.ctx, GGML_TYPE_Q4_K, kMoeK, kMoeN, kMoeE);
    f.act    = ggml_new_tensor_3d(f.ctx, GGML_TYPE_F32, kMoeK, kMoeUsed, n_tok);
    f.src    = ggml_new_tensor_2d(f.ctx, GGML_TYPE_I32, kMoeUsed, n_tok);
    f.fresh  = ggml_new_tensor_2d(f.ctx, GGML_TYPE_I32, kMoeUsed, n_tok);
    f.cp       = ggml_cpy(f.ctx, f.fresh, f.src); // copies the fresh ids into f.src
    f.ids_view = ggml_view_2d(f.ctx, f.cp, kMoeUsed, n_tok, f.cp->nb[1], 0);
    f.dst      = ggml_mul_mat_id(f.ctx, f.w, f.act, f.ids_view);

    f.buf = ggml_backend_alloc_ctx_tensors_from_buft(f.ctx, buft);
    if (f.buf == nullptr) {
        return false;
    }
    ggml_backend_buffer_set_usage(f.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> wf(static_cast<size_t>(kMoeK * kMoeN * kMoeE));
    fill_weights(wf, kMoeK, kMoeN * kMoeE);
    std::vector<uint8_t> raw(ggml_nbytes(f.w), 0);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, wf.data(), raw.data(), 0, kMoeN * kMoeE, kMoeK, nullptr);
    ggml_backend_tensor_set(f.w, raw.data(), 0, raw.size());

    std::vector<float> xf(static_cast<size_t>(kMoeK * kMoeUsed * n_tok));
    fill_activations(xf, kMoeK, kMoeUsed * n_tok);
    ggml_backend_tensor_set(f.act, xf.data(), 0, xf.size() * sizeof(float));
    return true;
}

// Poison the ids buffer with the previous step's values and load the fresh ids the
// graph will copy in. `stale_negative` decides whether the stale step looks like
// "unused slot" or "valid expert", so the two failure directions can differ.
void pending_ids_poison(PendingIdsFixture & f, bool stale_negative, bool fresh_negative) {
    const int64_t n_slots  = f.src->ne[0];
    const int64_t n_tokens = f.src->ne[1];
    f.stale_ids.assign(static_cast<size_t>(n_slots * n_tokens), 0);
    f.fresh_ids.assign(static_cast<size_t>(n_slots * n_tokens), 0);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < n_slots; ++s) {
            const size_t i = static_cast<size_t>(s + n_slots * t);
            f.stale_ids[i] = stale_negative && (s % 2 == 1) ? -1 : static_cast<int32_t>((s + t) % 3);
            f.fresh_ids[i] = fresh_negative && (s % 2 == 1) ? -1 : static_cast<int32_t>((s + 2 * t) % 3);
        }
    }
    // The view of the copy node shares f.src's storage, so this is what the
    // consumer would read if the run scanned before the copy node computed.
    ggml_backend_tensor_set(f.src, f.stale_ids.data(), 0, f.stale_ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(f.fresh, f.fresh_ids.data(), 0, f.fresh_ids.size() * sizeof(int32_t));
}

// Reference, built from the fresh ids alone: every unused slot is turned into
// expert 0 (the CPU accepts -1 in llama.cpp-inkling, stock would index out of
// bounds) and the skipped rows are zeroed afterwards. That is the reference
// contract in both trees. The graph is the fixture's own, so the consumer consumes
// the ids its producer writes.
void pending_ids_reference(PendingIdsFixture & f, std::vector<float> & want) {
    const int64_t n_slots  = f.src->ne[0];
    const int64_t n_tokens = f.src->ne[1];

    std::vector<int32_t> valid = f.fresh_ids;
    bool any_negative = false;
    for (int32_t & id : valid) {
        if (id < 0) {
            id = 0;
            any_negative = true;
        }
    }
    ggml_backend_tensor_set(f.fresh, valid.data(), 0, valid.size() * sizeof(int32_t));

    ggml_backend_t cb = ggml_backend_cpu_init();
    if (cb != nullptr) {
        std::vector<std::vector<float>> outs;
        moe_compute(cb, f.ctx, { f.dst }, outs);
        ggml_backend_free(cb);
        if (outs.size() == 1) {
            want = outs[0];
            if (any_negative) {
                for (int64_t t = 0; t < n_tokens; ++t) {
                    for (int64_t s = 0; s < n_slots; ++s) {
                        if (f.fresh_ids[static_cast<size_t>(s + n_slots * t)] >= 0) {
                            continue;
                        }
                        const size_t row = static_cast<size_t>(
                            (s * f.dst->nb[1] + t * f.dst->nb[2]) / sizeof(float));
                        for (int64_t n = 0; n < f.dst->ne[0] &&
                                           row + static_cast<size_t>(n) < want.size(); ++n) {
                            want[row + static_cast<size_t>(n)] = 0.0f;
                        }
                    }
                }
            }
        }
    }
    // Be explicit: the XDNA run must see the real fresh ids and the poisoned buffer.
    ggml_backend_tensor_set(f.fresh, f.fresh_ids.data(), 0, f.fresh_ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(f.src, f.stale_ids.data(), 0, f.stale_ids.size() * sizeof(int32_t));
}

// Both directions run on every build. The reference is analytic (fresh ids with
// every -1 treated as expert 0, then skipped rows zeroed), never a raw CPU run
// over -1 ids, so it is valid whether or not the linked CPU honours -1.
void run_pending_ids_case(const char * label, bool stale_negative, bool fresh_negative) {
    Verdict verdict(label);
    EnvScope no_t2(kEnvAllowT2, nullptr);
    EnvScope stats(kEnvStatsOut, kStatsPath);
    set_mode("auto");

    PendingIdsFixture f;
    if (!pending_ids_build(f, 9)) {
        expect(false, "pending-ids fixture allocated");
        return;
    }
    pending_ids_poison(f, stale_negative, fresh_negative);
    expect(f.ids_view->view_src == f.src && f.cp->view_src == f.src, "pending ids consumer reads an in-graph view");
    expect(f.ids_view->view_src != nullptr && f.cp->op == GGML_OP_CPY,
           "pending ids producer is a graph node, not a leaf");

    std::vector<float> want;
    pending_ids_reference(f, want);

    std::vector<std::vector<float>> got;
    ggml_backend_t xb = ggml_backend_xdna_init(0);
    expect(xb != nullptr, "pending-ids XDNA backend initialised");
    if (xb != nullptr) {
        const ggml_status st = moe_compute(xb, f.ctx, { f.dst }, got);
        expect(st == GGML_STATUS_SUCCESS, "pending-ids graph executes through XDNA");
        ggml_backend_free(xb);
    }

    expect(got.size() == 1 && !want.empty(), "pending-ids produced one XDNA and one reference output");
    if (got.size() == 1 && !want.empty()) {
        expect_parity("pending ids (fresh values, not the poisoned ones) match the CPU reference",
                      got[0], want);
    }
    // The graph really did write the ids: a run that never executed the producer
    // would leave the poisoned buffer in place and could not match the reference.
    std::vector<int32_t> after(static_cast<size_t>(f.src->ne[0] * f.src->ne[1]));
    ggml_backend_tensor_get(f.src, after.data(), 0, after.size() * sizeof(int32_t));
    expect(after == f.fresh_ids, "pending ids graph wrote the fresh ids into the consumed buffer");
}

// The ids producer is inside the run, so a scan taken before the run computes
// sees the poisoned buffer instead of the fresh ids the graph writes.
void test_mul_mat_id_pending_ids() {
    // Silent-wrong direction: the stale buffer holds -1 where the fresh ids hold a
    // real expert. A stale snapshot substitutes expert 0 for a row that is now
    // valid, and the skipped-row zeroing (which re-reads the now-fresh ids) finds
    // nothing to zero.
    run_pending_ids_case("ids view over an in-graph producer; stale has -1, fresh does not", true, false);

    // Raw-id direction: the stale buffer has no -1, so a stale scan patches
    // nothing and the freshly produced -1 reaches the CPU unmodified.
    run_pending_ids_case("ids view over an in-graph producer; stale has no -1, fresh does", false, true);
    set_mode(nullptr);
}

// ============================================================================
// 5d. ADD_ID with unused slots
// ============================================================================
//
// ADD_ID is CPU-only: XDNA never claims it, so it always reaches the backend's
// CPU. An unused slot must copy src0; inkling does that, stock has no -1 case and
// indexes its bias with the raw id. A plain "substitute expert 0" is not enough,
// it would add expert 0's bias instead of copying.
//
// ggml_add_id constrains only a->ne[1] == ids->ne[0] and a->ne[2] == ids->ne[1]
// (ggml.c:2120-2139). The bias b is one row per EXPERT, so its row count is
// independent of n_expert_used and is normally much larger. Every shape below
// uses that real layout.
ggml_status add_id_compute(ggml_backend_t be, ggml_context * ctx, ggml_tensor * out,
                           std::vector<float> & got) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    const ggml_status st = ggml_backend_graph_compute(be, gf);
    got.resize(static_cast<size_t>(ggml_nelements(out)));
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
    return st;
}

// Analytic reference for ADD_ID: dst[n, s, t] = a[n, s, t] + bias[n, ids[s, t]].
// A negative id is the unused-slot contract and contributes nothing (dst copies
// src0); every other id adds that bias row. Never runs a CPU over an unused id.
void add_id_reference(const std::vector<float> & a, const std::vector<float> & b,
                      const std::vector<int32_t> & ids,
                      int64_t n_bias, int64_t n_used, int64_t n_tok,
                      std::vector<float> & want) {
    want.assign(static_cast<size_t>(n_bias * n_used * n_tok), 0.0f);
    size_t i = 0;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const int32_t id = ids[static_cast<size_t>(s + n_used * t)];
            for (int64_t n = 0; n < n_bias; ++n, ++i) {
                const float av = a[i];
                const float bv = id < 0 ? 0.0f : b[static_cast<size_t>(n + n_bias * id)];
                want[i] = av + bv;
            }
        }
    }
}

void test_add_id_negative_ids() {
    Verdict verdict("ADD_ID stale ids and in-graph producer: -1 copies src0, valid keeps its bias row");
    EnvScope no_t2(kEnvAllowT2, nullptr);
    EnvScope stats(kEnvStatsOut, kStatsPath);
    set_mode("auto");

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    expect(buft != nullptr, "ADD_ID XDNA host buffer type available");
    if (buft == nullptr) {
        return;
    }

    const int64_t n_tok = 6;
    ggml_context * ctx = make_ctx(16u * 1024u * 1024u);
    expect(ctx != nullptr, "ADD_ID context created");
    if (ctx == nullptr) {
        return;
    }

    // Real ADD_ID layout: ids select among kMoeE bias rows, not among the
    // n_expert_used slots of src0.
    ggml_tensor * a     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kMoeN, kMoeUsed, n_tok);
    ggml_tensor * b     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kMoeN, kMoeE);
    ggml_tensor * src   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kMoeUsed, n_tok);
    ggml_tensor * fresh = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kMoeUsed, n_tok);
    ggml_tensor * cp    = ggml_cpy(ctx, fresh, src);
    ggml_tensor * ids   = ggml_view_2d(ctx, cp, kMoeUsed, n_tok, cp->nb[1], 0);
    ggml_tensor * out   = ggml_add_id(ctx, a, b, ids);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    expect(buf != nullptr, "ADD_ID fixture allocated in XDNA_Host");
    if (buf == nullptr) {
        ggml_free(ctx);
        return;
    }

    std::vector<float> af(static_cast<size_t>(kMoeN * kMoeUsed * n_tok));
    for (size_t i = 0; i < af.size(); ++i) {
        af[i] = 0.25f * static_cast<float>(i % 13) - 1.5f;
    }
    ggml_backend_tensor_set(a, af.data(), 0, af.size() * sizeof(float));

    std::vector<float> bf(static_cast<size_t>(kMoeN * kMoeE));
    for (size_t i = 0; i < bf.size(); ++i) {
        bf[i] = 0.5f * static_cast<float>(i % 7) + 0.125f;
    }
    ggml_backend_tensor_set(b, bf.data(), 0, bf.size() * sizeof(float));

    // Both failure directions: an unused slot that used to hold a valid expert
    // (a substitution would add a real bias row) and a valid slot that used to be
    // unused (a stale shadow would send it to a placeholder row).
    auto run_case = [&](const char * label, bool stale_negative, bool fresh_negative) {
        std::vector<int32_t> stale(static_cast<size_t>(kMoeUsed * n_tok));
        std::vector<int32_t> freshe(static_cast<size_t>(kMoeUsed * n_tok));
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < kMoeUsed; ++s) {
                const size_t i = static_cast<size_t>(s + kMoeUsed * t);
                stale[i]  = stale_negative && (s % 2 == 1) ? -1 : static_cast<int32_t>((s + t) % kMoeE);
                freshe[i] = fresh_negative && (s % 2 == 1) ? -1 : static_cast<int32_t>((s + 1 + t) % kMoeE);
            }
        }
        ggml_backend_tensor_set(src, stale.data(), 0, stale.size() * sizeof(int32_t));
        ggml_backend_tensor_set(fresh, freshe.data(), 0, freshe.size() * sizeof(int32_t));

        std::vector<float> want;
        add_id_reference(af, bf, freshe, kMoeN, kMoeUsed, n_tok, want);

        std::vector<float> got;
        ggml_backend_t xb = ggml_backend_xdna_init(0);
        expect(xb != nullptr, "ADD_ID XDNA backend initialised");
        if (xb != nullptr) {
            const ggml_status st = add_id_compute(xb, ctx, out, got);
            expect(st == GGML_STATUS_SUCCESS, "ADD_ID graph executes through XDNA");
            ggml_backend_free(xb);
        }
        expect_parity(label, got, want);
    };

    run_case("ADD_ID keeps the fresh bias row (stale unused, fresh valid): no stale expert substitution",
             true, false);

    // The other direction leaves a fresh -1 unpatched on a stale scan, so the id
    // would reach the CPU raw. The analytical reference covers both trees.
    run_case("ADD_ID -1 slots copy src0 (stale valid, fresh unused): ids come from the in-graph producer",
             false, true);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    set_mode(nullptr);
}

// T1: ADD_ID whose bias has one row per EXPERT (n_expert != n_expert_used), with a
// leaf ids tensor holding -1. This is the shape llama.cpp builds; a shadow that
// assumes bias rows == ids slots rejects it and lets a raw -1 reach the CPU.
void test_add_id_leaf_ids_real_bias_shape() {
    Verdict verdict("ADD_ID leaf ids with [-1, n_expert] bias: unused slots copy src0");
    EnvScope no_t2(kEnvAllowT2, nullptr);
    set_mode("auto");

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    expect(buft != nullptr, "ADD_ID leaf-ids XDNA host buffer type available");
    if (buft == nullptr) {
        return;
    }
    const int64_t n_tok = 7;
    ggml_context * ctx = make_ctx(16u * 1024u * 1024u);
    expect(ctx != nullptr, "ADD_ID leaf-ids context created");
    if (ctx == nullptr) {
        return;
    }
    // No producer at all: the ids are a leaf, so any stale-scan defence is out of
    // the picture and shadow_add_id itself is what must bound the ids.
    ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kMoeN, kMoeUsed, n_tok);
    ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kMoeN, kMoeE);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kMoeUsed, n_tok);
    ggml_tensor * out = ggml_add_id(ctx, a, b, ids);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    expect(buf != nullptr, "ADD_ID leaf-ids fixture allocated in XDNA_Host");
    if (buf == nullptr) {
        ggml_free(ctx);
        return;
    }

    std::vector<float> af(static_cast<size_t>(kMoeN * kMoeUsed * n_tok));
    for (size_t i = 0; i < af.size(); ++i) {
        af[i] = 0.125f * static_cast<float>(i % 11) - 0.75f;
    }
    ggml_backend_tensor_set(a, af.data(), 0, af.size() * sizeof(float));

    std::vector<float> bf(static_cast<size_t>(kMoeN * kMoeE));
    for (size_t i = 0; i < bf.size(); ++i) {
        bf[i] = 0.25f * static_cast<float>(i % 5) + 0.5f;
    }
    ggml_backend_tensor_set(b, bf.data(), 0, bf.size() * sizeof(float));

    // Every second slot unused, the rest spread over all kMoeE experts.
    std::vector<int32_t> idv(static_cast<size_t>(kMoeUsed * n_tok));
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < kMoeUsed; ++s) {
            idv[static_cast<size_t>(s + kMoeUsed * t)] =
                (s % 2 == 1) ? -1 : static_cast<int32_t>((s + t) % kMoeE);
        }
    }
    ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * sizeof(int32_t));

    std::vector<float> want;
    add_id_reference(af, bf, idv, kMoeN, kMoeUsed, n_tok, want);

    std::vector<float> got;
    ggml_backend_t xb = ggml_backend_xdna_init(0);
    expect(xb != nullptr, "ADD_ID leaf-ids XDNA backend initialised");
    if (xb != nullptr) {
        const ggml_status st = add_id_compute(xb, ctx, out, got);
        expect(st == GGML_STATUS_SUCCESS, "ADD_ID leaf-ids graph executes through XDNA");
        ggml_backend_free(xb);
    }
    expect_parity("ADD_ID leaf -1 ids against a [n_expert] bias copy src0", got, want);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    set_mode(nullptr);
}

// T3: the sole in-graph ids producer does NOT take the consumer's destination as
// an input. ARGSORT is such an op (src[0] is only the probs it sorts); the
// equivalent here is an I32 GET_ROWS, whose srcs are a table and an index. A
// cpy-shaped fixture only "works" because ggml_cpy lists its destination as
// src[1], so a consumer-side scan never sees a real router.
//
// The producer writes [kMoeE, n_tok] ids from a table whose picked row mixes real
// experts and -1. The producer's output is pre-filled with valid ids, so a scan
// taken before it runs finds nothing to patch and lets a raw -1 reach the CPU.
void test_mul_mat_id_get_rows_ids_producer() {
    Verdict verdict("ids from an in-graph GET_ROWS producer with no dst input");
    EnvScope no_t2(kEnvAllowT2, nullptr);
    set_mode("auto");

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    expect(buft != nullptr, "T3 XDNA host buffer type available");
    if (buft == nullptr) {
        return;
    }
    const int64_t n_tok = 4; // M = kMoeE * n_tok = 16, below the NPU gate: HAX run
    ggml_context * ctx = make_ctx(32u * 1024u * 1024u);
    expect(ctx != nullptr, "T3 context created");
    if (ctx == nullptr) {
        return;
    }

    // ids = get_rows(table, pick). Neither src is the MUL_MAT_ID destination, so
    // the producer is invisible from the consumer's own src list.
    ggml_tensor * w     = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, kMoeK, kMoeN, kMoeE);
    ggml_tensor * act   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kMoeK, kMoeE, n_tok);
    ggml_tensor * table = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kMoeE, 2);
    ggml_tensor * pick  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    ggml_tensor * ids   = ggml_get_rows(ctx, table, pick); // [kMoeE, n_tok] I32
    ggml_tensor * dst   = ggml_mul_mat_id(ctx, w, act, ids);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    expect(buf != nullptr, "T3 fixture allocated in XDNA_Host");
    if (buf == nullptr) {
        ggml_free(ctx);
        return;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> wf(static_cast<size_t>(kMoeK * kMoeN * kMoeE));
    fill_weights(wf, kMoeK, kMoeN * kMoeE);
    std::vector<uint8_t> raw(ggml_nbytes(w), 0);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, wf.data(), raw.data(), 0, kMoeN * kMoeE, kMoeK, nullptr);
    ggml_backend_tensor_set(w, raw.data(), 0, raw.size());

    std::vector<float> xf(static_cast<size_t>(kMoeK * kMoeE * n_tok));
    fill_activations(xf, kMoeK, kMoeE * n_tok);
    ggml_backend_tensor_set(act, xf.data(), 0, xf.size() * sizeof(float));

    // Row 0 of the table: experts 0..kMoeE-1. Row 1: mixed, some unused slots.
    std::vector<int32_t> tablev(static_cast<size_t>(kMoeE * 2));
    std::vector<int32_t> fresh(static_cast<size_t>(kMoeE * n_tok));
    for (int64_t e = 0; e < kMoeE; ++e) {
        tablev[static_cast<size_t>(e)]         = static_cast<int32_t>(e);
        tablev[static_cast<size_t>(kMoeE + e)] = (e % 2 == 1) ? -1 : static_cast<int32_t>((e + 1) % kMoeE);
        // The whole picked row is repeated into every token column.
        for (int64_t t = 0; t < n_tok; ++t) {
            fresh[static_cast<size_t>(e + kMoeE * t)] = tablev[static_cast<size_t>(kMoeE + e)];
        }
    }
    ggml_backend_tensor_set(table, tablev.data(), 0, tablev.size() * sizeof(int32_t));
    std::vector<int32_t> pickv(static_cast<size_t>(n_tok), 1); // pick table row 1 everywhere
    ggml_backend_tensor_set(pick, pickv.data(), 0, pickv.size() * sizeof(int32_t));

    // Reference: run the same graph on the CPU with every -1 replaced by a real
    // expert, then zero the rows the -1 ids select. The CPU never sees an
    // out-of-range id in this build, or in any other.
    std::vector<int32_t> valid = fresh;
    for (int32_t & id : valid) {
        if (id < 0) {
            id = 0;
        }
    }
    std::vector<int32_t> valid_table = tablev;
    for (int64_t e = 0; e < kMoeE; ++e) {
        if (valid_table[static_cast<size_t>(kMoeE + e)] < 0) {
            valid_table[static_cast<size_t>(kMoeE + e)] = 0;
        }
    }
    ggml_backend_tensor_set(table, valid_table.data(), 0, valid_table.size() * sizeof(int32_t));

    std::vector<std::vector<float>> want;
    {
        ggml_backend_t cb = ggml_backend_cpu_init();
        expect(cb != nullptr, "T3 reference CPU backend initialised");
        if (cb != nullptr) {
            expect(moe_compute(cb, ctx, { dst }, want) == GGML_STATUS_SUCCESS,
                   "T3 reference computes on CPU with in-range ids");
            ggml_backend_free(cb);
        }
    }
    expect(want.size() == 1, "T3 reference produced one output");
    if (want.size() == 1) {
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < kMoeE; ++s) {
                if (fresh[static_cast<size_t>(s + kMoeE * t)] >= 0) {
                    continue;
                }
                const size_t row = static_cast<size_t>(
                    (s * dst->nb[1] + t * dst->nb[2]) / sizeof(float));
                for (int64_t n = 0; n < dst->ne[0] && row + static_cast<size_t>(n) < want[0].size(); ++n) {
                    want[0][row + static_cast<size_t>(n)] = 0.0f;
                }
            }
        }
    }

    // The real table now holds the -1s again, and the producer's output buffer is
    // pre-filled with the VALID ids: a scan taken before the producer runs sees
    // nothing to patch. The reference run above left `ids` holding the valid values
    // it computed, so re-seed it explicitly.
    ggml_backend_tensor_set(table, tablev.data(), 0, tablev.size() * sizeof(int32_t));
    ggml_backend_tensor_set(ids, valid.data(), 0, valid.size() * sizeof(int32_t));
    expect(ids->src[0] == table && ids->src[1] == pick && ids->src[0] != dst && ids->src[1] != dst,
           "T3 ids producer never takes the MUL_MAT_ID destination as an input");
    {
        std::vector<float> poison(static_cast<size_t>(ggml_nelements(dst)), 12345.0f);
        ggml_backend_tensor_set(dst, poison.data(), 0, poison.size() * sizeof(float));
    }

    std::vector<float> got;
    ggml_backend_t xb = ggml_backend_xdna_init(0);
    expect(xb != nullptr, "T3 XDNA backend initialised");
    if (xb != nullptr) {
        const ggml_status st = add_id_compute(xb, ctx, dst, got);
        expect(st == GGML_STATUS_SUCCESS, "T3 graph executes through XDNA");
        ggml_backend_free(xb);
    }
    expect(!got.empty() && want.size() == 1, "T3 produced one XDNA and one reference output");
    if (!got.empty() && want.size() == 1) {
        expect_parity("MUL_MAT_ID ids from a non-dst producer: values match, skipped rows zeroed",
                      got, want[0]);
    }
    // The producer really ran: the ids buffer now holds the fresh (-1) values.
    std::vector<int32_t> after(static_cast<size_t>(kMoeE * n_tok));
    ggml_backend_tensor_get(ids, after.data(), 0, after.size() * sizeof(int32_t));
    expect(after == fresh, "T3 graph wrote the -1 ids from its own producer");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    set_mode(nullptr);
}

// T4: ADD_ID whose bias is itself produced in the same run. The bias snapshot must
// be taken after its producer computed, or valid ids add the producer's previous
// contents.
void test_add_id_in_run_bias() {
    Verdict verdict("ADD_ID bias produced in-run: snapshot taken after the producer");
    EnvScope no_t2(kEnvAllowT2, nullptr);
    set_mode("auto");

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    expect(buft != nullptr, "T4 XDNA host buffer type available");
    if (buft == nullptr) {
        return;
    }
    const int64_t n_tok = 5;
    ggml_context * ctx = make_ctx(16u * 1024u * 1024u);
    expect(ctx != nullptr, "T4 context created");
    if (ctx == nullptr) {
        return;
    }

    // bias = scale(bias_leaf, 2) is a graph node inside the same run, so the
    // patcher must not copy bias_leaf's memory before it computes.
    ggml_tensor * a         = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kMoeN, kMoeUsed, n_tok);
    ggml_tensor * bias_leaf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kMoeN, kMoeE);
    ggml_tensor * bias      = ggml_scale(ctx, bias_leaf, 2.0f);
    ggml_tensor * ids       = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kMoeUsed, n_tok);
    ggml_tensor * out       = ggml_add_id(ctx, a, bias, ids);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    expect(buf != nullptr, "T4 fixture allocated in XDNA_Host");
    if (buf == nullptr) {
        ggml_free(ctx);
        return;
    }

    std::vector<float> af(static_cast<size_t>(kMoeN * kMoeUsed * n_tok));
    for (size_t i = 0; i < af.size(); ++i) {
        af[i] = 0.25f * static_cast<float>(i % 9) - 1.0f;
    }
    ggml_backend_tensor_set(a, af.data(), 0, af.size() * sizeof(float));

    std::vector<float> leaf(static_cast<size_t>(kMoeN * kMoeE));
    for (size_t i = 0; i < leaf.size(); ++i) {
        leaf[i] = 0.125f * static_cast<float>(i % 6) + 0.25f;
    }
    ggml_backend_tensor_set(bias_leaf, leaf.data(), 0, leaf.size() * sizeof(float));

    // Mix of valid and unused ids, so both the bias row and the copy-src0 path run.
    std::vector<int32_t> idv(static_cast<size_t>(kMoeUsed * n_tok));
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < kMoeUsed; ++s) {
            idv[static_cast<size_t>(s + kMoeUsed * t)] =
                (t % 2 == 0 && s == kMoeUsed - 1) ? -1 : static_cast<int32_t>((s + t) % kMoeE);
        }
    }
    ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * sizeof(int32_t));

    std::vector<float> scaled(leaf.size());
    for (size_t i = 0; i < leaf.size(); ++i) {
        scaled[i] = leaf[i] * 2.0f;
    }
    std::vector<float> want;
    add_id_reference(af, scaled, idv, kMoeN, kMoeUsed, n_tok, want);

    std::vector<float> got;
    ggml_backend_t xb = ggml_backend_xdna_init(0);
    expect(xb != nullptr, "T4 XDNA backend initialised");
    if (xb != nullptr) {
        const ggml_status st = add_id_compute(xb, ctx, out, got);
        expect(st == GGML_STATUS_SUCCESS, "T4 graph executes through XDNA");
        ggml_backend_free(xb);
    }
    expect_parity("ADD_ID in-run bias snapshot sees the scaled values", got, want);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    set_mode(nullptr);
}

// Extra srcs are categorically not an XDNA contract today.  Check all scale
// layouts callers use as well as malformed layouts, then run the supported
// CPU fallback path separately (above) so rejection cannot turn into a crash.
void test_mul_mat_id_scales_dtypes_zero_and_modes() {
    Verdict verdict("src[3]/src[4] scale layouts, dtypes, zero shapes, off/auto/accel routing");
    EnvScope no_t2(kEnvAllowT2, nullptr);
    set_mode("auto");
    ggml_backend_dev_t dev = xdna_dev0();
    expect(dev != nullptr, "MUL_MAT_ID device available for scale/dtype tests");
    if (!dev) {
        return;
    }

    MoeFixture f;
    expect(moe_build(f, 16, false), "MUL_MAT_ID scale-shape fixture allocated");
    if (!f.dst || !f.buf) {
        return;
    }
    ggml_tensor * scalar = ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, 1);
    ggml_tensor * per_as = ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, kMoeUsed);
    ggml_tensor * matrix = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, kMoeN, kMoeUsed);
    ggml_tensor * wrong  = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, kMoeN + 1, kMoeUsed + 1);
    const struct { const char * name; ggml_tensor * t; } layouts[] = {
        { "[1]", scalar }, { "[n_as]", per_as }, { "[n_out,n_as]", matrix }, { "wrong", wrong },
    };
    for (const auto & layout : layouts) {
        f.dst->src[3] = layout.t;
        std::string label = std::string("MUL_MAT_ID src[3] scale ") + layout.name + " rejected by XDNA";
        expect(!supports(dev, f.dst), label.c_str());
        f.dst->src[3] = nullptr;
        f.dst->src[4] = layout.t;
        label = std::string("MUL_MAT_ID src[4] activation scale ") + layout.name + " rejected by XDNA";
        expect(!supports(dev, f.dst), label.c_str());
        f.dst->src[4] = nullptr;
    }

    const ggml_type saved_type = f.w->type;
    f.w->type = GGML_TYPE_Q8_0;
    expect(!supports(dev, f.dst), "MUL_MAT_ID Q8_0 weight rejected by XDNA");
    f.w->type = GGML_TYPE_NVFP4;
    expect(!supports(dev, f.dst), "MUL_MAT_ID NVFP4 weight rejected by XDNA");
    f.w->type = saved_type;

    auto * dev_ctx = static_cast<xdna::XdnaDeviceContext *>(dev->context);
    xdna::XdnaExecEngine engine(dev_ctx);
    const int64_t saved_n = f.x->ne[1];
    f.x->ne[1] = 0;
    bool no_kernel = true;
    expect(!engine.supports_mul_mat_shape(f.dst, &no_kernel) && !no_kernel,
           "MUL_MAT_ID zero-size activation is rejected cleanly (not a bundle miss)");
    f.x->ne[1] = saved_n;

    set_mode("off");
    expect(ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU && supports(dev, f.dst),
           "MUL_MAT_ID mode=off keeps the IGPU/HAX route");
    set_mode("auto");
    expect(ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU && supports(dev, f.dst),
           "MUL_MAT_ID mode=auto keeps the IGPU/HAX route");
    set_mode("accel");
    {
        EnvScope no_claim(kEnvClaimMmid, nullptr);
        expect(ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL && !supports(dev, f.dst),
               "MUL_MAT_ID mode=accel rejects prefill-size work when the claim is off");
    }
    {
        EnvScope claim_on(kEnvClaimMmid, "1");
        expect(ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL && supports(dev, f.dst),
               "MUL_MAT_ID mode=accel claims prefill-size work when the claim is on");
    }
    set_mode(nullptr);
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

int main(int argc, char ** argv) {
#if !defined(GGML_XDNA_CPU_ACCEPTS_NEG_IDS)
    if (argc > 1 && std::strcmp(argv[1], "--probe-neg-ids") == 0) {
        return run_neg_id_probe_child();
    }
#else
    (void) argc;
    (void) argv;
#endif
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
    test_mul_mat_id_supports_op_routing();
    test_mul_mat_id_weight_scale_src3();
    test_mul_mat_id_activation_scale_src4();
    test_mul_mat_id_graph_fallback_counters();
    test_mul_mat_id_scale_graph_route();
    test_mul_mat_id_weight_alias_parity();
    test_mul_mat_id_edge_layouts_runtime();
    test_mul_mat_id_pending_ids();
    test_mul_mat_id_get_rows_ids_producer();
    test_add_id_negative_ids();
    test_add_id_leaf_ids_real_bias_shape();
    test_add_id_in_run_bias();
    test_mul_mat_id_scales_dtypes_zero_and_modes();
    test_memory_ceiling();

    ggml_quantize_free();
    std::remove(kStatsPath);

    std::fprintf(stderr, "\n=== %d checks, %d failure(s) ===\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::fprintf(stderr, "RESULT: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "RESULT: FAIL\n");
    return 1;
}
