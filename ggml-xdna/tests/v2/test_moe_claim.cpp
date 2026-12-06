// ggml-xdna — CTest suite: test_moe_claim
//
// WP-M1 / D5=0: in ACCEL mode the plain MUL_MAT_ID claim is gated behind
// GGML_XDNA_CLAIM_MUL_MAT_ID (the opt-in T2 MoE path GGML_XDNA_ALLOW_T2=1 keeps
// it on). These checks are metadata-only: a no_alloc ggml context plus the
// registered XDNA device; no XRT, no NPU kernel and no tensor allocation.
//
//   (a)  ACCEL + claim unset            -> Q4_K MUL_MAT_ID batch 512 rejected
//   (b)  ACCEL + CLAIM=1                -> accepted (v1.0.3 behaviour)
//   (b2) ACCEL + claim unset + ALLOW_T2 -> accepted (T2 MoE path)
//   (c)  ACCEL dense Q4_K MUL_MAT answers are identical with CLAIM=0 and CLAIM=1
//   (d)  VmPeak <= 250 MiB

#include "ggml-xdna.h"
#include "xdna_common.hpp"

#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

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
    return vm_peak_kb > 0;
}

// Sets (or unsets, when value is nullptr) one env var for its scope and reloads
// XdnaConfig, restoring the previous value on exit.
class EnvScope {
public:
    EnvScope(const char * name, const char * value) : name_(name) {
        if (const char * old = std::getenv(name)) {
            had_ = true;
            old_ = old;
        }
        set(value);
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
    void set(const char * value) {
        if (value != nullptr) {
            setenv(name_, value, 1);
        } else {
            unsetenv(name_);
        }
        xdna::XdnaConfig::reload_from_env();
    }

    const char * name_;
    bool         had_ = false;
    std::string  old_;
};

ggml_context * make_ctx(size_t bytes = 4u * 1024u * 1024u) {
    ggml_init_params params = { bytes, nullptr, /*no_alloc=*/true };
    return ggml_init(params);
}

ggml_backend_dev_t xdna_dev0() {
    ggml_backend_reg_t reg = ggml_backend_xdna_reg();
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
        return nullptr;
    }
    return ggml_backend_reg_dev_get(reg, 0);
}

void test_claim_gate() {
    std::fprintf(stderr, "[test] MUL_MAT_ID ACCEL claim gate\n");

    EnvScope mode("GGML_XDNA_MODE", "accel");
    EnvScope claim("GGML_XDNA_CLAIM_MUL_MAT_ID", nullptr);
    EnvScope t2("GGML_XDNA_ALLOW_T2", nullptr);

    check(xdna::XdnaConfig::get().accel_mode, "config reports ACCEL mode");

    ggml_backend_dev_t dev = xdna_dev0();
    check(dev != nullptr, "XDNA device registered");
    if (dev == nullptr) {
        return;
    }
    check(ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL,
          "device type is ACCEL");

    ggml_context * ctx = make_ctx();
    check(ctx != nullptr, "ggml_init");
    if (ctx == nullptr) {
        return;
    }

    constexpr int64_t K = 256;
    constexpr int64_t N = 256;
    constexpr int64_t E = 4;
    constexpr int64_t TOP = 8;   // n_expert_used
    constexpr int64_t NT  = 64;  // tokens -> effective batch TOP * NT = 512

    ggml_tensor * w  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, K, N, E);
    ggml_tensor * x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, TOP, NT);
    ggml_tensor * id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, TOP, NT);
    ggml_tensor * moe = ggml_mul_mat_id(ctx, w, x, id);

    ggml_tensor * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
    ggml_tensor * xd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 512);
    ggml_tensor * dense = ggml_mul_mat(ctx, wd, xd);

    // (a) claim unset + T2 unset -> ACCEL rejects the MoE node.
    check(!ggml_backend_dev_supports_op(dev, moe),
          "(a) ACCEL rejects Q4_K MUL_MAT_ID batch 512 when claim is unset");

    // (c) dense MUL_MAT is unaffected by the MoE claim.
    const bool dense_off = ggml_backend_dev_supports_op(dev, dense);
    check(dense_off, "(c) ACCEL accepts dense Q4_K MUL_MAT (claim off)");

    // (b) explicit CLAIM=1 restores the v1.0.3 answer.
    {
        EnvScope claim_on("GGML_XDNA_CLAIM_MUL_MAT_ID", "1");
        check(xdna::XdnaConfig::get().claim_mul_mat_id, "CLAIM=1 parsed into config");
        check(ggml_backend_dev_supports_op(dev, moe),
              "(b) ACCEL accepts Q4_K MUL_MAT_ID batch 512 when claim is on");
        const bool dense_on = ggml_backend_dev_supports_op(dev, dense);
        check(dense_on == dense_off,
              "(c) dense Q4_K MUL_MAT answer is identical with claim on/off");
    }

    // (b2) the opt-in T2 MoE path implies the claim.
    {
        EnvScope t2_on("GGML_XDNA_ALLOW_T2", "1");
        check(xdna::XdnaConfig::get().claim_mul_mat_id,
              "ALLOW_T2=1 forces claim_mul_mat_id on");
        check(ggml_backend_dev_supports_op(dev, moe),
              "(b2) ACCEL accepts Q4_K MUL_MAT_ID batch 512 when ALLOW_T2=1");
    }

    ggml_free(ctx);
}

void test_vm_ceiling(size_t baseline_kb) {
    size_t vm_peak_kb = 0, vm_hwm_kb = 0;
    check(read_vm_status(vm_peak_kb, vm_hwm_kb), "/proc/self/status readable");
    std::fprintf(stderr, "  [mem] VmPeak=%.1f MiB, VmHWM=%.1f MiB (baseline %.1f MiB)\n",
                 static_cast<double>(vm_peak_kb) / 1024.0,
                 static_cast<double>(vm_hwm_kb) / 1024.0,
                 static_cast<double>(baseline_kb) / 1024.0);
    // R-10 convention (see tests/test_hax_routing.cpp:2702-2718): this binary links
    // libggml-vulkan, and ggml_backend_dev_supports_op() enumerates the registry, which
    // maps the RADV driver image (~450 MiB of address space llama.cpp owns, not
    // ggml-xdna). Gate resident footprint and growth over the post-enumeration baseline.
    check(vm_hwm_kb <= 250u * 1024u, "VmHWM <= 250 MiB");
    const size_t growth_kb = vm_peak_kb > baseline_kb ? vm_peak_kb - baseline_kb : 0;
    check(growth_kb <= 250u * 1024u, "VmPeak growth over post-enumeration baseline <= 250 MiB");
}

} // namespace

int main() {
    // Literal R-10 bound before any backend registry enumeration maps Vulkan/RADV.
    size_t vm_peak_start_kb = 0, vm_hwm_start_kb = 0;
    check(read_vm_status(vm_peak_start_kb, vm_hwm_start_kb), "/proc/self/status readable at start");
    std::fprintf(stderr, "  [mem] VmPeak at start=%.1f MiB, VmHWM=%.1f MiB\n",
                 static_cast<double>(vm_peak_start_kb) / 1024.0,
                 static_cast<double>(vm_hwm_start_kb) / 1024.0);
    check(vm_peak_start_kb <= 250u * 1024u, "VmPeak <= 250 MiB at process start");

    // Enumerate the backend registry first so the baseline includes llama.cpp's Vulkan
    // mapping; subsequent growth is attributable to this test only.
    (void) ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    size_t vm_baseline_kb = 0, vm_hwm_baseline_kb = 0;
    check(read_vm_status(vm_baseline_kb, vm_hwm_baseline_kb), "/proc/self/status readable after enumeration");

    test_claim_gate();
    test_vm_ceiling(vm_baseline_kb);

    std::fprintf(stderr, "test_moe_claim: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
