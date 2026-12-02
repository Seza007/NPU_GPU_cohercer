// WP-21 integration test: XDNA graph_compute with CPU co-engine in no-XRT/no-bundle ACCEL mode.
#include "ggml-xdna.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__,  \
                         __LINE__);                                              \
            return 1;                                                            \
        }                                                                        \
    } while (0)

namespace {

bool read_vm_status(size_t & vm_peak_kb, size_t & vm_hwm_kb) {
    vm_peak_kb = 0;
    vm_hwm_kb  = 0;
    std::FILE * f = std::fopen("/proc/self/status", "r");
    if (!f) {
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
    return true;
}

bool json_u64_in(const std::string & text, size_t search_from, const char * key, uint64_t & value) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t pos = text.find(pat, search_from);
    if (pos == std::string::npos) {
        return false;
    }
    size_t i = pos + pat.size();
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) {
        ++i;
    }
    if (i >= text.size() || text[i] != ':') {
        return false;
    }
    ++i;
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) {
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
    value = parsed_value;
    return true;
}

std::string read_file_text(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void set_backend_threads(ggml_backend_reg_t reg, ggml_backend_t backend, int n_threads) {
    if (!reg || !backend) {
        return;
    }
    auto fn = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    if (fn) {
        fn(backend, n_threads);
    }
}

void poison_f32(struct ggml_tensor * t) {
    if (!t || !t->data) {
        return;
    }
    const int64_t n = ggml_nelements(t);
    auto * p = static_cast<float *>(t->data);
    for (int64_t i = 0; i < n; ++i) {
        p[i] = std::numeric_limits<float>::quiet_NaN();
    }
}

bool compare_f32(const std::vector<float> & ref, const float * got, size_t n,
                 size_t & bit_mismatches, double & nmse) {
    bit_mismatches = 0;
    double err_sq  = 0.0;
    double ref_sq  = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) {
            return false;
        }
        uint32_t a = 0;
        uint32_t b = 0;
        std::memcpy(&a, &ref[i], sizeof(uint32_t));
        std::memcpy(&b, &got[i], sizeof(uint32_t));
        if (a != b) {
            ++bit_mismatches;
        }
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        err_sq += d * d;
        ref_sq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    nmse = (ref_sq > 0.0) ? (err_sq / ref_sq) : err_sq;
    return bit_mismatches == 0 && nmse <= 1e-7; // rows are independent: must be bit-identical
}

} // namespace

int main() {
    const std::string pid_str    = std::to_string(static_cast<long>(::getpid()));
    const std::string stats_path = "/tmp/test_v2_integration_cpu_stats_" + pid_str + ".json";
    const std::string tsv_path   = "/tmp/test_v2_integration_cpu_table_" + pid_str + ".tsv";

    std::remove(stats_path.c_str());
    std::remove(tsv_path.c_str());

    // Configure ACCEL mode and telemetry before first XdnaConfig::get().
    // Keep compute threads = 1 so TSAN runs stay free of libgomp false positives.
    CHECK(::setenv("GGML_XDNA_MODE", "accel", 1) == 0);
    CHECK(::setenv("GGML_XDNA_STATS_OUT", stats_path.c_str(), 1) == 0);
    CHECK(::setenv("GGML_XDNA_V2_CPU_THREADS", "1", 1) == 0);
    CHECK(::setenv("OMP_NUM_THREADS", "1", 1) == 0);

    {
        std::ofstream tsv(tsv_path, std::ios::binary | std::ios::trunc);
        CHECK(bool(tsv));
        tsv << "# synthetic split table for WP-21 integration test\n";
        tsv << "q4_K 256 256 1000.0 1000.0\n";
        tsv.flush();
        CHECK(bool(tsv));
    }

    ggml_backend_reg_t reg = ggml_backend_xdna_reg();
    CHECK(reg != nullptr);
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    CHECK(dev != nullptr);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    CHECK(buft != nullptr);

    constexpr int64_t K = 256;
    constexpr int64_t N = 256;
    constexpr int64_t M = 128;

    const size_t ctx_bytes = ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false) * 2;
    std::vector<uint8_t> ctx_storage(ctx_bytes);
    struct ggml_init_params params{ctx_bytes, ctx_storage.data(), /*no_alloc=*/true};
    struct ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);

    struct ggml_tensor * wg     = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
    struct ggml_tensor * wu     = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
    struct ggml_tensor * x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    struct ggml_tensor * gate   = ggml_mul_mat(ctx, wg, x);
    struct ggml_tensor * up     = ggml_mul_mat(ctx, wu, x);
    struct ggml_tensor * swiglu = ggml_swiglu_split(ctx, gate, up);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    CHECK(buf != nullptr);
    CHECK(ggml_backend_buffer_is_host(buf));

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> wg_f32(static_cast<size_t>(N * K));
    std::vector<float> wu_f32(static_cast<size_t>(N * K));
    for (size_t i = 0; i < wg_f32.size(); ++i) {
        wg_f32[i] = dist(rng);
        wu_f32[i] = dist(rng);
    }
    CHECK(ggml_quantize_chunk(GGML_TYPE_Q4_K, wg_f32.data(), wg->data, 0, N, K, nullptr) == ggml_nbytes(wg));
    CHECK(ggml_quantize_chunk(GGML_TYPE_Q4_K, wu_f32.data(), wu->data, 0, N, K, nullptr) == ggml_nbytes(wu));

    auto * x_ptr = static_cast<float *>(x->data);
    for (int64_t i = 0; i < M * K; ++i) {
        x_ptr[i] = dist(rng);
    }

    struct ggml_cgraph * gf_swiglu = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(gf_swiglu, swiglu);

    struct ggml_cgraph * gf_single = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(gf_single, gate);

    // 1. Baseline with GGML_XDNA_V2_COEXEC=off
    CHECK(::setenv("GGML_XDNA_V2_COEXEC", "off", 1) == 0);
    CHECK(::unsetenv("GGML_XDNA_V2_SPLIT_TABLE") == 0);

    ggml_backend_t be_off = ggml_backend_dev_init(dev, nullptr);
    CHECK(be_off != nullptr);
    set_backend_threads(reg, be_off, 1);

    // Sample VmPeak baseline after backend registry enumeration (which maps Vulkan/RADV VA).
    size_t vm_baseline_kb = 0;
    size_t vm_hwm_kb      = 0;
    CHECK(read_vm_status(vm_baseline_kb, vm_hwm_kb));

    poison_f32(gate);
    poison_f32(up);
    poison_f32(swiglu);
    CHECK(ggml_backend_graph_compute(be_off, gf_swiglu) == GGML_STATUS_SUCCESS);

    const size_t swiglu_elems = static_cast<size_t>(ggml_nelements(swiglu));
    const size_t gate_elems   = static_cast<size_t>(ggml_nelements(gate));
    std::vector<float> ref_swiglu(swiglu_elems);
    std::vector<float> ref_gate(gate_elems);
    std::memcpy(ref_swiglu.data(), swiglu->data, swiglu_elems * sizeof(float));
    std::memcpy(ref_gate.data(), gate->data, gate_elems * sizeof(float));
    ggml_backend_free(be_off);

    // 2. GGML_XDNA_V2_COEXEC=cpu with split table:
    //    - gf_swiglu triggers a node-level 1+1 split on {gate, up} (co_rows=128)
    //    - gf_single triggers an M-split on {gate} (co_rows=64)
    CHECK(::setenv("GGML_XDNA_V2_COEXEC", "cpu", 1) == 0);
    CHECK(::setenv("GGML_XDNA_V2_SPLIT_TABLE", tsv_path.c_str(), 1) == 0);

    ggml_backend_t be_cpu = ggml_backend_dev_init(dev, nullptr);
    CHECK(be_cpu != nullptr);
    set_backend_threads(reg, be_cpu, 1);

    poison_f32(gate);
    poison_f32(up);
    poison_f32(swiglu);
    CHECK(ggml_backend_graph_compute(be_cpu, gf_swiglu) == GGML_STATUS_SUCCESS);

    size_t bit_mismatches_swiglu = 0;
    double nmse_swiglu           = 0.0;
    CHECK(compare_f32(ref_swiglu, static_cast<const float *>(swiglu->data), swiglu_elems,
                      bit_mismatches_swiglu, nmse_swiglu));

    poison_f32(gate);
    CHECK(ggml_backend_graph_compute(be_cpu, gf_single) == GGML_STATUS_SUCCESS);

    size_t bit_mismatches_gate = 0;
    double nmse_gate           = 0.0;
    CHECK(compare_f32(ref_gate, static_cast<const float *>(gate->data), gate_elems,
                      bit_mismatches_gate, nmse_gate));

    ggml_backend_free(be_cpu);

    // Verify stats JSON has v2_coexec fields with co_tasks > 0 and per_shape co_rows >= 192.
    const std::string stats_json = read_file_text(stats_path);
    const size_t v2_pos = stats_json.find("\"v2_coexec\"");
    CHECK(v2_pos != std::string::npos);
    CHECK(stats_json.find("\"mode\": \"cpu\"", v2_pos) != std::string::npos);

    uint64_t waves = 0, co_tasks = 0, co_rerouted = 0, co_recovered = 0, co_rows = 0;
    CHECK(json_u64_in(stats_json, v2_pos, "waves", waves) && waves >= 2);
    CHECK(json_u64_in(stats_json, v2_pos, "co_tasks", co_tasks) && co_tasks >= 2);
    CHECK(json_u64_in(stats_json, v2_pos, "co_rerouted", co_rerouted) && co_rerouted == 0);
    CHECK(json_u64_in(stats_json, v2_pos, "co_recovered", co_recovered) && co_recovered == 0);

    const size_t shape_pos = stats_json.find("\"q4k_n256_k256\"", v2_pos);
    CHECK(shape_pos != std::string::npos);
    CHECK(json_u64_in(stats_json, shape_pos, "co_rows", co_rows) && co_rows >= 192);

    // 3. GGML_XDNA_V2_COEXEC=vulkan without Vulkan co-engine logs 1 warning and behaves as off.
    CHECK(::setenv("GGML_XDNA_V2_COEXEC", "vulkan", 1) == 0);
    ggml_backend_t be_vk = ggml_backend_dev_init(dev, nullptr);
    CHECK(be_vk != nullptr);
    set_backend_threads(reg, be_vk, 1);

    poison_f32(gate);
    poison_f32(up);
    poison_f32(swiglu);
    CHECK(ggml_backend_graph_compute(be_vk, gf_swiglu) == GGML_STATUS_SUCCESS);

    size_t bit_mismatches_vk = 0;
    double nmse_vk           = 0.0;
    CHECK(compare_f32(ref_swiglu, static_cast<const float *>(swiglu->data), swiglu_elems,
                      bit_mismatches_vk, nmse_vk));
    ggml_backend_free(be_vk);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    std::remove(stats_path.c_str());
    std::remove(tsv_path.c_str());

    size_t vm_peak_kb    = 0;
    size_t vm_hwm_now_kb = 0;
    CHECK(read_vm_status(vm_peak_kb, vm_hwm_now_kb));
    const size_t growth_kb = (vm_peak_kb > vm_baseline_kb) ? (vm_peak_kb - vm_baseline_kb) : 0;
    CHECK(growth_kb <= 250u * 1024u);
    CHECK(vm_hwm_now_kb <= 250u * 1024u);

    std::printf("test_v2_integration_cpu: OK (swiglu_mismatches=%zu, gate_mismatches=%zu, "
                "waves=%llu, co_tasks=%llu, co_rows=%llu, hwm=%.1f MiB)\n",
                bit_mismatches_swiglu, bit_mismatches_gate,
                static_cast<unsigned long long>(waves),
                static_cast<unsigned long long>(co_tasks),
                static_cast<unsigned long long>(co_rows),
                static_cast<double>(vm_hwm_now_kb) / 1024.0);
    return 0;
}
