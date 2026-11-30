#include "xdna-coexec.hpp"
#include "ggml-alloc.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace xdna::v2 {
ggml_backend_t cpu_coengine_backend(const CoEngine * engine) noexcept;
} // namespace xdna::v2

using namespace xdna::v2;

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
    FILE * f = std::fopen("/proc/self/status", "r");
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

int count_dir_entries(const char * path) {
    DIR * d = opendir(path);
    if (!d) {
        return -1;
    }
    int count = 0;
    struct dirent * ent = nullptr;
    while ((ent = readdir(d)) != nullptr) {
        if (std::strcmp(ent->d_name, ".") != 0 && std::strcmp(ent->d_name, "..") != 0) {
            ++count;
        }
    }
    closedir(d);
    return count;
}

ggml_backend_t create_main_cpu_backend(int n_threads) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) {
        return nullptr;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto set_threads = reg
        ? reinterpret_cast<ggml_backend_set_n_threads_t>(
              ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"))
        : nullptr;
    if (set_threads) {
        set_threads(backend, n_threads);
    }
    return backend;
}

} // namespace

int main() {
    constexpr int64_t K = 1024;
    constexpr int64_t N = 256;
    constexpr int64_t M = 96;
    constexpr int64_t SPLIT_M = 40;

    ggml_backend_t main_backend = create_main_cpu_backend(2);
    CHECK(main_backend != nullptr);

    std::unique_ptr<CoEngine> co = make_cpu_coengine(2);
    CHECK(co != nullptr);

    size_t vm_baseline_kb = 0;
    size_t vm_hwm_kb = 0;
    CHECK(read_vm_status(vm_baseline_kb, vm_hwm_kb));

    // Contract basics.
    CHECK(std::strcmp(co->name(), "cpu") == 0);
    CHECK(co->post_submit_failure_recoverable() == true);
    CHECK(!co->can_run(nullptr));

    // Engine backend pointer differs from any other ggml_backend_t we created.
    ggml_backend_t co_backend = cpu_coengine_backend(co.get());
    CHECK(co_backend != nullptr);
    CHECK(co_backend != main_backend);

    // Build tensors in a no_alloc context and allocate on main_backend's host buffer.
    const size_t ctx_bytes = ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false) * 2;
    std::vector<uint8_t> ctx_storage(ctx_bytes);
    struct ggml_init_params params{ctx_bytes, ctx_storage.data(), /*no_alloc=*/true};
    struct ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);

    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    struct ggml_tensor * mm_ref = ggml_mul_mat(ctx, w, x);
    struct ggml_tensor * mm_split = ggml_mul_mat(ctx, w, x);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, main_backend);
    CHECK(buf != nullptr);
    CHECK(ggml_backend_buffer_is_host(buf));

    // Quantize a random 256x1024 matrix to Q4_K with ggml_quantize_chunk.
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> w_f32(static_cast<size_t>(N * K));
    for (float & v : w_f32) {
        v = dist(rng);
    }
    const size_t q_bytes = ggml_quantize_chunk(GGML_TYPE_Q4_K, w_f32.data(), w->data, 0, N, K, nullptr);
    CHECK(q_bytes == ggml_nbytes(w));

    // Fill activations x.
    auto * x_ptr = static_cast<float *>(x->data);
    for (int64_t i = 0; i < M * K; ++i) {
        x_ptr[i] = dist(rng);
    }

    // Whole-M reference compute on main_backend.
    struct ggml_cgraph * ref_graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(ref_graph, mm_ref);
    CHECK(ggml_backend_graph_compute(main_backend, ref_graph) == GGML_STATUS_SUCCESS);

    // Poison mm_split destination before split execution.
    auto * split_ptr = static_cast<float *>(mm_split->data);
    for (int64_t i = 0; i < M * N; ++i) {
        split_ptr[i] = std::numeric_limits<float>::quiet_NaN();
    }

    CHECK(co->can_run(mm_split));
    CHECK(co->submit(CoTask{mm_split, -1, 10}) == CoStatus::DECLINED);
    CHECK(co->submit(CoTask{mm_split, 10, 10}) == CoStatus::DECLINED);
    CHECK(co->submit(CoTask{mm_split, 10, M + 1}) == CoStatus::DECLINED);

    // Submit [40, 96) to the CPU co-engine, and compute [0, 40) concurrently on main_backend.
    CHECK(co->submit(CoTask{mm_split, SPLIT_M, M}) == CoStatus::OK);

    struct ggml_tensor * x_head = ggml_view_2d(ctx, x, K, SPLIT_M, x->nb[1], 0);
    struct ggml_tensor * y_head = ggml_view_2d(ctx, mm_split, N, SPLIT_M, mm_split->nb[1], 0);
    struct ggml_tensor * mm_head = ggml_mul_mat(ctx, w, x_head);
    mm_head->data = y_head->data;
    mm_head->buffer = mm_split->buffer;

    struct ggml_cgraph * head_graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(head_graph, mm_head);
    CHECK(ggml_backend_graph_compute(main_backend, head_graph) == GGML_STATUS_SUCCESS);

    CHECK(co->join() == CoStatus::OK);

    // Compare against whole-M reference: check bit-identical, else NMSE <= 1e-7.
    const auto * ref_ptr = static_cast<const float *>(mm_ref->data);
    size_t bit_mismatches = 0;
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (int64_t i = 0; i < M * N; ++i) {
        uint32_t a_bits = 0;
        uint32_t b_bits = 0;
        std::memcpy(&a_bits, &ref_ptr[i], sizeof(uint32_t));
        std::memcpy(&b_bits, &split_ptr[i], sizeof(uint32_t));
        if (a_bits != b_bits) {
            ++bit_mismatches;
        }
        const double d = static_cast<double>(split_ptr[i]) - static_cast<double>(ref_ptr[i]);
        err_sq += d * d;
        ref_sq += static_cast<double>(ref_ptr[i]) * static_cast<double>(ref_ptr[i]);
    }
    const double nmse = (ref_sq > 0.0) ? (err_sq / ref_sq) : err_sq;
    if (bit_mismatches > 0) {
        std::fprintf(stderr,
                     "test_v2_coengine_cpu: %zu/%lld elements not bit-identical (NMSE=%.3e; "
                     "different M-slice quantization/accumulation path)\n",
                     bit_mismatches, static_cast<long long>(M * N), nmse);
        CHECK(nmse <= 1e-7);
    }

    // 100 submit/join cycles: no thread or fd growth.
    const int tasks_before = count_dir_entries("/proc/self/task");
    const int fds_before = count_dir_entries("/proc/self/fd");
    CHECK(tasks_before > 0);
    CHECK(fds_before > 0);

    for (int iter = 0; iter < 100; ++iter) {
        CHECK(co->submit(CoTask{mm_split, SPLIT_M, M}) == CoStatus::OK);
        CHECK(co->join() == CoStatus::OK);
    }

    const int tasks_after = count_dir_entries("/proc/self/task");
    const int fds_after = count_dir_entries("/proc/self/fd");
    CHECK(tasks_after <= tasks_before);
    CHECK(fds_after <= fds_before);

    // Check memory ceiling (VmHWM <= 250 MiB, VmPeak growth <= 250 MiB).
    size_t vm_peak_kb = 0;
    size_t vm_hwm_now_kb = 0;
    CHECK(read_vm_status(vm_peak_kb, vm_hwm_now_kb));
    const size_t growth_kb = (vm_peak_kb > vm_baseline_kb) ? (vm_peak_kb - vm_baseline_kb) : 0;
    CHECK(growth_kb <= 250u * 1024u);
    CHECK(vm_hwm_now_kb <= 250u * 1024u);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    co.reset();
    ggml_backend_free(main_backend);

    std::printf("test_v2_coengine_cpu: OK (bit_mismatches=%zu, nmse=%.3e, tasks=%d->%d, fds=%d->%d, hwm=%.1f MiB)\n",
                bit_mismatches, nmse, tasks_before, tasks_after, fds_before, fds_after,
                static_cast<double>(vm_hwm_now_kb) / 1024.0);
    return 0;
}
