#include "xdna_common.hpp"
#include "ggml-xdna.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

struct AutotuneOptions {
    std::string out_path;
    bool        quick      = false;
    bool        json       = false;
    int32_t     min_m      = 1;
    int32_t     max_m      = 512;
    int32_t     threads    = 0;
};

struct ShapeSpec {
    int64_t K = 4096;
    int64_t N = 4096;
};

struct DtypeSpec {
    ggml_type   type = GGML_TYPE_BF16;
    const char * name = "BF16";
};

struct BenchEntry {
    std::string dtype;
    int64_t     K                  = 0;
    int64_t     N                  = 0;
    int32_t     M                  = 0;
    double      cpu_ms             = 0.0;
    double      cpu_tflops         = 0.0;
    double      xdna_ms            = 0.0;
    double      xdna_tflops        = 0.0;
    double      stage_bf16_ms      = 0.0;
    std::string xdna_status;
    bool        npu_xclbin_present = false;
};

static std::string default_out_path() {
    const char * cache_env = std::getenv("GGML_XDNA_CACHE_DIR");
    if (cache_env && cache_env[0] != '\0') {
        return std::string(cache_env) + "/tuning_krackan1.json";
    }
    const char * home = std::getenv("HOME");
    if (home && home[0] != '\0') {
        return std::string(home) + "/.cache/ggml-xdna/tuning_krackan1.json";
    }
    return "/tmp/ggml-xdna-cache/tuning_krackan1.json";
}

static std::string json_escape(const std::string & s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\n': oss << "\\n";  break;
            case '\r': oss << "\\r";  break;
            case '\t': oss << "\\t";  break;
            default:   oss << char(c); break;
        }
    }
    return oss.str();
}

static const char * status_to_str(xdna::XdnaDispatchStatus st) noexcept {
    switch (st) {
        case xdna::XdnaDispatchStatus::OK_NPU:               return "OK_NPU";
        case xdna::XdnaDispatchStatus::OK_CPU_FALLBACK:      return "OK_CPU_FALLBACK";
        case xdna::XdnaDispatchStatus::RECOVERED_FROM_FAULT: return "RECOVERED_FROM_FAULT";
        case xdna::XdnaDispatchStatus::FAILED_UNRECOVERABLE: return "FAILED_UNRECOVERABLE";
        default:                                             return "UNKNOWN";
    }
}

static std::vector<uint8_t> make_synthetic_weights(ggml_type wtype, int64_t K, int64_t N) {
    const size_t n_elems = static_cast<size_t>(K) * static_cast<size_t>(N);
    const size_t row_bytes = ggml_row_size(wtype, K);
    const size_t total_bytes = row_bytes * static_cast<size_t>(N);
    std::vector<uint8_t> out(total_bytes, 0);

    std::vector<float> f32_row(static_cast<size_t>(K));
    for (int64_t i = 0; i < K; ++i) {
        f32_row[static_cast<size_t>(i)] = 0.01f * static_cast<float>((i % 17) - 8);
    }

    if (wtype == GGML_TYPE_BF16) {
        std::vector<uint16_t> bf16_row(static_cast<size_t>(K));
        for (int64_t i = 0; i < K; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &f32_row[static_cast<size_t>(i)], sizeof(u));
            u += 0x7fffU + ((u >> 16) & 1U);
            bf16_row[static_cast<size_t>(i)] = static_cast<uint16_t>(u >> 16);
        }
        for (int64_t r = 0; r < N; ++r) {
            std::memcpy(out.data() + static_cast<size_t>(r) * row_bytes, bf16_row.data(), row_bytes);
        }
        return out;
    }

    // Quantize one reference row using ggml_quantize_chunk and tile across N rows
    // so weight initialization stays sub-millisecond even for 4096x14336 matrices.
    (void)n_elems;
    std::vector<uint8_t> qrow(row_bytes, 0);
    const size_t written = ggml_quantize_chunk(wtype, f32_row.data(), qrow.data(), 0, 1, K, nullptr);
    if (written == row_bytes) {
        for (int64_t r = 0; r < N; ++r) {
            std::memcpy(out.data() + static_cast<size_t>(r) * row_bytes, qrow.data(), row_bytes);
        }
    }
    return out;
}

static void print_usage(const char * argv0) {
    std::printf(
        "Usage: %s [--out <path>] [--quick] [--json] [--min-m <M>] [--max-m <M>] [--threads <N>]\n",
        argv0);
}

} // namespace

int main(int argc, char ** argv) {
    AutotuneOptions opts;
    opts.out_path = default_out_path();

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            opts.out_path = argv[++i];
        } else if (arg == "--quick") {
            opts.quick = true;
        } else if (arg == "--json") {
            opts.json = true;
        } else if (arg == "--min-m" && i + 1 < argc) {
            opts.min_m = std::max<int32_t>(1, std::atoi(argv[++i]));
        } else if (arg == "--max-m" && i + 1 < argc) {
            opts.max_m = std::max<int32_t>(1, std::atoi(argv[++i]));
        } else if (arg == "--threads" && i + 1 < argc) {
            opts.threads = std::max<int32_t>(1, std::atoi(argv[++i]));
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (opts.min_m > opts.max_m) {
        std::swap(opts.min_m, opts.max_m);
    }

    // 1. Initialize stock CPU backend dynamically via GGML registry (R-4)
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        std::fprintf(stderr, "ERROR: Stock GGML CPU device not available\n");
        return 1;
    }
    ggml_backend_t cpu_backend = ggml_backend_dev_init(cpu_dev, nullptr);
    if (!cpu_backend) {
        std::fprintf(stderr, "ERROR: Failed to initialize GGML CPU backend\n");
        return 1;
    }
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);

    int32_t n_threads = opts.threads;
    if (n_threads <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        n_threads = hw > 1 ? static_cast<int32_t>(std::max(1u, hw / 2)) : 4;
    }
    auto set_n_threads_fn = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu_dev), "ggml_backend_set_n_threads"));
    if (set_n_threads_fn) {
        set_n_threads_fn(cpu_backend, n_threads);
    }

    // 2. Query ggml-xdna registry & execution engine (works cleanly even without /dev/accel/accel0 or .xclbin)
    ggml_backend_reg_t xdna_reg = ggml_backend_xdna_reg();
    const size_t n_xdna_devs = xdna_reg ? ggml_backend_reg_dev_count(xdna_reg) : 0;
    const bool npu_device_present = (n_xdna_devs > 0);

    ggml_backend_dev_t xdna_dev = npu_device_present ? ggml_backend_reg_dev_get(xdna_reg, 0) : nullptr;
    ggml_backend_buffer_type_t xdna_buft = xdna_dev ? ggml_backend_dev_buffer_type(xdna_dev) : nullptr;
    if (!xdna_buft) {
        xdna_buft = cpu_buft;
    }

    xdna::XdnaDeviceContext fallback_dev_ctx;
    fallback_dev_ctx.name          = "XDNA_DRYRUN";
    fallback_dev_ctx.num_cols      = 8;
    fallback_dev_ctx.num_rows      = 4;
    fallback_dev_ctx.xrt_available = false;

    xdna::XdnaDeviceContext * dev_ctx =
        (xdna_dev && xdna_dev->context)
            ? static_cast<xdna::XdnaDeviceContext *>(xdna_dev->context)
            : &fallback_dev_ctx;

    xdna::XdnaExecEngine engine(dev_ctx);

    const std::vector<ShapeSpec> shapes = opts.quick
        ? std::vector<ShapeSpec>{ {512, 512}, {512, 1024}, {1024, 512} }
        : std::vector<ShapeSpec>{ {4096, 4096}, {4096, 14336}, {14336, 4096} };

    const std::vector<DtypeSpec> dtypes = {
        { GGML_TYPE_BF16, "BF16" },
        { GGML_TYPE_Q4_K, "Q4_K" },
        { GGML_TYPE_Q6_K, "Q6_K" },
    };

    const std::vector<int32_t> all_m = { 1, 8, 16, 32, 64, 128, 256, 512 };
    std::vector<int32_t> m_sweep;
    for (int32_t m : all_m) {
        if (m >= opts.min_m && m <= opts.max_m) {
            m_sweep.push_back(m);
        }
    }
    if (m_sweep.empty()) {
        m_sweep.push_back(opts.min_m);
    }

    std::map<std::string, bool> xclbin_present_map;
    bool any_xclbin_present = false;
    for (const auto & dt : dtypes) {
        const bool present = npu_device_present && engine.has_xclbin_for_dtype(dt.type);
        xclbin_present_map[dt.name] = present;
        any_xclbin_present = any_xclbin_present || present;
    }

    const int n_warmup = 1;
    const int n_iters  = opts.quick ? 1 : 3;

    std::vector<BenchEntry> results;
    std::vector<uint16_t> stage_scratch;

    for (const auto & dt : dtypes) {
        const bool has_xclbin = xclbin_present_map[dt.name];

        for (const auto & sh : shapes) {
            const std::vector<uint8_t> weight_bytes = make_synthetic_weights(dt.type, sh.K, sh.N);

            for (int32_t M : m_sweep) {
                const size_t ctx_bytes = ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2 + 4096;
                struct ggml_init_params ip = { ctx_bytes, nullptr, true };

                struct ggml_context * ctx_cpu = ggml_init(ip);
                struct ggml_context * ctx_xdna = ggml_init(ip);
                if (!ctx_cpu || !ctx_xdna) {
                    if (ctx_xdna) ggml_free(ctx_xdna);
                    if (ctx_cpu)  ggml_free(ctx_cpu);
                    continue;
                }

                struct ggml_tensor * cpu_w = ggml_new_tensor_2d(ctx_cpu, dt.type, sh.K, sh.N);
                struct ggml_tensor * cpu_x = ggml_new_tensor_2d(ctx_cpu, GGML_TYPE_F32, sh.K, M);
                struct ggml_tensor * cpu_y = ggml_mul_mat(ctx_cpu, cpu_w, cpu_x);
                ggml_backend_buffer_t buf_cpu = ggml_backend_alloc_ctx_tensors_from_buft(ctx_cpu, cpu_buft);

                struct ggml_tensor * xdna_w = ggml_new_tensor_2d(ctx_xdna, dt.type, sh.K, sh.N);
                struct ggml_tensor * xdna_x = ggml_new_tensor_2d(ctx_xdna, GGML_TYPE_F32, sh.K, M);
                struct ggml_tensor * xdna_y = ggml_mul_mat(ctx_xdna, xdna_w, xdna_x);
                ggml_backend_buffer_t buf_xdna = ggml_backend_alloc_ctx_tensors_from_buft(ctx_xdna, xdna_buft);

                if (!buf_cpu || !buf_xdna) {
                    if (buf_xdna) ggml_backend_buffer_free(buf_xdna);
                    if (buf_cpu)  ggml_backend_buffer_free(buf_cpu);
                    ggml_free(ctx_xdna);
                    ggml_free(ctx_cpu);
                    continue;
                }

                std::vector<float> act_f32(static_cast<size_t>(sh.K) * static_cast<size_t>(M), 0.25f);
                ggml_backend_tensor_set(cpu_w, weight_bytes.data(), 0, weight_bytes.size());
                ggml_backend_tensor_set(cpu_x, act_f32.data(), 0, act_f32.size() * sizeof(float));
                ggml_backend_tensor_set(xdna_w, weight_bytes.data(), 0, weight_bytes.size());
                ggml_backend_tensor_set(xdna_x, act_f32.data(), 0, act_f32.size() * sizeof(float));

                struct ggml_cgraph * gf_cpu = ggml_new_graph(ctx_cpu);
                ggml_build_forward_expand(gf_cpu, cpu_y);

                for (int w = 0; w < n_warmup; ++w) {
                    ggml_backend_graph_compute(cpu_backend, gf_cpu);
                }
                auto tc0 = std::chrono::steady_clock::now();
                for (int it = 0; it < n_iters; ++it) {
                    ggml_backend_graph_compute(cpu_backend, gf_cpu);
                }
                auto tc1 = std::chrono::steady_clock::now();
                const double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count() /
                                      static_cast<double>(n_iters);

                // Exercise xdna_stage_activations_bf16 directly and measure staging cost
                const size_t m_padded = xdna::xdna_pad_m(static_cast<size_t>(M));
                stage_scratch.resize(m_padded * static_cast<size_t>(sh.K));
                auto ts0 = std::chrono::steady_clock::now();
                xdna::xdna_stage_activations_bf16(
                    xdna_x, stage_scratch.data(), sh.K, M, static_cast<int64_t>(m_padded), 0, 0);
                auto ts1 = std::chrono::steady_clock::now();
                const double stage_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

                // Sync weight buffer if XDNA_Host
                if (xdna::XdnaBufferContext * wctx = xdna::xdna_get_buffer_ctx(xdna_w, nullptr)) {
                    xdna::xdna_sync_buffer_if_dirty(wctx);
                }

                // Measure XdnaExecEngine path (real NPU when .xclbin exists, clean CPU fallback in dry-run)
                xdna::XdnaDispatchStatus xstatus = xdna::XdnaDispatchStatus::OK_CPU_FALLBACK;
                for (int w = 0; w < n_warmup; ++w) {
                    xstatus = engine.execute_mul_mat(xdna_y, cpu_backend);
                }
                auto tx0 = std::chrono::steady_clock::now();
                for (int it = 0; it < n_iters; ++it) {
                    xstatus = engine.execute_mul_mat(xdna_y, cpu_backend);
                }
                auto tx1 = std::chrono::steady_clock::now();
                const double xdna_ms = std::chrono::duration<double, std::milli>(tx1 - tx0).count() /
                                       static_cast<double>(n_iters);

                const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(sh.N) * static_cast<double>(sh.K);
                BenchEntry be;
                be.dtype              = dt.name;
                be.K                  = sh.K;
                be.N                  = sh.N;
                be.M                  = M;
                be.cpu_ms             = cpu_ms;
                be.cpu_tflops         = (cpu_ms > 0.0) ? (flops / (cpu_ms * 1e9)) : 0.0;
                be.xdna_ms            = xdna_ms;
                be.xdna_tflops        = (xdna_ms > 0.0) ? (flops / (xdna_ms * 1e9)) : 0.0;
                be.stage_bf16_ms      = stage_ms;
                be.xdna_status        = status_to_str(xstatus);
                be.npu_xclbin_present = has_xclbin;
                results.push_back(std::move(be));

                ggml_backend_buffer_free(buf_xdna);
                ggml_backend_buffer_free(buf_cpu);
                ggml_free(ctx_xdna);
                ggml_free(ctx_cpu);
            }
        }
    }

    // 3. Compute recommended tuning parameters
    std::map<std::string, int32_t> per_dtype_min_batch;
    int32_t recommended_min_batch = xdna::XDNA_DEFAULT_MIN_BATCH;
    bool found_measured_crossover = false;

    for (const auto & dt : dtypes) {
        int32_t best_m = xdna::XDNA_DEFAULT_MIN_BATCH;
        if (xclbin_present_map[dt.name]) {
            for (int32_t M : m_sweep) {
                double sum_cpu  = 0.0;
                double sum_xdna = 0.0;
                int    cnt      = 0;
                bool   all_npu  = true;
                for (const auto & r : results) {
                    if (r.dtype == dt.name && r.M == M) {
                        sum_cpu  += r.cpu_ms;
                        sum_xdna += r.xdna_ms;
                        ++cnt;
                        if (r.xdna_status != "OK_NPU") {
                            all_npu = false;
                        }
                    }
                }
                if (cnt > 0 && all_npu && sum_xdna < sum_cpu) {
                    best_m = M;
                    if (!found_measured_crossover) {
                        recommended_min_batch    = M;
                        found_measured_crossover = true;
                    } else {
                        recommended_min_batch = std::min(recommended_min_batch, M);
                    }
                    break;
                }
            }
        }
        per_dtype_min_batch[dt.name] = best_m;
    }

    const std::string tile_mode = (opts.max_m > 64) ? "hybrid_xgemm_l_s" : "xgemm_s";
    const uint32_t k_chunk_apr  = (dev_ctx->num_cols <= 4) ? 2048U : xdna::XDNA_APR_K_CHUNK;

    // 4. Build JSON profile
    std::ostringstream json_oss;
    json_oss << "{\n";
    json_oss << "  \"schema_version\": 1,\n"
             << "  \"tool\": \"xdna-autotune\",\n"
             << "  \"target\": \"krackan1\",\n"
             << "  \"quick\": " << (opts.quick ? "true" : "false") << ",\n"
             << "  \"npu_device_present\": " << (npu_device_present ? "true" : "false") << ",\n"
             << "  \"npu_xclbin_present\": " << (any_xclbin_present ? "true" : "false") << ",\n"
             << "  \"dry_run\": " << (any_xclbin_present ? "false" : "true") << ",\n"
             << "  \"cpu_threads\": " << n_threads << ",\n"
             << "  \"array_cols\": " << dev_ctx->num_cols << ",\n"
             << "  \"array_rows\": " << dev_ctx->num_rows << ",\n"
             << "  \"dtype_xclbins\": {\n"
             << "    \"BF16\": " << (xclbin_present_map["BF16"] ? "true" : "false") << ",\n"
             << "    \"Q4_K\": " << (xclbin_present_map["Q4_K"] ? "true" : "false") << ",\n"
             << "    \"Q6_K\": " << (xclbin_present_map["Q6_K"] ? "true" : "false") << "\n"
             << "  },\n"
             << "  \"recommended\": {\n"
             << "    \"min_batch_crossover\": " << recommended_min_batch << ",\n"
             << "    \"crossover_source\": \"" << (found_measured_crossover ? "measured_npu" : "default_r6_dry_run") << "\",\n"
             << "    \"tile_mode\": \"" << tile_mode << "\",\n"
             << "    \"k_chunk_apr\": " << k_chunk_apr << ",\n"
             << "    \"n_macro_bf16_q4k\": " << xdna::XDNA_N_STEP << ",\n"
             << "    \"n_macro_q6k\": " << xdna::XDNA_N_STEP_Q6K << ",\n"
             << "    \"per_dtype_min_batch\": {\n"
             << "      \"BF16\": " << per_dtype_min_batch["BF16"] << ",\n"
             << "      \"Q4_K\": " << per_dtype_min_batch["Q4_K"] << ",\n"
             << "      \"Q6_K\": " << per_dtype_min_batch["Q6_K"] << "\n"
             << "    }\n"
             << "  },\n"
             << "  \"benchmarks\": [\n";

    for (size_t i = 0; i < results.size(); ++i) {
        const auto & r = results[i];
        json_oss << "    {\n"
                 << "      \"dtype\": \"" << json_escape(r.dtype) << "\",\n"
                 << "      \"K\": " << r.K << ",\n"
                 << "      \"N\": " << r.N << ",\n"
                 << "      \"M\": " << r.M << ",\n"
                 << "      \"cpu_ms\": " << std::fixed << std::setprecision(4) << r.cpu_ms << ",\n"
                 << "      \"cpu_tflops\": " << std::setprecision(4) << r.cpu_tflops << ",\n"
                 << "      \"xdna_ms\": " << std::setprecision(4) << r.xdna_ms << ",\n"
                 << "      \"xdna_tflops\": " << std::setprecision(4) << r.xdna_tflops << ",\n"
                 << "      \"stage_bf16_ms\": " << std::setprecision(4) << r.stage_bf16_ms << ",\n"
                 << "      \"xdna_status\": \"" << json_escape(r.xdna_status) << "\",\n"
                 << "      \"npu_xclbin_present\": " << (r.npu_xclbin_present ? "true" : "false") << "\n"
                 << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    json_oss << "  ]\n}\n";

    // Write output JSON file
    try {
        std::filesystem::path p(opts.out_path);
        if (p.has_parent_path()) {
            std::filesystem::create_directories(p.parent_path());
        }
        std::ofstream ofs(p);
        if (!ofs.is_open()) {
            std::fprintf(stderr, "ERROR: Failed to open output file: %s\n", opts.out_path.c_str());
            ggml_backend_free(cpu_backend);
            return 1;
        }
        ofs << json_oss.str();
        ofs.close();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ERROR: Failed to write %s: %s\n", opts.out_path.c_str(), e.what());
        ggml_backend_free(cpu_backend);
        return 1;
    }

    if (opts.json) {
        std::cout << json_oss.str();
    } else {
        std::printf("=== xdna-autotune (M5 Profile Generator) ===\n");
        std::printf("NPU device=%s  xclbin_present=%s  cpu_threads=%d\n",
                    npu_device_present ? "yes" : "no",
                    any_xclbin_present ? "yes" : "no (dry-run)",
                    n_threads);
        std::printf("Recommended: min_batch_crossover=%d  tile_mode=%s  k_chunk_apr=%u\n",
                    recommended_min_batch, tile_mode.c_str(), k_chunk_apr);
        std::printf("Benchmarked %zu (dtype, K, N, M) points -> %s\n",
                    results.size(), opts.out_path.c_str());
    }

    ggml_backend_free(cpu_backend);
    return 0;
}
