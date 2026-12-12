// CPU MUL_MAT timing per (dtype, N, K, M) with the same ggml CPU backend the XDNA HAX
// fallback uses. Companion to kernels/iron/xrt_harness.py qgemm (NPU side).
//   g++ -O2 -std=c++17 -I$LLAMA/ggml/include cpu_mulmat_bench.cpp -L$LLAMA/build/bin -lggml-cpu -lggml-base -lggml \
//       -Wl,-rpath,$LLAMA/build/bin -o cpu_mulmat_bench
//   ./cpu_mulmat_bench <threads> <iters>
#include "ggml.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

struct Shape { ggml_type t; const char * name; int64_t N, K; };

int main(int argc, char ** argv) {
    const int threads = argc > 1 ? atoi(argv[1]) : 8;
    const int iters   = argc > 2 ? atoi(argv[2]) : 3;
    const Shape shapes[] = {
        { GGML_TYPE_Q6_K, "q6k", 5120, 17408 }, { GGML_TYPE_Q6_K, "q6k", 10240, 5120 }, { GGML_TYPE_Q6_K, "q6k", 1024, 5120 },
        { GGML_TYPE_Q4_K, "q4k", 17408, 5120 }, { GGML_TYPE_Q4_K, "q4k", 5120, 17408 }, { GGML_TYPE_Q4_K, "q4k", 1024, 5120 },
    };
    const int64_t Ms[] = { 1, 8, 32, 128, 512 };
    for (const Shape & s : shapes) {
        const size_t wbytes = ggml_row_size(s.t, s.K) * s.N;
        ggml_init_params ip = { wbytes + (size_t)s.K * 512 * 4 + (size_t)s.N * 512 * 4 + (256u << 20), nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, s.t, s.K, s.N);
        // random bytes are valid quant blocks for q4_K/q6_K except the fp16 scale fields; clamp them to a finite value
        uint8_t * d = (uint8_t *) w->data;
        srand(1);
        for (size_t i = 0; i < wbytes; ++i) d[i] = (uint8_t)(rand() & 0xff);
        const size_t blk = ggml_type_size(s.t);
        for (size_t b = 0; b < wbytes / blk; ++b) {
            uint8_t * p = d + b * blk;
            ggml_fp16_t h = ggml_fp32_to_fp16(0.01f);
            if (s.t == GGML_TYPE_Q6_K) { memcpy(p + 208, &h, 2); }          // d at end
            else { memcpy(p, &h, 2); memcpy(p + 2, &h, 2); }                // d, dmin first
        }
        for (int64_t M : Ms) {
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.K, M);
            float * xd = (float *) x->data;
            for (int64_t i = 0; i < s.K * M; ++i) xd[i] = (float)((i * 2654435761u) % 1000) / 1000.0f - 0.5f;
            ggml_tensor * y = ggml_mul_mat(ctx, w, x);
            ggml_cgraph * g = ggml_new_graph(ctx);
            ggml_build_forward_expand(g, y);
            std::vector<double> ts;
            for (int it = 0; it < iters + 1; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                ggml_graph_compute_with_ctx(ctx, g, threads);
                auto t1 = std::chrono::steady_clock::now();
                if (it > 0) ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            std::sort(ts.begin(), ts.end());
            const double p50 = ts[ts.size() / 2];
            std::printf("[cpu %s] M=%lld N=%lld K=%lld threads=%d p50_us=%.1f GFLOPS=%.1f\n", s.name, (long long)M,
                        (long long)s.N, (long long)s.K, threads, p50, 2.0 * M * s.N * s.K / (p50 * 1e-6) / 1e9);
            std::fflush(stdout);
        }
        ggml_free(ctx);
    }
    return 0;
}
