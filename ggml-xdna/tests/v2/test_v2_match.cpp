#include "xdna-coexec.hpp"

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace xdna::v2;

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

struct CtxGuard {
    ggml_context * ctx = nullptr;
    explicit CtxGuard(size_t bytes = 4u * 1024u * 1024u) {
        ggml_init_params p = { bytes, nullptr, /*no_alloc=*/true };
        ctx = ggml_init(p);
    }
    ~CtxGuard() {
        if (ctx) {
            ggml_free(ctx);
        }
    }
    CtxGuard(const CtxGuard &) = delete;
    CtxGuard & operator=(const CtxGuard &) = delete;
};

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
    return true;
}

// (a) swiglu_split(mul_mat(Wg, x), mul_mat(Wu, x)) with Qwen 9B shapes
void test_swiglu_split_qwen9b() {
    std::fprintf(stderr, "[test] (a) swiglu_split Qwen 9B shapes\n");
    CtxGuard g;
    check(g.ctx != nullptr, "ggml_init");
    if (!g.ctx) return;

    constexpr int64_t K = 4096;
    constexpr int64_t N = 12288;
    constexpr int64_t M = 512;

    ggml_tensor * wg = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q4_K, K, N);
    ggml_tensor * wu = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q4_K, K, N);
    ggml_tensor * x  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, M);

    ggml_tensor * gate   = ggml_mul_mat(g.ctx, wg, x);
    ggml_tensor * up     = ggml_mul_mat(g.ctx, wu, x);
    ggml_tensor * swiglu = ggml_swiglu_split(g.ctx, gate, up);

    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(gf, swiglu);

    const int n_nodes = ggml_graph_n_nodes(gf);
    struct ggml_tensor * const * nodes = ggml_graph_nodes(gf);

    check(n_nodes == 3, "graph has 3 nodes");
    if (n_nodes == 3) {
        check(nodes[0] == gate, "node[0] == gate");
        check(nodes[1] == up, "node[1] == up");
        check(nodes[2] == swiglu, "node[2] == swiglu");
    }

    auto groups = find_sibling_groups(nodes, static_cast<size_t>(n_nodes));
    check(groups.size() == 1, "one sibling group");
    if (groups.size() == 1) {
        check(groups[0].idx.size() == 2, "group size 2");
        if (groups[0].idx.size() == 2) {
            check(groups[0].idx[0] == 0 && groups[0].idx[1] == 1, "group is {0, 1}");
        }
    }
}

// (b) Q/K/V triple gives one group of 3
void test_qkv_triple() {
    std::fprintf(stderr, "[test] (b) Q/K/V triple\n");
    CtxGuard g;
    check(g.ctx != nullptr, "ggml_init");
    if (!g.ctx) return;

    ggml_tensor * wq = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q4_K, 4096, 4096);
    ggml_tensor * wk = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q4_K, 4096, 1024);
    ggml_tensor * wv = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q4_K, 4096, 1024);
    ggml_tensor * x  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 4096, 128);

    ggml_tensor * q = ggml_mul_mat(g.ctx, wq, x);
    ggml_tensor * k = ggml_mul_mat(g.ctx, wk, x);
    ggml_tensor * v = ggml_mul_mat(g.ctx, wv, x);

    ggml_tensor * nodes[3] = { q, k, v };
    auto groups = find_sibling_groups(nodes, 3);
    check(groups.size() == 1, "QKV one group");
    if (groups.size() == 1) {
        check(groups[0].idx.size() == 3, "QKV group size 3");
        if (groups[0].idx.size() == 3) {
            check(groups[0].idx[0] == 0 && groups[0].idx[1] == 1 && groups[0].idx[2] == 2,
                  "QKV group is {0, 1, 2}");
        }
    }
}

// (c) mul(mul_mat(Wg, x), s) between gate and up: no group spans the MUL
void test_intervening_mul() {
    std::fprintf(stderr, "[test] (c) intervening mul breaks group\n");
    CtxGuard g;
    check(g.ctx != nullptr, "ggml_init");
    if (!g.ctx) return;

    ggml_tensor * wg = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q4_K, 4096, 12288);
    ggml_tensor * wu = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q4_K, 4096, 12288);
    ggml_tensor * s  = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, 12288);
    ggml_tensor * x  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 4096, 64);

    ggml_tensor * gate        = ggml_mul_mat(g.ctx, wg, x);
    ggml_tensor * scaled_gate = ggml_mul(g.ctx, gate, s);
    ggml_tensor * up          = ggml_mul_mat(g.ctx, wu, x);
    ggml_tensor * out         = ggml_swiglu_split(g.ctx, scaled_gate, up);

    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(gf, out);

    const int n_nodes = ggml_graph_n_nodes(gf);
    struct ggml_tensor * const * nodes = ggml_graph_nodes(gf);

    int mul_idx = -1;
    for (int i = 0; i < n_nodes; ++i) {
        if (nodes[i] == scaled_gate) {
            mul_idx = i;
            break;
        }
    }
    check(mul_idx > 0, "scaled_gate MUL node found in graph");

    auto groups = find_sibling_groups(nodes, static_cast<size_t>(n_nodes));
    for (const auto & grp : groups) {
        bool has_before = false;
        bool has_after  = false;
        for (size_t idx : grp.idx) {
            if (static_cast<int>(idx) < mul_idx) has_before = true;
            if (static_cast<int>(idx) > mul_idx) has_after = true;
        }
        check(!(has_before && has_after), "no group spans the MUL");
    }
    check(groups.empty(), "no sibling group formed across MUL");
}

// (d) chain y = W2 * (W1 * x): no group
void test_chain_no_group() {
    std::fprintf(stderr, "[test] (d) dependent chain\n");
    CtxGuard g;
    check(g.ctx != nullptr, "ggml_init");
    if (!g.ctx) return;

    ggml_tensor * w1 = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q4_K, 1024, 1024);
    ggml_tensor * w2 = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q4_K, 1024, 1024);
    ggml_tensor * x  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1024, 64);

    ggml_tensor * h = ggml_mul_mat(g.ctx, w1, x);
    ggml_tensor * y = ggml_mul_mat(g.ctx, w2, h);

    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(gf, y);

    auto groups = find_sibling_groups(ggml_graph_nodes(gf), static_cast<size_t>(ggml_graph_n_nodes(gf)));
    check(groups.empty(), "chain produces no groups");
}

// (e) MUL_MAT_ID nodes (Inkling fused gate_up_exps shape {2304, 2*n_ff, 128}): never grouped
void test_mul_mat_id_never_grouped() {
    std::fprintf(stderr, "[test] (e) MUL_MAT_ID never grouped\n");
    CtxGuard g;
    check(g.ctx != nullptr, "ggml_init");
    if (!g.ctx) return;

    constexpr int64_t n_ff = 1536;
    ggml_tensor * as1 = ggml_new_tensor_3d(g.ctx, GGML_TYPE_Q4_K, 2304, 2 * n_ff, 128);
    ggml_tensor * as2 = ggml_new_tensor_3d(g.ctx, GGML_TYPE_Q4_K, 2304, 2 * n_ff, 128);
    ggml_tensor * b   = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 2304, 8, 64);
    ggml_tensor * ids = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, 8, 64);

    ggml_tensor * m1 = ggml_mul_mat_id(g.ctx, as1, b, ids);
    ggml_tensor * m2 = ggml_mul_mat_id(g.ctx, as2, b, ids);

    ggml_tensor * nodes[2] = { m1, m2 };
    auto groups = find_sibling_groups(nodes, 2);
    check(groups.empty(), "MUL_MAT_ID never grouped");
}

// (f) two src1 views with equal view_src+offs: grouped; different offsets: not grouped
void test_src1_views() {
    std::fprintf(stderr, "[test] (f) src1 view matching\n");
    CtxGuard g;
    check(g.ctx != nullptr, "ggml_init");
    if (!g.ctx) return;

    ggml_tensor * w1 = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q4_K, 1024, 1024);
    ggml_tensor * w2 = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q4_K, 1024, 1024);
    ggml_tensor * base = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1024, 128);

    const size_t row_bytes = base->nb[1];
    ggml_tensor * v1 = ggml_view_2d(g.ctx, base, 1024, 64, row_bytes, 0);
    ggml_tensor * v2 = ggml_view_2d(g.ctx, base, 1024, 64, row_bytes, 0);
    ggml_tensor * v3 = ggml_view_2d(g.ctx, base, 1024, 64, row_bytes, 64 * row_bytes);

    // Equal view_src + view_offs + shape -> grouped
    {
        ggml_tensor * m1 = ggml_mul_mat(g.ctx, w1, v1);
        ggml_tensor * m2 = ggml_mul_mat(g.ctx, w2, v2);
        ggml_tensor * nodes[2] = { m1, m2 };
        auto groups = find_sibling_groups(nodes, 2);
        check(groups.size() == 1 && groups[0].idx.size() == 2,
              "equal view_src + view_offs grouped");
    }

    // Different offsets -> not grouped
    {
        ggml_tensor * m1 = ggml_mul_mat(g.ctx, w1, v1);
        ggml_tensor * m2 = ggml_mul_mat(g.ctx, w2, v3);
        ggml_tensor * nodes[2] = { m1, m2 };
        auto groups = find_sibling_groups(nodes, 2);
        check(groups.empty(), "different view_offs not grouped");
    }
}

void test_vm_ceiling() {
    size_t vm_peak_kb = 0, vm_hwm_kb = 0;
    check(read_vm_status(vm_peak_kb, vm_hwm_kb), "/proc/self/status readable");
    std::fprintf(stderr, "  [mem] VmPeak=%.1f MiB, VmHWM=%.1f MiB\n",
                 static_cast<double>(vm_peak_kb) / 1024.0,
                 static_cast<double>(vm_hwm_kb) / 1024.0);
    check(vm_peak_kb <= 250u * 1024u, "VmPeak <= 250 MiB");
}

} // namespace

int main() {
    test_swiglu_split_qwen9b();
    test_qkv_triple();
    test_intervening_mul();
    test_chain_no_group();
    test_mul_mat_id_never_grouped();
    test_src1_views();
    test_vm_ceiling();

    std::fprintf(stderr, "test_v2_match: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
