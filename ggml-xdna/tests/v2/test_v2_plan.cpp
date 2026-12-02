// ggml-xdna v2 — CTest suite: split table and wave planner (WP-03).
//
// Covers SplitTable::load_tsv (§3.1 TSV format, error semantics, duplicate keys) and
// plan_wave (all-NPU fallbacks, node-level 1+1, M-split rounding, the coverage property
// over seeded random waves, determinism, and tie-breaking).
//
// WP-02 owns find_sibling_groups. It is not implemented in any WP-03 source file; this test
// carries a __attribute__((weak)) fallback so the planner test links before WP-02 lands. A
// strong definition from WP-02 overrides it at link time.

#include "xdna-coexec.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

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

void expect_eq_u64(const char * label, uint64_t got, uint64_t want) {
    ++g_checks;
    if (got != want) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s: got %llu want %llu\n", label,
                     static_cast<unsigned long long>(got),
                     static_cast<unsigned long long>(want));
    }
}

// VmPeak from /proc/self/status, bounded at 250 MiB as every ggml-xdna test does (R-10).
bool vm_peak_within_budget() {
    std::ifstream status("/proc/self/status");
    if (!status.is_open()) {
        return true; // non-Linux: nothing to assert
    }
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmPeak:", 0) != 0) {
            continue;
        }
        const size_t pos = line.find_first_of("0123456789");
        if (pos == std::string::npos) {
            return false;
        }
        const unsigned long long kb = std::strtoull(line.c_str() + pos, nullptr, 10);
        return kb <= 250ULL * 1024ULL;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Test-local weak fallback for WP-02's matcher (see the file header).
// ---------------------------------------------------------------------------
namespace local {

bool same_src1(const ggml_tensor * a, const ggml_tensor * b) noexcept {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    if (a == b) {
        return true;
    }
    if (a->view_src == nullptr || a->view_src != b->view_src) {
        return false;
    }
    if (a->view_offs != b->view_offs) {
        return false;
    }
    return a->ne[0] == b->ne[0] && a->ne[1] == b->ne[1] && a->ne[2] == b->ne[2] &&
           a->ne[3] == b->ne[3];
}

bool reads_dst(const ggml_tensor * reader, const ggml_tensor * dst) noexcept {
    if (reader == nullptr) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (reader->src[i] == dst) {
            return true;
        }
    }
    return reader->view_src == dst;
}

} // namespace local

} // namespace

// Weak stand-in for WP-02. A strong definition in src/v2/xdna-coexec-match.cpp wins at link
// time; this one only exists so this test links (and the planner's node-level candidate has
// groups to work with) before WP-02 lands.
namespace xdna::v2 {

__attribute__((weak)) std::vector<SiblingGroup> find_sibling_groups(struct ggml_tensor * const * nodes,
                                                                   size_t n) {
    std::vector<SiblingGroup> groups;
    if (nodes == nullptr) {
        return groups;
    }

    std::vector<char> claimed(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if (claimed[i] != 0 || nodes[i] == nullptr || nodes[i]->op != GGML_OP_MUL_MAT) {
            continue;
        }
        SiblingGroup group;
        group.idx.push_back(i);
        for (size_t j = i + 1; j < n; ++j) {
            if (claimed[j] != 0 || nodes[j] == nullptr || nodes[j]->op != GGML_OP_MUL_MAT) {
                continue;
            }
            if (!local::same_src1(nodes[i]->src[1], nodes[j]->src[1])) {
                continue;
            }
            bool conflict = false;
            for (const size_t k : group.idx) {
                if (local::reads_dst(nodes[j], nodes[k]) || local::reads_dst(nodes[k], nodes[j])) {
                    conflict = true;
                    break;
                }
            }
            if (conflict) {
                continue;
            }
            group.idx.push_back(j);
            claimed[j] = 1;
        }
        claimed[i] = 1;
        if (group.idx.size() >= 2) {
            groups.push_back(std::move(group));
        }
    }
    return groups;
}

} // namespace xdna::v2

namespace {

class StubCoEngine final : public xdna::v2::CoEngine {
public:
    bool can_run_ = true;

    const char * name() const noexcept override { return "stub"; }

    bool can_run(const struct ggml_tensor * /*node*/) const noexcept override { return can_run_; }

    xdna::v2::CoStatus submit(const xdna::v2::CoTask & /*task*/) noexcept override {
        return xdna::v2::CoStatus::OK;
    }

    xdna::v2::CoStatus join() noexcept override { return xdna::v2::CoStatus::OK; }

    bool post_submit_failure_recoverable() const noexcept override { return true; }
};

ggml_context * make_ctx(size_t bytes = 16u * 1024u * 1024u) {
    ggml_init_params params = {bytes, nullptr, /*no_alloc=*/true};
    return ggml_init(params);
}

// gate/up style pair: both read the same src1 x, distinct weights.
struct Pair {
    ggml_tensor * gate = nullptr;
    ggml_tensor * up   = nullptr;
};

Pair make_pair(ggml_context * ctx, enum ggml_type wtype, int64_t k, int64_t n, int64_t m) {
    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    ggml_tensor * wg = ggml_new_tensor_2d(ctx, wtype, k, n);
    ggml_tensor * wu = ggml_new_tensor_2d(ctx, wtype, k, n);
    Pair pair;
    pair.gate = ggml_mul_mat(ctx, wg, x);
    pair.up   = ggml_mul_mat(ctx, wu, x);
    return pair;
}

bool rows_cover_exactly_once(const xdna::v2::WavePlan & plan, ggml_tensor * const * nodes,
                             size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (nodes[i] == nullptr) {
            continue;
        }
        const int64_t m = nodes[i]->ne[1];
        std::vector<int> hits(static_cast<size_t>(m), 0);

        const auto mark = [&](const xdna::v2::CoTask & task, bool & ok) {
            size_t idx = n;
            for (size_t j = 0; j < n; ++j) {
                if (nodes[j] == task.node) {
                    idx = j;
                    break;
                }
            }
            if (idx != i) {
                return;
            }
            if (task.m_begin < 0 || task.m_end > m || task.m_begin >= task.m_end) {
                ok = false;
                return;
            }
            for (int64_t r = task.m_begin; r < task.m_end; ++r) {
                ++hits[static_cast<size_t>(r)];
            }
        };

        bool ok = true;
        for (const xdna::v2::CoTask & task : plan.npu) {
            mark(task, ok);
        }
        for (const xdna::v2::CoTask & task : plan.co) {
            mark(task, ok);
        }
        if (!ok) {
            return false;
        }
        for (const int hit : hits) {
            if (hit != 1) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Split table
// ---------------------------------------------------------------------------
void test_table_good() {
    const std::string text =
        "# dtype N K npu_ns_per_row co_ns_per_row\n"
        "q4_K 12288 4096 120.5 480.25   # ffn_up\n"
        "\n"
        "q6_K 4096 4096 100 200\n";

    xdna::v2::SplitTable table;
    std::string err = "stale";
    const bool ok = table.load_tsv(text, &err);
    expect(ok, "good TSV loads");
    expect(err.empty(), "good TSV leaves no error");
    expect_eq_u64("good TSV size", table.size(), 2);

    const xdna::v2::ShapeKey q4k{GGML_TYPE_Q4_K, 12288, 4096};
    const xdna::v2::SplitEntry * e = table.find(q4k);
    expect(e != nullptr, "q4_K entry found");
    if (e != nullptr) {
        expect(e->npu_ns_per_row > 120.4 && e->npu_ns_per_row < 120.6, "q4_K npu rate");
        expect(e->co_ns_per_row > 480.2 && e->co_ns_per_row < 480.3, "q4_K co rate");
    }
    expect(table.find(xdna::v2::ShapeKey{GGML_TYPE_Q6_K, 4096, 4096}) != nullptr,
           "q6_K entry found");
    expect(table.find(xdna::v2::ShapeKey{GGML_TYPE_Q4_K, 4096, 12288}) == nullptr,
           "transposed key absent");
    expect(table.find(xdna::v2::ShapeKey{GGML_TYPE_Q8_0, 12288, 4096}) == nullptr,
           "wrong dtype absent");
}

void test_table_duplicate_last_wins() {
    xdna::v2::SplitTable table;
    std::string err;
    const bool ok = table.load_tsv(
        "q4_K 12288 4096 1 2\n"
        "q4_K 12288 4096 3 4\n",
        &err);
    expect(ok, "duplicate-key TSV loads");
    expect_eq_u64("duplicate key collapses", table.size(), 1);
    const xdna::v2::SplitEntry * e = table.find(xdna::v2::ShapeKey{GGML_TYPE_Q4_K, 12288, 4096});
    expect(e != nullptr, "duplicate key still present");
    if (e != nullptr) {
        expect(e->npu_ns_per_row == 3.0, "duplicate key: last npu wins");
        expect(e->co_ns_per_row == 4.0, "duplicate key: last co wins");
    }
}

void test_table_empty_text() {
    xdna::v2::SplitTable table;
    std::string err;
    expect(table.load_tsv("", &err), "empty TSV loads");
    expect_eq_u64("empty TSV size", table.size(), 0);
    expect(table.load_tsv("\n\n  # only a comment\n", &err), "comment-only TSV loads");
    expect_eq_u64("comment-only size", table.size(), 0);
}

void test_table_malformed() {
    struct Case {
        const char * text;
        const char * label;
    };
    const Case cases[] = {
        {"q4_K 12288 4096 120.5\n", "wrong field count"},
        {"q4_K 12288 abc 120.5 480.25\n", "non-numeric N"},
        {"q4_K 12288 4096 120.5 zzz\n", "non-numeric rate"},
        {"nope 12288 4096 120.5 480.25\n", "unknown dtype"},
        {"q4_K 12288 4096 0 480.25\n", "zero npu rate"},
        {"q4_K 12288 4096 -1 480.25\n", "negative npu rate"},
        {"q4_K 12288 4096 120.5 0\n", "zero co rate"},
        {"q4_K -1 4096 120.5 480.25\n", "invalid N"},
    };

    for (const Case & c : cases) {
        xdna::v2::SplitTable table;
        // Seed it, so the emptied-on-error rule is visible.
        expect(table.load_tsv("q6_K 4096 4096 100 200\n", nullptr), "seed table loads");
        std::string err;
        const bool ok = table.load_tsv(c.text, &err);
        expect(!ok, c.label);
        expect(!err.empty(), "error message set (see case label above)");
        expect_eq_u64("table emptied on error", table.size(), 0);
    }

    // A null error pointer must be tolerated.
    xdna::v2::SplitTable table;
    expect(!table.load_tsv("q4_K 12288 4096 1\n", nullptr), "malformed TSV with null err");
    expect_eq_u64("null err: table still empty", table.size(), 0);
}

// ---------------------------------------------------------------------------
// Planner
// ---------------------------------------------------------------------------
void test_plan_empty_table() {
    ggml_context * ctx = make_ctx();
    const Pair pair = make_pair(ctx, GGML_TYPE_Q4_K, 4096, 12288, 512);
    ggml_tensor * nodes[2] = {pair.gate, pair.up};

    StubCoEngine co;
    xdna::v2::SplitTable table;
    const xdna::v2::WavePlan plan =
        xdna::v2::plan_wave(nodes, 2, table, &co, xdna::v2::PlanParams{});

    expect_eq_u64("empty table: npu tasks", plan.npu.size(), 2);
    expect_eq_u64("empty table: co tasks", plan.co.size(), 0);
    expect(plan.est_makespan_ns == 0.0, "empty table: zero estimate");
    expect(plan.npu[0].node == pair.gate && plan.npu[1].node == pair.up,
           "empty table: input order kept");
    expect(plan.npu[0].m_begin == 0 && plan.npu[0].m_end == 512, "empty table: whole node");

    ggml_free(ctx);
}

void test_plan_null_engine() {
    ggml_context * ctx = make_ctx();
    const Pair pair = make_pair(ctx, GGML_TYPE_Q4_K, 4096, 12288, 512);
    ggml_tensor * nodes[2] = {pair.gate, pair.up};

    xdna::v2::SplitTable table;
    std::string err;
    table.load_tsv("q4_K 12288 4096 100 100\n", &err);

    const xdna::v2::WavePlan plan =
        xdna::v2::plan_wave(nodes, 2, table, nullptr, xdna::v2::PlanParams{});
    expect_eq_u64("null co: npu tasks", plan.npu.size(), 2);
    expect_eq_u64("null co: co tasks", plan.co.size(), 0);

    ggml_free(ctx);
}

void test_plan_declined_engine() {
    ggml_context * ctx = make_ctx();
    const Pair pair = make_pair(ctx, GGML_TYPE_Q4_K, 4096, 12288, 512);
    ggml_tensor * nodes[2] = {pair.gate, pair.up};

    xdna::v2::SplitTable table;
    std::string err;
    table.load_tsv("q4_K 12288 4096 100 100\n", &err);

    StubCoEngine co;
    co.can_run_ = false;
    const xdna::v2::WavePlan plan =
        xdna::v2::plan_wave(nodes, 2, table, &co, xdna::v2::PlanParams{});
    expect_eq_u64("can_run=false: npu tasks", plan.npu.size(), 2);
    expect_eq_u64("can_run=false: co tasks", plan.co.size(), 0);

    ggml_free(ctx);
}

void test_plan_node_level_one_and_one() {
    ggml_context * ctx = make_ctx();
    const Pair pair = make_pair(ctx, GGML_TYPE_Q4_K, 4096, 12288, 128);
    ggml_tensor * nodes[2] = {pair.gate, pair.up};

    xdna::v2::SplitTable table;
    std::string err;
    table.load_tsv("q4_K 12288 4096 100 100\n", &err);

    StubCoEngine co;
    xdna::v2::PlanParams params; // equal rates, zero overhead
    params.co_task_overhead_ns = 0.0;
    const xdna::v2::WavePlan plan = xdna::v2::plan_wave(nodes, 2, table, &co, params);

    // Equal rates on one 2-group: node-level 1+1. The M-split candidate ties on the
    // estimate but needs 2 co tasks, so the tie-break prefers fewer co tasks.
    expect_eq_u64("equal rates: npu tasks", plan.npu.size(), 1);
    expect_eq_u64("equal rates: co tasks", plan.co.size(), 1);
    if (plan.npu.size() == 1 && plan.co.size() == 1) {
        expect(plan.npu[0].m_begin == 0 && plan.npu[0].m_end == 128, "equal rates: npu whole node");
        expect(plan.co[0].m_begin == 0 && plan.co[0].m_end == 128, "equal rates: co whole node");
        expect(plan.npu[0].node != plan.co[0].node, "equal rates: distinct nodes");
    }
    expect(rows_cover_exactly_once(plan, nodes, 2), "equal rates: exact coverage");

    ggml_free(ctx);
}

void test_plan_m_split_rounding() {
    ggml_context * ctx = make_ctx();
    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 512);
    ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 4096, 12288);
    ggml_tensor * n0 = ggml_mul_mat(ctx, w, x);
    ggml_tensor * nodes[1] = {n0};

    xdna::v2::SplitTable table;
    std::string err;
    table.load_tsv("q4_K 12288 4096 1 4\n", &err); // 4x slower on the co-engine

    StubCoEngine co;
    xdna::v2::PlanParams params;
    params.m_align             = 32;
    params.min_co_rows         = 64;
    params.co_task_overhead_ns = 0.0;
    const xdna::v2::WavePlan plan = xdna::v2::plan_wave(nodes, 1, table, &co, params);

    expect_eq_u64("m-split: co tasks", plan.co.size(), 1);
    expect_eq_u64("m-split: npu tasks", plan.npu.size(), 1);
    if (plan.co.size() == 1) {
        const xdna::v2::CoTask & c = plan.co[0];
        expect(c.node == n0, "m-split: co node");
        expect(c.m_begin == 0, "m-split: co begins at 0");
        expect(c.m_end - c.m_begin > 0, "m-split: non-empty co share");
        expect((c.m_end - c.m_begin) % params.m_align == 0, "m-split: aligned co rows");
        expect(c.m_end - c.m_begin >= params.min_co_rows, "m-split: co rows >= min_co_rows");
        expect(c.m_end < 512, "m-split: co share is a slice");
    }
    if (plan.npu.size() == 1) {
        expect(plan.npu[0].m_begin > 0, "m-split: npu covers the tail");
        expect(plan.npu[0].m_end == 512, "m-split: npu reaches the last row");
        if (plan.co.size() == 1) {
            expect(plan.npu[0].m_begin == plan.co[0].m_end, "m-split: ranges abut");
        }
    }
    expect(rows_cover_exactly_once(plan, nodes, 1), "m-split: exact coverage");

    // min_co_rows above the natural share: no split at all.
    xdna::v2::PlanParams strict = params;
    strict.min_co_rows = 200;
    const xdna::v2::WavePlan plan2 = xdna::v2::plan_wave(nodes, 1, table, &co, strict);
    expect_eq_u64("m-split suppressed: co tasks", plan2.co.size(), 0);
    expect_eq_u64("m-split suppressed: npu tasks", plan2.npu.size(), 1);
    if (plan2.npu.size() == 1) {
        expect(plan2.npu[0].m_begin == 0 && plan2.npu[0].m_end == 512,
               "m-split suppressed: whole node on NPU");
    }

    // allow_m_split=false: a lone node cannot be moved node-level either.
    xdna::v2::PlanParams node_only = params;
    node_only.allow_m_split = false;
    const xdna::v2::WavePlan plan3 = xdna::v2::plan_wave(nodes, 1, table, &co, node_only);
    expect_eq_u64("no m-split allowed: co tasks", plan3.co.size(), 0);

    ggml_free(ctx);
}

void test_plan_co_slower_node_level_no_move() {
    ggml_context * ctx = make_ctx();
    const Pair pair = make_pair(ctx, GGML_TYPE_Q4_K, 4096, 12288, 128);
    ggml_tensor * nodes[2] = {pair.gate, pair.up};

    xdna::v2::SplitTable table;
    std::string err;
    // Co-engine 100x slower: neither split can help.
    table.load_tsv("q4_K 12288 4096 100 10000\n", &err);

    StubCoEngine co;
    xdna::v2::PlanParams params;
    params.co_task_overhead_ns = 0.0;
    const xdna::v2::WavePlan plan = xdna::v2::plan_wave(nodes, 2, table, &co, params);
    expect_eq_u64("co much slower: co tasks", plan.co.size(), 0);
    expect_eq_u64("co much slower: npu tasks", plan.npu.size(), 2);

    ggml_free(ctx);
}

void test_plan_allow_flags_off() {
    ggml_context * ctx = make_ctx();
    const Pair pair = make_pair(ctx, GGML_TYPE_Q4_K, 4096, 12288, 128);
    ggml_tensor * nodes[2] = {pair.gate, pair.up};

    xdna::v2::SplitTable table;
    std::string err;
    table.load_tsv("q4_K 12288 4096 100 100\n", &err);

    StubCoEngine co;
    xdna::v2::PlanParams params;
    params.allow_node_split = false;
    params.allow_m_split    = false;
    const xdna::v2::WavePlan plan = xdna::v2::plan_wave(nodes, 2, table, &co, params);
    expect_eq_u64("all splits disabled: co tasks", plan.co.size(), 0);
    expect_eq_u64("all splits disabled: npu tasks", plan.npu.size(), 2);

    ggml_free(ctx);
}

// Seeded pseudo-random waves. Coverage must be exact, and a rerun must be identical.
void test_plan_coverage_property() {
    ggml_context * ctx = make_ctx(64u * 1024u * 1024u);

    xdna::v2::SplitTable table;
    std::string err;
    table.load_tsv(
        "q4_K 12288 4096 120 480\n"
        "q4_K 4096 4096 60 240\n"
        "q6_K 4096 4096 50 400\n",
        &err);

    std::vector<ggml_tensor *> weights;
    for (int i = 0; i < 64; ++i) {
        weights.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 4096, 12288));
        weights.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 4096, 4096));
        weights.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, 4096, 4096));
    }

    StubCoEngine co;
    xdna::v2::PlanParams params;
    params.co_task_overhead_ns = 1000.0;

    uint64_t state = 0x9E3779B97F4A7C15ULL;
    const auto next = [&]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };

    bool all_ok = true;
    bool all_deterministic = true;
    bool all_finite = true;

    for (int wave = 0; wave < 1000 && all_ok && all_deterministic; ++wave) {
        const size_t n = static_cast<size_t>(1 + next() % 5);
        const int64_t m = 32 * static_cast<int64_t>(1 + next() % 16);

        std::vector<ggml_tensor *> nodes;
        std::vector<ggml_tensor *> shared;
        for (size_t i = 0; i < n; ++i) {
            ggml_tensor * x = nullptr;
            if (!shared.empty() && (next() % 2 == 0)) {
                x = shared[next() % shared.size()];
            } else {
                x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, m);
                shared.push_back(x);
            }
            ggml_tensor * w = weights[next() % weights.size()];
            nodes.push_back(ggml_mul_mat(ctx, w, x));
        }

        const xdna::v2::WavePlan a = xdna::v2::plan_wave(nodes.data(), nodes.size(), table, &co, params);
        const xdna::v2::WavePlan b = xdna::v2::plan_wave(nodes.data(), nodes.size(), table, &co, params);

        if (!rows_cover_exactly_once(a, nodes.data(), nodes.size())) {
            all_ok = false;
            std::fprintf(stderr, "  [FAIL] coverage broken at wave %d\n", wave);
            break;
        }
        if (!(a.est_makespan_ns >= 0.0)) {
            all_finite = false;
            std::fprintf(stderr, "  [FAIL] non-finite estimate at wave %d\n", wave);
            break;
        }
        if (a.npu.size() != b.npu.size() || a.co.size() != b.co.size() ||
            a.est_makespan_ns != b.est_makespan_ns) {
            all_deterministic = false;
            break;
        }
        for (size_t i = 0; i < a.npu.size(); ++i) {
            if (a.npu[i].node != b.npu[i].node || a.npu[i].m_begin != b.npu[i].m_begin ||
                a.npu[i].m_end != b.npu[i].m_end) {
                all_deterministic = false;
                break;
            }
        }
        for (size_t i = 0; i < a.co.size(); ++i) {
            if (a.co[i].node != b.co[i].node || a.co[i].m_begin != b.co[i].m_begin ||
                a.co[i].m_end != b.co[i].m_end) {
                all_deterministic = false;
                break;
            }
        }
    }

    expect(all_ok, "coverage property over 1000 seeded waves");
    expect(all_finite, "estimates stay finite");
    expect(all_deterministic, "planner is deterministic on rerun");

    ggml_free(ctx);
}

int main() {
    test_table_good();
    test_table_duplicate_last_wins();
    test_table_empty_text();
    test_table_malformed();

    test_plan_empty_table();
    test_plan_null_engine();
    test_plan_declined_engine();
    test_plan_node_level_one_and_one();
    test_plan_m_split_rounding();
    test_plan_co_slower_node_level_no_move();
    test_plan_allow_flags_off();
    test_plan_coverage_property();

    expect(vm_peak_within_budget(), "VmPeak <= 250 MiB");

    if (g_failures == 0) {
        std::printf("test_v2_plan: %d checks OK\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "test_v2_plan: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
