// ggml-xdna v2 wave planner (WP-03): deterministic NPU / co-engine split of one wave.
#include "xdna-coexec.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace xdna::v2 {

namespace {

struct NodeCost {
    bool    ok  = false;
    int64_t m   = 0;
    double  npu = 0.0; // ns for the whole node on the NPU path
    double  co  = 0.0; // ns for the whole node on the co-engine
};

// Recomputed on demand instead of cached, so plan_wave keeps no per-call scratch vector.
NodeCost node_cost(const struct ggml_tensor * node, const SplitTable & table) {
    NodeCost cost;
    if (node == nullptr || node->op != GGML_OP_MUL_MAT) {
        return cost;
    }
    const struct ggml_tensor * w = node->src[0];
    const struct ggml_tensor * x = node->src[1];
    if (w == nullptr || x == nullptr || node->ne[2] != 1 || node->ne[3] != 1) {
        return cost;
    }
    const int64_t m = node->ne[1];
    if (m <= 0) {
        return cost;
    }
    const SplitEntry * entry = table.find(ShapeKey{w->type, w->ne[1], w->ne[0]});
    if (entry == nullptr) {
        return cost;
    }
    cost.ok  = true;
    cost.m   = m;
    cost.npu = entry->npu_ns_per_row * static_cast<double>(m);
    cost.co  = entry->co_ns_per_row * static_cast<double>(m);
    return cost;
}

double later(double a, double b) noexcept { return a > b ? a : b; }

struct NodeLevelResult {
    double   est      = 0.0;
    uint32_t co_tasks = 0;
};

// LPT greedy over the members of the sibling groups: heaviest NPU node first, each node moved
// whole to the co-engine only while that lowers the estimated makespan. A node outside every
// group is never moved, because the NPU path would then sit idle. The materialising pass
// repeats the identical decision sequence, since `out` is write-only.
template <typename CostFn, typename EligibleFn, typename GroupFn>
NodeLevelResult run_node_level(struct ggml_tensor * const * nodes, size_t n, CostFn cost_of,
                               double total_npu, double overhead_ns, EligibleFn eligible,
                               GroupFn in_group, WavePlan * out) {
    double   npu_load = total_npu;
    double   co_load  = 0.0;
    uint32_t co_tasks = 0;

    if (out != nullptr) {
        for (size_t i = 0; i < n; ++i) {
            if (nodes[i] != nullptr && !(eligible(i) && in_group(i))) {
                out->npu.push_back(CoTask{nodes[i], 0, nodes[i]->ne[1]});
            }
        }
    }

    double prev_cost = 0.0;
    bool   has_prev  = false;
    size_t prev_idx  = 0;

    for (size_t step = 0; step < n; ++step) {
        size_t pick = n;
        for (size_t i = 0; i < n; ++i) {
            if (!eligible(i) || !in_group(i)) {
                continue;
            }
            const double cost = cost_of(i).npu;
            if (has_prev && !(cost < prev_cost || (cost == prev_cost && i > prev_idx))) {
                continue;
            }
            if (pick == n || cost > cost_of(pick).npu ||
                (cost == cost_of(pick).npu && i < pick)) {
                pick = i;
            }
        }
        if (pick == n) {
            break;
        }

        const NodeCost chosen   = cost_of(pick);
        const double   npu_kept = npu_load - chosen.npu;
        const double   co_now   = co_load + chosen.co + overhead_ns;
        if (later(npu_kept, co_now) < later(npu_load, co_load)) {
            npu_load = npu_kept;
            co_load  = co_now;
            ++co_tasks;
            if (out != nullptr) {
                out->co.push_back(CoTask{nodes[pick], 0, chosen.m});
            }
        } else if (out != nullptr) {
            out->npu.push_back(CoTask{nodes[pick], 0, chosen.m});
        }
        prev_cost = chosen.npu;
        prev_idx  = pick;
        has_prev  = true;
    }

    NodeLevelResult result;
    result.est      = later(npu_load, co_load);
    result.co_tasks = co_tasks;
    return result;
}

} // namespace

WavePlan plan_wave(struct ggml_tensor * const * nodes, size_t n, const SplitTable & table,
                   const CoEngine * co, const PlanParams & p) {
    WavePlan plan;

    const auto emit_all_npu = [&](double est) {
        for (size_t i = 0; i < n; ++i) {
            if (nodes[i] != nullptr) {
                plan.npu.push_back(CoTask{nodes[i], 0, nodes[i]->ne[1]});
            }
        }
        plan.est_makespan_ns = est;
    };

    if (nodes == nullptr || n == 0) {
        return plan;
    }

    const auto cost_of = [&](size_t i) { return node_cost(nodes[i], table); };

    double total_npu = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const NodeCost cost = cost_of(i);
        if (cost.ok) {
            total_npu += cost.npu;
        }
    }

    if (co == nullptr || total_npu <= 0.0 || (!p.allow_node_split && !p.allow_m_split)) {
        emit_all_npu(total_npu);
        return plan;
    }

    const auto eligible = [&](size_t i) {
        const NodeCost cost = cost_of(i);
        return cost.ok && co->can_run(nodes[i]);
    };

    // Rank 0 = all-NPU, 1 = node-level, 2 = M-split. Lower estimate wins; ties prefer fewer
    // co tasks, then the all-NPU plan.
    double   best_est  = total_npu;
    uint32_t best_co   = 0;
    int      best_rank = 0;
    const auto offer = [&](double est, uint32_t co_tasks, int rank) {
        if (!(est >= 0.0)) {
            return; // NaN or negative: not a usable estimate
        }
        if (est < best_est) {
            best_est  = est;
            best_co   = co_tasks;
            best_rank = rank;
            return;
        }
        if (est != best_est) {
            return;
        }
        if (co_tasks < best_co) {
            best_co   = co_tasks;
            best_rank = rank;
        } else if (co_tasks == best_co && rank < best_rank) {
            best_rank = rank;
        }
    };

    const std::vector<SiblingGroup> groups =
        p.allow_node_split ? find_sibling_groups(nodes, n) : std::vector<SiblingGroup>{};
    const auto in_group = [&](size_t i) {
        for (const SiblingGroup & group : groups) {
            for (size_t idx : group.idx) {
                if (idx == i) {
                    return true;
                }
            }
        }
        return false;
    };

    if (p.allow_node_split) {
        const NodeLevelResult result = run_node_level(nodes, n, cost_of, total_npu,
                                                      p.co_task_overhead_ns, eligible, in_group,
                                                      nullptr);
        offer(result.est, result.co_tasks, 1);
    }

    const int64_t align = p.m_align > 0 ? p.m_align : 1;
    const auto co_rows_for = [&](const NodeCost & cost) -> int64_t {
        if (!(cost.npu > 0.0) || !(cost.co > 0.0) || cost.m <= 0) {
            return 0;
        }
        const double fraction = cost.npu / (cost.npu + cost.co);
        const double rows     = fraction * static_cast<double>(cost.m);
        if (!(rows > 0.0)) {
            return 0;
        }
        int64_t co_rows = static_cast<int64_t>(rows) / align * align;
        if (co_rows >= cost.m) {
            co_rows = (cost.m - 1) / align * align;
        }
        if (co_rows <= 0 || co_rows >= cost.m || co_rows < p.min_co_rows) {
            return 0;
        }
        return co_rows;
    };

    if (p.allow_m_split) {
        double   npu_sum  = 0.0;
        double   co_sum   = 0.0;
        uint32_t co_tasks = 0;
        for (size_t i = 0; i < n; ++i) {
            const NodeCost cost    = cost_of(i);
            const int64_t  co_rows = eligible(i) ? co_rows_for(cost) : 0;
            if (co_rows > 0) {
                const double m = static_cast<double>(cost.m);
                npu_sum += cost.npu * (static_cast<double>(cost.m - co_rows) / m);
                co_sum  += cost.co * (static_cast<double>(co_rows) / m) + p.co_task_overhead_ns;
                ++co_tasks;
            } else if (cost.ok) {
                npu_sum += cost.npu;
            }
        }
        offer(later(npu_sum, co_sum), co_tasks, 2);
    }

    if (best_rank == 1) {
        run_node_level(nodes, n, cost_of, total_npu, p.co_task_overhead_ns, eligible, in_group,
                       &plan);
    } else if (best_rank == 2) {
        for (size_t i = 0; i < n; ++i) {
            if (nodes[i] == nullptr) {
                continue;
            }
            const int64_t co_rows = eligible(i) ? co_rows_for(cost_of(i)) : 0;
            plan.npu.push_back(CoTask{nodes[i], co_rows, nodes[i]->ne[1]});
        }
        for (size_t i = 0; i < n; ++i) {
            if (nodes[i] == nullptr) {
                continue;
            }
            const int64_t co_rows = eligible(i) ? co_rows_for(cost_of(i)) : 0;
            if (co_rows > 0) {
                plan.co.push_back(CoTask{nodes[i], 0, co_rows});
            }
        }
    } else {
        emit_all_npu(total_npu);
        return plan;
    }

    plan.est_makespan_ns = best_est;
    return plan;
}

} // namespace xdna::v2
