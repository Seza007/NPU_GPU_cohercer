#include "xdna-coexec.hpp"

#include <chrono>
#include <exception>

namespace xdna::v2 {

WaveResult run_wave(const WavePlan & plan, CoEngine * co, const NpuRunFn & npu,
                    const CpuRunFn & cpu, WaveStats * stats) {
    using clock = std::chrono::steady_clock;
    const auto started = clock::now();
    WaveStats local{};
    auto & out = stats ? *stats : local;
    out = {};

    std::vector<CoTask> pending;
    pending.reserve(plan.co.size());
    std::vector<CoTask> rerouted;
    rerouted.reserve(plan.co.size());

    bool npu_ok = true;
    bool co_failed = false;

    if (co) {
        for (size_t i = 0; i < plan.co.size(); ++i) {
            const CoTask & task = plan.co[i];
            const CoStatus status = co->submit(task);
            if (status == CoStatus::OK) {
                pending.push_back(task);
                ++out.co_tasks;
            } else if (status == CoStatus::DECLINED || status == CoStatus::FAILED_PRE_SUBMIT) {
                ++out.co_rerouted;
                rerouted.push_back(task);
            } else {
                // FAILED_POST_SUBMIT (or unexpected post-submit state): device work may have
                // started for this task, so include it in pending for join/recovery and
                // reroute any remaining unsubmitted plan.co tasks to NPU.
                pending.push_back(task);
                ++out.co_tasks;
                co_failed = true;
                for (size_t j = i + 1; j < plan.co.size(); ++j) {
                    ++out.co_rerouted;
                    rerouted.push_back(plan.co[j]);
                }
                break;
            }
        }
    } else {
        out.co_rerouted += static_cast<uint32_t>(plan.co.size());
        rerouted.insert(rerouted.end(), plan.co.begin(), plan.co.end());
    }

    for (const CoTask & task : rerouted) {
        try {
            if (!npu(task)) npu_ok = false;
        } catch (...) {
            npu_ok = false;
        }
        ++out.npu_tasks;
    }

    for (const CoTask & task : plan.npu) {
        try {
            if (!npu(task)) npu_ok = false;
        } catch (...) {
            npu_ok = false;
        }
        ++out.npu_tasks;
    }

    if (co) {
        const auto before = clock::now();
        const CoStatus joined = co->join();
        out.co_join_wait_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - before).count());
        if (!pending.empty() && (joined != CoStatus::OK || co_failed)) {
            const bool join_ok_or_post_fail =
                (joined == CoStatus::OK || joined == CoStatus::FAILED_POST_SUBMIT);
            if (!co->post_submit_failure_recoverable() || !join_ok_or_post_fail) {
                npu_ok = false;
            } else {
                for (const CoTask & submitted : pending) {
                    try {
                        if (!cpu(submitted)) npu_ok = false;
                        else ++out.co_recovered;
                    } catch (...) {
                        npu_ok = false;
                    }
                }
                if (npu_ok) {
                    out.wall_ns = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - started).count());
                    return WaveResult::OK_WITH_CPU_FALLBACK;
                }
            }
        }
    }

    out.wall_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - started).count());
    return npu_ok ? WaveResult::OK : WaveResult::FAILED_UNRECOVERABLE;
}

} // namespace xdna::v2
