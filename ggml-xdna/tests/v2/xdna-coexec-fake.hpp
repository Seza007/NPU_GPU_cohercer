#pragma once
#include "../../src/v2/xdna-coexec.hpp"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <thread>
#include <vector>

struct FakeCoEngine final : xdna::v2::CoEngine {
    xdna::v2::CoStatus next = xdna::v2::CoStatus::OK;
    std::vector<xdna::v2::CoStatus> submit_statuses;
    size_t submit_idx = 0;
    xdna::v2::CoStatus next_join = xdna::v2::CoStatus::OK;
    bool recoverable = true;
    int delay_ms = 0;
    std::atomic<bool> joined{false};
    std::atomic<int> submit_calls{0};
    std::atomic<int> join_calls{0};
    std::atomic<int> * row_writes = nullptr;
    std::vector<std::string> * event_log = nullptr;
    std::vector<std::thread> workers;

    static float expected_val(int64_t row, int64_t col) noexcept {
        return static_cast<float>(row * 1000 + col + 1);
    }

    static void write_rows(const xdna::v2::CoTask & t, float poison_override, bool use_poison,
                           std::atomic<int> * counters) noexcept {
        if (t.node && t.node->data) {
            for (int64_t r = t.m_begin; r < t.m_end; ++r) {
                auto * row = reinterpret_cast<float *>(
                    reinterpret_cast<char *>(t.node->data) + static_cast<size_t>(r) * t.node->nb[1]);
                for (int64_t c = 0; c < t.node->ne[0]; ++c) {
                    row[c] = use_poison ? poison_override : expected_val(r, c);
                }
            }
        }
        if (counters && !use_poison) {
            for (int64_t r = t.m_begin; r < t.m_end; ++r) {
                counters[r].fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    const char * name() const noexcept override { return "fake"; }
    bool can_run(const ggml_tensor *) const noexcept override { return true; }

    xdna::v2::CoStatus submit(const xdna::v2::CoTask & t) noexcept override {
        submit_calls.fetch_add(1, std::memory_order_relaxed);
        if (event_log) {
            event_log->push_back("co_submit:" + std::to_string(t.m_begin));
        }
        xdna::v2::CoStatus s = next;
        if (submit_idx < submit_statuses.size()) {
            s = submit_statuses[submit_idx++];
        } else {
            next = xdna::v2::CoStatus::OK;
        }
        if (s == xdna::v2::CoStatus::OK || s == xdna::v2::CoStatus::FAILED_POST_SUBMIT) {
            const bool post_fail = (s == xdna::v2::CoStatus::FAILED_POST_SUBMIT);
            std::atomic<int> * counters = row_writes;
            const int d = delay_ms;
            workers.emplace_back([t, d, post_fail, counters] {
                if (d > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(d));
                }
                write_rows(t, -999.0f, post_fail, counters);
            });
        }
        return s;
    }

    xdna::v2::CoStatus join() noexcept override {
        for (auto & w : workers) {
            if (w.joinable()) w.join();
        }
        workers.clear();
        joined.store(true, std::memory_order_release);
        join_calls.fetch_add(1, std::memory_order_relaxed);
        if (event_log) {
            event_log->push_back("co_join");
        }
        return next_join;
    }

    bool post_submit_failure_recoverable() const noexcept override { return recoverable; }
};
