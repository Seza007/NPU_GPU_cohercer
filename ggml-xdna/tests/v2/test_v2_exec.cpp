#include "xdna-coexec-fake.hpp"
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::cerr << "check failed: " #x << " at line " << __LINE__ << '\n'; return 1; } } while (0)

using namespace xdna::v2;

static CoTask make_task(ggml_tensor * node, int64_t begin, int64_t end) {
    CoTask t;
    t.node = node;
    t.m_begin = begin;
    t.m_end = end;
    return t;
}

static CoTask task(int id) {
    return make_task(nullptr, id, id + 1);
}

int main() {
    // Test (1) & (7) & (8): every row written exactly once (poison + per-row counters),
    // overlap (20ms co + 20ms npu => wall_ns < 30ms), and stats counters.
    {
        constexpr int64_t K = 4;
        constexpr int64_t M = 16;
        constexpr float kPoison = -777.0f;
        std::vector<float> buf(static_cast<size_t>(K * M), kPoison);
        ggml_tensor dst{};
        dst.type = GGML_TYPE_F32;
        dst.ne[0] = K;
        dst.ne[1] = M;
        dst.ne[2] = 1;
        dst.ne[3] = 1;
        dst.nb[0] = sizeof(float);
        dst.nb[1] = sizeof(float) * K;
        dst.nb[2] = dst.nb[1] * M;
        dst.nb[3] = dst.nb[2];
        dst.data = buf.data();

        std::vector<std::atomic<int>> row_writes(M);
        for (auto & c : row_writes) c.store(0, std::memory_order_relaxed);

        WavePlan p;
        p.co = {make_task(&dst, 0, 8)};
        p.npu = {make_task(&dst, 8, 16)};

        FakeCoEngine e;
        e.delay_ms = 20;
        e.row_writes = row_writes.data();

        WaveStats st;
        auto npu = [&](const CoTask & t) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            FakeCoEngine::write_rows(t, 0.0f, false, row_writes.data());
            return true;
        };
        auto cpu = [&](const CoTask &) { return true; };

        const WaveResult res = run_wave(p, &e, npu, cpu, &st);
        CHECK(res == WaveResult::OK);
        CHECK(e.joined.load());
        CHECK(e.workers.empty());
        CHECK(st.co_tasks == 1);
        CHECK(st.npu_tasks == 1);
        CHECK(st.co_rerouted == 0);
        CHECK(st.co_recovered == 0);
        CHECK(st.wall_ns > 0);
        CHECK(st.wall_ns < 30000000ULL);
        for (int64_t r = 0; r < M; ++r) {
            CHECK(row_writes[static_cast<size_t>(r)].load() == 1);
            for (int64_t c = 0; c < K; ++c) {
                CHECK(buf[static_cast<size_t>(r * K + c)] == FakeCoEngine::expected_val(r, c));
            }
        }
        // nullptr stats must be safe
        CHECK(run_wave(p, &e, [&](const CoTask &) { return true; }, cpu, nullptr) == WaveResult::OK);
        CHECK(e.workers.empty());
    }

    // Test (3) & ordering: pre-submit failures (DECLINED, FAILED_PRE_SUBMIT, co == nullptr)
    // reroute to npu_fn AFTER all co->submit() calls.
    {
        std::vector<std::string> events;
        WavePlan p;
        p.co = {task(0), task(1), task(2)};
        p.npu = {task(3)};

        FakeCoEngine e;
        e.submit_statuses = {CoStatus::DECLINED, CoStatus::FAILED_PRE_SUBMIT, CoStatus::OK};
        e.event_log = &events;

        WaveStats st;
        auto npu = [&](const CoTask & t) {
            events.push_back("npu:" + std::to_string(t.m_begin));
            return true;
        };
        CHECK(run_wave(p, &e, npu, [](const CoTask &) { return true; }, &st) == WaveResult::OK);
        CHECK(st.co_tasks == 1);
        CHECK(st.co_rerouted == 2);
        CHECK(st.npu_tasks == 3);
        CHECK(st.co_recovered == 0);
        CHECK(e.joined.load());
        CHECK(e.workers.empty());
        // All 3 co_submit calls must happen before the first npu call, and co_join after npu.
        CHECK(events.size() == 7);
        CHECK(events[0] == "co_submit:0");
        CHECK(events[1] == "co_submit:1");
        CHECK(events[2] == "co_submit:2");
        CHECK(events[3] == "npu:0");
        CHECK(events[4] == "npu:1");
        CHECK(events[5] == "npu:3");
        CHECK(events[6] == "co_join");

        // co == nullptr reroutes all co tasks to NPU
        WaveStats st_null;
        CHECK(run_wave(p, nullptr, [](const CoTask &) { return true; }, [](const CoTask &) { return true; }, &st_null) == WaveResult::OK);
        CHECK(st_null.co_tasks == 0);
        CHECK(st_null.co_rerouted == 3);
        CHECK(st_null.npu_tasks == 4);
    }

    // Test (2) & (4): post-submit failure with recoverable=true runs cpu_fn on every co task
    // only after join() returns, giving OK_WITH_CPU_FALLBACK.
    {
        // Case A: submit returns FAILED_POST_SUBMIT, join returns FAILED_POST_SUBMIT
        WavePlan p;
        p.co = {task(0)};
        p.npu = {task(1)};
        FakeCoEngine e;
        e.next = CoStatus::FAILED_POST_SUBMIT;
        e.next_join = CoStatus::FAILED_POST_SUBMIT;
        e.recoverable = true;
        e.joined = false;
        bool cpu_after_join = false;
        WaveStats st;
        CHECK(run_wave(p, &e, [](const CoTask &) { return true; },
                       [&](const CoTask &) { cpu_after_join = e.joined.load(); return cpu_after_join; }, &st) == WaveResult::OK_WITH_CPU_FALLBACK);
        CHECK(cpu_after_join);
        CHECK(st.co_recovered == 1);
        CHECK(e.workers.empty());

        // Case B: submit returns OK for 2 tasks, join returns FAILED_POST_SUBMIT
        p.co = {task(0), task(1)};
        p.npu = {task(2)};
        e.next = CoStatus::OK;
        e.next_join = CoStatus::FAILED_POST_SUBMIT;
        e.joined = false;
        int cpu_calls = 0;
        CHECK(run_wave(p, &e, [](const CoTask &) { return true; },
                       [&](const CoTask &) {
                           if (!e.joined.load()) return false;
                           ++cpu_calls;
                           return true;
                       }, &st) == WaveResult::OK_WITH_CPU_FALLBACK);
        CHECK(cpu_calls == 2);
        CHECK(st.co_tasks == 2);
        CHECK(st.co_recovered == 2);
        CHECK(st.npu_tasks == 1);
        CHECK(e.workers.empty());

        // Case C: submit returns FAILED_POST_SUBMIT on task 0, join returns OK
        p.co = {task(0), task(1)};
        p.npu = {task(2)};
        e.next = CoStatus::FAILED_POST_SUBMIT;
        e.next_join = CoStatus::OK;
        e.joined = false;
        cpu_calls = 0;
        CHECK(run_wave(p, &e, [](const CoTask &) { return true; },
                       [&](const CoTask &) { ++cpu_calls; return e.joined.load(); }, &st) == WaveResult::OK_WITH_CPU_FALLBACK);
        CHECK(cpu_calls == 1);
        CHECK(st.co_tasks == 1);
        CHECK(st.co_rerouted == 1);
        CHECK(st.npu_tasks == 2);
        CHECK(st.co_recovered == 1);
        CHECK(e.workers.empty());
    }

    // Test (5): recoverable=false gives FAILED_UNRECOVERABLE, and cpu_fn is never called.
    {
        WavePlan p;
        p.co = {task(0)};
        p.npu = {task(1)};
        FakeCoEngine e;
        e.next = CoStatus::FAILED_POST_SUBMIT;
        e.next_join = CoStatus::FAILED_POST_SUBMIT;
        e.recoverable = false;
        e.joined = false;
        bool cpu_called = false;
        WaveStats st;
        CHECK(run_wave(p, &e, [](const CoTask &) { return true; },
                       [&](const CoTask &) { cpu_called = true; return true; }, &st) == WaveResult::FAILED_UNRECOVERABLE);
        CHECK(!cpu_called);
        CHECK(e.joined.load());
        CHECK(e.workers.empty());
        CHECK(st.co_recovered == 0);
    }

    // Test (6): npu_fn returning false (or throwing) gives FAILED_UNRECOVERABLE AFTER join()
    // (no dangling co work); exceptions from cpu_fn or empty std::function also handled safely.
    {
        WavePlan p;
        p.co = {task(0)};
        p.npu = {task(1)};
        FakeCoEngine e;
        e.delay_ms = 5;
        e.joined = false;
        CHECK(run_wave(p, &e, [](const CoTask &) { return false; },
                       [](const CoTask &) { return true; }, nullptr) == WaveResult::FAILED_UNRECOVERABLE);
        CHECK(e.joined.load());
        CHECK(e.workers.empty());

        // npu_fn throws
        e.joined = false;
        CHECK(run_wave(p, &e, [](const CoTask &) -> bool { throw std::runtime_error("npu boom"); },
                       [](const CoTask &) { return true; }, nullptr) == WaveResult::FAILED_UNRECOVERABLE);
        CHECK(e.joined.load());
        CHECK(e.workers.empty());

        // npu_fn throws with co == nullptr
        CHECK(run_wave(p, nullptr, [](const CoTask &) -> bool { throw std::runtime_error("npu boom"); },
                       [](const CoTask &) { return true; }, nullptr) == WaveResult::FAILED_UNRECOVERABLE);

        // empty std::function for npu
        e.joined = false;
        CHECK(run_wave(p, &e, NpuRunFn{}, [](const CoTask &) { return true; }, nullptr) == WaveResult::FAILED_UNRECOVERABLE);
        CHECK(e.joined.load());
        CHECK(e.workers.empty());

        // cpu_fn throws during recovery
        e.next = CoStatus::OK;
        e.next_join = CoStatus::FAILED_POST_SUBMIT;
        e.recoverable = true;
        e.joined = false;
        CHECK(run_wave(p, &e, [](const CoTask &) { return true; },
                       [](const CoTask &) -> bool { throw std::runtime_error("cpu boom"); }, nullptr) == WaveResult::FAILED_UNRECOVERABLE);
        CHECK(e.joined.load());
        CHECK(e.workers.empty());

        // cpu_fn returns false during recovery
        e.joined = false;
        CHECK(run_wave(p, &e, [](const CoTask &) { return true; },
                       [](const CoTask &) { return false; }, nullptr) == WaveResult::FAILED_UNRECOVERABLE);
        CHECK(e.joined.load());
        CHECK(e.workers.empty());
    }

    std::cout << "wave executor tests passed\n";
    return 0;
}
