#include "xdna-coexec.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace xdna::v2 {
namespace {

class CpuCoEngine final : public CoEngine {
    struct Job {
        CoTask task;
    };

public:
    explicit CpuCoEngine(ggml_backend_t backend)
        : backend_(backend),
          ctx_bytes_(ggml_tensor_overhead() * 4 + ggml_graph_overhead_custom(8, false)),
          ctx_storage_(ctx_bytes_),
          worker_([this] { work(); }) {}

    ~CpuCoEngine() override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_one();
        if (worker_.joinable()) {
            worker_.join();
        }
        if (backend_) {
            ggml_backend_free(backend_);
        }
    }

    const char * name() const noexcept override {
        return "cpu";
    }

    bool can_run(const struct ggml_tensor * node) const noexcept override {
        if (!node || node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1]) {
            return false;
        }
        const struct ggml_tensor * w = node->src[0];
        const struct ggml_tensor * x = node->src[1];
        if (!node->data || !w->data || !x->data) {
            return false;
        }
        if (!node->buffer || !w->buffer || !x->buffer) {
            return false;
        }
        if (node->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) {
            return false;
        }
        if (node->ne[2] != 1 || node->ne[3] != 1 ||
            w->ne[2] != 1 || w->ne[3] != 1 ||
            x->ne[2] != 1 || x->ne[3] != 1) {
            return false;
        }
        if (node->nb[0] != sizeof(float) ||
            node->nb[1] != static_cast<size_t>(node->ne[0]) * sizeof(float) ||
            x->nb[0] != sizeof(float) ||
            x->nb[1] != static_cast<size_t>(x->ne[0]) * sizeof(float)) {
            return false;
        }
        if (ggml_is_transposed(w) ||
            w->ne[0] != x->ne[0] ||
            w->ne[1] != node->ne[0] ||
            x->ne[1] != node->ne[1]) {
            return false;
        }
        return ggml_backend_buffer_is_host(w->buffer) &&
               ggml_backend_buffer_is_host(x->buffer) &&
               ggml_backend_buffer_is_host(node->buffer);
    }

    CoStatus submit(const CoTask & task) noexcept override {
        if (!can_run(task.node) ||
            task.m_begin < 0 ||
            task.m_end <= task.m_begin ||
            task.m_end > task.node->ne[1]) {
            return CoStatus::DECLINED;
        }
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            jobs_.push_back(Job{task});
            ready_.notify_one();
            return CoStatus::OK;
        } catch (...) {
            return CoStatus::FAILED_PRE_SUBMIT;
        }
    }

    CoStatus join() noexcept override {
        std::unique_lock<std::mutex> lock(mutex_);
        drained_.wait(lock, [this] { return jobs_.empty() && !active_; });
        const bool failed = failed_;
        failed_ = false;
        return failed ? CoStatus::FAILED_POST_SUBMIT : CoStatus::OK;
    }

    bool post_submit_failure_recoverable() const noexcept override {
        return true;
    }

    ggml_backend_t backend() const noexcept {
        return backend_;
    }

private:
    void work() noexcept {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock, [this] { return stopping_ || !jobs_.empty(); });
                if (stopping_ && jobs_.empty()) {
                    return;
                }
                job = jobs_.front();
                jobs_.pop_front();
                active_ = true;
            }

            bool ok = false;
            try {
                struct ggml_tensor * node = job.task.node;
                const int64_t m = job.task.m_end - job.task.m_begin;

                struct ggml_init_params params{ctx_bytes_, ctx_storage_.data(), /*no_alloc=*/true};
                struct ggml_context * ctx = ggml_init(params);
                if (ctx) {
                    struct ggml_tensor * x = ggml_view_2d(
                        ctx,
                        node->src[1],
                        node->src[1]->ne[0],
                        m,
                        node->src[1]->nb[1],
                        static_cast<size_t>(job.task.m_begin) * node->src[1]->nb[1]);

                    struct ggml_tensor * y = ggml_view_2d(
                        ctx,
                        node,
                        node->ne[0],
                        m,
                        node->nb[1],
                        static_cast<size_t>(job.task.m_begin) * node->nb[1]);

                    struct ggml_tensor * mm = ggml_mul_mat(ctx, node->src[0], x);
                    mm->data = y->data;
                    mm->buffer = node->buffer;

                    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, 8, false);
                    ggml_build_forward_expand(graph, mm);

                    ok = (mm->data != nullptr) &&
                         (ggml_backend_graph_compute(backend_, graph) == GGML_STATUS_SUCCESS);
                    ggml_free(ctx);
                }
            } catch (...) {
                ok = false;
            }

            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (!ok) {
                    failed_ = true;
                }
                active_ = false;
                if (jobs_.empty()) {
                    drained_.notify_all();
                }
            }
        }
    }

    ggml_backend_t backend_;
    size_t ctx_bytes_;
    std::vector<uint8_t> ctx_storage_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::condition_variable drained_;
    std::deque<Job> jobs_;
    bool active_ = false;
    bool stopping_ = false;
    bool failed_ = false;
    std::thread worker_;
};

} // namespace

ggml_backend_t cpu_coengine_backend(const CoEngine * engine) noexcept {
    const auto * cpu = dynamic_cast<const CpuCoEngine *>(engine);
    return cpu ? cpu->backend() : nullptr;
}

std::unique_ptr<CoEngine> make_cpu_coengine(int n_threads) {
    if (n_threads <= 0) {
        n_threads = 1;
    }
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
    try {
        return std::make_unique<CpuCoEngine>(backend);
    } catch (...) {
        ggml_backend_free(backend);
        return nullptr;
    }
}

} // namespace xdna::v2
