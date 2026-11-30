#include "xdna-coexec.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

using namespace xdna::v2;

static_assert(std::is_same_v<std::underlying_type_t<CoStatus>, uint8_t>);
static_assert(static_cast<uint8_t>(CoStatus::OK) == 0);
static_assert(CoStatus::OK != CoStatus::DECLINED);
static_assert(CoStatus::DECLINED != CoStatus::FAILED_PRE_SUBMIT);
static_assert(CoStatus::FAILED_PRE_SUBMIT != CoStatus::FAILED_POST_SUBMIT);

static_assert(std::is_same_v<std::underlying_type_t<WaveResult>, uint8_t>);
static_assert(static_cast<uint8_t>(WaveResult::OK) == 0);
static_assert(WaveResult::OK != WaveResult::OK_WITH_CPU_FALLBACK);
static_assert(WaveResult::OK_WITH_CPU_FALLBACK != WaveResult::FAILED_UNRECOVERABLE);

static_assert(std::is_same_v<std::underlying_type_t<CoexecConfig::Mode>, uint8_t>);
static_assert(static_cast<uint8_t>(CoexecConfig::Mode::OFF) == 0);
static_assert(CoexecConfig::Mode::OFF != CoexecConfig::Mode::CPU);
static_assert(CoexecConfig::Mode::CPU != CoexecConfig::Mode::VULKAN);

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__,  \
                         __LINE__);                                              \
            return 1;                                                            \
        }                                                                        \
    } while (0)

int main() {
    ShapeKey a{GGML_TYPE_Q4_K, 12288, 4096};
    ShapeKey b{GGML_TYPE_Q4_K, 12288, 4096};
    ShapeKey c{GGML_TYPE_Q6_K, 12288, 4096};
    ShapeKey d{GGML_TYPE_Q4_K, 4096, 4096};
    ShapeKey e{GGML_TYPE_Q4_K, 12288, 2048};

    CHECK(a == b);
    CHECK(!(a == c));
    CHECK(!(a == d));
    CHECK(!(a == e));

    CoTask t;
    CHECK(t.node == nullptr && t.m_begin == 0 && t.m_end == 0);

    PlanParams pp;
    CHECK(pp.m_align == 32 && pp.min_co_rows == 64 && pp.allow_node_split && pp.allow_m_split);

    CoexecConfig cfg;
    CHECK(cfg.mode == CoexecConfig::Mode::OFF);
    CHECK(cfg.cpu_threads == 4);
    CHECK(cfg.replica_bytes == 0);
    CHECK(cfg.replica_match == "ffn_up");

    std::printf("test_v2_header: OK\n");
    return 0;
}
