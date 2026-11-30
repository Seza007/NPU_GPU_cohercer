#include "xdna-coexec.hpp"

#include <cstddef>
#include <vector>

namespace xdna::v2 {

namespace {

bool tensor_is_or_views(const struct ggml_tensor * t, const struct ggml_tensor * target) noexcept {
    for (int depth = 0; t != nullptr && depth < 16; ++depth) {
        if (t == target) {
            return true;
        }
        t = t->view_src;
    }
    return false;
}

bool reads_dst(const struct ggml_tensor * reader, const struct ggml_tensor * writer) noexcept {
    if (!reader || !writer) {
        return false;
    }
    if (tensor_is_or_views(reader->view_src, writer)) {
        return true;
    }
    for (int k = 0; k < GGML_MAX_SRC; ++k) {
        if (tensor_is_or_views(reader->src[k], writer)) {
            return true;
        }
    }
    return false;
}

bool same_src1(const struct ggml_tensor * a, const struct ggml_tensor * b) noexcept {
    if (a == b) {
        return a != nullptr;
    }
    if (!a || !b) {
        return false;
    }
    if (a->view_src != nullptr && a->view_src == b->view_src && a->view_offs == b->view_offs) {
        if (a->type != b->type) {
            return false;
        }
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (a->ne[d] != b->ne[d]) {
                return false;
            }
        }
        return true;
    }
    return false;
}

bool is_eligible_mul_mat(const struct ggml_tensor * node) noexcept {
    return node != nullptr && node->op == GGML_OP_MUL_MAT && node->src[1] != nullptr;
}

} // namespace

std::vector<SiblingGroup> find_sibling_groups(struct ggml_tensor * const * nodes, size_t n) {
    std::vector<SiblingGroup> result;
    if (!nodes || n < 2) {
        return result;
    }

    size_t i = 0;
    while (i < n) {
        if (!is_eligible_mul_mat(nodes[i])) {
            ++i;
            continue;
        }

        // Partition into maximal contiguous spans of eligible GGML_OP_MUL_MAT nodes
        // so that no group ever spans across a non-MUL_MAT op (e.g. an intervening MUL).
        size_t span_end = i + 1;
        while (span_end < n && is_eligible_mul_mat(nodes[span_end])) {
            ++span_end;
        }

        if (span_end - i >= 2) {
            std::vector<SiblingGroup> span_groups;
            for (size_t idx = i; idx < span_end; ++idx) {
                const struct ggml_tensor * cand = nodes[idx];
                bool placed = false;
                for (auto & grp : span_groups) {
                    const struct ggml_tensor * rep = nodes[grp.idx.front()];
                    if (!same_src1(cand->src[1], rep->src[1])) {
                        continue;
                    }
                    bool has_dep = false;
                    for (size_t member_idx : grp.idx) {
                        const struct ggml_tensor * member = nodes[member_idx];
                        if (reads_dst(cand, member) || reads_dst(member, cand)) {
                            has_dep = true;
                            break;
                        }
                    }
                    if (!has_dep) {
                        grp.idx.push_back(idx);
                        placed = true;
                        break;
                    }
                }
                if (!placed) {
                    SiblingGroup grp;
                    grp.idx.push_back(idx);
                    span_groups.push_back(std::move(grp));
                }
            }

            for (auto & grp : span_groups) {
                if (grp.idx.size() >= 2) {
                    result.push_back(std::move(grp));
                }
            }
        }

        i = span_end;
    }

    return result;
}

} // namespace xdna::v2
