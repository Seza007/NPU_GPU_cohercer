// ggml-xdna v2 split table (WP-03): TSV parser for per-shape NPU/co-engine rates.
#include "xdna-coexec.hpp"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace xdna::v2 {

namespace {

std::string_view trim(std::string_view s) noexcept {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b])) != 0) {
        ++b;
    }
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])) != 0) {
        --e;
    }
    return s.substr(b, e - b);
}

bool parse_positive_i64(std::string_view s, int64_t & out) noexcept {
    if (s.empty()) {
        return false;
    }
    int64_t value = 0;
    const char * first = s.data();
    const char * last  = s.data() + s.size();
    const std::from_chars_result res = std::from_chars(first, last, value);
    if (res.ec != std::errc() || res.ptr != last || value <= 0) {
        return false;
    }
    out = value;
    return true;
}

bool parse_positive_rate(std::string_view s, double & out) noexcept {
    if (s.empty()) {
        return false;
    }
    const std::string tmp(s);
    char * end = nullptr;
    const double value = std::strtod(tmp.c_str(), &end);
    if (end != tmp.c_str() + tmp.size()) {
        return false;
    }
    if (!std::isfinite(value) || !(value > 0.0)) {
        return false;
    }
    out = value;
    return true;
}

bool lookup_type(std::string_view name, enum ggml_type & out) noexcept {
    for (int t = 0; t < static_cast<int>(GGML_TYPE_COUNT); ++t) {
        const enum ggml_type type = static_cast<enum ggml_type>(t);
        const char * type_name = ggml_type_name(type);
        if (type_name != nullptr && name == type_name) {
            out = type;
            return true;
        }
    }
    return false;
}

std::string line_error(size_t line_no, const char * what) {
    return "line " + std::to_string(line_no) + ": " + what;
}

} // namespace

bool SplitTable::load_tsv(const std::string & text, std::string * err) {
    std::vector<SplitEntry> parsed;

    const auto fail = [&](size_t line_no, const char * what) {
        if (err != nullptr) {
            *err = line_error(line_no, what);
        }
        entries_.clear();
        return false;
    };

    size_t line_no = 0;
    size_t pos     = 0;
    while (pos <= text.size()) {
        const size_t eol = text.find('\n', pos);
        const size_t end = (eol == std::string::npos) ? text.size() : eol;
        std::string_view line(text.data() + pos, end - pos);
        pos = (eol == std::string::npos) ? text.size() + 1 : eol + 1;
        ++line_no;

        const size_t hash = line.find('#');
        if (hash != std::string_view::npos) {
            line = line.substr(0, hash);
        }
        line = trim(line);
        if (line.empty()) {
            continue;
        }

        std::string_view fields[6];
        size_t nfields = 0;
        size_t p       = 0;
        while (p < line.size()) {
            while (p < line.size() && std::isspace(static_cast<unsigned char>(line[p])) != 0) {
                ++p;
            }
            if (p >= line.size()) {
                break;
            }
            const size_t start = p;
            while (p < line.size() && std::isspace(static_cast<unsigned char>(line[p])) == 0) {
                ++p;
            }
            if (nfields < 6) {
                fields[nfields] = line.substr(start, p - start);
            }
            ++nfields;
        }

        if (nfields != 5) {
            return fail(line_no, "expected 5 fields");
        }

        SplitEntry entry;
        if (!lookup_type(fields[0], entry.key.wtype)) {
            return fail(line_no, "unknown dtype");
        }
        if (!parse_positive_i64(fields[1], entry.key.n)) {
            return fail(line_no, "invalid N");
        }
        if (!parse_positive_i64(fields[2], entry.key.k)) {
            return fail(line_no, "invalid K");
        }
        if (!parse_positive_rate(fields[3], entry.npu_ns_per_row)) {
            return fail(line_no, "invalid npu_ns_per_row");
        }
        if (!parse_positive_rate(fields[4], entry.co_ns_per_row)) {
            return fail(line_no, "invalid co_ns_per_row");
        }

        bool replaced = false;
        for (SplitEntry & existing : parsed) {
            if (existing.key == entry.key) {
                existing = entry;
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            parsed.push_back(entry);
        }
    }

    entries_ = std::move(parsed);
    if (err != nullptr) {
        err->clear();
    }
    return true;
}

const SplitEntry * SplitTable::find(const ShapeKey & key) const noexcept {
    for (const SplitEntry & entry : entries_) {
        if (entry.key == key) {
            return &entry;
        }
    }
    return nullptr;
}

size_t SplitTable::size() const noexcept {
    return entries_.size();
}

} // namespace xdna::v2
