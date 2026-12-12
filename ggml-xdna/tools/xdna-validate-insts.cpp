// xdna-validate-insts: run xdna_validate_inst_stream() on an .insts.bin.
//   xdna-validate-insts <file.insts.bin> <M> <N> <K> <block_bytes>
// block_bytes: 144 q4_k, 176 q5_k, 210 q6_k. A is BF16 [M,K], C is FP32 [M,N].
// Link against libggml-xdna.so. Exit 0 iff the stream validates.
#include "../src/xdna_common.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s file.insts.bin M N K block_bytes\n", argv[0]);
        return 2;
    }
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (raw.empty() || raw.size() % 4) {
        std::fprintf(stderr, "%s: bad size %zu\n", argv[1], raw.size());
        return 2;
    }
    const size_t M = std::strtoull(argv[2], nullptr, 10), N = std::strtoull(argv[3], nullptr, 10);
    const size_t K = std::strtoull(argv[4], nullptr, 10), blk = std::strtoull(argv[5], nullptr, 10);
    std::vector<uint32_t> w(raw.size() / 4);
    std::memcpy(w.data(), raw.data(), raw.size());
    const auto r = xdna::xdna_validate_inst_stream(w.data(), w.size(), M * K * 2, N * (K / 256) * blk, M * N * 4);
    std::printf("%s: %s%s (v01=%d bd_count=%u mm2s=%zu s2mm=%zu)\n", argv[1], r.ok ? "OK" : "REJECT: ",
                r.ok ? "" : r.error_msg.c_str(), (int) r.v01, r.bd_count, r.shim_mm2s_bytes, r.shim_s2mm_bytes);
    return r.ok ? 0 : 1;
}
