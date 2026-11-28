#include <algorithm>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include <drm/amdxdna_accel.h>

#if defined(GGML_XDNA_HAS_XRT)
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_kernel.h>
#include <xrt/experimental/xrt_xclbin.h>
#endif

namespace {

struct ProbeOptions {
    bool        json                = false;
    bool        quick               = false;
    size_t      max_mb              = 256;
    size_t      mem_stress_mb       = 512;
    bool        mem_stress_explicit = false;
    std::string xclbin_path;
    std::string xclbin2_path;
    std::string insts_path;
    std::string accel_node          = "/dev/accel/accel0";
};

struct ProcMemSnapshot {
    bool     ok               = false;
    uint64_t mem_avail_bytes  = 0;
    uint64_t unevictable_bytes= 0;
    uint64_t mlocked_bytes    = 0;
};

struct GClkReport {
    bool        ioctl_ok          = false;
    bool        xrt_ok            = false;
    std::string error_msg;
    uint32_t    cols              = 0;
    uint32_t    rows              = 0;
    uint32_t    col_size          = 0;
    uint32_t    aie_ver_major     = 0;
    uint32_t    aie_ver_minor     = 0;
    uint16_t    core_rows         = 0;
    uint16_t    core_row_start    = 0;
    uint16_t    mem_rows          = 0;
    uint16_t    mem_row_start     = 0;
    uint16_t    shim_rows         = 0;
    uint16_t    shim_row_start    = 0;
    uint32_t    fw_major          = 0;
    uint32_t    fw_minor          = 0;
    uint32_t    fw_patch          = 0;
    uint32_t    fw_build          = 0;
    std::string mp_npu_clk_name;
    uint32_t    mp_npu_clk_mhz    = 0;
    std::string h_clk_name;
    uint32_t    h_clk_mhz         = 0;
    int32_t     power_mode        = -1;
    uint64_t    npu_clk_max       = 0;
    uint64_t    npu_tops_max      = 0;
    uint64_t    npu_task_max      = 0;
    uint64_t    npu_tops_curr     = 0;
    uint64_t    npu_task_curr     = 0;
    std::string xrt_name;
    std::string xrt_bdf;
    std::string xrt_platform;
    uint64_t    xrt_max_clk_mhz   = 0;
};

struct GMemReport {
    bool        tested                    = false;
    bool        independent               = false;
    std::string sysfs_path;
    uint64_t    gtt_before_bytes          = 0;
    uint64_t    gtt_during_bytes          = 0;
    uint64_t    gtt_after_bytes           = 0;
    int64_t     gtt_delta_bytes           = 0;
    uint64_t    mem_avail_before_bytes    = 0;
    uint64_t    mem_avail_during_bytes    = 0;
    uint64_t    mem_avail_after_bytes     = 0;
    int64_t     mem_avail_delta_bytes     = 0;
    uint64_t    unevictable_before_bytes  = 0;
    uint64_t    unevictable_during_bytes  = 0;
    uint64_t    unevictable_after_bytes   = 0;
    int64_t     unevictable_delta_bytes   = 0;
    uint64_t    mlocked_before_bytes      = 0;
    uint64_t    mlocked_during_bytes      = 0;
    uint64_t    mlocked_after_bytes       = 0;
    int64_t     mlocked_delta_bytes       = 0;
    size_t      alloc_bytes               = 0;
    std::string bo_kind;
    std::string note;
};

struct GBoEntry {
    size_t      size_bytes        = 0;
    bool        ext_bo_ok         = false;
    bool        host_only_ok      = false;
    bool        data_verified     = false;
    uint64_t    bo_dev_addr       = 0;
    size_t      thp_kb            = 0;
    double      import_ms         = 0.0;
    std::string access_used;
    std::string error_msg;
};

struct GSyncEntry {
    size_t      size_bytes        = 0;
    std::string direction;
    int         iterations        = 0;
    bool        ok                = false;
    double      min_us            = 0.0;
    double      p50_us            = 0.0;
    double      avg_us            = 0.0;
    double      p99_us            = 0.0;
    double      gb_per_s          = 0.0;
    std::string error_msg;
};

struct GLatReport {
    std::string status; // "PASS", "FAIL", "SKIPPED (no xclbin)"
    bool        insts_loaded         = false;
    std::string kernel_name;
    int         single_iters         = 0;
    double      single_min_us        = 0.0;
    double      single_p50_us        = 0.0;
    double      single_avg_us        = 0.0;
    double      single_p99_us        = 0.0;
    bool        wait2_50ms_ok        = false;
    int         runlist_len          = 8;
    int         runlist_iters        = 0;
    double      runlist_batch_min_us = 0.0;
    double      runlist_batch_p50_us = 0.0;
    double      runlist_batch_p99_us = 0.0;
    double      runlist_amort_us     = 0.0;
    std::string note;
};

struct GBwEntry {
    size_t      size_bytes        = 0;
    std::string bo_kind;
    int         iterations        = 0;
    bool        ok                = false;
    bool        data_verified     = false;
    double      min_us            = 0.0;
    double      p50_us            = 0.0;
    double      avg_us            = 0.0;
    double      p99_us            = 0.0;
    double      rw_gb_per_s       = 0.0; // 2 * size / run_avg_us
    double      e2e_rw_gb_per_s   = 0.0; // 2 * size / (sync_to + run + sync_from)
    std::string error_msg;
};

struct GBwReport {
    std::string           status; // "PASS", "FAIL", "SKIPPED (requires --xclbin and --insts)"
    std::string           note;
    std::vector<GBwEntry> entries;
};

struct GCtxReport {
    std::string status; // "PASS", "FAIL", "SKIPPED (no xclbin)"
    int         max_contexts        = 0;
    bool        switch_tested       = false;
    bool        simultaneous_hw_ctx = false;
    std::string switch_mode;
    int         switch_iters        = 0;
    double      switch_min_us       = 0.0;
    double      switch_p50_us       = 0.0;
    double      switch_avg_us       = 0.0;
    double      switch_p99_us       = 0.0;
    std::string note;
};

static std::string json_escape(const std::string & s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\b': oss << "\\b";  break;
            case '\f': oss << "\\f";  break;
            case '\n': oss << "\\n";  break;
            case '\r': oss << "\\r";  break;
            case '\t': oss << "\\t";  break;
            default:
                if (c < 0x20) {
                    oss << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << int(c);
                } else {
                    oss << char(c);
                }
        }
    }
    return oss.str();
}

static std::string cstr_trimmed(const uint8_t * buf, size_t max_len) {
    size_t len = 0;
    while (len < max_len && buf[len] != '\0') {
        ++len;
    }
    return std::string(reinterpret_cast<const char *>(buf), len);
}

static bool read_u64_file(const std::string & path, uint64_t & out_val) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return false;
    }
    ifs >> out_val;
    return !ifs.fail();
}

static ProcMemSnapshot read_proc_meminfo() {
    ProcMemSnapshot snap;
    std::ifstream ifs("/proc/meminfo");
    if (!ifs.is_open()) {
        return snap;
    }
    std::string line;
    int found = 0;
    while (std::getline(ifs, line)) {
        auto parse_kb = [&](const char * prefix, uint64_t & out_bytes) -> bool {
            const size_t plen = std::strlen(prefix);
            if (line.rfind(prefix, 0) != 0) {
                return false;
            }
            std::istringstream iss(line.substr(plen));
            uint64_t kb = 0;
            if (iss >> kb) {
                out_bytes = kb * 1024ULL;
                return true;
            }
            return false;
        };
        if (parse_kb("MemAvailable:", snap.mem_avail_bytes)) {
            ++found;
        } else if (parse_kb("Unevictable:", snap.unevictable_bytes)) {
            ++found;
        } else if (parse_kb("Mlocked:", snap.mlocked_bytes)) {
            ++found;
        }
    }
    snap.ok = (found > 0);
    return snap;
}

static std::string find_gtt_used_sysfs() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string preferred = "/sys/class/drm/card1/device/mem_info_gtt_used";
    if (fs::exists(preferred, ec)) {
        return preferred;
    }
    for (const auto & entry : fs::directory_iterator("/sys/class/drm", ec)) {
        const std::string fname = entry.path().filename().string();
        if (fname.rfind("card", 0) == 0 && fname.find('-') == std::string::npos) {
            fs::path p = entry.path() / "device" / "mem_info_gtt_used";
            if (fs::exists(p, ec)) {
                return p.string();
            }
        }
    }
    return {};
}

static size_t query_anon_hugepages_kb(void * ptr) {
    std::ifstream ifs("/proc/self/smaps");
    if (!ifs.is_open()) {
        return 0;
    }
    const uintptr_t target = reinterpret_cast<uintptr_t>(ptr);
    std::string line;
    bool in_vma = false;
    while (std::getline(ifs, line)) {
        if (!line.empty() && std::isxdigit(static_cast<unsigned char>(line[0]))) {
            in_vma = false;
            auto dash = line.find('-');
            auto sp   = line.find(' ');
            if (dash != std::string::npos && sp != std::string::npos && dash < sp) {
                uintptr_t start = std::strtoull(line.substr(0, dash).c_str(), nullptr, 16);
                uintptr_t end   = std::strtoull(line.substr(dash + 1, sp - dash - 1).c_str(), nullptr, 16);
                if (target >= start && target < end) {
                    in_vma = true;
                }
            }
        } else if (in_vma && line.rfind("AnonHugePages:", 0) == 0) {
            std::istringstream iss(line.substr(14));
            size_t kb = 0;
            iss >> kb;
            return kb;
        }
    }
    return 0;
}

static void compute_stats(std::vector<double> samples, double & min_v, double & p50_v, double & avg_v, double & p99_v) {
    if (samples.empty()) {
        min_v = p50_v = avg_v = p99_v = 0.0;
        return;
    }
    std::sort(samples.begin(), samples.end());
    min_v = samples.front();
    p50_v = samples[samples.size() / 2];
    const size_t p99_idx = std::min(samples.size() - 1,
                                    static_cast<size_t>(std::ceil(0.99 * static_cast<double>(samples.size()))) - 1);
    p99_v = samples[p99_idx];
    avg_v = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
}

#if defined(GGML_XDNA_HAS_XRT)
// R-3 XRT 2.21.75 invariant: ALWAYS slice xrt::ext::bo into xrt::bo before kernel binding/use.
static xrt::bo make_sliced_ext_bo(
    const xrt::device &       dev,
    void *                    ptr,
    size_t                    size_bytes,
    xrt::ext::bo::access_mode access) {
    xrt::ext::bo ext_bo(dev, ptr, size_bytes, access);
    xrt::bo sliced = ext_bo;
    return sliced;
}

static std::vector<uint32_t> load_inst_words_or_default(const std::string & insts_path, bool & out_loaded) {
    out_loaded = false;
    if (!insts_path.empty()) {
        std::ifstream ifs(insts_path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            throw std::runtime_error("Failed to open --insts file: " + insts_path);
        }
        const std::streamsize byte_sz = ifs.tellg();
        if (byte_sz <= 0 || (byte_sz % 4) != 0) {
            throw std::runtime_error("Invalid --insts size (must be positive multiple of 4 bytes)");
        }
        ifs.seekg(0, std::ios::beg);
        std::vector<uint32_t> words(static_cast<size_t>(byte_sz) / 4);
        if (!ifs.read(reinterpret_cast<char *>(words.data()), byte_sz)) {
            throw std::runtime_error("Failed to read --insts file: " + insts_path);
        }
        out_loaded = true;
        return words;
    }
    // Minimal 4-word XAie_TxnHeader v1.0 (npu2, 0 ops, 16 bytes) for empty-kernel G-LAT
    return { 0x06040001u, 0x00000108u, 0u, 16u };
}

static xrt::kernel open_primary_kernel(const xrt::hw_context & hw_ctx, const xrt::xclbin & xclbin, std::string & out_name) {
    try {
        out_name = "MLIR_AIE";
        return xrt::kernel(hw_ctx, out_name);
    } catch (...) {
        const auto kernels = xclbin.get_kernels();
        if (!kernels.empty()) {
            out_name = kernels.front().get_name();
            return xrt::kernel(hw_ctx, out_name);
        }
        throw;
    }
}

static bool probe_kernel_has_arg5(const xrt::kernel & krnl, int & out_grp5) {
    try {
        out_grp5 = krnl.group_id(5);
        return true;
    } catch (...) {
        out_grp5 = -1;
        return false;
    }
}

static int safe_group_id(const xrt::kernel & krnl, int argno, int fallback_grp) {
    try {
        return krnl.group_id(argno);
    } catch (...) {
        return fallback_grp;
    }
}
#endif

template <typename T>
static bool amdxdna_get_info(int fd, uint32_t param, T & out_struct) {
    std::memset(&out_struct, 0, sizeof(T));
    struct amdxdna_drm_get_info info {};
    info.param       = param;
    info.buffer_size = sizeof(T);
    info.buffer      = reinterpret_cast<uint64_t>(&out_struct);
    return ::ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &info) == 0;
}

static GClkReport run_g_clk(const ProbeOptions & opts) {
    GClkReport rep;
    int fd = ::open(opts.accel_node.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        rep.error_msg = std::string("open(") + opts.accel_node + ") failed: " + std::strerror(errno);
    } else {
        struct amdxdna_drm_query_aie_metadata aie_meta {};
        if (amdxdna_get_info(fd, DRM_AMDXDNA_QUERY_AIE_METADATA, aie_meta)) {
            rep.ioctl_ok       = true;
            rep.cols           = aie_meta.cols;
            rep.rows           = aie_meta.rows;
            rep.col_size       = aie_meta.col_size;
            rep.aie_ver_major  = aie_meta.version.major;
            rep.aie_ver_minor  = aie_meta.version.minor;
            rep.core_rows      = aie_meta.core.row_count;
            rep.core_row_start = aie_meta.core.row_start;
            rep.mem_rows       = aie_meta.mem.row_count;
            rep.mem_row_start  = aie_meta.mem.row_start;
            rep.shim_rows      = aie_meta.shim.row_count;
            rep.shim_row_start = aie_meta.shim.row_start;
        } else {
            struct amdxdna_drm_query_aie_version ver {};
            if (amdxdna_get_info(fd, DRM_AMDXDNA_QUERY_AIE_VERSION, ver)) {
                rep.ioctl_ok      = true;
                rep.aie_ver_major = ver.major;
                rep.aie_ver_minor = ver.minor;
            }
        }

        struct amdxdna_drm_query_firmware_version fw {};
        if (amdxdna_get_info(fd, DRM_AMDXDNA_QUERY_FIRMWARE_VERSION, fw)) {
            rep.fw_major = fw.major;
            rep.fw_minor = fw.minor;
            rep.fw_patch = fw.patch;
            rep.fw_build = fw.build;
        }

        struct amdxdna_drm_query_clock_metadata clk {};
        if (amdxdna_get_info(fd, DRM_AMDXDNA_QUERY_CLOCK_METADATA, clk)) {
            rep.mp_npu_clk_name = cstr_trimmed(clk.mp_npu_clock.name, sizeof(clk.mp_npu_clock.name));
            rep.mp_npu_clk_mhz  = clk.mp_npu_clock.freq_mhz;
            rep.h_clk_name      = cstr_trimmed(clk.h_clock.name, sizeof(clk.h_clock.name));
            rep.h_clk_mhz       = clk.h_clock.freq_mhz;
        }

        struct amdxdna_drm_get_power_mode pm {};
        if (amdxdna_get_info(fd, DRM_AMDXDNA_GET_POWER_MODE, pm)) {
            rep.power_mode = pm.power_mode;
        }

        struct amdxdna_drm_get_resource_info res {};
        if (amdxdna_get_info(fd, DRM_AMDXDNA_QUERY_RESOURCE_INFO, res)) {
            rep.npu_clk_max   = res.npu_clk_max;
            rep.npu_tops_max  = res.npu_tops_max;
            rep.npu_task_max  = res.npu_task_max;
            rep.npu_tops_curr = res.npu_tops_curr;
            rep.npu_task_curr = res.npu_task_curr;
        }

        ::close(fd);
    }

#if defined(GGML_XDNA_HAS_XRT)
    try {
        xrt::device dev(0);
        rep.xrt_ok = true;
        try { rep.xrt_name        = dev.get_info<xrt::info::device::name>(); } catch (...) {}
        try { rep.xrt_bdf         = dev.get_info<xrt::info::device::bdf>(); } catch (...) {}
        try { rep.xrt_platform    = dev.get_info<xrt::info::device::platform>(); } catch (...) {}
        try { rep.xrt_max_clk_mhz = dev.get_info<xrt::info::device::max_clock_frequency_mhz>(); } catch (...) {}
    } catch (const std::exception & e) {
        if (!rep.error_msg.empty()) rep.error_msg += "; ";
        rep.error_msg += std::string("xrt::device(0) failed: ") + e.what();
    }
#endif
    return rep;
}

static GMemReport run_g_mem(const ProbeOptions & opts) {
    GMemReport rep;
    const size_t stress_mb = std::max<size_t>(1, opts.mem_stress_mb);
    rep.alloc_bytes = stress_mb * 1024ULL * 1024ULL;
    rep.sysfs_path  = find_gtt_used_sysfs();

    const ProcMemSnapshot mem_before = read_proc_meminfo();
    rep.mem_avail_before_bytes   = mem_before.mem_avail_bytes;
    rep.unevictable_before_bytes = mem_before.unevictable_bytes;
    rep.mlocked_before_bytes     = mem_before.mlocked_bytes;

    if (rep.sysfs_path.empty()) {
        rep.note = "No /sys/class/drm/card*/device/mem_info_gtt_used found";
        return rep;
    }
    if (!read_u64_file(rep.sysfs_path, rep.gtt_before_bytes)) {
        rep.note = "Failed to read " + rep.sysfs_path;
        return rep;
    }

#if defined(GGML_XDNA_HAS_XRT)
    try {
        xrt::device dev(0);
        void * ptr = ::mmap(nullptr, rep.alloc_bytes, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) {
            rep.note = std::string("mmap failed: ") + std::strerror(errno);
            return rep;
        }
        (void)::madvise(ptr, rep.alloc_bytes, MADV_HUGEPAGE);
        auto * bytes = static_cast<volatile uint8_t *>(ptr);
        for (size_t off = 0; off < rep.alloc_bytes; off += 4096) {
            bytes[off] = static_cast<uint8_t>((off >> 12) & 0xFF);
        }

        std::unique_ptr<xrt::bo> bo;
        bool owns_mmap = true;
        try {
            xrt::bo sliced = make_sliced_ext_bo(
                dev, ptr, rep.alloc_bytes,
                xrt::ext::bo::access_mode::read | xrt::ext::bo::access_mode::write);
            bo          = std::make_unique<xrt::bo>(std::move(sliced));
            rep.bo_kind = "USERPTR_EXT";
        } catch (const std::exception &) {
            // R-3: never pass flags::normal; never map BO read-only
            bo = std::make_unique<xrt::bo>(dev, rep.alloc_bytes, xrt::bo::flags::host_only, 0);
            void * mapped = bo->map<void *>();
            if (mapped) {
                auto * mbytes = static_cast<volatile uint8_t *>(mapped);
                for (size_t off = 0; off < rep.alloc_bytes; off += 4096) {
                    mbytes[off] = 0x5A;
                }
            }
            ::munmap(ptr, rep.alloc_bytes);
            ptr       = nullptr;
            owns_mmap = false;
            rep.bo_kind = "HOST_ONLY_SHARE";
        }

        bo->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        read_u64_file(rep.sysfs_path, rep.gtt_during_bytes);
        const ProcMemSnapshot mem_during = read_proc_meminfo();
        rep.mem_avail_during_bytes   = mem_during.mem_avail_bytes;
        rep.unevictable_during_bytes = mem_during.unevictable_bytes;
        rep.mlocked_during_bytes     = mem_during.mlocked_bytes;

        bo.reset();
        if (owns_mmap && ptr) {
            ::munmap(ptr, rep.alloc_bytes);
        }

        read_u64_file(rep.sysfs_path, rep.gtt_after_bytes);
        const ProcMemSnapshot mem_after = read_proc_meminfo();
        rep.mem_avail_after_bytes   = mem_after.mem_avail_bytes;
        rep.unevictable_after_bytes = mem_after.unevictable_bytes;
        rep.mlocked_after_bytes     = mem_after.mlocked_bytes;

        rep.gtt_delta_bytes = static_cast<int64_t>(rep.gtt_during_bytes) -
                              static_cast<int64_t>(rep.gtt_before_bytes);
        rep.mem_avail_delta_bytes = static_cast<int64_t>(rep.mem_avail_during_bytes) -
                                    static_cast<int64_t>(rep.mem_avail_before_bytes);
        rep.unevictable_delta_bytes = static_cast<int64_t>(rep.unevictable_during_bytes) -
                                      static_cast<int64_t>(rep.unevictable_before_bytes);
        rep.mlocked_delta_bytes = static_cast<int64_t>(rep.mlocked_during_bytes) -
                                  static_cast<int64_t>(rep.mlocked_before_bytes);

        rep.tested = true;
        // If amdxdna allocated in amdgpu GTT, delta would track alloc_bytes.
        const int64_t gtt_threshold = std::max<int64_t>(16LL * 1024 * 1024, static_cast<int64_t>(rep.alloc_bytes) / 4);
        rep.independent = std::llabs(rep.gtt_delta_bytes) < gtt_threshold;
        rep.note        = rep.independent
                              ? "PASS (amdxdna BO does not consume amdgpu TTM GTT)"
                              : "WARNING (significant GTT delta observed)";
    } catch (const std::exception & e) {
        rep.note = std::string("G-MEM probe error: ") + e.what();
    }
#else
    rep.note = "Built without XRT";
#endif
    return rep;
}

static std::vector<GBoEntry> run_g_bo(const ProbeOptions & opts) {
    std::vector<GBoEntry> out;
#if !defined(GGML_XDNA_HAS_XRT)
    (void)opts;
    return out;
#else
    std::vector<size_t> mb_sizes = {4, 64};
    if (opts.max_mb != 4 && opts.max_mb != 64) {
        mb_sizes.push_back(opts.max_mb);
    }

    try {
        xrt::device dev(0);
        for (size_t mb : mb_sizes) {
            GBoEntry e;
            e.size_bytes = mb * 1024ULL * 1024ULL;
            void * ptr   = ::mmap(nullptr, e.size_bytes, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (ptr == MAP_FAILED) {
                e.error_msg = std::string("mmap failed: ") + std::strerror(errno);
                out.push_back(std::move(e));
                continue;
            }
            (void)::madvise(ptr, e.size_bytes, MADV_HUGEPAGE);
            auto * u8 = static_cast<uint8_t *>(ptr);
            for (size_t off = 0; off < e.size_bytes; off += 4096) {
                u8[off] = static_cast<uint8_t>((off >> 12) ^ 0xA5);
            }
            e.thp_kb = query_anon_hugepages_kb(ptr);

            auto t0 = std::chrono::steady_clock::now();
            std::unique_ptr<xrt::bo> bo;
            try {
                xrt::bo sliced = make_sliced_ext_bo(
                    dev, ptr, e.size_bytes,
                    xrt::ext::bo::access_mode::read | xrt::ext::bo::access_mode::write);
                bo            = std::make_unique<xrt::bo>(std::move(sliced));
                e.ext_bo_ok   = true;
                e.access_used = "read|write";
            } catch (const std::exception & ex_rw) {
                try {
                    xrt::bo sliced = make_sliced_ext_bo(
                        dev, ptr, e.size_bytes, xrt::ext::bo::access_mode::read);
                    bo            = std::make_unique<xrt::bo>(std::move(sliced));
                    e.ext_bo_ok   = true;
                    e.access_used = "read";
                } catch (const std::exception & ex_ro) {
                    try {
                        xrt::bo sliced = make_sliced_ext_bo(
                            dev, ptr, e.size_bytes, xrt::ext::bo::access_mode::local);
                        bo            = std::make_unique<xrt::bo>(std::move(sliced));
                        e.ext_bo_ok   = true;
                        e.access_used = "local";
                    } catch (const std::exception & ex_loc) {
                        e.error_msg = std::string("ext::bo rw='") + ex_rw.what() +
                                      "', ro='" + ex_ro.what() +
                                      "', local='" + ex_loc.what() + "'";
                    }
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            e.import_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            if (bo) {
                try {
                    e.bo_dev_addr = bo->address();
                } catch (...) {
                    e.bo_dev_addr = 0;
                }
                try {
                    bo->sync(XCL_BO_SYNC_BO_TO_DEVICE);
                    if (e.access_used == "read|write" || e.access_used == "local") {
                        bo->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                    }
                    bool match = true;
                    for (size_t off = 0; off < e.size_bytes; off += 4096) {
                        if (u8[off] != static_cast<uint8_t>((off >> 12) ^ 0xA5)) {
                            match = false;
                            break;
                        }
                    }
                    e.data_verified = match;
                } catch (const std::exception & ex_sync) {
                    if (!e.error_msg.empty()) e.error_msg += "; ";
                    e.error_msg += std::string("sync failed: ") + ex_sync.what();
                }
                bo.reset();
            }
            ::munmap(ptr, e.size_bytes);

            if (mb == 4) {
                try {
                    xrt::bo hbo(dev, e.size_bytes, xrt::bo::flags::host_only, 0);
                    void * mp = hbo.map<void *>();
                    e.host_only_ok = (mp != nullptr);
                    if (!e.ext_bo_ok && mp != nullptr) {
                        try {
                            e.bo_dev_addr = hbo.address();
                        } catch (...) {
                            e.bo_dev_addr = 0;
                        }
                        std::memset(mp, 0x5A, 4096);
                        hbo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
                        hbo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                        e.data_verified = (static_cast<uint8_t *>(mp)[0] == 0x5A);
                    }
                } catch (...) {
                    e.host_only_ok = false;
                }
            }
            out.push_back(std::move(e));
        }
    } catch (const std::exception & e) {
        GBoEntry err;
        err.error_msg = e.what();
        out.push_back(std::move(err));
    }
    return out;
#endif
}

static std::vector<GSyncEntry> run_g_sync(const ProbeOptions & opts) {
    std::vector<GSyncEntry> out;
#if !defined(GGML_XDNA_HAS_XRT)
    (void)opts;
    return out;
#else
    const size_t max_sync_bytes = 64ULL * 1024 * 1024;
    const std::vector<size_t> test_sizes = {
        64ULL * 1024,
        1024ULL * 1024,
        64ULL * 1024 * 1024,
    };

    try {
        xrt::device dev(0);
        void * ptr = ::mmap(nullptr, max_sync_bytes, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) {
            return out;
        }
        (void)::madvise(ptr, max_sync_bytes, MADV_HUGEPAGE);
        std::memset(ptr, 0x3C, max_sync_bytes);

        std::unique_ptr<xrt::bo> bo;
        bool owns_mmap = true;
        try {
            xrt::bo sliced = make_sliced_ext_bo(
                dev, ptr, max_sync_bytes,
                xrt::ext::bo::access_mode::read | xrt::ext::bo::access_mode::write);
            bo = std::make_unique<xrt::bo>(std::move(sliced));
        } catch (...) {
            bo = std::make_unique<xrt::bo>(dev, max_sync_bytes, xrt::bo::flags::host_only, 0);
            ::munmap(ptr, max_sync_bytes);
            ptr       = nullptr;
            owns_mmap = false;
        }

        const struct {
            xclBOSyncDirection dir;
            const char *       name;
        } dirs[] = {
            {XCL_BO_SYNC_BO_TO_DEVICE,   "TO_DEVICE"},
            {XCL_BO_SYNC_BO_FROM_DEVICE, "FROM_DEVICE"},
        };

        for (size_t sz : test_sizes) {
            int iters = (sz >= 64ULL * 1024 * 1024) ? (opts.quick ? 3 : 6)
                                                    : (opts.quick ? 10 : 25);
            for (const auto & d : dirs) {
                GSyncEntry e;
                e.size_bytes = sz;
                e.direction  = d.name;
                e.iterations = iters;

                try {
                    // Warmup
                    bo->sync(d.dir, sz, 0);
                    bo->sync(d.dir, sz, 0);

                    std::vector<double> samples;
                    samples.reserve(static_cast<size_t>(iters));
                    for (int i = 0; i < iters; ++i) {
                        auto t0 = std::chrono::steady_clock::now();
                        bo->sync(d.dir, sz, 0);
                        auto t1 = std::chrono::steady_clock::now();
                        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                        samples.push_back(us);
                    }
                    compute_stats(std::move(samples), e.min_us, e.p50_us, e.avg_us, e.p99_us);
                    e.ok       = true;
                    e.gb_per_s = (e.avg_us > 0.0)
                                     ? (static_cast<double>(sz) / (e.avg_us * 1000.0))
                                     : 0.0;
                } catch (const std::exception & ex) {
                    e.ok        = false;
                    e.error_msg = ex.what();
                }
                out.push_back(std::move(e));
            }
        }

        bo.reset();
        if (owns_mmap && ptr) {
            ::munmap(ptr, max_sync_bytes);
        }
    } catch (const std::exception &) {
        // Return partial entries
    }
    return out;
#endif
}

static GLatReport run_g_lat(const ProbeOptions & opts) {
    GLatReport rep;
    if (opts.xclbin_path.empty()) {
        rep.status = "SKIPPED (no xclbin)";
        rep.note   = "Pass --xclbin <path> (and optional --insts <path>) to benchmark xrt::run and xrt::runlist(8)";
        return rep;
    }
#if !defined(GGML_XDNA_HAS_XRT)
    rep.status = "SKIPPED (no XRT)";
    return rep;
#else
    try {
        xrt::device dev(0);
        xrt::xclbin xclbin(opts.xclbin_path);
        auto uuid = dev.register_xclbin(xclbin);
        xrt::hw_context hw_ctx(dev, uuid);
        xrt::kernel krnl = open_primary_kernel(hw_ctx, xclbin, rep.kernel_name);

        std::vector<uint32_t> inst_words = load_inst_words_or_default(opts.insts_path, rep.insts_loaded);
        const size_t inst_bytes = std::max<size_t>(4096, inst_words.size() * sizeof(uint32_t));
        const int grp_inst = safe_group_id(krnl, 1, 0);
        const int grp_in   = safe_group_id(krnl, 3, 0);
        const int grp_out  = safe_group_id(krnl, 4, 0);
        int grp_c = -1;
        const bool has_arg5 = probe_kernel_has_arg5(krnl, grp_c);

        xrt::bo bo_inst;
        try {
            bo_inst = xrt::bo(dev, inst_bytes, xrt::bo::flags::cacheable, static_cast<xrt::memory_group>(grp_inst));
        } catch (...) {
            bo_inst = xrt::bo(dev, inst_bytes, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(grp_inst));
        }
        uint32_t * inst_map = bo_inst.map<uint32_t *>();
        std::memset(inst_map, 0, inst_bytes);
        std::memcpy(inst_map, inst_words.data(), inst_words.size() * sizeof(uint32_t));
        bo_inst.sync(XCL_BO_SYNC_BO_TO_DEVICE, inst_bytes, 0);

        const size_t dummy_bytes = 4ULL * 1024 * 1024;
        xrt::bo bo_in(dev, dummy_bytes, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(grp_in));
        xrt::bo bo_out(dev, dummy_bytes, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(grp_out));
        std::memset(bo_in.map<void *>(), 0, dummy_bytes);
        std::memset(bo_out.map<void *>(), 0, dummy_bytes);
        bo_in.sync(XCL_BO_SYNC_BO_TO_DEVICE, dummy_bytes, 0);
        bo_out.sync(XCL_BO_SYNC_BO_TO_DEVICE, dummy_bytes, 0);

        xrt::bo bo_c;
        if (has_arg5) {
            bo_c = xrt::bo(dev, dummy_bytes, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(grp_c));
            std::memset(bo_c.map<void *>(), 0, dummy_bytes);
            bo_c.sync(XCL_BO_SYNC_BO_TO_DEVICE, dummy_bytes, 0);
        }

        const uint32_t opcode  = 3;
        const uint32_t n_words = static_cast<uint32_t>(inst_words.size());

        auto configure_run = [&](xrt::run & r) {
            r.set_arg(0, opcode);
            r.set_arg(1, bo_inst);
            r.set_arg(2, n_words);
            r.set_arg(3, bo_in);
            r.set_arg(4, bo_out);
            if (has_arg5) {
                r.set_arg(5, bo_c);
            }
        };

        // 1. Single xrt::run latency + wait2(50ms) verification
        rep.single_iters = opts.quick ? 20 : 100;
        xrt::run single_run(krnl);
        configure_run(single_run);

        for (int w = 0; w < 2; ++w) {
            single_run.start();
            if (single_run.wait2(std::chrono::milliseconds(50)) == std::cv_status::timeout) {
                single_run.abort();
                rep.status = "FAIL";
                rep.note   = "Warmup wait2(50ms) timed out";
                return rep;
            }
        }

        bool all_wait2_ok = true;
        std::vector<double> single_samples;
        single_samples.reserve(static_cast<size_t>(rep.single_iters));
        for (int i = 0; i < rep.single_iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            single_run.start();
            std::cv_status st = single_run.wait2(std::chrono::milliseconds(50));
            auto t1 = std::chrono::steady_clock::now();
            if (st != std::cv_status::no_timeout) {
                all_wait2_ok = false;
                single_run.abort();
                break;
            }
            single_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        rep.wait2_50ms_ok = all_wait2_ok && !single_samples.empty();
        double dummy_avg = 0.0;
        compute_stats(std::move(single_samples),
                      rep.single_min_us, rep.single_p50_us, rep.single_avg_us, rep.single_p99_us);
        (void)dummy_avg;

        if (!rep.wait2_50ms_ok) {
            rep.status = "FAIL";
            rep.note   = "wait2(50ms) timed out during single-run benchmark";
            return rep;
        }

        // 2. xrt::runlist of 8 back-to-back runs
        rep.runlist_len   = 8;
        rep.runlist_iters = opts.quick ? 5 : 20;
        xrt::runlist rl(hw_ctx);
        std::vector<xrt::run> rl_runs;
        rl_runs.reserve(static_cast<size_t>(rep.runlist_len));
        for (int j = 0; j < rep.runlist_len; ++j) {
            xrt::run r(krnl);
            configure_run(r);
            rl.add(r);
            rl_runs.push_back(std::move(r));
        }

        // Warmup runlist
        rl.execute();
        if (rl.wait(std::chrono::milliseconds(50 * rep.runlist_len)) == std::cv_status::timeout) {
            rep.status = "FAIL";
            rep.note   = "Warmup xrt::runlist(8).wait() timed out";
            return rep;
        }

        std::vector<double> rl_samples;
        rl_samples.reserve(static_cast<size_t>(rep.runlist_iters));
        for (int i = 0; i < rep.runlist_iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            rl.execute();
            std::cv_status st = rl.wait(std::chrono::milliseconds(50 * rep.runlist_len));
            auto t1 = std::chrono::steady_clock::now();
            if (st != std::cv_status::no_timeout) {
                rep.status = "FAIL";
                rep.note   = "xrt::runlist(8).wait() timed out";
                return rep;
            }
            rl_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        double rl_avg = 0.0;
        compute_stats(std::move(rl_samples),
                      rep.runlist_batch_min_us, rep.runlist_batch_p50_us, rl_avg, rep.runlist_batch_p99_us);
        rep.runlist_amort_us = rep.runlist_batch_p50_us / static_cast<double>(rep.runlist_len);
        rep.status = "PASS";
        rep.note   = rep.insts_loaded ? "Measured with --insts" : "Measured with synthetic empty txn header";
    } catch (const std::exception & e) {
        rep.status = "FAIL";
        rep.note   = e.what();
    }
    return rep;
#endif
}

static GBwReport run_g_bw(const ProbeOptions & opts) {
    GBwReport rep;
    if (opts.xclbin_path.empty() || opts.insts_path.empty()) {
        rep.status = "SKIPPED (requires --xclbin and --insts)";
        rep.note   = "Pass --xclbin <path> and --insts <path> (DMA passthrough) to measure ShimDMA GB/s";
        return rep;
    }
#if !defined(GGML_XDNA_HAS_XRT)
    rep.status = "SKIPPED (no XRT)";
    return rep;
#else
    const std::vector<size_t> test_sizes = {
        1ULL * 1024 * 1024,
        16ULL * 1024 * 1024,
        64ULL * 1024 * 1024,
    };

    try {
        xrt::device dev(0);
        xrt::xclbin xclbin(opts.xclbin_path);
        auto uuid = dev.register_xclbin(xclbin);
        xrt::hw_context hw_ctx(dev, uuid);
        std::string kname;
        xrt::kernel krnl = open_primary_kernel(hw_ctx, xclbin, kname);

        bool loaded = false;
        std::vector<uint32_t> inst_words = load_inst_words_or_default(opts.insts_path, loaded);
        const size_t inst_bytes = std::max<size_t>(4096, inst_words.size() * sizeof(uint32_t));
        const int grp_inst = safe_group_id(krnl, 1, 0);
        const int grp_in   = safe_group_id(krnl, 3, 0);
        const int grp_out  = safe_group_id(krnl, 4, 0);
        int grp_c = -1;
        const bool has_arg5 = probe_kernel_has_arg5(krnl, grp_c);

        xrt::bo bo_inst;
        try {
            bo_inst = xrt::bo(dev, inst_bytes, xrt::bo::flags::cacheable, static_cast<xrt::memory_group>(grp_inst));
        } catch (...) {
            bo_inst = xrt::bo(dev, inst_bytes, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(grp_inst));
        }
        uint32_t * inst_map = bo_inst.map<uint32_t *>();
        std::memset(inst_map, 0, inst_bytes);
        std::memcpy(inst_map, inst_words.data(), inst_words.size() * sizeof(uint32_t));
        bo_inst.sync(XCL_BO_SYNC_BO_TO_DEVICE, inst_bytes, 0);

        const uint32_t opcode  = 3;
        const uint32_t n_words = static_cast<uint32_t>(inst_words.size());
        const char * modes[2]  = { "USERPTR_EXT", "HOST_ONLY_SHARE" };

        bool any_ok = false;
        for (const char * mode : modes) {
            for (size_t sz : test_sizes) {
                GBwEntry e;
                e.size_bytes = sz;
                e.bo_kind    = mode;
                e.iterations = opts.quick ? 3 : 10;

                void * ptr_in  = nullptr;
                void * ptr_out = nullptr;
                try {
                    xrt::bo bo_in;
                    xrt::bo bo_out;
                    xrt::bo bo_c;
                    uint8_t * raw_in  = nullptr;
                    uint8_t * raw_out = nullptr;

                    if (std::strcmp(mode, "USERPTR_EXT") == 0) {
                        ptr_in  = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                        ptr_out = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                        if (ptr_in == MAP_FAILED || ptr_out == MAP_FAILED) {
                            throw std::runtime_error("mmap failed for G-BW userptr");
                        }
                        (void)::madvise(ptr_in, sz, MADV_HUGEPAGE);
                        (void)::madvise(ptr_out, sz, MADV_HUGEPAGE);
                        raw_in  = static_cast<uint8_t *>(ptr_in);
                        raw_out = static_cast<uint8_t *>(ptr_out);
                        for (size_t off = 0; off < sz; off += 4096) {
                            raw_in[off]  = static_cast<uint8_t>((off >> 12) ^ 0x5A);
                            raw_out[off] = 0;
                        }
                        bo_in  = make_sliced_ext_bo(dev, ptr_in, sz,
                                                    xrt::ext::bo::access_mode::read | xrt::ext::bo::access_mode::write);
                        bo_out = make_sliced_ext_bo(dev, ptr_out, sz,
                                                    xrt::ext::bo::access_mode::read | xrt::ext::bo::access_mode::write);
                    } else {
                        bo_in  = xrt::bo(dev, sz, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(grp_in));
                        bo_out = xrt::bo(dev, sz, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(grp_out));
                        raw_in  = bo_in.map<uint8_t *>();
                        raw_out = bo_out.map<uint8_t *>();
                        for (size_t off = 0; off < sz; off += 4096) {
                            raw_in[off]  = static_cast<uint8_t>((off >> 12) ^ 0x5A);
                            raw_out[off] = 0;
                        }
                    }

                    if (has_arg5) {
                        bo_c = xrt::bo(dev, sz, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(grp_c));
                        std::memset(bo_c.map<void *>(), 0, sz);
                        bo_c.sync(XCL_BO_SYNC_BO_TO_DEVICE, sz, 0);
                    }

                    xrt::run run(krnl);
                    run.set_arg(0, opcode);
                    run.set_arg(1, bo_inst);
                    run.set_arg(2, n_words);
                    run.set_arg(3, bo_in);
                    run.set_arg(4, bo_out);
                    if (has_arg5) {
                        run.set_arg(5, bo_c);
                    }

                    // Warmup
                    bo_in.sync(XCL_BO_SYNC_BO_TO_DEVICE, sz, 0);
                    run.start();
                    if (run.wait2(std::chrono::milliseconds(500)) == std::cv_status::timeout) {
                        run.abort();
                        throw std::runtime_error("G-BW warmup wait2(500ms) timed out");
                    }
                    bo_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE, sz, 0);

                    bool match = true;
                    for (size_t off = 0; off < sz; off += 4096) {
                        if (raw_out[off] != raw_in[off]) {
                            match = false;
                            break;
                        }
                    }
                    e.data_verified = match;

                    std::vector<double> run_samples;
                    std::vector<double> e2e_samples;
                    run_samples.reserve(static_cast<size_t>(e.iterations));
                    e2e_samples.reserve(static_cast<size_t>(e.iterations));

                    for (int it = 0; it < e.iterations; ++it) {
                        auto te0 = std::chrono::steady_clock::now();
                        bo_in.sync(XCL_BO_SYNC_BO_TO_DEVICE, sz, 0);
                        auto tr0 = std::chrono::steady_clock::now();
                        run.start();
                        std::cv_status st = run.wait2(std::chrono::milliseconds(500));
                        auto tr1 = std::chrono::steady_clock::now();
                        if (st != std::cv_status::no_timeout) {
                            run.abort();
                            throw std::runtime_error("G-BW run.wait2(500ms) timed out");
                        }
                        bo_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE, sz, 0);
                        auto te1 = std::chrono::steady_clock::now();

                        run_samples.push_back(std::chrono::duration<double, std::micro>(tr1 - tr0).count());
                        e2e_samples.push_back(std::chrono::duration<double, std::micro>(te1 - te0).count());
                    }

                    compute_stats(std::move(run_samples), e.min_us, e.p50_us, e.avg_us, e.p99_us);
                    const double e2e_avg_us = std::accumulate(e2e_samples.begin(), e2e_samples.end(), 0.0) /
                                              static_cast<double>(e2e_samples.size());
                    // Effective read + write bytes = 2 * sz
                    e.rw_gb_per_s     = (e.avg_us > 0.0) ? ((2.0 * static_cast<double>(sz)) / (e.avg_us * 1000.0)) : 0.0;
                    e.e2e_rw_gb_per_s = (e2e_avg_us > 0.0) ? ((2.0 * static_cast<double>(sz)) / (e2e_avg_us * 1000.0)) : 0.0;
                    e.ok              = true;
                    any_ok            = true;
                } catch (const std::exception & ex) {
                    e.ok        = false;
                    e.error_msg = ex.what();
                }

                if (ptr_in && ptr_in != MAP_FAILED) {
                    ::munmap(ptr_in, sz);
                }
                if (ptr_out && ptr_out != MAP_FAILED) {
                    ::munmap(ptr_out, sz);
                }
                rep.entries.push_back(std::move(e));
            }
        }
        rep.status = any_ok ? "PASS" : "FAIL";
        rep.note   = any_ok ? ("Kernel '" + kname + "' ShimDMA R+W benchmarked") : "All G-BW trials failed";
    } catch (const std::exception & e) {
        rep.status = "FAIL";
        rep.note   = e.what();
    }
    return rep;
#endif
}

static GCtxReport run_g_ctx(const ProbeOptions & opts) {
    GCtxReport rep;
    if (opts.xclbin_path.empty()) {
        rep.status = "SKIPPED (no xclbin)";
        rep.note   = "Pass --xclbin <path> (and optional --xclbin2 <path2>) for hw_context limits & switch latency";
        return rep;
    }
#if !defined(GGML_XDNA_HAS_XRT)
    rep.status = "SKIPPED (no XRT)";
    return rep;
#else
    try {
        xrt::device dev(0);
        xrt::xclbin xclbin1(opts.xclbin_path);
        auto uuid1 = dev.register_xclbin(xclbin1);

        {
            std::vector<xrt::hw_context> ctxs;
            for (int i = 0; i < 16; ++i) {
                try {
                    ctxs.emplace_back(dev, uuid1);
                    rep.max_contexts = static_cast<int>(ctxs.size());
                } catch (const std::exception & e) {
                    rep.note = std::string("Stopped at ") + std::to_string(ctxs.size()) +
                               " contexts: " + e.what();
                    break;
                }
            }
        }
        rep.status = (rep.max_contexts > 0) ? "PASS" : "FAIL";

        // Optional Q4_K <-> Q6_K proxy switch latency between --xclbin and --xclbin2
        if (!opts.xclbin2_path.empty()) {
            xrt::xclbin xclbin2(opts.xclbin2_path);
            auto uuid2 = dev.register_xclbin(xclbin2);

            rep.switch_iters = opts.quick ? 5 : 20;
            bool loaded = false;
            // Always use a minimal empty transaction header for G-CTX context-switch probing
            // because --insts belongs to --xclbin and may issue large DMA transfers incompatible
            // with --xclbin2 or dummy scratch BOs.
            std::vector<uint32_t> inst_words = load_inst_words_or_default("", loaded);

            std::vector<double> switch_samples;
            switch_samples.reserve(static_cast<size_t>(rep.switch_iters));

            try {
                // Attempt simultaneous hw_contexts (preferred fast switch via run alternation)
                xrt::hw_context ctx1(dev, uuid1);
                xrt::hw_context ctx2(dev, uuid2);
                std::string kname1, kname2;
                xrt::kernel k1 = open_primary_kernel(ctx1, xclbin1, kname1);
                xrt::kernel k2 = open_primary_kernel(ctx2, xclbin2, kname2);
                rep.simultaneous_hw_ctx = true;

                auto make_dummy_run = [&](const xrt::kernel & krnl) -> std::tuple<xrt::run, xrt::bo, xrt::bo, xrt::bo, xrt::bo> {
                    const size_t ib = std::max<size_t>(4096, inst_words.size() * sizeof(uint32_t));
                    xrt::bo bi(dev, ib, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(safe_group_id(krnl, 1, 0)));
                    std::memcpy(bi.map<void *>(), inst_words.data(), inst_words.size() * sizeof(uint32_t));
                    bi.sync(XCL_BO_SYNC_BO_TO_DEVICE, ib, 0);

                    constexpr size_t kScratchBytes = 256 * 1024;
                    xrt::bo b1(dev, kScratchBytes, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(safe_group_id(krnl, 3, 0)));
                    xrt::bo b2(dev, kScratchBytes, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(safe_group_id(krnl, 4, 0)));
                    int g5 = -1;
                    bool has5 = probe_kernel_has_arg5(krnl, g5);
                    xrt::bo b3;
                    xrt::run r(krnl);
                    r.set_arg(0, uint32_t{3});
                    r.set_arg(1, bi);
                    r.set_arg(2, static_cast<uint32_t>(inst_words.size()));
                    r.set_arg(3, b1);
                    r.set_arg(4, b2);
                    if (has5) {
                        b3 = xrt::bo(dev, kScratchBytes, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(g5));
                        r.set_arg(5, b3);
                    }
                    return { std::move(r), std::move(bi), std::move(b1), std::move(b2), std::move(b3) };
                };

                try {
                    auto bundle1 = make_dummy_run(k1);
                    auto bundle2 = make_dummy_run(k2);
                    auto & r1 = std::get<0>(bundle1);
                    auto & r2 = std::get<0>(bundle2);

                    // Warmup alternating execution
                    r1.start();
                    if (r1.wait2(std::chrono::milliseconds(50)) == std::cv_status::timeout) {
                        r1.abort();
                        throw std::runtime_error("ctx1 warmup timed out");
                    }
                    r2.start();
                    if (r2.wait2(std::chrono::milliseconds(50)) == std::cv_status::timeout) {
                        r2.abort();
                        throw std::runtime_error("ctx2 warmup timed out");
                    }

                    for (int i = 0; i < rep.switch_iters; ++i) {
                        auto t0 = std::chrono::steady_clock::now();
                        r1.start();
                        if (r1.wait2(std::chrono::milliseconds(50)) != std::cv_status::no_timeout) {
                            r1.abort();
                            throw std::runtime_error("ctx1 wait2 timed out");
                        }
                        r2.start();
                        if (r2.wait2(std::chrono::milliseconds(50)) != std::cv_status::no_timeout) {
                            r2.abort();
                            throw std::runtime_error("ctx2 wait2 timed out");
                        }
                        auto t1 = std::chrono::steady_clock::now();
                        // 2 switches (1->2 and 2->1)
                        switch_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / 2.0);
                    }
                    rep.switch_mode   = "run_alternation";
                    rep.switch_tested = true;
                } catch (...) {
                    // Fallback: measure kernel lookup / context activation switch if runs cannot execute
                    for (int i = 0; i < rep.switch_iters; ++i) {
                        auto t0 = std::chrono::steady_clock::now();
                        std::string n1, n2;
                        xrt::kernel ka = open_primary_kernel(ctx1, xclbin1, n1);
                        xrt::kernel kb = open_primary_kernel(ctx2, xclbin2, n2);
                        (void)ka;
                        (void)kb;
                        auto t1 = std::chrono::steady_clock::now();
                        switch_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / 2.0);
                    }
                    rep.switch_mode   = "kernel_switch_proxy";
                    rep.switch_tested = true;
                }
            } catch (...) {
                // Partition conflict: measure destroy + recreate hw_context switch latency
                rep.simultaneous_hw_ctx = false;
                for (int i = 0; i < rep.switch_iters; ++i) {
                    auto t0 = std::chrono::steady_clock::now();
                    {
                        xrt::hw_context c1(dev, uuid1);
                        std::string n1;
                        xrt::kernel k1 = open_primary_kernel(c1, xclbin1, n1);
                        (void)k1;
                    }
                    {
                        xrt::hw_context c2(dev, uuid2);
                        std::string n2;
                        xrt::kernel k2 = open_primary_kernel(c2, xclbin2, n2);
                        (void)k2;
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    switch_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / 2.0);
                }
                rep.switch_mode   = "hw_ctx_recreate";
                rep.switch_tested = true;
            }

            compute_stats(std::move(switch_samples),
                          rep.switch_min_us, rep.switch_p50_us, rep.switch_avg_us, rep.switch_p99_us);
        }
    } catch (const std::exception & e) {
        rep.status = "FAIL";
        rep.note   = e.what();
    }
    return rep;
#endif
}

static void print_json(
    const GClkReport &            gclk,
    const GMemReport &            gmem,
    const std::vector<GBoEntry> & gbo,
    const std::vector<GSyncEntry> & gsync,
    const GLatReport &            glat,
    const GBwReport &             gbw,
    const GCtxReport &            gctx) {
    std::cout << "{\n";
    std::cout << "  \"g_clk\": {\n"
              << "    \"ioctl_ok\": " << (gclk.ioctl_ok ? "true" : "false") << ",\n"
              << "    \"xrt_ok\": " << (gclk.xrt_ok ? "true" : "false") << ",\n"
              << "    \"cols\": " << gclk.cols << ",\n"
              << "    \"rows\": " << gclk.rows << ",\n"
              << "    \"col_size\": " << gclk.col_size << ",\n"
              << "    \"aie_version\": \"" << gclk.aie_ver_major << "." << gclk.aie_ver_minor << "\",\n"
              << "    \"core_rows\": " << gclk.core_rows << ",\n"
              << "    \"core_row_start\": " << gclk.core_row_start << ",\n"
              << "    \"mem_rows\": " << gclk.mem_rows << ",\n"
              << "    \"mem_row_start\": " << gclk.mem_row_start << ",\n"
              << "    \"shim_rows\": " << gclk.shim_rows << ",\n"
              << "    \"shim_row_start\": " << gclk.shim_row_start << ",\n"
              << "    \"fw_version\": \"" << gclk.fw_major << "." << gclk.fw_minor << "."
                                         << gclk.fw_patch << "." << gclk.fw_build << "\",\n"
              << "    \"mp_npu_clock_name\": \"" << json_escape(gclk.mp_npu_clk_name) << "\",\n"
              << "    \"mp_npu_clock_mhz\": " << gclk.mp_npu_clk_mhz << ",\n"
              << "    \"h_clock_name\": \"" << json_escape(gclk.h_clk_name) << "\",\n"
              << "    \"h_clock_mhz\": " << gclk.h_clk_mhz << ",\n"
              << "    \"power_mode\": " << gclk.power_mode << ",\n"
              << "    \"npu_clk_max\": " << gclk.npu_clk_max << ",\n"
              << "    \"npu_tops_max\": " << gclk.npu_tops_max << ",\n"
              << "    \"npu_task_max\": " << gclk.npu_task_max << ",\n"
              << "    \"xrt_name\": \"" << json_escape(gclk.xrt_name) << "\",\n"
              << "    \"xrt_bdf\": \"" << json_escape(gclk.xrt_bdf) << "\",\n"
              << "    \"xrt_platform\": \"" << json_escape(gclk.xrt_platform) << "\",\n"
              << "    \"xrt_max_clock_mhz\": " << gclk.xrt_max_clk_mhz << ",\n"
              << "    \"error\": \"" << json_escape(gclk.error_msg) << "\"\n"
              << "  },\n";

    std::cout << "  \"g_mem\": {\n"
              << "    \"tested\": " << (gmem.tested ? "true" : "false") << ",\n"
              << "    \"independent\": " << (gmem.independent ? "true" : "false") << ",\n"
              << "    \"sysfs_path\": \"" << json_escape(gmem.sysfs_path) << "\",\n"
              << "    \"alloc_bytes\": " << gmem.alloc_bytes << ",\n"
              << "    \"bo_kind\": \"" << json_escape(gmem.bo_kind) << "\",\n"
              << "    \"gtt_before_bytes\": " << gmem.gtt_before_bytes << ",\n"
              << "    \"gtt_during_bytes\": " << gmem.gtt_during_bytes << ",\n"
              << "    \"gtt_after_bytes\": " << gmem.gtt_after_bytes << ",\n"
              << "    \"gtt_delta_bytes\": " << gmem.gtt_delta_bytes << ",\n"
              << "    \"mem_avail_before_bytes\": " << gmem.mem_avail_before_bytes << ",\n"
              << "    \"mem_avail_during_bytes\": " << gmem.mem_avail_during_bytes << ",\n"
              << "    \"mem_avail_after_bytes\": " << gmem.mem_avail_after_bytes << ",\n"
              << "    \"mem_avail_delta_bytes\": " << gmem.mem_avail_delta_bytes << ",\n"
              << "    \"unevictable_before_bytes\": " << gmem.unevictable_before_bytes << ",\n"
              << "    \"unevictable_during_bytes\": " << gmem.unevictable_during_bytes << ",\n"
              << "    \"unevictable_after_bytes\": " << gmem.unevictable_after_bytes << ",\n"
              << "    \"unevictable_delta_bytes\": " << gmem.unevictable_delta_bytes << ",\n"
              << "    \"mlocked_before_bytes\": " << gmem.mlocked_before_bytes << ",\n"
              << "    \"mlocked_during_bytes\": " << gmem.mlocked_during_bytes << ",\n"
              << "    \"mlocked_after_bytes\": " << gmem.mlocked_after_bytes << ",\n"
              << "    \"mlocked_delta_bytes\": " << gmem.mlocked_delta_bytes << ",\n"
              << "    \"note\": \"" << json_escape(gmem.note) << "\"\n"
              << "  },\n";

    std::cout << "  \"g_bo\": [\n";
    for (size_t i = 0; i < gbo.size(); ++i) {
        const auto & b = gbo[i];
        std::cout << "    {\n"
                  << "      \"size_bytes\": " << b.size_bytes << ",\n"
                  << "      \"ext_bo_ok\": " << (b.ext_bo_ok ? "true" : "false") << ",\n"
                  << "      \"host_only_ok\": " << (b.host_only_ok ? "true" : "false") << ",\n"
                  << "      \"data_verified\": " << (b.data_verified ? "true" : "false") << ",\n"
                  << "      \"bo_dev_addr\": " << b.bo_dev_addr << ",\n"
                  << "      \"thp_kb\": " << b.thp_kb << ",\n"
                  << "      \"import_ms\": " << std::fixed << std::setprecision(3) << b.import_ms << ",\n"
                  << "      \"access_used\": \"" << json_escape(b.access_used) << "\",\n"
                  << "      \"error\": \"" << json_escape(b.error_msg) << "\"\n"
                  << "    }" << (i + 1 < gbo.size() ? "," : "") << "\n";
    }
    std::cout << "  ],\n";

    std::cout << "  \"g_sync\": [\n";
    for (size_t i = 0; i < gsync.size(); ++i) {
        const auto & s = gsync[i];
        std::cout << "    {\n"
                  << "      \"size_bytes\": " << s.size_bytes << ",\n"
                  << "      \"direction\": \"" << json_escape(s.direction) << "\",\n"
                  << "      \"iterations\": " << s.iterations << ",\n"
                  << "      \"ok\": " << (s.ok ? "true" : "false") << ",\n"
                  << "      \"min_us\": " << std::fixed << std::setprecision(2) << s.min_us << ",\n"
                  << "      \"p50_us\": " << s.p50_us << ",\n"
                  << "      \"avg_us\": " << s.avg_us << ",\n"
                  << "      \"p99_us\": " << s.p99_us << ",\n"
                  << "      \"gb_per_s\": " << std::setprecision(3) << s.gb_per_s << ",\n"
                  << "      \"error\": \"" << json_escape(s.error_msg) << "\"\n"
                  << "    }" << (i + 1 < gsync.size() ? "," : "") << "\n";
    }
    std::cout << "  ],\n";

    std::cout << "  \"g_lat\": {\n"
              << "    \"status\": \"" << json_escape(glat.status) << "\",\n"
              << "    \"insts_loaded\": " << (glat.insts_loaded ? "true" : "false") << ",\n"
              << "    \"kernel_name\": \"" << json_escape(glat.kernel_name) << "\",\n"
              << "    \"single_iters\": " << glat.single_iters << ",\n"
              << "    \"single_min_us\": " << std::fixed << std::setprecision(2) << glat.single_min_us << ",\n"
              << "    \"single_p50_us\": " << glat.single_p50_us << ",\n"
              << "    \"single_avg_us\": " << glat.single_avg_us << ",\n"
              << "    \"single_p99_us\": " << glat.single_p99_us << ",\n"
              << "    \"wait2_50ms_ok\": " << (glat.wait2_50ms_ok ? "true" : "false") << ",\n"
              << "    \"runlist_len\": " << glat.runlist_len << ",\n"
              << "    \"runlist_iters\": " << glat.runlist_iters << ",\n"
              << "    \"runlist_batch_min_us\": " << glat.runlist_batch_min_us << ",\n"
              << "    \"runlist_batch_p50_us\": " << glat.runlist_batch_p50_us << ",\n"
              << "    \"runlist_batch_p99_us\": " << glat.runlist_batch_p99_us << ",\n"
              << "    \"runlist_amort_us\": " << glat.runlist_amort_us << ",\n"
              << "    \"note\": \"" << json_escape(glat.note) << "\"\n"
              << "  },\n";

    std::cout << "  \"g_bw\": {\n"
              << "    \"status\": \"" << json_escape(gbw.status) << "\",\n"
              << "    \"note\": \"" << json_escape(gbw.note) << "\",\n"
              << "    \"entries\": [\n";
    for (size_t i = 0; i < gbw.entries.size(); ++i) {
        const auto & b = gbw.entries[i];
        std::cout << "      {\n"
                  << "        \"size_bytes\": " << b.size_bytes << ",\n"
                  << "        \"bo_kind\": \"" << json_escape(b.bo_kind) << "\",\n"
                  << "        \"iterations\": " << b.iterations << ",\n"
                  << "        \"ok\": " << (b.ok ? "true" : "false") << ",\n"
                  << "        \"data_verified\": " << (b.data_verified ? "true" : "false") << ",\n"
                  << "        \"min_us\": " << std::fixed << std::setprecision(2) << b.min_us << ",\n"
                  << "        \"p50_us\": " << b.p50_us << ",\n"
                  << "        \"avg_us\": " << b.avg_us << ",\n"
                  << "        \"p99_us\": " << b.p99_us << ",\n"
                  << "        \"rw_gb_per_s\": " << std::setprecision(3) << b.rw_gb_per_s << ",\n"
                  << "        \"e2e_rw_gb_per_s\": " << b.e2e_rw_gb_per_s << ",\n"
                  << "        \"error\": \"" << json_escape(b.error_msg) << "\"\n"
                  << "      }" << (i + 1 < gbw.entries.size() ? "," : "") << "\n";
    }
    std::cout << "    ]\n"
              << "  },\n";

    std::cout << "  \"g_ctx\": {\n"
              << "    \"status\": \"" << json_escape(gctx.status) << "\",\n"
              << "    \"max_contexts\": " << gctx.max_contexts << ",\n"
              << "    \"switch_tested\": " << (gctx.switch_tested ? "true" : "false") << ",\n"
              << "    \"simultaneous_hw_ctx\": " << (gctx.simultaneous_hw_ctx ? "true" : "false") << ",\n"
              << "    \"switch_mode\": \"" << json_escape(gctx.switch_mode) << "\",\n"
              << "    \"switch_iters\": " << gctx.switch_iters << ",\n"
              << "    \"switch_min_us\": " << std::fixed << std::setprecision(2) << gctx.switch_min_us << ",\n"
              << "    \"switch_p50_us\": " << gctx.switch_p50_us << ",\n"
              << "    \"switch_avg_us\": " << gctx.switch_avg_us << ",\n"
              << "    \"switch_p99_us\": " << gctx.switch_p99_us << ",\n"
              << "    \"note\": \"" << json_escape(gctx.note) << "\"\n"
              << "  }\n";
    std::cout << "}\n";
}

static void print_human(
    const GClkReport &              gclk,
    const GMemReport &              gmem,
    const std::vector<GBoEntry> &   gbo,
    const std::vector<GSyncEntry> & gsync,
    const GLatReport &              glat,
    const GBwReport &               gbw,
    const GCtxReport &              gctx) {
    std::printf("=== xdna-probe (M0 / Gate K0 Hardware Truth) ===\n");
    std::printf("[G-CLK] ioctl=%s xrt=%s\n",
                gclk.ioctl_ok ? "OK" : "FAIL",
                gclk.xrt_ok ? "OK" : "FAIL");
    if (gclk.ioctl_ok) {
        std::printf("  AIE v%u.%u  Array: %ux%u (core=%u@row%u, mem=%u@row%u, shim=%u@row%u) col_size=%u\n",
                    gclk.aie_ver_major, gclk.aie_ver_minor,
                    gclk.cols, gclk.rows,
                    gclk.core_rows, gclk.core_row_start,
                    gclk.mem_rows, gclk.mem_row_start,
                    gclk.shim_rows, gclk.shim_row_start,
                    gclk.col_size);
        std::printf("  FW: %u.%u.%u.%u  MP-NPU(%s)=%u MHz  H-Clk(%s)=%u MHz  power_mode=%d\n",
                    gclk.fw_major, gclk.fw_minor, gclk.fw_patch, gclk.fw_build,
                    gclk.mp_npu_clk_name.c_str(), gclk.mp_npu_clk_mhz,
                    gclk.h_clk_name.c_str(), gclk.h_clk_mhz,
                    gclk.power_mode);
        std::printf("  ResourceInfo: npu_clk_max=%" PRIu64 " npu_tops_max=%" PRIu64 " npu_task_max=%" PRIu64 "\n",
                    gclk.npu_clk_max, gclk.npu_tops_max, gclk.npu_task_max);
    }
    if (gclk.xrt_ok) {
        std::printf("  XRT: name='%s' bdf='%s' platform='%s' max_clk=%" PRIu64 " MHz\n",
                    gclk.xrt_name.c_str(), gclk.xrt_bdf.c_str(),
                    gclk.xrt_platform.c_str(), gclk.xrt_max_clk_mhz);
    }
    if (!gclk.error_msg.empty()) {
        std::printf("  Errors: %s\n", gclk.error_msg.c_str());
    }

    std::printf("\n[G-MEM] TTM/GTT Independence & Unified-RAM Pinning (%s)\n", gmem.sysfs_path.c_str());
    if (gmem.tested) {
        std::printf("  Alloc=%zu MiB (%s)  GTT before=%" PRIu64 " during=%" PRIu64 " after=%" PRIu64 " delta=%+" PRId64 " bytes -> %s\n",
                    gmem.alloc_bytes / (1024 * 1024), gmem.bo_kind.c_str(),
                    gmem.gtt_before_bytes, gmem.gtt_during_bytes, gmem.gtt_after_bytes,
                    gmem.gtt_delta_bytes, gmem.note.c_str());
        std::printf("  /proc/meminfo deltas (during vs before, MiB): MemAvailable=%+.1f  Unevictable=%+.1f  Mlocked=%+.1f\n",
                    static_cast<double>(gmem.mem_avail_delta_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(gmem.unevictable_delta_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(gmem.mlocked_delta_bytes) / (1024.0 * 1024.0));
    } else {
        std::printf("  %s\n", gmem.note.c_str());
    }

    std::printf("\n[G-BO] THP Userptr Import (xrt::ext::bo -> xrt::bo)\n");
    for (const auto & b : gbo) {
        std::printf("  %4zu MiB: ext_bo=%s (%s) verified=%s thp=%zu KiB import=%.3f ms addr=0x%" PRIx64 "%s\n",
                    b.size_bytes / (1024 * 1024),
                    b.ext_bo_ok ? "OK" : "FAIL",
                    b.access_used.empty() ? "-" : b.access_used.c_str(),
                    b.data_verified ? "YES" : "NO",
                    b.thp_kb,
                    b.import_ms,
                    b.bo_dev_addr,
                    b.error_msg.empty() ? "" : (std::string(" err=") + b.error_msg).c_str());
        if (b.size_bytes == 4ULL * 1024 * 1024) {
            std::printf("    host_only fallback check: %s\n", b.host_only_ok ? "OK" : "FAIL");
        }
    }

    std::printf("\n[G-SYNC] DMA / Cache-Sync Latency & Bandwidth\n");
    for (const auto & s : gsync) {
        if (s.ok) {
            std::printf("  %8zu B  %-11s  iters=%2d  min=%8.2f us  p50=%8.2f us  avg=%8.2f us  p99=%8.2f us  bw=%.3f GB/s\n",
                        s.size_bytes, s.direction.c_str(), s.iterations,
                        s.min_us, s.p50_us, s.avg_us, s.p99_us, s.gb_per_s);
        } else {
            std::printf("  %8zu B  %-11s  FAIL: %s\n",
                        s.size_bytes, s.direction.c_str(), s.error_msg.c_str());
        }
    }

    std::printf("\n[G-LAT] Submission Latency & wait2(50ms): %s\n", glat.status.c_str());
    if (glat.status == "PASS") {
        std::printf("  kernel='%s'  wait2(50ms)=%s\n",
                    glat.kernel_name.c_str(), glat.wait2_50ms_ok ? "OK" : "TIMEOUT");
        std::printf("  single xrt::run (iters=%d): min=%.2f us  p50=%.2f us  avg=%.2f us  p99=%.2f us\n",
                    glat.single_iters, glat.single_min_us, glat.single_p50_us, glat.single_avg_us, glat.single_p99_us);
        std::printf("  xrt::runlist(%d) (iters=%d): batch min=%.2f us  p50=%.2f us  p99=%.2f us  amortized=%.2f us/run\n",
                    glat.runlist_len, glat.runlist_iters,
                    glat.runlist_batch_min_us, glat.runlist_batch_p50_us, glat.runlist_batch_p99_us,
                    glat.runlist_amort_us);
    } else if (!glat.note.empty()) {
        std::printf("  %s\n", glat.note.c_str());
    }

    std::printf("\n[G-BW] ShimDMA Effective Read+Write Bandwidth: %s\n", gbw.status.c_str());
    for (const auto & e : gbw.entries) {
        if (e.ok) {
            std::printf("  %4zu MiB %-15s iters=%2d min=%8.2f us p50=%8.2f us p99=%8.2f us rw=%.3f GB/s e2e=%.3f GB/s verified=%s\n",
                        e.size_bytes / (1024 * 1024), e.bo_kind.c_str(), e.iterations,
                        e.min_us, e.p50_us, e.p99_us, e.rw_gb_per_s, e.e2e_rw_gb_per_s,
                        e.data_verified ? "YES" : "NO");
        } else {
            std::printf("  %4zu MiB %-15s FAIL: %s\n",
                        e.size_bytes / (1024 * 1024), e.bo_kind.c_str(), e.error_msg.c_str());
        }
    }
    if (gbw.entries.empty() && !gbw.note.empty()) {
        std::printf("  %s\n", gbw.note.c_str());
    }

    std::printf("\n[G-CTX] HW Context Limit & Switch Latency: %s", gctx.status.c_str());
    if (gctx.max_contexts > 0) {
        std::printf(" (max=%d)", gctx.max_contexts);
    }
    if (!gctx.note.empty()) {
        std::printf(" - %s", gctx.note.c_str());
    }
    std::printf("\n");
    if (gctx.switch_tested) {
        std::printf("  xclbin1<->xclbin2 switch (%s, simultaneous=%s, iters=%d): min=%.2f us  p50=%.2f us  avg=%.2f us  p99=%.2f us (%.3f ms)\n",
                    gctx.switch_mode.c_str(),
                    gctx.simultaneous_hw_ctx ? "yes" : "no",
                    gctx.switch_iters,
                    gctx.switch_min_us, gctx.switch_p50_us, gctx.switch_avg_us, gctx.switch_p99_us,
                    gctx.switch_p50_us / 1000.0);
    }
}

static void print_usage(const char * argv0) {
    std::printf(
        "Usage: %s [--json] [--quick] [--max-mb <N>] [--mem-stress-mb <MB>] "
        "[--xclbin <path>] [--xclbin2 <path2>] [--insts <path>]\n",
        argv0);
}

} // namespace

int main(int argc, char ** argv) {
    ProbeOptions opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--json") {
            opts.json = true;
        } else if (arg == "--quick") {
            opts.quick  = true;
            opts.max_mb = 64;
            if (!opts.mem_stress_explicit) {
                opts.mem_stress_mb = 64;
            }
        } else if (arg == "--max-mb" && i + 1 < argc) {
            opts.max_mb = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
            if (opts.max_mb == 0) {
                opts.max_mb = 64;
            }
        } else if (arg == "--mem-stress-mb" && i + 1 < argc) {
            opts.mem_stress_mb = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
            if (opts.mem_stress_mb == 0) {
                opts.mem_stress_mb = 64;
            }
            opts.mem_stress_explicit = true;
        } else if (arg == "--xclbin" && i + 1 < argc) {
            opts.xclbin_path = argv[++i];
        } else if (arg == "--xclbin2" && i + 1 < argc) {
            opts.xclbin2_path = argv[++i];
        } else if (arg == "--insts" && i + 1 < argc) {
            opts.insts_path = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    const GClkReport              gclk  = run_g_clk(opts);
    const GMemReport              gmem  = run_g_mem(opts);
    const std::vector<GBoEntry>   gbo   = run_g_bo(opts);
    const std::vector<GSyncEntry> gsync = run_g_sync(opts);
    const GLatReport              glat  = run_g_lat(opts);
    const GBwReport               gbw   = run_g_bw(opts);
    const GCtxReport              gctx  = run_g_ctx(opts);

    if (opts.json) {
        print_json(gclk, gmem, gbo, gsync, glat, gbw, gctx);
    } else {
        print_human(gclk, gmem, gbo, gsync, glat, gbw, gctx);
    }

    if (!gclk.ioctl_ok && !gclk.xrt_ok) {
        return 1;
    }
    return 0;
}
