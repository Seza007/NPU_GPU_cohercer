#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

/*
 * K-V1 probe: Vulkan zero-copy host pointer import (VK_EXT_external_memory_host)
 * on ext4 file-backed MAP_SHARED PROT_READ vs anonymous MAP_PRIVATE vs normal
 * device-local/host-visible Vulkan buffer.
 *
 * Compute shader GLSL source (compiled with glslangValidator -V -O):
 *
 *   #version 450
 *   layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
 *   layout(std430, binding = 0) readonly buffer InBuf { uvec4 data[]; } in_buf;
 *   layout(std430, binding = 1) writeonly buffer OutBuf { uint partial_sums[]; } out_buf;
 *   layout(push_constant) uniform Push { uint num_vec4; } pc;
 *   shared uint sdata[256];
 *   void main() {
 *       uint gid = gl_GlobalInvocationID.x;
 *       uint stride = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
 *       uvec4 acc = uvec4(0u);
 *       for (uint i = gid; i < pc.num_vec4; i += stride) {
 *           acc += in_buf.data[i];
 *       }
 *       sdata[gl_LocalInvocationIndex] = acc.x + acc.y + acc.z + acc.w;
 *       barrier();
 *       for (uint s = 128u; s > 0u; s >>= 1u) {
 *           if (gl_LocalInvocationIndex < s) {
 *               sdata[gl_LocalInvocationIndex] += sdata[gl_LocalInvocationIndex + s];
 *           }
 *           barrier();
 *       }
 *       if (gl_LocalInvocationIndex == 0u) {
 *           out_buf.partial_sums[gl_WorkGroupID.x] = sdata[0];
 *       }
 *   }
 */
static const uint32_t k_read_reduce_spv[] = {
    0x07230203u, 0x00010000u, 0x0008000bu, 0x00000082u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0009000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00000011u, 0x0000004bu,
    0x00000073u, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000100u, 0x00000001u, 0x00000001u, 0x00030003u,
    0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00080005u, 0x0000000bu,
    0x475f6c67u, 0x61626f6cu, 0x766e496cu, 0x7461636fu, 0x496e6f69u, 0x00000044u, 0x00070005u, 0x00000011u,
    0x4e5f6c67u, 0x6f576d75u, 0x72476b72u, 0x7370756fu, 0x00000000u, 0x00040005u, 0x00000022u, 0x68737550u,
    0x00000000u, 0x00060006u, 0x00000022u, 0x00000000u, 0x5f6d756eu, 0x34636576u, 0x00000000u, 0x00030005u,
    0x00000024u, 0x00006370u, 0x00040005u, 0x0000002du, 0x75426e49u, 0x00000066u, 0x00050006u, 0x0000002du,
    0x00000000u, 0x61746164u, 0x00000000u, 0x00040005u, 0x0000002fu, 0x625f6e69u, 0x00006675u, 0x00040005u,
    0x0000004au, 0x74616473u, 0x00000061u, 0x00080005u, 0x0000004bu, 0x4c5f6c67u, 0x6c61636fu, 0x6f766e49u,
    0x69746163u, 0x6e496e6fu, 0x00786564u, 0x00040005u, 0x00000070u, 0x4274754fu, 0x00006675u, 0x00070006u,
    0x00000070u, 0x00000000u, 0x74726170u, 0x5f6c6169u, 0x736d7573u, 0x00000000u, 0x00040005u, 0x00000072u,
    0x5f74756fu, 0x00667562u, 0x00060005u, 0x00000073u, 0x575f6c67u, 0x476b726fu, 0x70756f72u, 0x00004449u,
    0x00040047u, 0x0000000bu, 0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000011u, 0x0000000bu, 0x00000018u,
    0x00030047u, 0x00000022u, 0x00000002u, 0x00050048u, 0x00000022u, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00040047u, 0x0000002cu, 0x00000006u, 0x00000010u, 0x00030047u, 0x0000002du, 0x00000003u, 0x00040048u,
    0x0000002du, 0x00000000u, 0x00000018u, 0x00050048u, 0x0000002du, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00030047u, 0x0000002fu, 0x00000018u, 0x00040047u, 0x0000002fu, 0x00000021u, 0x00000000u, 0x00040047u,
    0x0000002fu, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000004bu, 0x0000000bu, 0x0000001du, 0x00040047u,
    0x0000006fu, 0x00000006u, 0x00000004u, 0x00030047u, 0x00000070u, 0x00000003u, 0x00040048u, 0x00000070u,
    0x00000000u, 0x00000019u, 0x00050048u, 0x00000070u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u,
    0x00000072u, 0x00000019u, 0x00040047u, 0x00000072u, 0x00000021u, 0x00000001u, 0x00040047u, 0x00000072u,
    0x00000022u, 0x00000000u, 0x00040047u, 0x00000073u, 0x0000000bu, 0x0000001au, 0x00040047u, 0x0000007au,
    0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u,
    0x00000006u, 0x00000020u, 0x00000000u, 0x00040017u, 0x00000009u, 0x00000006u, 0x00000003u, 0x00040020u,
    0x0000000au, 0x00000001u, 0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u, 0x0004002bu,
    0x00000006u, 0x0000000cu, 0x00000000u, 0x00040020u, 0x0000000du, 0x00000001u, 0x00000006u, 0x0004003bu,
    0x0000000au, 0x00000011u, 0x00000001u, 0x0004002bu, 0x00000006u, 0x00000014u, 0x00000100u, 0x00040017u,
    0x00000016u, 0x00000006u, 0x00000004u, 0x0007002cu, 0x00000016u, 0x00000019u, 0x0000000cu, 0x0000000cu,
    0x0000000cu, 0x0000000cu, 0x0003001eu, 0x00000022u, 0x00000006u, 0x00040020u, 0x00000023u, 0x00000009u,
    0x00000022u, 0x0004003bu, 0x00000023u, 0x00000024u, 0x00000009u, 0x00040015u, 0x00000025u, 0x00000020u,
    0x00000001u, 0x0004002bu, 0x00000025u, 0x00000026u, 0x00000000u, 0x00040020u, 0x00000027u, 0x00000009u,
    0x00000006u, 0x00020014u, 0x0000002au, 0x0003001du, 0x0000002cu, 0x00000016u, 0x0003001eu, 0x0000002du,
    0x0000002cu, 0x00040020u, 0x0000002eu, 0x00000002u, 0x0000002du, 0x0004003bu, 0x0000002eu, 0x0000002fu,
    0x00000002u, 0x00040020u, 0x00000031u, 0x00000002u, 0x00000016u, 0x0004002bu, 0x00000006u, 0x0000003cu,
    0x00000001u, 0x0004002bu, 0x00000006u, 0x00000040u, 0x00000002u, 0x0004001cu, 0x00000048u, 0x00000006u,
    0x00000014u, 0x00040020u, 0x00000049u, 0x00000004u, 0x00000048u, 0x0004003bu, 0x00000049u, 0x0000004au,
    0x00000004u, 0x0004003bu, 0x0000000du, 0x0000004bu, 0x00000001u, 0x00040020u, 0x0000004eu, 0x00000004u,
    0x00000006u, 0x0004002bu, 0x00000006u, 0x00000050u, 0x00000108u, 0x0004002bu, 0x00000006u, 0x00000052u,
    0x00000080u, 0x0003001du, 0x0000006fu, 0x00000006u, 0x0003001eu, 0x00000070u, 0x0000006fu, 0x00040020u,
    0x00000071u, 0x00000002u, 0x00000070u, 0x0004003bu, 0x00000071u, 0x00000072u, 0x00000002u, 0x0004003bu,
    0x0000000au, 0x00000073u, 0x00000001u, 0x00040020u, 0x00000078u, 0x00000002u, 0x00000006u, 0x0006002cu,
    0x00000009u, 0x0000007au, 0x00000014u, 0x0000003cu, 0x0000003cu, 0x00050036u, 0x00000002u, 0x00000004u,
    0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x0000000du, 0x0000000eu, 0x0000000bu,
    0x0000000cu, 0x0004003du, 0x00000006u, 0x0000000fu, 0x0000000eu, 0x00050041u, 0x0000000du, 0x00000012u,
    0x00000011u, 0x0000000cu, 0x0004003du, 0x00000006u, 0x00000013u, 0x00000012u, 0x00050084u, 0x00000006u,
    0x00000015u, 0x00000013u, 0x00000014u, 0x000200f9u, 0x0000001cu, 0x000200f8u, 0x0000001cu, 0x000700f5u,
    0x00000016u, 0x00000080u, 0x00000019u, 0x00000005u, 0x00000035u, 0x0000001du, 0x000700f5u, 0x00000006u,
    0x0000007fu, 0x0000000fu, 0x00000005u, 0x00000038u, 0x0000001du, 0x00050041u, 0x00000027u, 0x00000028u,
    0x00000024u, 0x00000026u, 0x0004003du, 0x00000006u, 0x00000029u, 0x00000028u, 0x000500b0u, 0x0000002au,
    0x0000002bu, 0x0000007fu, 0x00000029u, 0x000400f6u, 0x0000001eu, 0x0000001du, 0x00000000u, 0x000400fau,
    0x0000002bu, 0x0000001du, 0x0000001eu, 0x000200f8u, 0x0000001du, 0x00060041u, 0x00000031u, 0x00000032u,
    0x0000002fu, 0x00000026u, 0x0000007fu, 0x0004003du, 0x00000016u, 0x00000033u, 0x00000032u, 0x00050080u,
    0x00000016u, 0x00000035u, 0x00000080u, 0x00000033u, 0x00050080u, 0x00000006u, 0x00000038u, 0x0000007fu,
    0x00000015u, 0x000200f9u, 0x0000001cu, 0x000200f8u, 0x0000001eu, 0x00050051u, 0x00000006u, 0x0000003bu,
    0x00000080u, 0x00000000u, 0x00050051u, 0x00000006u, 0x0000003eu, 0x00000080u, 0x00000001u, 0x00050080u,
    0x00000006u, 0x0000003fu, 0x0000003bu, 0x0000003eu, 0x00050051u, 0x00000006u, 0x00000042u, 0x00000080u,
    0x00000002u, 0x00050080u, 0x00000006u, 0x00000043u, 0x0000003fu, 0x00000042u, 0x00050051u, 0x00000006u,
    0x00000046u, 0x00000080u, 0x00000003u, 0x00050080u, 0x00000006u, 0x00000047u, 0x00000043u, 0x00000046u,
    0x0004003du, 0x00000006u, 0x0000004cu, 0x0000004bu, 0x00050041u, 0x0000004eu, 0x0000004fu, 0x0000004au,
    0x0000004cu, 0x0003003eu, 0x0000004fu, 0x00000047u, 0x000400e0u, 0x00000040u, 0x00000040u, 0x00000050u,
    0x000200f9u, 0x00000053u, 0x000200f8u, 0x00000053u, 0x000700f5u, 0x00000006u, 0x00000081u, 0x00000052u,
    0x0000001eu, 0x0000006au, 0x00000056u, 0x000500acu, 0x0000002au, 0x00000059u, 0x00000081u, 0x0000000cu,
    0x000400f6u, 0x00000055u, 0x00000056u, 0x00000000u, 0x000400fau, 0x00000059u, 0x00000054u, 0x00000055u,
    0x000200f8u, 0x00000054u, 0x000500b0u, 0x0000002au, 0x0000005cu, 0x0000004cu, 0x00000081u, 0x000300f7u,
    0x0000005eu, 0x00000000u, 0x000400fau, 0x0000005cu, 0x0000005du, 0x0000005eu, 0x000200f8u, 0x0000005du,
    0x00050080u, 0x00000006u, 0x00000062u, 0x0000004cu, 0x00000081u, 0x00050041u, 0x0000004eu, 0x00000063u,
    0x0000004au, 0x00000062u, 0x0004003du, 0x00000006u, 0x00000064u, 0x00000063u, 0x0004003du, 0x00000006u,
    0x00000066u, 0x0000004fu, 0x00050080u, 0x00000006u, 0x00000067u, 0x00000066u, 0x00000064u, 0x0003003eu,
    0x0000004fu, 0x00000067u, 0x000200f9u, 0x0000005eu, 0x000200f8u, 0x0000005eu, 0x000400e0u, 0x00000040u,
    0x00000040u, 0x00000050u, 0x000200f9u, 0x00000056u, 0x000200f8u, 0x00000056u, 0x000500c2u, 0x00000006u,
    0x0000006au, 0x00000081u, 0x0000003cu, 0x000200f9u, 0x00000053u, 0x000200f8u, 0x00000055u, 0x000500aau,
    0x0000002au, 0x0000006cu, 0x0000004cu, 0x0000000cu, 0x000300f7u, 0x0000006eu, 0x00000000u, 0x000400fau,
    0x0000006cu, 0x0000006du, 0x0000006eu, 0x000200f8u, 0x0000006du, 0x00050041u, 0x0000000du, 0x00000074u,
    0x00000073u, 0x0000000cu, 0x0004003du, 0x00000006u, 0x00000075u, 0x00000074u, 0x00050041u, 0x0000004eu,
    0x00000076u, 0x0000004au, 0x00000026u, 0x0004003du, 0x00000006u, 0x00000077u, 0x00000076u, 0x00060041u,
    0x00000078u, 0x00000079u, 0x00000072u, 0x00000026u, 0x00000075u, 0x0003003eu, 0x00000079u, 0x00000077u,
    0x000200f9u, 0x0000006eu, 0x000200f8u, 0x0000006eu, 0x000100fdu, 0x00010038u,
};

#define VK_CHECK(call)                                                                           \
    do {                                                                                         \
        VkResult _res = (call);                                                                  \
        if (_res != VK_SUCCESS) {                                                                \
            fprintf(stderr, "Vulkan error %d at %s:%d: %s\n", (int)_res, __FILE__, __LINE__,     \
                    #call);                                                                      \
            return 1;                                                                            \
        }                                                                                        \
    } while (0)

#define NUM_WORKGROUPS 8192u
#define LOCAL_SIZE_X 256u

typedef struct {
    uint64_t gtt_used;
    uint64_t gtt_total;
    uint64_t vram_used;
    uint64_t mem_avail_kb;
    uint64_t unevictable_kb;
    uint64_t mlocked_kb;
    uint64_t anon_pages_kb;
} sys_snap_t;

static char g_gtt_used_path[256] = {0};
static char g_gtt_total_path[256] = {0};
static char g_vram_used_path[256] = {0};

static int read_u64_file(const char *path, uint64_t *out) {
    if (!path || !path[0]) {
        return -1;
    }
    FILE *f = fopen(path, "r");
    if (!f) {
        return -1;
    }
    unsigned long long v = 0;
    int rc = fscanf(f, "%llu", &v);
    fclose(f);
    if (rc != 1) {
        return -1;
    }
    *out = (uint64_t)v;
    return 0;
}

static void init_drm_paths(void) {
    glob_t g;
    memset(&g, 0, sizeof(g));
    if (glob("/sys/class/drm/card*/device/mem_info_gtt_used", 0, NULL, &g) == 0 && g.gl_pathc > 0) {
        snprintf(g_gtt_used_path, sizeof(g_gtt_used_path), "%s", g.gl_pathv[0]);
        char *slash = strrchr(g_gtt_used_path, '/');
        if (slash) {
            size_t dir_len = (size_t)(slash - g_gtt_used_path);
            snprintf(g_gtt_total_path, sizeof(g_gtt_total_path), "%.*s/mem_info_gtt_total",
                     (int)dir_len, g_gtt_used_path);
            snprintf(g_vram_used_path, sizeof(g_vram_used_path), "%.*s/mem_info_vram_used",
                     (int)dir_len, g_gtt_used_path);
        }
    }
    globfree(&g);
}

static void take_snap(sys_snap_t *s) {
    memset(s, 0, sizeof(*s));
    read_u64_file(g_gtt_used_path, &s->gtt_used);
    read_u64_file(g_gtt_total_path, &s->gtt_total);
    read_u64_file(g_vram_used_path, &s->vram_used);

    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) {
        return;
    }
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        unsigned long long kb = 0;
        if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
            s->mem_avail_kb = (uint64_t)kb;
        } else if (sscanf(line, "Unevictable: %llu kB", &kb) == 1) {
            s->unevictable_kb = (uint64_t)kb;
        } else if (sscanf(line, "Mlocked: %llu kB", &kb) == 1) {
            s->mlocked_kb = (uint64_t)kb;
        } else if (sscanf(line, "AnonPages: %llu kB", &kb) == 1) {
            s->anon_pages_kb = (uint64_t)kb;
        }
    }
    fclose(f);
}

static void print_snap(const char *label, const sys_snap_t *cur, const sys_snap_t *ref) {
    double gtt_mib = (double)cur->gtt_used / (1024.0 * 1024.0);
    double vram_mib = (double)cur->vram_used / (1024.0 * 1024.0);
    if (ref) {
        double dgtt = ((double)cur->gtt_used - (double)ref->gtt_used) / (1024.0 * 1024.0);
        double dvram = ((double)cur->vram_used - (double)ref->vram_used) / (1024.0 * 1024.0);
        double dunev = ((double)cur->unevictable_kb - (double)ref->unevictable_kb) / 1024.0;
        double dmlock = ((double)cur->mlocked_kb - (double)ref->mlocked_kb) / 1024.0;
        double danon = ((double)cur->anon_pages_kb - (double)ref->anon_pages_kb) / 1024.0;
        printf("  [%-15s] gtt_used=%12" PRIu64 " B (%7.2f MiB, d=%+7.2f MiB) | "
               "vram=%6.2f MiB (d=%+6.2f) | MemAvail=%7.2f MiB | "
               "Unevictable=%6.2f MiB (d=%+6.2f) | Mlocked=%5.2f MiB (d=%+5.2f) | "
               "AnonPages=%7.2f MiB (d=%+7.2f)\n",
               label, cur->gtt_used, gtt_mib, dgtt, vram_mib, dvram,
               (double)cur->mem_avail_kb / 1024.0,
               (double)cur->unevictable_kb / 1024.0, dunev,
               (double)cur->mlocked_kb / 1024.0, dmlock,
               (double)cur->anon_pages_kb / 1024.0, danon);
    } else {
        printf("  [%-15s] gtt_used=%12" PRIu64 " B (%7.2f MiB) | "
               "vram=%6.2f MiB | MemAvail=%7.2f MiB | "
               "Unevictable=%6.2f MiB | Mlocked=%5.2f MiB | AnonPages=%7.2f MiB\n",
               label, cur->gtt_used, gtt_mib, vram_mib,
               (double)cur->mem_avail_kb / 1024.0,
               (double)cur->unevictable_kb / 1024.0,
               (double)cur->mlocked_kb / 1024.0,
               (double)cur->anon_pages_kb / 1024.0);
    }
}

static int mkdir_p(const char *path) {
    char tmp[1024];
    size_t len = strlen(path);
    if (len == 0 || len >= sizeof(tmp)) {
        return -1;
    }
    memcpy(tmp, path, len + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
                return -1;
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
        return -1;
    }
    return 0;
}

static uint32_t pattern_word(uint64_t idx) {
    return (uint32_t)(idx * 2654435761ULL ^ 0xA5A55A5Au);
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

typedef struct {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    uint32_t queue_family;
    VkQueue queue;
    VkPhysicalDeviceProperties dev_props;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_props;
    PFN_vkGetMemoryHostPointerPropertiesEXT pfn_get_host_ptr_props;

    VkDescriptorSetLayout desc_layout;
    VkPipelineLayout pipe_layout;
    VkShaderModule shader;
    VkPipeline pipeline;
    VkDescriptorPool desc_pool;
    VkDescriptorSet desc_set;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd_buf;
    VkQueryPool query_pool;

    VkBuffer out_buf;
    VkDeviceMemory out_mem;
    uint32_t *out_mapped;
    VkDeviceSize out_size;
} vk_ctx_t;

static int find_memory_type(const VkPhysicalDeviceMemoryProperties *mem_props,
                            uint32_t type_bits,
                            VkMemoryPropertyFlags required,
                            VkMemoryPropertyFlags preferred,
                            uint32_t *out_idx) {
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < mem_props->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) == 0) {
            continue;
        }
        VkMemoryPropertyFlags flags = mem_props->memoryTypes[i].propertyFlags;
        if ((flags & required) == required) {
            if ((flags & preferred) == preferred) {
                *out_idx = i;
                return 0;
            }
            if (fallback == UINT32_MAX) {
                fallback = i;
            }
        }
    }
    if (fallback != UINT32_MAX) {
        *out_idx = fallback;
        return 0;
    }
    return -1;
}

static void print_mem_flags(VkMemoryPropertyFlags f) {
    if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) printf("DEVICE_LOCAL ");
    if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) printf("HOST_VISIBLE ");
    if (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) printf("HOST_COHERENT ");
    if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) printf("HOST_CACHED ");
    if (f & VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD) printf("AMD_DEV_COH ");
    if (f & VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD) printf("AMD_DEV_UNCACHED ");
}

static int init_vulkan(vk_ctx_t *ctx) {
    memset(ctx, 0, sizeof(*ctx));

    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vk-hostptr-probe",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo inst_ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
    };
    VK_CHECK(vkCreateInstance(&inst_ci, NULL, &ctx->instance));

    uint32_t dev_count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(ctx->instance, &dev_count, NULL));
    if (dev_count == 0) {
        fprintf(stderr, "No Vulkan physical devices found.\n");
        return 1;
    }
    VkPhysicalDevice *devs = calloc(dev_count, sizeof(VkPhysicalDevice));
    VK_CHECK(vkEnumeratePhysicalDevices(ctx->instance, &dev_count, devs));

    uint32_t chosen = 0;
    for (uint32_t i = 0; i < dev_count; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            chosen = i;
            break;
        }
    }
    ctx->phys = devs[chosen];
    free(devs);

    ctx->host_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &ctx->host_props,
    };
    vkGetPhysicalDeviceProperties2(ctx->phys, &props2);
    ctx->dev_props = props2.properties;
    vkGetPhysicalDeviceMemoryProperties(ctx->phys, &ctx->mem_props);

    printf("Vulkan device: %s (vendor=0x%04x device=0x%04x type=%d api=%u.%u.%u)\n",
           ctx->dev_props.deviceName, ctx->dev_props.vendorID, ctx->dev_props.deviceID,
           (int)ctx->dev_props.deviceType,
           VK_VERSION_MAJOR(ctx->dev_props.apiVersion),
           VK_VERSION_MINOR(ctx->dev_props.apiVersion),
           VK_VERSION_PATCH(ctx->dev_props.apiVersion));
    printf("minImportedHostPointerAlignment = %" PRIu64 " bytes | timestampPeriod = %.3f ns\n",
           (uint64_t)ctx->host_props.minImportedHostPointerAlignment,
           ctx->dev_props.limits.timestampPeriod);

    uint32_t ext_count = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx->phys, NULL, &ext_count, NULL));
    VkExtensionProperties *exts = calloc(ext_count, sizeof(VkExtensionProperties));
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx->phys, NULL, &ext_count, exts));
    int has_host_ext = 0;
    for (uint32_t i = 0; i < ext_count; i++) {
        if (strcmp(exts[i].extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
            has_host_ext = 1;
            break;
        }
    }
    free(exts);
    if (!has_host_ext) {
        fprintf(stderr, "Device does not expose %s\n", VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        return 1;
    }

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_count, NULL);
    VkQueueFamilyProperties *qfs = calloc(qf_count, sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_count, qfs);
    ctx->queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            ctx->queue_family = i;
            break;
        }
    }
    free(qfs);
    if (ctx->queue_family == UINT32_MAX) {
        fprintf(stderr, "No compute queue family found.\n");
        return 1;
    }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->queue_family,
        .queueCount = 1,
        .pQueuePriorities = &qprio,
    };
    const char *dev_exts[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = dev_exts,
    };
    VK_CHECK(vkCreateDevice(ctx->phys, &dci, NULL, &ctx->device));
    vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->queue);

    ctx->pfn_get_host_ptr_props = (PFN_vkGetMemoryHostPointerPropertiesEXT)
        vkGetDeviceProcAddr(ctx->device, "vkGetMemoryHostPointerPropertiesEXT");
    if (!ctx->pfn_get_host_ptr_props) {
        fprintf(stderr, "Failed to resolve vkGetMemoryHostPointerPropertiesEXT.\n");
        return 1;
    }

    VkDescriptorSetLayoutBinding bindings[2] = {
        {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        },
        {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        },
    };
    VkDescriptorSetLayoutCreateInfo dsl_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = bindings,
    };
    VK_CHECK(vkCreateDescriptorSetLayout(ctx->device, &dsl_ci, NULL, &ctx->desc_layout));

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = sizeof(uint32_t),
    };
    VkPipelineLayoutCreateInfo pl_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &ctx->desc_layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VK_CHECK(vkCreatePipelineLayout(ctx->device, &pl_ci, NULL, &ctx->pipe_layout));

    VkShaderModuleCreateInfo sm_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(k_read_reduce_spv),
        .pCode = k_read_reduce_spv,
    };
    VK_CHECK(vkCreateShaderModule(ctx->device, &sm_ci, NULL, &ctx->shader));

    VkComputePipelineCreateInfo cp_ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = ctx->shader,
            .pName = "main",
        },
        .layout = ctx->pipe_layout,
    };
    VK_CHECK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cp_ci, NULL, &ctx->pipeline));

    VkDescriptorPoolSize dps = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 2,
    };
    VkDescriptorPoolCreateInfo dp_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    VK_CHECK(vkCreateDescriptorPool(ctx->device, &dp_ci, NULL, &ctx->desc_pool));

    VkDescriptorSetAllocateInfo dsa_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = ctx->desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &ctx->desc_layout,
    };
    VK_CHECK(vkAllocateDescriptorSets(ctx->device, &dsa_ci, &ctx->desc_set));

    VkCommandPoolCreateInfo cpool_ci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx->queue_family,
    };
    VK_CHECK(vkCreateCommandPool(ctx->device, &cpool_ci, NULL, &ctx->cmd_pool));

    VkCommandBufferAllocateInfo cba_ci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VK_CHECK(vkAllocateCommandBuffers(ctx->device, &cba_ci, &ctx->cmd_buf));

    VkQueryPoolCreateInfo qp_ci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2,
    };
    VK_CHECK(vkCreateQueryPool(ctx->device, &qp_ci, NULL, &ctx->query_pool));

    ctx->out_size = NUM_WORKGROUPS * sizeof(uint32_t);
    VkBufferCreateInfo ob_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = ctx->out_size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VK_CHECK(vkCreateBuffer(ctx->device, &ob_ci, NULL, &ctx->out_buf));
    VkMemoryRequirements out_req;
    vkGetBufferMemoryRequirements(ctx->device, ctx->out_buf, &out_req);
    uint32_t out_mem_idx = 0;
    if (find_memory_type(&ctx->mem_props, out_req.memoryTypeBits,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT, &out_mem_idx) != 0) {
        fprintf(stderr, "No host-visible memory type for output buffer.\n");
        return 1;
    }
    VkMemoryAllocateInfo oma_ci = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = out_req.size,
        .memoryTypeIndex = out_mem_idx,
    };
    VK_CHECK(vkAllocateMemory(ctx->device, &oma_ci, NULL, &ctx->out_mem));
    VK_CHECK(vkBindBufferMemory(ctx->device, ctx->out_buf, ctx->out_mem, 0));
    VK_CHECK(vkMapMemory(ctx->device, ctx->out_mem, 0, ctx->out_size, 0, (void **)&ctx->out_mapped));

    return 0;
}

static void destroy_vulkan(vk_ctx_t *ctx) {
    if (!ctx->device) {
        if (ctx->instance) vkDestroyInstance(ctx->instance, NULL);
        return;
    }
    vkDeviceWaitIdle(ctx->device);
    if (ctx->out_mapped) vkUnmapMemory(ctx->device, ctx->out_mem);
    if (ctx->out_buf) vkDestroyBuffer(ctx->device, ctx->out_buf, NULL);
    if (ctx->out_mem) vkFreeMemory(ctx->device, ctx->out_mem, NULL);
    if (ctx->query_pool) vkDestroyQueryPool(ctx->device, ctx->query_pool, NULL);
    if (ctx->cmd_pool) vkDestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
    if (ctx->desc_pool) vkDestroyDescriptorPool(ctx->device, ctx->desc_pool, NULL);
    if (ctx->pipeline) vkDestroyPipeline(ctx->device, ctx->pipeline, NULL);
    if (ctx->shader) vkDestroyShaderModule(ctx->device, ctx->shader, NULL);
    if (ctx->pipe_layout) vkDestroyPipelineLayout(ctx->device, ctx->pipe_layout, NULL);
    if (ctx->desc_layout) vkDestroyDescriptorSetLayout(ctx->device, ctx->desc_layout, NULL);
    vkDestroyDevice(ctx->device, NULL);
    vkDestroyInstance(ctx->instance, NULL);
}

typedef struct {
    int ok;
    double gpu_gbps;
    double gpu_gibps;
    double wall_gbps;
    double avg_gpu_ms;
    double min_gpu_ms;
    uint32_t gpu_checksum;
    uint64_t gtt_delta_import_b;
    uint64_t gtt_delta_bind_b;
    uint64_t gtt_delta_compute_b;
} arm_result_t;

static int run_read_benchmark(vk_ctx_t *ctx,
                              VkBuffer in_buf,
                              size_t size_bytes,
                              uint32_t expected_sum,
                              uint32_t iters,
                              arm_result_t *res) {
    VkDescriptorBufferInfo buf_infos[2] = {
        { .buffer = in_buf, .offset = 0, .range = size_bytes },
        { .buffer = ctx->out_buf, .offset = 0, .range = ctx->out_size },
    };
    VkWriteDescriptorSet writes[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ctx->desc_set,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &buf_infos[0],
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ctx->desc_set,
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &buf_infos[1],
        },
    };
    vkUpdateDescriptorSets(ctx->device, 2, writes, 0, NULL);

    uint32_t num_vec4 = (uint32_t)(size_bytes / 16u);
    double sum_gpu_ms = 0.0;
    double min_gpu_ms = 1e18;
    double sum_wall_ms = 0.0;

    for (uint32_t it = 0; it < iters + 1; it++) {
        memset(ctx->out_mapped, 0, ctx->out_size);
        VK_CHECK(vkResetCommandBuffer(ctx->cmd_buf, 0));

        VkCommandBufferBeginInfo cbbi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        VK_CHECK(vkBeginCommandBuffer(ctx->cmd_buf, &cbbi));
        vkCmdResetQueryPool(ctx->cmd_buf, ctx->query_pool, 0, 2);
        vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipeline);
        vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
                                ctx->pipe_layout, 0, 1, &ctx->desc_set, 0, NULL);
        vkCmdPushConstants(ctx->cmd_buf, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(num_vec4), &num_vec4);
        vkCmdWriteTimestamp(ctx->cmd_buf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx->query_pool, 0);
        vkCmdDispatch(ctx->cmd_buf, NUM_WORKGROUPS, 1, 1);
        vkCmdWriteTimestamp(ctx->cmd_buf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->query_pool, 1);
        VK_CHECK(vkEndCommandBuffer(ctx->cmd_buf));

        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &ctx->cmd_buf,
        };
        uint64_t t0 = now_ns();
        VK_CHECK(vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(ctx->queue));
        uint64_t t1 = now_ns();

        uint64_t ts[2] = {0, 0};
        VK_CHECK(vkGetQueryPoolResults(ctx->device, ctx->query_pool, 0, 2, sizeof(ts), ts,
                                       sizeof(uint64_t),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double gpu_ms = ((double)(ts[1] - ts[0]) * (double)ctx->dev_props.limits.timestampPeriod) / 1e6;
        double wall_ms = (double)(t1 - t0) / 1e6;

        uint32_t gpu_sum = 0;
        for (uint32_t w = 0; w < NUM_WORKGROUPS; w++) {
            gpu_sum += ctx->out_mapped[w];
        }
        res->gpu_checksum = gpu_sum;
        if (gpu_sum != expected_sum) {
            fprintf(stderr, "CHECKSUM MISMATCH at iter %u: got 0x%08x, expected 0x%08x\n",
                    it, gpu_sum, expected_sum);
            return 1;
        }
        if (it > 0) {
            sum_gpu_ms += gpu_ms;
            if (gpu_ms < min_gpu_ms) min_gpu_ms = gpu_ms;
            sum_wall_ms += wall_ms;
        }
    }

    double avg_gpu_s = (sum_gpu_ms / (double)iters) / 1e3;
    double avg_wall_s = (sum_wall_ms / (double)iters) / 1e3;
    res->avg_gpu_ms = sum_gpu_ms / (double)iters;
    res->min_gpu_ms = min_gpu_ms;
    res->gpu_gbps = ((double)size_bytes / 1e9) / avg_gpu_s;
    res->gpu_gibps = ((double)size_bytes / (1024.0 * 1024.0 * 1024.0)) / avg_gpu_s;
    res->wall_gbps = ((double)size_bytes / 1e9) / avg_wall_s;
    res->ok = 1;
    return 0;
}

static int run_normal_arm(vk_ctx_t *ctx,
                          size_t size_bytes,
                          uint32_t expected_sum,
                          uint32_t iters,
                          arm_result_t *res) {
    memset(res, 0, sizeof(*res));
    printf("\n=== ARM 0: Normal DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT Vulkan Buffer (%zu MiB) ===\n",
           size_bytes / (1024u * 1024u));

    sys_snap_t s_base, s_alloc, s_bind, s_comp, s_free;
    take_snap(&s_base);
    print_snap("before_alloc", &s_base, NULL);

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size_bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(ctx->device, &bci, NULL, &buf));

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->device, buf, &req);
    uint32_t mem_idx = 0;
    if (find_memory_type(&ctx->mem_props, req.memoryTypeBits,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         0, &mem_idx) != 0) {
        fprintf(stderr, "No DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT memory type found.\n");
        vkDestroyBuffer(ctx->device, buf, NULL);
        return 1;
    }
    printf("  Selected memoryType[%u] (heap=%u): ", mem_idx, ctx->mem_props.memoryTypes[mem_idx].heapIndex);
    print_mem_flags(ctx->mem_props.memoryTypes[mem_idx].propertyFlags);
    printf("\n");

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_idx,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(ctx->device, &mai, NULL, &mem));
    take_snap(&s_alloc);
    print_snap("after_alloc", &s_alloc, &s_base);

    VK_CHECK(vkBindBufferMemory(ctx->device, buf, mem, 0));
    take_snap(&s_bind);
    print_snap("after_bind", &s_bind, &s_base);

    void *mapped = NULL;
    VK_CHECK(vkMapMemory(ctx->device, mem, 0, size_bytes, 0, &mapped));
    uint32_t *u32 = (uint32_t *)mapped;
    uint64_t nwords = size_bytes / sizeof(uint32_t);
    for (uint64_t i = 0; i < nwords; i++) {
        u32[i] = pattern_word(i);
    }
    vkUnmapMemory(ctx->device, mem);

    if (run_read_benchmark(ctx, buf, size_bytes, expected_sum, iters, res) != 0) {
        vkDestroyBuffer(ctx->device, buf, NULL);
        vkFreeMemory(ctx->device, mem, NULL);
        return 1;
    }
    take_snap(&s_comp);
    print_snap("after_compute", &s_comp, &s_base);

    res->gtt_delta_import_b = s_alloc.gtt_used - s_base.gtt_used;
    res->gtt_delta_bind_b = s_bind.gtt_used - s_base.gtt_used;
    res->gtt_delta_compute_b = s_comp.gtt_used - s_base.gtt_used;

    vkDestroyBuffer(ctx->device, buf, NULL);
    vkFreeMemory(ctx->device, mem, NULL);
    vkDeviceWaitIdle(ctx->device);
    take_snap(&s_free);
    print_snap("after_free", &s_free, &s_base);

    printf("  Compute read: avg=%.3f ms (min=%.3f ms) | GPU=%.2f GB/s (%.2f GiB/s) | wall=%.2f GB/s | checksum=0x%08x OK\n",
           res->avg_gpu_ms, res->min_gpu_ms, res->gpu_gbps, res->gpu_gibps, res->wall_gbps, res->gpu_checksum);
    return 0;
}

static int run_hostptr_arm(vk_ctx_t *ctx,
                           const char *arm_name,
                           void *host_ptr,
                           size_t size_bytes,
                           uint32_t expected_sum,
                           uint32_t iters,
                           arm_result_t *res) {
    memset(res, 0, sizeof(*res));
    printf("\n=== %s (%zu MiB) ===\n", arm_name, size_bytes / (1024u * 1024u));
    printf("  host_ptr=%p (aligned_4k=%s)\n",
           host_ptr, (((uintptr_t)host_ptr & 4095u) == 0) ? "yes" : "no");

    sys_snap_t s_base, s_import, s_bind, s_comp, s_free;
    take_snap(&s_base);
    print_snap("before_import", &s_base, NULL);

    VkExternalMemoryBufferCreateInfo ext_buf_ci = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &ext_buf_ci,
        .size = size_bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(ctx->device, &bci, NULL, &buf));

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->device, buf, &req);

    VkMemoryHostPointerPropertiesEXT hp_props = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
    };
    VkResult hp_rc = ctx->pfn_get_host_ptr_props(
        ctx->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host_ptr, &hp_props);
    printf("  vkGetMemoryHostPointerPropertiesEXT rc=%d, memoryTypeBits=0x%08x (req=0x%08x, align=%" PRIu64 ")\n",
           (int)hp_rc, hp_props.memoryTypeBits, req.memoryTypeBits, (uint64_t)req.alignment);
    if (hp_rc != VK_SUCCESS) {
        fprintf(stderr, "  IMPORT REFUSED at vkGetMemoryHostPointerPropertiesEXT (rc=%d)\n", (int)hp_rc);
        vkDestroyBuffer(ctx->device, buf, NULL);
        return 1;
    }

    uint32_t valid_bits = hp_props.memoryTypeBits & req.memoryTypeBits;
    for (uint32_t i = 0; i < ctx->mem_props.memoryTypeCount; i++) {
        if (valid_bits & (1u << i)) {
            printf("    candidate memoryType[%u] (heap=%u): ", i, ctx->mem_props.memoryTypes[i].heapIndex);
            print_mem_flags(ctx->mem_props.memoryTypes[i].propertyFlags);
            printf("\n");
        }
    }

    uint32_t mem_idx = 0;
    if (find_memory_type(&ctx->mem_props, valid_bits,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT, &mem_idx) != 0) {
        if (find_memory_type(&ctx->mem_props, valid_bits, 0, 0, &mem_idx) != 0) {
            fprintf(stderr, "  IMPORT REFUSED: no compatible memoryTypeBits (0x%08x)\n", valid_bits);
            vkDestroyBuffer(ctx->device, buf, NULL);
            return 1;
        }
    }
    printf("  Selected memoryType[%u] (heap=%u): ", mem_idx, ctx->mem_props.memoryTypes[mem_idx].heapIndex);
    print_mem_flags(ctx->mem_props.memoryTypes[mem_idx].propertyFlags);
    printf("\n");

    VkImportMemoryHostPointerInfoEXT import_info = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        .pHostPointer = host_ptr,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &import_info,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_idx,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkResult alloc_rc = vkAllocateMemory(ctx->device, &mai, NULL, &mem);
    if (alloc_rc != VK_SUCCESS) {
        fprintf(stderr, "  IMPORT REFUSED at vkAllocateMemory (rc=%d)\n", (int)alloc_rc);
        vkDestroyBuffer(ctx->device, buf, NULL);
        return 1;
    }
    take_snap(&s_import);
    print_snap("after_import", &s_import, &s_base);

    VkResult bind_rc = vkBindBufferMemory(ctx->device, buf, mem, 0);
    if (bind_rc != VK_SUCCESS) {
        fprintf(stderr, "  IMPORT REFUSED at vkBindBufferMemory (rc=%d)\n", (int)bind_rc);
        vkDestroyBuffer(ctx->device, buf, NULL);
        vkFreeMemory(ctx->device, mem, NULL);
        return 1;
    }
    take_snap(&s_bind);
    print_snap("after_bind", &s_bind, &s_base);

    if (run_read_benchmark(ctx, buf, size_bytes, expected_sum, iters, res) != 0) {
        vkDestroyBuffer(ctx->device, buf, NULL);
        vkFreeMemory(ctx->device, mem, NULL);
        return 1;
    }
    take_snap(&s_comp);
    print_snap("after_compute", &s_comp, &s_base);

    res->gtt_delta_import_b = s_import.gtt_used - s_base.gtt_used;
    res->gtt_delta_bind_b = s_bind.gtt_used - s_base.gtt_used;
    res->gtt_delta_compute_b = s_comp.gtt_used - s_base.gtt_used;

    vkDestroyBuffer(ctx->device, buf, NULL);
    vkFreeMemory(ctx->device, mem, NULL);
    vkDeviceWaitIdle(ctx->device);
    take_snap(&s_free);
    print_snap("after_free", &s_free, &s_base);

    printf("  Compute read: avg=%.3f ms (min=%.3f ms) | GPU=%.2f GB/s (%.2f GiB/s) | wall=%.2f GB/s | checksum=0x%08x OK\n",
           res->avg_gpu_ms, res->min_gpu_ms, res->gpu_gbps, res->gpu_gibps, res->wall_gbps, res->gpu_checksum);
    return 0;
}

int main(int argc, char **argv) {
    size_t size_mib = 256;
    uint32_t iters = 10;
    int keep_scratch = 0;
    char scratch_dir[512] = {0};

    const char *home = getenv("HOME");
    if (!home) {
        fprintf(stderr, "HOME is not set.\n");
        return 1;
    }
    snprintf(scratch_dir, sizeof(scratch_dir), "%s/.cache/cohercer/vkprobe", home);

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--size-mib") == 0 && i + 1 < argc) {
            size_mib = (size_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--scratch-dir") == 0 && i + 1 < argc) {
            snprintf(scratch_dir, sizeof(scratch_dir), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--keep-scratch") == 0) {
            keep_scratch = 1;
        } else {
            fprintf(stderr, "Usage: %s [--size-mib N] [--iters N] [--scratch-dir DIR] [--keep-scratch]\n",
                    argv[0]);
            return 2;
        }
    }

    init_drm_paths();
    sys_snap_t boot_snap;
    take_snap(&boot_snap);
    printf("=== K-V1 Vulkan Host Pointer Probe ===\n");
    printf("drm_gtt_used_path = %s\n", g_gtt_used_path[0] ? g_gtt_used_path : "(none)");
    printf("size = %zu MiB, iters = %u (+1 warmup)\n", size_mib, iters);
    print_snap("initial", &boot_snap, NULL);

    if (boot_snap.mem_avail_kb < 4ULL * 1024ULL * 1024ULL) {
        fprintf(stderr, "ABORT: MemAvailable < 4 GiB (%" PRIu64 " kB).\n", boot_snap.mem_avail_kb);
        return 1;
    }

    if (mkdir_p(scratch_dir) != 0) {
        fprintf(stderr, "Failed to create scratch_dir %s: %s\n", scratch_dir, strerror(errno));
        return 1;
    }

    struct statfs sfs;
    if (statfs(scratch_dir, &sfs) != 0) {
        fprintf(stderr, "statfs(%s) failed: %s\n", scratch_dir, strerror(errno));
        return 1;
    }
    printf("scratch_dir = %s | statfs f_type = 0x%lx (%s)\n",
           scratch_dir, (unsigned long)sfs.f_type,
           (sfs.f_type == 0xEF53UL) ? "ext2/ext3/ext4" :
           (sfs.f_type == 0x01021994UL) ? "tmpfs" : "other");
    if (sfs.f_type == 0x01021994UL) {
        fprintf(stderr, "ABORT: scratch_dir is on tmpfs; must be ext4.\n");
        return 1;
    }

    size_t size_bytes = size_mib * 1024u * 1024u;
    uint64_t nwords = size_bytes / sizeof(uint32_t);
    uint32_t expected_sum = 0;
    for (uint64_t i = 0; i < nwords; i++) {
        expected_sum += pattern_word(i);
    }

    vk_ctx_t ctx;
    if (init_vulkan(&ctx) != 0) {
        destroy_vulkan(&ctx);
        return 1;
    }

    arm_result_t res_normal = {0}, res_file = {0}, res_file_priv = {0}, res_file_rw = {0}, res_anon = {0};

    /* Arm 0: Normal device-local/host-visible buffer */
    int rc_normal = run_normal_arm(&ctx, size_bytes, expected_sum, iters, &res_normal);

    /* Arm 1: ext4 file-backed MAP_SHARED PROT_READ */
    char file_path[1024];
    snprintf(file_path, sizeof(file_path), "%s/kv1_scratch_%zuM.bin", scratch_dir, size_mib);
    int wfd = open(file_path, O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (wfd < 0) {
        fprintf(stderr, "open(%s) failed: %s\n", file_path, strerror(errno));
        destroy_vulkan(&ctx);
        return 1;
    }

    size_t chunk_bytes = 4u * 1024u * 1024u;
    uint32_t *chunk = malloc(chunk_bytes);
    if (!chunk) {
        close(wfd);
        destroy_vulkan(&ctx);
        return 1;
    }
    uint64_t word_idx = 0;
    for (size_t off = 0; off < size_bytes; off += chunk_bytes) {
        size_t cur = (size_bytes - off < chunk_bytes) ? (size_bytes - off) : chunk_bytes;
        size_t cur_words = cur / sizeof(uint32_t);
        for (size_t k = 0; k < cur_words; k++) {
            chunk[k] = pattern_word(word_idx++);
        }
        size_t written = 0;
        while (written < cur) {
            ssize_t w = write(wfd, (const char *)chunk + written, cur - written);
            if (w <= 0) {
                fprintf(stderr, "write failed: %s\n", strerror(errno));
                free(chunk);
                close(wfd);
                destroy_vulkan(&ctx);
                return 1;
            }
            written += (size_t)w;
        }
    }
    free(chunk);
    fsync(wfd);
    close(wfd);

    int rfd = open(file_path, O_RDONLY);
    if (rfd < 0) {
        fprintf(stderr, "open O_RDONLY(%s) failed: %s\n", file_path, strerror(errno));
        if (!keep_scratch) unlink(file_path);
        destroy_vulkan(&ctx);
        return 1;
    }
    void *file_map = mmap(NULL, size_bytes, PROT_READ, MAP_SHARED, rfd, 0);
    int rc_file = 1;
    if (file_map == MAP_FAILED) {
        fprintf(stderr, "mmap(MAP_SHARED, PROT_READ) failed: %s\n", strerror(errno));
    } else {
        rc_file = run_hostptr_arm(&ctx,
                                  "ARM 1: ext4 file-backed MAP_SHARED | PROT_READ (hostptr import)",
                                  file_map, size_bytes, expected_sum, iters, &res_file);
        munmap(file_map, size_bytes);
    }

    /* Arm 1b: ext4 file-backed MAP_PRIVATE | PROT_READ (diagnostic) */
    void *file_priv_map = mmap(NULL, size_bytes, PROT_READ, MAP_PRIVATE, rfd, 0);
    int rc_file_priv = 1;
    if (file_priv_map == MAP_FAILED) {
        fprintf(stderr, "mmap(MAP_PRIVATE, PROT_READ) failed: %s\n", strerror(errno));
    } else {
        rc_file_priv = run_hostptr_arm(&ctx,
                                       "ARM 1b: ext4 file-backed MAP_PRIVATE | PROT_READ (diagnostic)",
                                       file_priv_map, size_bytes, expected_sum, iters, &res_file_priv);
        munmap(file_priv_map, size_bytes);
    }
    close(rfd);

    /* Arm 1c: ext4 file-backed MAP_SHARED | PROT_READ|WRITE (diagnostic) */
    int rwfd = open(file_path, O_RDWR);
    int rc_file_rw = 1;
    if (rwfd >= 0) {
        void *file_rw_map = mmap(NULL, size_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, rwfd, 0);
        if (file_rw_map != MAP_FAILED) {
            rc_file_rw = run_hostptr_arm(&ctx,
                                         "ARM 1c: ext4 file-backed MAP_SHARED | PROT_READ|WRITE (diagnostic)",
                                         file_rw_map, size_bytes, expected_sum, iters, &res_file_rw);
            munmap(file_rw_map, size_bytes);
        }
        close(rwfd);
    }

    if (!keep_scratch) {
        if (unlink(file_path) == 0) {
            printf("\nDeleted scratch file: %s\n", file_path);
        }
    }

    /* Arm 2: Anonymous MAP_PRIVATE comparison */
    void *anon_map = mmap(NULL, size_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    int rc_anon = 1;
    if (anon_map == MAP_FAILED) {
        fprintf(stderr, "mmap(MAP_PRIVATE | MAP_ANONYMOUS) failed: %s\n", strerror(errno));
    } else {
        uint32_t *u32 = (uint32_t *)anon_map;
        for (uint64_t i = 0; i < nwords; i++) {
            u32[i] = pattern_word(i);
        }
        rc_anon = run_hostptr_arm(&ctx,
                                  "ARM 2: anonymous MAP_PRIVATE | PROT_READ|WRITE (hostptr import)",
                                  anon_map, size_bytes, expected_sum, iters, &res_anon);
        munmap(anon_map, size_bytes);
    }

    printf("\n=== SUMMARY ===\n");
    if (rc_normal == 0) {
        printf("ARM 0  (normal GTT/VRAM BO):       GPU=%.2f GB/s | dGTT(bind)=%.2f MiB | dGTT(compute)=%.2f MiB\n",
               res_normal.gpu_gbps,
               (double)res_normal.gtt_delta_bind_b / (1024.0 * 1024.0),
               (double)res_normal.gtt_delta_compute_b / (1024.0 * 1024.0));
    }
    if (rc_file == 0) {
        double ratio = (rc_normal == 0 && res_normal.gpu_gbps > 0.0)
                           ? (res_file.gpu_gbps / res_normal.gpu_gbps) * 100.0
                           : 0.0;
        printf("ARM 1  (ext4 MAP_SHARED RO):      GPU=%.2f GB/s (%.1f%%) | dGTT(import)=%.2f MiB | dGTT(bind)=%.2f MiB\n",
               res_file.gpu_gbps, ratio,
               (double)res_file.gtt_delta_import_b / (1024.0 * 1024.0),
               (double)res_file.gtt_delta_bind_b / (1024.0 * 1024.0));
    } else {
        printf("ARM 1  (ext4 MAP_SHARED RO):      FAILED / REFUSED\n");
    }
    if (rc_file_priv == 0) {
        double ratio = (rc_normal == 0 && res_normal.gpu_gbps > 0.0)
                           ? (res_file_priv.gpu_gbps / res_normal.gpu_gbps) * 100.0
                           : 0.0;
        printf("ARM 1b (ext4 MAP_PRIVATE RO):     GPU=%.2f GB/s (%.1f%%) | dGTT(import)=%.2f MiB | dGTT(bind)=%.2f MiB\n",
               res_file_priv.gpu_gbps, ratio,
               (double)res_file_priv.gtt_delta_import_b / (1024.0 * 1024.0),
               (double)res_file_priv.gtt_delta_bind_b / (1024.0 * 1024.0));
    } else {
        printf("ARM 1b (ext4 MAP_PRIVATE RO):     FAILED / REFUSED\n");
    }
    if (rc_file_rw == 0) {
        double ratio = (rc_normal == 0 && res_normal.gpu_gbps > 0.0)
                           ? (res_file_rw.gpu_gbps / res_normal.gpu_gbps) * 100.0
                           : 0.0;
        printf("ARM 1c (ext4 MAP_SHARED RW):      GPU=%.2f GB/s (%.1f%%) | dGTT(import)=%.2f MiB | dGTT(bind)=%.2f MiB\n",
               res_file_rw.gpu_gbps, ratio,
               (double)res_file_rw.gtt_delta_import_b / (1024.0 * 1024.0),
               (double)res_file_rw.gtt_delta_bind_b / (1024.0 * 1024.0));
    } else {
        printf("ARM 1c (ext4 MAP_SHARED RW):      FAILED / REFUSED\n");
    }
    if (rc_anon == 0) {
        double ratio = (rc_normal == 0 && res_normal.gpu_gbps > 0.0)
                           ? (res_anon.gpu_gbps / res_normal.gpu_gbps) * 100.0
                           : 0.0;
        printf("ARM 2  (anon MAP_PRIVATE RW):     GPU=%.2f GB/s (%.1f%%) | dGTT(import)=%.2f MiB | dGTT(bind)=%.2f MiB\n",
               res_anon.gpu_gbps, ratio,
               (double)res_anon.gtt_delta_import_b / (1024.0 * 1024.0),
               (double)res_anon.gtt_delta_bind_b / (1024.0 * 1024.0));
    } else {
        printf("ARM 2  (anon MAP_PRIVATE RW):     FAILED / REFUSED\n");
    }

    double gtt_thresh_b = 0.9 * (double)size_bytes;
    int kill_refused = (rc_file != 0);
    int kill_gtt = ((rc_file == 0 && (double)res_file.gtt_delta_bind_b >= gtt_thresh_b) ||
                    (rc_anon == 0 && (double)res_anon.gtt_delta_bind_b >= gtt_thresh_b));
    int kill_bw = ((rc_file == 0 && rc_normal == 0 && res_file.gpu_gbps < 0.8 * res_normal.gpu_gbps) ||
                   (rc_anon == 0 && rc_normal == 0 && res_anon.gpu_gbps < 0.8 * res_normal.gpu_gbps));

    printf("\n=== K-V1 KILL CHECKS ===\n");
    printf("  1. File-backed MAP_SHARED PROT_READ import refused: %s\n", kill_refused ? "TRIGGERED (KILL)" : "no");
    printf("  2. Delta gtt_used >= 0.9 * %zu MiB:               %s\n", size_mib, kill_gtt ? "TRIGGERED (KILL)" : "no");
    printf("  3. Read BW < 80%% of normal buffer:                %s\n", kill_bw ? "TRIGGERED (KILL)" : "no");

    destroy_vulkan(&ctx);
    return (rc_normal == 0) ? 0 : 1;
}
