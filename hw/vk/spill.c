/* Hardware register-spill & occupancy microbenchmark (Vulkan timestamps + pipeline executable stats).
 * Loads libvulkan.so.1 dynamically at runtime so no Vulkan SDK or dev headers are needed to build.
 * Exits with code 3 (RAW_REFUSED) if Vulkan is unavailable on this machine.
 *
 * Usage: aurora-gpu-spill [--suite spill|tex|occ|gfx|rt|render_micro] [--chip <name>] [--iters N]
 * Emits one JSONL record per measurement row to stdout. */
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vk_min.h"

enum { SPILL_REFUSED = 3 }; /* matches RAW_REFUSED in hw/raw.h */

static const uint32_t spv_n8[]   = {
#include "spv/spill_8.inc"
};
static const uint32_t spv_n24[]  = {
#include "spv/spill_24.inc"
};
static const uint32_t spv_n48[]  = {
#include "spv/spill_48.inc"
};
static const uint32_t spv_n64[]  = {
#include "spv/spill_64.inc"
};
static const uint32_t spv_n80[]  = {
#include "spv/spill_80.inc"
};
static const uint32_t spv_n96[]  = {
#include "spv/spill_96.inc"
};
static const uint32_t spv_n112[] = {
#include "spv/spill_112.inc"
};
static const uint32_t spv_n128[] = {
#include "spv/spill_128.inc"
};
static const uint32_t spv_ra88[]  = {
#include "spv/ra_88.inc"
};
static const uint32_t spv_ra96[]  = {
#include "spv/ra_96.inc"
};
static const uint32_t spv_ra108[] = {
#include "spv/ra_108.inc"
};
static const uint32_t spv_ra120[] = {
#include "spv/ra_120.inc"
};
static const uint32_t spv_ra136[] = {
#include "spv/ra_136.inc"
};
static const uint32_t spv_ra152[] = {
#include "spv/ra_152.inc"
};
static const uint32_t spv_ra168[] = {
#include "spv/ra_168.inc"
};
static const uint32_t spv_ra184[] = {
#include "spv/ra_184.inc"
};
static const uint32_t spv_ra200[] = {
#include "spv/ra_200.inc"
};

#define T(x) VK_STRUCTURE_TYPE_##x
#define CHECK(x) do { VkResult r_ = (x); if (r_) { fprintf(stderr, "%s: Vulkan error %d\n", #x, r_); exit(1); } } while (0)
#define REFUSE(fmt, ...) do { fprintf(stderr, fmt "\n", ##__VA_ARGS__); exit(SPILL_REFUSED); } while (0)

typedef struct {
    PFN_vkGetInstanceProcAddr GetInstanceProcAddr;
    PFN_vkCreateInstance CreateInstance;
    PFN_vkDestroyInstance DestroyInstance;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceFormatProperties GetPhysicalDeviceFormatProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
    PFN_vkCreateDevice CreateDevice;
    PFN_vkGetDeviceProcAddr GetDeviceProcAddr;
    PFN_vkDestroyDevice DestroyDevice;
    PFN_vkGetDeviceQueue GetDeviceQueue;
    PFN_vkCreateBuffer CreateBuffer;
    PFN_vkDestroyBuffer DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
    PFN_vkAllocateMemory AllocateMemory;
    PFN_vkFreeMemory FreeMemory;
    PFN_vkBindBufferMemory BindBufferMemory;
    PFN_vkCreateImage CreateImage;
    PFN_vkDestroyImage DestroyImage;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements;
    PFN_vkBindImageMemory BindImageMemory;
    PFN_vkCreateImageView CreateImageView;
    PFN_vkDestroyImageView DestroyImageView;
    PFN_vkCreateSampler CreateSampler;
    PFN_vkDestroySampler DestroySampler;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier;
    PFN_vkCmdCopyBufferToImage CmdCopyBufferToImage;
    PFN_vkMapMemory MapMemory;
    PFN_vkUnmapMemory UnmapMemory;
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout CreatePipelineLayout;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout;
    PFN_vkCreateDescriptorPool CreateDescriptorPool;
    PFN_vkDestroyDescriptorPool DestroyDescriptorPool;
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets UpdateDescriptorSets;
    PFN_vkCreateCommandPool CreateCommandPool;
    PFN_vkDestroyCommandPool DestroyCommandPool;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers;
    PFN_vkCreateQueryPool CreateQueryPool;
    PFN_vkDestroyQueryPool DestroyQueryPool;
    PFN_vkCreateFence CreateFence;
    PFN_vkDestroyFence DestroyFence;
    PFN_vkCreateShaderModule CreateShaderModule;
    PFN_vkDestroyShaderModule DestroyShaderModule;
    PFN_vkCreateComputePipelines CreateComputePipelines;
    PFN_vkCreateGraphicsPipelines CreateGraphicsPipelines;
    PFN_vkDestroyPipeline DestroyPipeline;
    PFN_vkCreateRenderPass CreateRenderPass;
    PFN_vkDestroyRenderPass DestroyRenderPass;
    PFN_vkCreateFramebuffer CreateFramebuffer;
    PFN_vkDestroyFramebuffer DestroyFramebuffer;
    PFN_vkCmdBeginRenderPass CmdBeginRenderPass;
    PFN_vkCmdEndRenderPass CmdEndRenderPass;
    PFN_vkCmdSetViewport CmdSetViewport;
    PFN_vkCmdSetScissor CmdSetScissor;
    PFN_vkCmdBindVertexBuffers CmdBindVertexBuffers;
    PFN_vkCmdDraw CmdDraw;
    PFN_vkCmdDrawIndirect CmdDrawIndirect;
    PFN_vkResetCommandBuffer ResetCommandBuffer;
    PFN_vkBeginCommandBuffer BeginCommandBuffer;
    PFN_vkEndCommandBuffer EndCommandBuffer;
    PFN_vkCmdResetQueryPool CmdResetQueryPool;
    PFN_vkCmdWriteTimestamp CmdWriteTimestamp;
    PFN_vkCmdBindPipeline CmdBindPipeline;
    PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets;
    PFN_vkCmdPushConstants CmdPushConstants;
    PFN_vkCmdDispatch CmdDispatch;
    PFN_vkQueueSubmit QueueSubmit;
    PFN_vkWaitForFences WaitForFences;
    PFN_vkResetFences ResetFences;
    PFN_vkGetQueryPoolResults GetQueryPoolResults;
    PFN_vkGetPipelineExecutablePropertiesKHR GetPipelineExecutablePropertiesKHR;
    PFN_vkGetPipelineExecutableStatisticsKHR GetPipelineExecutableStatisticsKHR;
    PFN_vkGetBufferDeviceAddress GetBufferDeviceAddress;
    PFN_vkCreateAccelerationStructureKHR CreateAccelerationStructureKHR;
    PFN_vkDestroyAccelerationStructureKHR DestroyAccelerationStructureKHR;
    PFN_vkGetAccelerationStructureBuildSizesKHR GetAccelerationStructureBuildSizesKHR;
    PFN_vkCmdBuildAccelerationStructuresKHR CmdBuildAccelerationStructuresKHR;
    PFN_vkGetAccelerationStructureDeviceAddressKHR GetAccelerationStructureDeviceAddressKHR;
} VkApi;

static VkApi vk;

#define LOAD_INST(inst, fn) do { \
    vk.fn = (PFN_vk##fn)vk.GetInstanceProcAddr(inst, "vk" #fn); \
    if (!vk.fn) REFUSE("libvulkan.so.1 missing vk%s", #fn); \
} while (0)

#define LOAD_DEV(dev, fn) do { \
    vk.fn = (PFN_vk##fn)vk.GetDeviceProcAddr(dev, "vk" #fn); \
    if (!vk.fn) REFUSE("Vulkan device missing vk%s", #fn); \
} while (0)

typedef struct {
    const char *test;
    int live_n;
    const uint32_t *code;
    size_t size;
} Variant;

static const Variant VARIANTS[] = {
    {"spill",    8,   spv_n8,    sizeof spv_n8},
    {"spill",    24,  spv_n24,   sizeof spv_n24},
    {"spill",    48,  spv_n48,   sizeof spv_n48},
    {"spill",    64,  spv_n64,   sizeof spv_n64},
    {"spill",    80,  spv_n80,   sizeof spv_n80},
    {"spill",    96,  spv_n96,   sizeof spv_n96},
    {"spill",    112, spv_n112,  sizeof spv_n112},
    {"spill",    128, spv_n128,  sizeof spv_n128},
    {"spill_ra", 88,  spv_ra88,  sizeof spv_ra88},
    {"spill_ra", 96,  spv_ra96,  sizeof spv_ra96},
    {"spill_ra", 108, spv_ra108, sizeof spv_ra108},
    {"spill_ra", 120, spv_ra120, sizeof spv_ra120},
    {"spill_ra", 136, spv_ra136, sizeof spv_ra136},
    {"spill_ra", 152, spv_ra152, sizeof spv_ra152},
    {"spill_ra", 168, spv_ra168, sizeof spv_ra168},
    {"spill_ra", 184, spv_ra184, sizeof spv_ra184},
    {"spill_ra", 200, spv_ra200, sizeof spv_ra200},
};

static int cmp_d(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}

static uint32_t find_mem(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkFlags want) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & want) == want) return i;
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
        if (bits & (1u << i)) return i;
    exit(4);
}

static VkBuffer make_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp, VkDeviceSize sz) {
    VkBuffer b = 0; VkMemoryRequirements r = {0}; VkDeviceMemory m = 0;
    CHECK(vk.CreateBuffer(dev, &(VkBufferCreateInfo){T(BUFFER_CREATE_INFO), .size = sz, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT}, 0, &b));
    vk.GetBufferMemoryRequirements(dev, b, &r);
    CHECK(vk.AllocateMemory(dev, &(VkMemoryAllocateInfo){T(MEMORY_ALLOCATE_INFO), .allocationSize = r.size,
        .memoryTypeIndex = find_mem(mp, r.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)}, 0, &m));
    CHECK(vk.BindBufferMemory(dev, b, m, 0));
    float *p = 0;
    CHECK(vk.MapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, (void **)&p));
    for (size_t i = 0; i < sz / 4; i++) p[i] = 0.25f + (float)(i & 255) * 0.003f;
    vk.UnmapMemory(dev, m);
    return b;
}

typedef struct {
    int instrs, alu, code_size, gprs, scratch, threads, loops, spills, fills;
} PipeStats;

static PipeStats query_stats(VkDevice dev, VkPipeline pipe) {
    PipeStats s = {0};
    if (!vk.GetPipelineExecutablePropertiesKHR || !vk.GetPipelineExecutableStatisticsKHR) return s;
    VkPipelineInfoKHR pi = {T(PIPELINE_INFO_KHR), .pipeline = pipe};
    uint32_t ne = 8; VkPipelineExecutablePropertiesKHR props[8];
    for (int i = 0; i < 8; i++) props[i] = (VkPipelineExecutablePropertiesKHR){T(PIPELINE_EXECUTABLE_PROPERTIES_KHR)};
    if (vk.GetPipelineExecutablePropertiesKHR(dev, &pi, &ne, props) != VK_SUCCESS || ne == 0) return s;
    VkPipelineExecutableInfoKHR ei = {T(PIPELINE_EXECUTABLE_INFO_KHR), .pipeline = pipe, .executableIndex = 0};
    uint32_t ns = 64; VkPipelineExecutableStatisticKHR stats[64];
    for (int i = 0; i < 64; i++) stats[i] = (VkPipelineExecutableStatisticKHR){T(PIPELINE_EXECUTABLE_STATISTIC_KHR)};
    if (vk.GetPipelineExecutableStatisticsKHR(dev, &ei, &ns, stats) != VK_SUCCESS) return s;
    for (uint32_t i = 0; i < ns; i++) {
        int v = (stats[i].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) ? (int)stats[i].value.i64
              : (stats[i].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) ? (int)stats[i].value.u64 : 0;
        const char *n = stats[i].name;
        if (!strcmp(n, "Instructions")) s.instrs = v;
        else if (!strcmp(n, "ALU")) s.alu = v;
        else if (!strcmp(n, "Code size")) s.code_size = v;
        else if (!strcmp(n, "GPRs")) s.gprs = v;
        else if (!strcmp(n, "Scratch")) s.scratch = v;
        else if (!strcmp(n, "Threads")) s.threads = v;
        else if (!strcmp(n, "Loops")) s.loops = v;
        else if (!strcmp(n, "Spills")) s.spills = v;
        else if (!strcmp(n, "Fills")) s.fills = v;
    }
    return s;
}

static void print_json_str(const char *s) {
    putchar('"');
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') printf("\\%c", *s);
        else if ((unsigned char)*s >= 32 && (unsigned char)*s < 127) putchar(*s);
        else putchar('?');
    }
    putchar('"');
}

#include "tex_probe.h"
#include "occ_probe.h"
#include "gfx_probe.h"
#include "rt_probe.h"
#include "render_micro_probe.h"

int main(int argc, char **argv) {
    const char *chip = "unknown";
    const char *suite = "spill";
    bool driver_info_only = false;
    int iters = -1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--chip") && i + 1 < argc) chip = argv[++i];
        else if (!strcmp(argv[i], "--suite") && i + 1 < argc) suite = argv[++i];
        else if (!strcmp(argv[i], "--driver-info")) driver_info_only = true;
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
    }
    if (strcmp(suite, "spill") && strcmp(suite, "tex") && strcmp(suite, "occ") && strcmp(suite, "gfx")
        && strcmp(suite, "rt") && strcmp(suite, "render_micro")) {
        fprintf(stderr, "unknown --suite %s (expected spill, tex, occ, gfx, rt, or render_micro)\n", suite);
        return 2;
    }
    if (iters < 0) iters = !strcmp(suite, "occ") ? 9
        : (!strcmp(suite, "tex") || !strcmp(suite, "gfx") || !strcmp(suite, "rt") || !strcmp(suite, "render_micro")) ? 11 : 15;
    if (iters < 3) iters = 3;
    if (iters > 64) iters = 64;

    void *lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) REFUSE("no Vulkan loader (libvulkan.so.1 not found)");
    vk.GetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
    if (!vk.GetInstanceProcAddr) REFUSE("libvulkan.so.1 missing vkGetInstanceProcAddr");
    LOAD_INST(NULL, CreateInstance);

    VkInstance inst = NULL;
    VkResult vr = vk.CreateInstance(&(VkInstanceCreateInfo){T(INSTANCE_CREATE_INFO),
        .pApplicationInfo = &(VkApplicationInfo){T(APPLICATION_INFO), .apiVersion = VK_API_VERSION_1_3}}, 0, &inst);
    if (vr != VK_SUCCESS) REFUSE("Vulkan 1.3 instance unavailable (error %d)", vr);

    LOAD_INST(inst, DestroyInstance);
    LOAD_INST(inst, EnumeratePhysicalDevices);
    LOAD_INST(inst, GetPhysicalDeviceProperties);
    vk.GetPhysicalDeviceProperties2 = (PFN_vkGetPhysicalDeviceProperties2)vk.GetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2");
    vk.GetPhysicalDeviceFeatures2 = (PFN_vkGetPhysicalDeviceFeatures2)vk.GetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures2");
    vk.GetPhysicalDeviceFormatProperties = (PFN_vkGetPhysicalDeviceFormatProperties)vk.GetInstanceProcAddr(inst, "vkGetPhysicalDeviceFormatProperties");
    LOAD_INST(inst, GetPhysicalDeviceMemoryProperties);
    LOAD_INST(inst, GetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(inst, EnumerateDeviceExtensionProperties);
    LOAD_INST(inst, CreateDevice);
    LOAD_INST(inst, GetDeviceProcAddr);

    uint32_t ndev = 0;
    vr = vk.EnumeratePhysicalDevices(inst, &ndev, NULL);
    if (vr != VK_SUCCESS || ndev == 0) REFUSE("no Vulkan physical device found");
    VkPhysicalDevice pds[16];
    if (ndev > 16) ndev = 16;
    CHECK(vk.EnumeratePhysicalDevices(inst, &ndev, pds));

    /* Prefer an Apple GPU (vendor 0x106b) if multiple devices exist (e.g., llvmpipe). */
    VkPhysicalDevice pd = NULL;
    VkPhysicalDeviceProperties pr = {0};
    for (uint32_t i = 0; i < ndev; i++) {
        VkPhysicalDeviceProperties p = {0};
        vk.GetPhysicalDeviceProperties(pds[i], &p);
        if (p.vendorID == 0x106b) { pd = pds[i]; pr = p; break; }
        if (!pd && p.deviceType != 4 /* not CPU/llvmpipe */) { pd = pds[i]; pr = p; }
    }
    if (!pd) REFUSE("no hardware Vulkan GPU found (only software rasterizer)");
    VkPhysicalDeviceDriverProperties drv = {T(PHYSICAL_DEVICE_DRIVER_PROPERTIES)};
    if (vk.GetPhysicalDeviceProperties2 && pr.apiVersion >= ((1u << 22) | (2u << 12))) {
        VkPhysicalDeviceProperties2 p2 = {T(PHYSICAL_DEVICE_PROPERTIES_2), .pNext = &drv};
        vk.GetPhysicalDeviceProperties2(pd, &p2);
        drv.driverName[VK_MAX_DRIVER_NAME_SIZE - 1] = 0;
        drv.driverInfo[VK_MAX_DRIVER_INFO_SIZE - 1] = 0;
    }
    if (driver_info_only) {
        printf("DRIVER_NAME\t%s\nDRIVER_INFO\t%s\n", drv.driverName, drv.driverInfo);
        vk.DestroyInstance(inst, 0);
        return 0;
    }
    if (pr.limits.timestampPeriod <= 0.0f) REFUSE("Vulkan device does not report timestampPeriod");

    uint32_t qfc = 0;
    vk.GetPhysicalDeviceQueueFamilyProperties(pd, &qfc, NULL);
    VkQueueFamilyProperties qfs[16];
    if (qfc > 16) qfc = 16;
    vk.GetPhysicalDeviceQueueFamilyProperties(pd, &qfc, qfs);
    uint32_t qfam = UINT32_MAX;
    VkFlags need_q = (!strcmp(suite, "gfx") || !strcmp(suite, "render_micro")) ? VK_QUEUE_GRAPHICS_BIT : VK_QUEUE_COMPUTE_BIT;
    for (uint32_t i = 0; i < qfc; i++) {
        if ((qfs[i].queueFlags & need_q) && qfs[i].timestampValidBits > 0) { qfam = i; break; }
    }
    if (qfam == UINT32_MAX) REFUSE("no %s queue with timestamp support", (need_q == VK_QUEUE_GRAPHICS_BIT) ? "graphics" : "compute");

    VkPhysicalDeviceMemoryProperties mp = {0};
    vk.GetPhysicalDeviceMemoryProperties(pd, &mp);

    /* Query available device extensions. */
    uint32_t ext_n = 0;
    bool has_pep = false, has_as = false, has_rq = false, has_dh = false, has_bda_ext = false;
    if (vk.EnumerateDeviceExtensionProperties(pd, NULL, &ext_n, NULL) == VK_SUCCESS && ext_n > 0) {
        VkExtensionProperties *exts_avail = calloc(ext_n, sizeof *exts_avail);
        if (exts_avail && vk.EnumerateDeviceExtensionProperties(pd, NULL, &ext_n, exts_avail) == VK_SUCCESS) {
            for (uint32_t i = 0; i < ext_n; i++) {
                const char *en = exts_avail[i].extensionName;
                if (!strcmp(en, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) has_pep = true;
                else if (!strcmp(en, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)) has_as = true;
                else if (!strcmp(en, VK_KHR_RAY_QUERY_EXTENSION_NAME)) has_rq = true;
                else if (!strcmp(en, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) has_dh = true;
                else if (!strcmp(en, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)) has_bda_ext = true;
            }
        }
        free(exts_avail);
    }

    const bool is_rt = !strcmp(suite, "rt");
    uint32_t rt_scratch_align = 256u;
    const char *exts[8];
    uint32_t en_cnt = 0;
    VkPhysicalDeviceVulkan12Features en_f12 = {
        T(PHYSICAL_DEVICE_VULKAN_1_2_FEATURES), .bufferDeviceAddress = VK_TRUE
    };
    VkPhysicalDeviceAccelerationStructureFeaturesKHR en_fas = {
        T(PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR), .pNext = &en_f12, .accelerationStructure = VK_TRUE
    };
    VkPhysicalDeviceRayQueryFeaturesKHR en_frq = {
        T(PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR), .pNext = &en_fas, .rayQuery = VK_TRUE
    };
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep = {
        T(PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR), .pipelineExecutableInfo = VK_TRUE
    };
    void *dev_pnext = NULL;

    if (is_rt) {
        bool has_bda = has_bda_ext || pr.apiVersion >= VK_API_VERSION_1_2;
        if (!has_as || !has_rq || !has_dh || !has_bda || !vk.GetPhysicalDeviceFeatures2) {
            rt_emit_skip(chip, &pr, &drv, has_as, has_rq, has_dh, has_bda);
            vk.DestroyInstance(inst, 0);
            return 0;
        }
        VkPhysicalDeviceVulkan12Features f12 = {T(PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR fas = {
            T(PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR), .pNext = &f12
        };
        VkPhysicalDeviceRayQueryFeaturesKHR frq = {
            T(PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR), .pNext = &fas
        };
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR fpep = {
            T(PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR), .pNext = &frq
        };
        VkPhysicalDeviceFeatures2 f2 = {
            T(PHYSICAL_DEVICE_FEATURES_2), .pNext = has_pep ? (void *)&fpep : (void *)&frq
        };
        vk.GetPhysicalDeviceFeatures2(pd, &f2);
        if (!fas.accelerationStructure || !frq.rayQuery || !f12.bufferDeviceAddress) {
            rt_emit_skip(chip, &pr, &drv, fas.accelerationStructure, frq.rayQuery, has_dh, f12.bufferDeviceAddress);
            vk.DestroyInstance(inst, 0);
            return 0;
        }
        has_pep = has_pep && fpep.pipelineExecutableInfo;
        if (vk.GetPhysicalDeviceProperties2) {
            VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props = {
                T(PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR)
            };
            VkPhysicalDeviceProperties2 pr2 = {T(PHYSICAL_DEVICE_PROPERTIES_2), .pNext = &as_props};
            vk.GetPhysicalDeviceProperties2(pd, &pr2);
            if (as_props.minAccelerationStructureScratchOffsetAlignment)
                rt_scratch_align = as_props.minAccelerationStructureScratchOffsetAlignment;
        }
        exts[en_cnt++] = VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME;
        exts[en_cnt++] = VK_KHR_RAY_QUERY_EXTENSION_NAME;
        exts[en_cnt++] = VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME;
        if (pr.apiVersion < VK_API_VERSION_1_2 && has_bda_ext)
            exts[en_cnt++] = VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME;
        if (has_pep) {
            exts[en_cnt++] = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
            pep.pNext = &en_frq;
            dev_pnext = &pep;
        } else {
            dev_pnext = &en_frq;
        }
    } else if (has_pep) {
        exts[en_cnt++] = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
        dev_pnext = &pep;
    }

    VkDevice dev = NULL;
    float prio = 1.0f;
    vr = vk.CreateDevice(pd, &(VkDeviceCreateInfo){T(DEVICE_CREATE_INFO),
        .pNext = dev_pnext,
        .enabledExtensionCount = en_cnt,
        .ppEnabledExtensionNames = en_cnt ? exts : NULL,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){T(DEVICE_QUEUE_CREATE_INFO), .queueFamilyIndex = qfam, .queueCount = 1, .pQueuePriorities = &prio}}, 0, &dev);
    if (vr != VK_SUCCESS) REFUSE("Vulkan device creation failed (error %d)", vr);

    LOAD_DEV(dev, DestroyDevice);
    LOAD_DEV(dev, GetDeviceQueue);
    LOAD_DEV(dev, CreateBuffer);
    LOAD_DEV(dev, GetBufferMemoryRequirements);
    LOAD_DEV(dev, AllocateMemory);
    LOAD_DEV(dev, BindBufferMemory);
    LOAD_DEV(dev, MapMemory);
    LOAD_DEV(dev, UnmapMemory);
    LOAD_DEV(dev, CreateDescriptorSetLayout);
    LOAD_DEV(dev, CreatePipelineLayout);
    LOAD_DEV(dev, CreateDescriptorPool);
    LOAD_DEV(dev, AllocateDescriptorSets);
    LOAD_DEV(dev, UpdateDescriptorSets);
    LOAD_DEV(dev, CreateCommandPool);
    LOAD_DEV(dev, DestroyCommandPool);
    LOAD_DEV(dev, AllocateCommandBuffers);
    LOAD_DEV(dev, CreateQueryPool);
    LOAD_DEV(dev, DestroyQueryPool);
    LOAD_DEV(dev, CreateFence);
    LOAD_DEV(dev, DestroyFence);
    LOAD_DEV(dev, CreateShaderModule);
    LOAD_DEV(dev, DestroyShaderModule);
    LOAD_DEV(dev, CreateComputePipelines);
    LOAD_DEV(dev, DestroyPipeline);
    LOAD_DEV(dev, ResetCommandBuffer);
    LOAD_DEV(dev, BeginCommandBuffer);
    LOAD_DEV(dev, EndCommandBuffer);
    LOAD_DEV(dev, CmdResetQueryPool);
    LOAD_DEV(dev, CmdWriteTimestamp);
    LOAD_DEV(dev, CmdBindPipeline);
    LOAD_DEV(dev, CmdBindDescriptorSets);
    LOAD_DEV(dev, CmdPushConstants);
    LOAD_DEV(dev, CmdDispatch);
    LOAD_DEV(dev, QueueSubmit);
    LOAD_DEV(dev, WaitForFences);
    LOAD_DEV(dev, ResetFences);
    LOAD_DEV(dev, GetQueryPoolResults);
    if (has_pep) {
        vk.GetPipelineExecutablePropertiesKHR = (PFN_vkGetPipelineExecutablePropertiesKHR)vk.GetDeviceProcAddr(dev, "vkGetPipelineExecutablePropertiesKHR");
        vk.GetPipelineExecutableStatisticsKHR = (PFN_vkGetPipelineExecutableStatisticsKHR)vk.GetDeviceProcAddr(dev, "vkGetPipelineExecutableStatisticsKHR");
    }

    VkQueue q = NULL; vk.GetDeviceQueue(dev, qfam, 0, &q);
    double period = pr.limits.timestampPeriod;

    VkCommandPool cp = 0; VkCommandBuffer cb = NULL; VkQueryPool qp = 0; VkFence fen = 0;
    CHECK(vk.CreateCommandPool(dev, &(VkCommandPoolCreateInfo){T(COMMAND_POOL_CREATE_INFO), .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qfam}, 0, &cp));
    CHECK(vk.AllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){T(COMMAND_BUFFER_ALLOCATE_INFO), .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1}, &cb));
    CHECK(vk.CreateQueryPool(dev, &(VkQueryPoolCreateInfo){T(QUERY_POOL_CREATE_INFO), .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2}, 0, &qp));
    CHECK(vk.CreateFence(dev, &(VkFenceCreateInfo){T(FENCE_CREATE_INFO)}, 0, &fen));

    if (!strcmp(suite, "tex") || !strcmp(suite, "occ") || !strcmp(suite, "gfx")
        || !strcmp(suite, "rt") || !strcmp(suite, "render_micro")) {
        if (!strcmp(suite, "tex")) run_tex_suite(dev, &pr, &drv, &mp, q, cb, qp, fen, has_pep, chip, iters);
        else if (!strcmp(suite, "occ")) run_occ_suite(dev, &pr, &drv, &mp, q, cb, qp, fen, has_pep, chip, iters);
        else if (!strcmp(suite, "gfx")) run_gfx_suite(dev, &pr, &drv, &mp, q, cb, qp, fen, has_pep, chip, iters);
        else if (!strcmp(suite, "rt")) run_rt_suite(dev, &pr, &drv, &mp, q, cb, qp, fen, has_pep, rt_scratch_align, chip, iters);
        else run_render_micro_suite(dev, pd, &pr, &drv, &mp, q, cb, qp, fen, has_pep, chip, iters);
        vk.DestroyFence(dev, fen, 0);
        vk.DestroyQueryPool(dev, qp, 0);
        vk.DestroyCommandPool(dev, cp, 0);
        vk.DestroyDevice(dev, 0);
        vk.DestroyInstance(inst, 0);
        return 0;
    }

    VkDescriptorSetLayoutBinding bs[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayout dsl = 0; VkPipelineLayout pl = 0; VkDescriptorPool dp = 0; VkDescriptorSet ds = 0;
    CHECK(vk.CreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){T(DESCRIPTOR_SET_LAYOUT_CREATE_INFO), .bindingCount = 2, .pBindings = bs}, 0, &dsl));
    CHECK(vk.CreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){T(PIPELINE_LAYOUT_CREATE_INFO),
        .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1,
        .pPushConstantRanges = &(VkPushConstantRange){VK_SHADER_STAGE_COMPUTE_BIT, 0, 16}}, 0, &pl));
    CHECK(vk.CreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){T(DESCRIPTOR_POOL_CREATE_INFO), .maxSets = 1, .poolSizeCount = 1,
        .pPoolSizes = &(VkDescriptorPoolSize){VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}}, 0, &dp));
    CHECK(vk.AllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){T(DESCRIPTOR_SET_ALLOCATE_INFO), .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl}, &ds));
    VkBuffer bin = make_buf(dev, &mp, 262144);
    VkBuffer bout = make_buf(dev, &mp, 262144);
    VkDescriptorBufferInfo bi[2] = {{bin, 0, VK_WHOLE_SIZE}, {bout, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet ws[2] = {
        {T(WRITE_DESCRIPTOR_SET), .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[0]},
        {T(WRITE_DESCRIPTOR_SET), .dstSet = ds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[1]},
    };
    vk.UpdateDescriptorSets(dev, 2, ws, 0, 0);

    static const struct { uint32_t w, h, rounds; } GRIDS[] = {
        {1920, 1080, 4},
        {1920, 1080, 1},
        {1024, 1024, 4},
        {256, 256, 4},
    };

    const size_t nvar = sizeof VARIANTS / sizeof *VARIANTS;
    VkShaderModule sms[32];
    VkPipeline pipes[32];
    PipeStats pstats[32];
    for (size_t vi = 0; vi < nvar; vi++) {
        vr = vk.CreateShaderModule(dev, &(VkShaderModuleCreateInfo){T(SHADER_MODULE_CREATE_INFO), .codeSize = VARIANTS[vi].size, .pCode = VARIANTS[vi].code}, 0, &sms[vi]);
        if (vr != VK_SUCCESS) REFUSE("Vulkan shader module creation failed (error %d)", vr);
        vr = vk.CreateComputePipelines(dev, 0, 1, &(VkComputePipelineCreateInfo){T(COMPUTE_PIPELINE_CREATE_INFO),
            .flags = has_pep ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u,
            .stage = {T(PIPELINE_SHADER_STAGE_CREATE_INFO), .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sms[vi], .pName = "main"},
            .layout = pl}, 0, &pipes[vi]);
        if (vr != VK_SUCCESS) REFUSE("Vulkan compute pipeline creation failed (error %d)", vr);
        pstats[vi] = query_stats(dev, pipes[vi]);
    }

    /* Warm up GPU P-state with 8 heavy dispatches before recording timestamps. */
    for (int w = 0; w < 8; w++) {
        uint32_t pc[4] = {1920, 1080, 4, 65535};
        CHECK(vk.ResetCommandBuffer(cb, 0));
        CHECK(vk.BeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){T(COMMAND_BUFFER_BEGIN_INFO)}));
        vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[4]);
        vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, 0);
        vk.CmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
        vk.CmdDispatch(cb, (1920 + 7) / 8, (1080 + 7) / 8, 1);
        CHECK(vk.EndCommandBuffer(cb));
        CHECK(vk.QueueSubmit(q, 1, &(VkSubmitInfo){T(SUBMIT_INFO), .commandBufferCount = 1, .pCommandBuffers = &cb}, fen));
        CHECK(vk.WaitForFences(dev, 1, &fen, 1, 10000000000ull));
        CHECK(vk.ResetFences(dev, 1, &fen));
    }

    for (size_t vi = 0; vi < nvar; vi++) {
        VkPipeline pipe = pipes[vi];
        PipeStats st = pstats[vi];

        for (size_t gi = 0; gi < sizeof GRIDS / sizeof *GRIDS; gi++) {
            uint32_t pc[4] = {GRIDS[gi].w, GRIDS[gi].h, GRIDS[gi].rounds, 65535};
            double vals[64];
            for (int it = -4; it < iters; it++) {
                CHECK(vk.ResetCommandBuffer(cb, 0));
                CHECK(vk.BeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){T(COMMAND_BUFFER_BEGIN_INFO)}));
                vk.CmdResetQueryPool(cb, qp, 0, 2);
                vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
                vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, 0);
                vk.CmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
                vk.CmdDispatch(cb, (GRIDS[gi].w + 7) / 8, (GRIDS[gi].h + 7) / 8, 1);
                vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
                CHECK(vk.EndCommandBuffer(cb));
                CHECK(vk.QueueSubmit(q, 1, &(VkSubmitInfo){T(SUBMIT_INFO), .commandBufferCount = 1, .pCommandBuffers = &cb}, fen));
                CHECK(vk.WaitForFences(dev, 1, &fen, 1, 10000000000ull));
                CHECK(vk.ResetFences(dev, 1, &fen));
                uint64_t ts[2] = {0, 0};
                CHECK(vk.GetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                if (it >= 0) vals[it] = (double)(ts[1] - ts[0]) * period * 1e-3; /* us */
            }
            qsort(vals, (size_t)iters, sizeof *vals, cmp_d);
            double med = vals[iters / 2], q1 = vals[iters / 4], q3 = vals[(iters * 3) / 4];
            double spread = q1 > 0 ? q3 / q1 : 1.0;
            printf("{\"test\":\"%s\",\"chip\":", VARIANTS[vi].test);
            print_json_str(chip);
            printf(",\"gpu\":");
            print_json_str(pr.deviceName);
            printf(",\"driver_name\":");
            print_json_str(drv.driverName);
            printf(",\"driver_info\":");
            print_json_str(drv.driverInfo);
            printf(",\"driver_version\":%u,\"live_n\":%d,\"w\":%u,\"h\":%u,\"rounds\":%u,"
                   "\"instrs\":%d,\"alu\":%d,\"code_size\":%d,\"gprs\":%d,\"scratch\":%d,\"threads\":%d,"
                   "\"loops\":%d,\"spills\":%d,\"fills\":%d,\"us_med\":%.2f,\"us_q1\":%.2f,\"us_q3\":%.2f,\"spread\":%.3f}\n",
                   pr.driverVersion, VARIANTS[vi].live_n, GRIDS[gi].w, GRIDS[gi].h, GRIDS[gi].rounds,
                   st.instrs, st.alu, st.code_size, st.gprs, st.scratch, st.threads,
                   st.loops, st.spills, st.fills, med, q1, q3, spread);
            fflush(stdout);
        }
    }
    for (size_t vi = 0; vi < nvar; vi++) {
        vk.DestroyPipeline(dev, pipes[vi], 0);
        vk.DestroyShaderModule(dev, sms[vi], 0);
    }
    vk.DestroyDevice(dev, 0);
    vk.DestroyInstance(inst, 0);
    return 0;
}
