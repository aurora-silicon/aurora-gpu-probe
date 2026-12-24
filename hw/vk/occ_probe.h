/* Register-occupancy latency-hiding Vulkan calibration suite (--suite occ) for aurora-gpu-spill.
 * Included by hw/vk/spill.c after tex_probe.h; shares VkApi, PipeStats, query_stats(),
 * tex_make_buf(), tex_make_image(), tex_destroy_image(), and print_json_str().
 * Sweeps zero-spill occupancy tiers (1024 -> 832 -> 768 -> 640 -> 512 -> 384 threads/core on AGX3)
 * across pure FP32 ALU, L2/DRAM 2D textureLod (batch=4 & batch=1), and L2/DRAM pointer-chase SSBO.
 * Uses a 16 MiB strip staging buffer and frees the 64 MiB texture before allocating the 64 MiB SSBO
 * to keep peak memory under ~85 MiB on 8 GB Macs. */
#ifndef OCC_PROBE_H
#define OCC_PROBE_H

static const uint32_t spv_occ_alu_t1024[]     = {
#include "spv/occ_alu_t1024.inc"
};
static const uint32_t spv_occ_alu_t832[]      = {
#include "spv/occ_alu_t832.inc"
};
static const uint32_t spv_occ_alu_t768[]      = {
#include "spv/occ_alu_t768.inc"
};
static const uint32_t spv_occ_alu_t640[]      = {
#include "spv/occ_alu_t640.inc"
};
static const uint32_t spv_occ_alu_t512[]      = {
#include "spv/occ_alu_t512.inc"
};
static const uint32_t spv_occ_alu_t384[]      = {
#include "spv/occ_alu_t384.inc"
};
static const uint32_t spv_occ_tex_b4_t1024[]  = {
#include "spv/occ_tex_b4_t1024.inc"
};
static const uint32_t spv_occ_tex_b4_t832[]   = {
#include "spv/occ_tex_b4_t832.inc"
};
static const uint32_t spv_occ_tex_b4_t768[]   = {
#include "spv/occ_tex_b4_t768.inc"
};
static const uint32_t spv_occ_tex_b4_t640[]   = {
#include "spv/occ_tex_b4_t640.inc"
};
static const uint32_t spv_occ_tex_b4_t512[]   = {
#include "spv/occ_tex_b4_t512.inc"
};
static const uint32_t spv_occ_tex_b4_t384[]   = {
#include "spv/occ_tex_b4_t384.inc"
};
static const uint32_t spv_occ_tex_b1_t1024[]  = {
#include "spv/occ_tex_b1_t1024.inc"
};
static const uint32_t spv_occ_tex_b1_t832[]   = {
#include "spv/occ_tex_b1_t832.inc"
};
static const uint32_t spv_occ_tex_b1_t768[]   = {
#include "spv/occ_tex_b1_t768.inc"
};
static const uint32_t spv_occ_tex_b1_t640[]   = {
#include "spv/occ_tex_b1_t640.inc"
};
static const uint32_t spv_occ_tex_b1_t512[]   = {
#include "spv/occ_tex_b1_t512.inc"
};
static const uint32_t spv_occ_tex_b1_t384[]   = {
#include "spv/occ_tex_b1_t384.inc"
};
static const uint32_t spv_occ_ssbo_b1_t1024[] = {
#include "spv/occ_ssbo_b1_t1024.inc"
};
static const uint32_t spv_occ_ssbo_b1_t832[]  = {
#include "spv/occ_ssbo_b1_t832.inc"
};
static const uint32_t spv_occ_ssbo_b1_t768[]  = {
#include "spv/occ_ssbo_b1_t768.inc"
};
static const uint32_t spv_occ_ssbo_b1_t640[]  = {
#include "spv/occ_ssbo_b1_t640.inc"
};
static const uint32_t spv_occ_ssbo_b1_t512[]  = {
#include "spv/occ_ssbo_b1_t512.inc"
};
static const uint32_t spv_occ_ssbo_b1_t384[]  = {
#include "spv/occ_ssbo_b1_t384.inc"
};

typedef struct {
    uint32_t w, h, rounds, inner, mask, line_mask;
    float wg_step_x, wg_step_y, inv_dim, du, dv, k1, k2;
    uint32_t pad;
} OccPC;

typedef struct {
    VkShaderModule sm;
    VkPipeline pipe;
    PipeStats st;
} OccCompiled;

static uint32_t occ_find_mem(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkFlags want) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & want) == want) return i;
    VkFlags fallback = want & ~VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & fallback) == fallback) return i;
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
        if (bits & (1u << i)) return i;
    REFUSE("no compatible Vulkan memory type");
}

static VkBuffer occ_make_chase_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                                   VkDeviceSize sz, VkDeviceMemory *out_mem) {
    VkBuffer b = 0; VkMemoryRequirements r = {0}; VkDeviceMemory m = 0;
    TEX_SETUP(vk.CreateBuffer(dev, &(VkBufferCreateInfo){T(BUFFER_CREATE_INFO), .size = sz,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT}, 0, &b));
    vk.GetBufferMemoryRequirements(dev, b, &r);
    TEX_SETUP(vk.AllocateMemory(dev, &(VkMemoryAllocateInfo){T(MEMORY_ALLOCATE_INFO), .allocationSize = r.size,
        .memoryTypeIndex = occ_find_mem(mp, r.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)}, 0, &m));
    TEX_SETUP(vk.BindBufferMemory(dev, b, m, 0));
    uint32_t *u = NULL;
    TEX_SETUP(vk.MapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, (void **)&u));
    /* Full-period 128 B cache-line LCG permutation; each lane reads its own lane offset within its target line. */
    uint32_t n_lines = (uint32_t)(sz / 128ull);
    uint32_t lmask = n_lines - 1u;
    for (uint32_t line = 0; line < n_lines; line++) {
        uint32_t next_line = (line * 1664525u + 1013904223u) & lmask;
        uint32_t base = line << 5u;
        uint32_t dst_base = next_line << 5u;
        for (uint32_t lane = 0; lane < 32u; lane++) u[base + lane] = dst_base | lane;
    }
    vk.UnmapMemory(dev, m);
    *out_mem = m;
    return b;
}

static OccCompiled occ_compile(VkDevice dev, VkPipelineLayout pl, const uint32_t *code, size_t size, bool has_pep) {
    OccCompiled o = {0};
    TEX_SETUP(vk.CreateShaderModule(dev, &(VkShaderModuleCreateInfo){T(SHADER_MODULE_CREATE_INFO),
        .codeSize = size, .pCode = code}, 0, &o.sm));
    TEX_SETUP(vk.CreateComputePipelines(dev, 0, 1, &(VkComputePipelineCreateInfo){T(COMPUTE_PIPELINE_CREATE_INFO),
        .flags = has_pep ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u,
        .stage = {T(PIPELINE_SHADER_STAGE_CREATE_INFO), .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = o.sm, .pName = "main"},
        .layout = pl}, 0, &o.pipe));
    o.st = query_stats(dev, o.pipe);
    return o;
}

static void occ_emit_row(const char *test, const char *chip, const VkPhysicalDeviceProperties *pr,
                         const VkPhysicalDeviceDriverProperties *drv, const char *variant,
                         const char *level, int batch, int k_live, uint32_t dim, uint32_t kib,
                         uint32_t w, uint32_t h, uint32_t rounds, uint32_t inner, uint32_t ops_per_thr,
                         const PipeStats *st, double med, double q1, double q3, double spread) {
    printf("{\"test\":\"%s\",\"chip\":", test);
    print_json_str(chip);
    printf(",\"gpu\":");
    print_json_str(pr->deviceName);
    printf(",\"driver_name\":");
    print_json_str(drv->driverName);
    printf(",\"driver_info\":");
    print_json_str(drv->driverInfo);
    printf(",\"driver_version\":%u,\"variant\":\"%s\",\"level\":\"%s\",\"batch\":%d,\"k_live\":%d,"
           "\"tex_dim\":%u,\"footprint_kib\":%u,\"w\":%u,\"h\":%u,\"rounds\":%u,\"inner\":%u,\"ops_per_thr\":%u,"
           "\"instrs\":%d,\"alu\":%d,\"code_size\":%d,\"gprs\":%d,\"scratch\":%d,\"threads\":%d,"
           "\"loops\":%d,\"spills\":%d,\"fills\":%d,\"us_med\":%.2f,\"us_q1\":%.2f,\"us_q3\":%.2f,\"spread\":%.3f}\n",
           pr->driverVersion, variant, level, batch, k_live, dim, kib, w, h, rounds, inner, ops_per_thr,
           st->instrs, st->alu, st->code_size, st->gprs, st->scratch, st->threads,
           st->loops, st->spills, st->fills, med, q1, q3, spread);
    fflush(stdout);
}

static void run_occ_suite(VkDevice dev, const VkPhysicalDeviceProperties *pr,
                          const VkPhysicalDeviceDriverProperties *drv,
                          const VkPhysicalDeviceMemoryProperties *mp,
                          VkQueue q, VkCommandBuffer cb, VkQueryPool qp, VkFence fen,
                          bool has_pep, const char *chip, int iters) {
    LOAD_DEV(dev, DestroyBuffer);
    LOAD_DEV(dev, FreeMemory);
    LOAD_DEV(dev, CreateImage);
    LOAD_DEV(dev, DestroyImage);
    LOAD_DEV(dev, GetImageMemoryRequirements);
    LOAD_DEV(dev, BindImageMemory);
    LOAD_DEV(dev, CreateImageView);
    LOAD_DEV(dev, DestroyImageView);
    LOAD_DEV(dev, CreateSampler);
    LOAD_DEV(dev, DestroySampler);
    LOAD_DEV(dev, DestroyDescriptorSetLayout);
    LOAD_DEV(dev, DestroyPipelineLayout);
    LOAD_DEV(dev, DestroyDescriptorPool);
    LOAD_DEV(dev, CmdPipelineBarrier);
    LOAD_DEV(dev, CmdCopyBufferToImage);

    VkDescriptorSetLayoutBinding b[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayout dsl = 0; VkPipelineLayout pl = 0; VkDescriptorPool dp = 0; VkDescriptorSet ds = 0;
    TEX_SETUP(vk.CreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){T(DESCRIPTOR_SET_LAYOUT_CREATE_INFO),
        .bindingCount = 3, .pBindings = b}, 0, &dsl));
    TEX_SETUP(vk.CreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){T(PIPELINE_LAYOUT_CREATE_INFO),
        .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1,
        .pPushConstantRanges = &(VkPushConstantRange){VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(OccPC)}}, 0, &pl));
    VkDescriptorPoolSize ps[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
    };
    TEX_SETUP(vk.CreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){T(DESCRIPTOR_POOL_CREATE_INFO),
        .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = ps}, 0, &dp));
    TEX_SETUP(vk.AllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){T(DESCRIPTOR_SET_ALLOCATE_INFO),
        .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl}, &ds));

    struct { const char *name; const uint32_t *code; size_t size; int k_live; OccCompiled p; } ALU_P[6] = {
        {"alu_t1024", spv_occ_alu_t1024, sizeof spv_occ_alu_t1024,  28, {0}},
        {"alu_t832",  spv_occ_alu_t832,  sizeof spv_occ_alu_t832,   48, {0}},
        {"alu_t768",  spv_occ_alu_t768,  sizeof spv_occ_alu_t768,   56, {0}},
        {"alu_t640",  spv_occ_alu_t640,  sizeof spv_occ_alu_t640,   64, {0}},
        {"alu_t512",  spv_occ_alu_t512,  sizeof spv_occ_alu_t512,   82, {0}},
        {"alu_t384",  spv_occ_alu_t384,  sizeof spv_occ_alu_t384,  108, {0}},
    };
    struct { const char *name; const uint32_t *code; size_t size; int k_live; OccCompiled p; } TEX4_P[6] = {
        {"tex_b4_t1024", spv_occ_tex_b4_t1024, sizeof spv_occ_tex_b4_t1024,  24, {0}},
        {"tex_b4_t832",  spv_occ_tex_b4_t832,  sizeof spv_occ_tex_b4_t832,   46, {0}},
        {"tex_b4_t768",  spv_occ_tex_b4_t768,  sizeof spv_occ_tex_b4_t768,   52, {0}},
        {"tex_b4_t640",  spv_occ_tex_b4_t640,  sizeof spv_occ_tex_b4_t640,   62, {0}},
        {"tex_b4_t512",  spv_occ_tex_b4_t512,  sizeof spv_occ_tex_b4_t512,   80, {0}},
        {"tex_b4_t384",  spv_occ_tex_b4_t384,  sizeof spv_occ_tex_b4_t384,  108, {0}},
    };
    struct { const char *name; const uint32_t *code; size_t size; int k_live; OccCompiled p; } TEX1_P[6] = {
        {"tex_b1_t1024", spv_occ_tex_b1_t1024, sizeof spv_occ_tex_b1_t1024,  24, {0}},
        {"tex_b1_t832",  spv_occ_tex_b1_t832,  sizeof spv_occ_tex_b1_t832,   46, {0}},
        {"tex_b1_t768",  spv_occ_tex_b1_t768,  sizeof spv_occ_tex_b1_t768,   52, {0}},
        {"tex_b1_t640",  spv_occ_tex_b1_t640,  sizeof spv_occ_tex_b1_t640,   62, {0}},
        {"tex_b1_t512",  spv_occ_tex_b1_t512,  sizeof spv_occ_tex_b1_t512,   80, {0}},
        {"tex_b1_t384",  spv_occ_tex_b1_t384,  sizeof spv_occ_tex_b1_t384,  108, {0}},
    };
    struct { const char *name; const uint32_t *code; size_t size; int k_live; OccCompiled p; } SSBO_P[6] = {
        {"ssbo_b1_t1024", spv_occ_ssbo_b1_t1024, sizeof spv_occ_ssbo_b1_t1024,  36, {0}},
        {"ssbo_b1_t832",  spv_occ_ssbo_b1_t832,  sizeof spv_occ_ssbo_b1_t832,   52, {0}},
        {"ssbo_b1_t768",  spv_occ_ssbo_b1_t768,  sizeof spv_occ_ssbo_b1_t768,   58, {0}},
        {"ssbo_b1_t640",  spv_occ_ssbo_b1_t640,  sizeof spv_occ_ssbo_b1_t640,   68, {0}},
        {"ssbo_b1_t512",  spv_occ_ssbo_b1_t512,  sizeof spv_occ_ssbo_b1_t512,   84, {0}},
        {"ssbo_b1_t384",  spv_occ_ssbo_b1_t384,  sizeof spv_occ_ssbo_b1_t384,  112, {0}},
    };

    for (int i = 0; i < 6; i++) {
        ALU_P[i].p  = occ_compile(dev, pl, ALU_P[i].code,  ALU_P[i].size,  has_pep);
        TEX4_P[i].p = occ_compile(dev, pl, TEX4_P[i].code, TEX4_P[i].size, has_pep);
        TEX1_P[i].p = occ_compile(dev, pl, TEX1_P[i].code, TEX1_P[i].size, has_pep);
        SSBO_P[i].p = occ_compile(dev, pl, SSBO_P[i].code, SSBO_P[i].size, has_pep);
    }

    const double period = pr->limits.timestampPeriod;
    const VkDeviceSize STG_BYTES = 16ull * 1024ull * 1024ull;
    const VkDeviceSize SZ_L2 = 2ull * 1024ull * 1024ull;
    const VkDeviceSize SZ_DRAM = 64ull * 1024ull * 1024ull;

    VkDeviceMemory mem_out = 0, mem_l2 = 0, mem_stg = 0;
    VkBuffer bout = tex_make_buf(dev, mp, 16384, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &mem_out, false);
    VkBuffer b_l2 = occ_make_chase_buf(dev, mp, SZ_L2, &mem_l2);
    VkBuffer stg = tex_make_buf(dev, mp, STG_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &mem_stg, true);

    VkSampler smp = 0;
    TEX_SETUP(vk.CreateSampler(dev, &(VkSamplerCreateInfo){T(SAMPLER_CREATE_INFO),
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT, .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT}, 0, &smp));

    #define OCC_BIND_BUF(in_buf_) do { \
        VkDescriptorBufferInfo bi_[2] = {{(in_buf_), 0, VK_WHOLE_SIZE}, {bout, 0, VK_WHOLE_SIZE}}; \
        VkWriteDescriptorSet ws_[2] = { \
            {T(WRITE_DESCRIPTOR_SET), .dstSet = ds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_[0]}, \
            {T(WRITE_DESCRIPTOR_SET), .dstSet = ds, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_[1]}, \
        }; \
        vk.UpdateDescriptorSets(dev, 2, ws_, 0, 0); \
    } while (0)

    #define OCC_BIND_TEX(view_) do { \
        VkDescriptorImageInfo ii_ = {.sampler = smp, .imageView = (view_), .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}; \
        VkWriteDescriptorSet w_ = {T(WRITE_DESCRIPTOR_SET), .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, \
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii_}; \
        vk.UpdateDescriptorSets(dev, 1, &w_, 0, 0); \
    } while (0)

    OCC_BIND_BUF(b_l2);
    ProbeImage tw = tex_make_image(dev, mp, q, cb, fen, stg, STG_BYTES, 64, VK_FORMAT_R32_SFLOAT, 4,
                                   VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    OCC_BIND_TEX(tw.view);

    /* Warm up GPU P-state before timing. */
    {
        OccPC pc = {1920, 1080, 2, 64, 4095, (uint32_t)(SZ_L2 / 128ull - 1ull),
                    8.0f, 8.0f, 1.0f / 64.0f, 1.0f / 64.0f, 0.0f, 1.0001f, 0.9997f, 0};
        double a, b2, c, d;
        tex_measure_one(dev, q, cb, qp, fen, period, ALU_P[0].p.pipe, pl, ds, &pc, sizeof pc, 1920, 1080, 6, &a, &b2, &c, &d);
    }

    /* 1. occ_alu: pure FP32 FMA throughput invariance across occupancy tiers. */
    {
        const uint32_t GW = 1920, GH = 1080, ROUNDS = 2, INNER = 64;
        OccPC pc = {GW, GH, ROUNDS, INNER, 4095, (uint32_t)(SZ_L2 / 128ull - 1ull),
                    8.0f, 8.0f, 1.0f / 64.0f, 1.0f / 64.0f, 0.0f, 1.0001f, 0.9997f, 0};
        for (int i = 0; i < 6; i++) {
            if (ALU_P[i].p.st.spills > 0 || ALU_P[i].p.st.scratch > 0) continue;
            double med, q1, q3, sp;
            tex_measure_one(dev, q, cb, qp, fen, period, ALU_P[i].p.pipe, pl, ds, &pc, sizeof pc, GW, GH, iters, &med, &q1, &q3, &sp);
            uint32_t fmas = ROUNDS * INNER * 16u + (ROUNDS + 2u) * (uint32_t)ALU_P[i].k_live;
            occ_emit_row("occ_alu", chip, pr, drv, ALU_P[i].name, "alu", 0, ALU_P[i].k_live, 0, 0,
                         GW, GH, ROUNDS, INNER, fmas, &ALU_P[i].p.st, med, q1, q3, sp);
        }
    }

    /* 2. occ_tex_l2 & occ_tex_dram: 1024^2 (4 MiB), 2048^2 (16 MiB), 4096^2 (64 MiB) R32F, batch=4 & batch=1. */
    static const struct { const char *test; const char *lvl; uint32_t dim, gw, gh, rounds, inner; float step_tx; } TJOBS[] = {
        {"occ_tex_l2",   "l2_4m",    1024, 1024, 1024, 2, 32, 32.0f},
        {"occ_tex_l2",   "l2_16m",   2048, 1024, 1024, 2, 32, 32.0f},
        {"occ_tex_dram", "dram_64m", 4096, 1024,  512, 2, 16, 64.0f},
    };
    for (size_t ji = 0; ji < sizeof TJOBS / sizeof *TJOBS; ji++) {
        uint32_t dim = TJOBS[ji].dim, gw = TJOBS[ji].gw, gh = TJOBS[ji].gh;
        uint32_t kib = (uint32_t)((uint64_t)dim * dim * 4ull / 1024ull);
        ProbeImage tx = tex_make_image(dev, mp, q, cb, fen, stg, STG_BYTES, dim, VK_FORMAT_R32_SFLOAT, 4,
                                       VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        OCC_BIND_TEX(tx.view);
        OccPC pc = {
            gw, gh, TJOBS[ji].rounds, TJOBS[ji].inner, 4095, (uint32_t)(SZ_L2 / 128ull - 1ull),
            (float)dim / (float)(gw / 8u), (float)dim / (float)(gh / 8u),
            1.0f / (float)dim, TJOBS[ji].step_tx / (float)dim, (TJOBS[ji].step_tx * 0.5f) / (float)dim,
            1.0001f, 0.9997f, 0
        };
        uint32_t ops = TJOBS[ji].rounds * TJOBS[ji].inner * 4u;
        for (int i = 0; i < 6; i++) {
            if (TEX4_P[i].p.st.spills > 0 || TEX4_P[i].p.st.scratch > 0) continue;
            double med, q1, q3, sp;
            tex_measure_one(dev, q, cb, qp, fen, period, TEX4_P[i].p.pipe, pl, ds, &pc, sizeof pc, gw, gh, iters, &med, &q1, &q3, &sp);
            occ_emit_row(TJOBS[ji].test, chip, pr, drv, TEX4_P[i].name, TJOBS[ji].lvl, 4, TEX4_P[i].k_live, dim, kib,
                         gw, gh, TJOBS[ji].rounds, TJOBS[ji].inner, ops, &TEX4_P[i].p.st, med, q1, q3, sp);
        }
        for (int i = 0; i < 6; i++) {
            if (TEX1_P[i].p.st.spills > 0 || TEX1_P[i].p.st.scratch > 0) continue;
            double med, q1, q3, sp;
            tex_measure_one(dev, q, cb, qp, fen, period, TEX1_P[i].p.pipe, pl, ds, &pc, sizeof pc, gw, gh, iters, &med, &q1, &q3, &sp);
            occ_emit_row(TJOBS[ji].test, chip, pr, drv, TEX1_P[i].name, TJOBS[ji].lvl, 1, TEX1_P[i].k_live, dim, kib,
                         gw, gh, TJOBS[ji].rounds, TJOBS[ji].inner, ops, &TEX1_P[i].p.st, med, q1, q3, sp);
        }
        tex_destroy_image(dev, &tx);
    }

    /* Release staging buffer before allocating the 64 MiB DRAM pointer-chase buffer. */
    vk.DestroyBuffer(dev, stg, 0);
    vk.FreeMemory(dev, mem_stg, 0);
    stg = 0; mem_stg = 0;

    /* 3. occ_ssbo_lat: wave-coherent L2 (2 MiB) & DRAM (64 MiB) dependent pointer-chase. */
    {
        OCC_BIND_TEX(tw.view);
        VkDeviceMemory mem_dram = 0;
        VkBuffer b_dram = occ_make_chase_buf(dev, mp, SZ_DRAM, &mem_dram);
        struct { const char *lvl; VkBuffer buf; VkDeviceSize sz; uint32_t gw, gh, rounds, inner; } SJOBS[2] = {
            {"l2_2m",    b_l2,   SZ_L2,   512, 512, 2, 32},
            {"dram_64m", b_dram, SZ_DRAM, 512, 512, 2, 16},
        };
        for (int si = 0; si < 2; si++) {
            OCC_BIND_BUF(SJOBS[si].buf);
            uint32_t kib = (uint32_t)(SJOBS[si].sz / 1024ull);
            uint32_t lmask = (uint32_t)(SJOBS[si].sz / 128ull - 1ull);
            OccPC pc = {SJOBS[si].gw, SJOBS[si].gh, SJOBS[si].rounds, SJOBS[si].inner, 4095, lmask,
                        8.0f, 8.0f, 1.0f / 64.0f, 1.0f / 64.0f, 0.0f, 1.0001f, 0.9997f, 0};
            uint32_t ops = SJOBS[si].rounds * SJOBS[si].inner * 4u;
            for (int i = 0; i < 6; i++) {
                if (SSBO_P[i].p.st.spills > 0 || SSBO_P[i].p.st.scratch > 0) continue;
                double med, q1, q3, sp;
                tex_measure_one(dev, q, cb, qp, fen, period, SSBO_P[i].p.pipe, pl, ds, &pc, sizeof pc,
                                SJOBS[si].gw, SJOBS[si].gh, iters, &med, &q1, &q3, &sp);
                occ_emit_row("occ_ssbo_lat", chip, pr, drv, SSBO_P[i].name, SJOBS[si].lvl, 1, SSBO_P[i].k_live, 0, kib,
                             SJOBS[si].gw, SJOBS[si].gh, SJOBS[si].rounds, SJOBS[si].inner, ops, &SSBO_P[i].p.st, med, q1, q3, sp);
            }
        }
        vk.DestroyBuffer(dev, b_dram, 0);
        vk.FreeMemory(dev, mem_dram, 0);
    }

    #undef OCC_BIND_BUF
    #undef OCC_BIND_TEX
    tex_destroy_image(dev, &tw);
    for (int i = 0; i < 6; i++) {
        vk.DestroyPipeline(dev, ALU_P[i].p.pipe, 0);  vk.DestroyShaderModule(dev, ALU_P[i].p.sm, 0);
        vk.DestroyPipeline(dev, TEX4_P[i].p.pipe, 0); vk.DestroyShaderModule(dev, TEX4_P[i].p.sm, 0);
        vk.DestroyPipeline(dev, TEX1_P[i].p.pipe, 0); vk.DestroyShaderModule(dev, TEX1_P[i].p.sm, 0);
        vk.DestroyPipeline(dev, SSBO_P[i].p.pipe, 0); vk.DestroyShaderModule(dev, SSBO_P[i].p.sm, 0);
    }
    vk.DestroySampler(dev, smp, 0);
    vk.DestroyBuffer(dev, b_l2, 0);
    vk.FreeMemory(dev, mem_l2, 0);
    vk.DestroyBuffer(dev, bout, 0);
    vk.FreeMemory(dev, mem_out, 0);
    vk.DestroyDescriptorPool(dev, dp, 0);
    vk.DestroyPipelineLayout(dev, pl, 0);
    vk.DestroyDescriptorSetLayout(dev, dsl, 0);
}

#endif
