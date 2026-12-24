/* 2D texture & imageStore hardware calibration suite (--suite tex) for aurora-gpu-spill.
 * Included by hw/vk/spill.c; shares VkApi, PipeStats, query_stats(), and print_json_str().
 * Uses a 16 MiB non-constant staging buffer uploaded in horizontal strips so 4096x4096 RGBA16F
 * (128 MiB) initializes without lossless fast-clear bias while keeping peak memory modest. */
#ifndef TEX_PROBE_H
#define TEX_PROBE_H

static const uint32_t spv_tex_b4[] = {
#include "spv/tex_b4.inc"
};
static const uint32_t spv_tex_b1[] = {
#include "spv/tex_b1.inc"
};
static const uint32_t spv_img_rgba8[] = {
#include "spv/img_store_rgba8.inc"
};
static const uint32_t spv_img_rgba16f[] = {
#include "spv/img_store_rgba16f.inc"
};

#define TEX_SETUP(x) do { VkResult r_ = (x); if (r_) REFUSE("%s: Vulkan setup error %d", #x, r_); } while (0)

typedef struct {
    uint32_t w, h, rounds, mask;
    float inv_w, inv_h, du, dv;
} TexProbePC;

typedef struct {
    uint32_t w, h, rounds, img_mask_x, img_mask_y;
    float k1, k2;
    uint32_t pad;
} ImgStorePC;

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
} ProbeImage;

static uint32_t tex_xorshift(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static VkBuffer tex_make_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                             VkDeviceSize sz, VkFlags usage, VkDeviceMemory *out_mem, bool fill) {
    VkBuffer b = 0; VkMemoryRequirements r = {0}; VkDeviceMemory m = 0;
    TEX_SETUP(vk.CreateBuffer(dev, &(VkBufferCreateInfo){T(BUFFER_CREATE_INFO), .size = sz, .usage = usage}, 0, &b));
    vk.GetBufferMemoryRequirements(dev, b, &r);
    TEX_SETUP(vk.AllocateMemory(dev, &(VkMemoryAllocateInfo){T(MEMORY_ALLOCATE_INFO), .allocationSize = r.size,
        .memoryTypeIndex = find_mem(mp, r.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)}, 0, &m));
    TEX_SETUP(vk.BindBufferMemory(dev, b, m, 0));
    if (fill) {
        uint32_t *p = NULL;
        TEX_SETUP(vk.MapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, (void **)&p));
        /* Two finite FP16 halves in [0.25, 0.5) (0x3400..0x37ff, 1024 values/half) per 32-bit word:
         * - As RGBA16F: 100% finite small values (no NaN/Inf/huge floats to poison tex_b1 chains).
         * - As R32F: 100% normal finite positive floats (~1.2e-7..3.0e-5).
         * - High-entropy xorshift32 (period 2^32-1) avoids constant-block compression. */
        uint32_t st = 0x9e3779b9u;
        for (size_t i = 0; i < sz / 4; i++) {
            uint32_t a = tex_xorshift(&st);
            uint32_t c = tex_xorshift(&st);
            uint16_t lo = (uint16_t)(0x3400u | ((a >> 22) & 0x3ffu));
            uint16_t hi = (uint16_t)(0x3400u | ((c >> 22) & 0x3ffu));
            p[i] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        vk.UnmapMemory(dev, m);
    }
    *out_mem = m;
    return b;
}

static ProbeImage tex_make_image(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                                 VkQueue q, VkCommandBuffer cb, VkFence fen,
                                 VkBuffer staging, VkDeviceSize stg_bytes,
                                 uint32_t dim, uint32_t fmt, uint32_t bpp,
                                 VkFlags usage, uint32_t final_layout, VkFlags dst_stage) {
    ProbeImage o = {0};
    TEX_SETUP(vk.CreateImage(dev, &(VkImageCreateInfo){T(IMAGE_CREATE_INFO),
        .imageType = VK_IMAGE_TYPE_2D, .format = fmt, .extent = {dim, dim, 1},
        .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED}, 0, &o.img));
    VkMemoryRequirements r = {0};
    vk.GetImageMemoryRequirements(dev, o.img, &r);
    TEX_SETUP(vk.AllocateMemory(dev, &(VkMemoryAllocateInfo){T(MEMORY_ALLOCATE_INFO), .allocationSize = r.size,
        .memoryTypeIndex = find_mem(mp, r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)}, 0, &o.mem));
    TEX_SETUP(vk.BindImageMemory(dev, o.img, o.mem, 0));
    TEX_SETUP(vk.CreateImageView(dev, &(VkImageViewCreateInfo){T(IMAGE_VIEW_CREATE_INFO),
        .image = o.img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}, 0, &o.view));

    CHECK(vk.ResetCommandBuffer(cb, 0));
    CHECK(vk.BeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){T(COMMAND_BUFFER_BEGIN_INFO)}));
    VkImageMemoryBarrier b1 = {T(IMAGE_MEMORY_BARRIER),
        .srcAccessMask = 0, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = o.img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b1);
    if (staging != 0) {
        uint32_t row_bytes = dim * bpp;
        uint32_t strip_h = (uint32_t)(stg_bytes / row_bytes);
        if (strip_h == 0) strip_h = 1;
        if (strip_h > dim) strip_h = dim;
        for (uint32_t y = 0; y < dim; y += strip_h) {
            uint32_t h = (y + strip_h <= dim) ? strip_h : (dim - y);
            VkBufferImageCopy reg = {
                .bufferOffset = 0,
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageOffset = {0, (int32_t)y, 0},
                .imageExtent = {dim, h, 1},
            };
            vk.CmdCopyBufferToImage(cb, staging, o.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
        }
    }
    VkImageMemoryBarrier b2 = {T(IMAGE_MEMORY_BARRIER),
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = final_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = o.img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, dst_stage, 0, 0, NULL, 0, NULL, 1, &b2);
    CHECK(vk.EndCommandBuffer(cb));
    CHECK(vk.QueueSubmit(q, 1, &(VkSubmitInfo){T(SUBMIT_INFO), .commandBufferCount = 1, .pCommandBuffers = &cb}, fen));
    CHECK(vk.WaitForFences(dev, 1, &fen, 1, 10000000000ull));
    CHECK(vk.ResetFences(dev, 1, &fen));
    return o;
}

static void tex_destroy_image(VkDevice dev, ProbeImage *o) {
    vk.DestroyImageView(dev, o->view, 0);
    vk.DestroyImage(dev, o->img, 0);
    vk.FreeMemory(dev, o->mem, 0);
}

static void tex_measure_one(VkDevice dev, VkQueue q, VkCommandBuffer cb, VkQueryPool qp, VkFence fen,
                            double period, VkPipeline pipe, VkPipelineLayout pl, VkDescriptorSet ds,
                            const void *pc, uint32_t pc_sz, uint32_t gw, uint32_t gh, int iters,
                            double *med, double *q1, double *q3, double *spread) {
    double vals[64];
    for (int it = -3; it < iters; it++) {
        CHECK(vk.ResetCommandBuffer(cb, 0));
        CHECK(vk.BeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){T(COMMAND_BUFFER_BEGIN_INFO)}));
        vk.CmdResetQueryPool(cb, qp, 0, 2);
        vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, 0);
        vk.CmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz, pc);
        vk.CmdDispatch(cb, (gw + 7) / 8, (gh + 7) / 8, 1);
        vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        CHECK(vk.EndCommandBuffer(cb));
        CHECK(vk.QueueSubmit(q, 1, &(VkSubmitInfo){T(SUBMIT_INFO), .commandBufferCount = 1, .pCommandBuffers = &cb}, fen));
        CHECK(vk.WaitForFences(dev, 1, &fen, 1, 10000000000ull));
        CHECK(vk.ResetFences(dev, 1, &fen));
        uint64_t ts[2] = {0, 0};
        CHECK(vk.GetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        if (it >= 0) vals[it] = (double)(ts[1] - ts[0]) * period * 1e-3;
    }
    qsort(vals, (size_t)iters, sizeof *vals, cmp_d);
    *med = vals[iters / 2];
    *q1 = vals[iters / 4];
    *q3 = vals[(iters * 3) / 4];
    *spread = (*q1 > 0) ? (*q3 / *q1) : 1.0;
}

static void tex_emit_row(const char *test, const char *chip, const VkPhysicalDeviceProperties *pr,
                         const VkPhysicalDeviceDriverProperties *drv,
                         const char *variant, const char *fmt, const char *filter, const char *pattern,
                         uint32_t dim, uint32_t kib, int batch, uint32_t w, uint32_t h, uint32_t rounds,
                         const PipeStats *st, double med, double q1, double q3, double spread) {
    printf("{\"test\":\"%s\",\"chip\":", test);
    print_json_str(chip);
    printf(",\"gpu\":");
    print_json_str(pr->deviceName);
    printf(",\"driver_name\":");
    print_json_str(drv->driverName);
    printf(",\"driver_info\":");
    print_json_str(drv->driverInfo);
    printf(",\"driver_version\":%u,\"variant\":\"%s\",\"fmt\":\"%s\",\"filter\":\"%s\",\"pattern\":\"%s\","
           "\"tex_dim\":%u,\"footprint_kib\":%u,\"batch\":%d,\"w\":%u,\"h\":%u,\"rounds\":%u,"
           "\"instrs\":%d,\"alu\":%d,\"code_size\":%d,\"gprs\":%d,\"scratch\":%d,\"threads\":%d,"
           "\"loops\":%d,\"spills\":%d,\"fills\":%d,\"us_med\":%.2f,\"us_q1\":%.2f,\"us_q3\":%.2f,\"spread\":%.3f}\n",
           pr->driverVersion, variant, fmt, filter, pattern, dim, kib, batch, w, h, rounds,
           st->instrs, st->alu, st->code_size, st->gprs, st->scratch, st->threads,
           st->loops, st->spills, st->fills, med, q1, q3, spread);
    fflush(stdout);
}

static void run_tex_suite(VkDevice dev, const VkPhysicalDeviceProperties *pr,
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

    VkDescriptorSetLayoutBinding b_tex[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayout dsl_tex = 0, dsl_img = 0;
    VkPipelineLayout pl_tex = 0, pl_img = 0;
    TEX_SETUP(vk.CreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){T(DESCRIPTOR_SET_LAYOUT_CREATE_INFO), .bindingCount = 2, .pBindings = b_tex}, 0, &dsl_tex));
    TEX_SETUP(vk.CreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){T(PIPELINE_LAYOUT_CREATE_INFO),
        .setLayoutCount = 1, .pSetLayouts = &dsl_tex, .pushConstantRangeCount = 1,
        .pPushConstantRanges = &(VkPushConstantRange){VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(TexProbePC)}}, 0, &pl_tex));

    VkDescriptorSetLayoutBinding b_img[1] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    TEX_SETUP(vk.CreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){T(DESCRIPTOR_SET_LAYOUT_CREATE_INFO), .bindingCount = 1, .pBindings = b_img}, 0, &dsl_img));
    TEX_SETUP(vk.CreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){T(PIPELINE_LAYOUT_CREATE_INFO),
        .setLayoutCount = 1, .pSetLayouts = &dsl_img, .pushConstantRangeCount = 1,
        .pPushConstantRanges = &(VkPushConstantRange){VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ImgStorePC)}}, 0, &pl_img));

    VkDescriptorPoolSize ps[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2},
    };
    VkDescriptorPool dp = 0; VkDescriptorSet ds_tex = 0, ds_img = 0;
    TEX_SETUP(vk.CreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){T(DESCRIPTOR_POOL_CREATE_INFO), .maxSets = 2, .poolSizeCount = 3, .pPoolSizes = ps}, 0, &dp));
    TEX_SETUP(vk.AllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){T(DESCRIPTOR_SET_ALLOCATE_INFO), .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl_tex}, &ds_tex));
    TEX_SETUP(vk.AllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){T(DESCRIPTOR_SET_ALLOCATE_INFO), .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl_img}, &ds_img));

    const VkDeviceSize STG_BYTES = 16ull * 1024ull * 1024ull;
    VkDeviceMemory mem_out = 0, mem_stg = 0;
    VkBuffer bout = tex_make_buf(dev, mp, 16384, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &mem_out, false);
    VkBuffer stg = tex_make_buf(dev, mp, STG_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &mem_stg, true);
    VkDescriptorBufferInfo bi = {bout, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wb = {T(WRITE_DESCRIPTOR_SET), .dstSet = ds_tex, .dstBinding = 1, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi};
    vk.UpdateDescriptorSets(dev, 1, &wb, 0, 0);

    VkSampler smp_near = 0, smp_lin = 0;
    VkSamplerCreateInfo sci = {T(SAMPLER_CREATE_INFO),
        .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT, .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT};
    TEX_SETUP(vk.CreateSampler(dev, &sci, 0, &smp_near));
    sci.magFilter = VK_FILTER_LINEAR; sci.minFilter = VK_FILTER_LINEAR;
    TEX_SETUP(vk.CreateSampler(dev, &sci, 0, &smp_lin));

    const uint32_t *codes[4] = {spv_tex_b4, spv_tex_b1, spv_img_rgba8, spv_img_rgba16f};
    const size_t sizes[4] = {sizeof spv_tex_b4, sizeof spv_tex_b1, sizeof spv_img_rgba8, sizeof spv_img_rgba16f};
    VkPipelineLayout pls[4] = {pl_tex, pl_tex, pl_img, pl_img};
    VkShaderModule sms[4] = {0}; VkPipeline pipes[4] = {0}; PipeStats pstats[4];
    for (int i = 0; i < 4; i++) {
        TEX_SETUP(vk.CreateShaderModule(dev, &(VkShaderModuleCreateInfo){T(SHADER_MODULE_CREATE_INFO), .codeSize = sizes[i], .pCode = codes[i]}, 0, &sms[i]));
        TEX_SETUP(vk.CreateComputePipelines(dev, 0, 1, &(VkComputePipelineCreateInfo){T(COMPUTE_PIPELINE_CREATE_INFO),
            .flags = has_pep ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u,
            .stage = {T(PIPELINE_SHADER_STAGE_CREATE_INFO), .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sms[i], .pName = "main"},
            .layout = pls[i]}, 0, &pipes[i]));
        pstats[i] = query_stats(dev, pipes[i]);
    }

    const double period = pr->limits.timestampPeriod;
    const uint32_t GW = 1920, GH = 1080, ROUNDS = 16;

    #define BIND_SAMPLED(view_, smp_) do { \
        VkDescriptorImageInfo ii_ = {.sampler = (smp_), .imageView = (view_), .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}; \
        VkWriteDescriptorSet w_ = {T(WRITE_DESCRIPTOR_SET), .dstSet = ds_tex, .dstBinding = 0, .descriptorCount = 1, \
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii_}; \
        vk.UpdateDescriptorSets(dev, 1, &w_, 0, 0); \
    } while (0)

    /* Spin up GPU P-state before timing. */
    {
        ProbeImage tw = tex_make_image(dev, mp, q, cb, fen, stg, STG_BYTES, 1024, VK_FORMAT_R32_SFLOAT, 4,
                                       VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        BIND_SAMPLED(tw.view, smp_lin);
        TexProbePC pc = {GW, GH, ROUNDS, 4095, 1.0f / 1024.0f, 1.0f / 1024.0f, 1.0f / 1024.0f, 0.0f};
        double a, b, c, d;
        tex_measure_one(dev, q, cb, qp, fen, period, pipes[0], pl_tex, ds_tex, &pc, sizeof pc, GW, GH, 4, &a, &b, &c, &d);
        tex_destroy_image(dev, &tw);
    }

    /* 1. Coherent 2D texture-unit throughput (r32f, rgba8, rgba16f; nearest & linear; L1 & L2, 100% touched). */
    static const struct { const char *name; uint32_t fmt; uint32_t bpp; } FMTS[] = {
        {"r32f",    VK_FORMAT_R32_SFLOAT,          4},
        {"rgba8",   VK_FORMAT_R8G8B8A8_UNORM,      4},
        {"rgba16f", VK_FORMAT_R16G16B16A16_SFLOAT, 8},
    };
    static const uint32_t RATE_DIMS[] = {64, 1024};
    for (size_t fi = 0; fi < sizeof FMTS / sizeof *FMTS; fi++) {
        for (size_t di = 0; di < sizeof RATE_DIMS / sizeof *RATE_DIMS; di++) {
            uint32_t dim = RATE_DIMS[di];
            uint32_t kib = (uint32_t)((uint64_t)dim * dim * FMTS[fi].bpp / 1024ull);
            ProbeImage im = tex_make_image(dev, mp, q, cb, fen, stg, STG_BYTES, dim, FMTS[fi].fmt, FMTS[fi].bpp,
                                           VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            for (int filt = 0; filt < 2; filt++) {
                BIND_SAMPLED(im.view, filt ? smp_lin : smp_near);
                TexProbePC pc = {GW, GH, ROUNDS, 4095, 1.0f / (float)dim, 1.0f / (float)dim, 1.0f / (float)dim, 0.0f};
                double med, q1, q3, sp;
                tex_measure_one(dev, q, cb, qp, fen, period, pipes[0], pl_tex, ds_tex, &pc, sizeof pc, GW, GH, iters, &med, &q1, &q3, &sp);
                tex_emit_row("tex_rate", chip, pr, drv, "tex_b4", FMTS[fi].name, filt ? "linear" : "nearest", "coherent",
                             dim, kib, 4, GW, GH, ROUNDS, &pstats[0], med, q1, q3, sp);
            }
            tex_destroy_image(dev, &im);
        }
    }

    /* 2. Full-span [0,1]x[0,1] texture footprint curve (L1 -> L2 -> SLC -> DRAM + batch=1 latency).
     * footprint_kib reports the image size (at dim == 4096, 1080 rows touch every aligned 4-row block). */
    static const uint32_t SPAN_DIMS[] = {64, 256, 1024, 2048, 4096};
    for (int f = 0; f < 2; f++) {
        const char *fname = f ? "rgba16f" : "r32f";
        uint32_t vfmt = f ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R32_SFLOAT;
        uint32_t bpp = f ? 8 : 4;
        for (size_t di = 0; di < sizeof SPAN_DIMS / sizeof *SPAN_DIMS; di++) {
            uint32_t dim = SPAN_DIMS[di];
            uint32_t kib = (uint32_t)((uint64_t)dim * dim * bpp / 1024ull);
            ProbeImage im = tex_make_image(dev, mp, q, cb, fen, stg, STG_BYTES, dim, vfmt, bpp,
                                           VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            BIND_SAMPLED(im.view, smp_lin);
            TexProbePC pc = {GW, GH, ROUNDS, 4095, 1.0f / (float)GW, 1.0f / (float)GH, 1.0f / (float)dim, 0.0f};
            double med, q1, q3, sp;
            tex_measure_one(dev, q, cb, qp, fen, period, pipes[0], pl_tex, ds_tex, &pc, sizeof pc, GW, GH, iters, &med, &q1, &q3, &sp);
            tex_emit_row("tex_span", chip, pr, drv, "tex_b4", fname, "linear", "full_span",
                         dim, kib, 4, GW, GH, ROUNDS, &pstats[0], med, q1, q3, sp);
            if (dim == 64 || dim == 1024 || dim == 4096) {
                tex_measure_one(dev, q, cb, qp, fen, period, pipes[1], pl_tex, ds_tex, &pc, sizeof pc, GW, GH, iters, &med, &q1, &q3, &sp);
                tex_emit_row("tex_span", chip, pr, drv, "tex_b1", fname, "linear", "full_span",
                             dim, kib, 1, GW, GH, ROUNDS, &pstats[1], med, q1, q3, sp);
            }
            tex_destroy_image(dev, &im);
        }
    }

    /* 3. Coalesced 2D imageStore throughput (rgba8 & rgba16f, tiled across full dim*dim up to 4096^2). */
    static const uint32_t SDIMS[] = {256, 1024, 2048, 4096};
    for (int f = 0; f < 2; f++) {
        const char *fname = f ? "rgba16f" : "rgba8";
        uint32_t vfmt = f ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
        uint32_t bpp = f ? 8 : 4;
        int pi = f ? 3 : 2;
        for (size_t di = 0; di < sizeof SDIMS / sizeof *SDIMS; di++) {
            uint32_t dim = SDIMS[di];
            /* Shader tiles (r & 1) * 2048 in X and (r >> 1) * 1080 in Y masked by (dim - 1):
             * 100% coverage for dim <= 1024; 1920 x 2048 (93.75%) at 2048 and 3840 x 4096 (93.75%) at 4096. */
            uint64_t cov_x = (dim <= GW) ? dim : (uint64_t)(dim / 2048) * GW;
            if (cov_x > dim) cov_x = dim;
            uint64_t cov_y = (dim <= 4 * GH) ? dim : (uint64_t)(4 * GH);
            uint32_t kib = (uint32_t)(cov_x * cov_y * bpp / 1024ull);
            ProbeImage im = tex_make_image(dev, mp, q, cb, fen, 0, 0, dim, vfmt, bpp,
                                           VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            VkDescriptorImageInfo ii = {.imageView = im.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w = {T(WRITE_DESCRIPTOR_SET), .dstSet = ds_img, .dstBinding = 0, .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ii};
            vk.UpdateDescriptorSets(dev, 1, &w, 0, 0);
            ImgStorePC pc = {GW, GH, 8, dim - 1, dim - 1, 0.25f, 0.75f, 0};
            double med, q1, q3, sp;
            tex_measure_one(dev, q, cb, qp, fen, period, pipes[pi], pl_img, ds_img, &pc, sizeof pc, GW, GH, iters, &med, &q1, &q3, &sp);
            tex_emit_row("img_store", chip, pr, drv, f ? "img_store_rgba16f" : "img_store_rgba8", fname, "none", "tiled_full",
                         dim, kib, 1, GW, GH, 8, &pstats[pi], med, q1, q3, sp);
            tex_destroy_image(dev, &im);
        }
    }

    #undef BIND_SAMPLED
    for (int i = 0; i < 4; i++) {
        vk.DestroyPipeline(dev, pipes[i], 0);
        vk.DestroyShaderModule(dev, sms[i], 0);
    }
    vk.DestroySampler(dev, smp_near, 0);
    vk.DestroySampler(dev, smp_lin, 0);
    vk.DestroyBuffer(dev, stg, 0);
    vk.FreeMemory(dev, mem_stg, 0);
    vk.DestroyBuffer(dev, bout, 0);
    vk.FreeMemory(dev, mem_out, 0);
    vk.DestroyDescriptorPool(dev, dp, 0);
    vk.DestroyPipelineLayout(dev, pl_tex, 0);
    vk.DestroyPipelineLayout(dev, pl_img, 0);
    vk.DestroyDescriptorSetLayout(dev, dsl_tex, 0);
    vk.DestroyDescriptorSetLayout(dev, dsl_img, 0);
}

#endif
