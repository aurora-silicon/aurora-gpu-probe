/* Vulkan graphics pipeline calibration suite (--suite gfx) for aurora-gpu-spill.
 * Included by hw/vk/spill.c after occ_probe.h; shares VkApi, PipeStats, tex_make_buf(),
 * tex_make_image(), tex_destroy_image(), occ_find_mem(), and print_json_str().
 * Measures FS ALU, FS texture (L1/L2/DRAM, batch=4 & batch=1), FS varying interpolation
 * (smooth vs flat), MRT tile-store bandwidth (1/2/4 attachments, rgba8 & rgba16f),
 * and VS ALU + vertex-attribute fetch throughput.
 * Uses a 16 MiB strip staging buffer and phases large allocations so peak RAM stays <= ~168 MiB. */
#ifndef GFX_PROBE_H
#define GFX_PROBE_H

static const uint32_t spv_gfx_vs_full[]             = {
#include "spv/gfx_vs_full.inc"
};
static const uint32_t spv_gfx_fs_null[]             = {
#include "spv/gfx_fs_null.inc"
};
static const uint32_t spv_gfx_fs_alu_16[]           = {
#include "spv/gfx_fs_alu_16.inc"
};
static const uint32_t spv_gfx_fs_alu_64[]           = {
#include "spv/gfx_fs_alu_64.inc"
};
static const uint32_t spv_gfx_fs_alu_128[]          = {
#include "spv/gfx_fs_alu_128.inc"
};
static const uint32_t spv_gfx_fs_alu_256[]          = {
#include "spv/gfx_fs_alu_256.inc"
};
static const uint32_t spv_gfx_fs_tex_b4[]           = {
#include "spv/gfx_fs_tex_b4.inc"
};
static const uint32_t spv_gfx_fs_tex_b1[]           = {
#include "spv/gfx_fs_tex_b1.inc"
};
static const uint32_t spv_gfx_vs_interp_smooth_1[]  = {
#include "spv/gfx_vs_interp_smooth_1.inc"
};
static const uint32_t spv_gfx_vs_interp_smooth_4[]  = {
#include "spv/gfx_vs_interp_smooth_4.inc"
};
static const uint32_t spv_gfx_vs_interp_smooth_8[]  = {
#include "spv/gfx_vs_interp_smooth_8.inc"
};
static const uint32_t spv_gfx_vs_interp_smooth_16[] = {
#include "spv/gfx_vs_interp_smooth_16.inc"
};
static const uint32_t spv_gfx_vs_interp_flat_1[]    = {
#include "spv/gfx_vs_interp_flat_1.inc"
};
static const uint32_t spv_gfx_vs_interp_flat_4[]    = {
#include "spv/gfx_vs_interp_flat_4.inc"
};
static const uint32_t spv_gfx_vs_interp_flat_8[]    = {
#include "spv/gfx_vs_interp_flat_8.inc"
};
static const uint32_t spv_gfx_vs_interp_flat_16[]   = {
#include "spv/gfx_vs_interp_flat_16.inc"
};
static const uint32_t spv_gfx_fs_interp_smooth_1[]  = {
#include "spv/gfx_fs_interp_smooth_1.inc"
};
static const uint32_t spv_gfx_fs_interp_smooth_4[]  = {
#include "spv/gfx_fs_interp_smooth_4.inc"
};
static const uint32_t spv_gfx_fs_interp_smooth_8[]  = {
#include "spv/gfx_fs_interp_smooth_8.inc"
};
static const uint32_t spv_gfx_fs_interp_smooth_16[] = {
#include "spv/gfx_fs_interp_smooth_16.inc"
};
static const uint32_t spv_gfx_fs_interp_flat_1[]    = {
#include "spv/gfx_fs_interp_flat_1.inc"
};
static const uint32_t spv_gfx_fs_interp_flat_4[]    = {
#include "spv/gfx_fs_interp_flat_4.inc"
};
static const uint32_t spv_gfx_fs_interp_flat_8[]    = {
#include "spv/gfx_fs_interp_flat_8.inc"
};
static const uint32_t spv_gfx_fs_interp_flat_16[]   = {
#include "spv/gfx_fs_interp_flat_16.inc"
};
static const uint32_t spv_gfx_fs_mrt_1[]            = {
#include "spv/gfx_fs_mrt_1.inc"
};
static const uint32_t spv_gfx_fs_mrt_2[]            = {
#include "spv/gfx_fs_mrt_2.inc"
};
static const uint32_t spv_gfx_fs_mrt_4[]            = {
#include "spv/gfx_fs_mrt_4.inc"
};
static const uint32_t spv_gfx_vs_alu_16[]           = {
#include "spv/gfx_vs_alu_16.inc"
};
static const uint32_t spv_gfx_vs_alu_64[]           = {
#include "spv/gfx_vs_alu_64.inc"
};
static const uint32_t spv_gfx_vs_alu_128[]          = {
#include "spv/gfx_vs_alu_128.inc"
};
static const uint32_t spv_gfx_vs_attr_1[]           = {
#include "spv/gfx_vs_attr_1.inc"
};
static const uint32_t spv_gfx_vs_attr_4[]           = {
#include "spv/gfx_vs_attr_4.inc"
};
static const uint32_t spv_gfx_vs_attr_8[]           = {
#include "spv/gfx_vs_attr_8.inc"
};

typedef struct {
    VkPipeline pipe;
    PipeStats vs, fs;
} GfxPipe;

typedef struct {
    VkRenderPass rp;
    VkFramebuffer fb;
    ProbeImage col[4];
    int n_att;
    uint32_t w, h;
} GfxTarget;

typedef struct {
    uint32_t w, h, rounds, mode;
    float inv_w, inv_h, du, dv, k1, k2;
    uint32_t pad0, pad1;
} GfxPC;

static VkShaderModule gfx_make_sm(VkDevice dev, const uint32_t *code, size_t sz) {
    VkShaderModule sm = 0;
    TEX_SETUP(vk.CreateShaderModule(dev, &(VkShaderModuleCreateInfo){T(SHADER_MODULE_CREATE_INFO),
        .codeSize = sz, .pCode = code}, 0, &sm));
    return sm;
}

static void gfx_query_stats(VkDevice dev, VkPipeline pipe, PipeStats *out_vs, PipeStats *out_fs) {
    memset(out_vs, 0, sizeof *out_vs);
    memset(out_fs, 0, sizeof *out_fs);
    if (!vk.GetPipelineExecutablePropertiesKHR || !vk.GetPipelineExecutableStatisticsKHR) return;
    VkPipelineInfoKHR pi = {T(PIPELINE_INFO_KHR), .pipeline = pipe};
    uint32_t ne = 8; VkPipelineExecutablePropertiesKHR props[8];
    for (int i = 0; i < 8; i++) props[i] = (VkPipelineExecutablePropertiesKHR){T(PIPELINE_EXECUTABLE_PROPERTIES_KHR)};
    if (vk.GetPipelineExecutablePropertiesKHR(dev, &pi, &ne, props) != VK_SUCCESS || ne == 0) return;
    for (uint32_t e = 0; e < ne; e++) {
        PipeStats *dst = NULL;
        if (props[e].stages & VK_SHADER_STAGE_VERTEX_BIT) dst = out_vs;
        else if (props[e].stages & VK_SHADER_STAGE_FRAGMENT_BIT) dst = out_fs;
        if (!dst) continue;
        VkPipelineExecutableInfoKHR ei = {T(PIPELINE_EXECUTABLE_INFO_KHR), .pipeline = pipe, .executableIndex = e};
        uint32_t ns = 64; VkPipelineExecutableStatisticKHR stats[64];
        for (int i = 0; i < 64; i++) stats[i] = (VkPipelineExecutableStatisticKHR){T(PIPELINE_EXECUTABLE_STATISTIC_KHR)};
        if (vk.GetPipelineExecutableStatisticsKHR(dev, &ei, &ns, stats) != VK_SUCCESS) continue;
        for (uint32_t i = 0; i < ns; i++) {
            int v = (stats[i].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) ? (int)stats[i].value.i64
                  : (stats[i].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) ? (int)stats[i].value.u64 : 0;
            const char *n = stats[i].name;
            if (!strcmp(n, "Instructions")) dst->instrs = v;
            else if (!strcmp(n, "ALU")) dst->alu = v;
            else if (!strcmp(n, "Code size")) dst->code_size = v;
            else if (!strcmp(n, "GPRs")) dst->gprs = v;
            else if (!strcmp(n, "Scratch")) dst->scratch = v;
            else if (!strcmp(n, "Threads")) dst->threads = v;
            else if (!strcmp(n, "Loops")) dst->loops = v;
            else if (!strcmp(n, "Spills")) dst->spills = v;
            else if (!strcmp(n, "Fills")) dst->fills = v;
        }
    }
}

static VkRenderPass gfx_make_rp(VkDevice dev, uint32_t fmt, int n_att) {
    VkAttachmentDescription atts[4];
    VkAttachmentReference refs[4];
    for (int i = 0; i < n_att; i++) {
        atts[i] = (VkAttachmentDescription){
            .format = fmt,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        refs[i] = (VkAttachmentReference){.attachment = (uint32_t)i, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    }
    VkSubpassDescription sp = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = (uint32_t)n_att,
        .pColorAttachments = refs,
    };
    VkRenderPass rp = 0;
    TEX_SETUP(vk.CreateRenderPass(dev, &(VkRenderPassCreateInfo){T(RENDER_PASS_CREATE_INFO),
        .attachmentCount = (uint32_t)n_att, .pAttachments = atts, .subpassCount = 1, .pSubpasses = &sp}, 0, &rp));
    return rp;
}

static GfxTarget gfx_make_target(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                                 VkRenderPass rp, uint32_t fmt, int n_att, uint32_t w, uint32_t h) {
    GfxTarget t = {.rp = rp, .n_att = n_att, .w = w, .h = h};
    VkImageView views[4];
    for (int i = 0; i < n_att; i++) {
        ProbeImage *o = &t.col[i];
        TEX_SETUP(vk.CreateImage(dev, &(VkImageCreateInfo){T(IMAGE_CREATE_INFO),
            .imageType = VK_IMAGE_TYPE_2D, .format = fmt, .extent = {w, h, 1},
            .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED}, 0, &o->img));
        VkMemoryRequirements r = {0};
        vk.GetImageMemoryRequirements(dev, o->img, &r);
        TEX_SETUP(vk.AllocateMemory(dev, &(VkMemoryAllocateInfo){T(MEMORY_ALLOCATE_INFO), .allocationSize = r.size,
            .memoryTypeIndex = occ_find_mem(mp, r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)}, 0, &o->mem));
        TEX_SETUP(vk.BindImageMemory(dev, o->img, o->mem, 0));
        TEX_SETUP(vk.CreateImageView(dev, &(VkImageViewCreateInfo){T(IMAGE_VIEW_CREATE_INFO),
            .image = o->img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}, 0, &o->view));
        views[i] = o->view;
    }
    TEX_SETUP(vk.CreateFramebuffer(dev, &(VkFramebufferCreateInfo){T(FRAMEBUFFER_CREATE_INFO),
        .renderPass = rp, .attachmentCount = (uint32_t)n_att, .pAttachments = views,
        .width = w, .height = h, .layers = 1}, 0, &t.fb));
    return t;
}

static void gfx_destroy_target(VkDevice dev, GfxTarget *t) {
    vk.DestroyFramebuffer(dev, t->fb, 0);
    for (int i = 0; i < t->n_att; i++) tex_destroy_image(dev, &t->col[i]);
    t->fb = 0;
}

static GfxPipe gfx_make_pipe(VkDevice dev, VkPipelineLayout pl, VkRenderPass rp,
                             VkShaderModule vs, VkShaderModule fs,
                             int n_att, bool blend_add, int n_vattr, bool has_pep) {
    GfxPipe gp = {0};
    VkPipelineShaderStageCreateInfo stages[2] = {
        {T(PIPELINE_SHADER_STAGE_CREATE_INFO), .stage = VK_SHADER_STAGE_VERTEX_BIT,   .module = vs, .pName = "main"},
        {T(PIPELINE_SHADER_STAGE_CREATE_INFO), .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
    };
    VkVertexInputBindingDescription vbind = {.binding = 0, .stride = (uint32_t)(n_vattr * 16), .inputRate = VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[8];
    for (int i = 0; i < n_vattr; i++) {
        vattrs[i] = (VkVertexInputAttributeDescription){
            .location = (uint32_t)i, .binding = 0,
            .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = (uint32_t)(i * 16),
        };
    }
    VkPipelineVertexInputStateCreateInfo vi = {
        T(PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO),
        .vertexBindingDescriptionCount = n_vattr > 0 ? 1u : 0u,
        .pVertexBindingDescriptions = n_vattr > 0 ? &vbind : NULL,
        .vertexAttributeDescriptionCount = (uint32_t)n_vattr,
        .pVertexAttributeDescriptions = n_vattr > 0 ? vattrs : NULL,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {T(PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO), .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineViewportStateCreateInfo vp = {T(PIPELINE_VIEWPORT_STATE_CREATE_INFO), .viewportCount = 1, .scissorCount = 1};
    uint32_t dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds = {T(PIPELINE_DYNAMIC_STATE_CREATE_INFO), .dynamicStateCount = 2, .pDynamicStates = dyn};
    VkPipelineRasterizationStateCreateInfo rs = {
        T(PIPELINE_RASTERIZATION_STATE_CREATE_INFO),
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo ms = {T(PIPELINE_MULTISAMPLE_STATE_CREATE_INFO), .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba[4];
    for (int i = 0; i < n_att; i++) {
        cba[i] = (VkPipelineColorBlendAttachmentState){
            .blendEnable = blend_add ? VK_TRUE : VK_FALSE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ONE,
            .colorBlendOp = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        };
    }
    VkPipelineColorBlendStateCreateInfo cb = {
        T(PIPELINE_COLOR_BLEND_STATE_CREATE_INFO),
        .attachmentCount = (uint32_t)n_att, .pAttachments = cba,
    };
    VkGraphicsPipelineCreateInfo pci = {
        T(GRAPHICS_PIPELINE_CREATE_INFO),
        .flags = has_pep ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u,
        .stageCount = 2, .pStages = stages,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rs,
        .pMultisampleState = &ms, .pColorBlendState = &cb,
        .pDynamicState = &ds, .layout = pl, .renderPass = rp, .subpass = 0,
    };
    TEX_SETUP(vk.CreateGraphicsPipelines(dev, 0, 1, &pci, 0, &gp.pipe));
    gfx_query_stats(dev, gp.pipe, &gp.vs, &gp.fs);
    return gp;
}

static void gfx_measure_pass(VkDevice dev, VkQueue q, VkCommandBuffer cb, VkQueryPool qp, VkFence fen,
                             double period, const GfxTarget *tgt, VkPipeline pipe, VkPipelineLayout pl,
                             VkDescriptorSet ds, bool bind_ds, VkBuffer vb, const GfxPC *pc,
                             uint32_t verts, uint32_t instances, int iters,
                             double *med, double *q1, double *q3, double *spread) {
    double vals[64];
    VkViewport vp = {0, 0, (float)tgt->w, (float)tgt->h, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {tgt->w, tgt->h}};
    for (int it = -3; it < iters; it++) {
        CHECK(vk.ResetCommandBuffer(cb, 0));
        CHECK(vk.BeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){T(COMMAND_BUFFER_BEGIN_INFO)}));
        vk.CmdResetQueryPool(cb, qp, 0, 2);
        vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        VkRenderPassBeginInfo rbi = {
            T(RENDER_PASS_BEGIN_INFO),
            .renderPass = tgt->rp, .framebuffer = tgt->fb,
            .renderArea = {{0, 0}, {tgt->w, tgt->h}},
        };
        vk.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vk.CmdSetViewport(cb, 0, 1, &vp);
        vk.CmdSetScissor(cb, 0, 1, &sc);
        vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        if (bind_ds) vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, 0);
        vk.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof *pc, pc);
        if (vb != 0) {
            VkDeviceSize off = 0;
            vk.CmdBindVertexBuffers(cb, 0, 1, &vb, &off);
        }
        vk.CmdDraw(cb, verts, instances, 0, 0);
        vk.CmdEndRenderPass(cb);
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

static void gfx_emit_row(const char *test, const char *chip, const VkPhysicalDeviceProperties *pr,
                         const VkPhysicalDeviceDriverProperties *drv,
                         const char *variant, const char *fmt, const char *mode,
                         uint32_t w, uint32_t h, uint32_t rounds, uint32_t draws, uint32_t verts,
                         uint32_t param, uint32_t tex_dim, int batch, int n_att,
                         const PipeStats *vs, const PipeStats *fs,
                         double med, double q1, double q3, double spread) {
    const PipeStats *p = (!strcmp(test, "vs_alu") || !strcmp(test, "vs_attr")) ? vs : fs;
    printf("{\"test\":\"%s\",\"chip\":", test);
    print_json_str(chip);
    printf(",\"gpu\":");
    print_json_str(pr->deviceName);
    printf(",\"driver_name\":");
    print_json_str(drv->driverName);
    printf(",\"driver_info\":");
    print_json_str(drv->driverInfo);
    printf(",\"driver_version\":%u,\"variant\":\"%s\",\"fmt\":\"%s\",\"mode\":\"%s\","
           "\"w\":%u,\"h\":%u,\"rounds\":%u,\"draws\":%u,\"verts\":%u,\"param\":%u,"
           "\"tex_dim\":%u,\"batch\":%d,\"n_att\":%d,"
           "\"instrs\":%d,\"alu\":%d,\"gprs\":%d,\"threads\":%d,\"spills\":%d,\"scratch\":%d,"
           "\"vs_instrs\":%d,\"vs_alu\":%d,\"vs_gprs\":%d,\"vs_threads\":%d,\"vs_spills\":%d,"
           "\"fs_instrs\":%d,\"fs_alu\":%d,\"fs_gprs\":%d,\"fs_threads\":%d,\"fs_spills\":%d,"
           "\"us_med\":%.2f,\"us_q1\":%.2f,\"us_q3\":%.2f,\"spread\":%.3f}\n",
           pr->driverVersion, variant, fmt, mode, w, h, rounds, draws, verts, param, tex_dim, batch, n_att,
           p->instrs, p->alu, p->gprs, p->threads, p->spills, p->scratch,
           vs->instrs, vs->alu, vs->gprs, vs->threads, vs->spills,
           fs->instrs, fs->alu, fs->gprs, fs->threads, fs->spills,
           med, q1, q3, spread);
    fflush(stdout);
}

static void run_gfx_suite(VkDevice dev, const VkPhysicalDeviceProperties *pr,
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
    LOAD_DEV(dev, CreateGraphicsPipelines);
    LOAD_DEV(dev, CreateRenderPass);
    LOAD_DEV(dev, DestroyRenderPass);
    LOAD_DEV(dev, CreateFramebuffer);
    LOAD_DEV(dev, DestroyFramebuffer);
    LOAD_DEV(dev, CmdBeginRenderPass);
    LOAD_DEV(dev, CmdEndRenderPass);
    LOAD_DEV(dev, CmdSetViewport);
    LOAD_DEV(dev, CmdSetScissor);
    LOAD_DEV(dev, CmdBindVertexBuffers);
    LOAD_DEV(dev, CmdDraw);

    if (pr->limits.maxFramebufferWidth < 1920 || pr->limits.maxFramebufferHeight < 1080)
        REFUSE("Vulkan framebuffer limit %ux%u too small for gfx suite", pr->limits.maxFramebufferWidth, pr->limits.maxFramebufferHeight);

    VkDescriptorSetLayoutBinding tb = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
    VkDescriptorSetLayout dsl_tex = 0; VkPipelineLayout pl_plain = 0, pl_tex = 0;
    TEX_SETUP(vk.CreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){T(DESCRIPTOR_SET_LAYOUT_CREATE_INFO),
        .bindingCount = 1, .pBindings = &tb}, 0, &dsl_tex));
    VkPushConstantRange pcr = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(GfxPC)};
    TEX_SETUP(vk.CreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){T(PIPELINE_LAYOUT_CREATE_INFO),
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr}, 0, &pl_plain));
    TEX_SETUP(vk.CreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){T(PIPELINE_LAYOUT_CREATE_INFO),
        .setLayoutCount = 1, .pSetLayouts = &dsl_tex, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr}, 0, &pl_tex));
    VkDescriptorPool dp = 0; VkDescriptorSet ds_tex = 0;
    VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
    TEX_SETUP(vk.CreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){T(DESCRIPTOR_POOL_CREATE_INFO),
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps}, 0, &dp));
    TEX_SETUP(vk.AllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){T(DESCRIPTOR_SET_ALLOCATE_INFO),
        .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl_tex}, &ds_tex));

    const bool has_mrt4 = pr->limits.maxColorAttachments >= 4;
    const bool has_mrt2 = pr->limits.maxColorAttachments >= 2;
    VkRenderPass rp_8_1  = gfx_make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, 1);
    VkRenderPass rp_8_2  = has_mrt2 ? gfx_make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, 2) : 0;
    VkRenderPass rp_8_4  = has_mrt4 ? gfx_make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, 4) : 0;
    VkRenderPass rp_16_1 = gfx_make_rp(dev, VK_FORMAT_R16G16B16A16_SFLOAT, 1);
    VkRenderPass rp_16_2 = has_mrt2 ? gfx_make_rp(dev, VK_FORMAT_R16G16B16A16_SFLOAT, 2) : 0;
    VkRenderPass rp_16_4 = has_mrt4 ? gfx_make_rp(dev, VK_FORMAT_R16G16B16A16_SFLOAT, 4) : 0;

    VkShaderModule sms[33]; int sm_n = 0;
    #define SM(x) VkShaderModule sm_##x = (sms[sm_n++] = gfx_make_sm(dev, spv_gfx_##x, sizeof spv_gfx_##x))
    SM(vs_full); SM(fs_null);
    SM(fs_alu_16); SM(fs_alu_64); SM(fs_alu_128); SM(fs_alu_256);
    SM(fs_tex_b4); SM(fs_tex_b1);
    SM(vs_interp_smooth_1); SM(vs_interp_smooth_4); SM(vs_interp_smooth_8); SM(vs_interp_smooth_16);
    SM(vs_interp_flat_1);   SM(vs_interp_flat_4);   SM(vs_interp_flat_8);   SM(vs_interp_flat_16);
    SM(fs_interp_smooth_1); SM(fs_interp_smooth_4); SM(fs_interp_smooth_8); SM(fs_interp_smooth_16);
    SM(fs_interp_flat_1);   SM(fs_interp_flat_4);   SM(fs_interp_flat_8);   SM(fs_interp_flat_16);
    SM(fs_mrt_1); SM(fs_mrt_2); SM(fs_mrt_4);
    SM(vs_alu_16); SM(vs_alu_64); SM(vs_alu_128);
    SM(vs_attr_1); SM(vs_attr_4); SM(vs_attr_8);
    #undef SM

    VkPipeline all_pipes[64]; int pn = 0;
    #define MKP(...) ({ GfxPipe p_ = gfx_make_pipe(__VA_ARGS__); all_pipes[pn++] = p_.pipe; p_; })
    GfxPipe p_fs_alu_8[4] = {
        MKP(dev, pl_plain, rp_8_1,  sm_vs_full, sm_fs_alu_16,  1, false, 0, has_pep),
        MKP(dev, pl_plain, rp_8_1,  sm_vs_full, sm_fs_alu_64,  1, false, 0, has_pep),
        MKP(dev, pl_plain, rp_8_1,  sm_vs_full, sm_fs_alu_128, 1, false, 0, has_pep),
        MKP(dev, pl_plain, rp_8_1,  sm_vs_full, sm_fs_alu_256, 1, false, 0, has_pep),
    };
    GfxPipe p_fs_alu_16[4] = {
        MKP(dev, pl_plain, rp_16_1, sm_vs_full, sm_fs_alu_16,  1, false, 0, has_pep),
        MKP(dev, pl_plain, rp_16_1, sm_vs_full, sm_fs_alu_64,  1, false, 0, has_pep),
        MKP(dev, pl_plain, rp_16_1, sm_vs_full, sm_fs_alu_128, 1, false, 0, has_pep),
        MKP(dev, pl_plain, rp_16_1, sm_vs_full, sm_fs_alu_256, 1, false, 0, has_pep),
    };
    GfxPipe p_fs_tex_b4 = MKP(dev, pl_tex, rp_8_1, sm_vs_full, sm_fs_tex_b4, 1, false, 0, has_pep);
    GfxPipe p_fs_tex_b1 = MKP(dev, pl_tex, rp_8_1, sm_vs_full, sm_fs_tex_b1, 1, false, 0, has_pep);

    VkShaderModule vs_is[4] = {sm_vs_interp_smooth_1, sm_vs_interp_smooth_4, sm_vs_interp_smooth_8, sm_vs_interp_smooth_16};
    VkShaderModule fs_is[4] = {sm_fs_interp_smooth_1, sm_fs_interp_smooth_4, sm_fs_interp_smooth_8, sm_fs_interp_smooth_16};
    VkShaderModule vs_if[4] = {sm_vs_interp_flat_1,   sm_vs_interp_flat_4,   sm_vs_interp_flat_8,   sm_vs_interp_flat_16};
    VkShaderModule fs_if[4] = {sm_fs_interp_flat_1,   sm_fs_interp_flat_4,   sm_fs_interp_flat_8,   sm_fs_interp_flat_16};
    GfxPipe p_is_op[4] = {{0}}, p_is_bl[4] = {{0}}, p_if_bl[4] = {{0}};
    for (int i = 0; i < 4; i++) {
        if (i == 0 || i == 3) p_is_op[i] = MKP(dev, pl_plain, rp_8_1, vs_is[i], fs_is[i], 1, false, 0, has_pep);
        p_is_bl[i] = MKP(dev, pl_plain, rp_8_1, vs_is[i], fs_is[i], 1, true, 0, has_pep);
        p_if_bl[i] = MKP(dev, pl_plain, rp_8_1, vs_if[i], fs_if[i], 1, true, 0, has_pep);
    }

    GfxPipe p_mrt_8[3] = {
        MKP(dev, pl_plain, rp_8_1, sm_vs_full, sm_fs_mrt_1, 1, false, 0, has_pep),
        has_mrt2 ? MKP(dev, pl_plain, rp_8_2, sm_vs_full, sm_fs_mrt_2, 2, false, 0, has_pep) : (GfxPipe){0},
        has_mrt4 ? MKP(dev, pl_plain, rp_8_4, sm_vs_full, sm_fs_mrt_4, 4, false, 0, has_pep) : (GfxPipe){0},
    };
    GfxPipe p_mrt_16[3] = {
        MKP(dev, pl_plain, rp_16_1, sm_vs_full, sm_fs_mrt_1, 1, false, 0, has_pep),
        has_mrt2 ? MKP(dev, pl_plain, rp_16_2, sm_vs_full, sm_fs_mrt_2, 2, false, 0, has_pep) : (GfxPipe){0},
        has_mrt4 ? MKP(dev, pl_plain, rp_16_4, sm_vs_full, sm_fs_mrt_4, 4, false, 0, has_pep) : (GfxPipe){0},
    };

    GfxPipe p_vs_alu[3] = {
        MKP(dev, pl_plain, rp_8_1, sm_vs_alu_16,  sm_fs_null, 1, false, 1, has_pep),
        MKP(dev, pl_plain, rp_8_1, sm_vs_alu_64,  sm_fs_null, 1, false, 1, has_pep),
        MKP(dev, pl_plain, rp_8_1, sm_vs_alu_128, sm_fs_null, 1, false, 1, has_pep),
    };
    GfxPipe p_vs_attr[3] = {
        MKP(dev, pl_plain, rp_8_1, sm_vs_attr_1, sm_fs_null, 1, false, 1, has_pep),
        MKP(dev, pl_plain, rp_8_1, sm_vs_attr_4, sm_fs_null, 1, false, 4, has_pep),
        MKP(dev, pl_plain, rp_8_1, sm_vs_attr_8, sm_fs_null, 1, false, 8, has_pep),
    };
    #undef MKP

    const double period = pr->limits.timestampPeriod;
    const VkDeviceSize STG_BYTES = 16ull * 1024ull * 1024ull;
    VkDeviceMemory mem_stg = 0;
    VkBuffer stg = tex_make_buf(dev, mp, STG_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &mem_stg, true);

    VkSampler smp = 0;
    TEX_SETUP(vk.CreateSampler(dev, &(VkSamplerCreateInfo){T(SAMPLER_CREATE_INFO),
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT, .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT}, 0, &smp));

    GfxTarget t1080_8  = gfx_make_target(dev, mp, rp_8_1,  VK_FORMAT_R8G8B8A8_UNORM, 1, 1920, 1080);
    GfxTarget t1080_16 = gfx_make_target(dev, mp, rp_16_1, VK_FORMAT_R16G16B16A16_SFLOAT, 1, 1920, 1080);

    /* Warm up GPU P-state. */
    {
        GfxPC pc = {1920, 1080, 4, 0, 1.0f / 1920.0f, 1.0f / 1080.0f, 0, 0, 1.0001f, 0.9997f, 0, 0};
        double a, b, c, d;
        gfx_measure_pass(dev, q, cb, qp, fen, period, &t1080_8, p_fs_alu_8[3].pipe, pl_plain, ds_tex, false, 0, &pc, 3, 1, 6, &a, &b, &c, &d);
    }

    /* 1. FS ALU sweep: 16, 64, 128, 256 FP32 FMAs/px on rgba8 (single + steady) and rgba16f (steady). */
    {
        static const uint32_t KS[4] = {16, 64, 128, 256};
        static const char *KN[4] = {"fs_alu_16", "fs_alu_64", "fs_alu_128", "fs_alu_256"};
        for (int f = 0; f < 2; f++) {
            const char *fn = f ? "rgba16f" : "rgba8";
            GfxTarget *tgt = f ? &t1080_16 : &t1080_8;
            GfxPipe *ps = f ? p_fs_alu_16 : p_fs_alu_8;
            for (int r_i = (f ? 1 : 0); r_i < 2; r_i++) {
                uint32_t rnd = r_i ? 4u : 1u;
                for (int i = 0; i < 4; i++) {
                    GfxPC pc = {1920, 1080, rnd, 0, 1.0f / 1920.0f, 1.0f / 1080.0f, 0, 0, 1.0001f, 0.9997f, 0, 0};
                    double med, q1, q3, sp;
                    gfx_measure_pass(dev, q, cb, qp, fen, period, tgt, ps[i].pipe, pl_plain, ds_tex, false, 0, &pc, 3, 1, iters, &med, &q1, &q3, &sp);
                    gfx_emit_row("fs_alu", chip, pr, drv, KN[i], fn, rnd > 1 ? "steady" : "single",
                                 1920, 1080, rnd, 1, 3, KS[i] * rnd, 0, 0, 1, &ps[i].vs, &ps[i].fs, med, q1, q3, sp);
                }
            }
        }
    }

    /* 2. FS Texture sweep: r32f & rgba16f x {64 (l1), 1024 (l2), 4096 (dram)} x {batch=4, batch=1}, rounds=4. */
    {
        static const uint32_t DIMS[3] = {64, 1024, 4096};
        static const char *LVLS[3] = {"l1", "l2", "dram"};
        for (int f = 0; f < 2; f++) {
            const char *fn = f ? "rgba16f" : "r32f";
            uint32_t vf = f ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R32_SFLOAT;
            uint32_t bpp = f ? 8 : 4;
            for (int di = 0; di < 3; di++) {
                uint32_t dim = DIMS[di];
                ProbeImage tx = tex_make_image(dev, mp, q, cb, fen, stg, STG_BYTES, dim, vf, bpp,
                                               VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                VkDescriptorImageInfo ii = {.sampler = smp, .imageView = tx.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                VkWriteDescriptorSet w = {T(WRITE_DESCRIPTOR_SET), .dstSet = ds_tex, .dstBinding = 0, .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii};
                vk.UpdateDescriptorSets(dev, 1, &w, 0, 0);
                GfxPC pc = {1920, 1080, 4, 0, 1.0f / 1920.0f, 1.0f / 1080.0f, 1.0f / (float)dim, 0.0f, 1.0001f, 0.9997f, 0, 0};
                double med, q1, q3, sp;
                if (dim == 1024) {
                    GfxPC pc1 = pc; pc1.rounds = 1;
                    gfx_measure_pass(dev, q, cb, qp, fen, period, &t1080_8, p_fs_tex_b4.pipe, pl_tex, ds_tex, true, 0, &pc1, 3, 1, iters, &med, &q1, &q3, &sp);
                    gfx_emit_row("fs_tex", chip, pr, drv, "fs_tex_b4", fn, LVLS[di], 1920, 1080, 1, 1, 3, 16, dim, 4, 1,
                                 &p_fs_tex_b4.vs, &p_fs_tex_b4.fs, med, q1, q3, sp);
                }
                gfx_measure_pass(dev, q, cb, qp, fen, period, &t1080_8, p_fs_tex_b4.pipe, pl_tex, ds_tex, true, 0, &pc, 3, 1, iters, &med, &q1, &q3, &sp);
                gfx_emit_row("fs_tex", chip, pr, drv, "fs_tex_b4", fn, LVLS[di], 1920, 1080, 4, 1, 3, 64, dim, 4, 1,
                             &p_fs_tex_b4.vs, &p_fs_tex_b4.fs, med, q1, q3, sp);
                gfx_measure_pass(dev, q, cb, qp, fen, period, &t1080_8, p_fs_tex_b1.pipe, pl_tex, ds_tex, true, 0, &pc, 3, 1, iters, &med, &q1, &q3, &sp);
                gfx_emit_row("fs_tex", chip, pr, drv, "fs_tex_b1", fn, LVLS[di], 1920, 1080, 4, 1, 3, 64, dim, 1, 1,
                             &p_fs_tex_b1.vs, &p_fs_tex_b1.fs, med, q1, q3, sp);
                tex_destroy_image(dev, &tx);
            }
        }
    }

    /* Release staging buffer before MRT and vertex-buffer sweeps. */
    vk.DestroyBuffer(dev, stg, 0);
    vk.FreeMemory(dev, mem_stg, 0);
    stg = 0; mem_stg = 0;

    /* 3. FS Interpolation sweep: 1, 4, 8, 16 vec4 varyings, smooth vs flat (draws=8 blended + v1/v16 smooth opaque). */
    {
        static const uint32_t NV[4] = {1, 4, 8, 16};
        static const char *VN[4] = {"v1", "v4", "v8", "v16"};
        GfxPC pc = {1920, 1080, 1, 0, 1.0f / 1920.0f, 1.0f / 1080.0f, 0, 0, 1.0001f, 0.9997f, 0, 0};
        for (int i = 0; i < 4; i++) {
            double med, q1, q3, sp;
            if (p_is_op[i].pipe) {
                gfx_measure_pass(dev, q, cb, qp, fen, period, &t1080_8, p_is_op[i].pipe, pl_plain, ds_tex, false, 0, &pc, 3, 1, iters, &med, &q1, &q3, &sp);
                gfx_emit_row("fs_interp", chip, pr, drv, VN[i], "rgba8", "smooth", 1920, 1080, 1, 1, 3, NV[i], 0, 0, 1,
                             &p_is_op[i].vs, &p_is_op[i].fs, med, q1, q3, sp);
            }
            gfx_measure_pass(dev, q, cb, qp, fen, period, &t1080_8, p_is_bl[i].pipe, pl_plain, ds_tex, false, 0, &pc, 3, 8, iters, &med, &q1, &q3, &sp);
            gfx_emit_row("fs_interp", chip, pr, drv, VN[i], "rgba8", "smooth", 1920, 1080, 1, 8, 24, NV[i], 0, 0, 1,
                         &p_is_bl[i].vs, &p_is_bl[i].fs, med, q1, q3, sp);
            gfx_measure_pass(dev, q, cb, qp, fen, period, &t1080_8, p_if_bl[i].pipe, pl_plain, ds_tex, false, 0, &pc, 3, 8, iters, &med, &q1, &q3, &sp);
            gfx_emit_row("fs_interp", chip, pr, drv, VN[i], "rgba8", "flat", 1920, 1080, 1, 8, 24, NV[i], 0, 0, 1,
                         &p_if_bl[i].vs, &p_if_bl[i].fs, med, q1, q3, sp);
        }
    }

    /* 4. MRT bandwidth sweep: 1, 2, 4 attachments x rgba8 & rgba16f x 1920x1080 & 2560x1440. */
    {
        static const uint32_t RES[2][2] = {{1920, 1080}, {2560, 1440}};
        static const int ATTS[3] = {1, 2, 4};
        static const char *MN[3] = {"mrt1", "mrt2", "mrt4"};
        VkRenderPass rps_8[3]  = {rp_8_1,  rp_8_2,  rp_8_4};
        VkRenderPass rps_16[3] = {rp_16_1, rp_16_2, rp_16_4};
        for (int ri = 0; ri < 2; ri++) {
            uint32_t w = RES[ri][0], h = RES[ri][1];
            if (w > pr->limits.maxFramebufferWidth || h > pr->limits.maxFramebufferHeight) continue;
            for (int f = 0; f < 2; f++) {
                const char *fn = f ? "rgba16f" : "rgba8";
                uint32_t vf = f ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
                VkRenderPass *rps = f ? rps_16 : rps_8;
                GfxPipe *ps = f ? p_mrt_16 : p_mrt_8;
                for (int ai = 0; ai < 3; ai++) {
                    if (!rps[ai]) continue;
                    GfxTarget mt = gfx_make_target(dev, mp, rps[ai], vf, ATTS[ai], w, h);
                    /* Keep GPU P-state hot after framebuffer allocation. */
                    {
                        GfxPC wpc = {1920, 1080, 4, 0, 1.0f / 1920.0f, 1.0f / 1080.0f, 0, 0, 1.0001f, 0.9997f, 0, 0};
                        double a, b, c, d;
                        gfx_measure_pass(dev, q, cb, qp, fen, period, &t1080_8, p_fs_alu_8[3].pipe, pl_plain, ds_tex, false, 0, &wpc, 3, 1, 3, &a, &b, &c, &d);
                    }
                    GfxPC pc = {w, h, 1, 1, 1.0f / (float)w, 1.0f / (float)h, 0, 0, 1.0001f, 0.9997f, 0, 0};
                    double med, q1, q3, sp;
                    gfx_measure_pass(dev, q, cb, qp, fen, period, &mt, ps[ai].pipe, pl_plain, ds_tex, false, 0, &pc, 3, 1, iters, &med, &q1, &q3, &sp);
                    gfx_emit_row("mrt_bw", chip, pr, drv, MN[ai], fn, "incomp", w, h, 1, 1, 3,
                                 (uint32_t)(ATTS[ai] * (f ? 8 : 4)), 0, 0, ATTS[ai], &ps[ai].vs, &ps[ai].fs, med, q1, q3, sp);
                    gfx_destroy_target(dev, &mt);
                }
            }
        }
    }

    gfx_destroy_target(dev, &t1080_8);
    gfx_destroy_target(dev, &t1080_16);

    /* 5. VS throughput sweep: 256k & 1M culled triangles, VS ALU (16, 64, 128) & VS attributes (1, 4, 8 vec4). */
    {
        GfxTarget t64_8 = gfx_make_target(dev, mp, rp_8_1, VK_FORMAT_R8G8B8A8_UNORM, 1, 64, 64);
        const uint32_t BASE_TRIS = 262144u;
        const uint32_t BASE_VERTS = BASE_TRIS * 3u;
        VkDeviceMemory mem_vb = 0;
        VkBuffer vb = tex_make_buf(dev, mp, (VkDeviceSize)BASE_VERTS * 128ull, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &mem_vb, true);

        static const uint32_t VK[3] = {16, 64, 128};
        static const char *VKN[3] = {"vs_alu_16", "vs_alu_64", "vs_alu_128"};
        static const uint32_t VA[3] = {1, 4, 8};
        static const char *VAN[3] = {"vs_attr_1", "vs_attr_4", "vs_attr_8"};
        static const uint32_t INSTS[2] = {1, 4};
        static const char *TN[2] = {"256k_tri", "1m_tri"};
        GfxPC pc = {64, 64, 1, 0, 1.0f / 64.0f, 1.0f / 64.0f, 0, 0, 1.0001f, 0.9997f, 0, 0};

        for (int i = 0; i < 3; i++) {
            double med, q1, q3, sp;
            gfx_measure_pass(dev, q, cb, qp, fen, period, &t64_8, p_vs_alu[i].pipe, pl_plain, ds_tex, false, vb, &pc, BASE_VERTS, 4, iters, &med, &q1, &q3, &sp);
            gfx_emit_row("vs_alu", chip, pr, drv, VKN[i], "vec4x1", "1m_tri", 64, 64, 1, 4, BASE_VERTS * 4u, VK[i], 0, 0, 1,
                         &p_vs_alu[i].vs, &p_vs_alu[i].fs, med, q1, q3, sp);
        }
        for (int ti = 0; ti < 2; ti++) {
            uint32_t insts = INSTS[ti];
            for (int i = 0; i < 3; i++) {
                double med, q1, q3, sp;
                gfx_measure_pass(dev, q, cb, qp, fen, period, &t64_8, p_vs_attr[i].pipe, pl_plain, ds_tex, false, vb, &pc, BASE_VERTS, insts, iters, &med, &q1, &q3, &sp);
                gfx_emit_row("vs_attr", chip, pr, drv, VAN[i], "vec4_interleaved", TN[ti], 64, 64, 1, insts, BASE_VERTS * insts, VA[i], 0, 0, 1,
                             &p_vs_attr[i].vs, &p_vs_attr[i].fs, med, q1, q3, sp);
            }
        }
        vk.DestroyBuffer(dev, vb, 0);
        vk.FreeMemory(dev, mem_vb, 0);
        gfx_destroy_target(dev, &t64_8);
    }

    for (int i = 0; i < pn; i++) vk.DestroyPipeline(dev, all_pipes[i], 0);
    for (int i = 0; i < sm_n; i++) vk.DestroyShaderModule(dev, sms[i], 0);
    vk.DestroySampler(dev, smp, 0);
    vk.DestroyRenderPass(dev, rp_8_1, 0);
    if (rp_8_2) vk.DestroyRenderPass(dev, rp_8_2, 0);
    if (rp_8_4) vk.DestroyRenderPass(dev, rp_8_4, 0);
    vk.DestroyRenderPass(dev, rp_16_1, 0);
    if (rp_16_2) vk.DestroyRenderPass(dev, rp_16_2, 0);
    if (rp_16_4) vk.DestroyRenderPass(dev, rp_16_4, 0);
    vk.DestroyDescriptorPool(dev, dp, 0);
    vk.DestroyPipelineLayout(dev, pl_plain, 0);
    vk.DestroyPipelineLayout(dev, pl_tex, 0);
    vk.DestroyDescriptorSetLayout(dev, dsl_tex, 0);
}

#endif
