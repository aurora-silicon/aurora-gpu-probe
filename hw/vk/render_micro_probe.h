/* Vulkan render-pass micro-effects calibration suite (--suite render_micro) for aurora-gpu-spill.
 * Included by hw/vk/spill.c after rt_probe.h; shares VkApi, PipeStats, gfx_make_sm(),
 * gfx_query_stats(), occ_find_mem(), and print_json_str().
 * Measures:
 *   1. rm_hsr:       1/2/4/8 fullscreen layers - opaque_f2b, opaque_b2f, alpha_blend,
 *                    discard_partial, discard_full
 *   2. rm_blend_rop: 1/2/4/8 fullscreen layers - 0-FMA blend_off vs blend_alpha
 *                    (isolates pure tile-memory ROP/blending throughput)
 *   3. rm_load_op:   LOAD_OP_DONT_CARE vs CLEAR vs LOAD across 1/2/4 color atts (rgba8 & rgba16f)
 *   4. rm_zls_depth: D32_SFLOAT & (when supported) D32_SFLOAT_S8_UINT depth-only, stencil-only,
 *                    and depth+color passes (VK_COMPARE_OP_ALWAYS + varied gl_FragDepth)
 *   5. rm_tiler_bin: 64k/256k/1M triangles - offscreen culled, 1-tile visible, 4-tile visible
 *                    (colorWriteMask=0, empty FS, identical pixel footprint), plus matched
 *                    direct_64 vs indirect_64 draw-overhead control */
#ifndef RENDER_MICRO_PROBE_H
#define RENDER_MICRO_PROBE_H

static const uint32_t spv_rm_vs_full_depth[]   = {
#include "spv/rm_vs_full_depth.inc"
};
static const uint32_t spv_rm_fs_hsr_solid[]    = {
#include "spv/rm_fs_hsr_solid.inc"
};
static const uint32_t spv_rm_fs_hsr_disc_p[]   = {
#include "spv/rm_fs_hsr_disc_p.inc"
};
static const uint32_t spv_rm_fs_hsr_disc_f[]   = {
#include "spv/rm_fs_hsr_disc_f.inc"
};
static const uint32_t spv_rm_fs_blend_const[]  = {
#include "spv/rm_fs_blend_const.inc"
};
static const uint32_t spv_rm_fs_mrt_1[]        = {
#include "spv/rm_fs_mrt_1.inc"
};
static const uint32_t spv_rm_fs_mrt_2[]        = {
#include "spv/rm_fs_mrt_2.inc"
};
static const uint32_t spv_rm_fs_mrt_4[]        = {
#include "spv/rm_fs_mrt_4.inc"
};
static const uint32_t spv_rm_fs_depth_only[]   = {
#include "spv/rm_fs_depth_only.inc"
};
static const uint32_t spv_rm_fs_depth_varied[] = {
#include "spv/rm_fs_depth_varied.inc"
};
static const uint32_t spv_rm_fs_mrt_1_zvar[]   = {
#include "spv/rm_fs_mrt_1_zvar.inc"
};
static const uint32_t spv_rm_vs_tiler_grid[]   = {
#include "spv/rm_vs_tiler_grid.inc"
};

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
    uint32_t w, h, fmt;
} RmImgObj;

typedef struct {
    VkFramebuffer fb;
    RmImgObj col[4];
    RmImgObj depth;
    int n_col;
    int has_depth;
    uint32_t w, h;
} RmTargetObj;

typedef struct {
    uint32_t w, h, mode, layer_idx;
    float depth_val, alpha_val, inv_w, inv_h;
    float k1, k2;
    uint32_t tri_count, grid_dim;
} RmPC;

static VkBuffer rm_make_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp, VkDeviceSize sz,
                            VkFlags usage, VkDeviceMemory *out_mem) {
    VkBuffer b = 0; VkMemoryRequirements r = {0}; VkDeviceMemory m = 0;
    TEX_SETUP(vk.CreateBuffer(dev, &(VkBufferCreateInfo){T(BUFFER_CREATE_INFO), .size = sz, .usage = usage}, 0, &b));
    vk.GetBufferMemoryRequirements(dev, b, &r);
    TEX_SETUP(vk.AllocateMemory(dev, &(VkMemoryAllocateInfo){T(MEMORY_ALLOCATE_INFO), .allocationSize = r.size,
        .memoryTypeIndex = occ_find_mem(mp, r.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)}, 0, &m));
    TEX_SETUP(vk.BindBufferMemory(dev, b, m, 0));
    if (out_mem) *out_mem = m;
    return b;
}

static RmImgObj rm_make_img(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                            uint32_t w, uint32_t h, uint32_t fmt, VkFlags usage, VkFlags aspect) {
    RmImgObj o = {.w = w, .h = h, .fmt = fmt};
    TEX_SETUP(vk.CreateImage(dev, &(VkImageCreateInfo){T(IMAGE_CREATE_INFO),
        .imageType = VK_IMAGE_TYPE_2D, .format = fmt, .extent = {w, h, 1},
        .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED}, 0, &o.img));
    VkMemoryRequirements r = {0};
    vk.GetImageMemoryRequirements(dev, o.img, &r);
    TEX_SETUP(vk.AllocateMemory(dev, &(VkMemoryAllocateInfo){T(MEMORY_ALLOCATE_INFO), .allocationSize = r.size,
        .memoryTypeIndex = occ_find_mem(mp, r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)}, 0, &o.mem));
    TEX_SETUP(vk.BindImageMemory(dev, o.img, o.mem, 0));
    TEX_SETUP(vk.CreateImageView(dev, &(VkImageViewCreateInfo){T(IMAGE_VIEW_CREATE_INFO),
        .image = o.img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
        .subresourceRange = {aspect, 0, 1, 0, 1}}, 0, &o.view));
    return o;
}

static void rm_destroy_img(VkDevice dev, RmImgObj *o) {
    if (o->view) vk.DestroyImageView(dev, o->view, 0);
    if (o->img) vk.DestroyImage(dev, o->img, 0);
    if (o->mem) vk.FreeMemory(dev, o->mem, 0);
    memset(o, 0, sizeof *o);
}

static VkRenderPass rm_make_rp(VkDevice dev, int n_col, uint32_t col_fmt,
                               uint32_t col_load, uint32_t col_store,
                               int has_depth, uint32_t depth_fmt,
                               uint32_t z_load, uint32_t z_store,
                               uint32_t s_load, uint32_t s_store) {
    VkAttachmentDescription atts[5];
    VkAttachmentReference crefs[4];
    uint32_t na = 0;
    uint32_t col_init = (col_load == VK_ATTACHMENT_LOAD_OP_LOAD)
        ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    for (int i = 0; i < n_col; i++) {
        atts[na] = (VkAttachmentDescription){
            .format = col_fmt, .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = col_load, .storeOp = col_store,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = col_init,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        crefs[i] = (VkAttachmentReference){.attachment = na, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        na++;
    }
    VkAttachmentReference dref = {0};
    if (has_depth) {
        int has_stencil = (depth_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT);
        uint32_t z_init = (z_load == VK_ATTACHMENT_LOAD_OP_LOAD || (has_stencil && s_load == VK_ATTACHMENT_LOAD_OP_LOAD))
            ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        atts[na] = (VkAttachmentDescription){
            .format = depth_fmt, .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = z_load, .storeOp = z_store,
            .stencilLoadOp = has_stencil ? s_load : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = has_stencil ? s_store : VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = z_init,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };
        dref = (VkAttachmentReference){.attachment = na, .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        na++;
    }
    VkSubpassDescription sp = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = (uint32_t)n_col,
        .pColorAttachments = n_col > 0 ? crefs : NULL,
        .pDepthStencilAttachment = has_depth ? &dref : NULL,
    };
    VkRenderPass rp = 0;
    TEX_SETUP(vk.CreateRenderPass(dev, &(VkRenderPassCreateInfo){T(RENDER_PASS_CREATE_INFO),
        .attachmentCount = na, .pAttachments = atts, .subpassCount = 1, .pSubpasses = &sp}, 0, &rp));
    return rp;
}

static RmTargetObj rm_make_target(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                                  VkRenderPass rp, int n_col, uint32_t col_fmt,
                                  int has_depth, uint32_t depth_fmt, uint32_t w, uint32_t h) {
    RmTargetObj t;
    memset(&t, 0, sizeof t);
    t.n_col = n_col; t.has_depth = has_depth; t.w = w; t.h = h;
    VkImageView views[5];
    uint32_t nv = 0;
    for (int i = 0; i < n_col; i++) {
        t.col[i] = rm_make_img(dev, mp, w, h, col_fmt, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        views[nv++] = t.col[i].view;
    }
    if (has_depth) {
        VkFlags asp = VK_IMAGE_ASPECT_DEPTH_BIT;
        if (depth_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) asp |= VK_IMAGE_ASPECT_STENCIL_BIT;
        t.depth = rm_make_img(dev, mp, w, h, depth_fmt, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, asp);
        views[nv++] = t.depth.view;
    }
    TEX_SETUP(vk.CreateFramebuffer(dev, &(VkFramebufferCreateInfo){T(FRAMEBUFFER_CREATE_INFO),
        .renderPass = rp, .attachmentCount = nv, .pAttachments = views,
        .width = w, .height = h, .layers = 1}, 0, &t.fb));
    return t;
}

static void rm_destroy_target(VkDevice dev, RmTargetObj *t) {
    if (t->fb) vk.DestroyFramebuffer(dev, t->fb, 0);
    for (int i = 0; i < t->n_col; i++) rm_destroy_img(dev, &t->col[i]);
    if (t->has_depth) rm_destroy_img(dev, &t->depth);
    memset(t, 0, sizeof *t);
}

static GfxPipe rm_make_gfx_pipe(VkDevice dev, VkPipelineLayout pl, VkRenderPass rp,
                                VkShaderModule vs, VkShaderModule fs,
                                int n_col, int blend_mode,
                                int depth_test, int depth_write, int stencil_test,
                                uint32_t depth_cmp, VkFlags col_mask, bool has_pep) {
    GfxPipe gp;
    memset(&gp, 0, sizeof gp);
    VkPipelineShaderStageCreateInfo stages[2] = {
        {T(PIPELINE_SHADER_STAGE_CREATE_INFO), .stage = VK_SHADER_STAGE_VERTEX_BIT,   .module = vs, .pName = "main"},
        {T(PIPELINE_SHADER_STAGE_CREATE_INFO), .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
    };
    VkPipelineVertexInputStateCreateInfo vi = {.sType = T(PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO)};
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
    VkStencilOpState sop = {
        .failOp = VK_STENCIL_OP_KEEP, .passOp = VK_STENCIL_OP_REPLACE, .depthFailOp = VK_STENCIL_OP_KEEP,
        .compareOp = VK_COMPARE_OP_ALWAYS, .compareMask = 0xff, .writeMask = 0xff, .reference = 1,
    };
    VkPipelineDepthStencilStateCreateInfo dss = {
        T(PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO),
        .depthTestEnable = depth_test ? VK_TRUE : VK_FALSE,
        .depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE,
        .depthCompareOp = depth_cmp,
        .stencilTestEnable = stencil_test ? VK_TRUE : VK_FALSE,
        .front = sop, .back = sop,
    };
    VkPipelineColorBlendAttachmentState cba[4];
    for (int i = 0; i < n_col; i++) {
        cba[i] = (VkPipelineColorBlendAttachmentState){
            .blendEnable = blend_mode ? VK_TRUE : VK_FALSE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .colorBlendOp = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = col_mask,
        };
    }
    VkPipelineColorBlendStateCreateInfo cb = {
        T(PIPELINE_COLOR_BLEND_STATE_CREATE_INFO),
        .attachmentCount = (uint32_t)n_col, .pAttachments = n_col > 0 ? cba : NULL,
    };
    VkGraphicsPipelineCreateInfo pci = {
        T(GRAPHICS_PIPELINE_CREATE_INFO),
        .flags = has_pep ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u,
        .stageCount = 2, .pStages = stages,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rs,
        .pMultisampleState = &ms, .pDepthStencilState = &dss,
        .pColorBlendState = &cb, .pDynamicState = &ds,
        .layout = pl, .renderPass = rp, .subpass = 0,
    };
    TEX_SETUP(vk.CreateGraphicsPipelines(dev, 0, 1, &pci, 0, &gp.pipe));
    if (has_pep) gfx_query_stats(dev, gp.pipe, &gp.vs, &gp.fs);
    return gp;
}

static void rm_prime_target(VkDevice dev, VkQueue q, VkCommandBuffer cb, VkFence fen,
                            VkRenderPass rp, const RmTargetObj *tgt, VkPipeline pipe, VkPipelineLayout pl,
                            int n_clear_vals, const VkClearValue *clears) {
    VkViewport vp = {0, 0, (float)tgt->w, (float)tgt->h, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {tgt->w, tgt->h}};
    RmPC pc = {tgt->w, tgt->h, 7, 1, 0.5f, 1.0f, 1.0f / (float)tgt->w, 1.0f / (float)tgt->h, 1.0001f, 0.9997f, 0, 0};
    CHECK(vk.ResetCommandBuffer(cb, 0));
    CHECK(vk.BeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){.sType = T(COMMAND_BUFFER_BEGIN_INFO)}));
    VkRenderPassBeginInfo rbi = {
        T(RENDER_PASS_BEGIN_INFO),
        .renderPass = rp, .framebuffer = tgt->fb,
        .renderArea = {{0, 0}, {tgt->w, tgt->h}},
        .clearValueCount = (uint32_t)n_clear_vals, .pClearValues = clears,
    };
    vk.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vk.CmdSetViewport(cb, 0, 1, &vp);
    vk.CmdSetScissor(cb, 0, 1, &sc);
    vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vk.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pc, &pc);
    vk.CmdDraw(cb, 3, 1, 0, 0);
    vk.CmdEndRenderPass(cb);
    CHECK(vk.EndCommandBuffer(cb));
    CHECK(vk.QueueSubmit(q, 1, &(VkSubmitInfo){T(SUBMIT_INFO), .commandBufferCount = 1, .pCommandBuffers = &cb}, fen));
    CHECK(vk.WaitForFences(dev, 1, &fen, 1, 10000000000ull));
    CHECK(vk.ResetFences(dev, 1, &fen));
}

static void rm_measure_layers(VkDevice dev, VkQueue q, VkCommandBuffer cb, VkQueryPool qp, VkFence fen,
                              double period, VkRenderPass rp, const RmTargetObj *tgt,
                              VkPipeline pipe, VkPipelineLayout pl,
                              int n_clear_vals, const VkClearValue *clears,
                              int layers, int depth_order, uint32_t mode, float alpha_val,
                              uint32_t verts, int indirect_draws, VkBuffer ind_buf,
                              int iters, double *med, double *q1, double *q3, double *sp) {
    double vals[64];
    VkViewport vp = {0, 0, (float)tgt->w, (float)tgt->h, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {tgt->w, tgt->h}};
    for (int it = -4; it < iters; it++) {
        CHECK(vk.ResetCommandBuffer(cb, 0));
        CHECK(vk.BeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){.sType = T(COMMAND_BUFFER_BEGIN_INFO)}));
        vk.CmdResetQueryPool(cb, qp, 0, 2);
        vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        VkRenderPassBeginInfo rbi = {
            T(RENDER_PASS_BEGIN_INFO),
            .renderPass = rp, .framebuffer = tgt->fb,
            .renderArea = {{0, 0}, {tgt->w, tgt->h}},
            .clearValueCount = (uint32_t)n_clear_vals, .pClearValues = clears,
        };
        vk.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vk.CmdSetViewport(cb, 0, 1, &vp);
        vk.CmdSetScissor(cb, 0, 1, &sc);
        vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        for (int l = 0; l < layers; l++) {
            float z = 0.5f;
            if (depth_order == 1) z = 0.1f + 0.8f * ((float)l / (float)(layers > 1 ? layers - 1 : 1));
            else if (depth_order == 2) z = 0.9f - 0.8f * ((float)l / (float)(layers > 1 ? layers - 1 : 1));
            RmPC pc = {
                tgt->w, tgt->h, mode, (uint32_t)l,
                z, alpha_val, 1.0f / (float)tgt->w, 1.0f / (float)tgt->h,
                1.0001f, 0.9997f, verts / 3u, 0,
            };
            vk.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pc, &pc);
            if (indirect_draws > 0) {
                if (ind_buf != 0) {
                    for (int d = 0; d < indirect_draws; d++)
                        vk.CmdDrawIndirect(cb, ind_buf, (VkDeviceSize)d * sizeof(VkDrawIndirectCommand), 1, sizeof(VkDrawIndirectCommand));
                } else {
                    for (int d = 0; d < indirect_draws; d++)
                        vk.CmdDraw(cb, verts, 1, 0, 0);
                }
            } else {
                vk.CmdDraw(cb, verts, 1, 0, 0);
            }
        }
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
    *sp = (*q1 > 0) ? (*q3 / *q1) : 1.0;
}

static void rm_emit_row(const char *test, const char *chip, const VkPhysicalDeviceProperties *pr,
                        const VkPhysicalDeviceDriverProperties *drv, const char *var,
                        const char *fmt, const char *mode, uint32_t w, uint32_t h,
                        uint32_t layers, uint32_t draws, uint32_t verts, uint32_t param,
                        int n_att, const char *load_op, const char *store_op, const char *depth_fmt,
                        const PipeStats *vs, const PipeStats *fs,
                        double med, double q1, double q3, double sp) {
    const PipeStats *p = (!strcmp(test, "rm_tiler_bin")) ? vs : fs;
    printf("{\"test\":\"%s\",\"chip\":", test);
    print_json_str(chip);
    printf(",\"gpu\":");
    print_json_str(pr->deviceName);
    printf(",\"driver_name\":");
    print_json_str(drv->driverName);
    printf(",\"driver_info\":");
    print_json_str(drv->driverInfo);
    printf(",\"driver_version\":%u,\"variant\":\"%s\",\"fmt\":\"%s\",\"mode\":\"%s\","
           "\"w\":%u,\"h\":%u,\"layers\":%u,\"draws\":%u,\"verts\":%u,\"param\":%u,"
           "\"n_att\":%d,\"load_op\":\"%s\",\"store_op\":\"%s\",\"depth_fmt\":\"%s\","
           "\"instrs\":%d,\"alu\":%d,\"gprs\":%d,\"threads\":%d,\"spills\":%d,\"scratch\":%d,"
           "\"vs_instrs\":%d,\"vs_alu\":%d,\"vs_gprs\":%d,\"vs_threads\":%d,\"vs_spills\":%d,"
           "\"fs_instrs\":%d,\"fs_alu\":%d,\"fs_gprs\":%d,\"fs_threads\":%d,\"fs_spills\":%d,"
           "\"us_med\":%.2f,\"us_q1\":%.2f,\"us_q3\":%.2f,\"spread\":%.3f}\n",
           pr->driverVersion, var, fmt, mode, w, h, layers, draws, verts, param,
           n_att, load_op, store_op, depth_fmt,
           p->instrs, p->alu, p->gprs, p->threads, p->spills, p->scratch,
           vs->instrs, vs->alu, vs->gprs, vs->threads, vs->spills,
           fs->instrs, fs->alu, fs->gprs, fs->threads, fs->spills,
           med, q1, q3, sp);
    fflush(stdout);
}

static void run_render_micro_suite(VkDevice dev, VkPhysicalDevice pd,
                                   const VkPhysicalDeviceProperties *pr,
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
    LOAD_DEV(dev, DestroyPipelineLayout);
    LOAD_DEV(dev, CreateGraphicsPipelines);
    LOAD_DEV(dev, CreateRenderPass);
    LOAD_DEV(dev, DestroyRenderPass);
    LOAD_DEV(dev, CreateFramebuffer);
    LOAD_DEV(dev, DestroyFramebuffer);
    LOAD_DEV(dev, CmdBeginRenderPass);
    LOAD_DEV(dev, CmdEndRenderPass);
    LOAD_DEV(dev, CmdSetViewport);
    LOAD_DEV(dev, CmdSetScissor);
    LOAD_DEV(dev, CmdDraw);
    LOAD_DEV(dev, CmdDrawIndirect);

    if (pr->limits.maxFramebufferWidth < 1920 || pr->limits.maxFramebufferHeight < 1080)
        REFUSE("Vulkan framebuffer limit %ux%u too small for render_micro suite",
               pr->limits.maxFramebufferWidth, pr->limits.maxFramebufferHeight);

    const double period = pr->limits.timestampPeriod;
    VkPipelineLayout pl = 0;
    VkPushConstantRange pcr = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(RmPC)};
    TEX_SETUP(vk.CreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){T(PIPELINE_LAYOUT_CREATE_INFO),
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr}, 0, &pl));

    VkShaderModule sms[16]; int sm_n = 0;
    #define RM_SM(x) VkShaderModule sm_##x = (sms[sm_n++] = gfx_make_sm(dev, spv_rm_##x, sizeof spv_rm_##x))
    RM_SM(vs_full_depth); RM_SM(fs_hsr_solid); RM_SM(fs_hsr_disc_p); RM_SM(fs_hsr_disc_f);
    RM_SM(fs_blend_const);
    RM_SM(fs_mrt_1); RM_SM(fs_mrt_2); RM_SM(fs_mrt_4);
    RM_SM(fs_depth_only); RM_SM(fs_depth_varied); RM_SM(fs_mrt_1_zvar); RM_SM(vs_tiler_grid);
    #undef RM_SM

    const VkFlags RGBA_MASK =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkFormatProperties d32s8_fp = {0};
    if (vk.GetPhysicalDeviceFormatProperties)
        vk.GetPhysicalDeviceFormatProperties(pd, VK_FORMAT_D32_SFLOAT_S8_UINT, &d32s8_fp);
    int has_d32s8 = (d32s8_fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
    if (!has_d32s8)
        fprintf(stderr, "aurora-gpu-spill: D32_SFLOAT_S8_UINT unsupported as depth/stencil attachment; skipping d32fs8/s8\n");

    VkRenderPass all_rps[64]; int rp_n = 0;
    VkPipeline all_pipes[32]; int pn = 0;
    #define RM_RP(...) ({ VkRenderPass r_ = rm_make_rp(__VA_ARGS__); all_rps[rp_n++] = r_; r_; })
    #define RM_PK(...) ({ GfxPipe p_ = rm_make_gfx_pipe(__VA_ARGS__); all_pipes[pn++] = p_.pipe; p_; })

    VkRenderPass rp_hsr = RM_RP(dev, 1, VK_FORMAT_R8G8B8A8_UNORM,
        VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
        1, VK_FORMAT_D32_SFLOAT,
        VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE,
        VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE);

    GfxPipe p_hsr_opaque = RM_PK(dev, pl, rp_hsr, sm_vs_full_depth, sm_fs_hsr_solid,  1, 0, 1, 1, 0, VK_COMPARE_OP_LESS, RGBA_MASK, has_pep);
    GfxPipe p_hsr_blend  = RM_PK(dev, pl, rp_hsr, sm_vs_full_depth, sm_fs_hsr_solid,  1, 1, 1, 0, 0, VK_COMPARE_OP_LESS, RGBA_MASK, has_pep);
    GfxPipe p_hsr_disc_p = RM_PK(dev, pl, rp_hsr, sm_vs_full_depth, sm_fs_hsr_disc_p, 1, 0, 1, 1, 0, VK_COMPARE_OP_LESS, RGBA_MASK, has_pep);
    GfxPipe p_hsr_disc_f = RM_PK(dev, pl, rp_hsr, sm_vs_full_depth, sm_fs_hsr_disc_f, 1, 0, 1, 1, 0, VK_COMPARE_OP_LESS, RGBA_MASK, has_pep);

    VkRenderPass rp_blend = RM_RP(dev, 1, VK_FORMAT_R8G8B8A8_UNORM,
        VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
        0, VK_FORMAT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
        VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE);
    GfxPipe p_blend_off = RM_PK(dev, pl, rp_blend, sm_vs_full_depth, sm_fs_blend_const, 1, 0, 0, 0, 0, VK_COMPARE_OP_ALWAYS, RGBA_MASK, has_pep);
    GfxPipe p_blend_on  = RM_PK(dev, pl, rp_blend, sm_vs_full_depth, sm_fs_blend_const, 1, 1, 0, 0, 0, VK_COMPARE_OP_ALWAYS, RGBA_MASK, has_pep);

    static const uint32_t CFMT[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT};
    static const int CATT[3] = {1, 2, 4};
    static const uint32_t LOPS[3] = {VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_LOAD_OP_LOAD};
    static const char *LNAM[3] = {"dont_care", "clear", "load"};
    VkShaderModule fsmrt[3] = {sm_fs_mrt_1, sm_fs_mrt_2, sm_fs_mrt_4};
    VkRenderPass rp_load[2][3][3];
    GfxPipe p_load[2][3];
    memset(rp_load, 0, sizeof rp_load);
    memset(p_load, 0, sizeof p_load);
    for (int f = 0; f < 2; f++) {
        for (int a = 0; a < 3; a++) {
            if ((uint32_t)CATT[a] > pr->limits.maxColorAttachments) continue;
            for (int l = 0; l < 3; l++) {
                rp_load[f][a][l] = RM_RP(dev, CATT[a], CFMT[f], LOPS[l], VK_ATTACHMENT_STORE_OP_STORE,
                    0, VK_FORMAT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                    VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE);
            }
            p_load[f][a] = RM_PK(dev, pl, rp_load[f][a][0], sm_vs_full_depth, fsmrt[a], CATT[a], 0, 0, 0, 0, VK_COMPARE_OP_ALWAYS, RGBA_MASK, has_pep);
        }
    }

    static const uint32_t DFMT[2] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT};
    static const char *DNAM[2] = {"d32f", "d32fs8"};
    VkRenderPass rp_zls[2][2][4];
    GfxPipe p_zls[2][2];
    memset(rp_zls, 0, sizeof rp_zls);
    memset(p_zls, 0, sizeof p_zls);
    int n_dfmt = has_d32s8 ? 2 : 1;
    for (int df = 0; df < n_dfmt; df++) {
        for (int kd = 0; kd < 2; kd++) {
            for (int op = 0; op < 4; op++) {
                uint32_t zl = (op & 2) ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
                uint32_t zs = (op & 1) ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
                rp_zls[df][kd][op] = RM_RP(dev, kd, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, kd ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE,
                    1, DFMT[df], zl, zs, zl, zs);
            }
            p_zls[df][kd] = RM_PK(dev, pl, rp_zls[df][kd][1], sm_vs_full_depth,
                kd ? sm_fs_mrt_1_zvar : sm_fs_depth_varied, kd, 0, 1, 1, df, VK_COMPARE_OP_ALWAYS, RGBA_MASK, has_pep);
        }
    }
    VkRenderPass rp_s_clr_dc = 0, rp_s_load_store = 0;
    GfxPipe p_s_only;
    memset(&p_s_only, 0, sizeof p_s_only);
    if (has_d32s8) {
        rp_s_clr_dc = RM_RP(dev, 0, VK_FORMAT_R8G8B8A8_UNORM,
            VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
            1, VK_FORMAT_D32_SFLOAT_S8_UINT,
            VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
            VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE);
        rp_s_load_store = RM_RP(dev, 0, VK_FORMAT_R8G8B8A8_UNORM,
            VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
            1, VK_FORMAT_D32_SFLOAT_S8_UINT,
            VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
            VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
        p_s_only = RM_PK(dev, pl, rp_s_load_store, sm_vs_full_depth, sm_fs_depth_only, 0, 0, 0, 0, 1, VK_COMPARE_OP_ALWAYS, 0, has_pep);
    }

    VkRenderPass rp_tiler = RM_RP(dev, 1, VK_FORMAT_R8G8B8A8_UNORM,
        VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
        0, VK_FORMAT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
        VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE);
    GfxPipe p_tiler = RM_PK(dev, pl, rp_tiler, sm_vs_tiler_grid, sm_fs_depth_only, 1, 0, 0, 0, 0, VK_COMPARE_OP_ALWAYS, 0, has_pep);
    #undef RM_RP
    #undef RM_PK

    const uint32_t W = 1920, H = 1080;
    VkClearValue clr_cd[2] = {
        {.color = {.float32 = {0.1f, 0.2f, 0.3f, 1.0f}}},
        {.depthStencil = {1.0f, 0}},
    };
    VkClearValue clr_c4[4];
    for (int i = 0; i < 4; i++) clr_c4[i].color = (VkClearColorValue){.float32 = {0.1f * (i + 1), 0.2f, 0.3f, 1.0f}};
    VkClearValue clr_d = {.depthStencil = {1.0f, 0}};

    /* 8-pass P-state warmup */
    RmTargetObj t_hsr = rm_make_target(dev, mp, rp_hsr, 1, VK_FORMAT_R8G8B8A8_UNORM, 1, VK_FORMAT_D32_SFLOAT, W, H);
    {
        double a, b, c, d;
        rm_measure_layers(dev, q, cb, qp, fen, period, rp_hsr, &t_hsr, p_hsr_blend.pipe, pl, 2, clr_cd, 4, 0, 0, 0.5f, 3, 0, 0, 8, &a, &b, &c, &d);
    }

    /* 1. rm_hsr: 1, 2, 4, 8 fullscreen layers */
    {
        static const int LS[4] = {1, 2, 4, 8};
        struct { const char *var; GfxPipe *gp; int order; uint32_t mode; float alpha; } cfg[5] = {
            {"opaque_f2b",      &p_hsr_opaque, 1, 0, 1.0f},
            {"opaque_b2f",      &p_hsr_opaque, 2, 0, 1.0f},
            {"alpha_blend",     &p_hsr_blend,  0, 0, 0.5f},
            {"discard_partial", &p_hsr_disc_p, 1, 1, 1.0f},
            {"discard_full",    &p_hsr_disc_f, 1, 2, 1.0f},
        };
        for (int ci = 0; ci < 5; ci++) {
            for (int li = 0; li < 4; li++) {
                double med, q1, q3, sp;
                rm_measure_layers(dev, q, cb, qp, fen, period, rp_hsr, &t_hsr, cfg[ci].gp->pipe, pl,
                    2, clr_cd, LS[li], cfg[ci].order, cfg[ci].mode, cfg[ci].alpha, 3, 0, 0,
                    iters, &med, &q1, &q3, &sp);
                rm_emit_row("rm_hsr", chip, pr, drv, cfg[ci].var, "rgba8", cfg[ci].var,
                            W, H, (uint32_t)LS[li], (uint32_t)LS[li], (uint32_t)(LS[li] * 3), (uint32_t)LS[li],
                            1, "clear", "store", "d32f", &cfg[ci].gp->vs, &cfg[ci].gp->fs, med, q1, q3, sp);
            }
        }
    }
    rm_destroy_target(dev, &t_hsr);

    /* 2. rm_blend_rop: 0-FMA blend_off vs blend_alpha across 1, 2, 4, 8 layers */
    {
        RmTargetObj t_bl = rm_make_target(dev, mp, rp_blend, 1, VK_FORMAT_R8G8B8A8_UNORM, 0, VK_FORMAT_UNDEFINED, W, H);
        static const int LS[4] = {1, 2, 4, 8};
        struct { const char *var; GfxPipe *gp; float alpha; } bcfg[2] = {
            {"blend_off",   &p_blend_off, 1.0f},
            {"blend_alpha", &p_blend_on,  0.5f},
        };
        for (int bi = 0; bi < 2; bi++) {
            for (int li = 0; li < 4; li++) {
                double med, q1, q3, sp;
                rm_measure_layers(dev, q, cb, qp, fen, period, rp_blend, &t_bl, bcfg[bi].gp->pipe, pl,
                    1, clr_cd, LS[li], 0, 0, bcfg[bi].alpha, 3, 0, 0,
                    iters, &med, &q1, &q3, &sp);
                rm_emit_row("rm_blend_rop", chip, pr, drv, bcfg[bi].var, "rgba8", bcfg[bi].var,
                            W, H, (uint32_t)LS[li], (uint32_t)LS[li], (uint32_t)(LS[li] * 3), (uint32_t)LS[li],
                            1, "clear", "store", "none", &bcfg[bi].gp->vs, &bcfg[bi].gp->fs, med, q1, q3, sp);
            }
        }
        rm_destroy_target(dev, &t_bl);
    }

    /* 3. rm_load_op: DONT_CARE vs CLEAR vs LOAD across 1, 2, 4 atts (rgba8 & rgba16f) */
    for (int f = 0; f < 2; f++) {
        const char *fn = f ? "rgba16f" : "rgba8";
        for (int a = 0; a < 3; a++) {
            if (!rp_load[f][a][0]) continue;
            RmTargetObj mt = rm_make_target(dev, mp, rp_load[f][a][0], CATT[a], CFMT[f], 0, VK_FORMAT_UNDEFINED, W, H);
            rm_prime_target(dev, q, cb, fen, rp_load[f][a][1], &mt, p_load[f][a].pipe, pl, CATT[a], clr_c4);
            for (int l = 0; l < 3; l++) {
                double med, q1, q3, sp;
                rm_measure_layers(dev, q, cb, qp, fen, period, rp_load[f][a][l], &mt, p_load[f][a].pipe, pl,
                    l == 1 ? CATT[a] : 0, l == 1 ? clr_c4 : NULL, 1, 0, 1, 1.0f, 3, 0, 0,
                    iters, &med, &q1, &q3, &sp);
                rm_emit_row("rm_load_op", chip, pr, drv, LNAM[l], fn, LNAM[l],
                            W, H, 1, 1, 3, (uint32_t)(CATT[a] * (f ? 8 : 4)),
                            CATT[a], LNAM[l], "store", "none", &p_load[f][a].vs, &p_load[f][a].fs, med, q1, q3, sp);
            }
            rm_destroy_target(dev, &mt);
        }
    }

    /* 4. rm_zls_depth: D32_SFLOAT & (if supported) D32_SFLOAT_S8_UINT depth-only, depth+color, stencil-only */
    for (int df = 0; df < n_dfmt; df++) {
        for (int kd = 0; kd < 2; kd++) {
            RmTargetObj zt = rm_make_target(dev, mp, rp_zls[df][kd][1], kd, VK_FORMAT_R8G8B8A8_UNORM, 1, DFMT[df], W, H);
            rm_prime_target(dev, q, cb, fen, rp_zls[df][kd][1], &zt, p_zls[df][kd].pipe, pl, kd ? 2 : 1, kd ? clr_cd : &clr_d);
            for (int op = 0; op < 4; op++) {
                const char *lo = (op & 2) ? "load" : "clear";
                const char *so = (op & 1) ? "store" : "dont_care";
                const char *m = kd ? "depth_color" : "depth_only";
                int nc = (op & 2) ? kd : (kd ? 2 : 1);
                const VkClearValue *cv = (op & 2) ? (kd ? clr_cd : NULL) : (kd ? clr_cd : &clr_d);
                double med, q1, q3, sp;
                rm_measure_layers(dev, q, cb, qp, fen, period, rp_zls[df][kd][op], &zt, p_zls[df][kd].pipe, pl,
                    nc, cv, 1, 0, 0, 1.0f, 3, 0, 0, iters, &med, &q1, &q3, &sp);
                rm_emit_row("rm_zls_depth", chip, pr, drv, m, kd ? "rgba8" : "none", m,
                            W, H, 1, 1, 3, (uint32_t)(df ? 5 : 4),
                            kd, lo, so, DNAM[df], &p_zls[df][kd].vs, &p_zls[df][kd].fs, med, q1, q3, sp);
            }
            if (df == 1 && kd == 0) {
                double med, q1, q3, sp;
                rm_measure_layers(dev, q, cb, qp, fen, period, rp_s_clr_dc, &zt, p_s_only.pipe, pl,
                    1, &clr_d, 1, 0, 0, 1.0f, 3, 0, 0, iters, &med, &q1, &q3, &sp);
                rm_emit_row("rm_zls_depth", chip, pr, drv, "stencil_only", "none", "stencil_only",
                            W, H, 1, 1, 3, 1, 0, "clear", "dont_care", "s8", &p_s_only.vs, &p_s_only.fs, med, q1, q3, sp);
                rm_measure_layers(dev, q, cb, qp, fen, period, rp_s_load_store, &zt, p_s_only.pipe, pl,
                    0, NULL, 1, 0, 0, 1.0f, 3, 0, 0, iters, &med, &q1, &q3, &sp);
                rm_emit_row("rm_zls_depth", chip, pr, drv, "stencil_only", "none", "stencil_only",
                            W, H, 1, 1, 3, 1, 0, "load", "store", "s8", &p_s_only.vs, &p_s_only.fs, med, q1, q3, sp);
            }
            rm_destroy_target(dev, &zt);
        }
    }

    /* 5. rm_tiler_bin: 64k, 256k, 1M triangles (offscreen, 1-tile, 4-tile, direct_64 vs indirect_64) */
    {
        const uint32_t TW = 1024, TH = 1024;
        const int N_IND = 64;
        RmTargetObj tt = rm_make_target(dev, mp, rp_tiler, 1, VK_FORMAT_R8G8B8A8_UNORM, 0, VK_FORMAT_UNDEFINED, TW, TH);
        VkDeviceMemory m_ind = 0;
        VkBuffer ind_buf = rm_make_buf(dev, mp, (VkDeviceSize)N_IND * sizeof(VkDrawIndirectCommand),
                                       VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &m_ind);
        static const uint32_t TRIS[3] = {65536u, 262144u, 1048576u};
        static const char *TMODE[3] = {"offscreen", "vis_1tile", "vis_4tile"};
        static const uint32_t TPILES[3] = {0u, 1u, 4u};
        for (int ti = 0; ti < 3; ti++) {
            uint32_t tris = TRIS[ti];
            uint32_t verts = tris * 3u;
            for (int mi = 0; mi < 3; mi++) {
                double med, q1, q3, sp;
                rm_measure_layers(dev, q, cb, qp, fen, period, rp_tiler, &tt, p_tiler.pipe, pl,
                    0, NULL, 1, 0, (uint32_t)mi, 1.0f, verts, 0, 0, iters, &med, &q1, &q3, &sp);
                rm_emit_row("rm_tiler_bin", chip, pr, drv, TMODE[mi], "rgba8", TMODE[mi],
                            TW, TH, 1, 1, verts, TPILES[mi], 1, "dont_care", "dont_care", "none",
                            &p_tiler.vs, &p_tiler.fs, med, q1, q3, sp);
            }
            uint32_t per = (tris / (uint32_t)N_IND) * 3u;
            double med, q1, q3, sp;
            rm_measure_layers(dev, q, cb, qp, fen, period, rp_tiler, &tt, p_tiler.pipe, pl,
                0, NULL, 1, 0, 1u, 1.0f, per, N_IND, 0, iters, &med, &q1, &q3, &sp);
            rm_emit_row("rm_tiler_bin", chip, pr, drv, "direct_64", "rgba8", "direct_64",
                        TW, TH, 1, (uint32_t)N_IND, per * (uint32_t)N_IND, 1u, 1, "dont_care", "dont_care", "none",
                        &p_tiler.vs, &p_tiler.fs, med, q1, q3, sp);
            VkDrawIndirectCommand *cmds = NULL;
            TEX_SETUP(vk.MapMemory(dev, m_ind, 0, VK_WHOLE_SIZE, 0, (void **)&cmds));
            for (int d = 0; d < N_IND; d++)
                cmds[d] = (VkDrawIndirectCommand){.vertexCount = per, .instanceCount = 1, .firstVertex = 0, .firstInstance = 0};
            vk.UnmapMemory(dev, m_ind);
            rm_measure_layers(dev, q, cb, qp, fen, period, rp_tiler, &tt, p_tiler.pipe, pl,
                0, NULL, 1, 0, 1u, 1.0f, per, N_IND, ind_buf, iters, &med, &q1, &q3, &sp);
            rm_emit_row("rm_tiler_bin", chip, pr, drv, "indirect_64", "rgba8", "indirect_64",
                        TW, TH, 1, (uint32_t)N_IND, per * (uint32_t)N_IND, 1u, 1, "dont_care", "dont_care", "none",
                        &p_tiler.vs, &p_tiler.fs, med, q1, q3, sp);
        }
        vk.DestroyBuffer(dev, ind_buf, 0);
        vk.FreeMemory(dev, m_ind, 0);
        rm_destroy_target(dev, &tt);
    }

    for (int i = 0; i < pn; i++) vk.DestroyPipeline(dev, all_pipes[i], 0);
    for (int i = 0; i < sm_n; i++) vk.DestroyShaderModule(dev, sms[i], 0);
    for (int i = 0; i < rp_n; i++) vk.DestroyRenderPass(dev, all_rps[i], 0);
    vk.DestroyPipelineLayout(dev, pl, 0);
}

#endif
