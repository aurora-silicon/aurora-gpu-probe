/* Vulkan rayQuery / BVH traversal & SCS calibration suite (--suite rt) for aurora-gpu-spill.
 * Included by hw/vk/spill.c after gfx_probe.h; shares VkApi, PipeStats, query_stats(),
 * occ_find_mem(), and print_json_str().
 * Measures:
 *   1. rt_trav_coh / rt_trav_div - coherent vs divergent traversal across BLAS complexities
 *      (4k, 32k, 128k triangles) x TLAS instances (1, 16, 64), comparing PREFER_FAST_TRACE vs
 *      PREFER_FAST_BUILD (and emitting as_build rows for BLAS/TLAS build timings).
 *   2. rt_occ - rayQuery latency hiding across occupancy tiers (rt_occ_k{0,24,28,34,40,48}),
 *      skipping only variants that spill beyond the no-ring rt_occ_k0 baseline.
 *   3. rt_scs - pure SCS-resident committed hit-attribute fetch overhead (5 fields beyond
 *      TypeEXT: t, barycentrics, primitiveIndex, geometryIndex, frontFace; identical ray
 *      flags 0x00) on hit-all vs miss-all rays.
 * Graceful non-RT skip: if the device lacks required RT extensions/features/procs, emits
 * a single {"test":"rt_skip",...,"reason":"no_ray_query"} JSONL row and returns 0. */
#ifndef RT_PROBE_H
#define RT_PROBE_H

#include <math.h>

static const uint32_t spv_rt_trav_coh[] = {
#include "spv/rt_trav_coh.inc"
};
static const uint32_t spv_rt_trav_div[] = {
#include "spv/rt_trav_div.inc"
};
static const uint32_t spv_rt_occ_k0[] = {
#include "spv/rt_occ_k0.inc"
};
static const uint32_t spv_rt_occ_k24[] = {
#include "spv/rt_occ_k24.inc"
};
static const uint32_t spv_rt_occ_k28[] = {
#include "spv/rt_occ_k28.inc"
};
static const uint32_t spv_rt_occ_k34[] = {
#include "spv/rt_occ_k34.inc"
};
static const uint32_t spv_rt_occ_k40[] = {
#include "spv/rt_occ_k40.inc"
};
static const uint32_t spv_rt_occ_k48[] = {
#include "spv/rt_occ_k48.inc"
};
static const uint32_t spv_rt_scs_min[] = {
#include "spv/rt_scs_min.inc"
};
static const uint32_t spv_rt_scs_full[] = {
#include "spv/rt_scs_full.inc"
};

typedef struct {
    VkPipeline pipe;
    VkShaderModule sm;
    PipeStats st;
} RtCompiledPipe;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceSize size;
    VkDeviceAddress addr;
} RtBufObj;

typedef struct {
    VkAccelerationStructureKHR as;
    RtBufObj buf;
    VkDeviceAddress addr;
    double build_us;
} RtAsObj;

typedef struct {
    uint32_t w, h, rays_per_thr, inner_mask, flags, tri_count, inst_count, pad;
    float origin_x, origin_y, origin_z, t_max;
    float spread_x, spread_y, k1, k2;
} RtPC;

static void rt_emit_skip(const char *chip, const VkPhysicalDeviceProperties *pr,
                         const VkPhysicalDeviceDriverProperties *drv,
                         int has_as, int has_rq, int has_dh, int has_bda) {
    fprintf(stderr, "aurora-gpu-spill: skipping rt on %s (%s): no_ray_query (as=%d rq=%d dh=%d bda=%d)\n",
            chip, pr->deviceName, has_as, has_rq, has_dh, has_bda);
    printf("{\"test\":\"rt_skip\",\"chip\":");
    print_json_str(chip);
    printf(",\"gpu\":");
    print_json_str(pr->deviceName);
    printf(",\"driver_name\":");
    print_json_str(drv->driverName);
    printf(",\"driver_info\":");
    print_json_str(drv->driverInfo);
    printf(",\"driver_version\":%u,\"reason\":\"no_ray_query\","
           "\"has_as\":%d,\"has_rq\":%d,\"has_dh\":%d,\"has_bda\":%d}\n",
           pr->driverVersion, has_as, has_rq, has_dh, has_bda);
    fflush(stdout);
}

static VkDeviceSize rt_align_up(VkDeviceSize v, VkDeviceSize a) {
    return a ? ((v + a - 1) & ~(a - 1)) : v;
}

static RtBufObj rt_make_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp, VkDeviceSize sz,
                            VkFlags usage, int host_visible, int need_bda) {
    RtBufObj o = {.size = sz};
    TEX_SETUP(vk.CreateBuffer(dev, &(VkBufferCreateInfo){T(BUFFER_CREATE_INFO), .size = sz, .usage = usage}, 0, &o.buf));
    VkMemoryRequirements r = {0};
    vk.GetBufferMemoryRequirements(dev, o.buf, &r);
    VkFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (host_visible)
        want |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryAllocateFlagsInfo afi = {
        T(MEMORY_ALLOCATE_FLAGS_INFO),
        .flags = need_bda ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0u,
    };
    TEX_SETUP(vk.AllocateMemory(dev, &(VkMemoryAllocateInfo){
        T(MEMORY_ALLOCATE_INFO),
        .pNext = need_bda ? &afi : NULL,
        .allocationSize = r.size,
        .memoryTypeIndex = occ_find_mem(mp, r.memoryTypeBits, want),
    }, 0, &o.mem));
    TEX_SETUP(vk.BindBufferMemory(dev, o.buf, o.mem, 0));
    if (need_bda) {
        VkBufferDeviceAddressInfo bdai = {T(BUFFER_DEVICE_ADDRESS_INFO), .buffer = o.buf};
        o.addr = vk.GetBufferDeviceAddress(dev, &bdai);
    }
    return o;
}

static void rt_destroy_buf(VkDevice dev, RtBufObj *o) {
    if (o->buf) vk.DestroyBuffer(dev, o->buf, 0);
    if (o->mem) vk.FreeMemory(dev, o->mem, 0);
    memset(o, 0, sizeof *o);
}

static RtCompiledPipe rt_compile_pipe(VkDevice dev, VkPipelineLayout pl, const uint32_t *code, size_t size,
                                      bool has_pep) {
    RtCompiledPipe cp = {0};
    TEX_SETUP(vk.CreateShaderModule(dev, &(VkShaderModuleCreateInfo){
        T(SHADER_MODULE_CREATE_INFO), .codeSize = size, .pCode = code}, 0, &cp.sm));
    VkFlags flags = has_pep ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u;
    TEX_SETUP(vk.CreateComputePipelines(dev, 0, 1, &(VkComputePipelineCreateInfo){
        T(COMPUTE_PIPELINE_CREATE_INFO),
        .flags = flags,
        .stage = {T(PIPELINE_SHADER_STAGE_CREATE_INFO), .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = cp.sm, .pName = "main"},
        .layout = pl}, 0, &cp.pipe));
    if (has_pep) cp.st = query_stats(dev, cp.pipe);
    return cp;
}

static void rt_destroy_pipe(VkDevice dev, RtCompiledPipe *cp) {
    if (cp->pipe) vk.DestroyPipeline(dev, cp->pipe, 0);
    if (cp->sm) vk.DestroyShaderModule(dev, cp->sm, 0);
    memset(cp, 0, sizeof *cp);
}

static void rt_destroy_as(VkDevice dev, RtAsObj *o) {
    if (o->as) vk.DestroyAccelerationStructureKHR(dev, o->as, 0);
    rt_destroy_buf(dev, &o->buf);
    memset(o, 0, sizeof *o);
}

static RtAsObj rt_build_grid_blas(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                                  VkQueue q, VkCommandBuffer cb, VkQueryPool qp, VkFence fen, double period,
                                  uint32_t scratch_align, uint32_t nx, uint32_t ny,
                                  VkFlags build_flags, uint32_t *out_tris) {
    uint32_t tris = nx * ny * 2u;
    uint32_t verts = tris * 3u;
    *out_tris = tris;

    VkDeviceSize vb_sz = (VkDeviceSize)verts * sizeof(float) * 3u;
    RtBufObj vb = rt_make_buf(dev, mp, vb_sz,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        1, 1);
    float *vp = NULL;
    TEX_SETUP(vk.MapMemory(dev, vb.mem, 0, VK_WHOLE_SIZE, 0, (void **)&vp));
    size_t vi = 0;
    for (uint32_t y = 0; y < ny; y++) {
        for (uint32_t x = 0; x < nx; x++) {
            float x0 = ((float)x / (float)nx - 0.5f) * 2.0f;
            float x1 = ((float)(x + 1u) / (float)nx - 0.5f) * 2.0f;
            float y0 = ((float)y / (float)ny - 0.5f) * 2.0f;
            float y1 = ((float)(y + 1u) / (float)ny - 0.5f) * 2.0f;
            float z00 = 0.25f * sinf(x0 * 6.0f + y0 * 4.0f) + 0.15f * cosf((float)((x ^ y) & 3u));
            float z10 = 0.25f * sinf(x1 * 6.0f + y0 * 4.0f) + 0.15f * cosf((float)(((x + 1u) ^ y) & 3u));
            float z01 = 0.25f * sinf(x0 * 6.0f + y1 * 4.0f) + 0.15f * cosf((float)((x ^ (y + 1u)) & 3u));
            float z11 = 0.25f * sinf(x1 * 6.0f + y1 * 4.0f) + 0.15f * cosf((float)(((x + 1u) ^ (y + 1u)) & 3u));
            vp[vi++] = x0; vp[vi++] = y0; vp[vi++] = z00;
            vp[vi++] = x1; vp[vi++] = y0; vp[vi++] = z10;
            vp[vi++] = x1; vp[vi++] = y1; vp[vi++] = z11;
            vp[vi++] = x0; vp[vi++] = y0; vp[vi++] = z00;
            vp[vi++] = x1; vp[vi++] = y1; vp[vi++] = z11;
            vp[vi++] = x0; vp[vi++] = y1; vp[vi++] = z01;
        }
    }
    vk.UnmapMemory(dev, vb.mem);

    VkAccelerationStructureGeometryKHR geom = {
        T(ACCELERATION_STRUCTURE_GEOMETRY_KHR),
        .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
        .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
        .geometry.triangles = {
            T(ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR),
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
            .vertexData.deviceAddress = vb.addr,
            .vertexStride = sizeof(float) * 3u,
            .maxVertex = verts - 1u,
            .indexType = VK_INDEX_TYPE_NONE_KHR,
        },
    };
    VkAccelerationStructureBuildGeometryInfoKHR bgi = {
        T(ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR),
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        .flags = build_flags,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .geometryCount = 1,
        .pGeometries = &geom,
    };
    VkAccelerationStructureBuildSizesInfoKHR bsi = {T(ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR)};
    vk.GetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &tris, &bsi);

    RtAsObj out = {0};
    out.buf = rt_make_buf(dev, mp, rt_align_up(bsi.accelerationStructureSize, 256),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        0, 1);
    TEX_SETUP(vk.CreateAccelerationStructureKHR(dev, &(VkAccelerationStructureCreateInfoKHR){
        T(ACCELERATION_STRUCTURE_CREATE_INFO_KHR),
        .buffer = out.buf.buf,
        .offset = 0,
        .size = bsi.accelerationStructureSize,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
    }, 0, &out.as));

    RtBufObj scratch = rt_make_buf(dev, mp, rt_align_up(bsi.buildScratchSize, scratch_align) + scratch_align,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, 0, 1);
    bgi.dstAccelerationStructure = out.as;
    bgi.scratchData.deviceAddress = rt_align_up(scratch.addr, scratch_align);
    VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = tris};
    const VkAccelerationStructureBuildRangeInfoKHR *prange = &range;

    CHECK(vk.ResetCommandBuffer(cb, 0));
    CHECK(vk.BeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){T(COMMAND_BUFFER_BEGIN_INFO)}));
    vk.CmdResetQueryPool(cb, qp, 0, 2);
    vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    vk.CmdBuildAccelerationStructuresKHR(cb, 1, &bgi, &prange);
    vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    VkMemoryBarrier blas_to_tlas = {
        T(MEMORY_BARRIER),
        .srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT,
    };
    vk.CmdPipelineBarrier(cb,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &blas_to_tlas, 0, NULL, 0, NULL);
    CHECK(vk.EndCommandBuffer(cb));
    CHECK(vk.QueueSubmit(q, 1, &(VkSubmitInfo){T(SUBMIT_INFO), .commandBufferCount = 1, .pCommandBuffers = &cb}, fen));
    CHECK(vk.WaitForFences(dev, 1, &fen, 1, 30000000000ull));
    CHECK(vk.ResetFences(dev, 1, &fen));
    uint64_t ts[2] = {0, 0};
    CHECK(vk.GetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    out.build_us = (double)(ts[1] - ts[0]) * period * 1e-3;

    VkAccelerationStructureDeviceAddressInfoKHR adai = {
        T(ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR), .accelerationStructure = out.as};
    out.addr = vk.GetAccelerationStructureDeviceAddressKHR(dev, &adai);

    rt_destroy_buf(dev, &scratch);
    rt_destroy_buf(dev, &vb);
    return out;
}

static RtAsObj rt_build_tlas(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                             VkQueue q, VkCommandBuffer cb, VkQueryPool qp, VkFence fen, double period,
                             uint32_t scratch_align, VkDeviceAddress blas_addr, uint32_t inst_count,
                             VkFlags build_flags) {
    VkDeviceSize ib_sz = (VkDeviceSize)inst_count * sizeof(VkAccelerationStructureInstanceKHR);
    RtBufObj ib = rt_make_buf(dev, mp, rt_align_up(ib_sz, 16),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        1, 1);
    VkAccelerationStructureInstanceKHR *inst = NULL;
    TEX_SETUP(vk.MapMemory(dev, ib.mem, 0, VK_WHOLE_SIZE, 0, (void **)&inst));
    uint32_t gx = (inst_count >= 16u) ? 4u : 1u;
    uint32_t gy = (inst_count >= 16u) ? 4u : 1u;
    for (uint32_t i = 0; i < inst_count; i++) {
        uint32_t ix = i % gx;
        uint32_t iy = (i / gx) % gy;
        uint32_t iz = i / (gx * gy);
        float tx = ((float)ix - 0.5f * (float)(gx - 1u)) * 1.4f;
        float ty = ((float)iy - 0.5f * (float)(gy - 1u)) * 1.4f;
        float tz = (float)iz * 0.9f;
        float scale = (inst_count == 1u) ? 2.5f : 0.9f;
        memset(&inst[i], 0, sizeof inst[i]);
        inst[i].transform.matrix[0][0] = scale;
        inst[i].transform.matrix[1][1] = scale;
        inst[i].transform.matrix[2][2] = scale;
        inst[i].transform.matrix[0][3] = tx;
        inst[i].transform.matrix[1][3] = ty;
        inst[i].transform.matrix[2][3] = tz;
        inst[i].instanceCustomIndex = i & 0x00ffffffu;
        inst[i].mask = 0xFFu;
        inst[i].instanceShaderBindingTableRecordOffset = 0;
        inst[i].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR |
                        VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR;
        inst[i].accelerationStructureReference = blas_addr;
    }
    vk.UnmapMemory(dev, ib.mem);

    VkAccelerationStructureGeometryKHR geom = {
        T(ACCELERATION_STRUCTURE_GEOMETRY_KHR),
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .geometry.instances = {
            T(ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR),
            .arrayOfPointers = VK_FALSE,
            .data.deviceAddress = ib.addr,
        },
    };
    VkAccelerationStructureBuildGeometryInfoKHR bgi = {
        T(ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR),
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        .flags = build_flags,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .geometryCount = 1,
        .pGeometries = &geom,
    };
    VkAccelerationStructureBuildSizesInfoKHR bsi = {T(ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR)};
    vk.GetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &inst_count, &bsi);

    RtAsObj out = {0};
    out.buf = rt_make_buf(dev, mp, rt_align_up(bsi.accelerationStructureSize, 256),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        0, 1);
    TEX_SETUP(vk.CreateAccelerationStructureKHR(dev, &(VkAccelerationStructureCreateInfoKHR){
        T(ACCELERATION_STRUCTURE_CREATE_INFO_KHR),
        .buffer = out.buf.buf,
        .offset = 0,
        .size = bsi.accelerationStructureSize,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
    }, 0, &out.as));

    RtBufObj scratch = rt_make_buf(dev, mp, rt_align_up(bsi.buildScratchSize, scratch_align) + scratch_align,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, 0, 1);
    bgi.dstAccelerationStructure = out.as;
    bgi.scratchData.deviceAddress = rt_align_up(scratch.addr, scratch_align);
    VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = inst_count};
    const VkAccelerationStructureBuildRangeInfoKHR *prange = &range;

    CHECK(vk.ResetCommandBuffer(cb, 0));
    CHECK(vk.BeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){T(COMMAND_BUFFER_BEGIN_INFO)}));
    vk.CmdResetQueryPool(cb, qp, 0, 2);
    vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    vk.CmdBuildAccelerationStructuresKHR(cb, 1, &bgi, &prange);
    vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    VkMemoryBarrier blas_to_tlas = {
        T(MEMORY_BARRIER),
        .srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT,
    };
    vk.CmdPipelineBarrier(cb,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &blas_to_tlas, 0, NULL, 0, NULL);
    CHECK(vk.EndCommandBuffer(cb));
    CHECK(vk.QueueSubmit(q, 1, &(VkSubmitInfo){T(SUBMIT_INFO), .commandBufferCount = 1, .pCommandBuffers = &cb}, fen));
    CHECK(vk.WaitForFences(dev, 1, &fen, 1, 30000000000ull));
    CHECK(vk.ResetFences(dev, 1, &fen));
    uint64_t ts[2] = {0, 0};
    CHECK(vk.GetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    out.build_us = (double)(ts[1] - ts[0]) * period * 1e-3;

    rt_destroy_buf(dev, &scratch);
    rt_destroy_buf(dev, &ib);
    return out;
}

static void rt_bind_tlas(VkDevice dev, VkDescriptorSet ds, VkAccelerationStructureKHR tlas) {
    VkWriteDescriptorSetAccelerationStructureKHR das = {
        T(WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR),
        .accelerationStructureCount = 1,
        .pAccelerationStructures = &tlas,
    };
    VkWriteDescriptorSet ws = {
        T(WRITE_DESCRIPTOR_SET),
        .pNext = &das,
        .dstSet = ds,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
    };
    vk.UpdateDescriptorSets(dev, 1, &ws, 0, 0);
}

static void rt_measure_one(VkDevice dev, VkQueue q, VkCommandBuffer cb, VkQueryPool qp, VkFence fen,
                           double period, VkPipeline pipe, VkPipelineLayout pl, VkDescriptorSet ds,
                           const RtPC *pc, int iters, double *med, double *q1, double *q3, double *sp) {
    double vals[64];
    for (int it = -4; it < iters; it++) {
        CHECK(vk.ResetCommandBuffer(cb, 0));
        CHECK(vk.BeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){T(COMMAND_BUFFER_BEGIN_INFO)}));
        vk.CmdResetQueryPool(cb, qp, 0, 2);
        vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, 0);
        vk.CmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof *pc, pc);
        vk.CmdDispatch(cb, (pc->w + 7u) / 8u, (pc->h + 7u) / 8u, 1);
        vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        CHECK(vk.EndCommandBuffer(cb));
        CHECK(vk.QueueSubmit(q, 1, &(VkSubmitInfo){T(SUBMIT_INFO), .commandBufferCount = 1, .pCommandBuffers = &cb}, fen));
        CHECK(vk.WaitForFences(dev, 1, &fen, 1, 30000000000ull));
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

static void rt_emit_row(const char *test, const char *chip, const VkPhysicalDeviceProperties *pr,
                        const VkPhysicalDeviceDriverProperties *drv, const char *variant,
                        const char *build_mode, const char *coherence, int k_live,
                        uint32_t tri_count, uint32_t inst_count, uint32_t w, uint32_t h, uint32_t rays_per_thr,
                        const PipeStats *st, double med, double q1, double q3, double sp) {
    double total_rays = (double)w * (double)h * (double)rays_per_thr;
    double ns_per_ray = (total_rays > 0.0) ? (med * 1e3 / total_rays) : 0.0;
    double grays_per_sec = (med > 0.0) ? (total_rays / (med * 1e3)) : 0.0;
    printf("{\"test\":\"%s\",\"chip\":", test);
    print_json_str(chip);
    printf(",\"gpu\":");
    print_json_str(pr->deviceName);
    printf(",\"driver_name\":");
    print_json_str(drv->driverName);
    printf(",\"driver_info\":");
    print_json_str(drv->driverInfo);
    printf(",\"driver_version\":%u,\"variant\":\"%s\",\"build_mode\":\"%s\",\"coherence\":\"%s\","
           "\"k_live\":%d,\"tri_count\":%u,\"inst_count\":%u,\"w\":%u,\"h\":%u,\"rays_per_thr\":%u,"
           "\"total_rays\":%.0f,\"ns_per_ray\":%.4f,\"grays_per_sec\":%.4f,"
           "\"instrs\":%d,\"alu\":%d,\"code_size\":%d,\"gprs\":%d,\"scratch\":%d,\"threads\":%d,"
           "\"loops\":%d,\"spills\":%d,\"fills\":%d,\"us_med\":%.2f,\"us_q1\":%.2f,\"us_q3\":%.2f,\"spread\":%.3f}\n",
           pr->driverVersion, variant, build_mode, coherence,
           k_live, tri_count, inst_count, w, h, rays_per_thr,
           total_rays, ns_per_ray, grays_per_sec,
           st->instrs, st->alu, st->code_size, st->gprs, st->scratch, st->threads,
           st->loops, st->spills, st->fills, med, q1, q3, sp);
    fflush(stdout);
}

static void run_rt_suite(VkDevice dev, const VkPhysicalDeviceProperties *pr,
                         const VkPhysicalDeviceDriverProperties *drv,
                         const VkPhysicalDeviceMemoryProperties *mp,
                         VkQueue q, VkCommandBuffer cb, VkQueryPool qp, VkFence fen,
                         bool has_pep, uint32_t scratch_align, const char *chip, int iters) {
    LOAD_DEV(dev, DestroyBuffer);
    LOAD_DEV(dev, FreeMemory);
    LOAD_DEV(dev, DestroyDescriptorSetLayout);
    LOAD_DEV(dev, DestroyPipelineLayout);
    LOAD_DEV(dev, DestroyDescriptorPool);
    LOAD_DEV(dev, CmdPipelineBarrier);

    vk.GetBufferDeviceAddress = (PFN_vkGetBufferDeviceAddress)vk.GetDeviceProcAddr(dev, "vkGetBufferDeviceAddress");
    vk.CreateAccelerationStructureKHR = (PFN_vkCreateAccelerationStructureKHR)vk.GetDeviceProcAddr(dev, "vkCreateAccelerationStructureKHR");
    vk.DestroyAccelerationStructureKHR = (PFN_vkDestroyAccelerationStructureKHR)vk.GetDeviceProcAddr(dev, "vkDestroyAccelerationStructureKHR");
    vk.GetAccelerationStructureBuildSizesKHR = (PFN_vkGetAccelerationStructureBuildSizesKHR)vk.GetDeviceProcAddr(dev, "vkGetAccelerationStructureBuildSizesKHR");
    vk.CmdBuildAccelerationStructuresKHR = (PFN_vkCmdBuildAccelerationStructuresKHR)vk.GetDeviceProcAddr(dev, "vkCmdBuildAccelerationStructuresKHR");
    vk.GetAccelerationStructureDeviceAddressKHR = (PFN_vkGetAccelerationStructureDeviceAddressKHR)vk.GetDeviceProcAddr(dev, "vkGetAccelerationStructureDeviceAddressKHR");

    if (!vk.GetBufferDeviceAddress || !vk.CreateAccelerationStructureKHR || !vk.DestroyAccelerationStructureKHR ||
        !vk.GetAccelerationStructureBuildSizesKHR || !vk.CmdBuildAccelerationStructuresKHR ||
        !vk.GetAccelerationStructureDeviceAddressKHR) {
        rt_emit_skip(chip, pr, drv, 0, 0, 0, vk.GetBufferDeviceAddress != NULL);
        return;
    }

    if (!scratch_align) scratch_align = 256u;
    const double period = pr->limits.timestampPeriod;

    VkDescriptorSetLayoutBinding bindings[3] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayout dsl = 0; VkPipelineLayout pl = 0; VkDescriptorPool dp = 0; VkDescriptorSet ds = 0;
    TEX_SETUP(vk.CreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){T(DESCRIPTOR_SET_LAYOUT_CREATE_INFO),
        .bindingCount = 3, .pBindings = bindings}, 0, &dsl));
    TEX_SETUP(vk.CreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){T(PIPELINE_LAYOUT_CREATE_INFO),
        .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1,
        .pPushConstantRanges = &(VkPushConstantRange){VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RtPC)}}, 0, &pl));
    VkDescriptorPoolSize ps[2] = {
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
    };
    TEX_SETUP(vk.CreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){T(DESCRIPTOR_POOL_CREATE_INFO),
        .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = ps}, 0, &dp));
    TEX_SETUP(vk.AllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){T(DESCRIPTOR_SET_ALLOCATE_INFO),
        .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl}, &ds));

    struct { const char *name; const uint32_t *code; size_t size; int k_live; RtCompiledPipe p; } PROGS[] = {
        {"rt_trav_coh", spv_rt_trav_coh, sizeof spv_rt_trav_coh,  0, {0}},
        {"rt_trav_div", spv_rt_trav_div, sizeof spv_rt_trav_div,  0, {0}},
        {"rt_occ_k0",   spv_rt_occ_k0,   sizeof spv_rt_occ_k0,    0, {0}},
        {"rt_occ_k24",  spv_rt_occ_k24,  sizeof spv_rt_occ_k24,  24, {0}},
        {"rt_occ_k28",  spv_rt_occ_k28,  sizeof spv_rt_occ_k28,  28, {0}},
        {"rt_occ_k34",  spv_rt_occ_k34,  sizeof spv_rt_occ_k34,  34, {0}},
        {"rt_occ_k40",  spv_rt_occ_k40,  sizeof spv_rt_occ_k40,  40, {0}},
        {"rt_occ_k48",  spv_rt_occ_k48,  sizeof spv_rt_occ_k48,  48, {0}},
        {"rt_scs_min",  spv_rt_scs_min,  sizeof spv_rt_scs_min,   0, {0}},
        {"rt_scs_full", spv_rt_scs_full, sizeof spv_rt_scs_full,  0, {0}},
    };
    const int N_PROGS = (int)(sizeof PROGS / sizeof *PROGS);
    for (int i = 0; i < N_PROGS; i++)
        PROGS[i].p = rt_compile_pipe(dev, pl, PROGS[i].code, PROGS[i].size, has_pep);

    RtBufObj b_out = rt_make_buf(dev, mp, 16384u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1, 0);
    RtBufObj b_in = rt_make_buf(dev, mp, 16384u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1, 0);
    {
        uint32_t *u = NULL;
        TEX_SETUP(vk.MapMemory(dev, b_in.mem, 0, VK_WHOLE_SIZE, 0, (void **)&u));
        for (size_t i = 0; i < 4096u; i++) u[i] = (uint32_t)(i * 1664525u + 1013904223u);
        vk.UnmapMemory(dev, b_in.mem);
    }
    VkDescriptorBufferInfo bi[2] = {{b_out.buf, 0, VK_WHOLE_SIZE}, {b_in.buf, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet bws[2] = {
        {T(WRITE_DESCRIPTOR_SET), .dstSet = ds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[0]},
        {T(WRITE_DESCRIPTOR_SET), .dstSet = ds, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[1]},
    };
    vk.UpdateDescriptorSets(dev, 2, bws, 0, 0);

    static const struct { uint32_t nx, ny; } GRIDS[3] = {
        {32u, 64u},    /* 4,096 tris */
        {128u, 128u},  /* 32,768 tris */
        {256u, 256u},  /* 131,072 tris */
    };
    static const uint32_t INST_LIST[3] = {1u, 16u, 64u};
    static const struct { const char *name; VkFlags flags; } MODES[2] = {
        {"fast_trace", VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR},
        {"fast_build", VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR},
    };
    const uint32_t GW = 512u, GH = 512u, RPT = 4u;

    for (int mi = 0; mi < 2; mi++) {
        for (int gi = 0; gi < 3; gi++) {
            uint32_t tris = 0;
            RtAsObj blas = rt_build_grid_blas(dev, mp, q, cb, qp, fen, period, scratch_align,
                                              GRIDS[gi].nx, GRIDS[gi].ny, MODES[mi].flags, &tris);
            PipeStats zst = {0};
            rt_emit_row("as_build", chip, pr, drv, "blas", MODES[mi].name, "none",
                        0, tris, 1u, 0, 0, 0, &zst, blas.build_us, blas.build_us, blas.build_us, 1.0);

            for (int ii = 0; ii < 3; ii++) {
                uint32_t ic = INST_LIST[ii];
                if (gi == 0 && ic == 64u) continue;
                RtAsObj tlas = rt_build_tlas(dev, mp, q, cb, qp, fen, period, scratch_align,
                                             blas.addr, ic, MODES[mi].flags);
                rt_emit_row("as_build", chip, pr, drv, "tlas", MODES[mi].name, "none",
                            0, tris, ic, 0, 0, 0, &zst, tlas.build_us, tlas.build_us, tlas.build_us, 1.0);
                rt_bind_tlas(dev, ds, tlas.as);

                float spread = (ic == 1u) ? 4.5f : 5.2f;
                RtPC pc_coh = {GW, GH, RPT, 4095u, 0x01u, tris, ic, 0,
                               0.0f, 0.0f, -2.5f, 32.0f, spread, spread, 0.0f, 0.02f};
                RtPC pc_div = {GW, GH, RPT, 4095u, 0x01u, tris, ic, 0,
                               0.0f, 0.0f, -2.5f, 32.0f, spread, spread, 1.25f, 0.02f};
                double med, q1, q3, sp;
                rt_measure_one(dev, q, cb, qp, fen, period, PROGS[0].p.pipe, pl, ds, &pc_coh, iters, &med, &q1, &q3, &sp);
                rt_emit_row("rt_trav_coh", chip, pr, drv, "rt_trav_coh", MODES[mi].name, "coherent",
                            0, tris, ic, GW, GH, RPT, &PROGS[0].p.st, med, q1, q3, sp);
                rt_measure_one(dev, q, cb, qp, fen, period, PROGS[1].p.pipe, pl, ds, &pc_div, iters, &med, &q1, &q3, &sp);
                rt_emit_row("rt_trav_div", chip, pr, drv, "rt_trav_div", MODES[mi].name, "divergent",
                            0, tris, ic, GW, GH, RPT, &PROGS[1].p.st, med, q1, q3, sp);

                if (mi == 0 && gi == 1 && ic == 16u) {
                    int base_spills = PROGS[2].p.st.spills;
                    int base_scratch = PROGS[2].p.st.scratch;
                    RtPC pc_occ = {GW, GH, RPT, 4095u, 0x01u, tris, ic, 0,
                                   0.0f, 0.0f, -2.5f, 32.0f, spread, spread, 0.65f, 0.02f};
                    for (int oi = 2; oi <= 7; oi++) {
                        if (PROGS[oi].p.st.spills > base_spills + 2 || PROGS[oi].p.st.scratch > base_scratch + 64) {
                            fprintf(stderr, "skip %s: spilled past baseline (gprs=%d thr=%d spills=%d/%d scratch=%d/%d)\n",
                                    PROGS[oi].name, PROGS[oi].p.st.gprs, PROGS[oi].p.st.threads,
                                    PROGS[oi].p.st.spills, base_spills, PROGS[oi].p.st.scratch, base_scratch);
                            continue;
                        }
                        rt_measure_one(dev, q, cb, qp, fen, period, PROGS[oi].p.pipe, pl, ds, &pc_occ, iters, &med, &q1, &q3, &sp);
                        rt_emit_row("rt_occ", chip, pr, drv, PROGS[oi].name, MODES[mi].name, "mixed",
                                    PROGS[oi].k_live, tris, ic, GW, GH, RPT, &PROGS[oi].p.st, med, q1, q3, sp);
                    }

                    RtPC pc_hit = {GW, GH, RPT, 4095u, 0x00u, tris, ic, 0,
                                   0.0f, 0.0f, -2.5f, 32.0f, 4.0f, 4.0f, 0.0f, 1.0f};
                    RtPC pc_mis = {GW, GH, RPT, 4095u, 0x00u, tris, ic, 0,
                                   0.0f, 0.0f, -2.5f, 32.0f, 4.0f, 4.0f, 0.0f, -1.0f};
                    rt_measure_one(dev, q, cb, qp, fen, period, PROGS[8].p.pipe, pl, ds, &pc_hit, iters, &med, &q1, &q3, &sp);
                    rt_emit_row("rt_scs", chip, pr, drv, "rt_scs_min_hit",   MODES[mi].name, "hit",  0, tris, ic, GW, GH, RPT, &PROGS[8].p.st, med, q1, q3, sp);
                    rt_measure_one(dev, q, cb, qp, fen, period, PROGS[9].p.pipe, pl, ds, &pc_hit, iters, &med, &q1, &q3, &sp);
                    rt_emit_row("rt_scs", chip, pr, drv, "rt_scs_full_hit",  MODES[mi].name, "hit",  0, tris, ic, GW, GH, RPT, &PROGS[9].p.st, med, q1, q3, sp);
                    rt_measure_one(dev, q, cb, qp, fen, period, PROGS[8].p.pipe, pl, ds, &pc_mis, iters, &med, &q1, &q3, &sp);
                    rt_emit_row("rt_scs", chip, pr, drv, "rt_scs_min_miss",  MODES[mi].name, "miss", 0, tris, ic, GW, GH, RPT, &PROGS[8].p.st, med, q1, q3, sp);
                    rt_measure_one(dev, q, cb, qp, fen, period, PROGS[9].p.pipe, pl, ds, &pc_mis, iters, &med, &q1, &q3, &sp);
                    rt_emit_row("rt_scs", chip, pr, drv, "rt_scs_full_miss", MODES[mi].name, "miss", 0, tris, ic, GW, GH, RPT, &PROGS[9].p.st, med, q1, q3, sp);
                }

                rt_destroy_as(dev, &tlas);
            }
            rt_destroy_as(dev, &blas);
        }
    }

    for (int i = 0; i < N_PROGS; i++) rt_destroy_pipe(dev, &PROGS[i].p);
    rt_destroy_buf(dev, &b_out);
    rt_destroy_buf(dev, &b_in);
    vk.DestroyDescriptorPool(dev, dp, 0);
    vk.DestroyPipelineLayout(dev, pl, 0);
    vk.DestroyDescriptorSetLayout(dev, dsl, 0);
}

#endif
