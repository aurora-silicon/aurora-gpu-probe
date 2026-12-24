#!/usr/bin/env python3
"""Generate precompiled SPIR-V .inc files for aurora-gpu-spill --suite rt.
Run only when changing the shaders; generated hw/vk/spv/rt_*.inc files are committed
so users can build aurora-gpu-probe with only gcc (no glslc or Vulkan SDK)."""
import os
import subprocess
import sys

HEADER = """#version 460
#extension GL_EXT_ray_query : require
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0) uniform accelerationStructureEXT u_tlas;
layout(set = 0, binding = 1) writeonly buffer OutBuf { float dst[]; };
layout(set = 0, binding = 2) readonly buffer InBuf { uint src_u[]; };
layout(push_constant) uniform PC {
    uint w;
    uint h;
    uint rays_per_thr;
    uint inner_mask;
    uint flags;
    uint tri_count;
    uint inst_count;
    uint pad;
    float origin_x;
    float origin_y;
    float origin_z;
    float t_max;
    float spread_x;
    float spread_y;
    float k1;
    float k2;
} pc;

uint wang_hash(uint s) {
    s = (s ^ 61u) ^ (s >> 16u);
    s *= 9u;
    s = s ^ (s >> 4u);
    s *= 0x27d4eb2du;
    s = s ^ (s >> 15u);
    return s;
}

float hash_u01(inout uint state) {
    state = wang_hash(state);
    return float(state & 0x00ffffffu) * (1.0 / 16777216.0);
}

vec3 make_dir(vec2 uv, inout uint rng, float div_amt) {
    if (div_amt <= 0.0) {
        return vec3(0.0, 0.0, 1.0);
    }
    float u1 = hash_u01(rng) * 2.0 - 1.0;
    float u2 = hash_u01(rng) * 2.0 - 1.0;
    vec3 d = vec3(u1 * div_amt, u2 * div_amt, 1.0);
    return normalize(d);
}
"""


def gen_trav_shader(divergent):
    div_expr = "pc.k1" if divergent else "0.0"
    return (
        HEADER
        + f"""
void main() {{
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= pc.w || gid.y >= pc.h) return;
    uint tid = gid.y * pc.w + gid.x;
    uint base = tid & pc.inner_mask;
    uint rng = src_u[base] ^ (tid * 747796405u + 2891336453u);
    vec2 uv = (vec2(gid) + 0.5) / vec2(float(pc.w), float(pc.h));
    vec3 base_o = vec3(pc.origin_x + (uv.x - 0.5) * pc.spread_x,
                       pc.origin_y + (uv.y - 0.5) * pc.spread_y,
                       pc.origin_z);
    float acc = 0.0;
    for (uint r = 0u; r < pc.rays_per_thr; r++) {{
        vec3 d = make_dir(uv, rng, {div_expr});
        vec3 o = base_o + vec3(0.0, 0.0, float(r & 3u) * pc.k2);
        rayQueryEXT rq;
        rayQueryInitializeEXT(rq, u_tlas, pc.flags, 0xFFu, o, 0.001, d, pc.t_max);
        while (rayQueryProceedEXT(rq)) {{
        }}
        uint ct = rayQueryGetIntersectionTypeEXT(rq, true);
        if (ct != gl_RayQueryCommittedIntersectionNoneEXT) {{
            acc += rayQueryGetIntersectionTEXT(rq, true);
        }} else {{
            acc += 0.001;
        }}
    }}
    dst[base] = acc;
}}
"""
    )


def gen_occ_shader(k_live):
    lines = [
        HEADER,
        "void main() {",
        "    uvec2 gid = gl_GlobalInvocationID.xy;",
        "    if (gid.x >= pc.w || gid.y >= pc.h) return;",
        "    uint tid = gid.y * pc.w + gid.x;",
        "    uint base = tid & pc.inner_mask;",
        "    uint rng = src_u[base] ^ (tid * 747796405u + 2891336453u);",
        "    vec2 uv = (vec2(gid) + 0.5) / vec2(float(pc.w), float(pc.h));",
        "    vec3 base_o = vec3(pc.origin_x + (uv.x - 0.5) * pc.spread_x,",
        "                       pc.origin_y + (uv.y - 0.5) * pc.spread_y,",
        "                       pc.origin_z);",
    ]
    if k_live > 0:
        lines.append("    float seed = uintBitsToFloat((rng & 0x007fffffu) | 0x3f000000u) * 0.5;")
    for i in range(k_live):
        if i == 0:
            lines.append("    float r0 = fma(seed, 1.0001, 0.131);")
        else:
            lines.append(f"    float r{i} = fma(r{i - 1}, 0.9997, {0.001 * (i + 1):.5f});")
    lines += [
        "    float acc = 0.0;",
        "    for (uint r = 0u; r < pc.rays_per_thr; r++) {",
        "        vec3 d = make_dir(uv, rng, pc.k1);",
        "        vec3 o = base_o + vec3(0.0, 0.0, float(r & 3u) * pc.k2);",
        "        rayQueryEXT rq;",
        "        rayQueryInitializeEXT(rq, u_tlas, pc.flags, 0xFFu, o, 0.001, d, pc.t_max);",
        "        while (rayQueryProceedEXT(rq)) {",
        "        }",
        "        if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {",
        "            acc += rayQueryGetIntersectionTEXT(rq, true);",
        "        } else {",
        "            acc += 0.001;",
        "        }",
    ]
    if k_live > 0:
        lines.append("        float mixv = acc * 1e-4 + 0.9999;")
        for i in range(k_live):
            nxt = (i + 1) % k_live
            lines.append(f"        r{i} = fma(r{i}, mixv, r{nxt} * 0.0001 + {0.00007 * (i + 1):.6f});")
        lines.append(f"        acc += r{k_live - 1} * 1e-5;")
    lines += [
        "    }",
        "    float out_v = acc;",
    ]
    for i in range(k_live):
        lines.append(f"    out_v = fma(out_v, 0.9999, r{i});")
    lines += [
        "    dst[base] = out_v;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def gen_scs_shader(full_attrs):
    if full_attrs:
        # Opaque geometry executes only the 5 pure SCS-resident committed hit fields beyond
        # TypeEXT: t, barycentrics, primitiveIndex, geometryIndex, frontFace.
        # InstanceCustomIndex, InstanceId, ObjectRayOrigin, and ObjectRayDirection are
        # intentionally excluded because they lower to device_load ops on M4/M5.
        body = """
        while (rayQueryProceedEXT(rq)) {
        }
        uint hit = rayQueryGetIntersectionTypeEXT(rq, true);
        if (hit == gl_RayQueryCommittedIntersectionTriangleEXT) {
            float ht = rayQueryGetIntersectionTEXT(rq, true);
            vec2 hb = rayQueryGetIntersectionBarycentricsEXT(rq, true);
            uint hp = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
            uint hg = rayQueryGetIntersectionGeometryIndexEXT(rq, true);
            bool hf = rayQueryGetIntersectionFrontFaceEXT(rq, true);
            acc += ht + hb.x + hb.y + float((hp + hg) & 15u) * 1e-3
                 + (hf ? 0.002 : 0.0);
        } else {
            acc += 0.001;
        }
"""
    else:
        body = """
        while (rayQueryProceedEXT(rq)) {
        }
        uint hit = rayQueryGetIntersectionTypeEXT(rq, true);
        acc += (hit != gl_RayQueryCommittedIntersectionNoneEXT) ? 1.0 : 0.001;
"""
    return (
        HEADER
        + f"""
void main() {{
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= pc.w || gid.y >= pc.h) return;
    uint tid = gid.y * pc.w + gid.x;
    uint base = tid & pc.inner_mask;
    uint rng = src_u[base] ^ (tid * 747796405u + 2891336453u);
    vec2 uv = (vec2(gid) + 0.5) / vec2(float(pc.w), float(pc.h));
    vec3 base_o = vec3(pc.origin_x + (uv.x - 0.5) * pc.spread_x,
                       pc.origin_y + (uv.y - 0.5) * pc.spread_y,
                       pc.origin_z);
    vec3 base_d = vec3(0.0, 0.0, pc.k2);
    float acc = 0.0;
    for (uint r = 0u; r < pc.rays_per_thr; r++) {{
        vec3 d = (pc.k1 > 0.0) ? make_dir(uv, rng, pc.k1) : base_d;
        rayQueryEXT rq;
        rayQueryInitializeEXT(rq, u_tlas, pc.flags, 0xFFu, base_o, 0.001, d, pc.t_max);
{body}
    }}
    dst[base] = acc;
}}
"""
    )


VARIANTS = [
    ("rt_trav_coh", lambda: gen_trav_shader(False)),
    ("rt_trav_div", lambda: gen_trav_shader(True)),
    ("rt_occ_k0",   lambda: gen_occ_shader(0)),
    ("rt_occ_k24",  lambda: gen_occ_shader(24)),
    ("rt_occ_k28",  lambda: gen_occ_shader(28)),
    ("rt_occ_k34",  lambda: gen_occ_shader(34)),
    ("rt_occ_k40",  lambda: gen_occ_shader(40)),
    ("rt_occ_k48",  lambda: gen_occ_shader(48)),
    ("rt_scs_min",  lambda: gen_scs_shader(False)),
    ("rt_scs_full", lambda: gen_scs_shader(True)),
]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    spv_dir = os.path.join(here, "spv")
    os.makedirs(spv_dir, exist_ok=True)
    for name, fn in VARIANTS:
        comp = os.path.join(spv_dir, f"{name}.comp")
        inc = os.path.join(spv_dir, f"{name}.inc")
        with open(comp, "w") as f:
            f.write(fn())
        subprocess.run(
            ["glslc", "--target-env=vulkan1.3", "-O", "-mfmt=num", "-o", inc, comp],
            check=True,
        )
        os.remove(comp)
    print(f"Generated {len(VARIANTS)} SPIR-V headers in {spv_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
