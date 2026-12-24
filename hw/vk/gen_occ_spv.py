#!/usr/bin/env python3
"""Generate precompiled SPIR-V .inc files for aurora-gpu-spill --suite occ.
Run only when changing the shaders; generated hw/vk/spv/occ_*.inc files are committed
so users can build aurora-gpu-probe with only gcc (no glslc or Vulkan SDK)."""
import os
import subprocess
import sys

HEADER = """#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0) uniform sampler2D u_tex;
layout(set = 0, binding = 1) readonly buffer InBuf { uint src_u[]; };
layout(set = 0, binding = 2) writeonly buffer OutBuf { float dst[]; };
layout(push_constant) uniform PC {
    uint w;
    uint h;
    uint rounds;
    uint inner;
    uint mask;
    uint line_mask;
    float wg_step_x;
    float wg_step_y;
    float inv_dim;
    float du;
    float dv;
    float k1;
    float k2;
    uint pad;
} pc;
"""


def gen_shader(kind, k_live):
    lines = [
        HEADER,
        "void main() {",
        "    uvec2 gid = gl_GlobalInvocationID.xy;",
        "    if (gid.x >= pc.w || gid.y >= pc.h) return;",
        "    uint tid = gid.y * pc.w + gid.x;",
        "    uint base = tid & pc.mask;",
        "    vec2 wg_org = vec2(gid >> 3u) * vec2(pc.wg_step_x, pc.wg_step_y);",
        "    vec2 uv = (wg_org + vec2(gid & 7u) + 0.5) * pc.inv_dim;",
        "    vec2 stp = vec2(pc.du, pc.dv);",
        "    float seed = uintBitsToFloat((src_u[base] & 0x007fffffu) | 0x3f000000u) * 0.5;",
    ]
    for i in range(k_live):
        if i == 0:
            lines.append("    float r0 = fma(seed, pc.k1, 0.131);")
        else:
            lines.append(f"    float r{i} = fma(r{i - 1}, pc.k2, {0.001 * (i + 1):.5f});")

    lines += [
        "    float a0 = uv.x + pc.k1;",
        "    float a1 = uv.y + pc.k2;",
        "    float a2 = uv.x * 0.75 + uv.y * 0.25;",
        "    float a3 = uv.y * 0.75 - uv.x * 0.25;",
        "    uint idx = (((tid >> 5u) & pc.line_mask) << 5u) | (tid & 31u);",
        "    for (uint r = 0u; r < pc.rounds; r++) {",
        "        for (uint m = 0u; m < pc.inner; m++) {",
    ]

    if kind == "alu":
        for j in range(16):
            d = j & 3
            s = (j + 1) & 3
            k = "pc.k1" if (j & 1) == 0 else "pc.k2"
            lines.append(f"            a{d} = fma(a{d}, {k}, a{s} + {0.00013 * (j + 1):.6f});")
    elif kind == "tex_b4":
        lines += [
            "            vec4 t0 = textureLod(u_tex, uv, 0.0);",
            "            vec4 t1 = textureLod(u_tex, uv + stp, 0.0);",
            "            vec4 t2 = textureLod(u_tex, uv + stp * 2.0, 0.0);",
            "            vec4 t3 = textureLod(u_tex, uv + stp * 3.0, 0.0);",
            "            a0 += t0.x; a1 += t1.x; a2 += t2.x; a3 += t3.x;",
            "            uv += stp * 4.0;",
        ]
    elif kind == "tex_b1":
        lines += [
            "            vec4 t0 = textureLod(u_tex, uv, 0.0);",
            "            uv += stp + vec2(t0.x * 1e-5, 0.0);",
            "            vec4 t1 = textureLod(u_tex, uv, 0.0);",
            "            uv += stp + vec2(t1.x * 1e-5, 0.0);",
            "            vec4 t2 = textureLod(u_tex, uv, 0.0);",
            "            uv += stp + vec2(t2.x * 1e-5, 0.0);",
            "            vec4 t3 = textureLod(u_tex, uv, 0.0);",
            "            uv += stp + vec2(t3.x * 1e-5, 0.0);",
            "            a0 += t0.x; a1 += t1.x; a2 += t2.x; a3 += t3.x;",
        ]
    elif kind == "ssbo_b1":
        lines += [
            "            idx = src_u[idx];",
            "            idx = src_u[idx];",
            "            idx = src_u[idx];",
            "            idx = src_u[idx];",
            "            a0 += float(idx & 255u) * 1e-4;",
        ]
    else:
        raise ValueError(f"unknown kind: {kind}")

    lines.append("        }")
    if k_live > 0:
        lines.append("        float mixv = a0 * 1e-4 + 0.9999;")
        for i in range(k_live):
            nxt = (i + 1) % k_live
            lines.append(f"        r{i} = fma(r{i}, mixv, r{nxt} * 0.0001 + {0.00007 * (i + 1):.6f});")
        lines.append(f"        a0 += r{k_live - 1} * 1e-5;")

    lines += [
        "    }",
        "    float out_v = a0 + a1 + a2 + a3 + float(idx & 15u);",
    ]
    for i in range(k_live):
        lines.append(f"    out_v = fma(out_v, 0.9999, r{i});")
    lines += [
        "    dst[base] = out_v;",
        "}",
    ]
    return "\n".join(lines) + "\n"


VARIANTS = [
    ("occ_alu_t1024",     "alu",     1024, 28),
    ("occ_alu_t832",      "alu",      832, 48),
    ("occ_alu_t768",      "alu",      768, 56),
    ("occ_alu_t640",      "alu",      640, 64),
    ("occ_alu_t512",      "alu",      512, 82),
    ("occ_alu_t384",      "alu",      384, 108),

    ("occ_tex_b4_t1024",  "tex_b4",  1024, 24),
    ("occ_tex_b4_t832",   "tex_b4",   832, 46),
    ("occ_tex_b4_t768",   "tex_b4",   768, 52),
    ("occ_tex_b4_t640",   "tex_b4",   640, 62),
    ("occ_tex_b4_t512",   "tex_b4",   512, 80),
    ("occ_tex_b4_t384",   "tex_b4",   384, 108),

    ("occ_tex_b1_t1024",  "tex_b1",  1024, 24),
    ("occ_tex_b1_t832",   "tex_b1",   832, 46),
    ("occ_tex_b1_t768",   "tex_b1",   768, 52),
    ("occ_tex_b1_t640",   "tex_b1",   640, 62),
    ("occ_tex_b1_t512",   "tex_b1",   512, 80),
    ("occ_tex_b1_t384",   "tex_b1",   384, 108),

    ("occ_ssbo_b1_t1024", "ssbo_b1", 1024, 36),
    ("occ_ssbo_b1_t832",  "ssbo_b1",  832, 52),
    ("occ_ssbo_b1_t768",  "ssbo_b1",  768, 58),
    ("occ_ssbo_b1_t640",  "ssbo_b1",  640, 68),
    ("occ_ssbo_b1_t512",  "ssbo_b1",  512, 84),
    ("occ_ssbo_b1_t384",  "ssbo_b1",  384, 112),
]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    spv_dir = os.path.join(here, "spv")
    os.makedirs(spv_dir, exist_ok=True)
    for name, kind, _thr, k_live in VARIANTS:
        comp = os.path.join(spv_dir, f"{name}.comp")
        inc = os.path.join(spv_dir, f"{name}.inc")
        with open(comp, "w") as f:
            f.write(gen_shader(kind, k_live))
        subprocess.run(
            ["glslc", "--target-env=vulkan1.3", "-O", "-mfmt=num", "-o", inc, comp],
            check=True,
        )
        os.remove(comp)
    print(f"Generated {len(VARIANTS)} SPIR-V headers in {spv_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
