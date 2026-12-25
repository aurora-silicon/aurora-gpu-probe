#!/usr/bin/env python3
"""Generate precompiled SPIR-V .inc files for aurora-gpu-spill --suite render_micro.
Run only when changing the shaders; generated hw/vk/spv/rm_*.inc files are committed
so users can build aurora-gpu-probe with only gcc (no glslc or Vulkan SDK)."""
import os
import subprocess
import sys

PC_DECL = """layout(push_constant) uniform PC {
    uint w;
    uint h;
    uint mode;
    uint layer_idx;
    float depth_val;
    float alpha_val;
    float inv_w;
    float inv_h;
    float k1;
    float k2;
    uint tri_count;
    uint grid_dim;
} pc;
"""


def vs_full_depth():
    return "#version 450\n" + PC_DECL + """void main() {
    vec2 p[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(p[gl_VertexIndex], pc.depth_val, 1.0);
}
"""


def fs_hsr(discard_mode):
    # discard_mode: 0 = opaque/blend, 1 = partial discard (checker), 2 = full discard (dynamic)
    lines = [
        "#version 450",
        PC_DECL,
        "layout(location = 0) out vec4 o0;",
        "void main() {",
        "    uvec2 ip = uvec2(gl_FragCoord.xy);",
    ]
    if discard_mode == 1:
        lines.append("    if (((ip.x + ip.y + pc.layer_idx) & 1u) == 0u) discard;")
    elif discard_mode == 2:
        lines.append("    if (pc.mode == 2u) discard;")
    lines += [
        "    vec2 uv = gl_FragCoord.xy * vec2(pc.inv_w, pc.inv_h);",
        "    float fl = float(pc.layer_idx) * 0.03125;",
        "    float a0 = uv.x + pc.k1 + fl;",
        "    float a1 = uv.y + pc.k2 - fl;",
        "    float a2 = uv.x * 0.75 + uv.y * 0.25 + fl;",
        "    float a3 = uv.y * 0.75 - uv.x * 0.25;",
    ]
    for j in range(64):
        d = j & 3
        s = (j + 1) & 3
        kk = "pc.k1" if (j & 1) == 0 else "pc.k2"
        lines.append(f"    a{d} = fma(a{d}, {kk}, a{s});")
    lines += [
        "    o0 = vec4(a0 * 0.001 + 0.25, a1 * 0.001 + 0.25, a2 * 0.001 + 0.25, pc.alpha_val);",
        "}",
    ]
    return "\n".join(lines) + "\n"


def fs_mrt_pattern(n_att):
    lines = ["#version 450", PC_DECL]
    for i in range(n_att):
        lines.append(f"layout(location = {i}) out vec4 o{i};")
    lines += [
        "void main() {",
        "    uvec2 p = uvec2(gl_FragCoord.xy);",
        "    uint h = p.x * 747796405u + p.y * 2891336453u + (pc.mode + pc.layer_idx) * 277803737u;",
        "    h = (h ^ (h >> 16u)) * 2246822519u;",
        "    vec4 base = vec4(float(h & 255u), float((h >> 8u) & 255u), float((h >> 16u) & 255u), float((h >> 24u) & 255u)) * (1.0 / 255.0);",
    ]
    for i in range(n_att):
        if i == 0:
            lines.append("    o0 = base;")
        else:
            lines.append(f"    o{i} = fract(base + vec4({0.17 * i:.2f}, {0.31 * i:.2f}, {0.43 * i:.2f}, {0.59 * i:.2f}));")
    lines.append("}")
    return "\n".join(lines) + "\n"


def fs_blend_const():
    # Pure 0-FMA dynamic color output for isolating tile-memory ROP/blend throughput.
    return "#version 450\n" + PC_DECL + """layout(location = 0) out vec4 o0;
void main() {
    float v = float(pc.layer_idx & 7u) * 0.125;
    o0 = vec4(pc.k1, pc.k2, v, pc.alpha_val);
}
"""


def fs_depth_only():
    # Minimal empty FS for tiler/binning and stencil-only passes (no color attachment outputs)
    return "#version 450\nvoid main() {}\n"


def fs_depth_varied():
    # Spatially varied gl_FragDepth defeats constant-plane Z compression in rm_zls_depth.
    return "#version 450\n" + PC_DECL + """void main() {
    uvec2 p = uvec2(gl_FragCoord.xy);
    uint h = p.x * 747796405u + p.y * 2891336453u + (pc.mode + pc.layer_idx) * 277803737u;
    h = (h ^ (h >> 16u)) * 2246822519u;
    gl_FragDepth = 0.05 + 0.90 * (float(h & 65535u) * (1.0 / 65535.0));
}
"""


def fs_mrt_1_zvar():
    # Incompressible 1-attachment color output paired with spatially varied gl_FragDepth.
    return "#version 450\n" + PC_DECL + """layout(location = 0) out vec4 o0;
void main() {
    uvec2 p = uvec2(gl_FragCoord.xy);
    uint h = p.x * 747796405u + p.y * 2891336453u + (pc.mode + pc.layer_idx) * 277803737u;
    h = (h ^ (h >> 16u)) * 2246822519u;
    o0 = vec4(float(h & 255u), float((h >> 8u) & 255u), float((h >> 16u) & 255u), float((h >> 24u) & 255u)) * (1.0 / 255.0);
    gl_FragDepth = 0.05 + 0.90 * (float(h & 65535u) * (1.0 / 65535.0));
}
"""


def vs_tiler_grid():
    # mode 0: offscreen culled
    # mode 1: small visible triangle cleanly inside 1 single 32x32 tile
    # mode 2: identical-shape/footprint visible triangle straddling a 2x2 tile corner (4 tiles)
    return "#version 450\n" + PC_DECL + """void main() {
    uint tri = uint(gl_VertexIndex) / 3u;
    uint vtx = uint(gl_VertexIndex) % 3u;
    if (pc.mode == 0u) {
        vec2 off = vec2(2.5 + float(tri & 15u) * 0.01, 2.5);
        vec2 c[3] = vec2[](vec2(0.0, 0.0), vec2(0.01, 0.0), vec2(0.0, 0.01));
        gl_Position = vec4(off + c[vtx], 0.5, 1.0);
        return;
    }
    uint tiles_x = max(1u, pc.w / 32u);
    uint tiles_y = max(1u, pc.h / 32u);
    uint tidx = tri % max(1u, tiles_x * tiles_y);
    uint tx = tidx % tiles_x;
    uint ty = tidx / tiles_x;
    vec2 c[3] = vec2[](vec2(-1.0, -1.0), vec2(2.2, -1.0), vec2(-1.0, 2.2));
    vec2 center_px;
    if (pc.mode == 1u) {
        center_px = vec2(float(tx * 32u + 16u), float(ty * 32u + 16u));
    } else {
        uint cx = min(tx, max(0u, tiles_x - 2u)) + 1u;
        uint cy = min(ty, max(0u, tiles_y - 2u)) + 1u;
        center_px = vec2(float(cx * 32u), float(cy * 32u));
    }
    vec2 px = center_px + c[vtx];
    vec2 ndc = px * vec2(2.0 * pc.inv_w, 2.0 * pc.inv_h) - 1.0;
    gl_Position = vec4(ndc, 0.5, 1.0);
}
"""


# Compile discard shaders with vulkan1.1 so glslc emits classic OpKill instead of
# DemoteToHelperInvocation (avoids requiring shaderDemoteToHelperInvocation feature,
# VUID-VkShaderModuleCreateInfo-pCode-08740).
SHADERS = [
    ("rm_vs_full_depth",   "vert", vs_full_depth,             "vulkan1.3"),
    ("rm_fs_hsr_solid",    "frag", lambda: fs_hsr(0),         "vulkan1.3"),
    ("rm_fs_hsr_disc_p",   "frag", lambda: fs_hsr(1),         "vulkan1.1"),
    ("rm_fs_hsr_disc_f",   "frag", lambda: fs_hsr(2),         "vulkan1.1"),
    ("rm_fs_blend_const",  "frag", fs_blend_const,            "vulkan1.3"),
    ("rm_fs_mrt_1",        "frag", lambda: fs_mrt_pattern(1), "vulkan1.3"),
    ("rm_fs_mrt_2",        "frag", lambda: fs_mrt_pattern(2), "vulkan1.3"),
    ("rm_fs_mrt_4",        "frag", lambda: fs_mrt_pattern(4), "vulkan1.3"),
    ("rm_fs_depth_only",   "frag", fs_depth_only,             "vulkan1.3"),
    ("rm_fs_depth_varied", "frag", fs_depth_varied,           "vulkan1.3"),
    ("rm_fs_mrt_1_zvar",   "frag", fs_mrt_1_zvar,             "vulkan1.3"),
    ("rm_vs_tiler_grid",   "vert", vs_tiler_grid,             "vulkan1.3"),
]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    spv_dir = os.path.join(here, "spv")
    os.makedirs(spv_dir, exist_ok=True)
    for name, stage, fn, env in SHADERS:
        src = os.path.join(spv_dir, f"{name}.{stage}")
        inc = os.path.join(spv_dir, f"{name}.inc")
        with open(src, "w") as f:
            f.write(fn())
        subprocess.run(
            ["glslc", f"--target-env={env}", "-O", "-mfmt=num", "-o", inc, src],
            check=True,
        )
        os.remove(src)
    print(f"Generated {len(SHADERS)} SPIR-V headers in {spv_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
