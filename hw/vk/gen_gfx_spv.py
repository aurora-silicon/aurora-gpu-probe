#!/usr/bin/env python3
"""Generate precompiled SPIR-V .inc files for aurora-gpu-spill --suite gfx.
Run only when changing the shaders; generated hw/vk/spv/gfx_*.inc files are committed
so users can build aurora-gpu-probe with only gcc (no glslc or Vulkan SDK)."""
import os
import subprocess
import sys

PC_DECL = """layout(push_constant) uniform PC {
    uint w;
    uint h;
    uint rounds;
    uint mode;
    float inv_w;
    float inv_h;
    float du;
    float dv;
    float k1;
    float k2;
    uint pad0;
    uint pad1;
} pc;
"""


def vs_full():
    return """#version 450
void main() {
    vec2 p[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(p[gl_VertexIndex], 0.0, 1.0);
}
"""


def fs_null():
    return """#version 450
layout(location = 0) out vec4 o0;
void main() {
    o0 = vec4(0.25, 0.5, 0.75, 1.0);
}
"""


def fs_alu(k):
    lines = [
        "#version 450",
        PC_DECL,
        "layout(location = 0) out vec4 o0;",
        "void main() {",
        "    vec2 uv = gl_FragCoord.xy * vec2(pc.inv_w, pc.inv_h);",
        "    float a0 = uv.x + pc.k1;",
        "    float a1 = uv.y + pc.k2;",
        "    float a2 = uv.x * 0.75 + uv.y * 0.25;",
        "    float a3 = uv.y * 0.75 - uv.x * 0.25;",
        "    for (uint r = 0u; r < pc.rounds; r++) {",
    ]
    for j in range(k):
        d = j & 3
        s = (j + 1) & 3
        kk = "pc.k1" if (j & 1) == 0 else "pc.k2"
        lines.append(f"        a{d} = fma(a{d}, {kk}, a{s});")
    lines += [
        "    }",
        "    o0 = vec4(a0, a1, a2, a3) * 0.001 + 0.25;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def fs_tex(batch):
    lines = [
        "#version 450",
        "layout(set = 0, binding = 0) uniform sampler2D u_tex;",
        PC_DECL,
        "layout(location = 0) out vec4 o0;",
        "void main() {",
        "    vec2 uv = gl_FragCoord.xy * vec2(pc.inv_w, pc.inv_h);",
        "    vec2 stp = vec2(pc.du, pc.dv);",
        "    vec4 acc = vec4(0.0);",
        "    for (uint r = 0u; r < pc.rounds; r++) {",
    ]
    if batch == 4:
        for g in range(4):
            lines += [
                f"        vec4 t0_{g} = textureLod(u_tex, uv, 0.0);",
                f"        vec4 t1_{g} = textureLod(u_tex, uv + stp, 0.0);",
                f"        vec4 t2_{g} = textureLod(u_tex, uv + stp * 2.0, 0.0);",
                f"        vec4 t3_{g} = textureLod(u_tex, uv + stp * 3.0, 0.0);",
                f"        acc += (t0_{g} + t1_{g}) + (t2_{g} + t3_{g});",
                "        uv += stp * 4.0;",
            ]
    else:
        for g in range(16):
            lines += [
                f"        vec4 t_{g} = textureLod(u_tex, uv, 0.0);",
                f"        acc += t_{g};",
                f"        uv += stp + vec2(t_{g}.x * 1e-5, 0.0);",
            ]
    lines += [
        "    }",
        "    o0 = acc * 0.01 + 0.25;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def vs_interp(n_vec4, flat):
    q = "flat " if flat else ""
    lines = ["#version 450", PC_DECL]
    for i in range(n_vec4):
        lines.append(f"layout(location = {i}) {q}out vec4 v{i};")
    lines += [
        "void main() {",
        "    vec2 p[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));",
        "    vec2 pos = p[gl_VertexIndex];",
        "    gl_Position = vec4(pos, 0.0, 1.0);",
        "    uint base = uint(gl_VertexIndex) * 97u + uint(gl_InstanceIndex) * 131u + pc.mode * 17u;",
    ]
    for i in range(n_vec4):
        lines += [
            f"    uint h{i} = (base + {i * 37 + 11}u) * 747796405u + 2891336453u;",
            f"    h{i} = (h{i} ^ (h{i} >> 16u)) * 2246822519u;",
            f"    v{i} = vec4(float(h{i} & 255u), float((h{i} >> 8u) & 255u), float((h{i} >> 16u) & 255u), float((h{i} >> 24u) & 255u)) * 0.002 + vec4(pc.k1 * 0.5, pc.k2 * 0.5, pos.x * 0.1 + 0.5, pos.y * 0.1 + 0.5);",
        ]
    lines.append("}")
    return "\n".join(lines) + "\n"


def fs_interp(n_vec4, flat):
    q = "flat " if flat else ""
    lines = ["#version 450", PC_DECL]
    for i in range(n_vec4):
        lines.append(f"layout(location = {i}) {q}in vec4 v{i};")
    lines += [
        "layout(location = 0) out vec4 o0;",
        "void main() {",
        "    vec4 fc = vec4(gl_FragCoord.x * pc.inv_w, gl_FragCoord.y * pc.inv_h, 0.5, 0.25);",
        "    vec4 acc = fma(v0, fc, vec4(0.1));",
    ]
    for i in range(1, n_vec4):
        lines.append(f"    acc = fma(acc, v{i}, fc * 0.01 + vec4({0.01 * i + 0.05:.3f}));")
    lines += [
        "    o0 = acc * 0.01 + 0.125;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def fs_mrt(n_att):
    lines = ["#version 450", PC_DECL]
    for i in range(n_att):
        lines.append(f"layout(location = {i}) out vec4 o{i};")
    lines += [
        "void main() {",
        "    uvec2 p = uvec2(gl_FragCoord.xy);",
        "    uint h = p.x * 747796405u + p.y * 2891336453u + pc.mode * 277803737u;",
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


def vs_alu(k):
    lines = [
        "#version 450",
        PC_DECL,
        "layout(location = 0) in vec4 a0;",
        "void main() {",
        "    float fi = float(gl_InstanceIndex) * 0.001;",
        "    float s0 = a0.x + pc.k1 + fi;",
        "    float s1 = a0.y + pc.k2;",
        "    float s2 = a0.z + 0.37;",
        "    float s3 = a0.w + 0.71;",
    ]
    for j in range(k):
        d = j & 3
        s = (j + 1) & 3
        kk = "pc.k1" if (j & 1) == 0 else "pc.k2"
        lines.append(f"    s{d} = fma(s{d}, {kk}, s{s});")
    lines += [
        "    float out_v = s0 + s1 + s2 + s3;",
        "    gl_Position = vec4(2.0 + out_v * 1e-6, 2.0, 0.5, 1.0);",
        "}",
    ]
    return "\n".join(lines) + "\n"


def vs_attr(n_attr):
    lines = ["#version 450", PC_DECL]
    for i in range(n_attr):
        lines.append(f"layout(location = {i}) in vec4 a{i};")
    lines += [
        "void main() {",
        "    vec4 acc = a0;",
    ]
    for i in range(1, n_attr):
        lines.append(f"    acc += a{i};")
    lines += [
        "    float out_v = acc.x + acc.y + acc.z + acc.w + float(gl_InstanceIndex) * 0.001;",
        "    gl_Position = vec4(2.0 + out_v * 1e-6, 2.0, 0.5, 1.0);",
        "}",
    ]
    return "\n".join(lines) + "\n"


SHADERS = [
    ("gfx_vs_full", "vert", vs_full),
    ("gfx_fs_null", "frag", fs_null),
    ("gfx_fs_alu_16",  "frag", lambda: fs_alu(16)),
    ("gfx_fs_alu_64",  "frag", lambda: fs_alu(64)),
    ("gfx_fs_alu_128", "frag", lambda: fs_alu(128)),
    ("gfx_fs_alu_256", "frag", lambda: fs_alu(256)),
    ("gfx_fs_tex_b4",  "frag", lambda: fs_tex(4)),
    ("gfx_fs_tex_b1",  "frag", lambda: fs_tex(1)),
    ("gfx_vs_interp_smooth_1",  "vert", lambda: vs_interp(1, False)),
    ("gfx_vs_interp_smooth_4",  "vert", lambda: vs_interp(4, False)),
    ("gfx_vs_interp_smooth_8",  "vert", lambda: vs_interp(8, False)),
    ("gfx_vs_interp_smooth_16", "vert", lambda: vs_interp(16, False)),
    ("gfx_vs_interp_flat_1",    "vert", lambda: vs_interp(1, True)),
    ("gfx_vs_interp_flat_4",    "vert", lambda: vs_interp(4, True)),
    ("gfx_vs_interp_flat_8",    "vert", lambda: vs_interp(8, True)),
    ("gfx_vs_interp_flat_16",   "vert", lambda: vs_interp(16, True)),
    ("gfx_fs_interp_smooth_1",  "frag", lambda: fs_interp(1, False)),
    ("gfx_fs_interp_smooth_4",  "frag", lambda: fs_interp(4, False)),
    ("gfx_fs_interp_smooth_8",  "frag", lambda: fs_interp(8, False)),
    ("gfx_fs_interp_smooth_16", "frag", lambda: fs_interp(16, False)),
    ("gfx_fs_interp_flat_1",    "frag", lambda: fs_interp(1, True)),
    ("gfx_fs_interp_flat_4",    "frag", lambda: fs_interp(4, True)),
    ("gfx_fs_interp_flat_8",    "frag", lambda: fs_interp(8, True)),
    ("gfx_fs_interp_flat_16",   "frag", lambda: fs_interp(16, True)),
    ("gfx_fs_mrt_1", "frag", lambda: fs_mrt(1)),
    ("gfx_fs_mrt_2", "frag", lambda: fs_mrt(2)),
    ("gfx_fs_mrt_4", "frag", lambda: fs_mrt(4)),
    ("gfx_vs_alu_16",  "vert", lambda: vs_alu(16)),
    ("gfx_vs_alu_64",  "vert", lambda: vs_alu(64)),
    ("gfx_vs_alu_128", "vert", lambda: vs_alu(128)),
    ("gfx_vs_attr_1",  "vert", lambda: vs_attr(1)),
    ("gfx_vs_attr_4",  "vert", lambda: vs_attr(4)),
    ("gfx_vs_attr_8",  "vert", lambda: vs_attr(8)),
]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    spv_dir = os.path.join(here, "spv")
    os.makedirs(spv_dir, exist_ok=True)
    for name, stage, fn in SHADERS:
        src = os.path.join(spv_dir, f"{name}.{stage}")
        inc = os.path.join(spv_dir, f"{name}.inc")
        with open(src, "w") as f:
            f.write(fn())
        subprocess.run(
            ["glslc", "--target-env=vulkan1.3", "-O", "-mfmt=num", "-o", inc, src],
            check=True,
        )
        os.remove(src)
    print(f"Generated {len(SHADERS)} SPIR-V headers in {spv_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
