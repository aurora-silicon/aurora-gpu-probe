#!/usr/bin/env python3
"""Generate precompiled SPIR-V .inc files for aurora-gpu-spill --suite tex.
Run only when changing the shaders; generated hw/vk/spv/tex_*.inc files are committed
so users can build aurora-gpu-probe with only gcc (no glslc or Vulkan SDK)."""
import os, subprocess, sys

TEX_HEADER = """#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0) uniform sampler2D u_tex;
layout(set = 0, binding = 1) writeonly buffer OutBuf { float dst[]; };
layout(push_constant) uniform PC {
    uint w;
    uint h;
    uint rounds;
    uint mask;
    float inv_w;
    float inv_h;
    float du;
    float dv;
} pc;
"""

def gen_tex(batch):
    lines = [
        TEX_HEADER,
        "void main() {",
        "    uvec2 gid = gl_GlobalInvocationID.xy;",
        "    if (gid.x >= pc.w || gid.y >= pc.h) return;",
        "    uint tid = gid.y * pc.w + gid.x;",
        "    vec2 uv = (vec2(gid) + 0.5) * vec2(pc.inv_w, pc.inv_h);",
        "    vec2 step_uv = vec2(pc.du, pc.dv);",
        "    vec4 acc = vec4(0.0);",
        "    for (uint r = 0u; r < pc.rounds; r++) {",
    ]
    if batch == 4:
        lines += [
            "        vec4 t0 = textureLod(u_tex, uv, 0.0);",
            "        vec4 t1 = textureLod(u_tex, uv + step_uv, 0.0);",
            "        vec4 t2 = textureLod(u_tex, uv + step_uv * 2.0, 0.0);",
            "        vec4 t3 = textureLod(u_tex, uv + step_uv * 3.0, 0.0);",
            "        acc += (t0 + t1) + (t2 + t3);",
            "        uv += step_uv * 4.0;",
        ]
    else:
        lines += [
            "        vec4 t0 = textureLod(u_tex, uv, 0.0);",
            "        uv += step_uv + vec2(t0.x * 1e-6, 0.0);",
            "        vec4 t1 = textureLod(u_tex, uv, 0.0);",
            "        uv += step_uv + vec2(t1.x * 1e-6, 0.0);",
            "        vec4 t2 = textureLod(u_tex, uv, 0.0);",
            "        uv += step_uv + vec2(t2.x * 1e-6, 0.0);",
            "        vec4 t3 = textureLod(u_tex, uv, 0.0);",
            "        uv += step_uv + vec2(t3.x * 1e-6, 0.0);",
            "        acc += (t0 + t1) + (t2 + t3);",
        ]
    lines += [
        "    }",
        "    dst[tid & pc.mask] = acc.x + acc.y + acc.z + acc.w;",
        "}",
    ]
    return "\n".join(lines) + "\n"

def gen_img_store(fmt_qual):
    return f"""#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0, {fmt_qual}) writeonly uniform image2D u_img;
layout(push_constant) uniform PC {{
    uint w;
    uint h;
    uint rounds;
    uint img_mask_x;
    uint img_mask_y;
    float k1;
    float k2;
    uint pad;
}} pc;
void main() {{
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= pc.w || gid.y >= pc.h) return;
    vec4 v = vec4(float(gid.x) * 0.001 + pc.k1, float(gid.y) * 0.001 + pc.k2, 0.5, 1.0);
    for (uint r = 0u; r < pc.rounds; r++) {{
        ivec2 p = ivec2((gid.x + (r & 1u) * 2048u) & pc.img_mask_x,
                        (gid.y + (r >> 1u) * 1080u) & pc.img_mask_y);
        imageStore(u_img, p, v);
        v.x += 0.001;
    }}
}}
"""

SHADERS = [
    ("tex_b4",            lambda: gen_tex(4)),
    ("tex_b1",            lambda: gen_tex(1)),
    ("img_store_rgba8",   lambda: gen_img_store("rgba8")),
    ("img_store_rgba16f", lambda: gen_img_store("rgba16f")),
]

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    spv_dir = os.path.join(here, "spv")
    os.makedirs(spv_dir, exist_ok=True)
    for name, fn in SHADERS:
        comp = os.path.join(spv_dir, f"{name}.comp")
        inc = os.path.join(spv_dir, f"{name}.inc")
        with open(comp, "w") as f:
            f.write(fn())
        subprocess.run(["glslc", "--target-env=vulkan1.3", "-O", "-mfmt=num", "-o", inc, comp], check=True)
        os.remove(comp)
    print(f"Generated {len(SHADERS)} SPIR-V headers in {spv_dir}", file=sys.stderr)

if __name__ == "__main__":
    main()
