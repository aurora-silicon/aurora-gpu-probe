#!/usr/bin/env python3
"""Generate pure-SSA scalar register-pressure compute shaders for Borealis RA spill sweeps.
Sweeps N=88..200 live float32 values across a `pc.rounds` loop with loops==1 (unrolled),
producing real register-allocator spills from 0 B through >600 B scratch on both M4 and M5 Max."""
import sys

def gen(n):
    lines = [
        "#version 450",
        "layout(local_size_x = 8, local_size_y = 8) in;",
        "layout(set = 0, binding = 0) readonly buffer InBuf { float src[]; };",
        "layout(set = 0, binding = 1) writeonly buffer OutBuf { float dst[]; };",
        "layout(push_constant) uniform PC { uint w; uint h; uint rounds; uint mask; } pc;",
        "void main() {",
        "    uvec2 gid = gl_GlobalInvocationID.xy;",
        "    if (gid.x >= pc.w || gid.y >= pc.h) return;",
        "    uint tid = gid.y * pc.w + gid.x;",
        "    uint base = tid & pc.mask;",
    ]
    for i in range(n):
        lines.append(f"    float v{i} = src[(base + {i * 17}u) & pc.mask] + {i * 0.001:.4f};")
    lines.append("    float acc = 0.0;")
    lines.append("    for (uint r = 0u; r < pc.rounds; r++) {")
    lines.append("        float k = float(r) * 0.0001 + 1.00001;")
    for i in range(n):
        nxt = (i + 1) % n
        lines.append(f"        v{i} = fma(v{i}, k, v{nxt} * 0.0001 + acc * 0.00001); acc += v{i} * 0.001;")
    lines.append("    }")
    lines.append("    float sum = acc;")
    for i in range(n):
        lines.append(f"    sum += v{i};")
    lines.append("    dst[tid & pc.mask] = sum;")
    lines.append("}")
    return "\n".join(lines) + "\n"

if __name__ == "__main__":
    print(gen(int(sys.argv[1])), end="")
