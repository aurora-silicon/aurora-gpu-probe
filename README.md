# aurora-gpu-probe

One-shot GPU hardware probe for Apple Silicon Macs running Linux with the Aurora GPU driver (`drm/aurora`).

## What it does and why

Writing fast, bug-free GPU drivers (kernel and Borealis Vulkan) across the full Apple Silicon lineup requires knowing two things about each chip generation and variant:

1. **Performance characteristics** — ALU throughput, memory and cache hierarchy bandwidth, thread occupancy, workgroup scheduling, launch overhead, register-spill latency, and render fill/clear/vertex rates.
2. **Hardware ordering and cache visibility rules** — which work can overlap and which barriers are actually required between launches, packets, queues, renders, and the CPU.

We can only measure the Macs we physically own. Running `aurora-gpu-probe` on your Mac measures both in one shot (~12–15 minutes) and writes a single privacy-scrubbed JSONL file that feeds directly into our GPU hardware model and performance simulator.

Every single run on an unmeasured chip — especially **M2 / M2 Pro / M2 Max**, **M1 Pro / M1 Max**, **M3 Pro / M3 Max**, **M4 Pro / M4 Max**, **base M5 / M5 Pro**, **A18 Pro**, and **M6** — replaces guesswork with measured hardware facts.

## Requirements

- An Apple Silicon Mac running Linux with the Aurora GPU driver (`drm/aurora`).
- Power adapter connected (battery at 30%+), 2 GB free RAM, 30 MB free disk space.
- `sudo` access (used only to hold fans at full speed during timings, read GPU driver kernel messages, and trace render rings; all GPU workloads drop privileges and run as your regular user).
- ~12–15 minutes where nobody uses the Mac (close games, videos, and heavy browser tabs first).

## Risk warning

The ordering tests intentionally submit low-level GPU packets without barriers to observe when hardware reorders work. **On an untested chip or firmware, this can hang or reset the GPU**, which may freeze the screen, crash GPU apps, or require holding the power button to reboot.

- Save your work and close applications before starting.
- Performance and Vulkan spill tests run **first** so those results are already saved on disk before any ordering tests begin.
- The probe watches the kernel log continuously and stops immediately at the first GPU fault or recovery. Fans are automatically restored to automatic control on exit, Ctrl-C, or kill.
- Ctrl-C stops the run cleanly at any time.

## Quick start

### Option 1: Download the prebuilt release (fastest)

Download the latest `aurora-gpu-probe-linux-aarch64.tar.gz` from [Releases](https://github.com/aurora-silicon/aurora-gpu-probe/releases/latest), extract it, and run:

```bash
tar -xzf aurora-gpu-probe-linux-aarch64.tar.gz
cd aurora-gpu-probe
sudo ./aurora-gpu-probe
```

### Option 2: Build from source (~5 seconds)

Only `gcc`, `git`, kernel UAPI headers, and the static C library are needed (no Vulkan SDK, `glslc`, Mesa source, or Python required):

- **Arch / Omarchy:** `gcc git linux-api-headers`
- **Fedora:** `gcc glibc-static git kernel-headers`
- **Debian / Ubuntu:** `gcc libc6-dev git linux-libc-dev`

```bash
git clone https://github.com/aurora-silicon/aurora-gpu-probe.git
cd aurora-gpu-probe
./build.sh
cd out
sudo ./aurora-gpu-probe
```

### Two-die Ultra Macs (M1 Ultra, M2 Ultra, M5 Ultra)

Multi-die chips use a gentler single-queue plan (`ultra`, ~4–5 minutes, no rendering). Pass `--two-dies`:

```bash
sudo ./aurora-gpu-probe --two-dies
```

### Useful flags

- `--list` — print all steps and estimated time without running anything.
- `--no-render` — skip rendering steps.
- `--with-r2` — opt-in: append gated `R2` tiler-memory overflow steps (single-die G16–G17 only; automatically safety-refused on G13–G15, G18+, and multi-die Ultra chips).
- `--yes` — skip the interactive confirmation prompt.

## Submitting your results

When the run finishes (or even if a step is unsupported or fails — partial and failure results are still very useful!), compress the `.jsonl` file and attach it to a GitHub Issue:

```bash
gzip -k aurora-gpu-probe-*.jsonl
```

Then open a **[Probe Results issue](https://github.com/aurora-silicon/aurora-gpu-probe/issues/new?template=probe-results.yml)** and drag-and-drop the `.jsonl.gz` file into the form.

- **Do not** upload the `.log` file unless a maintainer asks for a specific snippet.
- If a run fails or freezes the Mac, **do not re-run the probe** on that Mac — just upload the `.jsonl.gz` file that was written up to the failure and mention what happened.

## Privacy: what is in the results file

The results file (`aurora-gpu-probe-*.jsonl`) is plain-text JSON lines that you can inspect before sharing. It contains:

- GPU generation/variant/core count/firmware version, Mac model identifier (e.g. `Mac16,1`), kernel version (and clean git commit hash if present), and two driver module hashes.
- Battery percentage, free memory, GPU clock samples, and probe measurements.
- On error only: up to 20 kernel messages written specifically by `drm_aurora` (with process names stripped).

It **never** includes serial numbers, hostnames, usernames, file paths, running program names, or non-GPU kernel logs, and the program sends nothing over the network.

## What runs in one shot

| Phase | Time | What it measures |
| --- | --- | --- |
| 1. Sanity check (`raw_cases`, `measure verify`) | ~15 s | Verifies chip, driver UAPI, and basic compute correctness |
| 2. Vulkan calibration sweeps (`aurora-gpu-spill`: `vk_spill`, `vk_tex`, `vk_occ`, `vk_gfx`, `vk_rt`, `vk_render_micro`) | ~165 s | Register-spill (`0–800 B` scratch), 2D texture & `imageStore` throughput, zero-spill occupancy latency-hiding (`1024→384` threads/core across ALU, L2/DRAM texture, and pointer-chase SSBO), graphics pipeline calibration (FS ALU, FS texture, smooth/flat varying interpolation, 1/2/4-target MRT store bandwidth, VS ALU & vertex attributes), `rayQuery` BVH traversal/occupancy/SCS hit-attribute fetch (auto-skips gracefully on non-RT GPUs), and render-pass micro-effects (HSR, 0-FMA ROP blend, `LOAD_OP_LOAD`, ZLS depth/stencil, tiler/indirect) via Vulkan timestamps + Borealis pipeline stats (auto-skips if Vulkan is unavailable; `vk_gfx` and `vk_render_micro` skipped by `--no-render`) |
| 3. Compute & render timings/peaks (`measure`, `peaks`, `measure_render`, `peaks_render`) | ~8–10 min | ALU, memory/cache bandwidth, occupancy, overlap, launch rate, pixel fill/clear/store, and vertex rate |
| 4. Safe compute & render ordering (`litmus`, `litmus_render`) | ~6–7 min | Barrier, texture-cache, and render-ring ordering rules across launches, packets, queues, renders (`R1`, `R1chain`, `R3`, `R4`–`R10`, `C2texture`, `C4image`, `C6image`), and the CPU (omits known hang-prone packets) |

## Testing without an Apple GPU

```bash
./build.sh test
```

Runs the offline test suite (fake GPU supervisor tests, privacy scrubbing checks, kernel error detection, and paper-kernel packet verification across 19 chip profiles).
