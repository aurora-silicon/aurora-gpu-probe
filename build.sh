#!/bin/bash
# usage: ./build.sh         builds out/aurora-gpu-probe (static) and out/aurora-gpu-spill (dlopen libvulkan.so.1)
#        ./build.sh test    runs the offline test suite (no Apple GPU needed)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out
test=${1:-}
if [ "$test" = test ] || [ "$(uname -m)" = aarch64 ]; then CC=${CC:-cc}; else CC=${CC:-aarch64-linux-gnu-gcc}; fi
t=$([ "$test" = test ] && mktemp -d || mktemp -d "$PWD/out/build.XXXXXX")
trap 'kill $(jobs -p) 2>/dev/null || true; wait; rm -rf "$t"' EXIT

# drm.h and drm_mode.h are architecture-independent UAPI headers.
for d in /usr/include/drm /usr/include/libdrm; do
    [ -f "$d/drm.h" ] && [ -f "$d/drm_mode.h" ] && { cp "$d/drm.h" "$d/drm_mode.h" "$t/"; break; }
done
[ -f "$t/drm.h" ] || { echo "no drm.h: install kernel headers (Arch: linux-api-headers, Fedora: kernel-headers, Debian/Ubuntu: linux-libc-dev)" >&2; exit 1; }
command -v "$CC" > /dev/null || { echo "no C compiler ($CC): install gcc" >&2; exit 1; }
echo 'int main(void) { return 0; }' > "$t/try.c"
"$CC" -static -o "$t/try" "$t/try.c" -lm -lpthread 2> /dev/null || {
    echo "cannot link a static executable: install the static C library (Fedora: glibc-static, Debian/Ubuntu: libc6-dev)" >&2
    exit 1
}

built="$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)$(git diff --quiet HEAD -- collect hw 2>/dev/null || echo +) $(date -u +%F)"
compile() { "$CC" -std=gnu17 -O2 -Wall -Wno-parentheses -Wno-misleading-indentation -Wno-format-truncation -Wno-unused-result -I"$t" -Ihw "$@"; }

programs="raw_cases measure litmus litmus_render litmus_gen measure_render test_render peaks peaks_render"
shared="raw raw_litmus raw_render enc enc_agx2 enc_agx3 enc_render enc_render_agx2 enc_render_agx3"

for p in $programs; do
    compile -Dmain="${p}_main" $([ "$p" = litmus_render ] && echo -O3) -c -o "$t/$p.o" "hw/$p.c" &
done
for s in $shared; do
    compile -c -o "$t/$s.o" "hw/$s.c" &
done
[ "$test" != test ] || compile -c -o "$t/fake.o" collect/fake.c &
[ "$test" != test ] || for p in raw_cases litmus litmus_render test_render peaks measure; do
    compile -DON_PAPER -Wno-unused-parameter -o "$t/paper_$p" \
        hw/raw_dry/kernel.c hw/raw.c hw/raw_litmus.c hw/enc.c hw/enc_agx2.c hw/enc_agx3.c \
        hw/enc_render*.c hw/raw_render.c "hw/$p.c" -lm -lpthread &
done

mkdir "$t/super"
compile $([ "$test" = test ] && echo -DTEST) -DFLEET -DBUILT="\"$built\"" -Wa,-Icollect -c -o "$t/super/aurora-gpu-probe.o" collect/gpu_collect.c &

# Build Vulkan register-spill helper (uses dlopen("libvulkan.so.1"), no Vulkan SDK needed).
"$CC" -std=gnu17 -O2 -s -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -Ihw/vk -o "$t/aurora-gpu-spill" hw/vk/spill.c -ldl -lm &

failed=0
for j in $(jobs -p); do wait "$j" || failed=1; done
[ "$failed" = 0 ] || exit 1

twice=$(cd "$t"; nm -A --defined-only ./*.o super/aurora-gpu-probe.o | awk '$2 ~ /^[A-Z]$/ || $3 ~ /^[A-Z]$/ {print $NF}' | sort | uniq -d)
[ -z "$twice" ] || { echo "defined twice: $twice" >&2; exit 1; }

out=out
[ "$test" != test ] || out=$t
"$CC" -static -s -o "$out/aurora-gpu-probe" "$t"/*.o "$t/super/aurora-gpu-probe.o" -lm -lpthread
[ "$out" = "$t" ] || cp "$t/aurora-gpu-spill" "$out/aurora-gpu-spill"
chmod +x "$out/aurora-gpu-probe" "$out/aurora-gpu-spill"

if [ "$test" != test ]; then
    ls -lh "$out/aurora-gpu-probe" "$out/aurora-gpu-spill"
    exit 0
fi

. ./collect/test.sh
