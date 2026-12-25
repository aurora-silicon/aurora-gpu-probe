# Offline test suite sourced by `./build.sh test` (with $t as the build temp dir).
is() { [ "$2" = "$3" ] && echo "ok    $1" || echo "WRONG $1: expected \"$3\", got \"$2\""; }
has() { grep -q -- "$2" "$3" && echo "ok    $1" || { echo "WRONG $1: no \"$2\" in:"; head -5 "$3"; }; }
states() { python3 -c 'import json,sys
for l in open(sys.argv[1]):
   try: r=json.loads(l)
   except ValueError: print("torn",end=" "); continue
   if r.get("collect")=="step" and r["status"]!="start": print(r["status"],end=" ")' "$1"; }
verdict() { python3 -c 'import json,sys; r=json.loads(open(sys.argv[1]).readlines()[-1]); print(r.get("collect"), r.get("verdict"), str(r.get("gpu_error")).lower())' "$1"; }
running() { find /proc -maxdepth 2 -name cwd -lname "$PWD/gpu-work*" 2>/dev/null | wc -l; }
plan() { printf '%b' "$1" > plan; }
fresh() { rm -rf ./*.jsonl ./*.log; }
put() { mkdir -p "tree/$(dirname "$1")"; printf '%s\n' "$2" > "tree/$1"; }
tree() {
   put sys/class/power_supply/ac/type Mains; put sys/class/power_supply/ac/online 1; put sys/class/power_supply/bat/type Battery; put sys/class/power_supply/bat/capacity 80
   put proc/meminfo 'MemAvailable:   9000000 kB'; put proc/device-tree/model 'Apple MacBook Test'; put proc/device-tree/serial-number C02ABCDEF999
   put sys/class/drm/renderD128/device/agx_stats 'busy_ns 100'; put sys/class/hwmon/hwmon3/fan1_max 5900; put sys/class/hwmon/hwmon3/fan1_target 0
}
fan() { cat tree/sys/class/hwmon/hwmon3/fan1_target; }
wait_for() { for _ in $(seq 100); do eval "$1" && return; sleep 0.05; done; echo "WRONG waited in vain for: $1"; }

no() { local what=$1 text=$2; shift 2; env "$@" $k $plan_ --yes > screen; local e=$?; is "refuses: $what" "$e $(grep -c . screen) $(ls ./*.jsonl 2>/dev/null)" "2 1 "; has "   and says why" "^BLOCKED: .*$text" screen; tree; : > kmsg; }
not_here() { FAKE_GPU=$3 $k check --yes > screen; is "not supported here: $1" "$? $(grep -c . screen) $(ls ./*.jsonl 2>/dev/null)" "4 1 "; has "   and says why" "^NOT SUPPORTED HERE: .*$2.*Nothing was run" screen; }

probe_refuses_chip() { plan 'fake ok\n'; plan_=check
   no "no permission" "may not use the GPU" FAKE_GPU=denied
   not_here "no GPU" "found no GPU" none; not_here "another driver" 'driver called "asahi"' asahi; not_here "another interface" "interface 2" old
   local c; for c in "19G 300 1" "15S 100 2"; do FAKE_GPU=$c $k check --yes > screen; is "an unknown chip ($c) is not supported, and its facts are kept" "$? $(verdict ./*.jsonl)" "4 end unsupported false"; fresh; done
   put sys/class/power_supply/ac/online 0; FAKE_REFUSE=1 $k check --yes > screen; is "a refused chip is unsupported even without charger" "$? $(states ./*.jsonl)$(verdict ./*.jsonl)" "4 refused end unsupported false"; has "   and says why" "HAL400: this command format is not done" screen; is "   nothing run and no log" "$(grep -c '"status":"start"' ./*.jsonl)$(ls ./*.log 2>/dev/null)" 0
   fresh; FAKE_GPU="18G 400 1" $k check --yes > screen; is "nothing cleared for M6 without [any]" "$? $(states ./*.jsonl)$(verdict ./*.jsonl)" "4 refused end unsupported false"; fresh; tree
   plan 'fake ok # 1s [any] x\nfake ok 2 # 1s y\n'; FAKE_GPU="18G 400 1" $k check --yes > screen; is "on M6 only [any] steps run" "$? $(states ./*.jsonl)$(verdict ./*.jsonl)" "5 done refused end partial false"; }

probe_refuses_state() { plan 'fake ok\n'; plan_=check
   put sys/class/power_supply/ac/online 0; $k check --yes > screen; is "refuses: no charger" "$? $(ls ./*.jsonl 2>/dev/null)" "2 "; tree
   put sys/class/power_supply/bat/capacity 29; no "low battery" "29%"; rm -r tree/sys/class/power_supply/bat; no "MacBook without battery" "no battery"
   put sys/class/power_supply/hid-mouse/type Battery; put sys/class/power_supply/hid-mouse/scope Device; put sys/class/power_supply/hid-mouse/capacity 90
   rm -r tree/sys/class/power_supply/bat; no "MacBook without battery, with a wireless mouse" "no battery"
   rm -r tree/sys/class/power_supply/bat; put sys/class/power_supply/ac/online 0; put proc/device-tree/model 'Apple Mac mini Test'; $k check --yes > screen; is "a Mac mini with a wireless mouse runs" "$? $(verdict ./*.jsonl)" "0 end pass false"; fresh; rm -r tree/sys/class/power_supply/hid-mouse; tree
   put proc/meminfo 'MemAvailable:   1900000 kB'; no "little memory" "MB of memory"
   echo '3,5,6,-;drm_aurora 206400000.gpu: GPU work of a client failed (EIO)' > kmsg; no "GPU failed before" "already failed.*of a client failed"
   FAKE_KMSG=/nowhere no "no kernel log" "cannot be read"
   $k check --step > screen; is "unknown option" $? 2; $k --step measure owner > screen; is "unlisted step refused" $? 2
   env -u FAKE_ALLOW_ROOT FAKE_ROOT=1 $k check --yes > screen; is "root with no sudo user" $? 2; $k check < /dev/null > screen; is "non-interactive without --yes" $? 2; }

probe_flow() { plan 'fake ok\nfake ok 4\n'; $k --yes > screen; is "default plan (all) runs without plan argument" "$? $(grep -c '"plan":"all"' ./*all*.jsonl) $(verdict ./*all*.jsonl)" "0 1 end pass false"; fresh
   plan 'fake ok\nfake wrong\nfake ok 5\n'; $k --yes > screen; is "wrong results fail and end the run" "$? $(states ./*.jsonl)$(verdict ./*.jsonl)" "1 done failed end fail false"; $k --yes > screen; is "   and nothing runs here again" $? 2; has "   and says why" "earlier run" screen
   fresh; plan 'fake ok\nfake kernel\nfake ok 5\n'; $k --yes > screen; is "GPU error ends the run" "$? $(states ./*.jsonl)$(verdict ./*.jsonl)" "1 done gpu_error end fail true"; : > kmsg; $k --yes > screen; is "   and blocks subsequent runs" $? 2; }

probe_spill() {
   cat > fake-spill <<'SH'
#!/bin/sh
if [ "$1" = --driver-info ]; then
   printf 'DRIVER_NAME\tBorealis\nDRIVER_INFO\tMesa 26.1.0-devel (git-0123456789)\n'
   exit 0
fi
suite=spill; chip=unknown
while [ $# -gt 0 ]; do
   case "$1" in --suite) suite=$2; shift 2;; --chip) chip=$2; shift 2;; *) shift;; esac
done
if [ "$suite" = tex ]; then
   printf '{"test":"tex_rate","chip":"%s","us_med":250.0}\n' "$chip"
   printf '{"test":"img_store","chip":"%s","us_med":70.0}\n' "$chip"
elif [ "$suite" = occ ]; then
   printf '{"test":"occ_alu","chip":"%s","us_med":950.0}\n' "$chip"
   printf '{"test":"occ_ssbo_lat","chip":"%s","us_med":620.0}\n' "$chip"
elif [ "$suite" = gfx ]; then
   printf '{"test":"fs_alu","chip":"%s","us_med":75.0}\n' "$chip"
   printf '{"test":"mrt_bw","chip":"%s","us_med":120.0}\n' "$chip"
elif [ "$suite" = rt ]; then
   printf '{"test":"rt_trav_coh","chip":"%s","us_med":180.0}\n' "$chip"
   printf '{"test":"rt_scs","chip":"%s","us_med":190.0}\n' "$chip"
elif [ "$suite" = render_micro ]; then
   printf '{"test":"rm_hsr","chip":"%s","us_med":85.0}\n' "$chip"
   printf '{"test":"rm_tiler_bin","chip":"%s","us_med":140.0}\n' "$chip"
else
   printf '{"test":"spill","chip":"%s","us_med":10.0}\n' "$chip"
fi
SH
   chmod +x fake-spill
   put sys/class/drm/renderD128/device/devfreq/gpu/available_frequencies '502000000 1735000000'
   put sys/class/drm/renderD128/device/agx_stats $'busy_ns 100\npstate 1\nachieved_frequency_hz 0'
   plan 'fake slow 1 # 1s [any] ok\nvk_spill # 10s [any] [opt] spill\nvk_tex # 10s [any] [opt] tex\nvk_occ # 10s [any] [opt] occ\nvk_gfx # 10s [any] [opt] gfx\nvk_rt # 10s [any] [opt] rt\nvk_render_micro # 10s [any] [opt] rm\n'
   FAKE_SPILL=$PWD/fake-spill $k --yes > screen; is "vk_spill, vk_tex, vk_occ, vk_gfx, vk_rt and vk_render_micro run helper and record JSONL rows" "$? $(states ./*.jsonl)$(grep -c '"test":"spill","chip":"t8103"' ./*.jsonl) $(grep -c '"test":"tex_rate","chip":"t8103"' ./*.jsonl) $(grep -c '"test":"occ_alu","chip":"t8103"' ./*.jsonl) $(grep -c '"test":"fs_alu","chip":"t8103"' ./*.jsonl) $(grep -c '"test":"rt_trav_coh","chip":"t8103"' ./*.jsonl) $(grep -c '"test":"rm_hsr","chip":"t8103"' ./*.jsonl)" "0 done done done done done done done 1 1 1 1 1 1"
   has "info records vulkan_driver and mesa_version" '"vulkan_driver":"Borealis","mesa_version":"Mesa 26.1.0-devel (git-0123456789)"' ./*.jsonl
   has "info records devfreq clocks_mhz fallback with state 0" '"clocks_mhz":\[0,502,1735\]' ./*.jsonl
   has "devfreq pstate 1 maps to 502 MHz" '"clock":{"mhz_min":502,"mhz_median":502,"mhz_max":502,' ./*.jsonl
   put sys/class/drm/renderD128/device/agx_stats 'busy_ns 100'
   fresh
   printf '#!/bin/sh\necho "no Vulkan" >&2; exit 3\n' > fake-spill-refuse; chmod +x fake-spill-refuse
   FAKE_SPILL=$PWD/fake-spill-refuse $k --yes > screen; is "vk_* exit 3 mark refused without failing" "$? $(states ./*.jsonl)$(verdict ./*.jsonl)" "5 done refused refused refused refused refused refused end partial false"
   fresh
   FAKE_SPILL=/nonexistent/aurora-gpu-spill $k --yes > screen; is "missing helper marks refused without failing" "$? $(states ./*.jsonl)$(verdict ./*.jsonl)" "5 done refused refused refused refused refused refused end partial false"
   fresh
   FAKE_GPU="18G 400 1" FAKE_SPILL=$PWD/fake-spill $k --yes > screen; is "vk_* run on M6 ([any])" "$? $(states ./*.jsonl)$(grep -c '"test":"spill"' ./*.jsonl) $(grep -c '"test":"tex_rate"' ./*.jsonl) $(grep -c '"test":"occ_alu"' ./*.jsonl) $(grep -c '"test":"fs_alu"' ./*.jsonl) $(grep -c '"test":"rt_trav_coh"' ./*.jsonl) $(grep -c '"test":"rm_hsr"' ./*.jsonl)" "0 done done done done done done done 1 1 1 1 1 1"
   fresh
   plan 'fake ok # 1s [any] ok\nvk_spill # 10s [any] [opt] spill\nvk_tex # 10s [any] [opt] tex\nvk_occ # 10s [any] [opt] occ\nvk_gfx # 10s [any] [opt] gfx\nvk_rt # 10s [any] [opt] rt\nvk_render_micro # 10s [any] [opt] rm\n'
   FAKE_GPU="15G 100 1" FAKE_SPILL=$PWD/fake-spill $k --yes > screen; is "G15G (M3) runs raw steps plus all six Vulkan suites" "$? $(states ./*.jsonl)$(verdict ./*.jsonl) $(grep -c '"test":"spill"' ./*.jsonl) $(grep -c '"test":"tex_rate"' ./*.jsonl) $(grep -c '"test":"occ_alu"' ./*.jsonl) $(grep -c '"test":"fs_alu"' ./*.jsonl) $(grep -c '"test":"rt_trav_coh"' ./*.jsonl) $(grep -c '"test":"rm_hsr"' ./*.jsonl)" "0 done done done done done done done end pass false 1 1 1 1 1 1"
   fresh
   plan 'raw_cases 5 # 1s [any] empty\nmeasure verify # 2s [any] verify\nvk_spill # 10s [any] [opt] spill\nvk_tex # 10s [any] [opt] tex\nvk_occ # 10s [any] [opt] occ\nvk_gfx # 10s [any] [opt] gfx\nvk_rt # 10s [any] [opt] rt\nvk_render_micro # 10s [any] [opt] rm\n'
   FAKE_REFUSE=1 FAKE_SPILL=$PWD/fake-spill $k --yes > screen; is "FAKE_REFUSE with Vulkan steps falls back to Vulkan probes" "$? $(states ./*.jsonl)$(verdict ./*.jsonl) $(grep -c '"test":"spill"' ./*.jsonl) $(grep -c '"test":"tex_rate"' ./*.jsonl) $(grep -c '"test":"occ_alu"' ./*.jsonl) $(grep -c '"test":"fs_alu"' ./*.jsonl) $(grep -c '"test":"rt_trav_coh"' ./*.jsonl) $(grep -c '"test":"rm_hsr"' ./*.jsonl)" "5 refused refused done done done done done done end partial false 1 1 1 1 1 1"
   has "   and records refusal reason" "HAL400: this command format is not done" ./*.jsonl; }

probe_fans() { export FAKE_ROOT=1; plan 'fake ok\n'; $k check --yes > screen; is "check never touches fans" "$(fan)$(grep -ho '"fans":[a-z]*' ./*check*.jsonl)" '0"fans":false'
   fresh; plan 'fake slow 2\n'; $K --yes > screen & wait_for '[ "$(fan)" = 5900 ]'; echo "ok    all runs fans at full speed"; wait; is "   and restores them" "$((10#$(fan)))" 0
   fresh; plan 'fake slow 30\n'; $K --yes > screen & wait_for '[ "$(fan)" = 5900 ] && [ $(running) = 1 ]'; kill -TERM $!; wait 2>/dev/null; wait_for 'grep -q "\"collect\":\"end\"" ./*all*.jsonl'; is "   also after SIGTERM" "$((10#$(fan))) $(running) $(verdict ./*all*.jsonl)" "0 0 end stopped false"; }

probe_private() { local f u; u=$(id -un); [ "$u" != root ] || u=nobody; plan 'fake say\nfake wrong\n'; export FAKE_ROOT=1 FAKE_SAY='4,7,2,-;drm_aurora 206400000.gpu: KICK -EINVAL: render target 9x9 need=0x1 avail=0x0 [secretgame:4711]'; FAKE_RELEASE=7.4.0-secret34-00012-g0123456789ab $k check --yes > screen; f=$(ls ./*.jsonl)
   is "no program, host, user, serial, path or build name" "$(cat "$f" screen | grep -iE "secretgame|4711|secret34|C02ABC|/home/|$FAKE_HOST|\"$u\"")" ""; has "driver message kept" "KICK -EINVAL" "$f"; has "public commit kept" '"kernel":"7.4.0","kernel_commit":"0123456789ab"' "$f"; }

probe_messages() { local kind text; plan 'fake ok\n'; while read -r kind text; do case $kind in bad) printf '3,5,6,-;drm_aurora 206400000.gpu: %s\n' "$text" > kmsg; $k check --yes > screen; grep -q "already failed" screen && echo "ok    after: $text" || echo "WRONG goes on after: $text"; fresh;;
      ok) printf '6,5,6,-;drm_aurora 206400000.gpu: %s\n' "$text" >> good;; esac; done < "$here/collect/messages.txt"
   cat good > kmsg; $k check --yes > screen; is "healthy driver messages pass" "$? $(verdict ./*.jsonl)" "0 end pass false"; }

probe_dies() { local c; plan 'fake ok\n'; for c in "13D 100 2" "14D 100 2" "17D 300 2 3"; do export FAKE_GPU=$c; fresh
      $k --yes > screen; is "$c without --two-dies refused" "$? $(grep -c 'has two dies' screen)" "4 1"; fresh
      $k --two-dies --yes > screen; is "$c with --two-dies defaults to ultra" "$? $(grep -c '"plan":"ultra"' ./*ultra*.jsonl) $(verdict ./*ultra*.jsonl)" "0 1 end pass false"; done; }

probe_plans() { unset FAKE_PLAN; local p; for p in all ultra check first second more dies reads images render-first; do $k $p --list > $p.list; tail -1 $p.list; done
   is "default --list matches all" "$($k --list)" "$(cat all.list)"
   is "--two-dies --list matches ultra" "$($k --two-dies --list)" "$(cat ultra.list)"
   is "no hang-prone packets in any plan" "$(cat "$here"/collect/plans/*.txt | sed 's/ *#.*//' | grep -E '^(litmus (C[18]([:+]|$)|BARRIERONLY)|litmus_render (R2|R8curestores|R8second))|may-hang|vary|depth|arith|owner$' | grep -vx 'measure owner')" ""
   is "all includes vk_spill, vk_tex, vk_occ, vk_gfx, vk_rt and vk_render_micro" "$(grep -c '^vk_spill' all.list) $(grep -c '^vk_tex' all.list) $(grep -c '^vk_occ' all.list) $(grep -c '^vk_gfx' all.list) $(grep -c '^vk_rt' all.list) $(grep -c '^vk_render_micro' all.list)" "1 1 1 1 1 1"
   is "ultra includes vk_spill, vk_tex, vk_occ, vk_rt and no rendering" "$(grep -c '^vk_spill' ultra.list) $(grep -c '^vk_tex' ultra.list) $(grep -c '^vk_occ' ultra.list) $(grep -c '^vk_rt' ultra.list) $(grep -c '^vk_gfx' ultra.list) $(grep -c render ultra.list)" "1 1 1 1 0 0"
   is "all --no-render removes all render steps including vk_gfx and vk_render_micro" "$($k --list --no-render | grep -cE 'render|^vk_gfx')" 0
   is "M6 HAL400 enables safe compute measure/peaks ([any]) and skips weak-barrier/render/litmus" \
      "$(grep -c '\[any\]' "$here/collect/plans/all.txt") $(grep -E '^(measure (round|deal|pile|flight|beside)|test_render|measure_render|peaks_render|litmus)' "$here/collect/plans/all.txt" | grep -c '\[any\]')" "32 0"
   is "all, first, ultra include litmus streamorder:1/3..3/3" "$(grep -c '^litmus streamorder:' all.list) $(grep -c '^litmus streamorder:' first.list) $(grep -c '^litmus streamorder:' ultra.list)" "3 3 3"
   is "default all omits R2; --with-r2 appends 4 gated R2 steps; --with-r2 --no-render omits R2" "$(grep -c '^litmus_render R2 ' all.list) $($k --list --with-r2 | grep -c '^litmus_render R2 ') $($k --list --with-r2 --no-render | grep -c '^litmus_render R2 ')" "0 4 0"; }

probe_r2_gate() {
   plan 'fake ok # 1s [any] ok\n'
   local c
   for c in "13G 100 1" "14G 100 1" "15G 100 1" "17G 300 1" "17C 300 1" "18G 400 1"; do
      fresh; FAKE_GPU=$c $k --with-r2 --yes > screen
      is "R2 safety-refused on $c without running GPU work" "$? $(states ./*.jsonl)$(verdict ./*.jsonl)" "5 done refused refused refused refused end partial false"
      has "   records R2 safety reason on $c" "single-die G16 only" ./*.jsonl
   done
   plan 'fake ok # 1s [any] ok\nlitmus_render R2 4 1024 1 256 allow-overflow # 8s [opt] [r2] r2\n'
   for c in "16D 200 2" "17D 300 2 3"; do
      fresh; FAKE_GPU=$c $k check --two-dies --yes > screen
      is "R2 safety-refused on two-die $c without running GPU work" "$? $(states ./*.jsonl)$(verdict ./*.jsonl)" "5 done refused end partial false"
      has "   records R2 safety reason on $c" "single-die G16 only" ./*.jsonl
   done
   plan 'fake ok # 1s [any] ok\n'
   fresh; FAKE_GPU="17D 300 2 3" $k --two-dies --with-r2 --yes > screen
   is "two-die --two-dies --with-r2 omits R2 on ultra" "$? $(grep -c 'litmus_render R2' ./*.jsonl) $(verdict ./*.jsonl)" "0 0 end pass false"; }

paper_chip() { local g=$1 line p a n=0 no=0 bad=; while read -r line; do read -ra a <<< "$line"; p=${a[0]}; a=("${a[@]:1}")
      case $p in litmus) a[0]=${a[0]%%[:+]*}:1/100;; litmus_render) a=("${a[0]}" 0.05 "${a[2]}" "${a[3]}");; esac
      RAW_DRY=$g RAW_DRY_KIT=1 RAW_DRY_BLIND=1 timeout 50 "$t/paper_$p" "${a[@]}" > $g.o 2> $g.e; case "$p $?" in "litmus"*" 0"|"test_render 1") n=$((n + 1)); grep -q '^PACKET' $g.o || bad+="$line: sent nothing. ";; *" 3") no=$((no + 1));; *) bad+="$line: $(tail -1 $g.e)";; esac; ! grep 'would refuse' $g.e || bad+="$line. "; done < steps; echo "$n $no $bad"; }

probe_paper() { local c g
   sed -n 's/ *#.*//; s/:[0-9]*\/[0-9]*//; /^[a-z]/p' "$here/collect/plans/all.txt" > all
   { grep '^litmus ' all; grep '^test_render' all; grep '^litmus_render' all; } | awk '{ k = $1 " " $2; if ($1 == "test_render") k = $0; if ($1 == "litmus_render") k = k $4 } !seen[k]++' > steps
   n_=$(wc -l < steps)
   for c in "g13g g13s g13c" "g14g g14s g14c" "g15g g15g-8c g15g-old" "g15s g15c g16g" "g16s g16c g17p" "g17p-new g17g" "g17s g17c" "g13d g14d" "g17d g15d"; do ( for g in $c; do paper_chip $g > $g.said; done ) & done; wait
   is "g15d: refuses all" "$(cat g15d.said)" "0 $n_ "
   is "g15g-old: refuses all without spill launch" "$(cat g15g-old.said)" "0 $n_ "
   for g in g13d g14d g17d g13g g13s g13c g14g g14s g14c g15g g15g-8c g15s g15c g16g g16s g16c g17p g17p-new g17g g17s g17c; do
      is "$g: all $n_ ordering/render kinds on paper" "$(cat $g.said)" "$([ "${g#g15}" = "$g" ] && echo "$n_ 0 " || echo "8 $((n_ - 8)) ")"
   done
   for g in g15g g15g-8c; do
      local rc_ok=0 rc_ref=0 rc_bad=
      for i in 5 0 1 2 3; do RAW_DRY=$g RAW_DRY_KIT=1 timeout 20 "$t/paper_raw_cases" $i > $g.rc.o 2> $g.rc.e && grep -q '^PACKET' $g.rc.o && ! grep -q 'would refuse' $g.rc.e && rc_ok=$((rc_ok + 1)) || rc_bad+="$i "; done
      RAW_DRY=$g RAW_DRY_KIT=1 timeout 20 "$t/paper_raw_cases" 4 > $g.rc4.o 2> $g.rc4.e; [ $? -eq 3 ] && rc_ref=1
      is "$g: raw_cases 5,0,1,2,3 pass and 4 (indirect) refuses" "$rc_ok $rc_ref $rc_bad" "5 1 "
      RAW_DRY=$g RAW_DRY_KIT=1 timeout 60 "$t/paper_peaks" verify clock best core size bandwidth starts spread > $g.pk.o 2> $g.pk.e
      is "$g: all peaks steps pass on paper" "$? $(($(grep -c '^PACKET' $g.pk.o) > 0)) $(grep -c 'would refuse' $g.pk.e)" "0 1 0"
      RAW_DRY=$g RAW_DRY_KIT=1 timeout 60 "$t/paper_measure" round launch alu memory owner occupancy placement lanes footprint reach deal pile core crowd flight beside > $g.ms.o 2> $g.ms.e
      is "$g: all measure steps pass on paper" "$? $(($(grep -c '^PACKET' $g.ms.o) > 0)) $(grep -c 'would refuse' $g.ms.e)" "0 1 0"
   done
   for c in "litmus C1:1/100" "litmus_render R8curestores 0.05 128 1"; do
      RAW_DRY=g16s RAW_DRY_KIT=1 "$t/paper_${c%% *}" ${c#* } > o 2> e
      is "barrier-only packet caught: $c" "$(($? > 0)) $(grep -c 'only a barrier' e)" "1 1"
   done
   RAW_DRY=g17p-5c RAW_DRY_KIT=1 timeout 30 "$t/paper_peaks" spread > p5.o 2> p5.e
   is "g17p-5c (5-core A18 Pro): peaks spread passes without bad grid" "$? $(grep -c '"test":"spread"' p5.o) $(grep -c 'bad grid' p5.e)" "0 118 0"
   RAW_DRY=g17p-5c RAW_DRY_KIT=1 timeout 30 "$t/paper_measure" deal > m5.o 2> m5.e
   is "g17p-5c (5-core A18 Pro): measure deal passes" "$? $(($(grep -c '"test":"deal"' m5.o) > 0))" "0 1"
   RAW_DRY=g18g RAW_DRY_KIT=1 timeout 60 "$t/paper_peaks" verify clock best core size bandwidth starts spread > pm6.o 2> pm6.e
   is "g18g (M6 HAL400): all [any] peaks steps pass M6 packet checks" "$? $(($(grep -c '^PACKET' pm6.o) > 0)) $(grep -c 'would refuse' pm6.e)" "0 1 0"
   RAW_DRY=g18g RAW_DRY_KIT=1 timeout 60 "$t/paper_measure" launch alu memory owner occupancy placement lanes footprint reach core crowd > mm6.o 2> mm6.e
   is "g18g (M6 HAL400): all [any] measure steps pass M6 packet checks" "$? $(($(grep -c '^PACKET' mm6.o) > 0)) $(grep -c 'would refuse' mm6.e)" "0 1 0"
   RAW_DRY=g18g RAW_DRY_KIT=1 timeout 60 "$t/paper_litmus" streamorder:1/100 > sm6.o 2> sm6.e
   is "g18g (M6 HAL400): streamorder passes M6 packet checks without indirect dispatch" "$? $(($(grep -c '^PACKET' sm6.o) > 0)) $(grep -c 'would refuse' sm6.e) $(($(grep -c '"test":"stream order"' sm6.o) > 0))" "0 1 0 1"
   for g in g13g g14g g15g g17p g17g g17c g17d g18g; do
      RAW_DRY=$g RAW_DRY_KIT=1 timeout 20 "$t/paper_litmus_render" R2 0.2 1024 1 256 allow-overflow > $g.r2.o 2> $g.r2.e
      is "R2 paper hard-refused on $g even with allow-overflow" "$? $(grep -c '^PACKET' $g.r2.o) $(grep -c '"skipped for safety"' $g.r2.o)" "3 0 1"
   done
   for g in g16g g16s g16c; do
      RAW_DRY=$g RAW_DRY_KIT=1 timeout 20 "$t/paper_litmus_render" R2 0.2 1024 1 256 > $g.r2no.o 2> $g.r2no.e
      is "R2 paper refused on $g without opt-in" "$? $(grep -c '^PACKET' $g.r2no.o) $(grep -c '"skipped for safety"' $g.r2no.o)" "3 0 1"
      RAW_DRY=$g RAW_DRY_KIT=1 timeout 20 "$t/paper_litmus_render" R2 0.5 1024 1 256 allow-overflow > $g.r2ok.o 2> $g.r2ok.e
      is "R2 paper opted-in on $g runs valid probe packets and exits 0 at draw limit" "$? $(($(grep -c '^PACKET' $g.r2ok.o) > 0)) $(grep -c 'would refuse' $g.r2ok.e) $(grep -c '"no overflow within safety limits"' $g.r2ok.o)" "0 1 0 1"
   done
   RAW_DRY=g16g RAW_DRY_KIT=1 RL_OVERFLOW=1 timeout 20 "$t/paper_litmus_render" R2 0.5 1024 1 1024 > g16g.r2cap.o 2> g16g.r2cap.e
   is "R2 paper enforces 256-draw cap unconditionally under RL_OVERFLOW=1" "$? $(grep -c '"draw_limit":256' g16g.r2cap.o)" "0 1"; }

here=$PWD; export FAKE_HOST=$(uname -n) FAKE_ALLOW_ROOT=1
groups="probe_refuses_chip probe_refuses_state probe_flow probe_spill probe_fans probe_private probe_messages probe_dies probe_plans probe_r2_gate probe_paper"
export TIMEFORMAT="   (%R s)"
for n in $groups; do
   ( set +e +o pipefail; mkdir "$t/$n"; cd "$t/$n"; tree; : > kmsg; K=$t/aurora-gpu-probe; k="timeout 60 $K"; export FAKE_LOCK=$$.$n FAKE_KMSG=$PWD/kmsg FAKE_TREE=$PWD/tree FAKE_PLAN=$PWD/plan FAKE_GPU="13G 100 1"; time $n ) > "$t/$n.out" 2>&1 &
done
wait
for n in $groups; do echo "-- $n"; cat "$t/$n.out"; done
! grep -q -E '^WRONG|: line [0-9]+: .*(not found|error)' "$t"/*.out
