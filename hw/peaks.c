/* How close do our speed tests get to the hardware? Each probe is changed one thing at a time until it stops getting faster, and every rate is
 * recorded with the GPU clock at which it ran.
 *
 * usage: peaks <test>...
 * arithmetic: verify clock arith best core size      memory: bandwidth owner      launches: starts spread
 *
 * Clock: `mhz`, see clock.h. `chain_ns` is a check that needs no kernel: one thread's dependent multiply-add, always the same number of cycles,
 * timed in the same kick. A row is good when both are at the chip's usual value.
 * Timing is that of measure.c: long minus short launch within one kick, median of 15, spread = upper over lower quartile. */
#include <errno.h>
#include <math.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/utsname.h>
#include "asm/peaks.h"
#include "asm/shaders.h"
#include "clock.h"
#include "enc.h"

#define N(a) (sizeof(a) / sizeof((a)[0]))
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)
enum { SAMPLES = 15, PACKETS = 8, REF_OPS = 1 << 16 }; /* the clock check: four times that many operations against one time */
struct work { struct program p; struct launch l; };
static struct raw r; static struct raw_queue q, *on = &q; static uint32_t packet_flags; static struct drm_aurora_compute_program extra; /* added to what the kernel is told about the program */
static struct barrier_words bw; static struct raw_mem cs[PACKETS], ts, out, table;
static struct work warm_work, mark_work, ref_work[2]; static char kernel[65]; static double chain_ns; static uint32_t cores;

static struct work
launch(struct program p, uint32_t x, uint32_t y, uint32_t lx, uint32_t ly) { return (struct work){p, launch_defaults(&r, (uint32_t[]){x, y, 1}, (uint32_t[]){lx, ly, 1})}; }
static struct program
probe(const char *name, const uint64_t *u, uint32_t nu) { const struct asm_shader *a = asm_shader(&r, name); if (!a) DIE("no shader %s", name); return enc_program(&r, &a->s, u, nu); }
#define PROBE(name, ...) probe(name, (uint64_t[]){__VA_ARGS__}, N(((uint64_t[]){__VA_ARGS__})))
static uint32_t unroll(const char *name) { return asm_shader(&r, name)->unroll; }

static void
packet(int slot, const struct work *w, uint32_t reps)
{
   struct stream s = {.cpu = cs[slot].cpu, .va = cs[slot].va, .cap = cs[slot].size};
   for (uint32_t i = 0; i < reps; i++) { enc_launch(&r, &s, &w->p, &w->l); enc_barrier(&r, &s, bw.strong); }
   enc_barrier(&r, &s, bw.strong_memory); enc_end(&r, &s);
   struct drm_aurora_compute_program res; const bool need = enc_resources(&r, &w->p, &w->l, &res);
   if (need) { res.threadgroup_bytes += extra.threadgroup_bytes; res.threads += extra.threads; res.primary_bytes += extra.primary_bytes; }
   raw_push(on, &(struct raw_compute){.flags = packet_flags, .stream = s.va, .stream_end = s.va + s.len, .prior_compute = slot ? 1 : 0, .programs = &res, .program_count = need, .start_va = ts.va + slot * 16, .end_va = ts.va + slot * 16 + 8});
}
static void
go(void) { int e = raw_kick(on); if (!e) e = raw_wait(on, 10); if (e || !raw_ok(&r)) DIE("GPU work failed: %d, status %u error %d", e, r.status->status, r.status->error); }

static int cmp(const void *a, const void *b) { const double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }
struct cost { double q1, med, q3; }; /* ns, long minus short */
static double spread(struct cost c) { return c.q1 > 0 ? c.q3 / c.q1 : 99; }
/* The time by which `hi` is longer than `lo`, each run `reps` times. */
static struct cost
cost(const struct work *lo, const struct work *hi, uint32_t reps)
{
   double v[SAMPLES], f[SAMPLES];
   for (int i = -1; i < SAMPLES; i++) {
      packet(0, &warm_work, 1); packet(1, &mark_work, 1); packet(2, lo, reps); packet(3, hi, reps); packet(4, &ref_work[0], 1); packet(5, &ref_work[1], 1); if (!i) clock_start(); go(); if (i < 0) continue;
      const volatile uint64_t *t = ts.cpu; v[i] = ((double)(t[7] - t[5]) - (double)(t[5] - t[3])) * r.ns_per_tick / reps; f[i] = ((double)(t[11] - t[9]) - (double)(t[9] - t[7])) * r.ns_per_tick / (3 * REF_OPS);
   }
   clock_stop(); qsort(v, SAMPLES, 8, cmp); qsort(f, SAMPLES, 8, cmp); chain_ns = f[SAMPLES / 2];
   return (struct cost){v[SAMPLES / 4], v[SAMPLES / 2], v[SAMPLES - 1 - SAMPLES / 4]};
}
#define ROW(fmt, ...) do { printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"mhz\":[%u,%u,%u],\"chain_ns\":%.3f," fmt "}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, mhz[0], mhz[1], mhz[2], chain_ns, __VA_ARGS__); fflush(stdout); } while (0)

/* The forms of shaders/peak.*.s. */
static const char *const op_name[] = {"f32 fma", "f16 fma", "f32 add", "f32 mul", "i32 mul-add", "i16 mul-add", "i32 add", "i16 add", "i32 xor"},
   *const form_name[] = {"self", "constants", "uniforms", "2 registers", "1 register", "3 chains"}, *const hint_name[] = {"none", "keep", "keep+give up", "give up"};
static const struct peak *peaks(void) { return !r.agx3 ? agx2_peaks : r.info.hal_generation < 300 ? agx3b_peaks : r.info.hal_generation < 400 ? agx3c_peaks : agx3d_peaks; }
static uint32_t per_round(const struct peak *p) { return p->unroll * (1 + (p->also[0] >= 0) + (p->also[1] >= 0)); }
static uint64_t bits(float a, float b) { uint32_t u[2]; memcpy(u, &a, 4); memcpy(u + 1, &b, 4); return u[0] | (uint64_t)u[1] << 32; }
static bool is_float(const struct peak *p) { return p->op < 4; }
static struct program
peak_program(const struct peak *p, uint32_t rounds)
{
   static uint8_t code[1 << 16]; const uint32_t n = strlen(p->hex) / 2; if (n > sizeof(code)) DIE("long shader");
   for (uint32_t i = 0; i < n; i++) { const char b[3] = {p->hex[2 * i], p->hex[2 * i + 1], 0}; code[i] = strtoul(b, NULL, 16); }
   /* Constants for integers or floats, by the first operation; the 16-bit ones are the low halves of two words. */
   const uint64_t u[] = {out.va, rounds, is_float(p) ? bits(-0.96875f, 1.5f) : 1664525ull | 1013904223ull << 32, is_float(p) ? 0xbbc0ull | 0x3e00ull << 32 : 0x65edull | 0xf35full << 32};
   return enc_program(&r, &(struct shader){code, n, p->regs_16, 0}, u, 4);
}
/* What one chain should hold afterwards, all in 32 bits as the shader leaves it. */
static double h16(uint32_t u) { _Float16 h; const uint16_t s = u; memcpy(&h, &s, 2); return (double)h; }
static uint32_t to16(double d) { const _Float16 h = (_Float16)d; uint16_t u; memcpy(&u, &h, 2); return u; }
static float f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t u32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint32_t
step(int op, int form, bool floats, uint32_t x, uint32_t y, uint32_t z)
{
   const bool self = form == 0, imm = form == 1 || self; const uint32_t c32[2] = {floats ? u32(-0.96875f) : 1664525u, floats ? u32(1.5f) : 1013904223u}, c16[2] = {floats ? 0xbbc0u : 0x65edu, floats ? 0x3e00u : 0xf35fu};
   switch (op) {
   case 0: return u32(form == 5 ? fmaf(f32(y), f32(z), f32(x)) : self ? fmaf(f32(x), f32(x), -1.5f) : fmaf(f32(x), -0.96875f, 1.5f));
   case 1: return to16(form == 5 ? h16(y) * h16(z) + h16(x) : self ? h16(x) * h16(x) - 1.5 : h16(x) * -0.96875 + 1.5);
   case 2: return u32(f32(x) + (imm ? -1.5f : f32(c32[0])));
   case 3: return u32(f32(x) * -0.96875f);
   case 4: return self ? x * x + 1 : form == 1 ? x * 5 + 3 : x * c32[0] + (form == 4 ? 3 : c32[1]);
   case 5: return (self ? x * x + 1 : form == 1 ? x * 5 + 3 : x * c16[0] + (form == 4 ? 3 : c16[1])) & 0xffff;
   case 6: return x + (imm ? 1 : c32[0]);
   case 7: return (x + (imm ? 1 : c16[0])) & 0xffff;
   default: return x ^ (imm ? 7 : c32[0]);
   }
}
static uint32_t
wrong(const struct peak *p, uint32_t threads, uint32_t rounds)
{
   struct work w = launch(peak_program(p, rounds), threads, 1, 64, 1); uint32_t *o = out.cpu, bad = 0; memset(o, 0, threads * 4ull); packet(0, &w, 1); go(); const int op[3] = {p->op, p->also[0], p->also[1]};
   for (uint32_t t = 0; t < threads; t++) {
      uint32_t x[3][16], sum = 0;
      for (int j = 0; j < 3; j++) for (int c = 0; c < p->chains && op[j] >= 0; c++) { const uint32_t v = (t + c) & 1023; const float f = v * (1 / 1024.f); x[j][c] = op[j] == 1 ? to16(f) : op[j] < 4 ? u32(f) : op[j] == 5 || op[j] == 7 ? v & 0xffff : v; }
      for (uint32_t i = 0; i < rounds; i++) for (int k = 0; k < p->unroll; k++) for (int j = 0; j < 3; j++) if (op[j] >= 0) { uint32_t *a = x[j]; const int c = p->chains; a[k % c] = step(op[j], p->form, is_float(p), a[k % c], a[(k + 1) % c], a[(k + 2) % c]); }
      for (int j = 0; j < 3; j++) for (int c = 0; c < p->chains && op[j] >= 0; c++) sum ^= x[j][c];
      bad += sum != o[t];
   }
   return bad;
}
#define PEAK_FMT "\"op\":\"%s\",\"also\":[\"%s\",\"%s\"],\"operands\":\"%s\",\"chains\":%d,\"hint\":\"%s\",\"unroll\":%d"
#define ALSO(p, i) (p)->also[i] < 0 ? "" : op_name[(p)->also[i]]
#define PEAK_ARG(p) op_name[(p)->op], ALSO(p, 0), ALSO(p, 1), form_name[(p)->form], (p)->chains, hint_name[(p)->hint], (p)->unroll

static void
verify(void)
{
   for (int i = 0; i < PEAKS; i++) { const struct peak *p = &peaks()[i]; ROW("\"test\":\"verify\",\"form\":%d," PEAK_FMT ",\"wrong\":%u", i, PEAK_ARG(p), wrong(p, 4096, 3)); }
}
/* ns for one more operation of every thread, from launches of `th` threads that differ only in the number of rounds. */
static struct cost
per_op(const struct peak *p, uint32_t th, uint32_t local, double ops, double *n)
{
   uint32_t a = ops / per_round(p); if (!a) a = 1;
   const struct work lo = launch(peak_program(p, a), th, 1, local, 1), hi = launch(peak_program(p, 3 * a), th, 1, local, 1); *n = 2.0 * a * per_round(p); return cost(&lo, &hi, 1);
}
/* One thread alone: cycles per instruction of a dependent chain, by operation. */
static void
clock_test(void)
{
   for (int i = 0; i < TIMED; i++) {
      const struct peak *p = &peaks()[i]; if (p->form > 1 || p->also[0] >= 0 || p->unroll != 128 || p->chains > 4) continue;
      double n; const struct cost c = per_op(p, 1, 1, 1 << 18, &n); ROW("\"test\":\"one_thread\",\"form\":%d," PEAK_FMT ",\"ns_per_op\":%.4f,\"cycles\":%.3f,\"spread\":%.2f", i, PEAK_ARG(p), c.med / n, c.med / n * mhz[1] / 1000, spread(c));
   }
}
/* All cores full. Operations count per lane: a multiply-add is one. */
static void
rate_row(const char *test, int i, uint32_t per_core, uint32_t local, double ops)
{
   const struct peak *p = &peaks()[i]; double n; const struct cost c = per_op(p, cores * per_core, local, ops, &n); const double rate = n * cores * per_core / c.med;
   ROW("\"test\":\"%s\",\"form\":%d," PEAK_FMT ",\"threads_per_core\":%u,\"local\":%u,\"ops_per_ns\":%.1f,\"per_core_clock\":%.2f,\"spread\":%.2f", test, i, PEAK_ARG(p), per_core, local, rate, mhz[1] ? rate / cores / mhz[1] * 1000 : 0, spread(c));
}
static void best(void) { for (int i = 0; i < TIMED; i++) rate_row("best", i, 65536, 64, 4096); } /* long enough that the ends of a launch do not count */
static void arith(void) { for (int i = 0; i < TIMED; i++) rate_row("arith", i, 65536, 64, 1024); }
static int
find(int op, int form, int chains, int hint, int also)
{
   for (int i = 0; i < TIMED; i++) { const struct peak *p = &peaks()[i]; if (p->op == op && p->form == form && p->chains == chains && p->hint == hint && p->also[0] == also && p->also[1] < 0 && p->unroll == (also < 0 ? 128 : 64)) return i; }
   DIE("no form %d %d %d %d %d", op, form, chains, hint, also);
}
/* One workgroup on one core, 1 to 32 SIMD groups: how many does it take to fill the units? */
static void
core(void)
{
   static const uint32_t simd[] = {1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32}; static const int f[][5] = {{0, 0, 1, 2, -1}, {0, 0, 4, 2, -1}, {0, 0, 1, 0, -1}, {1, 0, 1, 2, -1}, {2, 1, 1, 2, -1}, {4, 0, 1, 2, -1}, {6, 1, 1, 2, -1}, {6, 1, 4, 2, -1}, {0, 0, 1, 2, 1}, {0, 0, 1, 2, 6}};
   for (uint32_t k = 0; k < N(f); k++) for (uint32_t i = 0; i < N(simd); i++) {
      const int at = find(f[k][0], f[k][1], f[k][2], f[k][3], f[k][4]); const struct peak *p = &peaks()[at]; double n; const uint32_t th = simd[i] * 32; const struct cost c = per_op(p, th, th, 1 << 18, &n); const double rate = n * th / c.med;
      ROW("\"test\":\"core\",\"form\":%d," PEAK_FMT ",\"simd_groups\":%u,\"ops_per_ns\":%.2f,\"per_core_clock\":%.2f,\"spread\":%.2f", at, PEAK_ARG(p), simd[i], rate, mhz[1] ? rate / mhz[1] * 1000 : 0, spread(c));
   }
}
/* The same work in workgroups of other sizes, and with fewer threads per core at a time. */
static void
size(void)
{
   static const uint32_t local[] = {32, 64, 128, 256, 512, 1024}; const int at[] = {find(0, 0, 1, 2, -1), find(6, 1, 1, 2, -1), find(4, 0, 1, 2, -1)};
   for (uint32_t k = 0; k < N(at); k++) for (uint32_t i = 0; i < N(local); i++) rate_row("size", at[k], 65536, local[i], 1024);
   for (uint32_t k = 0; k < N(at); k++) for (uint32_t t = 256; t <= 262144; t *= 4) rate_row("load", at[k], t, 64, t < 65536 ? 67108864. / t : 1024);
}

/* Bandwidth by how much memory all threads together touch, over and over. The table is not in a CPU cache. Each core has 4096 threads. "wide":
 * the 64 threads of a workgroup read neighbours together, otherwise each thread reads a run of its own. No run overlaps the next one, so on a
 * large footprint nobody finds what another core has just fetched; the short launch of the largest one reads other memory than the long one. */
static struct program
fetch_program(const struct fetch *f, uint64_t src, uint32_t rounds, uint32_t stride, uint32_t count)
{
   static uint8_t code[1 << 12]; const uint32_t n = strlen(f->p.hex) / 2; if (n > sizeof(code)) DIE("long shader");
   for (uint32_t i = 0; i < n; i++) { const char b[3] = {f->p.hex[2 * i], f->p.hex[2 * i + 1], 0}; code[i] = strtoul(b, NULL, 16); }
   return enc_program(&r, &(struct shader){code, n, f->p.regs_16, 0}, (const uint64_t[]){src, out.va, rounds, stride | (uint64_t)(count - 1) << 32}, 4);
}
static const struct fetch *fetches(void) { return !r.agx3 ? agx2_fetch : r.info.hal_generation < 300 ? agx3b_fetch : r.info.hal_generation < 400 ? agx3c_fetch : agx3d_fetch; }
static bool has(const struct fetch *f, const char *what) { return strstr(f->name, what); }
static void
bandwidth(void)
{
   uint32_t *t = table.cpu, *o = out.cpu; for (uint32_t i = 0; i < 65536; i++) t[i] = i * 2654435761u;
   for (int turn = 0; turn < 2; turn++) for (int k = 0; k < FETCHES; k++) { /* right answers first; stores last, they overwrite the table */
      const struct fetch *f = &fetches()[k]; const bool store = has(f, "store"), wide = has(f, "wide"); const uint32_t w = has(f, "word") ? 1 : 4, count = 4096, per = f->p.unroll, th = 4096; uint32_t bad = 0; if (store != turn) continue;
      const struct work one = launch(fetch_program(f, table.va, 8, 77, count), th, 1, 64, 1); if (store) memset(t, 0, count * 16); packet(0, &one, 1); go();
      if (store) for (uint32_t i = 0; i < count * 4; i++) bad += t[i] != (i % 4 ? i % 4 : 8);
      else for (uint32_t x = 0; x < th; x++) {
         const uint32_t start = wide ? x / 64 * 77 + x % 64 : x * 77; uint32_t sum = 0;
         for (uint32_t i = 0; i < 8 * per; i++) sum ^= ((start + i * (wide ? 64 : 1)) % count * w + i % per % w) * 2654435761u;
         bad += sum != o[x];
      }
      ROW("\"test\":\"verify\",\"probe\":\"%s\",\"wrong\":%u", f->name, bad);
#ifndef ON_PAPER
      if (bad) DIE("%s is wrong", f->name);
#endif
   }
   static const uint32_t most[] = {16384, 262144}; static const char *const map[] = {"", ", GPU-cached mapping"}; struct raw_mem cached = raw_alloc_mapped(&r, 32ull << 20, DRM_AURORA_VM_PROT_CACHED, 0);
   for (int m = 0; m < (r.uncached_only ? 1 : 2); m++) for (int k = 0; k < FETCHES; k++) for (uint64_t kib = 4; kib <= most[!m]; kib *= kib < 65536 ? 2 : 4) {
      const struct fetch *f = &fetches()[k]; const uint32_t w = has(f, "word") ? 4 : 16, per = f->p.unroll, a = (kib <= 16384 ? 384 : 32) / per, th = cores * 4096, stride = 3 * a * per * (has(f, "wide") ? 64 : 1), count = kib * 1024 / w;
      if ((m || per != 4) && ((kib != 16 && kib != 256 && kib != 4096) || has(f, "word") || !has(f, "wide"))) continue; /* variants on a few sizes */
      const uint64_t from = m ? cached.va : table.va;
      const struct work lo = launch(fetch_program(f, from + (kib > 65536 ? 512ull << 20 : 0), a, stride, count), th, 1, 64, 1), hi = launch(fetch_program(f, from, 3 * a, stride, count), th, 1, 64, 1);
      const struct cost c = cost(&lo, &hi, 1); const double bytes = 2.0 * a * per * w * th / c.med;
      ROW("\"test\":\"bandwidth\",\"probe\":\"%s%s\",\"kib\":%llu,\"bytes_per_access\":%u,\"in_flight\":%u,\"gb_per_s\":%.1f,\"bytes_per_core_clock\":%.1f,\"spread\":%.2f", f->name, map[m], (unsigned long long)kib, w, per, bytes, mhz[1] ? bytes / cores / mhz[1] * 1000 : 0, spread(c));
   }
}
/* Are lines that the CPU still holds slow for the GPU, also with more memory than any cache holds? The buffer is CPU-cached and written again
 * before every sample; then either nothing happens, or the CPU reads 256 MiB of something else, or the GPU does. `first` reads every vector
 * once, `second` once more, each less the time of an empty packet. `random_per_ns`: 32-bit loads at random places, after
 * those passes; `random_unread_per_ns`: the same when the CPU has written again and nobody has read (not when something else was read in between).
 * memset alone is no test: it may go around the CPU's caches. */
static void
hold(const struct raw_mem *m, uint64_t bytes) /* write one word of every line, in no order the CPU's prefetcher or a write-around path would like */
{
   volatile uint32_t *p = m->cpu; const uint64_t lines = bytes / 128; static uint32_t x; x++; for (uint64_t i = 0; i < lines; i++) p[(i * 2654435761u & (lines - 1)) * 32] = x + i;
}
static void
owner(void)
{
   static const char *const how[] = {"CPU wrote a word per line", "CPU filled it with memset", "CPU wrote it, then read other memory", "CPU wrote it, then GPU read other memory", "CPU wrote it, then GPU wrote it"}; enum { MEMSET = 1, CPU_READ, GPU_READ, GPU_WROTE }; const uint64_t big = 256ull << 20;
   struct raw_mem t = raw_alloc(&r, big, RAW_READBACK), other = raw_alloc(&r, big, RAW_READBACK); memset(other.cpu, 1, big);
   const struct fetch *f = &fetches()[0]; const uint32_t per = f->p.unroll;
   for (uint32_t mib = 1; mib <= 256; mib *= 2) for (uint32_t h = 0; h < N(how); h++) {
      enum { TIMES = 15 }; double v[2][TIMES]; const uint32_t count = mib << 16; const struct work w = launch(fetch_program(f, t.va, 64 / per, 64, count), count / 64, 1, 64, 1), away = launch(fetch_program(f, other.va, 64 / per, 64, big / 16), big / 1024, 1, 64, 1),
         set = launch(fetch_program(&fetches()[1], t.va, 64 / per, 64, count), count / 64, 1, 64, 1);
      clock_start();
      for (int i = 0; i < TIMES; i++) {
         if (h == MEMSET) memset(t.cpu, i + 1, (uint64_t)mib << 20); else hold(&t, (uint64_t)mib << 20);
         if (h == CPU_READ) { uint64_t x = 0; for (uint64_t k = 0; k < big / 8; k += 8) x += ((volatile uint64_t *)other.cpu)[k]; if (x == 1) printf("\n"); }
         packet(0, &warm_work, 1); packet(1, h == GPU_READ ? &away : h == GPU_WROTE ? &set : &mark_work, 1); packet(2, &mark_work, 1); packet(3, &mark_work, 1); packet(4, &w, 1); packet(5, &mark_work, 1); packet(6, &w, 1); go();
         const volatile uint64_t *a = ts.cpu; for (int k = 0; k < 2; k++) v[k][i] = ((double)(a[9 + 4 * k] - a[7 + 4 * k]) - (double)(a[7] - a[5])) * r.ns_per_tick;
      }
      clock_stop(); const double bytes = (double)mib * (1 << 20); for (int k = 0; k < 2; k++) qsort(v[k], TIMES, 8, cmp);
      const struct work lo = launch(PROBE("rand", t.va, out.va, 16, count * 4 - 1), cores * 16384, 1, 64, 1), hi = launch(PROBE("rand", t.va, out.va, 48, count * 4 - 1), cores * 16384, 1, 64, 1); const struct cost c = cost(&lo, &hi, 1);
      if (h == MEMSET) memset(t.cpu, 99, (uint64_t)mib << 20); else hold(&t, (uint64_t)mib << 20);
      if (h == GPU_WROTE) { packet(0, &set, 1); go(); }
      const struct cost fresh = h == CPU_READ || h == GPU_READ ? c : cost(&lo, &hi, 1); for (int k = 0; k < 2; k++) for (int i = 0; i < TIMES; i++) if (v[k][i] < 1) v[k][i] = 1e15; /* shorter than the noise: rate 0 */
      ROW("\"test\":\"owner_first\",\"how\":\"%s\",\"mib\":%u,\"first_gb_per_s\":%.1f,\"first_spread\":%.2f,\"second_gb_per_s\":%.1f,\"second_spread\":%.2f,\"random_per_ns\":%.2f,\"random_spread\":%.2f,\"random_unread_per_ns\":%.2f", how[h], mib, bytes / v[0][TIMES / 2], v[0][TIMES * 3 / 4] / v[0][TIMES / 4], bytes / v[1][TIMES / 2], v[1][TIMES * 3 / 4] / v[1][TIMES / 4], 32. * unroll("rand") * cores * 16384 / c.med, spread(c), 32. * unroll("rand") * cores * 16384 / fresh.med);
   }
}

/* A queue of another priority. False if the kernel does not give it to us. */
static bool
queue_open(struct raw_queue *n, uint32_t priority)
{
   raw_queue_open(&r, n); if (priority == DRM_AURORA_PRIORITY_MEDIUM) return true; /* its fence is what we keep */
   struct drm_aurora_queue_create c = {.vm_id = r.vm, .priority = priority, .usc_exec_base = r.code_base}; if (ioctl(r.fd, DRM_IOCTL_AURORA_QUEUE_CREATE, &c)) return false;
   n->id = c.queue_id; n->bytes = c.ring_bytes; n->ring = mmap(NULL, c.ring_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, r.fd, c.ring_mmap_offset); n->progress = mmap(NULL, RAW_PAGE, PROT_READ, MAP_SHARED, r.fd, c.progress_mmap_offset);
   if (n->ring == MAP_FAILED || n->progress == MAP_FAILED) DIE("map queue");
   return true;
}
/* What a driver sets for a packet or a queue, one change at a time. */
struct setting { const char *name; uint32_t flags, priority; struct drm_aurora_compute_program extra; uint64_t needs; };
static const struct setting settings[] = {
   {"default", 0, 1, {0}, 0}, {"queue priority low", 0, 0, {0}, 0}, {"queue priority high", 0, 2, {0}, 0}, {"touches no query", DRM_AURORA_COMPUTE_NO_QUERY_ACCESS, 1, {0}, DRM_AURORA_FEAT_COMPUTE_NO_QUERY_ACCESS},
   {"visible completion", DRM_AURORA_COMPUTE_VISIBLE_COMPLETION, 1, {0}, DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION}, {"cost auto", DRM_AURORA_COMPUTE_COST_AUTO, 1, {0}, DRM_AURORA_FEAT_COMPUTE_PLACEMENT},
   {"cost light", DRM_AURORA_COMPUTE_COST_LIGHT, 1, {0}, DRM_AURORA_FEAT_COMPUTE_PLACEMENT}, {"cost heavy", DRM_AURORA_COMPUTE_COST_HEAVY, 1, {0}, DRM_AURORA_FEAT_COMPUTE_PLACEMENT},
   {"1024 threads declared", 0, 1, {.threads = 960}, DRM_AURORA_FEAT_COMPUTE_RESOURCES}, {"32 KiB of workgroup memory declared", 0, 1, {.threadgroup_bytes = 32768}, DRM_AURORA_FEAT_COMPUTE_RESOURCES}};
static bool
use(const struct setting *s) /* false: not on this chip */
{
   static struct raw_queue opened[N(settings)]; static bool is_open[N(settings)]; const uint32_t i = s - settings;
   if (s->needs && !(r.info.feat_compat & s->needs)) return false;
   if (r.info.hal_generation < 300 && (s->flags & DRM_AURORA_COMPUTE_VISIBLE_COMPLETION || s->extra.threads || s->extra.threadgroup_bytes)) return false;
   if (!is_open[i]) { if (s->priority == 1) opened[i] = q; else if (!queue_open(&opened[i], s->priority)) { fprintf(stderr, "%s: refused, %s\n", s->name, strerror(errno)); return false; } is_open[i] = true; }
   on = s->priority == 1 ? &q : &opened[i]; packet_flags = s->flags | (s->flags & (7 * DRM_AURORA_COMPUTE_COST_AUTO) && r.info.hal_generation >= 300 ? DRM_AURORA_COMPUTE_VISIBLE_COMPLETION : 0); extra = s->extra; return true;
}
/* Empty workgroups started per ns: by size, by what the driver sets, and from several queues at once. */
static void
starts(void)
{
   static const uint32_t local[] = {1, 32, 64, 128, 256, 512, 1024};
   for (uint32_t i = 0; i < N(settings); i++) for (uint32_t l = 0; l < N(local); l++) {
      if (i && local[l] != 64) continue;
      if (!use(&settings[i])) continue;
      const struct program e = probe("empty", NULL, 0); const uint32_t y = local[l] > 64 ? 256 * 64 / local[l] : 256; const struct work lo = launch(e, 1024 * local[l], y, local[l], 1), hi = launch(e, 1024 * local[l], 3 * y, local[l], 1); const struct cost c = cost(&lo, &hi, 1); const double rate = 2048. * y / c.med;
      ROW("\"test\":\"starts\",\"setting\":\"%s\",\"queues\":1,\"local\":%u,\"groups_per_ns\":%.4f,\"groups_per_clock\":%.3f,\"spread\":%.2f", settings[i].name, local[l], rate, mhz[1] ? rate / mhz[1] * 1000 : 0, spread(c));
   }
   use(settings); static struct raw_queue more[4]; for (uint32_t i = 0; i < 4; i++) raw_queue_open(&r, &more[i]);
   const struct work w = launch(probe("empty", NULL, 0), 1024 * 64, 1024, 64, 1); /* a million groups, about 1 ms */
   for (uint32_t n = 1; n <= 4; n *= 2) {
      double v[SAMPLES]; clock_start();
      for (int i = -1; i < SAMPLES; i++) {
         for (uint32_t k = 0; k < n; k++) { on = &more[k]; packet(k * 2 + 0, &warm_work, 1); }
         for (uint32_t k = 0; k < n; k++) { on = &more[k]; packet(k * 2 + 1, &w, 1); }
         for (uint32_t k = 0; k < n; k++) if (raw_kick(&more[k])) DIE("kick");
         for (uint32_t k = 0; k < n; k++) if (raw_wait(&more[k], 10) || !raw_ok(&r)) DIE("GPU work failed");
         const volatile uint64_t *t = ts.cpu; uint64_t first = ~0ull, last = 0; for (uint32_t k = 0; k < n; k++) { if (t[k * 4 + 2] < first) first = t[k * 4 + 2]; if (t[k * 4 + 3] > last) last = t[k * 4 + 3]; }
         if (i >= 0) v[i] = (double)(last - first) * r.ns_per_tick;
      }
      clock_stop(); qsort(v, SAMPLES, 8, cmp); const double rate = 1048576.0 * n / v[SAMPLES / 2]; chain_ns = 0;
      ROW("\"test\":\"starts\",\"setting\":\"default\",\"queues\":%u,\"local\":64,\"groups_per_ns\":%.4f,\"groups_per_clock\":%.3f,\"spread\":%.2f", n, rate, mhz[1] ? rate / mhz[1] * 1000 : 0, v[SAMPLES * 3 / 4] / v[SAMPLES / 4]);
   }
   on = &q;
}

/* Which core gets each workgroup? One change at a time from `cores` workgroups of 64 threads in a row. `launches` splits them into launches
 * of equal size with nothing between. Prints cores used and the busiest core over 15 runs, and the first run in full: workgroups by core, a
 * space between clusters. */
struct deal { const char *what; uint32_t x, y, lx, ly, rounds, sub, launches, setting; };
static void
deal(const struct deal *d)
{
   if (!use(&settings[d->setting])) return;
   enum { TIMES = 15 }; const uint32_t width = d->x * d->lx, groups = d->x * d->y * d->launches; uint32_t *o = out.cpu, first[1024] = {0}, same = 0; double used = 0, busiest = 0, split = 0;
   for (int t = 0; t < TIMES; t++) {
      struct stream s = {.cpu = cs[0].cpu, .va = cs[0].va, .cap = cs[0].size}; struct work w; memset(o, 0xff, (uint64_t)width * d->y * d->ly * d->launches * 4);
      for (uint32_t k = 0; k < d->launches; k++) { w = launch(PROBE("where", out.va + (uint64_t)k * width * d->y * d->ly * 4, d->rounds, width), width, d->y * d->ly, d->lx, d->ly); if (d->sub < 8) w.l.subkernel_x = d->sub; enc_launch(&r, &s, &w.p, &w.l); }
      enc_barrier(&r, &s, bw.strong); enc_barrier(&r, &s, bw.strong_memory); enc_end(&r, &s); struct drm_aurora_compute_program res; const bool need = enc_resources(&r, &w.p, &w.l, &res); if (need) { res.threads += extra.threads; res.threadgroup_bytes += extra.threadgroup_bytes; }
      raw_push(on, &(struct raw_compute){.flags = packet_flags, .stream = s.va, .stream_end = s.va + s.len, .programs = &res, .program_count = need}); go();
      uint32_t c[1024] = {0}, most = 0; for (uint32_t k = 0; k < d->launches; k++) for (uint32_t y = 0; y < d->y; y++) for (uint32_t x = 0; x < d->x; x++) {
         const uint32_t *at = &o[((uint64_t)k * d->y + y) * d->ly * width + x * d->lx];
#ifdef ON_PAPER
         const uint32_t core = 0;
#else
         const uint32_t core = *at; if (core >= N(c)) DIE("core %u", core);
#endif
         used += !c[core]++; if (c[core] > most) most = c[core]; split += at[(d->ly - 1) * width + d->lx - 1] != *at;
      }
      busiest += most; if (!t) memcpy(first, c, sizeof(c)); same += !memcmp(first, c, sizeof(c));
   }
   char text[1024]; uint32_t n = 0; for (uint32_t i = 0; i < N(first); i++) if (r.info.core_masks[i >> 4] >> (i & 15) & 1) { if (n && !(i & 15)) text[n++] = ' '; n += snprintf(text + n, sizeof(text) - n, first[i] < 10 ? "%u" : "(%u)", first[i]); if (n > 900) break; }
   text[n] = 0; mhz[0] = mhz[1] = mhz[2] = 0; chain_ns = 0;
   ROW("\"test\":\"spread\",\"change\":\"%s\",\"setting\":\"%s\",\"grid\":[%u,%u],\"local\":[%u,%u],\"rounds\":%u,\"subkernel_x\":%d,\"launches\":%u,\"groups\":%u,\"cores_used\":%.1f,\"busiest\":%.2f,\"split_groups\":%.0f,\"same_as_first\":%u,\"by_core\":\"%s\"",
      d->what, settings[d->setting].name, d->x, d->y, d->lx, d->ly, d->rounds, d->sub < 8 ? (int)d->sub : -1, d->launches, groups, used / TIMES, busiest / TIMES, split, same, text);
}
static void
spread_test(void)
{
   const uint32_t n = cores; const struct deal base = {"none", n, 1, 64, 1, 4000, 9, 1, 0}; struct deal d = base; deal(&d);
   for (d.sub = 0; r.agx3 && d.sub < 8; d.sub++) { d.what = "launch field"; deal(&d); } d = base;
   static const uint32_t local[][2] = {{1, 1}, {8, 1}, {32, 1}, {128, 1}, {256, 1}, {512, 1}, {1024, 1}, {8, 8}, {32, 32}}; for (uint32_t i = 0; i < N(local); i++) { d.what = "workgroup size"; d.lx = local[i][0]; d.ly = local[i][1]; deal(&d); } d = base;
   static const uint32_t down[] = {2, 4, 8}; for (uint32_t i = 0; i < 3; i++) for (uint32_t sub = 0; sub < (r.agx3 ? 10 : 1); sub += 3) { d.what = "grid shape"; d.y = down[i]; d.x = n / down[i]; if (!d.x) continue; d.sub = r.agx3 ? sub : 9; deal(&d); } d = base; d.what = "grid shape"; d.x = 1; d.y = n; deal(&d); d = base;
   static const uint32_t rounds[] = {10, 100, 1000, 20000}; for (uint32_t i = 0; i < N(rounds); i++) { d.what = "time per workgroup"; d.rounds = rounds[i]; deal(&d); } d = base;
   for (uint32_t i = 1; i < N(settings); i++) { d.what = "setting"; d.setting = i; deal(&d); } d = base;
   static const uint32_t parts[] = {2, 4, 8}; for (uint32_t i = 0; i < 3; i++) { d.what = "launches"; d.launches = parts[i]; d.x = n / parts[i]; if (!d.x) continue; deal(&d); } d = base; d.what = "launches"; d.x = 1; d.launches = n; deal(&d); d = base;
   static const uint32_t groups[] = {1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 30, 35, 45, 50, 60, 80, 120, 160, 320}; for (uint32_t i = 0; i < N(groups); i++) { d.what = "workgroups"; d.x = groups[i]; deal(&d); } d = base;
   static const uint32_t more[] = {20, 40, 80, 160}; for (d.sub = 0; r.agx3 && d.sub < 5; d.sub++) for (d.lx = 16; d.lx <= 256; d.lx *= 4) for (uint32_t i = 0; i < N(more); i++) { d.what = "launch field, size and number"; d.x = more[i]; deal(&d); }
   use(settings);
}

int
main(int argc, char **argv)
{
   struct utsname u; uname(&u); snprintf(kernel, sizeof(kernel), "%.*s", (int)strspn(u.release, "0123456789."), u.release); /* the rest may be a name somebody gave the build */
   clock_open();
   raw_open(&r); raw_queue_open(&r, &q); bw = enc_barrier_words(&r); cores = r.info.num_cores_total; for (int i = 0; i < PACKETS; i++) cs[i] = raw_alloc(&r, 256 * 1024, RAW_DATA);
   ts = raw_alloc(&r, RAW_PAGE, RAW_READBACK); out = raw_alloc(&r, 64ull << 20, RAW_READBACK); table = raw_alloc(&r, 1ull << 30, RAW_DATA);
   warm_work = launch(PROBE("alu_dep", out.va, 96), cores * 65536, 1, 64, 1); for (int i = 0; i < 2; i++) ref_work[i] = launch(PROBE("alu_dep", out.va, (i ? 4 : 1) * REF_OPS / unroll("alu_dep")), 1, 1, 1, 1); mark_work = launch(probe("empty", NULL, 0), 1, 1, 1, 1);
   static const struct { const char *name; void (*run)(void); } tests[] = {{"verify", verify}, {"clock", clock_test}, {"arith", arith}, {"best", best}, {"core", core}, {"size", size}, {"bandwidth", bandwidth}, {"owner", owner}, {"starts", starts}, {"spread", spread_test}};
   for (int i = 1; i < argc; i++) { bool found = false; for (uint32_t k = 0; k < N(tests); k++) if (!strcmp(argv[i], tests[k].name)) { found = true; tests[k].run(); } if (!found) DIE("no test %s", argv[i]); }
   return 0;
}
