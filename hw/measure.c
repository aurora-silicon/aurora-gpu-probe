/* Hardware costs measured without Mesa: our shaders, our command stream, straight to the kernel.
 *
 * usage: measure <test>...   tests: verify round launch alu memory occupancy placement mixed mixed2 owner
 *        crowd lanes footprint flight pairs queues crossed scatter partners guests cases beside reach deal pile core
 *        memory_maps owner_ways: memory and owner with every kind of mapping and every way to fill the buffer
 *
 * A cost is the difference between a long and a short run of the same launch, so the fixed cost of
 * a packet cancels. Each sample is one kick of five packets, each waiting for the one before:
 * warm-up, marker, short run, long run, clock check. Only end-of-packet times are used. Prints the median of
 * 15 samples and spread, the upper over the lower quartile. Samples with another program's work between the packets are repeated. Do not use a row whose spread is above 1.2 or
 * whose ref_ns is not the chip's usual one: the clock was low. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/utsname.h>
#include "asm/shaders.h"
#include "asm/peaks.h"
#include "enc.h"

#define N(a) (sizeof(a) / sizeof((a)[0]))
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)
enum { SAMPLES = 15, PACKETS = 40, REF_OPS = 1 << 19 };
/* One launch, or several in one stream: `next` follows after the barrier word `then` (0 for none). */
struct work { struct program p; struct launch l; const struct work *next; uint32_t then; };
static struct raw r; static struct raw_queue q, *on = &q; static struct barrier_words bw;
static uint64_t prior = 1; /* does a packet wait for the one before it? */
static struct raw_mem cs[PACKETS], ts, out, table; static struct work warm_work, mark_work, ref_work;
static double ref_ns; /* clock check: one thread's dependent multiply-add, timed inside the last cost() */
static char kernel[65];

static struct work
work(const char *name, uint32_t x, uint32_t y, uint32_t z, uint32_t lx, uint32_t ly, const uint64_t *u, uint32_t nu)
{
   const struct asm_shader *a = asm_shader(&r, name); if (!a) DIE("no shader %s", name);
   struct work w = {enc_program(&r, &a->s, u, nu), launch_defaults(&r, (uint32_t[]){x, y, z}, (uint32_t[]){lx, ly, 1})}; return w;
}
#define WORK1(name, x, lx, ...) work(name, x, 1, 1, lx, 1, (uint64_t[]){__VA_ARGS__}, N(((uint64_t[]){__VA_ARGS__})))
static uint32_t unroll(const char *name) { return asm_shader(&r, name)->unroll; }

/* Adds one packet that runs w reps times with a barrier after each. */
static void
packet(int slot, const struct work *w, uint32_t reps, uint32_t barrier)
{
   struct stream s = {.cpu = cs[slot].cpu, .va = cs[slot].va, .cap = cs[slot].size};
   for (uint32_t i = 0; i < reps; i++) {
      for (const struct work *k = w; k; k = k->next) { enc_launch(&r, &s, &k->p, &k->l); if (k->next && k->then) enc_barrier(&r, &s, k->then); }
      if (barrier) enc_barrier(&r, &s, barrier);
   }
   enc_barrier(&r, &s, bw.strong_memory); enc_end(&r, &s);
   struct drm_aurora_compute_program res[16] = {0}; uint32_t need = 0;
   for (const struct work *k = w; k; k = k->next) {
      if (need == N(res)) DIE("too many kinds of program"); /* the kernel wants each different storage need once */
      if (!enc_resources(&r, &k->p, &k->l, &res[need])) continue;
      uint32_t e = 0; while (memcmp(&res[e], &res[need], sizeof(res[0]))) e++;
      need += e == need;
   }
   struct raw_compute c = {.stream = s.va, .stream_end = s.va + s.len, .prior_compute = slot ? prior : 0, .programs = res, .program_count = need, .start_va = ts.va + slot * 16, .end_va = ts.va + slot * 16 + 8};
   raw_push(on, &c);
}
static void
go(void)
{
   int e = raw_kick(&q); if (!e) e = raw_wait(&q, 10);
   if (e || !raw_ok(&r)) DIE("GPU work failed: %d, status %u error %d", e, r.status->status, r.status->error);
}
static void run_once(const struct work *w) { packet(0, w, 1, 0); go(); }

static int cmp(const void *a, const void *b) { const double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }
struct cost { double q1, med, q3; }; /* ns per launch */
/* The samples of one cost: first one that only wakes the GPU, then SAMPLES. Work of another program (the desktop's) can run between two of our
 * packets and take many milliseconds. Our packets' own times stay right, but not the time from one end to the next, and that is what we take. Such a
 * sample has a packet that starts late after the one before; it is taken again, and the row says how often ("retaken"). */
struct samples { int taken; double v[SAMPLES], clock[SAMPLES], gap[SAMPLES]; };
static uint32_t retaken; /* since the last row */
static int
which(struct samples *s) /* the one to take now, SAMPLES when all are good */
{
   if (s->taken <= SAMPLES) return s->taken - 1;
   if (s->taken > 4 * SAMPLES) return SAMPLES;
   double g[SAMPLES]; memcpy(g, s->gap, sizeof(g)); qsort(g, SAMPLES, sizeof(*g), cmp);
   for (int i = 0; i < SAMPLES; i++) if (s->gap[i] > g[SAMPLES / 2] + 1e5) { retaken++; return i; }
   return SAMPLES;
}
static void
note(struct samples *s, int i, double launches) /* the packets of sample i have run; packet 3 ran this many launches more than packet 2 */
{
   s->taken++; if (i < 0) return;
   const volatile uint64_t *t = ts.cpu; const double u = r.ns_per_tick;
   s->v[i] = ((double)(t[7] - t[5]) - (double)(t[5] - t[3])) * u / launches; s->clock[i] = (double)(t[9] - t[7]) * u / REF_OPS;
   s->gap[i] = fmax((double)(int64_t)(t[4] - t[3]), (double)(int64_t)(t[6] - t[5])) * u;
}
static struct cost
quartiles(struct samples *s)
{
   qsort(s->v, SAMPLES, sizeof(double), cmp); qsort(s->clock, SAMPLES, sizeof(double), cmp); ref_ns = s->clock[SAMPLES / 2];
   return (struct cost){s->v[SAMPLES / 4], s->v[SAMPLES / 2], s->v[SAMPLES - 1 - SAMPLES / 4]};
}
static double spread(struct cost c) { return c.q1 > 0 ? c.q3 / c.q1 : 99; }
static struct cost
cost(const struct work *w, uint32_t lo, uint32_t hi, uint32_t barrier)
{
   struct samples s = {0};
   for (int i; (i = which(&s)) < SAMPLES;) { packet(0, &warm_work, 1, 0); packet(1, &mark_work, 1, 0); packet(2, w, lo, barrier); packet(3, w, hi, barrier); packet(4, &ref_work, 1, 0); go(); note(&s, i, hi - lo); }
   return quartiles(&s);
}
static uint32_t fit_reps(const struct work *w, uint32_t barrier) /* about 1 ms, at least 2 */
{ const struct cost c = cost(w, 1, 3, barrier); const double n = 1e6 / fmax(c.med, 100); return n < 2 ? 2 : n > 400 ? 400 : (uint32_t)n; }
#define ROW(fmt, ...) do { printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"ref_ns\":%.3f," fmt, kernel, r.info.gpu_generation, r.info.gpu_variant, ref_ns, __VA_ARGS__); end_row(); } while (0)
static void end_row(void) { if (retaken) printf(",\"retaken\":%u", retaken); retaken = 0; puts("}"); fflush(stdout); }

static uint32_t step(uint32_t x) { return x * 1664525u + 1013904223u; }

/* Every probe must compute what the CPU computes before any of them is timed. */
static uint32_t mix(uint32_t t) { uint32_t x = (t + 1) * 2654435761u; x ^= x >> 15; x *= 2246822519u; return x ^ x >> 13; }
static void
verify(void)
{
   const uint32_t n = 4096, mask = (1u << 20) - 1; uint32_t *o = out.cpu, *tb = table.cpu, bad;
   for (uint32_t i = 0; i <= mask; i++) tb[i] = mix(i) & mask;
#define SHOW(name) ROW("\"test\":\"verify\",\"probe\":\"%s\",\"threads\":%u,\"wrong\":%u", name, n, bad); if (bad) exit(1)
#define EACH(expr) bad = 0; for (uint32_t t = 0; t < n; t++) bad += o[t] != (uint32_t)(expr)
   struct work w; const uint32_t rounds = 3;
   memset(o, 0, out.size); w = WORK1("count", n, 64, out.va); run_once(&w); EACH(1); bad += o[n] != 0; SHOW("count");
   static const char *const dep[] = {"alu_dep", "alu_dep_cached"};
   for (int k = 0; k < 2; k++) { w = WORK1(dep[k], n, 64, out.va, rounds); run_once(&w); bad = 0; for (uint32_t t = 0; t < n; t++) { uint32_t x = t; for (uint32_t i = 0; i < rounds * unroll(dep[k]); i++) x = step(x); bad += x != o[t]; } SHOW(dep[k]); }
   w = WORK1("alu_par", n, 64, out.va, rounds); run_once(&w); bad = 0;
   for (uint32_t t = 0; t < n; t++) { uint32_t x = 0; for (uint32_t c = 0; c < unroll("alu_par"); c++) { uint32_t v = t + c; for (uint32_t i = 0; i < rounds; i++) v = step(v); x ^= v; } bad += x != o[t]; } SHOW("alu_par");
   w = WORK1("chase", n, 64, table.va, out.va, rounds, 7 | 9ull << 32); run_once(&w); bad = 0;
   for (uint32_t t = 0; t < n; t++) { uint32_t x = t * 7 + 9; for (uint32_t i = 0; i < rounds * unroll("chase"); i++) x = tb[x]; bad += x != o[t]; } SHOW("chase");
   w = WORK1("rand", n, 64, table.va, out.va, rounds, mask); run_once(&w); bad = 0;
   for (uint32_t t = 0; t < n; t++) { uint32_t x = mix(t), s = 0; for (uint32_t i = 0; i < rounds * unroll("rand"); i++) { x = step(x); s += tb[(x ^ x >> 16) & mask]; } bad += s != o[t]; } SHOW("rand");
   const uint32_t len = rounds * unroll("stream_read"); w = WORK1("stream_read", n, 64, table.va, out.va, rounds, len); run_once(&w); bad = 0;
   for (uint32_t t = 0; t < n; t++) for (uint32_t c = 0; c < 4; c++) { uint32_t x = 0; for (uint32_t i = 0; i < len; i++) x ^= tb[(t * len + i) * 4 + c]; bad += x != o[t * 4 + c]; }
   SHOW("stream_read");
   w = WORK1("stream_copy", n, 64, table.va, out.va, rounds, len); run_once(&w); bad = memcmp(o, tb, n * len * 16ull) != 0; SHOW("stream_copy");
   static const uint32_t regs[] = {4, 8, 16, 32, 48, 64, 92, 120};
   for (uint32_t k = 0; k < N(regs); k++) {
      char name[16]; snprintf(name, 16, "regs_%u", regs[k]); if (!asm_shader(&r, name)) continue;
      w = WORK1(name, n, 64, out.va, rounds); run_once(&w); bad = 0;
      for (uint32_t t = 0; t < n; t++) { uint32_t x[128]; for (uint32_t i = 0; i < regs[k]; i++) x[i] = t + i; for (uint32_t j = 0; j < rounds; j++) for (uint32_t i = 0; i < regs[k]; i++) x[i] += x[(i + regs[k] - 1) % regs[k]] * 1664525u; bad += x[regs[k] - 1] != o[t]; }
      SHOW(name);
      snprintf(name, 16, "occ_%u", regs[k]); w = WORK1(name, n, 64, table.va, out.va, rounds, 7); run_once(&w); bad = 0;
      for (uint32_t t = 0; t < n; t++) { uint32_t x = t * 7; for (uint32_t i = 0; i < rounds * unroll("occ_4"); i++) x = tb[x]; for (uint32_t i = 0; i < regs[k]; i++) x += t + i; bad += x != o[t]; }
      SHOW(name);
   }
}

/* What does one more dependent launch cost, by barrier? */
static void
round_cost(void)
{
   const struct { const char *n; uint32_t w; } b[] = {{"nothing", 0}, {"weak", bw.weak}, {"strong", bw.strong}, {"strong+memory", bw.strong_memory}, {"0x160", 3u << 29 | 0x160}};
   for (uint32_t k = 0; k < (r.agx3 ? 4 : N(b)); k++) for (uint32_t th = 1; th <= 65536; th = th == 1 ? 64 : th * 32) {
      struct work w = work("empty", th, 1, 1, th < 64 ? th : 64, 1, NULL, 0); const struct cost c = cost(&w, 40, 400, b[k].w);
      ROW("\"test\":\"round\",\"barrier\":\"%s\",\"word\":\"0x%08x\",\"threads\":%u,\"ns_med\":%.1f,\"ns_q1\":%.1f,\"ns_q3\":%.1f", b[k].n, b[k].w, th, c.med, c.q1, c.q3);
   }
}

/* How fast do empty workgroups start, by grid shape, workgroup size, launch field and source of the counts? */
static void
launch_rate(void)
{
   struct raw_mem arg = raw_alloc(&r, RAW_PAGE, RAW_DATA);
   static const uint32_t grid[][2] = {{65536, 1}, {256, 256}}, local[][2] = {{1, 1}, {32, 1}, {64, 1}, {8, 8}, {256, 1}, {1024, 1}};
   for (uint32_t g = 0; g < N(grid); g++) for (uint32_t l = 0; l < N(local); l++) for (uint32_t sk = 0; sk < (r.agx3 ? 8 : 1); sk++) for (int ind = 0; ind <= r.indirect; ind++) {
      if ((sk != 0 && sk != 4) && (l != 2 && l != 3)) continue;
      const uint32_t gx = grid[g][0], gy = grid[g][1]; double v[2]; struct cost c[2];
      for (int half = 0; half < 2; half++) { /* 65536 and 32768 groups, so the round itself cancels */
         const uint32_t x = gx >> half; struct work w = work("empty", x * local[l][0], gy * local[l][1], 1, local[l][0], local[l][1], NULL, 0);
         w.l.subkernel_x = sk; if (ind) { ((uint32_t *)arg.cpu)[half * 4] = x; ((uint32_t *)arg.cpu)[half * 4 + 1] = gy; ((uint32_t *)arg.cpu)[half * 4 + 2] = 1; w.l.indirect_va = arg.va + half * 16; }
         const uint32_t n = fit_reps(&w, bw.strong); c[half] = cost(&w, 1, 1 + n, bw.strong); v[half] = c[half].med;
      }
      ROW("\"test\":\"launch\",\"groups\":\"%ux%u\",\"local\":\"%ux%u\",\"subkernel_x\":%u,\"indirect\":%s,\"us_med\":%.2f,\"spread\":%.2f,\"groups_per_ns\":%.3f", gx, gy, local[l][0], local[l][1], sk, ind ? "true" : "false", v[0] / 1000, spread(c[0]), 32768 / (v[0] - v[1]));
   }
}

/* Instruction latency (one thread) and rate (all cores full), and what register use costs. */
static void
alu(void)
{
   const uint32_t full = r.info.num_cores_total * 65536; static const char *const names[] = {"alu_dep", "alu_dep_cached", "alu_par", "falu_dep", "falu_dep_cached", "falu_par", "regs_4", "regs_8", "regs_16", "regs_32", "regs_48", "regs_64", "regs_92", "regs_120"};
   for (uint32_t k = 0; k < N(names); k++) { if (!asm_shader(&r, names[k])) continue;
      for (int many = 0; many < 2; many++) {
         const uint32_t th = many ? full : 1, per = unroll(names[k]), a = many ? 512 / per + 1 : (1 << 18) / per; double lo, hi; struct cost c;
         struct work w = WORK1(names[k], th, many ? 64 : 1, out.va, a); c = cost(&w, 1, 3, bw.strong); lo = c.med;
         w = WORK1(names[k], th, many ? 64 : 1, out.va, a * 3); c = cost(&w, 1, 3, bw.strong); hi = c.med; const double ops = 2.0 * a * per;
         if (many) ROW("\"test\":\"alu_rate\",\"probe\":\"%s\",\"threads\":%u,\"ops_per_ns\":%.1f,\"spread\":%.2f", names[k], th, ops * th / (hi - lo), spread(c));
         else ROW("\"test\":\"alu_latency\",\"probe\":\"%s\",\"ns_per_op\":%.3f,\"spread\":%.2f", names[k], (hi - lo) / ops, spread(c));
      }
   }
}

static uint64_t rng = 88172645463325252ull;
static uint32_t rnd(uint32_t n) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)((rng >> 16) % n); }
/* One cycle through every line of the first `lines` lines; an entry holds the word index of the next. */
static void
make_cycle(uint32_t *tb, uint32_t lines, uint32_t line)
{
   uint32_t *perm = malloc(lines * 4ull); for (uint32_t i = 0; i < lines; i++) perm[i] = i;
   for (uint32_t i = lines - 1; i > 0; i--) { const uint32_t j = rnd(i), t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
   for (uint32_t i = 0; i < lines; i++) tb[(uint64_t)i * line] = perm[i] * line;
   free(perm);
}
static double /* ns per extra round of w's loop, where uniform 2 is the round count */
per_round(const char *name, uint32_t th, uint32_t local, uint64_t src, uint32_t rounds, uint64_t last, double *sp)
{
   struct work w = WORK1(name, th, local, src, out.va, rounds, last); const struct cost lo = cost(&w, 1, 3, bw.strong);
   w = WORK1(name, th, local, src, out.va, rounds * 3, last); const struct cost hi = cost(&w, 1, 3, bw.strong);
   *sp = spread(hi); return (hi.med - lo.med) / (2.0 * rounds);
}
/* Dependent loads by one thread. Every run starts at another place on the cycle, so nothing it needs is
 * in a cache because an earlier run fetched it, only because it fits. */
static struct cost
latency(uint64_t src, uint32_t lines, uint32_t line, uint32_t rounds)
{
   struct samples s = {0};
   for (int i; (i = which(&s)) < SAMPLES;) {
      struct work w[2]; for (int k = 0; k < 2; k++) w[k] = WORK1("chase", 1, 1, src, out.va, k ? rounds * 3 : rounds, (uint64_t)(rnd(lines) * line) << 32);
      packet(0, &warm_work, 1, 0); packet(1, &mark_work, 1, 0); packet(2, &w[0], 1, 0); packet(3, &w[1], 1, 0); packet(4, &ref_work, 1, 0); go(); note(&s, i, 2 * rounds * unroll("chase"));
   }
   return quartiles(&s);
}
/* Latency and random rate by how much memory is touched, and bandwidth, for each way to map a buffer. The CPU
 * writes the table just before, so its caches still hold it when the buffer is CPU-cached. See
 * owner() for why that matters. */
/* only: the first mapping, which is the one the models use, or all. */
static void
memory(bool only)
{
   static const struct { const char *n; uint32_t prot, gem; } map[] = {{"cpu-uncached", 0, 0}, {"cpu-uncached gpu-cached", DRM_AURORA_VM_PROT_CACHED, 0}, {"cpu-cached", 0, DRM_AURORA_GEM_WRITEBACK}, {"cpu-cached gpu-cached", DRM_AURORA_VM_PROT_CACHED, DRM_AURORA_GEM_WRITEBACK}};
   const uint32_t cores = r.info.num_cores_total, line = 32; double sp;
   for (uint32_t m = 0; m < (only ? 1 : N(map)); m++) {
      if (r.uncached_only && map[m].prot) continue;
      const uint64_t size = 256ull << 20; struct raw_mem t = raw_alloc_mapped(&r, size, map[m].prot, map[m].gem), d = raw_alloc_mapped(&r, size, map[m].prot, map[m].gem);
      for (uint64_t kib = 4; kib <= size / 1024; kib *= kib >= 1024 && kib < 8192 ? 2 : kib < 1024 ? 2 : 4) {
         make_cycle(t.cpu, kib * 8, line);
         const struct cost l = latency(t.va, kib * 8, line, 2048); ROW("\"test\":\"latency\",\"mapping\":\"%s\",\"kib\":%llu,\"ns\":%.1f,\"spread\":%.2f", map[m].n, (unsigned long long)kib, l.med, spread(l));
         const uint32_t th = cores * 16384; const double v = th * unroll("rand") / per_round("rand", th, 64, t.va, 16, kib * 256 - 1, &sp);
         ROW("\"test\":\"random\",\"mapping\":\"%s\",\"kib\":%llu,\"loads_per_ns\":%.2f,\"spread\":%.2f", map[m].n, (unsigned long long)kib, v, sp);
      }
      static const char *const s[] = {"stream_read", "stream_copy"};
      for (int k = 0; k < 2; k++) for (uint32_t v = 16; v <= 256; v *= 16) { /* consecutive vec4s per thread */
         struct work w = WORK1(s[k], size / 16 / v, 64, t.va, k ? d.va : out.va, v / unroll(s[k]), v); const struct cost c = cost(&w, 1, 3, bw.strong);
         ROW("\"test\":\"%s\",\"mapping\":\"%s\",\"kib\":%llu,\"vec4_per_thread\":%u,\"gb_per_s\":%.1f,\"spread\":%.2f", s[k], map[m].n, (unsigned long long)size / 1024, v, size / c.med, spread(c));
      }
      raw_free(&r, &t); raw_free(&r, &d);
   }
}
/* Is a CPU-cached buffer slow for the GPU, or only one whose lines the CPU still holds? The same table, brought into
 * place in different ways. only: the first way, which is the one the models use, or all. */
static void
owner(bool only)
{
   static const char *const how[] = {"CPU wrote it", "CPU wrote it, then set other memory", "CPU wrote it, then read other memory", "GPU wrote it", "CPU wrote it, then GPU wrote it"};
   const uint64_t size = 256ull << 20; struct raw_mem src = raw_alloc_mapped(&r, 32ull << 20, 0, 0), t[N(how)], other = {0}; const uint32_t ways = only ? 1 : N(how); double sp;
   for (uint32_t h = 0; h < ways; h++) t[h] = raw_alloc_mapped(&r, 32ull << 20, 0, DRM_AURORA_GEM_WRITEBACK);
   if (!only) { other = raw_alloc_mapped(&r, size, 0, DRM_AURORA_GEM_WRITEBACK); memset(other.cpu, 1, size); }
   for (uint32_t kib = 512; kib <= 32768; kib *= 2) for (uint32_t h = 0; h < ways; h++) {
      if (h != 3) make_cycle(t[h].cpu, kib * 8, 32);
      if (h == 1) memset(other.cpu, 0, size / 2);
      if (h == 2) { uint64_t x = 0; for (uint64_t i = 0; i < size / 8; i += 8) x += ((volatile uint64_t *)other.cpu)[i]; if (x == 1) printf("\n"); }
      if (h >= 3) { make_cycle(src.cpu, kib * 8, 32); struct work w = WORK1("stream_copy", kib * 4, 64, src.va, t[h].va, 16 / unroll("stream_copy"), 16); run_once(&w); }
      const uint32_t th = r.info.num_cores_total * 16384; const double v = th * unroll("rand") / per_round("rand", th, 64, t[h].va, 16 /* fewer rounds are quicker but doubled some rates on an M1 */, kib * 256 - 1, &sp); const struct cost l = latency(t[h].va, kib * 8, 32, 2048);
      ROW("\"test\":\"owner\",\"how\":\"%s\",\"kib\":%u,\"loads_per_ns\":%.2f,\"spread\":%.2f,\"latency_ns\":%.1f", how[h], kib, v, sp, l.med);
   }
}
/* Threads in flight by register use. The 256 threads of a workgroup follow one chain through memory, so
 * waiting costs almost no bandwidth: a step takes one latency until a core is full of threads, and two when
 * they need two turns. Threads per core at the first rise = what fits. */
static void
occupancy(void)
{
   enum { BLOCK = 256 }; static const uint32_t regs[] = {4, 8, 16, 32, 48, 64, 92, 120}; const uint32_t cores = r.info.num_cores_total, blocks = table.size / 4 / BLOCK; uint32_t *tb = table.cpu;
   make_cycle(tb, blocks, BLOCK); for (uint32_t b = 0; b < blocks; b++) for (uint32_t i = 1; i < BLOCK; i++) tb[(uint64_t)b * BLOCK + i] = tb[(uint64_t)b * BLOCK];
   static const uint32_t local[] = {256, 64, 1024};
   for (uint32_t g = 0; g < N(local); g++) for (uint32_t k = 0; k < N(regs); k++) { char name[16]; double sp; if (g && regs[k] != 16) continue; snprintf(name, 16, "occ_%u", regs[k]); if (!asm_shader(&r, name)) continue;
      double first = 0;
      for (uint32_t per_core = local[g] > 256 ? local[g] : 256; per_core <= 8192; per_core += local[g] > 256 || per_core >= 4096 ? 1024 : per_core < 1024 ? 256 : 512) {
         const double t = per_round(name, cores * per_core, local[g], table.va, 64, 1, &sp) / unroll(name); if (!first) first = t;
         ROW("\"test\":\"occupancy\",\"local\":%u,\"registers\":%u,\"threads_per_core\":%u,\"ns_per_step\":%.1f,\"turns\":%.2f,\"spread\":%.2f", local[g], regs[k] + 4, per_core, t, t / first, sp);
      }
   }
}

/* Which core runs each workgroup? For every launch field: how long a run of neighbours along X stays on one
 * core, how often the workgroup below is on the same core, and how evenly the work is spread. The probe spins
 * so that cores fill up. On M3 and later also how many SIMD group slots a core uses. */
static void
placement(void)
{
   static const uint32_t grid[][2] = {{4096, 1}, {64, 64}}, local[][2] = {{64, 1}, {8, 8}, {256, 1}}; uint32_t *o = out.cpu;
   for (uint32_t g = 0; g < N(grid); g++) for (uint32_t l = 0; l < N(local); l++) for (uint32_t sk = 0; sk < (r.agx3 ? 8 : 1); sk++) {
      const uint32_t gx = grid[g][0], gy = grid[g][1], lx = local[l][0], ly = local[l][1], width = gx * lx; double run = 0, below = 0, busiest = 0; uint32_t cores = 0, split = 0; enum { TIMES = 9 };
      for (uint32_t t = 0; t < TIMES; t++) {
         struct work w = work("where", width, gy * ly, 1, lx, ly, (uint64_t[]){out.va, 64, width}, 3); w.l.subkernel_x = sk; run_once(&w);
         uint32_t runs = 0, same = 0, count[1024] = {0}, most = 0; cores = 0;
#define CORE(x, y) o[(uint64_t)(y) * ly * width + (x) * lx]
         for (uint32_t y = 0; y < gy; y++) for (uint32_t x = 0; x < gx; x++) {
            const uint32_t c = CORE(x, y); if (c >= N(count)) DIE("core %u", c);
            split += o[((uint64_t)y * ly + ly - 1) * width + x * lx + lx - 1] != c; runs += !x || CORE(x - 1, y) != c; same += y && CORE(x, y - 1) == c; cores += !count[c]++;
         }
         for (uint32_t c = 0; c < N(count); c++) if (count[c] > most) most = count[c];
         run += (double)gx * gy / runs / TIMES; below += gy > 1 ? (double)same / (gx * (gy - 1)) / TIMES : 0; busiest += (double)most * cores / (gx * gy) / TIMES;
      }
      ROW("\"test\":\"placement\",\"groups\":\"%ux%u\",\"local\":\"%ux%u\",\"subkernel_x\":%u,\"cores\":%u,\"run_x\":%.2f,\"same_core_below\":%.3f,\"busiest_core_share\":%.2f,\"split_groups\":%u", gx, gy, lx, ly, sk, cores, run, below, busiest, split);
   }
   static const uint32_t regs[] = {9, 32, 48, 64, 92, 120}; for (uint32_t k = 0; k < N(regs); k++) {
   char name[16]; snprintf(name, 16, k ? "slot_%u" : "slot", regs[k]); if (!asm_shader(&r, name)) continue;
   const uint32_t th = r.info.num_cores_total * 16384; struct work w = work(name, th, 1, 1, 64, 1, (uint64_t[]){out.va, 256, th}, 3); run_once(&w);
   static uint32_t seen[1 << 16]; memset(seen, 0, sizeof(seen)); uint32_t slots = 0, top = 0, mixed = 0; for (uint32_t t = 0; t < th; t++) { const uint32_t s = o[t]; slots += !seen[s & 0xffff]++; if (s > top) top = s; mixed += s != o[t & ~31u]; }
   ROW("\"test\":\"slots\",\"registers\":%u,\"slots\":%u,\"highest\":%u,\"threads_not_in_a_group_of_32\":%u", regs[k], slots, top, mixed);
   }
}

/* Workloads the cost model has never seen, in two sets. Its prediction must be made before a set is run. */
static void
mixed_row(int set, const char *name, const struct work *w, uint32_t rounds, uint32_t kib)
{
   const uint32_t n = fit_reps(w, bw.strong); const struct cost c = cost(w, 1, 1 + n, bw.strong);
   ROW("\"test\":\"mixed%d\",\"probe\":\"%s\",\"threads\":[%u,%u],\"local\":[%u,%u],\"subkernel_x\":%u,\"rounds\":%u,\"kib\":%u,\"us_med\":%.3f,\"spread\":%.2f", set, name, w->l.threads[0], w->l.threads[1], w->l.local[0], w->l.local[1], w->l.subkernel_x, rounds, kib, c.med / 1000, spread(c));
}
static void
mixed(int set)
{
   const uint32_t cores = r.info.num_cores_total; struct work w;
   static const char *const mix[] = {"rand", "mix_16", "mix_128"}; static const uint32_t kibs[][4] = {{48, 700, 3072, 24576}, {24, 256, 8192, 65536}}, per_cores[][3] = {{640, 2560, 12288}, {960, 4800, 19200}}; const uint32_t *kib = kibs[set - 1], *per_core = per_cores[set - 1];
   const uint32_t local = set == 1 ? 128 : 48, rounds = set == 1 ? 6 : 11;
   for (uint32_t i = 0; i < N(mix); i++) for (uint32_t k = 0; k < 4; k++) for (uint32_t p = 0; p < 3; p++) {
      uint32_t entries = 1; while (entries * 2 <= kib[k] * 256) entries *= 2; /* the mask must be a power of two */
      w = WORK1(mix[i], cores * per_core[p], local, table.va, out.va, rounds, entries - 1); mixed_row(set, mix[i], &w, rounds, entries / 256);
   }
   static const uint32_t shapes[][5][4] = {{{100, 100, 4, 4}, {3000, 1, 512, 1}, {20000, 1, 16, 1}, {5000, 2, 128, 1}, {40, 25, 32, 8}}, {{70, 300, 8, 4}, {1200, 1, 768, 1}, {9000, 3, 40, 1}, {150, 150, 10, 10}, {256, 9, 16, 16}}}; const uint32_t (*shape)[4] = shapes[set - 1];
   for (uint32_t i = 0; i < 5; i++) { w = work("empty", shape[i][0] * shape[i][2], shape[i][1] * shape[i][3], 1, shape[i][2], shape[i][3], NULL, 0); mixed_row(set, "empty", &w, 0, 0); }
   if (set == 2) {
      w = WORK1("alu_dep", cores * 1500, 60, out.va, 12); mixed_row(set, "alu_dep", &w, 12, 0);
      w = WORK1("falu_dep", cores * 6000, 24, out.va, 9); mixed_row(set, "falu_dep", &w, 9, 0);
      w = WORK1("falu_dep", cores * 128, 64, out.va, 100); mixed_row(set, "falu_dep", &w, 100, 0);
      w = WORK1("stream_copy", 256 * 1024, 64, table.va, out.va, 16 / unroll("stream_copy"), 16); mixed_row(set, "stream_copy", &w, 16, 64 * 1024);
      return;
   }
   w = WORK1("alu_dep", cores * 3000, 100, out.va, 5); mixed_row(set, "alu_dep", &w, 5, 0);
   w = WORK1("falu_dep", cores * 700, 50, out.va, 40); mixed_row(set, "falu_dep", &w, 40, 0);
   w = WORK1("alu_par", cores * 9000, 64, out.va, 3); mixed_row(set, "alu_par", &w, 3, 0);
   w = WORK1("stream_copy", 96 * 1024, 64, table.va, out.va, 32 / unroll("stream_copy"), 32); mixed_row(set, "stream_copy", &w, 32, 48 * 1024);
   w = WORK1("stream_read", 5000, 64, table.va, out.va, 64 / unroll("stream_read"), 64); mixed_row(set, "stream_read", &w, 64, 5000);
}

/* How do a few threads turn into a full core? The same program with more and more threads per core. */
static struct cost once(const struct work *w) { const uint32_t n = fit_reps(w, bw.strong); return cost(w, 1, 1 + n, bw.strong); }
static void
crowd(void)
{
   static const uint32_t per_core[] = {32, 64, 128, 256, 512, 1024, 2048, 3072, 4096, 6144, 12288}; const uint32_t cores = r.info.num_cores_total;
   static const struct { const char *n; uint32_t rounds, kib; } p[] = {{"falu_dep", 32, 0}, {"alu_dep", 32, 0}, {"rand", 32, 16}, {"rand", 32, 1024}, {"rand", 32, 65536}};
   for (uint32_t k = 0; k < N(p); k++) for (uint32_t i = 0; i < N(per_core); i++) {
      const uint32_t th = cores * per_core[i]; struct work w = p[k].kib ? WORK1(p[k].n, th, 32, table.va, out.va, p[k].rounds, p[k].kib * 256 - 1) : WORK1(p[k].n, th, 32, out.va, p[k].rounds); const struct cost c = once(&w);
      ROW("\"test\":\"crowd\",\"probe\":\"%s\",\"kib\":%u,\"rounds\":%u,\"threads_per_core\":%u,\"us_med\":%.3f,\"spread\":%.2f", p[k].n, p[k].kib, p[k].rounds, per_core[i], c.med / 1000, spread(c));
   }
}
/* What does an incomplete SIMD group cost? The same number of workgroups, with more and more threads in each. */
static void
lanes(void)
{
   static const uint32_t local[] = {1, 4, 8, 12, 16, 17, 20, 24, 31, 32, 33, 40, 48, 49, 56, 64, 80, 96, 128}; const uint32_t groups = r.info.num_cores_total * 512;
   for (int k = 0; k < 3; k++) for (uint32_t i = 0; i < N(local); i++) {
      const uint32_t l = local[i]; struct work w = k == 0 ? WORK1("falu_dep", groups * l, l, out.va, 16) : k == 1 ? WORK1("alu_dep", groups * l, l, out.va, 16) : WORK1("rand", groups * l, l, table.va, out.va, 16, 16 * 256 - 1);
      const struct cost c = once(&w); ROW("\"test\":\"lanes\",\"probe\":\"%s\",\"groups\":%u,\"local\":%u,\"us_med\":%.3f,\"spread\":%.2f", k == 0 ? "falu_dep" : k == 1 ? "alu_dep" : "rand", groups, l, c.med / 1000, spread(c));
   }
   static const uint32_t rows[] = {1, 2, 3, 4, 16}; /* and starting them, in few and many rows */
   for (uint32_t i = 0; i < N(local); i++) for (uint32_t y = 0; y < N(rows); y++) for (uint32_t sk = 0; sk <= (r.agx3 ? 4 : 0); sk += 4) {
      const uint32_t x = 24576 / rows[y]; struct work w = work("empty", x * local[i], rows[y], 1, local[i], 1, NULL, 0); w.l.subkernel_x = sk; const struct cost c = once(&w);
      ROW("\"test\":\"start\",\"groups\":[%u,%u],\"local\":%u,\"subkernel_x\":%u,\"us_med\":%.3f,\"spread\":%.2f", x, rows[y], local[i], sk, c.med / 1000, spread(c));
   }
}
/* Streaming by how much memory one launch covers; launches repeat, so what fits in a cache is found there. */
static void
footprint(void)
{
   for (int k = 0; k < 2; k++) for (uint32_t mib = 1; mib <= (k ? 64 : 256); mib *= 2) for (uint32_t v = 16; v <= 64; v *= 4) {
      const char *n = k ? "stream_copy" : "stream_read"; struct work w = WORK1(n, (mib << 16) / v, 64, table.va, out.va, v / unroll(n), v); const struct cost c = once(&w);
      ROW("\"test\":\"footprint\",\"probe\":\"%s\",\"mib\":%u,\"vec4_per_thread\":%u,\"gb_per_s\":%.1f,\"us_med\":%.3f,\"spread\":%.2f", n, mib, v, (mib << 20) / c.med, c.med / 1000, spread(c));
   }
}
/* How many launches run at once? Each is one long thread, so none of them fills anything. */
static void
flight(void)
{
   const struct { const char *n; uint32_t w; } b[] = {{"nothing", 0}, {"weak", bw.weak}, {"strong", bw.strong}}; struct work w[256];
   for (uint32_t k = 0; k < N(b); k++) {
      double before = 0, low = 0, high = 0; uint32_t from = 0, to = 0; /* the largest jump between two neighbours */
      for (uint32_t n = 1; n <= 256; n += n < 32 ? n : k ? n : 16) {
         w[0] = WORK1("alu_dep", 1, 1, out.va, 512); for (uint32_t i = 0; i < n; i++) { w[i] = w[0]; w[i].then = b[k].w; w[i].next = i + 1 < n ? &w[i + 1] : NULL; }
         const struct cost c = cost(w, 1, 3, bw.strong); ROW("\"test\":\"flight\",\"between\":\"%s\",\"launches\":%u,\"us_med\":%.3f,\"spread\":%.2f", b[k].n, n, c.med / 1000, spread(c));
         if (n > 32 && c.med * low > high * before) { low = before; high = c.med; from = n - 16; to = n; }
         before = c.med; if (!low) low = high = 1;
      }
      if (!k && high > 1.25 * low) while (to - from > 1) { /* the number of launches at which it happens */
         const uint32_t n = (from + to) / 2; for (uint32_t i = 0; i < n; i++) { w[i] = w[0]; w[i].next = i + 1 < n ? &w[i + 1] : NULL; }
         const struct cost c = cost(w, 1, 3, bw.strong); ROW("\"test\":\"flight\",\"between\":\"%s\",\"launches\":%u,\"us_med\":%.3f,\"spread\":%.2f", b[k].n, n, c.med / 1000, spread(c));
         if (c.med > sqrt(low * high)) to = n; else from = n;
      }
   }
}
/* Loads of one kind each, scaled to take about `us` alone. */
static const char *const kinds[] = {"float", "integer", "near", "far", "stream", "start", "chain"};
static struct work
kind(uint32_t k, double scale)
{
   const uint32_t full = r.info.num_cores_total * 6144, n = scale < 1 ? 1 : scale;
   switch (k) {
   case 0: return WORK1("falu_dep", full, 64, out.va, n);
   case 1: return WORK1("alu_dep", full, 64, out.va, n);
   case 2: return WORK1("rand", full, 64, table.va, out.va, n, 16 * 256 - 1);
   case 3: return WORK1("rand", full, 64, table.va, out.va, n, 65536 * 256 - 1);
   case 4: return WORK1("stream_read", (n > 256 ? 256 : n) * 4096, 64, table.va, out.va, 16 / unroll("stream_read"), 16);
   case 5: return WORK1("empty", n * 65536, 64, 0);
   default: return WORK1("alu_dep", 1, 1, out.va, n * 32);
   }
}
/* The next scale to try for a launch that took t us at scale s and should take `us`; s itself when that is close enough. A launch too
 * short to time says little, and noise can make it look long, so it grows at most 16 times and is always measured again. */
static double
rescale(double s, struct cost c, double us)
{
   const double t = c.med / 1000; if (t < us / 4) return round(s * fmin(16, fmax(2, t > 0 ? us / 2 / t : 2)));
   const double next = fmax(1, round(s * us / t)); return fabs(next - s) <= s / 20 ? s : next;
}
static double
sized(uint32_t k, double us) /* the scale at which one launch takes about that long */
{
   double s = 1; for (int i = 0; i < 16; i++) {
      const struct work w = kind(k, s); double next = rescale(s, cost(&w, 1, 4, bw.strong), us); if (k == 4) next = fmin(next, 256); /* the whole table */
      if (next == s) break; s = next;
   }
   return s;
}
/* Two different launches with nothing between them: what do they share? */
static void
pairs(void)
{
   double s[N(kinds)], t[N(kinds)]; struct work w[2];
   for (uint32_t k = 0; k < N(kinds); k++) { s[k] = sized(k, 250); w[0] = kind(k, s[k]); const struct cost c = cost(w, 1, 4, bw.strong); t[k] = c.med; ROW("\"test\":\"alone\",\"kind\":\"%s\",\"scale\":%.0f,\"us_med\":%.2f,\"spread\":%.2f", kinds[k], s[k], c.med / 1000, spread(c)); }
   for (uint32_t a = 0; a < N(kinds); a++) for (uint32_t b = 0; b < N(kinds); b++) {
      w[0] = kind(a, s[a]); w[1] = kind(b, s[b]); w[0].next = &w[1]; const struct cost c = cost(w, 1, 4, bw.strong);
      ROW("\"test\":\"pair\",\"first\":\"%s\",\"second\":\"%s\",\"alone_us\":[%.2f,%.2f],\"us_med\":%.2f,\"spread\":%.2f,\"of_sum\":%.3f,\"of_longer\":%.3f", kinds[a], kinds[b], t[a] / 1000, t[b] / 1000, c.med / 1000, spread(c), c.med / (t[a] + t[b]), c.med / fmax(t[a], t[b]));
   }
   /* Empty workgroups behind the full kinds, at two more sizes: does the start of a launch wait for a full one? */
   for (int z = 0; z < 2; z++) {
      const double us = z ? 500 : 125; w[1] = kind(5, sized(5, us)); const double empty = cost(&w[1], 1, 4, bw.strong).med; static const uint32_t full[] = {0, 1, 2, 3, 4};
      for (uint32_t i = 0; i < N(full); i++) {
         w[0] = kind(full[i], sized(full[i], us)); w[0].next = NULL; const double one = cost(w, 1, 4, bw.strong).med; w[0].next = &w[1]; const struct cost c = cost(w, 1, 4, bw.strong);
         ROW("\"test\":\"pair\",\"first\":\"%s\",\"second\":\"%s\",\"alone_us\":[%.2f,%.2f],\"us_med\":%.2f,\"spread\":%.2f,\"of_sum\":%.3f,\"of_longer\":%.3f", kinds[full[i]], kinds[5], one / 1000, empty / 1000, c.med / 1000, spread(c), c.med / (one + empty), c.med / fmax(one, empty));
      }
   }
}
/* Do packets overlap, in one queue without a wait and across queues? Both start and end times are the kernel's. */
static void
queues(void)
{
   enum { MOST = 16 }; static struct raw_queue more[MOST]; static const uint32_t what[] = {6, 0, 3}, counts[] = {1, 2, 3, 4, 5, 6, 8, 9, 12, 16};
   const uint32_t tried = r.info.num_clusters_total < 4 ? 6 : N(counts); for (uint32_t i = 0; i < counts[tried - 1]; i++) raw_queue_open(&r, &more[i]);
   for (uint32_t k = 0; k < N(what); k++) {
      const struct work w = kind(what[k], sized(what[k], 1000)); double alone = 0;
      for (int across = 0; across < 2; across++) for (uint32_t z = 0; z < tried; z++) {
         const uint32_t n = counts[z]; if (!across && (n > 8 || n & (n - 1))) continue; /* in one queue they simply add up */ if (k && n > 8) continue; /* only long threads show the limit alone */
         double total[SAMPLES], one[SAMPLES], both[SAMPLES];
         for (int i = -1; i < SAMPLES; i++) {
            on = &q; packet(0, &warm_work, 1, 0); go();
            for (uint32_t p = 0; p < n; p++) { on = across ? &more[p] : &q; prior = 0; packet(1 + p, &w, 1, 0); prior = 1; }
            if (!across) go(); else { for (uint32_t p = 0; p < n; p++) if (raw_kick(&more[p])) DIE("kick"); for (uint32_t p = 0; p < n; p++) if (raw_wait(&more[p], 10) || !raw_ok(&r)) DIE("GPU work failed"); }
            on = &q; if (i < 0) continue;
            const volatile uint64_t *t = ts.cpu; uint64_t first = ~0ull, last = 0, late = 0, early = ~0ull; double len = 0;
            for (uint32_t p = 1; p <= n; p++) { const uint64_t a = t[p * 2], b = t[p * 2 + 1]; if (a < first) first = a; if (a > late) late = a; if (b > last) last = b; if (b < early) early = b; len += (double)(b - a) / n; }
            total[i] = (double)(last - first) * r.ns_per_tick; one[i] = len * r.ns_per_tick; both[i] = ((double)early - (double)late) * r.ns_per_tick;
         }
         qsort(total, SAMPLES, 8, cmp); qsort(one, SAMPLES, 8, cmp); qsort(both, SAMPLES, 8, cmp); if (n == 1 && !across) alone = total[SAMPLES / 2];
         ROW("\"test\":\"packets\",\"kind\":\"%s\",\"queues\":%u,\"packets\":%u,\"total_us\":%.1f,\"each_us\":%.1f,\"all_running_us\":%.1f,\"of_one\":%.2f", kinds[what[k]], across ? n : 1, n, total[SAMPLES / 2] / 1000, one[SAMPLES / 2] / 1000, both[SAMPLES / 2] / 1000, total[SAMPLES / 2] / alone);
      }
   }
}

/* Two queues for the tests that need a second one: pair[0] is always kicked first. Not every second queue runs beside the first (NOTES-agx2.md), and which do
 * cannot be read from their numbers, so it is measured: of three queues the two that overlap whichever is kicked first, else those that do in one order.
 * Rows "pair_of_queues" tell the choice when a step starts and what is true of it when the step ends; every row of such a test has its own overlap too. */
static struct raw_queue *pair[2];
static double
both_running(const volatile uint64_t *v) { return ((double)(v[3] < v[5] ? v[3] : v[5]) - (double)(v[2] > v[4] ? v[2] : v[4])) * r.ns_per_tick / 1000; } /* us; below zero: the time between them */
static double
overlap(struct raw_queue *a, struct raw_queue *b, const struct work *w)
{
   enum { TIMES = 5 }; double both[TIMES]; for (int i = 0; i < TIMES; i++) {
      on = &q; packet(0, &warm_work, 1, 0); go(); prior = 0; on = a; packet(1, w, 1, 0); on = b; packet(2, w, 1, 0); prior = 1; on = &q;
      if (raw_kick(a) || raw_kick(b) || raw_wait(a, 10) || raw_wait(b, 10) || !raw_ok(&r)) DIE("GPU work failed"); both[i] = both_running(ts.cpu);
   }
   qsort(both, TIMES, 8, cmp); return both[TIMES / 2];
}
static void
pair_of_queues(const char *step, bool end)
{
   static struct raw_queue three[3]; static struct work w; static double alone; double best[2] = {0};
   if (!w.p.va) { w = kind(6, sized(6, 300)); alone = cost(&w, 1, 4, bw.strong).med / 1000; for (int i = 0; i < 3; i++) raw_queue_open(&r, &three[i]); }
   if (end) { best[0] = overlap(pair[0], pair[1], &w); best[1] = overlap(pair[1], pair[0], &w); } else {
      double us[3][3]; int first = 0, second = 1, most = 0; for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) us[a][b] = a == b ? 0 : overlap(&three[a], &three[b], &w);
      for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) { const int score = us[a][b] < alone / 2 ? 0 : us[b][a] < alone / 2 ? 1 : 2; if (score > most) most = score, first = a, second = b; }
      pair[0] = &three[first]; pair[1] = &three[second]; best[0] = us[first][second]; best[1] = us[second][first];
   }
   ROW("\"test\":\"pair_of_queues\",\"step\":\"%s\",\"when\":\"%s\",\"ids\":[%u,%u],\"alone_us\":%.1f,\"both_running_us\":%.1f,\"other_order_us\":%.1f,\"overlap\":%s", step, end ? "end" : "start", pair[0]->id, pair[1]->id, alone, best[0], best[1], best[0] < alone / 2 ? "false" : "true");
}
/* The same pairs, but in two queues. */
static void
crossed(void)
{
   struct work w[N(kinds)]; double t[N(kinds)]; pair_of_queues("crossed", false);
   for (uint32_t k = 0; k < N(kinds); k++) { w[k] = kind(k, sized(k, 600)); t[k] = cost(&w[k], 1, 3, bw.strong).med / 1000; }
   /* All pairs once, then the arithmetic ones shorter and longer. */
   for (int z = 0; z < 3; z++) for (uint32_t a = 0; a < (z ? 2 : N(kinds)); a++) for (uint32_t b = 0; b < (z ? 2 : N(kinds)); b++) {
      if (z && !a && !b) for (uint32_t k = 0; k < 2; k++) { w[k] = kind(k, sized(k, z == 1 ? 300 : 1200)); t[k] = cost(&w[k], 1, 3, bw.strong).med / 1000; }
      double total[SAMPLES], first[SAMPLES], second[SAMPLES], late[SAMPLES], both[SAMPLES];
      for (int i = -1; i < SAMPLES; i++) {
         on = &q; packet(0, &warm_work, 1, 0); go(); prior = 0; on = pair[0]; packet(1, &w[a], 1, 0); on = pair[1]; packet(2, &w[b], 1, 0); prior = 1; on = &q;
         for (int p = 0; p < 2; p++) if (raw_kick(pair[p])) DIE("kick"); for (int p = 0; p < 2; p++) if (raw_wait(pair[p], 10) || !raw_ok(&r)) DIE("GPU work failed"); if (i < 0) continue;
         const volatile uint64_t *v = ts.cpu; const double u = r.ns_per_tick / 1000; const uint64_t s0 = v[2] < v[4] ? v[2] : v[4], e = v[3] > v[5] ? v[3] : v[5];
         total[i] = (double)(e - s0) * u; first[i] = (double)(v[3] - v[2]) * u; second[i] = (double)(v[5] - v[4]) * u; late[i] = ((double)v[4] - (double)v[2]) * u; both[i] = both_running(v);
      }
      qsort(total, SAMPLES, 8, cmp); qsort(first, SAMPLES, 8, cmp); qsort(second, SAMPLES, 8, cmp); qsort(late, SAMPLES, 8, cmp); qsort(both, SAMPLES, 8, cmp); enum { M = SAMPLES / 2 };
      ROW("\"test\":\"crossed\",\"first\":\"%s\",\"second\":\"%s\",\"alone_us\":[%.1f,%.1f],\"each_us\":[%.1f,%.1f],\"second_starts_us\":%.1f,\"total_us\":%.1f,\"spread\":%.2f,\"of_sum\":%.3f,\"ids\":[%u,%u],\"both_running_us\":%.1f", kinds[a], kinds[b], t[a], t[b], first[M], second[M], late[M], total[M], total[SAMPLES - 1 - SAMPLES / 4] / total[SAMPLES / 4], total[M] / (t[a] + t[b]), pair[0]->id, pair[1]->id, both[M]);
   }
   pair_of_queues("crossed", true);
}
/* A full launch in one queue is the host. In the other a few SIMD groups per core arrive first or second as guests:
 * how much does each slow the other? Tells how a core shares its arithmetic among threads. */
static void
guests(void)
{
   pair_of_queues("guests", false); struct raw_queue *const one = pair[0], *const other = pair[1]; const uint32_t cores = r.info.num_cores_total;
   static const char *const name[] = {"falu_dep", "alu_dep"}; static const uint32_t per_core[] = {1, 2, 4, 8, 16, 32, 64};
   uint32_t rounds[N(name)][N(per_core)] = {0}; double alone[N(name)][N(per_core)];
   for (uint32_t h = 0; h < 4; h++) { struct work host = kind(h, sized(h, 1500));
      for (uint32_t g = 0; g < N(name); g++) for (uint32_t k = 0; k < N(per_core); k++) for (int guest_first = 0; guest_first < 2; guest_first++) {
         struct work guest = WORK1(name[g], cores * per_core[k] * 32, 32, out.va, 1); uint32_t n = rounds[g][k] ? rounds[g][k] : 64; double t = alone[g][k];
         for (int i = 0; i < 3 && !rounds[g][k]; i++) { guest = WORK1(name[g], cores * per_core[k] * 32, 32, out.va, n); t = cost(&guest, 1, 3, bw.strong).med / 1000; n = (uint32_t)fmax(1, n * 400 / fmax(t, 5)); }
         guest = WORK1(name[g], cores * per_core[k] * 32, 32, out.va, n); if (!rounds[g][k]) { t = alone[g][k] = cost(&guest, 1, 3, bw.strong).med / 1000; rounds[g][k] = n; } double a[SAMPLES], b[SAMPLES], both[SAMPLES];
         for (int i = -1; i < SAMPLES; i++) {
            on = &q; packet(0, &warm_work, 1, 0); go(); prior = 0; on = one; packet(1, guest_first ? &guest : &host, 1, 0); on = other; packet(2, guest_first ? &host : &guest, 1, 0); prior = 1; on = &q;
            if (raw_kick(one) || raw_kick(other) || raw_wait(one, 10) || raw_wait(other, 10) || !raw_ok(&r)) DIE("GPU work failed"); if (i < 0) continue;
            const volatile uint64_t *v = ts.cpu; const int p = guest_first ? 1 : 2, o = 3 - p; a[i] = (double)(v[p * 2 + 1] - v[p * 2]) * r.ns_per_tick / 1000; b[i] = (double)(v[o * 2 + 1] - v[o * 2]) * r.ns_per_tick / 1000; both[i] = both_running(v);
         }
         qsort(a, SAMPLES, 8, cmp); qsort(b, SAMPLES, 8, cmp); qsort(both, SAMPLES, 8, cmp);
         ROW("\"test\":\"guests\",\"host\":\"%s\",\"guest\":\"%s\",\"groups_per_core\":%u,\"rounds\":%u,\"guest_first\":%s,\"guest_alone_us\":%.1f,\"guest_us\":%.1f,\"host_us\":%.1f,\"spread\":%.2f,\"ids\":[%u,%u],\"both_running_us\":%.1f", kinds[h], name[g], per_core[k], n, guest_first ? "true" : "false", t, a[SAMPLES / 2], b[SAMPLES / 2], a[SAMPLES - 1 - SAMPLES / 4] / a[SAMPLES / 4], one->id, other->id, both[SAMPLES / 2]);
      }
   }
   pair_of_queues("guests", true);
}
/* How evenly are a few workgroups dealt to the cores, by one launch and by two with nothing between them? Prints, averaged over
 * several runs, how many cores each launch used and how many workgroups the busiest core got. */
static void
deal(void)
{
   static const uint32_t local[] = {32, 64, 128, 256}, tenths[] = {5, 10, 15, 20, 40, 80}; uint32_t *o = out.cpu; const uint32_t cores = r.info.num_cores_total; enum { TIMES = 25 };
   for (uint32_t l = 0; l < N(local); l++) for (uint32_t g = 0; g < N(tenths); g++) for (uint32_t n = 1; n <= 2; n++) {
      const uint32_t groups = cores * tenths[g] / 10, th = groups * local[l]; if (!groups) continue; double used[2] = {0}, busiest[2] = {0}, together = 0;
      for (int t = 0; t < TIMES; t++) {
         struct work w[2]; for (uint32_t k = 0; k < n; k++) w[k] = work("where", th, 1, 1, local[l], 1, (uint64_t[]){out.va + k * th * 4ull, 4000, th}, 3);
         if (n == 2) w[0].next = &w[1];
         run_once(w); uint32_t all[1024] = {0}, top = 0;
         for (uint32_t k = 0; k < n; k++) {
            uint32_t c[1024] = {0}, most = 0; for (uint32_t i = 0; i < groups; i++) { const uint32_t at = o[(uint64_t)k * th + i * local[l]]; if (at >= N(c)) DIE("core %u", at); used[k] += !c[at]++; if (c[at] > most) most = c[at]; if (++all[at] > top) top = all[at]; }
            busiest[k] += most;
         }
         together += top;
      }
      ROW("\"test\":\"deal\",\"local\":%u,\"groups_per_core\":%.1f,\"launches\":%u,\"cores_used\":[%.1f,%.1f],\"busiest\":[%.2f,%.2f],\"busiest_together\":%.2f", local[l], (double)groups / cores, n, used[0] / TIMES, used[1] / TIMES, busiest[0] / TIMES, busiest[1] / TIMES, together / TIMES);
   }
}
/* The same when the cores are already busy: a filler goes first, then a few workgroups that note their core. */
static void
pile(void)
{
   static const uint32_t local[] = {32, 64, 256}, per[] = {1, 2, 4, 8}, fill[] = {0, 1024, 2048, 3072, 4096, 6144, 12288}, flocal[] = {16, 64, 256}; uint32_t *o = out.cpu; const uint32_t cores = r.info.num_cores_total; enum { TIMES = 15 };
   for (uint32_t f = 0; f < N(fill); f++) for (uint32_t fl = 0; fl < (f ? N(flocal) : 1); fl++) for (uint32_t l = 0; l < N(local); l++) for (uint32_t g = 0; g < N(per); g++) {
      const uint32_t groups = cores * per[g], th = groups * local[l]; double used = 0, busiest = 0;
      for (int t = 0; t < TIMES; t++) {
         struct work w[2] = {WORK1("falu_dep", cores * (f ? fill[f] : 64), flocal[fl], out.va + (32ull << 20), 40), work("where", th, 1, 1, local[l], 1, (uint64_t[]){out.va, 4000, th}, 3)}; w[0].next = &w[1];
         run_once(f ? w : &w[1]); uint32_t c[1024] = {0}, most = 0; for (uint32_t i = 0; i < groups; i++) { const uint32_t at = o[(uint64_t)i * local[l]]; if (at >= N(c)) DIE("core %u", at); used += !c[at]++; if (c[at] > most) most = c[at]; } busiest += most;
      }
      ROW("\"test\":\"pile\",\"filler_threads_per_core\":%u,\"filler_local\":%u,\"local\":%u,\"groups_per_core\":%u,\"cores_used\":%.1f,\"busiest\":%.2f", fill[f], f ? flocal[fl] : 0, local[l], per[g], used / TIMES, busiest / TIMES);
   }
}
/* One core filling up: a single workgroup of 1 to 32 SIMD groups, and as many separate workgroups of one SIMD group as one launch
 * puts on each core. Shows whether the SIMD groups of a workgroup share the units of a core evenly. */
static void
core(void)
{
   static const char *const name[] = {"falu_dep", "alu_dep", "alu_par", "rand"}; static const uint32_t simd[] = {1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32};
   for (uint32_t k = 0; k < N(name); k++) for (uint32_t i = 0; i < N(simd); i++) for (int split = 0; split < 2; split++) {
      const uint32_t rounds = k == 3 ? 600 : 1000, th = simd[i] * 32 * (split ? r.info.num_cores_total : 1), l = split ? 32 : simd[i] * 32; const double ops = (double)rounds * (k == 2 ? 32 : unroll(name[k]));
      struct work w = k == 3 ? WORK1(name[k], th, l, table.va, out.va, rounds, 16 * 256 - 1) : WORK1(name[k], th, l, out.va, rounds); const struct cost c = once(&w);
      ROW("\"test\":\"core\",\"probe\":\"%s\",\"simd_groups\":%u,\"as\":\"%s\",\"ns_per_op\":%.3f,\"simd_ops_per_ns\":%.3f,\"spread\":%.2f", name[k], simd[i], split ? "one per workgroup, all cores" : "one workgroup", c.med / ops, simd[i] * ops / c.med, spread(c));
   }
}
/* Random loads by the range they are spread over, and by how much of it is touched at all (repeats of the same launch touch the
 * same lines). A range that is slow although little of it is touched is slow because of address translation. */
static void
reach(void)
{
   for (uint32_t kib = 1024; kib <= 262144; kib *= 2) for (uint32_t touched = 2048; touched <= 131072; touched *= 8) {
      const uint32_t rounds = 4, th = touched * 8 / (rounds * unroll("rand")) / 64 * 64; struct work w = WORK1("rand", th, 64, table.va, out.va, rounds, kib * 256ull - 1);
      const struct cost c = once(&w); ROW("\"test\":\"reach\",\"range_kib\":%u,\"touched_kib\":%u,\"threads\":%u,\"loads_per_ns\":%.3f,\"us_med\":%.2f,\"spread\":%.2f", kib, touched, th, (double)th * rounds * unroll("rand") / c.med, c.med / 1000, spread(c));
   }
}
/* A launch as text: probe,threads x,y,workgroup x,y,rounds,KiB,launch field. */
struct text_launch { char name[32]; uint32_t x, y, lx, ly, rounds, kib, field; };
static bool is_stream(const struct text_launch *t) { return !strncmp(t->name, "stream", 6); }
/* peak<form> is that entry of asm/peaks.h, in the same order on every instruction set. A round is `unroll` instructions; peaks.c has the constants. */
static struct work
peak_work(const struct text_launch *t)
{
   static uint8_t code[1 << 16]; char *end; const unsigned long form = strtoul(t->name + 4, &end, 10); const struct peak *p = (!r.agx3 ? agx2_peaks : r.info.hal_generation < 300 ? agx3b_peaks : r.info.hal_generation < 400 ? agx3c_peaks : agx3d_peaks) + form;
   if (end == t->name + 4 || *end || form >= (!r.agx3 ? N(agx2_peaks) : r.info.hal_generation < 300 ? N(agx3b_peaks) : r.info.hal_generation < 400 ? N(agx3c_peaks) : N(agx3d_peaks)) || !t->x || !t->y || !t->lx || !t->ly || !t->rounds || (uint64_t)t->x * t->y * 4 > out.size)
      DIE("bad launch %s,%u,%u,%u,%u,%u,%u,%u", t->name, t->x, t->y, t->lx, t->ly, t->rounds, t->kib, t->field);
   const uint32_t n = strlen(p->hex) / 2; if (n > sizeof(code)) DIE("long shader"); for (uint32_t i = 0; i < n; i++) { const char b[3] = {p->hex[2 * i], p->hex[2 * i + 1], 0}; code[i] = strtoul(b, NULL, 16); }
   const uint64_t u[] = {out.va, t->rounds, p->op < 4 ? 0x3fc00000bf780000 : 1664525ull | 1013904223ull << 32, p->op < 4 ? 0xbbc0ull | 0x3e00ull << 32 : 0x65edull | 0xf35full << 32};
   struct work w = {enc_program(&r, &(struct shader){code, n, p->regs_16, 0}, u, 4), launch_defaults(&r, (uint32_t[]){t->x, t->y, 1}, (uint32_t[]){t->lx, t->ly, 1})}; w.l.subkernel_x = t->field; return w;
}
static struct work
text_work(const struct text_launch *t)
{
   if (!strncmp(t->name, "peak", 4)) return peak_work(t);
   const bool stream = is_stream(t), load = !strcmp(t->name, "rand") || !strncmp(t->name, "mix_", 4), copy = !strcmp(t->name, "stream_copy"), none = !strcmp(t->name, "empty"); const uint64_t threads = (uint64_t)t->x * t->y;
   if (!asm_shader(&r, t->name) || !t->x || !t->y || !t->lx || !t->ly || (load && !t->kib) || (stream && t->rounds % unroll(t->name))) DIE("bad launch %s,%u,%u,%u,%u,%u,%u,%u", t->name, t->x, t->y, t->lx, t->ly, t->rounds, t->kib, t->field);
   if ((uint64_t)t->kib << 10 > table.size || (stream && threads * t->rounds * 16 > table.size) || (!none && threads * (copy ? t->rounds * 16 : stream ? 16 : 4) > out.size) || threads > 1ull << 31) DIE("too large: %s,%u,%u,%u,%u,%u,%u,%u", t->name, t->x, t->y, t->lx, t->ly, t->rounds, t->kib, t->field);
   const uint64_t mem[] = {table.va, out.va, stream ? t->rounds / unroll(t->name) : t->rounds, stream ? t->rounds : t->kib * 256ull - 1}, sums[] = {out.va, t->rounds};
   struct work w = work(t->name, t->x, t->y, 1, t->lx, t->ly, stream || load ? mem : sums, none ? 0 : stream || load ? 4 : 2); w.l.subkernel_x = t->field; return w;
}
/* Reads a launch. For a chip nobody has seen, threads x can be s16, enough for 16 SIMD groups per core, and rounds ~120us, as many as take that long
 * alone on this machine; a stream's KiB then follow. The answer is kept, so the same text is always the same launch. */
static struct known { char text[80]; struct text_launch l; bool shown; } known[256];
static struct known *
read_launch(const char *text)
{
   static uint32_t count; for (uint32_t i = 0; i < count; i++) if (!strcmp(known[i].text, text)) return &known[i];
   if (count == N(known) || strlen(text) >= sizeof(known[0].text)) DIE("too many launches or too long: %s", text);
   struct known *k = &known[count++]; struct text_launch *l = &k->l; strcpy(k->text, text); char x[24], rounds[24]; double us;
   if (sscanf(text, "%31[^,],%23[^,],%u,%u,%u,%23[^,],%u,%u", l->name, x, &l->y, &l->lx, &l->ly, rounds, &l->kib, &l->field) != 8 || !l->lx || !l->ly || !l->y) DIE("bad launch %s", text);
   if (*x == 's') { const uint32_t groups = (r.info.num_cores_total * atoi(x + 1) * 32 + l->lx * l->ly - 1) / (l->lx * l->ly), down = (l->y + l->ly - 1) / l->ly; l->x = (groups + down - 1) / down * l->lx; } else l->x = atoi(x);
   l->rounds = atoi(rounds); if (*rounds != '~') return k;
   if (sscanf(rounds, "~%lfus", &us) != 1 || us < 1 || !strcmp(l->name, "empty")) DIE("cannot size %s", text);
   const bool stream = is_stream(l); const uint32_t unit = stream ? unroll(l->name) : 1; const double most = stream ? (double)(table.size / 16 / ((uint64_t)l->x * l->y) / unit) : 1 << 20; double s = 1, low = 0;
   const uint32_t reps = fmin(400, fmax(2, 1000 / us)); /* as many as run_case() will take: a repeated stream can stay in a cache */
   for (int i = 0; i < 16; i++) {
      l->rounds = s * unit; if (stream) l->kib = ((uint64_t)l->x * l->y * l->rounds + 63) / 64;
      const struct work w = text_work(l); const struct cost c = cost(&w, 1, 1 + reps, bw.strong); const double next = fmin(rescale(s, c, us), most);
      if (next == s || next <= low) break; /* the second: time jumps here, where a stream stops fitting in a cache. Take the longer one */
      if (c.med < us * 1000) low = fmax(low, s);
      s = next;
   }
   return k;
}
/* Runs launches written on one line, `reps` times or, with 0, for about 1 ms. Between two of them: `.` nothing, `w` weak, `s` strong barrier. `|` starts a second queue. The row has the
 * launches with their final numbers. */
static void
run_case(const char *test, const char *line, uint32_t reps)
{
   char text[1024], now[1024]; if (strlen(line) >= sizeof(text)) DIE("line too long"); strcpy(text, line); struct work w[2][8]; int n[2] = {0}, side = 0; size_t len = 0;
   for (char *t = strtok(text, " "); t; t = strtok(NULL, " ")) {
      if (strlen(t) == 1) {
         if (*t == '|') { if (side++) DIE("three queues: %s", line); } else { if (!n[side] || !strchr(".ws", *t)) DIE("bad barrier: %s", line); w[side][n[side] - 1].then = *t == 'w' ? bw.weak : *t == 's' ? bw.strong : 0; }
         len += snprintf(now + len, sizeof(now) - len, " %s", t); if (len >= sizeof(now)) DIE("line too long"); continue;
      }
      if (n[side] == 8) DIE("too many launches: %s", line);
      const struct text_launch *l = &read_launch(t)->l; struct work *k = &w[side][n[side]]; *k = text_work(l); if (n[side]) k[-1].next = k; n[side]++;
      len += snprintf(now + len, sizeof(now) - len, "%s%s,%u,%u,%u,%u,%u,%u,%u", len ? " " : "", l->name, l->x, l->y, l->lx, l->ly, l->rounds, l->kib, l->field); if (len >= sizeof(now)) DIE("line too long");
   }
   if (!n[0] || (side && !n[1])) DIE("nothing to run: \"%s\"", line);
   if (!side) { const struct cost c = reps ? cost(w[0], 1, 1 + reps, bw.strong) : once(w[0]); ROW("\"test\":\"%s\",\"case\":\"%s\",\"us_med\":%.3f,\"spread\":%.2f", test, now, c.med / 1000, spread(c)); return; }
   if (!pair[0]) pair_of_queues(test, false);
   struct raw_queue *const *two = pair; double all[SAMPLES], a[SAMPLES], b[SAMPLES], both[SAMPLES];
   for (int i = -1; i < SAMPLES; i++) {
      packet(0, &warm_work, 1, 0); go(); prior = 0; for (int k = 0; k < 2; k++) { on = two[k]; packet(1 + k, w[k], 1, 0); } prior = 1; on = &q;
      if (raw_kick(two[0]) || raw_kick(two[1]) || raw_wait(two[0], 10) || raw_wait(two[1], 10) || !raw_ok(&r)) DIE("GPU work failed"); if (i < 0) continue;
      const volatile uint64_t *v = ts.cpu; const uint64_t s0 = v[2] < v[4] ? v[2] : v[4], e = v[3] > v[5] ? v[3] : v[5]; const double u = r.ns_per_tick; all[i] = (double)(e - s0) * u; a[i] = (double)(v[3] - s0) * u; b[i] = (double)(v[5] - s0) * u; both[i] = both_running(v);
   }
   qsort(a, SAMPLES, 8, cmp); qsort(b, SAMPLES, 8, cmp); qsort(all, SAMPLES, 8, cmp); qsort(both, SAMPLES, 8, cmp); enum { M = SAMPLES / 2 };
   ROW("\"test\":\"%s\",\"case\":\"%s\",\"us_med\":%.3f,\"ends_us\":[%.1f,%.1f],\"spread\":%.2f,\"ids\":[%u,%u],\"both_running_us\":%.1f", test, now, all[M] / 1000, a[M] / 1000, b[M] / 1000, all[SAMPLES - 1 - SAMPLES / 4] / all[SAMPLES / 4], two[0]->id, two[1]->id, both[M]);
}
/* Runs hw/cases.txt, one case per line. */
static void
cases(void)
{
   FILE *f = fopen("hw/cases.txt", "r"); if (!f) DIE("no hw/cases.txt"); char line[1024];
   while (fgets(line, sizeof(line), f)) { line[strcspn(line, "\n")] = 0; if (*line) run_case("mixed3", line, 0); }
   fclose(f); if (pair[0]) pair_of_queues("mixed3", true);
}
/* Two launches side by side, each of about 100 us alone: how fast does the second go while the first holds this many SIMD groups per core? Each
 * launch is also run alone. */
static void
side_by_side(const char *a, const char *between, const char *b)
{
   const char *const one[] = {a, b}; for (int i = 0; i < 2; i++) { struct known *k = read_launch(one[i]); if (!k->shown) run_case("beside", one[i], 10); k->shown = true; }
   char line[200]; snprintf(line, sizeof(line), "%s %s %s", a, between, b); run_case("beside", line, 5);
}
static void
beside(void)
{
   static const uint32_t every[] = {2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 48, 64}, some[] = {2, 4, 8, 16, 20, 24, 32, 48}, ahead[] = {4, 8, 12, 16, 20, 24, 32, 48, 64}, crossed_[] = {8, 16, 24, 32, 48}, small[] = {16, 128, 1024, 4096}, large[] = {1024, 8192, 65536};
   static const struct { const char *probe; uint32_t kib; } load[] = {{"rand", 4096}, {"rand", 65536}, {"rand", 16}, {"mix_128", 4096}, {"stream_read", 0}}; static const char *const sums[] = {"falu_dep", "alu_dep"}; char a[80], b[80];
#define TEXT(t, probe, simd, kib) snprintf(t, sizeof(t), "%s,s%u,1,64,1,~100us,%u,0", probe, simd, kib)
   for (uint32_t k = 0; k < N(load); k++) for (uint32_t i = 0; i < (k ? N(some) : N(every)); i++) for (int s = 0; s < (k ? 1 : 2); s++) { TEXT(a, load[k].probe, k ? some[i] : every[i], load[k].kib); TEXT(b, sums[s], 16u, 0u); side_by_side(a, ".", b); }
   for (uint32_t k = 0; k < N(load); k++) for (int s = 0; s < 2; s++) for (uint32_t i = 0; i < N(ahead); i++) { TEXT(a, sums[s], ahead[i], 0u); TEXT(b, load[k].probe, 16u, load[k].kib); side_by_side(a, ".", b); }
   for (uint32_t i = 0; i < N(crossed_); i++) { TEXT(a, "rand", crossed_[i], 4096u); TEXT(b, "falu_dep", 16u, 0u); side_by_side(a, "|", b); }
   for (uint32_t i = 0; i < N(small); i++) for (uint32_t k = 0; k < N(large); k++) { TEXT(a, "rand", 48u, small[i]); TEXT(b, "rand", 48u, large[k]); side_by_side(a, ".", b); }
   if (pair[0]) pair_of_queues("beside", true);
}
/* Which pairs of queues run at the same time, with 2 and with 8 of them open? */
static void
partners(void)
{
   enum { MOST = 8 }; static struct raw_queue more[MOST]; const struct work w = kind(6, sized(6, 300));
   for (int open = 0, want = 2; want <= MOST; want += MOST - 2) {
      for (; open < want; open++) raw_queue_open(&r, &more[open]);
      for (int a = 0; a < want; a++) for (int b = 0; b < want; b++) {
         if (a == b) continue; double both[SAMPLES];
         for (int i = 0; i < SAMPLES; i++) {
            on = &q; packet(0, &warm_work, 1, 0); go(); prior = 0; on = &more[a]; packet(1, &w, 1, 0); on = &more[b]; packet(2, &w, 1, 0); prior = 1; on = &q;
            if (raw_kick(&more[a]) || raw_kick(&more[b]) || raw_wait(&more[a], 10) || raw_wait(&more[b], 10) || !raw_ok(&r)) DIE("GPU work failed");
            const volatile uint64_t *v = ts.cpu; both[i] = ((double)(v[3] < v[5] ? v[3] : v[5]) - (double)(v[2] > v[4] ? v[2] : v[4])) * r.ns_per_tick / 1000;
         }
         qsort(both, SAMPLES, 8, cmp); ROW("\"test\":\"partners\",\"open\":%d,\"queues\":[%d,%d],\"ids\":[%u,%u],\"both_running_us\":[%.1f,%.1f,%.1f]", want, a, b, more[a].id, more[b].id, both[0], both[SAMPLES / 2], both[SAMPLES - 1]);
      }
   }
}
/* Where do many one-thread launches go? Each notes its core. */
static void
scatter(void)
{
   struct work w[256]; uint32_t *o = out.cpu;
   for (uint32_t n = 16; n <= 256; n *= 2) {
      for (uint32_t i = 0; i < n; i++) { w[i] = work("where", 1, 1, 1, 1, 1, (uint64_t[]){out.va + i * 4, 20000, 1}, 3); w[i].next = i + 1 < n ? &w[i + 1] : NULL; if (i) w[i - 1].next = &w[i]; }
      memset(o, 0xff, n * 4); run_once(w); uint32_t count[1024] = {0}, cores = 0, most = 0, runs = 1; for (uint32_t i = 0; i < n; i++) { if (o[i] >= N(count)) DIE("core %u", o[i]); cores += !count[o[i]]++; if (count[o[i]] > most) most = count[o[i]]; runs += i && o[i] != o[i - 1]; }
      ROW("\"test\":\"scatter\",\"launches\":%u,\"cores\":%u,\"most_on_one\":%u,\"changes\":%u", n, cores, most, runs - 1);
   }
}

int
main(int argc, char **argv)
{
   struct utsname u; uname(&u); snprintf(kernel, sizeof(kernel), "%.*s", (int)strspn(u.release, "0123456789."), u.release); /* the rest may be a name somebody gave the build */
   raw_open(&r); raw_queue_open(&r, &q); bw = enc_barrier_words(&r);
   for (int i = 0; i < PACKETS; i++) cs[i] = raw_alloc(&r, 256 * 1024, RAW_DATA);
   ts = raw_alloc(&r, RAW_PAGE, RAW_READBACK); out = raw_alloc(&r, 64ull << 20, RAW_READBACK); table = raw_alloc(&r, 256ull << 20, RAW_READBACK);
   /* About 3 ms at full load on any size of chip, to raise the clock. */
   warm_work = WORK1("alu_dep", r.info.num_cores_total * 65536, 64, out.va, 96); ref_work = WORK1("alu_dep", 1, 1, out.va, REF_OPS / unroll("alu_dep")); mark_work = work("empty", 1, 1, 1, 1, 1, NULL, 0);
   for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "verify")) verify(); else if (!strcmp(argv[i], "round")) round_cost(); else if (!strcmp(argv[i], "launch")) launch_rate();
      else if (!strcmp(argv[i], "alu")) alu(); else if (!strcmp(argv[i], "memory")) memory(true); else if (!strcmp(argv[i], "memory_maps")) memory(false); else if (!strcmp(argv[i], "occupancy")) occupancy(); else if (!strcmp(argv[i], "placement")) placement(); else if (!strcmp(argv[i], "mixed")) mixed(1); else if (!strcmp(argv[i], "mixed2")) mixed(2); else if (!strcmp(argv[i], "owner")) owner(true); else if (!strcmp(argv[i], "owner_ways")) owner(false);
      else if (!strcmp(argv[i], "crowd")) crowd(); else if (!strcmp(argv[i], "lanes")) lanes(); else if (!strcmp(argv[i], "footprint")) footprint(); else if (!strcmp(argv[i], "flight")) flight();
      else if (!strcmp(argv[i], "pairs")) pairs(); else if (!strcmp(argv[i], "queues")) queues(); else if (!strcmp(argv[i], "crossed")) crossed(); else if (!strcmp(argv[i], "scatter")) scatter(); else if (!strcmp(argv[i], "partners")) partners(); else if (!strcmp(argv[i], "guests")) guests(); else if (!strcmp(argv[i], "cases")) cases(); else if (!strcmp(argv[i], "beside")) beside(); else if (!strcmp(argv[i], "reach")) reach(); else if (!strcmp(argv[i], "deal")) deal(); else if (!strcmp(argv[i], "pile")) pile(); else if (!strcmp(argv[i], "core")) core(); else DIE("unknown test %s", argv[i]);
   }
   return 0;
}
