/* The smallest programs that do something, for the first run on a Mac nobody has tried, to be run in the order 5, 0, 1, 2, 3, 4: raw_cases <case>.
 * One command each, one queue, at most two launches, no weak barriers; it says whether the results are right. raw_dry/compare.py uses the same cases to
 * compare our words with the driver's on a machine without the GPU. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "asm/shaders.h"

static const char *const name[] = {"one launch of 64 threads", "one launch in three dimensions", "one launch with workgroup memory", "two launches and a barrier", "one launch of its size read from memory", "an empty shader"};
enum { ONE, CUBE, LOCAL, TWO, INDIRECT, EMPTY, CASES, VALUE = 0x1234567 };

int
main(int argc, char **argv)
{
   const int c = argc == 2 ? atoi(argv[1]) : -1;
   if (c < 0 || c >= CASES) { fprintf(stderr, "usage: raw_cases <case>\n"); for (int i = 0; i < CASES; i++) fprintf(stderr, "  %d  %s\n", i, name[i]); return 2; }
   struct raw r; raw_open(&r); if (c == INDIRECT && !r.indirect) raw_refuse(&r, "a launch with its size in memory");
   struct raw_queue q; raw_queue_open(&r, &q);
   struct raw_mem cs = raw_alloc(&r, RAW_PAGE, RAW_DATA), out = raw_alloc(&r, 65536, RAW_READBACK); uint32_t *w = out.cpu; memset(w, 0xee, out.size); w[0] = 0; volatile uint64_t *const times = (uint64_t *)out.cpu + 512; times[0] = times[1] = 0;
   struct stream s = {.cpu = cs.cpu, .va = cs.va, .cap = cs.size}; const struct barrier_words b = enc_barrier_words(&r); struct drm_aurora_compute_program need[2]; uint32_t n = 0;
   const uint32_t local[3] = {c == CUBE ? 8 : 64, c == CUBE ? 4 : 1, 1}, threads[3] = {c == CUBE ? 16 : 64, c == CUBE ? 12 : 1, c == CUBE ? 4 : 1};
   const char *shader = c == EMPTY ? "empty" : c == CUBE ? "where" : c == LOCAL ? "tally" : "put";
   for (int i = 0; i < (c == TWO ? 2 : 1); i++) {
      const uint64_t u[4] = {out.va + i * 4096, c == LOCAL || c == CUBE ? 1 : VALUE + i, c == CUBE ? threads[0] : 1, 1}; struct shader code = asm_shader(&r, shader)->s; if (c == LOCAL) code.local_bytes = 256;
      const struct program p = enc_program(&r, &code, u, c == EMPTY ? 0 : c == LOCAL ? 2 : c == CUBE ? 3 : 4); struct launch l = launch_defaults(&r, threads, local);
      if (c == INDIRECT) { ((uint32_t *)cs.cpu)[2048] = ((uint32_t *)cs.cpu)[2049] = ((uint32_t *)cs.cpu)[2050] = 1; l = launch_defaults(&r, (const uint32_t[3]){0}, local); l.indirect_va = cs.va + 8192; }
      if (i) enc_barrier(&r, &s, r.info.num_dies > 1 ? b.strong_memory : b.strong); /* on the M5 Ultra the strong word alone left wrong data (tla/gpu, STRONG_GIVES) */
      enc_launch(&r, &s, &p, &l); n += enc_resources(&r, &p, &l, &need[n]);
   }
   enc_barrier(&r, &s, b.strong); enc_barrier(&r, &s, b.strong_memory); enc_end(&r, &s);
   raw_push(&q, &(struct raw_compute){.stream = s.va, .stream_end = s.va + s.len, .programs = need, .program_count = n,
      .start_va = c == EMPTY ? out.va + 4096 : 0, .end_va = c == EMPTY ? out.va + 4104 : 0}); /* an empty shader leaves no other trace */
   const int k = raw_kick(&q), e = k ? k : raw_wait(&q, 5); const bool ok = raw_ok(&r); uint32_t bad = 0;
   if (getenv("RAW_DRY") && !getenv("RAW_DRY_JUDGE")) { printf("%s: G%u%c, nothing was run\n", name[c], r.info.gpu_generation, r.info.gpu_variant); return !!e; }
   if (c == ONE || c == TWO || c == INDIRECT) for (uint32_t i = 0; i < (c == TWO ? 2 : 1); i++) for (uint32_t j = 0; j < 64; j++) bad += w[i * 1024 + j] != (j ^ (VALUE + i));
   if (c == CUBE) for (uint32_t j = 0; j < threads[0] * threads[1]; j++) bad += w[j] >= 0x10000; /* the number of a core */
   if (c == LOCAL) bad = w[0] != 64; /* the threads counted */
   if (c == EMPTY) bad = !times[0] || times[1] < times[0]; /* it has begun and ended */
   printf("G%u%c, %s: kick %d, wait %d, GPU %s, %u wrong results, first words %x %x %x %x\n", r.info.gpu_generation, r.info.gpu_variant, name[c], k, e, ok ? "ok" : "lost", bad, w[0], w[1], w[2], w[3]);
   return e || !ok || bad;
}
