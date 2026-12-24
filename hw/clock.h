/* The GPU clock while something runs, from the kernel's agx_stats file (readable by everybody). clock_start(), work, clock_stop(), then mhz[]
 * holds the lowest, median and highest sample, or zeros where the kernel reports none (M1).
 * It is the performance state the firmware reports, looked up in the board's table: a nominal number, not a counted one. */
#ifndef CLOCK_H
#define CLOCK_H
#include <glob.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static struct { char path[256]; pthread_t thread; volatile bool stop; uint32_t mhz[4096], n; } clock_sampler;
static uint32_t mhz[3];

static void
clock_open(void)
{
   glob_t g = {0}; if (!glob("/sys/class/drm/card*/device/agx_stats", 0, NULL, &g)) { snprintf(clock_sampler.path, sizeof(clock_sampler.path), "%s", g.gl_pathv[0]); globfree(&g); }
}
static uint32_t
clock_read(void)
{
   char t[2048]; FILE *f = fopen(clock_sampler.path, "r"); if (!f) return 0; const size_t n = fread(t, 1, sizeof(t) - 1, f); fclose(f); t[n] = 0;
   const char *s = strstr(t, "pstate_status valid"), *h = strstr(t, "achieved_frequency_hz "); return s && h ? strtoull(h + 22, NULL, 10) / 1000000 : 0;
}
static void *
clock_sample(void *none)
{
   while (!clock_sampler.stop && clock_sampler.n < 4096) { const uint32_t m = clock_read(); if (m) clock_sampler.mhz[clock_sampler.n++] = m; usleep(2000); }
   return none;
}
static void clock_start(void) { clock_sampler.stop = false; clock_sampler.n = 0; if (pthread_create(&clock_sampler.thread, NULL, clock_sample, NULL)) { fprintf(stderr, "thread\n"); exit(1); } }
static int clock_cmp(const void *a, const void *b) { const uint32_t x = *(uint32_t *)a, y = *(uint32_t *)b; return (x > y) - (x < y); }
static void
clock_stop(void)
{
   clock_sampler.stop = true; pthread_join(clock_sampler.thread, NULL); const uint32_t n = clock_sampler.n, *v = clock_sampler.mhz; qsort(clock_sampler.mhz, n, 4, clock_cmp);
   mhz[0] = n ? v[0] : 0; mhz[1] = n ? v[n / 2] : 0; mhz[2] = n ? v[n - 1] : 0;
}
#endif
