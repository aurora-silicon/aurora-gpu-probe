/* Ordering and visibility tests from tla/gpu/LITMUS.md, run without Mesa.
 *
 * usage: litmus [may-hang] <test>...   tests: C1 to C9, C2ends, C4fresh, C4image, C5far, C6image, C7inside, C4same, C4weak, C4halves, C1beside, C1chain, C4store, C7mark, C7image, C1kit, C1read, CPUwrites, atomics, streamorder, lastwait, C7last, C7lastmark, C4step, C4bound, C7weak, wordcost, BARRIERONLY
 *        litmus list                   says which of them may hang this GPU
 * <test>+load runs a test while all CPUs but one stream through memory: a write that is reported done before it has landed was seen
 * late only under such load.
 * A test that may hang this GPU runs only with the word may-hang, and after all others. Ask the owner first.
 *
 * put writes value ^ p to word p, get reads a scattered word and undoes that, so every result word must be the
 * round's value. An older value is a stale word. The cases of a group alternate, kick by kick. A case that is right
 * counts only if the group's control went wrong; there are two kinds of control:
 *   order       nothing makes the reader wait, so it may simply run too early
 *   visibility  the reader waits properly, but the write is not published far enough for it */
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/utsname.h>
#include <unistd.h>
#include "asm/shaders.h"
#include "enc_render.h"
#include "raw_litmus.h"
#include "render_pass.h"

#define N(a) (sizeof(a) / sizeof((a)[0]))
#ifndef ON_PAPER
#define ON_PAPER 0   /* 1: raw_dry/kernel.c is the GPU, so nobody will ever write a mark */
#endif
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)
enum { VALUES = 16, ROUNDS = 1000, FACTOR = 1664525, MAX_LEN = 16 << 20 };
static struct raw r; static struct raw_queue q; static struct barrier_words bw;
static struct raw_mem cs, out, trash; static uint32_t cs_used; static char kernel[65];
static uint32_t cpu_threads, load_mb; /* that load the memory, and how much each */
static uint32_t turn; /* counts kicks and chains; gives each its value */

/* ---- building packets ---- */
static struct program
prog(const char *name, uint32_t n, const uint64_t *u) /* each distinct program is built once */
{
   static struct { const char *name; uint64_t u[4]; struct program p; } seen[32768]; uint64_t key[4] = {0}; memcpy(key, u, n * 8);
   uint64_t h = (uintptr_t)name; for (int i = 0; i < 4; i++) h = (h ^ key[i]) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
   uint32_t i = h % N(seen); static uint32_t used;
   for (; seen[i].name; i = (i + 1) % N(seen)) if (seen[i].name == name && !memcmp(seen[i].u, key, sizeof(key))) return seen[i].p;
   const struct asm_shader *a = asm_shader(&r, name); if (!a) DIE("no shader %s", name);
   if (++used > N(seen) / 2) DIE("too many programs");
   seen[i].name = name; memcpy(seen[i].u, key, sizeof(key)); return seen[i].p = enc_program(&r, &a->s, u, n);
}
static const char PUT[] = "put", PUT_COHERENT[] = "put_coherent", GET[] = "get", TALLY[] = "tally", EMPTY[] = "empty";
/* The M6's encoder puts a strong word behind every launch and knows no weak one. So a case that asks for less gets more than it asked for: `more`
 * is set, and when nothing goes wrong its row says "not testable on this chip". When it does go wrong it would with less, too. */
enum { NO_SUCH_WORD = 1 };
static bool after_launch, more, counted;
static struct stream s; static struct drm_aurora_compute_program res[4]; static uint32_t res_n;
static uint64_t start_stamp, end_stamp; /* where the next packet's times go, 0 for nowhere */
static void begin(void) { s = (struct stream){.cpu = (uint8_t *)cs.cpu + cs_used, .va = cs.va + cs_used, .cap = cs.size - cs_used}; res_n = 0; after_launch = false; }
static void
launch_grid(const struct program *p, const uint32_t threads[3], const uint32_t local[3], uint64_t indirect)
{
   struct drm_aurora_compute_program need; struct launch l = launch_defaults(&r, threads, local); l.indirect_va = indirect; enc_launch(&r, &s, p, &l); after_launch = true;
   if (!enc_resources(&r, p, &l, &need)) return;
   for (uint32_t i = 0; i < res_n; i++) if (!memcmp(&res[i], &need, sizeof(need))) return;
   if (res_n == N(res)) DIE("too many program kinds");
   res[res_n++] = need;
}
static void
launch(const char *name, uint32_t threads, uint64_t indirect, uint32_t n, const uint64_t *u)
{
   const uint32_t local = threads < 64 ? threads : 64; const struct program p = prog(name, n, u);
   launch_grid(&p, (uint32_t[]){indirect ? 0 /* unknown */ : threads, indirect ? 0 : 1, indirect ? 0 : 1}, (uint32_t[]){local, 1, 1}, indirect);
}
#define LAUNCH(name, threads, indirect, ...) launch(name, threads, indirect, N(((uint64_t[]){__VA_ARGS__})), (uint64_t[]){__VA_ARGS__})
static void put(const char *kind, uint64_t to, uint32_t threads, uint32_t value, uint32_t spin, uint32_t stride) { LAUNCH(kind, threads, 0, to, value, spin, stride); }
static void get(uint64_t from, uint32_t words, uint64_t to) { LAUNCH(GET, words, 0, from, to, 1, FACTOR | (uint64_t)(words - 1) << 32); }
static void
word(uint32_t w)
{
   if (counted) more = counted = false; /* a new round */
   if (bw.weak == NO_SUCH_WORD && (w == NO_SUCH_WORD || (!w && after_launch))) more = true;
   if (w) { enc_barrier(&r, &s, w == NO_SUCH_WORD ? bw.strong : w); after_launch = false; }
}
static void
end(struct raw_queue *to, bool wait, uint32_t flags)
{
   enc_end(&r, &s); cs_used += (s.len + 63) & ~63u;
   struct raw_compute c = {.stream = s.va, .stream_end = s.va + s.len, .prior_compute = wait, .programs = res, .program_count = res_n, .flags = flags, .start_va = start_stamp, .end_va = end_stamp}; raw_push(to, &c);
}
static void
check(int e)
{
   if (!e && raw_ok(&r)) return;
   printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"gpu lost\",\"error\":%d,\"vm_status\":%u,\"vm_error\":%d}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, e, r.status->status, r.status->error);
   fflush(stdout); DIE("GPU work failed: %d, status %u error %d", e, r.status->status, r.status->error);
}
/* The fence alone, for tests that look at memory the moment it signals: raw_wait() then also asks how the work ended, which takes time. done() asks later. */
static void
signalled(const struct raw_queue *w)
{
   struct drm_syncobj_wait a = {.handles = (uintptr_t)&w->syncobj, .count_handles = 1, .timeout_nsec = (int64_t)((raw_now() + 10) * 1e9)};
   int e; do e = ioctl(r.fd, DRM_IOCTL_SYNCOBJ_WAIT, &a); while (e && (errno == EINTR || errno == EAGAIN)); if (e) check(-errno);
}
static void done(struct raw_queue *w) { check(raw_wait(w, 10)); cs_used = 0; }
static bool running(struct raw_queue *w) { return raw_wait(w, 0) != 0; }
static void go(void) { check(raw_kick(&q)); done(&q); }

/* ---- counting and reporting ---- */
enum role { VARIANT, ORDER_CONTROL, VISIBILITY_CONTROL, REFERENCE };
struct count { const char *name; enum role role; uint64_t rounds, bad, words, other; bool more; };
static void tried(struct count *c) { c->rounds++; c->more |= more; counted = true; }
static uint32_t next_value(void) { return 1 + turn++ % VALUES; }
static void
look(struct count *c, const uint32_t *o, uint32_t words, uint32_t value)
{
   uint32_t bad = 0, other = 0; for (uint32_t i = 0; i < words; i++) { bad += o[i] != value; other += o[i] - 1 >= VALUES; }
   tried(c); c->bad += bad != 0; c->words += bad; c->other += other;
}
/* need: which kind of control has to fail before a clean case means anything. */
static void
report(const char *test, const char *setup, uint64_t bytes, struct count *c, uint32_t n, enum role need)
{
   bool failed[4] = {0}; for (uint32_t i = 0; i < n; i++) failed[c[i].role] |= c[i].bad != 0;
   static const char *const role[] = {"variant", "order control", "visibility control", "reference"}; static char said[280]; const char *const cached = strstr(setup, "\"mapping\":\"cached");
   if (r.uncached_only && cached) { const int at = (int)(cached - setup) + 11; snprintf(said, sizeof(said), "%.*suncached, not cached as asked%s", at, setup, setup + at + 6); setup = said; }
   for (uint32_t i = 0; i < n; i++) {
      const char *v = c[i].role == ORDER_CONTROL || c[i].role == VISIBILITY_CONTROL ? (c[i].bad ? "control failed" : "control never failed") : c[i].bad ? "fails" : failed[need] ? "passes" : "no result"; if (!c[i].rounds) continue;
      if (c[i].more && !c[i].bad) { /* no role: nothing counts this row as evidence */
         printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"%s\",\"case\":\"%s\",%s,\"bytes\":%llu,\"result\":\"not testable on this chip\"}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, test, c[i].name, setup, (unsigned long long)bytes); continue;
      }
      printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"%s\",\"case\":\"%s\",\"role\":\"%s\",%s,\"cpu_threads\":%u,\"cpu_mb_each\":%u,\"bytes\":%llu,\"rounds\":%llu,\"bad_rounds\":%llu,\"stale_words\":%llu,\"strange_words\":%llu,"
             "\"needs\":\"%s\",\"order_control_failed\":%s,\"visibility_control_failed\":%s,\"result\":\"%s\"}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, test, c[i].name, role[c[i].role], setup, cpu_threads, cpu_threads ? load_mb : 0, (unsigned long long)bytes,
             (unsigned long long)c[i].rounds, (unsigned long long)c[i].bad, (unsigned long long)c[i].words, (unsigned long long)c[i].other, role[need], failed[ORDER_CONTROL] ? "true" : "false", failed[VISIBILITY_CONTROL] ? "true" : "false", v);
   }
   fflush(stdout);
}

/* The choices a driver has for a buffer: is the GPU mapping cached, and do stores set the coherent bit (AGX3). */
static const struct mapping { const char *name; uint32_t prot; struct raw_mem a, b; } *maps; static struct mapping map_[2] = {{.name = "uncached"}, {.name = "cached", .prot = DRM_AURORA_VM_PROT_CACHED}};
static void
buffers(void)
{
   if (maps) return;
   for (int m = 0; m < 2; m++) {
      map_[m].a = raw_alloc_mapped(&r, MAX_LEN, map_[m].prot, 0); map_[m].b = raw_alias(&r, &map_[m].a, map_[m].prot);
      uint32_t *w = map_[m].a.cpu; for (uint32_t i = 0; i < MAX_LEN / 4; i++) w[i] = i ^ 1;
   }
   maps = map_;
}
/* "C4:2/3" is the second of three runs that share the time of C4. What fails rarely fails in clusters, and a cluster can be a whole process: only runs count as tries. */
#ifndef HAND_WORDS
#define HAND_WORDS 1   /* 0: only words that enc_barrier_words() gives */
#endif
static uint32_t run_n = 1, run_no = 1; static double share(double seconds) { return seconds / run_n; } static uint32_t passes(uint32_t n) { return (n + run_n - 1) / run_n; }
/* Does the kernel hand compute over to other queues at its early end only when asked? That goes by the firmware, not by the chip: an A18 Pro with new firmware does. */
static bool early_end(void) { return r.info.feat_compat & DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION; }
static int first_flag(void) { return early_end() && run_no % 2 == 0; } /* without the flag the kernel waits for the later end, which takes fewer runs: every second one leaves that out */
static uint32_t stores(void) { return r.agx3 ? 2 : 1; }
static void as_if_put(const struct raw_mem *m, uint64_t at, uint32_t words) { uint32_t *w = (uint32_t *)((char *)m->cpu + at); for (uint32_t i = 0; i < words; i++) w[i] = i ^ 1; __atomic_thread_fence(__ATOMIC_SEQ_CST); } /* old contents: value 1 */
static const char *const store[] = {PUT, PUT_COHERENT};
#define SETUP(text, ...) char text[240]; snprintf(text, sizeof(text), __VA_ARGS__)

/* A launch that keeps every core busy for some time and touches one word. It has more threads than the GPU holds at once, so what
 * comes behind it starts late, without any barrier: by then a small launch ahead of it has long finished. */
static uint32_t crowd(void) { const uint32_t n = r.info.num_cores_total * 16384; return n < 1 << 20 ? n : 1 << 20; }
static uint32_t
spins(uint32_t threads, double us) /* how often put has to spin for a launch of that many threads to take us */
{
   uint32_t n = 16; double took = 0;
   for (int i = 0; i < 8; i++) {
      begin(); put(PUT, trash.va, threads, 1, n, 0); word(bw.strong_memory); end(&q, false, 0); const double t = raw_now(); go(); took = (raw_now() - t) * 1e6;
      if (i > 1 && i < 7) { const double next = n * us / took; n = next < 1 ? 1 : next > 100000 ? 100000 : next; }
   }
   return n;
}
static void crowd_for(uint32_t spin) { put(PUT, trash.va, crowd(), 1, spin, 0); }

/* Two queues whose packets run side by side, whichever is kicked first. Not every two do: on the M1 ring 0 never runs beside one of the others, and the kernel chooses the ring by the queue's number
 * and by which rings are empty, so a pair may do in one order only (kernel/SETUP.md, NOTES-agx2.md). So pairs are tried in both orders, with a new queue after each failure. */
static struct raw_queue *first, *second;
static bool
two_queues(void)
{
   enum { TRIES = 8, GOOD = 6 /* the best pair of an M4 got 7; a pair that cannot overlap gets 0 */, MOST = 6 }; static struct raw_queue some[MOST]; static int found = -1; if (found >= 0) return found;
   const uint32_t spin = spins(crowd(), 3000); int most = -1, n = 0; raw_queue_open(&r, &some[n++]);
   while (most < GOOD && n < MOST) {
      raw_queue_open(&r, &some[n]);
      for (int k = 0; k < n && most < GOOD; k++) {
         int both[2] = {0}; struct raw_queue *const pair[2] = {&some[k], &some[n]};
         for (int i = 0; i < 2 * TRIES; i++) {
            struct raw_queue *const a = pair[i & 1], *const b = pair[!(i & 1)]; begin(); crowd_for(spin); end(a, false, 0); begin(); put(PUT, trash.va + 4096, 64, 1, 1, 1); end(b, false, 0);
            check(raw_kick(a)); check(raw_kick(b)); check(raw_wait(b, 10)); both[i & 1] += running(a); done(a); done(b);
         }
         const int least = both[0] < both[1] ? both[0] : both[1]; if (least > most) most = least, first = pair[0], second = pair[1];
      }
      n++;
   }
   printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"two queues\",\"queues\":[%u,%u],\"tries_each_order\":%d,\"side_by_side_in_the_worse_order\":%d}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, first->id, second->id, TRIES, most);
   found = most >= GOOD; return found;
}

/* ---- C1, C2, C4: warm the reader's caches, write, read ---- */
/* One packet each for warm, write and read; all in one; or head comes after an unrelated launch, in a packet of its own, or after a read through the written address. */
enum shape { PACKETS, ONE_PACKET, LAUNCH_FIRST, HEAD_ALONE, READ_FIRST };
struct chain { const char *name; enum role role; enum shape shape; bool alias; uint32_t tail, head; };
/* at: where in the buffers to work; other places are other memory */
static uint32_t writer_spin = 1;
static void
chains(const char *test, const struct chain *v, uint32_t n, enum role need, uint64_t bytes, uint32_t batch, double seconds, uint64_t at)
{
   buffers(); const uint32_t words = bytes / 4;
   for (int m = 0; m < 2; m++) for (uint32_t k = 0; k < stores(); k++) {
      struct count c[12] = {0}; for (uint32_t i = 0; i < n; i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
      for (uint32_t i = 0; i < words; i++) ((uint32_t *)maps[m].a.cpu)[at / 4 + i] = i ^ 1; /* as if value 1 had been put there */
      const double stop = raw_now() + share(seconds);
      while (c[0].rounds < ROUNDS && raw_now() < stop) for (uint32_t i = 0; i < n; i++) {
         uint32_t value[64]; const uint64_t w = maps[m].a.va + at, rd = v[i].alias ? maps[m].b.va + at : w;
         for (uint32_t j = 0; j < batch; j++) {
            value[j] = next_value(); begin(); get(rd, words, trash.va);
            if (v[i].shape == ONE_PACKET) word(bw.strong); else { end(&q, j != 0, 0); begin(); }
            put(store[k], w, words, value[j], writer_spin, 1); word(v[i].tail);
            if (v[i].shape != ONE_PACKET) { end(&q, true, 0); begin(); if (v[i].shape == LAUNCH_FIRST) put(store[k], trash.va + MAX_LEN - 65536, 4096, value[j], 1, 1); if (v[i].shape == READ_FIRST) get(w, words, trash.va); word(v[i].head); if (v[i].shape == HEAD_ALONE) { end(&q, true, 0); begin(); } }
            get(rd, words, out.va + j * bytes); word(bw.strong_memory); end(&q, v[i].shape == ONE_PACKET ? j != 0 : true, 0);
         }
         go(); for (uint32_t j = 0; j < batch; j++) look(&c[i], (uint32_t *)((char *)out.cpu + j * bytes), words, value[j]);
      }
      SETUP(setup, "\"mapping\":\"%s\",\"store\":\"%s\",\"chains_per_kick\":%u,\"writer_spin\":%u", maps[m].name, k ? "coherent" : "plain", batch, writer_spin); report(test, setup, bytes, c, n, need);
   }
}
static const struct { uint64_t bytes; uint32_t batch; double seconds; } sizes[] = {{16 << 10, 32, 0.6}, {64 << 10, 32, 0.6}, {256 << 10, 32, 0.8}, {1 << 20, 8, 2}, {4 << 20, 4, 1.5}, {16 << 20, 1, 1.5}};
static void
c1_cases(bool lone_barrier) /* does a barrier publish work of an earlier packet? */
{
   const struct chain v[] = {{"write -> read alias", VISIBILITY_CONTROL, PACKETS, true, 0, 0}, {"write weak -> read alias", VARIANT, PACKETS, true, bw.weak, 0}, {"write -> strong read alias", VARIANT, PACKETS, true, 0, bw.strong}, {"write weak -> strong read alias", VARIANT, PACKETS, true, bw.weak, bw.strong},
      {"write weak -> memory read alias", VARIANT, PACKETS, true, bw.weak, bw.strong_memory}, {"write strong -> memory read alias", VARIANT, PACKETS, true, bw.strong, bw.strong_memory},
      {"write -> memory read alias", VARIANT, PACKETS, true, 0, bw.strong_memory}, {"write memory -> read alias", REFERENCE, PACKETS, true, bw.strong_memory, 0}, {"write strong read alias, one packet", VARIANT, ONE_PACKET, true, bw.strong, 0},
      {"write -> other launch, memory read alias", VARIANT, LAUNCH_FIRST, true, 0, bw.strong_memory}, {"write -> memory alone -> read alias", VARIANT, HEAD_ALONE, true, 0, bw.strong_memory}};
   /* A packet with only a barrier hung the M3 and M4, but not the M4 Max and the M5. What differs is who starts the packets:
    * the older firmware interface ("classic" to the kernel), which the M1 and M2 have too, or the newer ones. Classic never gets one. */
   const uint32_t n = N(v) - (!lone_barrier || r.info.sched_tier == DRM_AURORA_TIER_CLASSIC);
   for (uint32_t i = 0; i < N(sizes); i++) chains("C1", v, n, VISIBILITY_CONTROL, sizes[i].bytes, sizes[i].batch, sizes[i].seconds, 0);
}
static void c1(void) { c1_cases(true); }
static void c1_kit(void) { c1_cases(false); } /* for Macs of other people: no packet with only a barrier, on any chip */
static void
c1_read(void) /* the memory word publishes a write of an earlier packet if the reader's packet has read it before the word: WORDS_REACH_READS. In gen/'s words "1 Wx ; 1+ Rx m Ax", with the control "1 Wx ; 1+ m Ax" */
{
   const struct chain v[] = {{"write -> memory read alias", VISIBILITY_CONTROL, PACKETS, true, 0, bw.strong_memory}, {"write -> read, memory, read alias", VARIANT, READ_FIRST, true, 0, bw.strong_memory}, {"write memory -> read alias", REFERENCE, PACKETS, true, bw.strong_memory, 0}};
   for (uint32_t i = 0; i < N(sizes); i++) chains("C1 read", v, N(v), VISIBILITY_CONTROL, sizes[i].bytes, sizes[i].batch, sizes[i].seconds, 0);
}
static void
c2(void) /* what must a packet end with? */
{
   const struct chain v[] = {{"write read, one packet", ORDER_CONTROL, ONE_PACKET, false, 0, 0}, {"write -> read alias", VISIBILITY_CONTROL, PACKETS, true, 0, 0}, {"write weak -> strong read alias", VISIBILITY_CONTROL, PACKETS, true, bw.weak, bw.strong},
      {"write -> read", VARIANT, PACKETS, false, 0, 0}, {"write weak -> read", VARIANT, PACKETS, false, bw.weak, 0}, {"write strong -> read", VARIANT, PACKETS, false, bw.strong, 0}, {"write memory -> read", VARIANT, PACKETS, false, bw.strong_memory, 0}};
   for (uint32_t i = 0; i < N(sizes); i++) chains("C2", v, N(v), VISIBILITY_CONTROL, sizes[i].bytes, sizes[i].batch, sizes[i].seconds, 0);
   chains("C2", v, N(v), VISIBILITY_CONTROL, 256 << 10, 1, 1.5, 0);
}
static void
c4(void) /* which word reaches a second address? */
{
   const struct chain v[] = {{"write read alias", ORDER_CONTROL, ONE_PACKET, true, 0, 0}, {"write weak read", VARIANT, ONE_PACKET, false, bw.weak, 0}, {"write weak read alias", VARIANT, ONE_PACKET, true, bw.weak, 0},
      {"write strong read alias", VARIANT, ONE_PACKET, true, bw.strong, 0}, {"write memory read alias", VARIANT, ONE_PACKET, true, bw.strong_memory, 0}, {"write read", ORDER_CONTROL, ONE_PACKET, false, 0, 0}};
   /* The one failure of a weak word and a second address on an M1 came as 6 rounds of a single pass at 1 MB. Rounds of a pass are no
    * independent tries, so there are many short passes, each in other memory, most of them at the sizes where that happened. */
   static const struct { uint64_t bytes; uint32_t batch, passes; double seconds; } plan[] = {{16 << 10, 32, 1, 0.2}, {64 << 10, 32, 1, 0.2}, {256 << 10, 32, 6, 0.2}, {1 << 20, 8, 12, 0.25}, {4 << 20, 4, 4, 0.4}, {16 << 20, 1, 1, 0.5}};
   for (uint32_t p = 0; p < 12; p++) for (uint32_t i = 0; i < N(plan); i++) if (p < plan[i].passes) chains("C4", v, N(v), ORDER_CONTROL, plan[i].bytes, plan[i].batch, plan[i].seconds, p * plan[i].bytes);
}

/* ---- C4fresh: the reader's address was never used before, so no cache can hold an old copy under it. Wrong data then means
 * that the write has not reached memory. C1 and C4 cannot tell that from an old copy. ---- */
static void
c4_fresh(void)
{
   buffers(); static uint32_t pass, spin; if (!spin) spin = spins(crowd(), 300);
   enum where { SAME, NEXT, KICK, FENCE /* the CPU waits for the write */ }; const struct { const char *name; enum role role; enum where where; uint32_t word; bool late, used; } v[] = {{"write, long launch, read fresh", VISIBILITY_CONTROL, SAME, 0, true}, {"write weak read fresh", VARIANT, SAME, bw.weak}, {"write strong read fresh", VARIANT, SAME, bw.strong},
      {"write memory read fresh", REFERENCE, SAME, bw.strong_memory}, {"write -> read fresh", VARIANT, NEXT, 0}, {"write weak -> read fresh", VARIANT, NEXT, bw.weak}, {"write -> read alias used before", VISIBILITY_CONTROL, NEXT, 0, false, true},
      {"write, second kick, read fresh", VARIANT, KICK, 0}, {"write, CPU waits, read fresh", VARIANT, FENCE, 0}, {"write, CPU waits, read alias used before", VARIANT, FENCE, 0, false, true}};
   for (int turn_ = 0; turn_ < 3; turn_++) for (uint32_t bytes = 16 << 10; bytes <= 256 << 10; bytes *= 16) for (int m = 0; m < 2; m++) for (uint32_t k = 0; k < stores(); k++) {
      struct raw_mem fresh = raw_alias(&r, &maps[m].a, maps[m].prot); const uint32_t words = bytes / 4, value = 1 + ++pass % VALUES, room = MAX_LEN / bytes / N(v), rounds = room < 16 ? room : 16;
      struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
      for (uint32_t i = 0; i < rounds * N(v) * words; i++) ((uint32_t *)maps[m].a.cpu)[i] = i % words ^ (1 + (pass + 7) % VALUES); /* a value that this pass does not use */
      for (uint32_t n = 0; n < rounds; n++) for (uint32_t i = 0; i < N(v); i++) {
         const uint64_t at = (uint64_t)(n * N(v) + i) * bytes, w = maps[m].a.va + at, rd = fresh.va + at;
         begin(); get(v[i].used ? rd : w, words, trash.va); end(&q, false, 0); begin(); put(store[k], w, words, value, 1, 1); if (v[i].late) crowd_for(spin);
         word(v[i].word); if (v[i].where != SAME) { end(&q, true, 0); if (v[i].where == KICK) check(raw_kick(&q)); else if (v[i].where == FENCE) go(); begin(); }
         get(rd, words, out.va); word(bw.strong_memory); end(&q, true, 0); go(); look(&c[i], out.cpu, words, value);
      }
      SETUP(setup, "\"mapping\":\"%s\",\"store\":\"%s\"", maps[m].name, k ? "coherent" : "plain"); report("C4 fresh", setup, bytes, c, N(v), VISIBILITY_CONTROL);
   }
}

/* ---- C4image: one packet that writes a buffer and reads it as a texture, over and over, so that the texture caches hold the
 * contents before last. With a long launch and no word between, the write has finished but nothing was published: the control for visibility. ---- */
static bool can_sample(void) { return !r.agx3 || (r.info.hal_generation >= 200 && r.info.hal_generation < 400); } /* what enc_render_agx3.c knows */
static struct program
texture_reader(uint32_t side, uint64_t from, uint64_t to) /* to[pixel] = texel */
{
   if (!can_sample()) return (struct program){0};
   const struct target t = {.va = from, .w = side, .h = side, .pitch = side * 4, .bytes = 4}; struct raw_mem d = raw_alloc(&r, 4096, RAW_DATA); uint32_t w[8]; enc_texture_descriptor(&r, w, &t); memcpy(d.cpu, w, 32); enc_sampler_descriptor(&r, w); memcpy((char *)d.cpu + 64, w, 32);
   const struct asm_shader *a = asm_shader(&r, "rl_ctex"); if (!a) DIE("no shader rl_ctex");
   return enc_texture_program(&r, &a->s, (uint32_t[]){to, to >> 32, side, 0}, d.va, d.va + 64);
}
static void
c4_image(void)
{
   enum { CHAIN = 4, MOST = 256 }; if (!can_sample()) raw_refuse(&r, "a texture read"); buffers(); const uint32_t spin = spins(crowd(), 200); const struct { const char *name; enum role role; uint32_t word; bool late, alias, buffer; } v[] = {{"write read", ORDER_CONTROL, 0}, {"write weak read", VARIANT, bw.weak}, {"write strong read", VARIANT, bw.strong}, {"write memory read", VARIANT, bw.strong_memory},
      {"write weak read alias", VISIBILITY_CONTROL, bw.weak, false, true}, {"write strong read alias", VARIANT, bw.strong, false, true}, {"write memory read alias", REFERENCE, bw.strong_memory, false, true}, {"write, long launch, read", VISIBILITY_CONTROL, 0, true}, {"write, long launch, read alias", VISIBILITY_CONTROL, 0, true, true}, {"write, long launch, read as a buffer", VARIANT, 0, true, false, true}};
   for (uint32_t side = 32; side <= MOST; side *= 2) {
      const uint32_t words = side * side; struct program rd[2][CHAIN + 1];
      for (int a = 0; a < 2; a++) for (uint32_t j = 0; j <= CHAIN; j++) rd[a][j] = texture_reader(side, a ? maps[0].b.va : maps[0].a.va, j < CHAIN ? out.va + j * words * 4ull : trash.va);
      for (uint32_t k = 0; k < stores(); k++) for (int pass = 0; pass < 2; pass++) {
         struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
         const double stop = raw_now() + share(0.7); const uint32_t grid[3] = {side, side, 1}, local[3] = {8, 8, 1}; static uint32_t plain[MOST * MOST];
         while (c[0].rounds < ROUNDS && raw_now() < stop) for (uint32_t i = 0; i < N(v); i++) {
            uint32_t value[CHAIN]; begin(); launch_grid(&rd[v[i].alias][CHAIN], grid, local, 0);
            for (uint32_t j = 0; j < CHAIN; j++) {
               word(v[i].word ? v[i].word : v[i].late ? bw.weak : 0); put(store[k], maps[0].a.va, words, value[j] = next_value(), 1, 1); if (v[i].late) crowd_for(spin); word(v[i].word);
               if (v[i].buffer) LAUNCH(GET, words, 0, maps[0].a.va, out.va + j * words * 4ull, 1, 1 | (uint64_t)(words - 1) << 32); else launch_grid(&rd[v[i].alias][j], grid, local, 0);
            }
            word(bw.strong_memory); end(&q, false, 0); go();
            for (uint32_t j = 0; j < CHAIN; j++) { const uint32_t *o = (uint32_t *)out.cpu + j * words; for (uint32_t p = 0; p < words; p++) plain[p] = v[i].buffer ? o[p] : o[p] ^ p; look(&c[i], plain, words, value[j]); }
         }
         SETUP(setup, "\"mapping\":\"uncached\",\"store\":\"%s\",\"size\":%u,\"read_as\":\"texture\"", k ? "coherent" : "plain", side); report("C4 image", setup, words * 4ull, c, N(v), VISIBILITY_CONTROL);
      }
   }
}

/* ---- C4store: a launch stores through an image, a word, and a launch of the same packet or the next one reads the texels as a buffer or as a
 * texture. The writer's shader ends without the fence that a driver may put behind its image stores; the references have it. ---- */
static struct program
texture_writer(bool fence, uint32_t side, uint64_t to, uint32_t value) /* texel p = p ^ value */
{
   const struct target t = {.va = to, .w = side, .h = side, .pitch = side * 4, .bytes = 4}; struct raw_mem d = raw_alloc(&r, 4096, RAW_DATA); uint32_t w[8]; enc_store_descriptor(&r, w, &t); memcpy(d.cpu, w, 32); enc_sampler_descriptor(&r, w); memcpy((char *)d.cpu + 64, w, 32);
   const char *const name = fence ? "rl_cimg_fence" : "rl_cimg"; const struct asm_shader *a = asm_shader(&r, name); if (!a) DIE("no shader %s", name);
   return enc_texture_program(&r, &a->s, (uint32_t[]){value, 1, side, 0}, d.va, d.va + 64);
}
static void
c4_store(void)
{
   enum { CHAIN = 4, MOST = 256, PLACES = 6 }; enum how { SAME, LATE, NEXT }; if (!can_sample()) raw_refuse(&r, "a store through an image"); buffers(); const uint32_t spin = spins(crowd(), 200); static uint32_t plain[MOST * MOST];
   const struct { const char *name; enum role role; enum how how; uint32_t word; bool image, fence, alias; } v[] = {{"image store read", ORDER_CONTROL, SAME, 0}, {"image store, long launch, read", VISIBILITY_CONTROL, LATE, 0}, {"image store weak read", VARIANT, SAME, bw.weak},
      {"image store strong read", VARIANT, SAME, bw.strong}, {"image store memory read", VARIANT, SAME, bw.strong_memory}, {"image store with a fence, memory, read", REFERENCE, SAME, bw.strong_memory, false, true},
      {"image store, long launch, texture read", VISIBILITY_CONTROL, LATE, 0, true}, {"image store strong texture read", VARIANT, SAME, bw.strong, true}, {"image store memory texture read", VARIANT, SAME, bw.strong_memory, true}, {"image store with a fence, memory, texture read", REFERENCE, SAME, bw.strong_memory, true, true},
      {"image store -> read alias", VISIBILITY_CONTROL, NEXT, 0, false, false, true}, {"image store -> read", VARIANT, NEXT, 0}, {"image store strong -> read", VARIANT, NEXT, bw.strong}, {"image store memory -> read", VARIANT, NEXT, bw.strong_memory},
      {"image store strong -> texture read", VARIANT, NEXT, bw.strong, true}, {"image store memory -> texture read", VARIANT, NEXT, bw.strong_memory, true}};
   for (uint32_t place = 0; place < passes(PLACES); place++) for (uint32_t side = 32; side <= MOST; side *= side == 32 ? 2 : 4) for (int m = 0; m < 2; m++) {
      const uint32_t words = side * side, bytes = words * 4, grid[3] = {side, side, 1}, local[3] = {8, 8, 1}; const uint64_t at = maps[m].a.va + (uint64_t)place * bytes, again = maps[m].b.va + (uint64_t)place * bytes; struct program wr[2][VALUES], rd[CHAIN + 1]; as_if_put(&maps[m].a, (uint64_t)place * bytes, words);
      for (int f = 0; f < 2; f++) for (uint32_t i = 0; i < VALUES; i++) wr[f][i] = texture_writer(f, side, at, 1 + i);
      for (uint32_t j = 0; j <= CHAIN; j++) rd[j] = texture_reader(side, at, j < CHAIN ? out.va + j * bytes : trash.va);
      struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
      const double stop = raw_now() + (side == 32 ? 0.1 : 0.25);
      do for (uint32_t i = 0; i < N(v); i++) {
         uint32_t value[CHAIN]; const uint64_t from = v[i].alias ? again : at; begin();
         for (uint32_t j = 0; j < CHAIN; j++) {
            if (v[i].image) launch_grid(&rd[CHAIN], grid, local, 0); else get(from, words, trash.va); /* fills the reader's caches with the texels before */
            if (v[i].how == NEXT) { end(&q, j != 0, 0); begin(); } else word(v[i].word ? v[i].word : bw.weak);
            value[j] = next_value(); launch_grid(&wr[v[i].fence][value[j] - 1], grid, local, 0); if (v[i].how == LATE) crowd_for(spin); word(v[i].word); if (v[i].how == NEXT) { end(&q, true, 0); begin(); }
            if (v[i].image) launch_grid(&rd[j], grid, local, 0); else LAUNCH(GET, words, 0, from, out.va + j * bytes, 1, 1 | (uint64_t)(words - 1) << 32);
            if (v[i].how == NEXT) { word(bw.strong_memory); end(&q, true, 0); begin(); } else word(j + 1 < CHAIN ? v[i].word ? v[i].word : bw.weak : bw.strong_memory);
         }
         if (v[i].how != NEXT) end(&q, false, 0);
         go(); for (uint32_t j = 0; j < CHAIN; j++) { const uint32_t *o = (uint32_t *)out.cpu + j * words; if (v[i].image) { for (uint32_t p = 0; p < words; p++) plain[p] = o[p] ^ p; o = plain; } look(&c[i], o, words, value[j]); }
         if (!place && !m && side == 32 && v[i].fence && c[i].rounds == CHAIN && c[i].bad == CHAIN) fprintf(stderr, "surprise: \"%s\" reads %x, expected %x\n", v[i].name, *(uint32_t *)out.cpu, value[0]); /* its row says so, and nobody trusts the others then */
      } while (c[0].rounds < ROUNDS && raw_now() < stop);
      SETUP(setup, "\"mapping\":\"%s\",\"store\":\"image\",\"size\":%u,\"pass\":%u", maps[m].name, side, place); report("C4 store", setup, bytes, c, N(v), VISIBILITY_CONTROL);
   }
}

/* ---- C2ends: C2 with a buffer and a texture reader side by side, in many short passes, each in other memory: a rare failure comes in
 * clusters, so passes count, not rounds. Two kinds of visibility control: a second address, and the same address in the writer's packet
 * after a long launch without a word. If the variants fail with every ending, memory included, the packets did not wait for each other. ---- */
static void
c2_ends(void)
{
   enum { CHAIN = 4, PASSES = 8, MOST = 512 }; enum how { NEXT, KICK, OTHER /* packet between */, INSIDE, LATE }; buffers(); const uint32_t spin = spins(crowd(), 200); static uint32_t plain[MOST * MOST];
   const struct { const char *name; enum role role; enum how how; bool image, alias; uint32_t tail; } v[] = {{"write read, one packet", ORDER_CONTROL, INSIDE}, {"write, long launch, read, one packet", VISIBILITY_CONTROL, LATE}, {"write, long launch, texture read, one packet", VISIBILITY_CONTROL, LATE, true},
      {"write -> read alias", VISIBILITY_CONTROL, NEXT, false, true}, {"write -> texture read alias", VISIBILITY_CONTROL, NEXT, true, true}, {"write memory -> read alias", REFERENCE, NEXT, false, true, bw.strong_memory}, {"write memory -> texture read alias", REFERENCE, NEXT, true, true, bw.strong_memory},
      {"write -> read", VARIANT, NEXT}, {"write weak -> read", VARIANT, NEXT, false, false, bw.weak}, {"write strong -> read", VARIANT, NEXT, false, false, bw.strong}, {"write memory -> read", VARIANT, NEXT, false, false, bw.strong_memory}, {"write, second kick, read", VARIANT, KICK}, {"write -> other packet -> read", VARIANT, OTHER},
      {"write -> texture read", VARIANT, NEXT, true}, {"write weak -> texture read", VARIANT, NEXT, true, false, bw.weak}, {"write strong -> texture read", VARIANT, NEXT, true, false, bw.strong}, {"write memory -> texture read", VARIANT, NEXT, true, false, bw.strong_memory}, {"write, second kick, texture read", VARIANT, KICK, true}, {"write -> other packet -> texture read", VARIANT, OTHER, true}};
   for (uint32_t pass = 0; pass < passes(PASSES); pass++) for (uint32_t side = 64; side <= MOST; side *= 2) for (int m = 0; m < 2; m++) {
      const uint32_t words = side * side, bytes = words * 4, grid[3] = {side, side, 1}, local[3] = {8, 8, 1}; const uint64_t at = (uint64_t)pass * bytes; struct program rd[2][CHAIN + 1]; as_if_put(&maps[m].a, at, words);
      for (int a = 0; a < 2; a++) for (uint32_t j = 0; j <= CHAIN; j++) rd[a][j] = texture_reader(side, (a ? maps[m].b.va : maps[m].a.va) + at, j < CHAIN ? out.va + j * bytes : trash.va);
      for (uint32_t k = 0; k < stores(); k++) {
         struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
         const double stop = raw_now() + 0.12; const uint64_t w = maps[m].a.va + at;
         do for (uint32_t i = 0; i < N(v); i++) {
            if (v[i].image && !can_sample()) continue;
            const uint64_t from = v[i].alias ? maps[m].b.va + at : w; uint32_t value[CHAIN];
            for (uint32_t j = 0; j < CHAIN; j++) {
               begin(); if (v[i].image) launch_grid(&rd[v[i].alias][CHAIN], grid, local, 0); else get(from, words, trash.va); end(&q, j != 0, 0);
               begin(); put(store[k], w, words, value[j] = next_value(), 1, 1); if (v[i].how == LATE) crowd_for(spin); word(v[i].tail);
               if (v[i].how < INSIDE) { end(&q, true, 0); if (v[i].how == KICK) check(raw_kick(&q)); begin(); } if (v[i].how == OTHER) { put(PUT, trash.va + MAX_LEN - 4096, 64, 1, 1, 1); end(&q, true, 0); begin(); }
               if (v[i].image) launch_grid(&rd[v[i].alias][j], grid, local, 0); else get(from, words, out.va + j * bytes);
               word(bw.strong_memory); end(&q, true, 0);
            }
            go(); for (uint32_t j = 0; j < CHAIN; j++) { const uint32_t *o = (uint32_t *)out.cpu + j * words; if (v[i].image) { for (uint32_t x = 0; x < words; x++) plain[x] = o[x] ^ x; o = plain; } look(&c[i], o, words, value[j]); }
         } while (c[0].rounds < ROUNDS && raw_now() < stop);
         SETUP(setup, "\"mapping\":\"%s\",\"store\":\"%s\",\"pass\":%u", maps[m].name, k ? "coherent" : "plain", pass); report("C2 ends", setup, bytes, c, N(v), VISIBILITY_CONTROL);
      }
   }
}

/* ---- C3: does a barrier wait? Threads spin, then look at a flag of their own that the next launch sets. ----
 * A flag seen set proves the overlap. No atomic load is needed: every flag has its own 128 bytes and is read once per round. */
static void
c3_words(bool parts) /* parts: also the words that have only some of a barrier's bits. Only ever run on our M1, and no rule needs them */
{
   enum { REGIONS = 4, STRIDE = 32, MOST = 32768 }; const uint32_t raw_words[] = {0x20, 0x40, 0x100, 0x60, 0x120, 0x140, 0x160}, cores = r.info.num_cores_total;
   struct raw_mem flags = raw_alloc(&r, (uint64_t)REGIONS * MOST * STRIDE * 4, RAW_DATA); struct count c0[12] = {{"none", ORDER_CONTROL, 0, 0, 0, 0}, {"weak", VARIANT, 0, 0, 0, 0}, {"strong", VARIANT, 0, 0, 0, 0}, {"memory", VARIANT, 0, 0, 0, 0}};
   uint32_t w[12] = {0, bw.weak, bw.strong, bw.strong_memory}, n = 4; static char names[8][8];
   if (parts && !r.agx3) for (uint32_t i = 0; i < N(raw_words); i++) { snprintf(names[i], 8, "0x%x", raw_words[i]); w[n] = 3u << 29 | raw_words[i]; c0[n++] = (struct count){.name = names[i]}; }
   for (uint32_t per = 16; per <= 4096; per *= 4) for (uint32_t k = 0; k < stores(); k++) {
      const uint32_t th = cores * per < MOST ? cores * per & ~63u : MOST, spin = per <= 64 ? 1000 : 300; struct count c[12]; memcpy(c, c0, sizeof(c)); if (th < 64) continue;
      const double stop = raw_now() + share(2.5);
      while (c[0].rounds < ROUNDS && raw_now() < stop) for (uint32_t i = 0; i < n; i++) {
         const uint32_t region = turn % REGIONS, value = 1 + turn / REGIONS % VALUES; const uint64_t at = flags.va + (uint64_t)region * MOST * STRIDE * 4; turn++;
         begin(); LAUNCH(GET, th, 0, at, out.va, spin, STRIDE | 0xffffffffull << 32); word(w[i]); put(store[k], at, th, value, 1, STRIDE); word(bw.strong_memory); end(&q, false, 0); go();
         const uint32_t *o = out.cpu; uint32_t saw = 0; for (uint32_t t = 0; t < th; t++) saw += o[t] == value;
         tried(&c[i]); c[i].bad += saw != 0; c[i].words += saw;
      }
      SETUP(setup, "\"mapping\":\"uncached\",\"store\":\"%s\",\"threads\":%u,\"spin_ops\":%u", k ? "coherent" : "plain", th, spin * 16); report("C3", setup, (uint64_t)th * STRIDE * 4, c, n, ORDER_CONTROL);
      if (cores * per >= MOST) break;
   }
}
static void c3(void) { c3_words(false); }
static void c3parts(void) { c3_words(true); }

/* ---- C5: indirect arguments ---- */
enum { SLOTS = 16, OLD = 4096, NEW = 1 };
static struct raw_mem args, tallies;
static uint64_t slot_va(uint32_t i) { return args.va + i % SLOTS * 1024; }
static void set(uint64_t at, uint32_t groups) { put(PUT, at, 1, groups, 1, 0); }
static void count_groups(uint64_t at, uint32_t counter, uint32_t spin) { LAUNCH(TALLY, 64, at, tallies.va + counter * 1024, spin); }
static void new_args(void) { args = raw_alloc(&r, SLOTS * 1024, RAW_DATA); for (uint32_t i = 0; i < SLOTS; i++) for (uint32_t k = 0; k < 3; k++) ((uint32_t *)args.cpu)[i * 256 + k] = 1; }
static uint32_t tally(uint32_t i) { return ((volatile uint32_t *)tallies.cpu)[i * 256]; }
enum { PASSES = 4 }; /* each part runs in passes with arguments at new addresses, because what fails rarely fails in clusters */
static void
c5_gpu_overwrites(uint32_t pass, uint32_t spin, double us)
{
   const struct { const char *name; enum role role; int ahead, gap; } v[] = {{"overwrite, args", ORDER_CONTROL, 0, 0}, {"overwrite, 1 launch, args", ORDER_CONTROL, 0, 1}, {"overwrite, 4 launches, args", ORDER_CONTROL, 0, 4}, {"overwrite, 16 launches, args", ORDER_CONTROL, 0, 16}, {"overwrite, 256 launches, args", ORDER_CONTROL, 0, 256},
      {"args, overwrite", VARIANT, 0, -1}, {"1 launch, args, overwrite", VARIANT, 1, -1}, {"8 launches, args, overwrite", VARIANT, 8, -1}, {"args only", REFERENCE, 0, -2}};
   uint64_t rounds[N(v)] = {0}, olds[N(v)] = {0}, news[N(v)] = {0}, others[N(v)] = {0}; uint32_t strange = 0; const double stop = raw_now() + 8.0 / PASSES;
   while (rounds[0] < ROUNDS / PASSES && raw_now() < stop) for (uint32_t i = 0; i < N(v); i++) {
      const uint64_t at = slot_va(turn++); const uint32_t before = tally(0);
      begin(); set(at, OLD); word(bw.strong_memory); end(&q, false, 0); begin();
      if (v[i].gap >= 0) set(at, NEW);
      for (int k = 0; k < v[i].ahead + (v[i].gap > 0 ? v[i].gap : 0); k++) launch(EMPTY, 64, 0, 0, (uint64_t[]){0});
      count_groups(at, 0, spin); if (v[i].gap == -1) set(at, NEW);
      word(bw.strong_memory); end(&q, true, 0); go();
      const uint32_t got = tally(0) - before; rounds[i]++; if (got == OLD * 64) olds[i]++; else if (got == NEW * 64) news[i]++; else { others[i]++; strange = got; }
   }
   bool both = false; uint64_t o = 0, w = 0; for (uint32_t i = 0; i < 5; i++) { o += olds[i]; w += news[i]; } both = o && w;
   for (uint32_t i = 0; i < N(v); i++) {
      const uint64_t bad = v[i].role == ORDER_CONTROL ? news[i] : news[i] + others[i];
      printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"C5\",\"case\":\"%s\",\"role\":\"%s\",\"pass\":%u,\"bytes\":12,\"launch_us\":%.0f,\"rounds\":%llu,\"bad_rounds\":%llu,\"old_count\":%llu,\"new_count\":%llu,\"other_count\":%llu,\"last_other\":%u,\"order_control_failed\":%s,\"result\":\"%s\"}\n",
             kernel, r.info.gpu_generation, r.info.gpu_variant, v[i].name, v[i].role == VARIANT ? "variant" : v[i].role == REFERENCE ? "reference" : "order control", pass, us, (unsigned long long)rounds[i], (unsigned long long)bad, (unsigned long long)olds[i], (unsigned long long)news[i], (unsigned long long)others[i], strange,
             both ? "true" : "false", v[i].role == ORDER_CONTROL ? (both ? "controls show old and new" : "controls show only one") : bad ? "fails" : both ? "passes" : "no result");
   }
   fflush(stdout);
}
/* The CPU overwrites the arguments. A first launch and a marker run ahead, so there is a "before". Part 0 writes
 * before the marker shows up, the others a random time after it. The old count for every write after some moment, and
 * never a third count, means the arguments were read once. */
static void
c5_cpu_overwrites(uint32_t pass, uint32_t spin)
{
   enum { PARTS = 12 }; uint64_t hist[PARTS][3] = {{0}}; double before_us = 0, after_us = 0; uint32_t last_other = 0; const double cpu_stop = raw_now() + 12.0 / PASSES; struct raw_mem marker = raw_alloc(&r, RAW_PAGE, RAW_DATA);
   for (uint32_t i = 0; i < 4 * ROUNDS / PASSES && raw_now() < cpu_stop; i++) {
      const uint64_t at = slot_va(turn); volatile uint32_t *cpu = (uint32_t *)args.cpu + turn++ % SLOTS * 256; const volatile uint32_t *seen = marker.cpu; const uint32_t start = tally(0), part = i < 16 ? PARTS : i % PARTS, mark = 1 + i % VALUES;
      cpu[0] = OLD; __atomic_thread_fence(__ATOMIC_SEQ_CST); begin(); launch(EMPTY, 64, 0, 0, (uint64_t[]){0}); word(bw.strong_memory); end(&q, false, 0);
      begin(); LAUNCH(TALLY, OLD * 32, 0, tallies.va + 3072, spin); word(bw.strong_memory); put(PUT, marker.va, 1, mark, 1, 0); word(bw.strong_memory); count_groups(at, 0, spin); word(bw.strong_memory); end(&q, true, 0);
      double t = raw_now(); const double random = (rand() % 1000) / 1000.0; check(raw_kick(&q));
      if (part == 0) { while (raw_now() < t + before_us * 0.5e-6 * random); if (*seen == mark) { done(&q); continue; } }
      else { while (*seen != mark && !ON_PAPER) if (raw_now() > t + 1) DIE("no marker"); before_us = part == PARTS ? (raw_now() - t) * 1e6 : before_us; t = raw_now(); while (part < PARTS && raw_now() < t + after_us * 1e-6 * (part - 1 + random) / (PARTS - 1)); }
      if (part < PARTS) { cpu[0] = NEW; __atomic_thread_fence(__ATOMIC_SEQ_CST); }
      done(&q); if (part == PARTS) { after_us = (raw_now() - t) * 1e6; continue; } /* the first rounds only time it */
      const uint32_t got = tally(0) - start; hist[part][got == OLD * 64 ? 0 : got == NEW * 64 ? 1 : 2]++; if (got != OLD * 64 && got != NEW * 64) last_other = got;
   }
   for (uint32_t p = 0; p < PARTS; p++) {
      char name[80]; snprintf(name, sizeof(name), p ? "overwritten %.0f to %.0f us after the marker" : "overwritten before the marker", after_us * (p - 1.0) / (PARTS - 1), after_us * p / (PARTS - 1));
      printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"C5 CPU overwrite\",\"case\":\"%s\",\"role\":\"%s\",\"pass\":%u,\"bytes\":12,\"launch_us\":%.0f,\"rounds\":%llu,\"bad_rounds\":%llu,\"old_count\":%llu,\"new_count\":%llu,\"other_count\":%llu,\"last_other\":%u,\"order_control_failed\":%s,\"result\":\"%s\"}\n",
             kernel, r.info.gpu_generation, r.info.gpu_variant, name, p ? "variant" : "order control", pass, after_us, (unsigned long long)(hist[p][0] + hist[p][1] + hist[p][2]), (unsigned long long)(hist[p][1] + hist[p][2]), (unsigned long long)hist[p][0], (unsigned long long)hist[p][1], (unsigned long long)hist[p][2], last_other,
             hist[0][1] ? "true" : "false", !p ? (hist[0][1] ? "control shows the new count" : "control never shows the new count") : hist[p][2] ? "fails" : hist[p][1] ? "sometimes not yet read" : hist[0][1] ? "passes" : "no result");
   }
   fflush(stdout);
}
static void
c5(void)
{
   if (!r.indirect) raw_refuse(&r, "a launch that reads its counts from memory");
   tallies = raw_alloc(&r, 4096, RAW_READBACK); buffers();
   uint32_t spin = 64; double us = 0; /* make the launch take about 1 ms */
   for (int i = 0; i < 6; i++) { begin(); LAUNCH(TALLY, OLD * 64, 0, tallies.va, spin); word(bw.strong_memory); end(&q, false, 0); const double t = raw_now(); go(); us = (raw_now() - t) * 1e6; if (i > 2) { spin = spin * 1000 / us; if (spin < 1) spin = 1; } }
   for (uint32_t pass = 0; pass < passes(PASSES); pass++) { new_args(); c5_gpu_overwrites(pass, spin, us); c5_cpu_overwrites(pass, spin); }
   /* What must stand between writing the arguments and launching from them? The launch has used the old ones before. */
   const uint32_t words[] = {0, bw.weak, bw.strong, bw.strong_memory}; static const char *const names[] = {"write args, launch", "write args, weak, launch", "write args, strong, launch", "write args, memory, launch"};
   for (uint32_t pass = 0; pass < passes(PASSES); pass++) for (uint32_t k = 0; k < stores(); k++) {
      if (!k) new_args();
      struct count c[4]; for (int i = 0; i < 4; i++) c[i] = (struct count){.name = names[i], .role = i ? VARIANT : ORDER_CONTROL};
      const double end_at = raw_now() + 3.0 / PASSES;
      while (c[0].rounds < ROUNDS / PASSES && raw_now() < end_at) for (int i = 0; i < 4; i++) {
         const uint64_t at = slot_va(turn++); const uint32_t a = tally(1), b = tally(2);
         begin(); set(at, 64); word(bw.strong_memory); end(&q, false, 0);
         begin(); count_groups(at, 1, 1); word(bw.strong); put(store[k], at, 1, 128, 1, 0); word(words[i]); count_groups(at, 2, 1); word(bw.strong_memory); end(&q, true, 0); go();
         const uint32_t first = tally(1) - a, second = tally(2) - b; tried(&c[i]); c[i].bad += second != 128 * 64; c[i].words += second == 64 * 64; c[i].other += first != 64 * 64 || (second != 128 * 64 && second != 64 * 64);
      }
      SETUP(setup, "\"mapping\":\"uncached\",\"store\":\"%s\",\"pass\":%u", k ? "coherent" : "plain", pass); report("C5 args need", setup, 12, c, 4, ORDER_CONTROL);
   }
}

/* ---- streamorder: do launches in one compute stream start in order (A_STREAM_ORDER)?
 * Launch A (`count`, spanning multiple waves across all cores) atomically increments mark[tid] at
 * entry on threadgroup 0 (tid 0..63) while its remaining threadgroups keep the CDM busy.
 * Launch B (`get`, 64 threads, spin=1) reads mark[0..63] with a plain load from a fresh uncached slice.
 * Reading 1 means A's threadgroup-0 entry atomic landed before B's load; reading 0 can reflect
 * either out-of-order start OR visibility delay (cross-die coherence / concurrent overlap) and
 * therefore requires human inspection rather than proving out-of-order start.
 * Same-kind failing controls with zero artificial head start:
 *   - "two queues, concurrent": exact same Launch A on q1 and Launch B on q2, released together
 *     from a shared gate syncobj with alternating submission order (single-die chips only).
 *   - "b, a": exact same Launch B immediately before Launch A in one packet (0 launches head start).
 * Reference: "a, strong, b" places a strong barrier between A and B and must have 0 wrong rounds.
 * Uses no indirect dispatch, so it runs on G13-G18 (including M3/G15). ---- */
static void
stream_order(void)
{
   enum { CHECK = 64, SLOTS_SO = 16, PAIRS_SO = 4, SO_PASSES = 6 };
   buffers();
   const char *const cnt = r.info.gpu_generation == 13 && r.info.gpu_variant != 'G' ? "count_g13x" : "count";
   uint32_t a_threads = r.info.num_cores_total * 512;
   if (a_threads < 16384) a_threads = 16384;
   if (a_threads > 65536) a_threads = 65536;
   const uint64_t slot_bytes = (uint64_t)a_threads * 4;
   const uint32_t brief = spins(crowd(), 150);
   const bool use_two = r.info.num_dies == 1 && two_queues();
   const uint32_t gate_spin = use_two ? spins(64, 150) : 1;
   struct raw_queue *const q1 = use_two ? first : &q;
   enum kind { TWO_Q, REV, DIRECT, CROWD, FOUR_PAIRS, REF };
   const struct { const char *name; enum role role; enum kind kind; } v[] = {
      {"two queues, concurrent", ORDER_CONTROL, TWO_Q},
      {"b, a", ORDER_CONTROL, REV},
      {"a, b", VARIANT, DIRECT},
      {"crowd, a, b", VARIANT, CROWD},
      {"a, b (4 pairs)", VARIANT, FOUR_PAIRS},
      {"a, strong, b", REFERENCE, REF},
   };
   for (uint32_t pass = 0; pass < passes(SO_PASSES); pass++) {
      struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
      const double stop = raw_now() + 0.5;
      uint32_t flip = 0;
      while (c[REV].rounds < ROUNDS / 4 && raw_now() < stop) for (uint32_t i = 0; i < N(v); i++) {
         if (v[i].kind == TWO_Q && !use_two) continue;
         if (v[i].kind == FOUR_PAIRS) {
            uint64_t at[PAIRS_SO];
            for (uint32_t j = 0; j < PAIRS_SO; j++) {
               const uint32_t sl = turn++ % SLOTS_SO;
               at[j] = maps[0].a.va + sl * slot_bytes;
               memset((char *)maps[0].a.cpu + sl * slot_bytes, 0, CHECK * 4);
            }
            memset(out.cpu, 0xaa, PAIRS_SO * CHECK * 4);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            begin();
            for (uint32_t j = 0; j < PAIRS_SO; j++) {
               LAUNCH(cnt, a_threads, 0, at[j], a_threads, a_threads);
               word(0);
               LAUNCH(GET, CHECK, 0, at[j], out.va + j * CHECK * 4, 1, 1 | (uint64_t)(CHECK - 1) << 32);
               if (j + 1 < PAIRS_SO) word(0);
            }
            word(bw.strong_memory); end(q1, false, 0); check(raw_kick(q1)); done(q1);
            uint32_t zeros = 0, other = 0;
            const uint32_t *o = out.cpu;
            for (uint32_t j = 0; j < PAIRS_SO; j++) for (uint32_t t = 0; t < CHECK; t++) {
               const uint32_t got = o[j * CHECK + t] ^ t;
               zeros += got == 0; other += got > 1;
            }
            tried(&c[i]); c[i].bad += (zeros || other) != 0; c[i].words += zeros; c[i].other += other;
            continue;
         }
         const uint32_t sl = turn++ % SLOTS_SO;
         const uint64_t at = maps[0].a.va + sl * slot_bytes;
         memset((char *)maps[0].a.cpu + sl * slot_bytes, 0, CHECK * 4);
         memset(out.cpu, 0xaa, CHECK * 4);
         __atomic_thread_fence(__ATOMIC_SEQ_CST);
         if (v[i].kind == TWO_Q) {
            begin(); put(PUT, trash.va, 64, 1, gate_spin, 0); word(bw.strong_memory); end(&q, false, 0); check(raw_kick(&q));
            begin(); LAUNCH(cnt, a_threads, 0, at, a_threads, a_threads); word(bw.strong_memory); end(q1, false, 0);
            begin(); LAUNCH(GET, CHECK, 0, at, out.va, 1, 1 | (uint64_t)(CHECK - 1) << 32); word(bw.strong_memory); end(second, false, 0);
            if (flip++ & 1) { check(raw_kick_after(second, &q)); check(raw_kick_after(q1, &q)); }
            else { check(raw_kick_after(q1, &q)); check(raw_kick_after(second, &q)); }
            check(raw_wait(&q, 10)); check(raw_wait(q1, 10)); done(second);
         } else {
            begin();
            if (v[i].kind == REV) {
               LAUNCH(GET, CHECK, 0, at, out.va, 1, 1 | (uint64_t)(CHECK - 1) << 32);
               word(0);
               LAUNCH(cnt, a_threads, 0, at, a_threads, a_threads);
            } else if (v[i].kind == DIRECT) {
               LAUNCH(cnt, a_threads, 0, at, a_threads, a_threads);
               word(0);
               LAUNCH(GET, CHECK, 0, at, out.va, 1, 1 | (uint64_t)(CHECK - 1) << 32);
            } else if (v[i].kind == CROWD) {
               crowd_for(brief);
               word(0);
               LAUNCH(cnt, a_threads, 0, at, a_threads, a_threads);
               word(0);
               LAUNCH(GET, CHECK, 0, at, out.va, 1, 1 | (uint64_t)(CHECK - 1) << 32);
            } else {
               LAUNCH(cnt, a_threads, 0, at, a_threads, a_threads);
               word(bw.strong);
               LAUNCH(GET, CHECK, 0, at, out.va, 1, 1 | (uint64_t)(CHECK - 1) << 32);
            }
            word(bw.strong_memory); end(q1, false, 0); check(raw_kick(q1)); done(q1);
         }
         uint32_t zeros = 0, other = 0;
         const uint32_t *o = out.cpu;
         for (uint32_t t = 0; t < CHECK; t++) {
            const uint32_t got = o[t] ^ t;
            zeros += got == 0; other += got > 1;
         }
         tried(&c[i]); c[i].bad += (zeros || other) != 0; c[i].words += zeros; c[i].other += other;
      }
      SETUP(setup, "\"mapping\":\"uncached\",\"threads\":%u,\"pass\":%u", a_threads, pass);
      report("stream order", setup, (uint64_t)CHECK * 4, c, N(v), ORDER_CONTROL);
   }
}

/* ---- C5far: arguments written by an earlier packet or another queue, or through another address. The reader has used the old counts
 * through its own address in the same round. ---- */
static void
c5_far(void)
{
   if (!r.indirect) raw_refuse(&r, "a launch that reads its counts from memory");
   if (!args.va) { args = raw_alloc(&r, SLOTS * 1024, RAW_DATA); tallies = raw_alloc(&r, 4096, RAW_READBACK); }
   for (uint32_t i = 0; i < SLOTS; i++) for (uint32_t k = 0; k < 3; k++) ((uint32_t *)args.cpu)[i * 256 + k] = 1;
   const struct raw_mem again = raw_alias(&r, &args, 0); two_queues(); enum from { PACKET, EARLIER, QUEUE };
   const struct { const char *name; enum role role; enum from from; uint32_t word; bool alias; } v[] = {{"write args, launch", ORDER_CONTROL, PACKET, 0}, {"write args, weak, launch alias", VARIANT, PACKET, bw.weak, true}, {"write args, strong, launch alias", VARIANT, PACKET, bw.strong, true}, {"write args, memory, launch alias", REFERENCE, PACKET, bw.strong_memory, true},
      {"write args -> launch", VARIANT, EARLIER, 0}, {"write args weak -> launch", VARIANT, EARLIER, bw.weak}, {"write args memory -> launch", VARIANT, EARLIER, bw.strong_memory}, {"write args -> launch alias", VISIBILITY_CONTROL, EARLIER, 0, true},
      {"write args => launch on another queue", VARIANT, QUEUE, 0}, {"write args memory => launch on another queue", VARIANT, QUEUE, bw.strong_memory}, {"write args => launch alias on another queue", VISIBILITY_CONTROL, QUEUE, 0, true}};
   const uint32_t flag = early_end() ? DRM_AURORA_COMPUTE_VISIBLE_COMPLETION : 0;
   for (int pass = 0; pass < 4; pass++) for (uint32_t k = 0; k < stores(); k++) {
      struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
      const double stop = raw_now() + share(1);
      while (c[0].rounds < ROUNDS && raw_now() < stop) for (uint32_t i = 0; i < N(v); i++) {
         const uint64_t at = slot_va(turn++), rd = v[i].alias ? at - args.va + again.va : at; const uint32_t a = tally(1), b = tally(2);
         begin(); set(at, 64); word(bw.strong_memory); end(second, false, 0); begin(); count_groups(rd, 1, 1); word(v[i].from == QUEUE ? 0 : bw.strong);
         if (v[i].from == QUEUE) { end(second, true, 0); check(raw_kick(second)); begin(); }
         put(store[k], at, 1, 128, 1, 0); word(v[i].word); if (v[i].from == EARLIER) { end(second, true, 0); begin(); } else if (v[i].from == QUEUE) { end(first, false, flag); check(raw_kick_after(first, second)); begin(); }
         count_groups(rd, 2, 1); word(bw.strong_memory); end(second, true, 0);
         if (v[i].from == QUEUE) { check(raw_kick_after(second, first)); check(raw_wait(first, 10)); } else check(raw_kick(second));
         done(second); const uint32_t before = tally(1) - a, after = tally(2) - b; tried(&c[i]); c[i].bad += after != 128 * 64; c[i].words += after == 64 * 64; c[i].other += before != 64 * 64 || (after != 128 * 64 && after != 64 * 64);
      }
      SETUP(setup, "\"mapping\":\"uncached\",\"store\":\"%s\",\"visible_completion\":%s", k ? "coherent" : "plain", flag ? "true" : "false"); report("C5 far", setup, 12, c, N(v), VISIBILITY_CONTROL);
   }
}

/* Two words between weak (flags 0) and strong (flags 5): each sets one of bits 10 to 12, where strong sets two. Known to run on the
 * M5 generation only, so they are not tried elsewhere. Words that end in flags 1 were seen to fail between queues on an M5 Pro. */
enum { FLAGS_1 = 0x60001160, FLAGS_2 = 0x60000960 };
static bool between_words(void) { return r.agx3 && r.info.hal_generation == 300; }

/* ---- C6: another queue. Warm on queue 2, write on queue 1, read on queue 2, each waiting for the one before. ---- */
static void
c6(void)
{
   buffers(); two_queues();
   const struct { const char *name; enum role role; bool wait, alias; uint32_t tail; } v[] = {{"write memory, read without waiting", ORDER_CONTROL, false, false, bw.strong_memory}, {"write -> read alias", VISIBILITY_CONTROL, true, true, 0}, {"write strong -> read alias", VARIANT, true, true, bw.strong},
      {"write -> read", VARIANT, true, false, 0}, {"write weak -> read", VARIANT, true, false, bw.weak}, {"write strong -> read", VARIANT, true, false, bw.strong}, {"write memory -> read", VARIANT, true, false, bw.strong_memory}, {"write flags 1 -> read", VARIANT, true, false, FLAGS_1}, {"write flags 2 -> read", VARIANT, true, false, FLAGS_2}};
   const uint32_t n = N(v) - (between_words() ? 0 : 2); const bool can_flag = early_end(); static const uint32_t kib[] = {16, 256, 1024};
   for (int flag = first_flag(); flag <= can_flag; flag++) for (uint32_t z = 0; z < N(kib); z++) for (int m = 0; m < 2; m++) for (uint32_t k = 0; k < stores(); k++) {
      struct count c[N(v)]; for (uint32_t i = 0; i < n; i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
      const uint32_t words = kib[z] * 256; const double stop = raw_now() + share(1.5);
      while (c[0].rounds < ROUNDS && raw_now() < stop) for (uint32_t i = 0; i < n; i++) {
         const uint32_t value = next_value(); const uint64_t w = maps[m].a.va, rd = v[i].alias ? maps[m].b.va : w;
         begin(); get(rd, words, trash.va); end(second, false, 0); check(raw_kick(second));
         begin(); put(store[k], w, words, value, kib[z] > 256 ? 4 : 32, 1); word(v[i].tail); end(first, false, flag ? DRM_AURORA_COMPUTE_VISIBLE_COMPLETION : 0); check(raw_kick_after(first, second));
         begin(); get(rd, words, out.va); word(bw.strong_memory); end(second, true, 0); check(raw_kick_after(second, v[i].wait ? first : NULL));
         check(raw_wait(first, 10)); done(second); look(&c[i], out.cpu, words, value);
      }
      SETUP(setup, "\"mapping\":\"%s\",\"store\":\"%s\",\"visible_completion\":%s", maps[m].name, k ? "coherent" : "plain", flag ? "true" : "false"); report("C6", setup, kib[z] << 10, c, n, VISIBILITY_CONTROL);
   }
}

/* ---- C6image: as C6, with a texture reader beside the buffer reader and up to 16 MB. The writer does not spin, so its last words are
 * written just before it ends, and a reader that is let go too early has much to miss. ---- */
static void
c6_image(void)
{
   buffers(); two_queues(); enum { MOST = 2048 }; const bool can_flag = early_end();
   const struct { const char *name; enum role role; bool image, wait, alias; uint32_t tail; } v[] = {{"write memory, read without waiting", ORDER_CONTROL, false, false, false, bw.strong_memory}, {"write memory, texture read without waiting", ORDER_CONTROL, true, false, false, bw.strong_memory},
      {"write -> read alias", VISIBILITY_CONTROL, false, true, true, 0}, {"write -> texture read alias", VISIBILITY_CONTROL, true, true, true, 0}, {"write -> read", VARIANT, false, true, false, 0}, {"write weak -> read", VARIANT, false, true, false, bw.weak}, {"write strong -> read", VARIANT, false, true, false, bw.strong}, {"write memory -> read", VARIANT, false, true, false, bw.strong_memory},
      {"write -> texture read", VARIANT, true, true, false, 0}, {"write weak -> texture read", VARIANT, true, true, false, bw.weak}, {"write strong -> texture read", VARIANT, true, true, false, bw.strong}, {"write memory -> texture read", VARIANT, true, true, false, bw.strong_memory},
      {"write flags 1 -> read", VARIANT, false, true, false, FLAGS_1}, {"write flags 2 -> read", VARIANT, false, true, false, FLAGS_2}, {"write flags 1 -> texture read", VARIANT, true, true, false, FLAGS_1}, {"write flags 2 -> texture read", VARIANT, true, true, false, FLAGS_2}};
   const uint32_t n = N(v) - (between_words() ? 0 : 4); static uint32_t plain[MOST * MOST];
   for (uint32_t side = 128; side <= MOST; side *= 4) for (int m = 0; m < 2; m++) for (int flag = first_flag(); flag <= can_flag; flag++) { /* 64 KB, 1 MB, 16 MB */
      const uint32_t words = side * side; const uint32_t grid[3] = {side, side, 1}, local[3] = {8, 8, 1}; struct program look_at[2], warm[2];
      for (int a = 0; a < 2; a++) { const uint64_t from = a ? maps[m].b.va : maps[m].a.va; look_at[a] = texture_reader(side, from, out.va); warm[a] = texture_reader(side, from, trash.va); }
      for (uint32_t k = 0; k < stores(); k++) {
         struct count c[N(v)]; for (uint32_t i = 0; i < n; i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
         const double stop = raw_now() + share(side == MOST ? 4 : 1.5);
         while (c[0].rounds < ROUNDS && raw_now() < stop) for (uint32_t i = 0; i < n; i++) {
            if (v[i].image && !can_sample()) continue;
            const uint32_t value = next_value(); const uint64_t w = maps[m].a.va, rd = v[i].alias ? maps[m].b.va : w;
            begin(); if (v[i].image) launch_grid(&warm[v[i].alias], grid, local, 0); else get(rd, words, trash.va); end(second, false, 0); check(raw_kick(second));
            begin(); put(store[k], w, words, value, 1, 1); word(v[i].tail); end(first, false, flag ? DRM_AURORA_COMPUTE_VISIBLE_COMPLETION : 0); check(raw_kick_after(first, second));
            begin(); if (v[i].image) launch_grid(&look_at[v[i].alias], grid, local, 0); else get(rd, words, out.va); word(bw.strong_memory); end(second, true, 0); check(raw_kick_after(second, v[i].wait ? first : NULL));
            check(raw_wait(first, 10)); done(second); const uint32_t *o = out.cpu; if (v[i].image) { for (uint32_t p = 0; p < words; p++) plain[p] = o[p] ^ p; o = plain; } look(&c[i], o, words, value);
         }
         SETUP(setup, "\"mapping\":\"%s\",\"store\":\"%s\",\"visible_completion\":%s", maps[m].name, k ? "coherent" : "plain", flag ? "true" : "false"); report("C6 image", setup, words * 4ull, c, n, VISIBILITY_CONTROL);
      }
   }
}

/* ---- C4same: the same address, by word. A GPU with several clusters or dies may have several caches that every word has to reach; words with
 * bit 4 write out to memory. 0x160 does not have it, 0x170 does. The writer is slow, or 40 cores are done before the reader starts and the control never fails. ---- */
static void
c4_same(void)
{
   const uint32_t agx2 = 3u << 29; const struct chain v2[] = {{"write read", ORDER_CONTROL, ONE_PACKET, false, 0, 0}, {"write 0x160 read", VARIANT, ONE_PACKET, false, agx2 | 0x160, 0}, {"write weak read", VARIANT, ONE_PACKET, false, bw.weak, 0},
      {"write strong read", VARIANT, ONE_PACKET, false, bw.strong, 0}, {"write memory read", REFERENCE, ONE_PACKET, false, bw.strong_memory, 0}, {"write -> read", VARIANT, PACKETS, false, 0, 0}, {"write weak -> read", VARIANT, PACKETS, false, bw.weak, 0},
      {"write strong -> read", VARIANT, PACKETS, false, bw.strong, 0}, {"write memory -> read", REFERENCE, PACKETS, false, bw.strong_memory, 0}};
   struct chain v3[N(v2) - 1]; for (uint32_t i = 0; i < N(v3); i++) v3[i] = v2[i ? i + 1 : 0];
   const bool hand = HAND_WORDS && !r.agx3; writer_spin = 128;
   for (uint32_t pass = 0; pass < 4; pass++) for (uint32_t i = 0; i < N(sizes); i++) if (!pass || sizes[i].bytes < 4 << 20) chains("C4 same", hand ? v2 : v3, hand ? N(v2) : N(v3), ORDER_CONTROL, sizes[i].bytes, sizes[i].batch, 0.25, pass * sizes[i].bytes);
   writer_spin = 1;
}

/* ---- C4weak: rare failures of a weak word come in clusters, so many short passes at 1 MB, each in other memory. Read by a launch through
 * a second address, with and without a load through it just before; and by the CPU after the fence. ---- */
static void
c4_weak(void)
{
   enum { PLACES = 60, BATCH = 8 }; const uint32_t bytes = 1 << 20, words = bytes / 4; buffers(); struct raw_mem a = raw_alloc_mapped(&r, (uint64_t)PLACES * bytes, 0, 0), b = raw_alias(&r, &a, 0);
   const struct { const char *name; enum role role; uint32_t word; bool cold, cpu; } v[] = {{"write read alias", ORDER_CONTROL, 0}, {"write weak read alias", VARIANT, bw.weak}, {"write weak read alias, not loaded before", VARIANT, bw.weak, true}, {"write strong read alias", VARIANT, bw.strong}, {"write strong read alias, not loaded before", VARIANT, bw.strong, true},
      {"write, CPU reads", VISIBILITY_CONTROL, 0, true, true}, {"write weak, CPU reads", VARIANT, bw.weak, true, true}, {"write strong, CPU reads", VARIANT, bw.strong, true, true}};
   static uint32_t copy[1 << 18];
   for (uint32_t p = 0; p < PLACES; p++) {
      struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
      const uint64_t w = a.va + (uint64_t)p * bytes, rd = b.va + (uint64_t)p * bytes; const double stop = raw_now() + 0.2; uint32_t *seen = (uint32_t *)((char *)a.cpu + (uint64_t)p * bytes);
      do for (uint32_t i = 0; i < N(v); i++) {
         uint32_t value[BATCH];
         for (uint32_t j = 0; j < BATCH; j++) {
            begin(); if (!v[i].cold) { get(rd, words, trash.va); word(bw.strong); }
            put(PUT, w, words, value[j] = next_value(), 1, 1); word(v[i].word);
            if (!v[i].cpu) { get(rd, words, out.va + j * bytes); word(bw.strong_memory); } end(&q, true, 0);
         }
         check(raw_kick(&q)); check(raw_wait(&q, 10)); __atomic_thread_fence(__ATOMIC_SEQ_CST);
         if (v[i].cpu) { memcpy(copy, seen, bytes); for (uint32_t x = 0; x < words; x++) copy[x] ^= x; look(&c[i], copy, words, value[BATCH - 1]); }
         done(&q); if (!v[i].cpu) for (uint32_t j = 0; j < BATCH; j++) look(&c[i], (uint32_t *)((char *)out.cpu + j * bytes), words, value[j]);
      } while (raw_now() < stop);
      SETUP(setup, "\"mapping\":\"uncached\",\"store\":\"plain\",\"pass\":%u", p); report("C4 weak", setup, bytes, c, N(v), ORDER_CONTROL);
   }
}

/* ---- C4halves: who removes the old copies? Both addresses are loaded, then the even words are written through one and the odd words through
 * the other. After the word all words are read through the first. Old odd words: the word wrote out what it had, but left this copy, which no
 * data arrived for. The CPU looks too: old words there mean that a copy was written out whole. ---- */
static void
c4_halves(void)
{
   buffers(); const struct { const char *name; enum role role; uint32_t word[2]; } v[] = {{"weak", VISIBILITY_CONTROL, {bw.weak}}, {"strong", VISIBILITY_CONTROL, {bw.strong}}, {"memory", VARIANT, {bw.strong_memory}}, {"memory twice", VARIANT, {bw.strong_memory, bw.strong_memory}}, {"memory, strong", VARIANT, {bw.strong_memory, bw.strong}}};
   static const char *const part[] = {"half written through the reader's address", "half written through the other address", "seen by the CPU"}; static char names[N(v) * 3][80];
   for (uint32_t pass = 0; pass < 3; pass++) for (uint32_t bytes = 16 << 10; bytes <= 1 << 20; bytes *= 4) for (int m = 0; m < 2; m++) for (uint32_t k = 0; k < stores(); k++) {
      struct count c[N(v) * 3]; for (uint32_t i = 0; i < N(c); i++) { snprintf(names[i], sizeof(*names), "%s: %s", v[i / 3].name, part[i % 3]); c[i] = (struct count){.name = names[i], .role = i % 3 == 1 ? v[i / 3].role : VARIANT}; }
      const uint32_t words = bytes / 4; const uint64_t at = (uint64_t)pass * bytes, a = maps[m].a.va + at, b = maps[m].b.va + at; const double stop = raw_now() + 0.25; const uint32_t *cpu = (uint32_t *)((char *)maps[m].a.cpu + at); static uint32_t copy[1 << 18];
      while (c[0].rounds < ROUNDS && raw_now() < stop) for (uint32_t i = 0; i < N(v); i++) {
         const uint32_t even = next_value(), odd = next_value(); begin(); get(b, words, trash.va); get(a, words, trash.va); word(bw.strong);
         put(store[k], a, words / 2, even, 1, 2); put(store[k], b + 4, words / 2, odd, 1, 2); for (int j = 0; j < 2; j++) word(v[i].word[j]);
         get(a, words, out.va); word(bw.strong_memory); end(&q, false, 0); go(); const uint32_t *o = out.cpu; uint32_t bad[3] = {0}; memcpy(copy, cpu, bytes);
         for (uint32_t x = 0; x < words; x++) { bad[x & 1] += o[x] != (x & 1 ? odd ^ 1 : even); bad[2] += (copy[x] ^ x) != (x & 1 ? odd ^ 1 : even); } /* GET keeps odd thread numbers odd */
         for (int j = 0; j < 3; j++) { struct count *n = &c[i * 3 + j]; tried(n); n->bad += bad[j] != 0; n->words += bad[j]; }
      }
      SETUP(setup, "\"mapping\":\"%s\",\"store\":\"%s\",\"pass\":%u", maps[m].name, k ? "coherent" : "plain", pass); report("C4 halves", setup, bytes, c, N(c), VISIBILITY_CONTROL);
   }
}

/* ---- C1beside: another queue loads the second address all the time, also while the word at the end of the writer's packet does its work.
 * If the word drops copies before it writes out, the other queue can fetch the old data in between. Only rounds in which the other queue
 * was still loading at the end count. "The words between": the writer has the even words, the other queue loads only odd ones and the reader
 * only even ones, so no word is written and read at the same time; what they share is cache lines. ---- */
static void get_half(uint64_t from, uint32_t words, uint64_t to) { LAUNCH(GET, words / 2, 0, from, to, 1, (uint32_t)(2u * FACTOR) | (uint64_t)(words - 1) << 32); } /* every second word, xor its place counted from there */
static void
c1_beside(void)
{
   buffers(); two_queues(); enum { CHAIN = 4, LOADERS = 16 }; enum loads { NOTHING, HALF, ALIAS, SAME, OTHER, BETWEEN }; const uint32_t mem = bw.strong_memory;
   const struct { const char *name; enum role role; enum loads loads; bool inside, same; uint32_t word[2], head; } v[] = {{"write strong -> read alias", VISIBILITY_CONTROL, ALIAS, false, false, {bw.strong}}, {"write memory -> read alias", VARIANT, ALIAS, false, false, {mem}}, {"write memory read alias, one packet", VARIANT, ALIAS, true, false, {mem}},
      {"write memory -> read alias, nothing beside", REFERENCE, NOTHING, false, false, {mem}}, {"write memory, memory -> read alias", VARIANT, ALIAS, false, false, {mem, mem}}, {"write memory -> memory, read alias", VARIANT, ALIAS, false, false, {mem}, mem}, {"write memory -> read alias, other memory loaded beside", VARIANT, OTHER, false, false, {mem}},
      {"write strong -> read, same address loaded beside", VARIANT, SAME, false, true, {bw.strong}}, {"write strong -> read alias, the words between loaded beside", VISIBILITY_CONTROL, BETWEEN, false, false, {bw.strong}}, {"write memory -> read alias, the words between loaded beside", VARIANT, BETWEEN, false, false, {mem}},
      {"write memory -> read alias, every second word, nothing beside", REFERENCE, HALF, false, false, {mem}}, {"write memory, memory -> read alias, the words between loaded beside", VARIANT, BETWEEN, false, false, {mem, mem}}, {"write memory -> memory, read alias, the words between loaded beside", VARIANT, BETWEEN, false, false, {mem}, mem},
      {"write strong -> read, the words between loaded beside", VARIANT, BETWEEN, false, true, {bw.strong}}};
   for (uint32_t pass = 0; pass < 3; pass++) for (uint32_t bytes = 16 << 10; bytes <= 1 << 20; bytes *= 4) for (uint32_t k = 0; k < stores(); k++) {
      struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
      const uint32_t words = bytes / 4; const uint64_t at = (uint64_t)pass * bytes, a = maps[0].a.va + at, b = maps[0].b.va + at; static uint32_t loads[N(sizes)]; uint32_t *l_ = &loads[bytes >> 16 ? bytes >> 18 ? bytes >> 20 ? 3 : 2 : 1 : 0], dropped = 0; if (!*l_) *l_ = 4; const double stop = raw_now() + 1.2;
      while (c[3].rounds < ROUNDS && raw_now() < stop) for (uint32_t i = 0; i < N(v); i++) {
         uint32_t value[CHAIN]; const bool half = v[i].loads == BETWEEN || v[i].loads == HALF, loaded = v[i].loads > HALF; const uint64_t rd = v[i].same ? a : b; const uint32_t n = half ? words / 2 : words;
         if (loaded) {
            for (int l = 0; l < LOADERS; l++) { begin(); for (uint32_t j = 0; j < *l_ * (half ? 2 : 1); j++) if (half) get_half(b + 4, words, trash.va); else get(v[i].loads == ALIAS ? b : v[i].loads == SAME ? a : maps[1].a.va, words, trash.va); end(second, l != 0, 0); }
            check(raw_kick(second));
         }
         for (uint32_t j = 0; j < CHAIN; j++) {
            begin(); get(rd, words, trash.va + (8 << 20)); end(first, j != 0, 0); begin(); put(store[k], a, n, value[j] = next_value(), 1, half ? 2 : 1); word(v[i].word[0]); word(v[i].word[1]); if (!v[i].inside) { end(first, true, 0); begin(); word(v[i].head); }
            if (half) get_half(rd, words, out.va + j * bytes); else get(rd, words, out.va + j * bytes); word(mem); end(first, true, 0);
         }
         check(raw_kick(first)); check(raw_wait(first, 10)); const bool beside = !loaded || running(second); done(first); if (loaded) done(second);
         if (!beside) { dropped++; counted = true; if (*l_ < 128) *l_ *= 2; continue; }
         for (uint32_t j = 0; j < CHAIN; j++) look(&c[i], (uint32_t *)((char *)out.cpu + j * bytes), n, value[j]);
      }
      SETUP(setup, "\"mapping\":\"uncached\",\"store\":\"%s\",\"pass\":%u,\"loads_per_packet\":%u,\"kicks_not_beside\":%u", k ? "coherent" : "plain", pass, *l_, dropped); report("C1 beside", setup, bytes, c, N(v), VISIBILITY_CONTROL);
   }
}

/* ---- C1chain: the word is in the reader's packet, behind a launch, with 0 to 5 packets that touch other memory after the writer's. Does it reach
 * the writer's packet? The second kind of row counts the wrong rounds by the place of the chain in its kick. ---- */
static void
c1_chain(void)
{
   enum { MOST = 16, BETWEEN = 6, CASES = BETWEEN + 3 }; buffers(); static char names[CASES][80]; const uint32_t tail = bw.weak == NO_SUCH_WORD ? bw.strong : 0; /* the least that the chip has */
   for (uint32_t i = 0; i < N(sizes); i++) {
      const uint64_t bytes = sizes[i].bytes; const uint32_t words = bytes / 4, batch = MAX_LEN / bytes < MOST ? MAX_LEN / bytes : MOST; struct count c[CASES]; uint32_t wrong[CASES][MOST] = {{0}}, kicks[CASES] = {0};
      for (uint32_t n = 0; n < CASES; n++) { snprintf(names[n], sizeof(*names), n < BETWEEN ? "write -> %u packets -> launch, memory, read alias" : n == BETWEEN ? "write -> launch, strong, read alias" : n == BETWEEN + 1 ? "write memory -> launch, strong, read alias" : "write -> launch, memory, read alias, each chain in its own memory", n); c[n] = (struct count){.name = names[n], .role = n < BETWEEN || n == BETWEEN + 2 ? VARIANT : n == BETWEEN ? VISIBILITY_CONTROL : REFERENCE}; }
      const double stop = raw_now() + 2.5;
      while (c[0].rounds < 4 * ROUNDS && raw_now() < stop) for (uint32_t n = 0; n < CASES; n++) {
         uint32_t value[MOST]; const uint32_t between = n < BETWEEN ? n : 0;
         for (uint32_t j = 0; j < batch; j++) {
            const uint64_t at = n == BETWEEN + 2 ? j * bytes : 0;
            begin(); get(maps[0].b.va + at, words, trash.va); end(&q, j != 0, 0); begin(); put(PUT, maps[0].a.va + at, words, value[j] = next_value(), 1, 1); word(n == BETWEEN + 1 ? bw.strong_memory : tail); end(&q, true, 0);
            for (uint32_t b = 0; b < between; b++) { begin(); put(PUT, trash.va, 4096, 1, 1, 1); end(&q, true, 0); }
            begin(); put(PUT, trash.va, 4096, 1, 1, 1); word(n < BETWEEN || n == BETWEEN + 2 ? bw.strong_memory : bw.strong); get(maps[0].b.va + at, words, out.va + j * bytes); word(bw.strong_memory); end(&q, true, 0);
         }
         go(); kicks[n]++; turn++; /* or a chain with memory of its own would write what the kick before left there, and old words could not be told */
         for (uint32_t j = 0; j < batch; j++) { const uint64_t before = c[n].bad; look(&c[n], (uint32_t *)((char *)out.cpu + j * bytes), words, value[j]); wrong[n][j] += c[n].bad != before; }
      }
      SETUP(setup, "\"mapping\":\"uncached\",\"store\":\"plain\",\"chains_per_kick\":%u,\"writer_ends_with\":\"%s\"", batch, tail ? "strong word" : "nothing"); report("C1 chain", setup, bytes, c, CASES, VISIBILITY_CONTROL);
      for (uint32_t n = 0; n < CASES; n++) {
         printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"C1 chain places\",\"case\":\"%s\",\"bytes\":%llu,\"kicks\":%u,\"wrong_by_place\":[", kernel, r.info.gpu_generation, r.info.gpu_variant, names[n], (unsigned long long)bytes, kicks[n]);
         for (uint32_t j = 0; j < batch; j++) printf("%s%u", j ? "," : "", wrong[n][j]);
         printf("]}\n");
      }
   }
}

/* ---- CPUwrites: a launch loads a buffer, the CPU stores new values, a later launch loads it again. Between packets the CPU waits for the first
 * one, while another queue keeps the GPU busy. The control does it inside one packet: a long launch between the two loads gives the CPU
 * its time, and rounds in which it took more than half of that do not count. ---- */
static void
cpu_writes(void)
{
   enum { PLACES = 4 }; buffers(); two_queues(); const double long_us = 3000; const uint32_t few = r.info.num_cores_total * 256, spin = spins(crowd(), long_us), busy = spins(few, 8000);
   const struct { const char *name; enum role role; bool inside, idle, image; uint32_t word; } v[] = {{"read, CPU writes, read, one packet", VISIBILITY_CONTROL, true}, {"read, CPU writes, weak, read, one packet", VARIANT, true, false, false, bw.weak}, {"read, CPU writes, strong, read, one packet", VARIANT, true, false, false, bw.strong}, {"read, CPU writes, memory, read, one packet", VARIANT, true, false, false, bw.strong_memory},
      {"read -> CPU writes -> read", VARIANT}, {"read -> CPU writes -> weak, read", VARIANT, false, false, false, bw.weak}, {"read -> CPU writes -> strong, read", VARIANT, false, false, false, bw.strong}, {"read -> CPU writes -> memory, read", VARIANT, false, false, false, bw.strong_memory}, {"read -> CPU writes -> texture read", VARIANT, false, false, true},
      {"read -> idle, CPU writes -> read", REFERENCE, false, true}};
   static uint32_t text[512 * 512], plain[512 * 512];
   for (uint32_t pass = 0; pass < PLACES; pass++) for (uint32_t side = 64; side <= 512; side *= 2) for (int m = 0; m < 2; m++) {
      const uint32_t words = side * side, bytes = words * 4, grid[3] = {side, side, 1}, local[3] = {8, 8, 1}; const uint64_t at = (uint64_t)pass * bytes, a = maps[m].a.va + at; struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
      const struct program warm = texture_reader(side, a, trash.va), again = texture_reader(side, a, out.va); const double stop = raw_now() + share(0.5); uint32_t late = 0;
      while (c[0].rounds < ROUNDS && raw_now() < stop) for (uint32_t i = 0; i < N(v); i++) {
         if (v[i].image && !can_sample()) continue;
         const uint32_t value = next_value(); uint32_t *cpu = (uint32_t *)((char *)maps[m].a.cpu + at); for (uint32_t x = 0; x < words; x++) text[x] = x ^ value;
         const bool side_work = !v[i].inside && !v[i].idle; if (side_work) { begin(); put(PUT, trash.va + (8 << 20), few, 1, busy, 0); end(second, false, 0); check(raw_kick(second)); }
         const uint32_t keep = cs_used; begin(); if (v[i].image) launch_grid(&warm, grid, local, 0); else get(a, words, trash.va); bool good = true;
         if (v[i].inside) {
            crowd_for(spin); word(v[i].word); get(a, words, out.va); word(bw.strong_memory); end(first, false, 0); const double t = raw_now(); check(raw_kick(first)); usleep(300); memcpy(cpu, text, bytes); __atomic_thread_fence(__ATOMIC_SEQ_CST);
            good = (raw_now() - t) * 1e6 < long_us / 2; done(first);
         } else {
            end(first, false, 0); check(raw_kick(first)); done(first); if (v[i].idle) usleep(10000);
            memcpy(cpu, text, bytes); __atomic_thread_fence(__ATOMIC_SEQ_CST); cs_used = keep;
            begin(); word(v[i].word); if (v[i].image) launch_grid(&again, grid, local, 0); else get(a, words, out.va); word(bw.strong_memory); end(first, false, 0); check(raw_kick(first)); check(raw_wait(first, 10));
            if (side_work) { good = running(second); done(second); } done(first);
         }
         if (!good) { late++; counted = true; continue; }
         const uint32_t *o = out.cpu; if (v[i].image) { for (uint32_t x = 0; x < words; x++) plain[x] = o[x] ^ x; o = plain; } look(&c[i], o, words, value);
      }
      SETUP(setup, "\"mapping\":\"%s\",\"pass\":%u,\"rounds_dropped\":%u", maps[m].name, pass, late); report("CPU writes", setup, bytes, c, N(v), VISIBILITY_CONTROL);
   }
}

/* ---- atomics: a thread stores to a word and then adds to it with an atomic. A store that waits in the core's cache could arrive after the
 * atomic. strange_words: neither the right value nor the one without the atomic. ---- */
static void
atomics(void)
{
   enum { WORDS = 65536 }; buffers();
   for (uint32_t pass = 0; pass < 8; pass++) for (int m = 0; m < 2; m++) {
      struct count c[] = {{"load, add 1, store by two threads", ORDER_CONTROL, 0, 0, 0, 0}, {"store, atomic add", VARIANT, 0, 0, 0, 0}, {"coherent store, atomic add", VARIANT, 0, 0, 0, 0}}; const uint32_t n = r.agx3 ? 3 : 2; static uint32_t copy[WORDS];
      const uint64_t a = maps[m].a.va + pass * WORDS * 4; uint32_t *cpu = (uint32_t *)maps[m].a.cpu + pass * WORDS; const double stop = raw_now() + share(0.5);
      while (c[0].rounds < ROUNDS && raw_now() < stop) for (uint32_t i = 0; i < n; i++) {
         const uint32_t value = i ? 8 + 2 * (turn++ % VALUES) : 0, right = i ? value + 1 : 2, lost = i ? value : 1; uint32_t bad = 0, other = 0; const struct program p = prog(i == 0 ? "race" : i == 1 ? "bump" : "bump_coherent", i ? 2 : 1, (uint64_t[]){a, value});
         if (!i) { memset(cpu, 0, WORDS * 4); __atomic_thread_fence(__ATOMIC_SEQ_CST); }
         begin(); launch_grid(&p, (uint32_t[]){WORDS, i ? 1 : 2, 1}, (uint32_t[]){32, i ? 1 : 2, 1}, 0); word(bw.strong_memory); end(&q, false, 0); go(); memcpy(copy, cpu, WORDS * 4);
         for (uint32_t x = 0; x < WORDS; x++) { bad += copy[x] != right; other += copy[x] != right && copy[x] != lost; }
         tried(&c[i]); c[i].bad += bad != 0; c[i].words += bad; c[i].other += other;
      }
      SETUP(setup, "\"mapping\":\"%s\",\"pass\":%u", maps[m].name, pass); report("atomics", setup, WORDS * 4, c, n, ORDER_CONTROL);
   }
}

/* ---- C7: the CPU. Many packets in flight; compare as soon as the last is reported done, and again 2 ms later if wrong. ---- */
static void
c7(void)
{
   enum { MOST = 32 }; static const struct { const char *name; uint32_t prot, gem; } map[] = {{"uncached", 0, 0}, {"cached", DRM_AURORA_VM_PROT_CACHED, 0}, {"uncached, CPU cached", 0, DRM_AURORA_GEM_WRITEBACK}, {"cached, CPU cached", DRM_AURORA_VM_PROT_CACHED, DRM_AURORA_GEM_WRITEBACK}};
   const struct { const char *name; enum role role; uint32_t tail; } v[] = {{"compare without waiting", ORDER_CONTROL, bw.strong_memory}, {"write", VISIBILITY_CONTROL, 0}, {"write weak", VARIANT, bw.weak}, {"write strong", VARIANT, bw.strong}, {"write memory", VARIANT, bw.strong_memory}};
   for (uint32_t m = 0; m < N(map); m++) {
      struct raw_mem b = raw_alloc_mapped(&r, 4 << 20, map[m].prot, map[m].gem);
      for (uint32_t z = 0; z < 2; z++) for (uint32_t k = 0; k < stores(); k++) {
         const uint32_t words = z ? 65536 : 4096, packets = z ? 8 : MOST, look_at = map[m].gem ? packets : z ? 1 : 4; struct count c[N(v)]; uint64_t later = 0; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
         const double stop = raw_now() + share(2.5);
         while (c[0].rounds < ROUNDS && raw_now() < stop) for (uint32_t i = 0; i < N(v); i++) {
            const uint32_t value = 1 + turn++ % 4; uint64_t bad = 0, still = 0;
            for (uint32_t p = 0; p < packets; p++) { begin(); put(store[k], b.va + p * words * 4ull, words, value, 1, 1); word(v[i].tail); end(&q, false, 0); }
            check(raw_kick(&q)); if (v[i].role != ORDER_CONTROL) signalled(&q);
            for (int again = 0; again < 2; again++) {
               uint64_t wrong = 0; static uint32_t copy[65536]; /* the last packets only: the rest had time to settle */
               for (uint32_t p = packets; p-- > packets - look_at;) { __atomic_thread_fence(__ATOMIC_SEQ_CST); memcpy(copy, (uint32_t *)b.cpu + p * words, words * 4); for (uint32_t j = 0; j < words; j++) wrong += (copy[j] ^ j) != value; }
               if (again) still = wrong; else bad = wrong;
               if (!wrong) break;
               if (!again) { if (v[i].role == ORDER_CONTROL) done(&q); usleep(2000); }
            }
            done(&q);
            tried(&c[i]); c[i].bad += bad != 0; c[i].words += bad; if (still) { c[i].other += still; later++; }
         }
         SETUP(setup, "\"mapping\":\"%s\",\"store\":\"%s\",\"packets\":%u,\"rounds_wrong_after_2ms\":%llu", map[m].name, k ? "coherent" : "plain", packets, (unsigned long long)later); report("C7", setup, words * 4, c, N(v), VISIBILITY_CONTROL);
      }
   }
}

/* ---- C7inside: the CPU looks at several moments. While the packet still runs, long after the write in it has finished: what did the
 * word after the write publish? This is the control that C7 lacks. Then as soon as the end time shows up in memory, at the fence, and
 * 2 ms later. Then again with the write in a packet of its own and a long packet of the same queue behind it: the GPU has no reason
 * to tidy up when the first one ends. Only some words are read, because reading everything would give the caches time to settle.
 * Every fourth round looks again and again instead, and tells how long after the marker the write showed up ("C7 delay"). ---- */
static uint32_t /* looks at the last thread's words first, as they are written last, then at some anywhere */
wrong_words(const struct raw_mem *m, uint32_t words, uint32_t value)
{
   enum { LOOKS = 128, LAST = 64 }; uint32_t at[LOOKS], got[LOOKS], bad = 0; for (uint32_t i = 0; i < LOOKS; i++) at[i] = i < LAST ? words - 1 - i : ((uint32_t)rand() ^ (uint32_t)rand() << 15) % words;
   __atomic_thread_fence(__ATOMIC_SEQ_CST); for (uint32_t i = 0; i < LOOKS; i++) got[i] = ((const volatile uint32_t *)m->cpu)[at[i]];
   for (uint32_t i = 0; i < LOOKS; i++) bad += (got[i] ^ at[i]) != value;
   return bad;
}
static int by_size(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static void
wait_change(const volatile uint64_t *v, const char *what) { const double t = raw_now(); while (!*v && !ON_PAPER) if (raw_now() > t + 5) DIE("no %s", what); }
static void
c7_inside(void)
{
   static const struct { const char *name; uint32_t prot, gem; } map[] = {{"uncached", 0, 0}, {"cached, CPU cached", DRM_AURORA_VM_PROT_CACHED, DRM_AURORA_GEM_WRITEBACK}};
   enum { INSIDE, STAMP, FENCE, LATER, NEXT_STAMP, NEXT_FENCE, NEXT_LATER, MOMENTS, TAILS = 4, MOST = 512 }; static const char *const tail_name[] = {"write", "write weak", "write strong", "write memory"},
      *const moment[] = {"while the packet runs", "at the end time", "at the fence", "2 ms after the fence", "at the end time, more work queued", "at the fence, more work queued", "after all work"};
   const uint32_t tail[TAILS] = {0, bw.weak, bw.strong, bw.strong_memory}, few = r.info.num_cores_total * 256; two_queues(); struct raw_mem marker = raw_alloc(&r, RAW_PAGE, RAW_DATA), stamp = raw_alloc(&r, RAW_PAGE, RAW_READBACK); volatile uint64_t *seen = marker.cpu, *ended = stamp.cpu; static char names[TAILS * MOMENTS][64];
   struct drm_syncobj_create extra = {0}; if (ioctl(r.fd, DRM_IOCTL_SYNCOBJ_CREATE, &extra)) DIE("SYNCOBJ_CREATE");
   for (uint32_t m = 0; m < N(map); m++) {
      struct raw_mem b = raw_alloc_mapped(&r, 8 << 20, map[m].prot, map[m].gem);
      for (uint32_t bytes = 64 << 10; bytes <= b.size; bytes = bytes < 1 << 20 ? 1 << 20 : bytes * 8) {
         const uint32_t words = bytes / 4; double took = 0; for (int i = 0; i < 8; i++) { begin(); put(PUT, b.va, words, 1, 1, 1); word(bw.strong_memory); end(&q, false, 0); const double t = raw_now(); go(); if (i > 3) took += (raw_now() - t) / 4; }
         const double delay = 2 * took + 50e-6; const uint32_t spin = spins(crowd(), (delay + 800e-6) * 1e6), busy = spins(few, (delay + 800e-6) * 3e6); /* the busy queue leaves room on every core, or the write would have to wait for it */
         for (uint32_t k = 0; k < stores(); k++) for (int beside = 0; beside < 2; beside++) {
            struct count c[TAILS * MOMENTS]; uint64_t missed = 0, side = 0, all = 0; static double shown[TAILS][MOST]; uint32_t shows[TAILS] = {0}, never[TAILS] = {0}, cycle = 0;
            for (uint32_t i = 0; i < TAILS * MOMENTS; i++) { const uint32_t w = i % MOMENTS; snprintf(names[i], sizeof(names[i]), "%s, %s", tail_name[i / MOMENTS], moment[w]); c[i] = (struct count){.name = names[i], .role = i == INSIDE ? VISIBILITY_CONTROL : w == LATER || w == NEXT_LATER || i == 3 * MOMENTS + INSIDE ? REFERENCE : VARIANT}; }
            const double stop = raw_now() + 1.5;
            for (; c[FENCE].rounds < ROUNDS && raw_now() < stop; cycle++) for (uint32_t i = 0; i < TAILS; i++) for (int behind = 0; behind < 2; behind++) {
               const uint32_t value = next_value(); uint32_t bad[MOMENTS] = {0}; bool valid[MOMENTS] = {0}; *seen = 0; *ended = 0; __atomic_thread_fence(__ATOMIC_SEQ_CST);
               if (beside) { begin(); put(PUT, trash.va + 4096, few, 1, busy, 0); end(first, false, 0); check(raw_kick(first)); }
               begin(); put(PUT, marker.va, 1, 1, 1, 0); word(bw.strong_memory); put(store[k], b.va, words, value, 1, 1); word(tail[i]); if (!behind) crowd_for(spin);
               end_stamp = stamp.va; end(second, false, 0); end_stamp = 0; check(raw_kick(second)); struct raw_queue one = *second; /* waits for this kick */
               if (behind) { second->syncobj = extra.handle; begin(); crowd_for(spin); end(second, false, 0); check(raw_kick(second)); }
               if (!behind) {
                  wait_change(seen, "marker"); double t = raw_now();
                  if (cycle % 4 == 3) {
                     double at = 0; while (!at && running(second)) if (!wrong_words(&b, words, value)) at = raw_now() - t;
                     if (!at) never[i]++; else if (shows[i] < MOST) shown[i][shows[i]++] = at * 1e6;
                  } else { while (raw_now() < t + delay); bad[INSIDE] = wrong_words(&b, words, value); valid[INSIDE] = running(second); missed += !valid[INSIDE]; }
               }
               const int from = behind ? NEXT_STAMP : STAMP; const bool sharp = behind || cycle % 4 != 3; wait_change(ended, "end time"); bad[from] = wrong_words(&b, words, value); valid[from] = sharp && (!behind || running(second));
               signalled(&one); bad[from + 1] = wrong_words(&b, words, value); valid[from + 1] = sharp && (!behind || running(second)); if (beside) side += running(first), all++;
               check(raw_wait(second, 10)); usleep(2000); bad[from + 2] = wrong_words(&b, words, value); valid[from + 2] = true;
               if (beside) check(raw_wait(first, 10)); check(raw_fence(&r, one.syncobj)); done(second); if (behind) { extra.handle = second->syncobj; second->syncobj = one.syncobj; }
               for (uint32_t w = 0; w < MOMENTS; w++) if (valid[w]) { struct count *n = &c[i * MOMENTS + w]; tried(n); n->bad += bad[w] != 0; n->words += bad[w]; }
            }
            SETUP(setup, "\"mapping\":\"%s\",\"store\":\"%s\",\"beside\":\"%s\",\"other_queue_still_ran\":%.2f,\"looked_too_late\":%llu,\"waited_us\":%.0f", map[m].name, k ? "coherent" : "plain", beside ? "a busy queue" : "nothing", all ? (double)side / all : 0, (unsigned long long)missed, delay * 1e6);
            report("C7 inside", setup, bytes, c, TAILS * MOMENTS, VISIBILITY_CONTROL);
            for (uint32_t i = 0; i < TAILS; i++) {
               qsort(shown[i], shows[i], 8, by_size);
               printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"C7 delay\",\"case\":\"%s\",%s,\"cpu_threads\":%u,\"bytes\":%u,\"seen_while_running\":%u,\"median_us\":%.0f,\"longest_us\":%.0f,\"not_seen_while_running\":%u}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, tail_name[i], setup, cpu_threads, bytes,
                      shows[i], shows[i] ? shown[i][shows[i] / 2] : 0, shows[i] ? shown[i][shows[i] - 1] : 0, never[i]);
            }
            fflush(stdout);
         }
      }
   }
}

/* ---- C7mark: a CPU that waits for no fence. It polls a mark that a later launch writes, or the packet's end time, and looks at the data at once, while a
 * long launch behind keeps the queue busy. A look that came after all work was done does not count.
 * The end time says when the driver tells user space, not when the firmware wrote: the driver writes it when the packet retires. And it holds the packet behind back
 * until then, unless that one says that it reads no query. So these rows are about a program that polls query results, and no rule of the GPU rests on them. ---- */
static void
c7_mark(void)
{
   static const struct { const char *name; uint32_t prot, gem; } map[] = {{"uncached", 0, 0}, {"cached, CPU cached", DRM_AURORA_VM_PROT_CACHED, DRM_AURORA_GEM_WRITEBACK}}; enum { PASSES = 6 }; enum how { SAME, LATE, NEXT, STAMP, AFTER };
   const struct { const char *name; enum role role; enum how how; uint32_t word; } v[] = {{"write, mark", ORDER_CONTROL, SAME, 0}, {"write, long launch, mark", VISIBILITY_CONTROL, LATE, 0}, {"write weak, mark", VARIANT, SAME, bw.weak}, {"write strong, mark", VARIANT, SAME, bw.strong}, {"write memory, mark", VARIANT, SAME, bw.strong_memory},
      {"write -> mark", VISIBILITY_CONTROL, NEXT, 0}, {"write strong -> mark", VARIANT, NEXT, bw.strong}, {"write memory -> mark", VARIANT, NEXT, bw.strong_memory}, {"write, end time", VISIBILITY_CONTROL, STAMP, 0}, {"write weak, end time", VARIANT, STAMP, bw.weak}, {"write strong, end time", VARIANT, STAMP, bw.strong}, {"write memory, end time", VARIANT, STAMP, bw.strong_memory},
      {"write memory, all work done", REFERENCE, AFTER, bw.strong_memory}};
   struct raw_mem marker = raw_alloc(&r, RAW_PAGE, RAW_DATA), stamp = raw_alloc(&r, RAW_PAGE, RAW_READBACK); volatile uint64_t *seen = marker.cpu, *ended = stamp.cpu; const uint32_t brief = spins(crowd(), 150), spin = spins(crowd(), 500);
   const uint32_t reads_none = r.info.feat_compat & DRM_AURORA_FEAT_COMPUTE_NO_QUERY_ACCESS ? DRM_AURORA_COMPUTE_NO_QUERY_ACCESS : 0;
   for (uint32_t pass = 0; pass < passes(PASSES); pass++) for (uint32_t m = 0; m < N(map); m++) for (uint32_t bytes = 16 << 10; bytes <= 4 << 20; bytes *= 16) {
      struct raw_mem b = raw_alloc_mapped(&r, bytes, map[m].prot, map[m].gem); const uint32_t words = bytes / 4;
      for (uint32_t k = 0; k < stores(); k++) {
         struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role}; uint64_t late = 0; const double stop = raw_now() + 0.2;
         do for (uint32_t i = 0; i < N(v); i++) {
            const uint32_t value = next_value(); *seen = 0; *ended = 0; __atomic_thread_fence(__ATOMIC_SEQ_CST);
            begin(); put(store[k], b.va, words, value, 1, 1); if (v[i].how == LATE) crowd_for(brief); word(v[i].word);
            if (v[i].how == NEXT) { end(&q, false, 0); begin(); } else if (v[i].how == STAMP) { end_stamp = stamp.va; end(&q, false, 0); end_stamp = 0; begin(); }
            if (v[i].how != STAMP) { put(PUT, marker.va, 1, 1, 1, 0); word(bw.strong_memory); }
            if (v[i].how != AFTER) crowd_for(spin);
            end(&q, v[i].how == NEXT || v[i].how == STAMP, v[i].how == STAMP ? reads_none : 0); check(raw_kick(&q)); if (v[i].how == AFTER) check(raw_wait(&q, 10)); else wait_change(v[i].how == STAMP ? ended : seen, v[i].how == STAMP ? "end time" : "mark");
            const uint32_t bad = wrong_words(&b, words, value); const bool valid = v[i].how == AFTER || running(&q); done(&q); if (!valid) { late++; continue; }
            tried(&c[i]); c[i].bad += bad != 0; c[i].words += bad;
         } while (c[0].rounds < ROUNDS && raw_now() < stop);
         SETUP(setup, "\"mapping\":\"%s\",\"store\":\"%s\",\"pass\":%u,\"looked_too_late\":%llu,\"packet_behind_end_time_held\":%s", map[m].name, k ? "coherent" : "plain", pass, (unsigned long long)late, reads_none ? "false" : "true"); report("C7 mark", setup, bytes, c, N(v), VISIBILITY_CONTROL);
      }
   }
}

/* ---- C7image: stores through an image, read by the CPU: behind a mark that a later launch writes, while the queue goes on, and behind the fence. The M1 Pro needs a fence in the
 * shader before the next render sees such a store, whatever word the packet has. Does the CPU, too? ---- */
static void
c7_image(void)
{
   if (!can_sample()) raw_refuse(&r, "a store through an image"); static const struct { const char *name; uint32_t prot, gem; } map[] = {{"uncached", 0, 0}, {"cached, CPU cached", DRM_AURORA_VM_PROT_CACHED, DRM_AURORA_GEM_WRITEBACK}}; enum { PASSES = 6 };
   const struct { const char *name; enum role role; uint32_t word; bool fence, buffer, late, waits; } v[] = {{"image store, mark", ORDER_CONTROL, 0}, {"image store, long launch, mark", VISIBILITY_CONTROL, 0, .late = true}, {"image store strong, mark", VARIANT, bw.strong}, {"image store memory, mark", VARIANT, bw.strong_memory},
      {"image store with a fence, memory, mark", REFERENCE, bw.strong_memory, .fence = true}, {"buffer store memory, mark", REFERENCE, bw.strong_memory, .buffer = true}, {"image store, the CPU waits", VARIANT, 0, .waits = true}, {"image store strong, the CPU waits", VARIANT, bw.strong, .waits = true},
      {"image store memory, the CPU waits", VARIANT, bw.strong_memory, .waits = true}, {"image store with a fence, memory, the CPU waits", REFERENCE, bw.strong_memory, .fence = true, .waits = true}};
   struct raw_mem marker = raw_alloc(&r, RAW_PAGE, RAW_DATA); volatile uint64_t *seen = marker.cpu; const uint32_t brief = spins(crowd(), 150), spin = spins(crowd(), 500);
   for (uint32_t m = 0; m < N(map); m++) for (uint32_t side = 64; side <= 1024; side *= 4) {
      const uint32_t words = side * side, bytes = words * 4, grid[3] = {side, side, 1}, local[3] = {8, 8, 1}; struct raw_mem b = raw_alloc_mapped(&r, bytes, map[m].prot, map[m].gem); struct program wr[2][VALUES]; for (int f = 0; f < 2; f++) for (uint32_t i = 0; i < VALUES; i++) wr[f][i] = texture_writer(f, side, b.va, 1 + i);
      as_if_put(&b, 0, words);
      for (uint32_t pass = 0; pass < passes(PASSES); pass++) {
         struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role}; uint32_t late = 0; const double stop = raw_now() + 0.25;
         do for (uint32_t i = 0; i < N(v); i++) {
            const uint32_t value = next_value(); *seen = 0; __atomic_thread_fence(__ATOMIC_SEQ_CST); begin();
            if (v[i].buffer) put(PUT, b.va, words, value, 1, 1); else launch_grid(&wr[v[i].fence][value - 1], grid, local, 0);
            if (v[i].late) crowd_for(brief); word(v[i].word); if (!v[i].waits) { put(PUT, marker.va, 1, 1, 1, 0); word(bw.strong_memory); crowd_for(spin); }
            end(&q, false, 0); check(raw_kick(&q)); if (v[i].waits) signalled(&q); else wait_change(seen, "mark");
            const uint32_t bad = wrong_words(&b, words, value); const bool valid = v[i].waits || running(&q); done(&q); if (!valid) { late++; continue; }
            tried(&c[i]); c[i].bad += bad != 0; c[i].words += bad;
         } while (c[0].rounds < ROUNDS && raw_now() < stop);
         SETUP(setup, "\"mapping\":\"%s\",\"store\":\"image\",\"size\":%u,\"pass\":%u,\"looked_too_late\":%u", map[m].name, side, pass, late); report("C7 image", setup, bytes, c, N(v), VISIBILITY_CONTROL);
      }
   }
}

/* ---- C4step: stores through an image, then a texture read: is weak enough? The texture is read before the store too, so that the caches hold the old texels, with a
 * long launch between the two. A word there would do more than wait: the M1's control never failed behind a weak one. ---- */
static void
c4_step(void)
{
   enum { CHAIN = 4, MOST = 256, PLACES = 8 }; enum how { SAME, LATE, NEXT }; if (!can_sample() || bw.weak == NO_SUCH_WORD) raw_refuse(&r, "a texture read behind a weak word"); buffers(); const uint32_t spin = spins(crowd(), 200), brief = spins(crowd(), 100); static uint32_t plain[MOST * MOST];
   const struct { const char *name; enum role role; enum how how; uint32_t word; } v[] = {{"no word", ORDER_CONTROL, SAME, 0}, {"long launch, no word", VISIBILITY_CONTROL, LATE, 0}, {"weak", VARIANT, SAME, bw.weak}, {"strong", VARIANT, SAME, bw.strong}, {"memory", REFERENCE, SAME, bw.strong_memory},
      {"-> no word", VARIANT, NEXT, 0}, {"weak ->", VARIANT, NEXT, bw.weak}, {"strong ->", VARIANT, NEXT, bw.strong}};
   for (uint32_t place = 0; place < passes(PLACES); place++) for (uint32_t side = 16; side <= MOST; side *= side == 64 ? 4 : 2) for (int m = 0; m < 2; m++) {
      const uint32_t words = side * side, bytes = words * 4, grid[3] = {side, side, 1}, local[3] = {8, 8, 1}; const uint64_t at = maps[m].a.va + (uint64_t)place * MOST * MOST * 4; struct program wr[VALUES], rd[CHAIN + 1];
      for (uint32_t i = 0; i < VALUES; i++) wr[i] = texture_writer(false, side, at, 1 + i);
      for (uint32_t j = 0; j <= CHAIN; j++) rd[j] = texture_reader(side, at, j < CHAIN ? out.va + j * bytes : trash.va);
      struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role}; const double stop = raw_now() + 0.15;
      as_if_put(&maps[m].a, at - maps[m].a.va, words);
      do for (uint32_t i = 0; i < N(v); i++) {
         uint32_t value[CHAIN]; begin();
         for (uint32_t j = 0; j < CHAIN; j++) {
            launch_grid(&rd[CHAIN], grid, local, 0); crowd_for(brief);
            launch_grid(&wr[(value[j] = next_value()) - 1], grid, local, 0); if (v[i].how == LATE) crowd_for(spin); word(v[i].word); if (v[i].how == NEXT) { end(&q, j != 0, 0); begin(); }
            launch_grid(&rd[j], grid, local, 0); word(bw.strong_memory);
         }
         end(&q, v[i].how == NEXT, 0); go(); for (uint32_t j = 0; j < CHAIN; j++) { const uint32_t *o = (uint32_t *)out.cpu + j * words; for (uint32_t p = 0; p < words; p++) plain[p] = o[p] ^ p; look(&c[i], plain, words, value[j]); }
      } while (c[0].rounds < ROUNDS && raw_now() < stop);
      SETUP(setup, "\"mapping\":\"%s\",\"kind\":\"image store, texture read, time before the store\",\"size\":%u,\"pass\":%u", maps[m].name, side, place); report("C4 step", setup, bytes, c, N(v), VISIBILITY_CONTROL);
   }
}

/* ---- C4bound: does the weak word reach what a launch binds before its shader runs? Uniforms that it loads from memory, texture descriptors, and textures
 * with compression metadata, each rewritten by a launch of the same packet. Mesa names these where it does without the weak word. ---- */
static struct program
uniform_from(struct program p, uint64_t from) /* p, but what the launch puts into uniform 1 comes from memory; for programs with 4 uniforms */
{
   static struct raw_mem back; if (!back.va) back = raw_alloc(&r, 4096, RAW_READBACK); const uint32_t bytes = r.agx3 ? 1024 : 128;
   begin(); LAUNCH("stream_copy", bytes / 64, 0, p.va, back.va, 1, 4); word(bw.strong_memory); end(&q, false, 0); go(); /* the encoder keeps no pointer to what it wrote */
   struct raw_mem m = raw_alloc(&r, 4096, RAW_CODE); const uint8_t *old = back.cpu; uint8_t new[1200] = {0}; uint32_t n = 0, at; 
#define PUT_BYTES(p, len) do { memcpy(new + n, p, len); n += len; } while (0)
   if (r.agx3) { /* u2 passes through r4: ldimm r4 becomes ldimm r10_r11, from; ldimm r12, 0; lddev r4, dr10, r12.sx, slot 1, lsl 2; iadd r4, 0, r4, wait 1 (asm.py) */
      static const uint8_t load[2][24] = {{0x67, 0x00, 0x54, 0x08, 0x0a, 0x0c, 0x20, 0x00, 0x11, 0x08, 0x00, 0x40, 0x66, 0x00, 0x9f, 0x11, 0x54, 0x08, 0x02, 0x00, 0x20, 0x88, 0x11, 0x04},
         {0x4f, 0x14, 0x03, 0x18, 0x80, 0x02, 0x00, 0xc0, 0x00, 0x08, 0x27, 0x04, 0x04, 0x1a, 0x25, 0x00, 0xa3, 0x12, 0x20, 0x82, 0x01, 0x00}};
      const uint32_t v[3] = {from, from >> 32, 0}; const bool c = r.info.hal_generation >= 300; if ((old[16] & 0xff) != 0x4c || old[17] >> 7 != 1) DIE("the loader is not as expected");
      PUT_BYTES(old, 16);
      for (uint32_t i = 0; i < 3; i++) { const uint32_t x = v[i], reg = 10 + i; const uint16_t w[4] = {0x800c | reg << 4 | (x & 0x7f) << 8, 0x0002 | (x >> 25) << 9, (x >> 7 & 15) << 1 | (x >> 11 & 3) << 10, (x >> 13 & 15) | (x >> 17 & 0xff) << 4}; PUT_BYTES(w, 8); }
      PUT_BYTES(load[c], c ? 22 : 24); at = 24;
   } else { /* one word that loads 16 halves becomes three */
      uint64_t w; memcpy(&w, old, 8); if ((w & 0x3ffffff) != (0x1d | 16 << 20)) DIE("the word list is not as expected"); const uint64_t u = w >> 26 << 2;
      const uint64_t words[3] = {0x1d | 4 << 20 | (u >> 2) << 26, 0x1d | 4 << 8 | 4 << 20 | (from >> 2) << 26, 0x1d | 8 << 8 | 8 << 20 | (u + 16) >> 2 << 26}; PUT_BYTES(words, 24); at = 8;
   }
   PUT_BYTES(old + at, bytes - at);
#undef PUT_BYTES
   memcpy(m.cpu, new, n); p.va = m.va; if (!r.agx3) p.word1 = (uint32_t)(m.va - r.code_base); return p;
}
static void
compressed(uint32_t w[8], uint64_t metadata) /* turns the descriptor of a linear texture into that of a tiled one with compression metadata: one level, 8 bytes for 16x16 texels */
{
   w[0] = (w[0] & ~0x30u) | 2 << 4; w[3] = (w[3] & 0x3fff) | 1u << 31; w[4] = metadata >> 4; w[5] = metadata >> 36;
   if (!r.agx3) w[3] |= 1 << 7; else w[1] |= r.info.hal_generation >= 300 ? 1 << 29 : 1 << 27;
}
static void
c4_bound(void)
{
   enum { UNIFORM, DESCRIPTOR, METADATA, BODY, KINDS, T = 16, CHAIN = 4, SIDE = 128, WORDS = SIDE * SIDE, SMALL = 32, EACH = 256, PLACES = 4, ROOM = 128 << 10, META = 64 << 10, META_BYTES = WORDS / 32 }; enum how { SAME, LATE, NEXT };
   if (!can_sample() || bw.weak == NO_SUCH_WORD) raw_refuse(&r, "a launch behind a weak word that binds new data"); buffers(); const uint32_t spin = spins(crowd(), 200);
   static const char *const kind[KINDS] = {"uniforms that the launch loads", "texture descriptors", "compressed texture, new metadata", "compressed texture, new body"};
   const struct { const char *name; enum role role; enum how how; uint32_t word, head; } v[] = {{"no word", ORDER_CONTROL, SAME, 0}, {"long launch, no word", VISIBILITY_CONTROL, LATE, 0}, {"weak", VARIANT, SAME, bw.weak}, {"strong", VARIANT, SAME, bw.strong},
      {"memory", REFERENCE, SAME, bw.strong_memory}, {"-> no word", VARIANT, NEXT, 0}, {"weak ->", VARIANT, NEXT, bw.weak}, {"strong ->", VARIANT, NEXT, bw.strong}, {"-> weak", VARIANT, NEXT, 0, bw.weak}, {"-> strong", VARIANT, NEXT, 0, bw.strong},
      {"-> memory", VARIANT, NEXT, 0, bw.strong_memory}}; /* before the arrow: the word ends the writer's packet, after it: it starts the reader's */
   const struct asm_shader *a = asm_shader(&r, "rl_ctex"); if (!a) DIE("no shader rl_ctex");
   const struct raw_mem pictures = raw_alloc(&r, 2 * SMALL * SMALL * 4, RAW_DATA), fixed = raw_alloc(&r, RAW_PAGE, RAW_DATA), given = raw_alloc(&r, 4 * 1024, RAW_DATA); uint32_t w[8]; /* given: both sets of descriptors, both of metadata; nobody writes them again */
   enc_sampler_descriptor(&r, w); memcpy(fixed.cpu, w, 32);
   for (uint32_t i = 0; i < 2; i++) {
      for (uint32_t p = 0; p < SMALL * SMALL; p++) ((uint32_t *)pictures.cpu)[i * SMALL * SMALL + p] = p ^ (1 + i);
      const struct target t = {.va = pictures.va + i * SMALL * SMALL * 4, .w = SMALL, .h = SMALL, .pitch = SMALL * 4, .bytes = 4}; enc_texture_descriptor(&r, w, &t); static uint32_t first[8]; if (!i) memcpy(first, w, 32);
      for (int k = 0; k < 8; k++) if (i && k != 2 && w[k] != first[k]) DIE("the two descriptors differ in more than one word"); /* a torn one must be one of the two */
      for (uint32_t k = 0; k < T; k++) memcpy((char *)given.cpu + i * 1024 + k * 64, w, 32);
      memset((char *)given.cpu + 2048 + i * 1024, i ? 0x7f : 0x03, META_BYTES); /* one byte for 8x4 texels: one colour, taken from the start of the tile; or as they are */
   }
   static uint32_t seen[2][WORDS], plain[WORDS]; static uint32_t flip;
   for (uint32_t place = 0; place < passes(PLACES); place++) for (int m = 0; m < 2; m++) for (int k = 0; k < KINDS; k++) {
      const uint64_t at = maps[m].a.va + (uint64_t)place * ROOM; uint32_t *const mem = (uint32_t *)maps[m].a.cpu + (uint64_t)place * ROOM / 4; struct program rd[CHAIN + 1][T]; const uint32_t readers = k < METADATA ? T : 1;
      memset(mem, 0, ROOM); if (k == DESCRIPTOR) memcpy(mem, given.cpu, 1024);
      if (k >= METADATA) { const struct target t = {.va = at, .w = SIDE, .h = SIDE, .pitch = SIDE * 4, .bytes = 4}; enc_texture_descriptor(&r, w, &t); compressed(w, at + META); memcpy((char *)fixed.cpu + 64 * (1 + place * 2 + m), w, 32); }
      for (uint32_t j = 0; j <= CHAIN; j++) for (uint32_t t = 0; t < readers; t++) {
         const uint64_t to = (j < CHAIN ? out.va : trash.va) + (uint64_t)(j % CHAIN) * WORDS * 4 + t * (k == UNIFORM ? EACH : SMALL * SMALL) * 4;
         if (k == UNIFORM) rd[j][t] = uniform_from(prog(PUT, 4, (uint64_t[]){to, 0, 1, 1}), at + t * 64);
         else rd[j][t] = enc_texture_program(&r, &a->s, (uint32_t[]){to, to >> 32, k == DESCRIPTOR ? SMALL : SIDE, 0}, k == DESCRIPTOR ? at + t * 64 : fixed.va + 64 * (1 + place * 2 + m), fixed.va);
      }
      const uint32_t side = k == DESCRIPTOR ? SMALL : SIDE, grid[3] = {k == UNIFORM ? EACH : side, k == UNIFORM ? 1 : side, 1}, local[3] = {k == UNIFORM ? 64 : 8, k == UNIFORM ? 1 : 8, 1}, words = k == UNIFORM ? T * EACH : WORDS;
      if (k >= METADATA) { /* what the texture unit makes of word p = p with either metadata. It has to be one colour for each 8x4 texels with the one and every word once with the other, or the picture was not compressed */
         uint32_t colours[2] = {0}, even[2] = {0}; for (uint32_t p = 0; p < WORDS; p++) mem[p] = p;
         for (int i = 1; i >= 0; i--) {
            memcpy((char *)mem + META, (char *)given.cpu + 2048 + i * 1024, META_BYTES); __atomic_thread_fence(__ATOMIC_SEQ_CST); begin(); launch_grid(&rd[0][0], grid, local, 0); word(bw.strong_memory); end(&q, false, 0); go(); memcpy(seen[i], out.cpu, WORDS * 4);
            static uint8_t have[WORDS]; memset(have, 0, sizeof(have)); for (uint32_t p = 0; p < WORDS; p++) if (seen[i][p] < WORDS && !have[seen[i][p]]++) colours[i]++;
            for (uint32_t b = 0; b < WORDS / 32; b++) { const uint32_t p0 = b / (SIDE / 8) * 4 * SIDE + b % (SIDE / 8) * 8; bool one = true; for (uint32_t p = 0; p < 32; p++) one &= seen[i][p0 + p / 8 * SIDE + p % 8] == seen[i][p0]; even[i] += one; }
         }
         if (k == METADATA) printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"C4 bound, is it compressed\",\"mapping\":\"%s\",\"pass\":%u,\"blocks_8x4\":%u,\"one_colour_blocks\":%u,\"colours\":%u,\"one_colour_blocks_marked_raw\":%u,\"colours_marked_raw\":%u}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, maps[m].name, place, WORDS / 32, even[0], colours[0], even[1], colours[1]);
         if (even[0] != WORDS / 32 || even[1] || colours[1] != WORDS) { fprintf(stderr, "C4bound: the texture unit does not read these metadata as expected\n"); continue; }
      }
      struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role}; const double stop = raw_now() + 0.3;
      do for (uint32_t i = 0; i < N(v); i++) {
         uint32_t value[CHAIN]; begin(); for (uint32_t t = 0; t < readers; t++) launch_grid(&rd[CHAIN][t], grid, local, 0);
         for (uint32_t j = 0; j < CHAIN; j++) {
            word(bw.weak); value[j] = k == UNIFORM || k == BODY ? next_value() : 1 + (flip++ & 1); /* the least word there is before the write: a stronger one could drop the old data for the reader */
            if (k == UNIFORM) put(PUT, at, T, value[j], 1, 16); else if (k == BODY) put(PUT, at, WORDS, value[j], 1, 1);
            else { const uint32_t bytes = k == DESCRIPTOR ? 1024 : META_BYTES; LAUNCH("stream_copy", bytes / 64, 0, given.va + (k == METADATA) * 2048 + (value[j] - 1) * 1024, at + (k == METADATA) * META, 1, 4); }
            if (v[i].how == LATE) crowd_for(spin); word(v[i].word); if (v[i].how == NEXT) { end(&q, j != 0, 0); begin(); word(v[i].head); }
            for (uint32_t t = 0; t < readers; t++) launch_grid(&rd[j][t], grid, local, 0);
         }
         word(bw.strong_memory); end(&q, v[i].how == NEXT, 0); go();
         for (uint32_t j = 0; j < CHAIN; j++) {
            const uint32_t *o = (uint32_t *)out.cpu + j * WORDS, new = value[j] - 1;
            for (uint32_t p = 0; p < words; p++) plain[p] = k == UNIFORM ? o[p] ^ p % EACH ^ p / EACH * 16 : k == DESCRIPTOR ? o[p] ^ p % (SMALL * SMALL) : k == BODY ? o[p] ^ seen[0][p] : o[p] == seen[new][p] ? 1 + new : o[p] == seen[!new][p] ? 2 - new : 99;
            look(&c[i], plain, words, value[j]);
         }
      } while (c[0].rounds < ROUNDS && raw_now() < stop);
      SETUP(setup, "\"mapping\":\"%s\",\"kind\":\"%s\",\"pass\":%u", maps[m].name, kind[k], place); report("C4 bound", setup, words * 4ull, c, N(v), VISIBILITY_CONTROL);
   }
}

/* ---- C7weak: does the weak word reach the CPU? C7mark with the rows that matter, at the sizes at which weak has failed on an M1. ---- */
static void
c7_weak(void)
{
   if (bw.weak == NO_SUCH_WORD) raw_refuse(&r, "a weak word"); static const struct { const char *name; uint32_t prot, gem; } map[] = {{"uncached", 0, 0}, {"cached, CPU cached", DRM_AURORA_VM_PROT_CACHED, DRM_AURORA_GEM_WRITEBACK}}; enum { PASSES = 10 };
   const struct { const char *name; enum role role; uint32_t word; bool late; } v[] = {{"write, long launch, mark", VISIBILITY_CONTROL, 0, true}, {"write weak, mark", VARIANT, bw.weak}, {"write strong, mark", VARIANT, bw.strong}, {"write memory, mark", REFERENCE, bw.strong_memory}};
   struct raw_mem marker = raw_alloc(&r, RAW_PAGE, RAW_DATA); volatile uint64_t *seen = marker.cpu; const uint32_t brief = spins(crowd(), 150), spin = spins(crowd(), 500);
   for (uint32_t pass = 0; pass < passes(PASSES); pass++) for (uint32_t m = 0; m < N(map); m++) for (uint32_t bytes = 256 << 10; bytes <= 4 << 20; bytes *= 4) {
      struct raw_mem b = raw_alloc_mapped(&r, bytes, map[m].prot, map[m].gem); const uint32_t words = bytes / 4; struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role}; uint32_t late = 0; const double stop = raw_now() + 0.45;
      do for (uint32_t i = 0; i < N(v); i++) {
         const uint32_t value = next_value(); *seen = 0; __atomic_thread_fence(__ATOMIC_SEQ_CST);
         begin(); put(PUT, b.va, words, value, 1, 1); if (v[i].late) crowd_for(brief); word(v[i].word); put(PUT, marker.va, 1, 1, 1, 0); word(bw.strong_memory); crowd_for(spin); end(&q, false, 0);
         check(raw_kick(&q)); wait_change(seen, "mark"); const uint32_t bad = wrong_words(&b, words, value); const bool valid = running(&q); done(&q); if (!valid) { late++; continue; }
         tried(&c[i]); c[i].bad += bad != 0; c[i].words += bad;
      } while (raw_now() < stop);
      SETUP(setup, "\"mapping\":\"%s\",\"store\":\"plain\",\"pass\":%u,\"looked_too_late\":%u", map[m].name, pass, late); report("C7 weak", setup, bytes, c, N(v), VISIBILITY_CONTROL);
   }
}

/* ---- wordcost: what each word costs, also when the caches are full. `measure round` has the cost of a word behind an empty launch. Here a packet repeats one
 * kind of launch with one word behind each, and the packets of all words stand in one kick, in turns: what counts is the difference to weak in the same kick.
 * A long launch before them brings the clock up, one thread's dependent multiply-adds behind them say what it was (ns_per_step, as ref_ns of `measure`).
 *   write        a word that writes data back has something to do
 *   read         a word that empties caches makes the next round fetch again; what is written is 1/16 of what is read
 *   write, read  a chain as a program has it; the reader writes as much as it reads ---- */
static void
word_cost(void)
{
   enum { SAMPLES = 61, MOST_WORDS = 4, MOST_REPS = 200, WRITE = 1, READ = 2, STEPS = 2000 }; if (bw.weak == NO_SUCH_WORD) raw_refuse(&r, "a weak word"); buffers();
   const struct { const char *name; uint32_t w; } b[MOST_WORDS] = {{"weak", bw.weak}, {"strong", bw.strong}, {"memory", bw.strong_memory}, {"0x160", 3u << 29 | 0x160}}; const uint32_t n = r.agx3 ? 3 : 4, turns = asm_shader(&r, "stream_read")->unroll;
   static const char *const kind[] = {"empty launch", "write", "read", "write, read"}; struct raw_mem times = raw_alloc(&r, RAW_PAGE, RAW_READBACK); volatile uint64_t *t = times.cpu; static double took[MOST_WORDS][SAMPLES], more_[MOST_WORDS][SAMPLES], step[SAMPLES]; const uint32_t warm = spins(crowd(), 4000), m = 0;
   for (int k = 0; k < 4; k++) for (uint32_t bytes = 16 << 10; bytes <= 4 << 20; bytes *= 4) {
      if (!k && bytes > 16 << 10) continue;
      const uint32_t words = bytes / 4; const uint64_t at = maps[m].a.va; uint32_t reps = 4, untimed = 0;
      for (int i = -3; i < SAMPLES; i++) {
         begin(); crowd_for(warm); word(bw.strong_memory); end(&q, false, 0);
         for (uint32_t j = 0; j < n; j++) {
            const uint32_t x = (uint32_t)(i + 3 + j) % n; begin();
            for (uint32_t a = 0; a < reps; a++) { if (!k) launch(EMPTY, 64, 0, 0, (uint64_t[]){0}); if (k & WRITE) { put(PUT, at, words, 1 + a % 2, 1, 1); word(b[x].w); } if (k == READ) LAUNCH("stream_read", bytes / 256, 0, at, trash.va, 16 / turns, 16); else if (k & READ) get(at, words, trash.va); if (k != WRITE) word(b[x].w); }
            t[2 * x] = t[2 * x + 1] = 0; start_stamp = times.va + 16 * x; end_stamp = start_stamp + 8; end(&q, true, 0); start_stamp = end_stamp = 0;
         }
         begin(); put(PUT, trash.va, 1, 1, STEPS, 0); t[2 * n] = t[2 * n + 1] = 0; start_stamp = times.va + 16 * n; end_stamp = start_stamp + 8; end(&q, true, 0); start_stamp = end_stamp = 0;
         go(); bool good = true; for (uint32_t x = 0; x <= n; x++) good &= t[2 * x] && t[2 * x + 1] > t[2 * x]; if (!good) { if (++untimed > SAMPLES) DIE("no times"); i--; continue; }
         if (i < 0) { const double one = (double)(t[1] - t[0]) * r.ns_per_tick / reps; reps = one * MOST_REPS < 8e5 ? MOST_REPS : one * 4 > 8e5 ? 4 : (uint32_t)(8e5 / one); continue; } /* about 0.8 ms */
         step[i] = (double)(t[2 * n + 1] - t[2 * n]) * r.ns_per_tick / (STEPS * 16);
         for (uint32_t x = 0; x < n; x++) took[x][i] = (double)(t[2 * x + 1] - t[2 * x]) * r.ns_per_tick / reps, more_[x][i] = took[x][i] - (double)(t[1] - t[0]) * r.ns_per_tick / reps;
      }
      const uint32_t per = k == (WRITE | READ) ? 2 : 1; qsort(step, SAMPLES, sizeof(double), by_size);
      for (uint32_t x = 0; x < n; x++) {
         qsort(took[x], SAMPLES, sizeof(double), by_size); qsort(more_[x], SAMPLES, sizeof(double), by_size); const int q1 = SAMPLES / 4, q2 = SAMPLES / 2, q3 = SAMPLES - 1 - q1;
         printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"word cost\",\"work\":\"%s\",\"mapping\":\"%s\",\"bytes\":%u,\"barrier\":\"%s\",\"word\":\"0x%08x\",\"cpu_threads\":%u,\"rounds_per_packet\":%u,\"words_per_round\":%u,\"untimed\":%u,\"ns_per_step\":[%.3f,%.3f,%.3f],"
                "\"ns_round\":[%.1f,%.1f,%.1f],\"ns_more_than_weak\":[%.1f,%.1f,%.1f]}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, kind[k], maps[m].name, k ? bytes : 0, b[x].name, b[x].w, cpu_threads, reps, per, untimed, step[SAMPLES / 4], step[SAMPLES / 2], step[SAMPLES - 1 - SAMPLES / 4],
                took[x][q1], took[x][q2], took[x][q3], more_[x][q1], more_[x][q2], more_[x][q3]);
      }
      fflush(stdout);
   }
}

/* ---- C8: many launches with a weak word between each two. (A launch after a weak word is said to hang
 * the M6; the encoder refuses that there.) Writes and reads of one buffer take turns, each read into a place of its own. ---- */
static void
c8(void)
{
   buffers(); const struct { const char *name; enum role role; uint32_t launches, word; } v[] = {{"8 launches, no word", ORDER_CONTROL, 8, 0}, {"64 launches, no word", ORDER_CONTROL, 64, 0}, {"8 launches, strong between", REFERENCE, 8, bw.strong}, {"64 launches, strong between", REFERENCE, 64, bw.strong},
      {"8 launches, weak between", VARIANT, 8, bw.weak}, {"64 launches, weak between", VARIANT, 64, bw.weak}};
   for (uint32_t bytes = 16 << 10; bytes <= 256 << 10; bytes *= 16) for (int m = 0; m < 2; m++) for (uint32_t k = 0; k < stores(); k++) {
      struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
      const uint32_t words = bytes / 4; const double stop = raw_now() + 1;
      while (c[0].rounds < ROUNDS && raw_now() < stop) for (uint32_t i = 0; i < N(v); i++) {
         const uint32_t pairs = v[i].launches / 2; uint32_t value[32]; begin();
         for (uint32_t j = 0; j < pairs; j++) { value[j] = next_value(); put(store[k], maps[m].a.va, words, value[j], 1, 1); word(v[i].word); get(maps[m].a.va, words, out.va + (uint64_t)j * bytes); word(j + 1 < pairs ? v[i].word : bw.strong_memory); }
         end(&q, false, 0); go(); uint32_t bad = 0;
         for (uint32_t j = 0; j < pairs; j++) { struct count one = {0}; look(&one, (uint32_t *)((char *)out.cpu + (uint64_t)j * bytes), words, value[j]); bad |= one.bad; c[i].words += one.words; c[i].other += one.other; }
         tried(&c[i]); c[i].bad += bad;
      }
      SETUP(setup, "\"mapping\":\"%s\",\"store\":\"%s\"", maps[m].name, k ? "coherent" : "plain"); report("C8", setup, bytes, c, N(v), ORDER_CONTROL);
   }
}

/* ---- lastwait: is a wait for the last packet of a queue also one for the packets before it? Packet 1 writes much, packet 2, a kick of its own, one word
 * elsewhere. The reader, on another queue or the CPU, is let go by packet 2 only: the kernel's wait names packet 2's stamp and adds none for packet 1.
 * Controls: no wait; an unrelated packet of a third queue, kicked just before packet 1 and up to as long; and the moment when packet 2 runs. If only
 * packet 1's own fence were enough, the rows "after packet 2" fail and those "after packet 1" do not. "still_running": the share of rounds in which packet 2
 * had not ended when the kernel took the reader, so that the GPU's firmware did the waiting. Then the times of both packets, in kicks without a reader,
 * because the kernel writes times itself and then waits on the CPU.
 * On the M5 packet 2 waits for packet 1 (`second_waits`): without that such packets took a GPU down, and the kernel names the packet before as a parent
 * anyway. So there the rows only say whether that chain of waits holds, and there are no times: packet 2 would wait for them on the CPU. ---- */
static void
last_wait(void)
{
   enum { PLACES = 4, MOST = 16 << 20 }; enum who { BUFFER, ALIAS, CPU }; enum when { AT_ONCE, THIRD, RUNS, LAST, FIRST }; two_queues(); static struct raw_queue third; if (!third.r) raw_queue_open(&r, &third);
   const bool chained = r.info.hal_generation >= 300; const uint32_t flag = chained && r.info.feat_compat & DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION ? DRM_AURORA_COMPUTE_VISIBLE_COMPLETION : 0;
   const uint32_t mem = bw.strong_memory, few = r.info.num_cores_total * 256, mark_word = r.agx3 ? mem : bw.weak; /* the least the CPU sees while the packet runs */ struct raw_mem marker = raw_alloc(&r, RAW_PAGE, RAW_DATA), times = raw_alloc(&r, RAW_PAGE, RAW_READBACK); volatile uint64_t *seen = marker.cpu, *at_ = times.cpu;
   struct drm_syncobj_create extra = {0}; if (ioctl(r.fd, DRM_IOCTL_SYNCOBJ_CREATE, &extra)) DIE("SYNCOBJ_CREATE");
   const struct { const char *name; enum role role; enum who who; enum when when; uint32_t tail; } v[] = {
      {"write -> 2 => read at once", ORDER_CONTROL, BUFFER, AT_ONCE, 0}, {"write -> 2 => read after an unrelated, earlier packet", ORDER_CONTROL, BUFFER, THIRD, 0}, {"write -> 2 => read when packet 2 runs", ORDER_CONTROL, BUFFER, RUNS, 0},
      {"write -> 2 => read after packet 2", VARIANT, BUFFER, LAST, 0}, {"write memory -> 2 => read after packet 2", VARIANT, BUFFER, LAST, mem}, {"write -> 2 => read after packet 1", REFERENCE, BUFFER, FIRST, 0},
      {"write memory -> 2 => read alias after an unrelated, earlier packet", ORDER_CONTROL, ALIAS, THIRD, mem}, {"write memory -> 2 => read alias when packet 2 runs", ORDER_CONTROL, ALIAS, RUNS, mem}, {"write -> 2 => read alias after packet 2", VISIBILITY_CONTROL, ALIAS, LAST, 0},
      {"write memory -> 2 => read alias after packet 2", VARIANT, ALIAS, LAST, mem}, {"write memory -> 2 => read alias after packet 1", REFERENCE, ALIAS, FIRST, mem},
      {"write -> 2 => CPU at once", ORDER_CONTROL, CPU, AT_ONCE, 0}, {"write -> 2 => CPU after an unrelated, earlier packet", ORDER_CONTROL, CPU, THIRD, 0}, {"write -> 2 => CPU when packet 2 runs", ORDER_CONTROL, CPU, RUNS, 0}, {"write weak -> 2 => CPU when packet 2 runs", ORDER_CONTROL, CPU, RUNS, bw.weak},
      {"write -> 2 => CPU after packet 2", VARIANT, CPU, LAST, 0}, {"write weak -> 2 => CPU after packet 2", VARIANT, CPU, LAST, bw.weak}, {"write memory -> 2 => CPU after packet 2", VARIANT, CPU, LAST, mem},
      {"write -> 2 => CPU after packet 1", REFERENCE, CPU, FIRST, 0}, {"write weak -> 2 => CPU after packet 1", REFERENCE, CPU, FIRST, bw.weak}};
   static const struct { const char *name; uint32_t prot, gem; } map[] = {{"uncached", 0, 0}, {"cached, CPU cached", DRM_AURORA_VM_PROT_CACHED, DRM_AURORA_GEM_WRITEBACK}}; static const uint32_t size[] = {256 << 10, 2 << 20, MOST}; static uint32_t spin[N(size)];
   struct raw_mem a[N(map)], b[N(map)]; for (uint32_t m = 0; m < N(map); m++) a[m] = raw_alloc_mapped(&r, (uint64_t)PLACES * MOST, map[m].prot, map[m].gem), b[m] = raw_alias(&r, &a[m], map[m].prot);
   for (uint32_t z = 0; z < N(size); z++) spin[z] = spins(size[z] / 4, 700); const uint32_t busy = spins(few, 700); uint32_t cycle = 0;
   for (uint32_t pass = 0; pass < PLACES; pass++) for (uint32_t z = 0; z < N(size); z++) for (uint32_t m = 0; m < N(map); m++) for (uint32_t k = 0; k < stores(); k++) {
      const uint32_t bytes = size[z], words = bytes / 4, tail = words < 65536 ? words : 65536; const uint64_t at = (uint64_t)pass * MOST; struct raw_mem place = a[m]; place.cpu = (char *)place.cpu + at;
      struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role}; uint64_t still = 0, waits = 0; static uint32_t copy[65536]; const double stop = raw_now() + share(30) / (PLACES * N(size) * N(map) * stores());
      do for (uint32_t i = 0; i < N(v); i++, cycle++) {
         const uint32_t value = next_value(); const uint64_t w = a[m].va + at, rd = v[i].who == ALIAS ? b[m].va + at : w; *seen = 0; __atomic_thread_fence(__ATOMIC_SEQ_CST);
         begin(); get(rd, words, trash.va); end(second, false, 0); check(raw_kick(second)); check(raw_wait(second, 10));
         if (v[i].when == THIRD) { begin(); put(PUT, trash.va + 4096, few, 1, 1 + busy * (cycle / N(v) % 8) / 8, 0); end(&third, false, 0); check(raw_kick(&third)); }
         begin(); put(store[k], w, words, value, spin[z], 1); word(v[i].tail); end(first, false, flag); check(raw_kick(first)); struct raw_queue one = *first;
         first->syncobj = extra.handle; begin(); put(PUT, marker.va, 1, 1, 1, 0); if (v[i].when == RUNS) word(mark_word); end(first, chained, flag); check(raw_kick(first));
         const struct raw_queue *on = v[i].when == LAST ? first : v[i].when == FIRST ? &one : v[i].when == THIRD ? &third : NULL; uint32_t bad = 0;
         if (v[i].when == RUNS) wait_change(seen, "marker");
         if (v[i].who == CPU) {
            if (on) signalled(on); bad = wrong_words(&place, words, value);
            memcpy(copy, (uint32_t *)place.cpu + words - tail, tail * 4ull); for (uint32_t x = 0; x < tail; x++) bad += (copy[x] ^ (words - tail + x)) != value;
         } else {
            begin(); get(rd, words, out.va); word(mem); end(second, false, 0); check(raw_kick_after(second, on)); if (v[i].when == LAST) still += running(first), waits++;
         }
         check(raw_wait(first, 10)); check(raw_fence(&r, one.syncobj)); if (v[i].when == THIRD) check(raw_wait(&third, 10)); if (v[i].who != CPU) check(raw_wait(second, 10));
         done(first); extra.handle = first->syncobj; first->syncobj = one.syncobj;
         if (v[i].who == CPU) { tried(&c[i]); c[i].bad += bad != 0; c[i].words += bad; } else look(&c[i], out.cpu, words, value);
      } while (raw_now() < stop);
      SETUP(setup, "\"mapping\":\"%s\",\"store\":\"%s\",\"pass\":%u,\"second_waits\":%s,\"visible_completion\":%s,\"still_running\":%.2f", map[m].name, k ? "coherent" : "plain", pass, chained ? "true" : "false", flag ? "true" : "false", waits ? (double)still / waits : 0); report("last wait", setup, bytes, c, N(v), ORDER_CONTROL);
   }
   for (uint32_t z = 0; z < N(size) && !chained; z++) {
      uint64_t rounds = 0, began = 0, ended = 0, fence = 0, untimed = 0; double least = 1e9; const double stop = raw_now() + 1.5;
      while (raw_now() < stop) {
         for (int i = 0; i < 4; i++) at_[i] = 0;
         begin(); put(PUT, a[0].va, size[z] / 4, next_value(), spin[z], 1); start_stamp = times.va; end_stamp = times.va + 8; end(first, false, 0); check(raw_kick(first)); struct raw_queue one = *first;
         first->syncobj = extra.handle; begin(); put(PUT, marker.va, 1, 1, 1, 0); start_stamp = times.va + 16; end_stamp = times.va + 24; end(first, false, 0); start_stamp = end_stamp = 0; check(raw_kick(first));
         signalled(first); fence += running(&one); check(raw_wait(&one, 10)); done(first); extra.handle = first->syncobj; first->syncobj = one.syncobj; rounds++;
         if (!at_[0] || !at_[1] || !at_[2] || !at_[3]) { untimed++; continue; }
         began += at_[2] < at_[1]; ended += at_[3] < at_[1]; const double gap = ((double)at_[2] - (double)at_[1]) * r.ns_per_tick / 1000; if (gap < least) least = gap;
      }
      printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"last wait times\",\"cpu_threads\":%u,\"bytes\":%u,\"rounds\":%llu,\"untimed\":%llu,\"second_began_before_first_ended\":%llu,\"second_ended_before_first\":%llu,\"second_fence_before_first\":%llu,\"least_gap_us\":%.2f}\n", kernel, r.info.gpu_generation, r.info.gpu_variant,
             cpu_threads, size[z], (unsigned long long)rounds, (unsigned long long)untimed, (unsigned long long)began, (unsigned long long)ended, (unsigned long long)fence, least);
   }
}

/* ---- C7last, C7lastmark: does a memory word in a packet of its own, behind the packets that wrote, show the CPU what they wrote? A driver may leave the word out of
 * its streams and send such a packet as the last of a submission. The control has no last packet, the reference has the word in the writer's own packet.
 * C7last looks behind the fence of that last packet, as the driver does. DEEP submissions follow each other in one queue; with renders, each has one behind it that waits for
 * no compute (on the M5 for the render before, as in the tests that have run there), so that the GPU still renders when the CPU looks at the submission before ("render_still_ran": the share of looks after which it did).
 * The fence alone may be enough, and then this cannot show what the word does. So in C7lastmark the CPU goes by a mark that the next packet writes, before any of them has retired.
 * A packet with nothing but a word may hang the M3 and M4 and was never tried on the M6: there, and on the M1 and M2, the last packet also has an empty launch. ---- */
enum last { NO_LAST, ALONE, WITH_LAUNCH, NO_WORD /* a last packet that only launches: does its mere end do it? */, NEXT_STARTS /* no packet of its own: the mark's packet starts with the word */ };
static bool word_only(void) { return r.info.sched_tier != DRM_AURORA_TIER_CLASSIC && r.info.gpu_generation <= 18 && r.info.hal_generation < 400; }
static void last_packet(enum last how, uint32_t flag) { begin(); if (how != ALONE) launch(EMPTY, 64, 0, 0, (uint64_t[]){0}); if (how != NO_WORD) word(bw.strong_memory); end(&q, true, how != NO_WORD ? flag : 0); }
static const struct { const char *name; uint32_t prot, gem; } host_map[] = {{"uncached", 0, 0}, {"cached, CPU cached", DRM_AURORA_VM_PROT_CACHED, DRM_AURORA_GEM_WRITEBACK}};

static void
last_word(void)
{
   enum { DEEP = 8, SIDE = 256, LENGTHS = 3, TAIL = 16384, MOST = 1 << 20 }; const uint32_t mem = bw.strong_memory, flag = early_end() ? DRM_AURORA_COMPUTE_VISIBLE_COMPLETION : 0, own = q.syncobj;
   const struct { const char *name; enum role role; uint32_t tail; enum last last; bool at_once; } v[] = {{"write => CPU at once", ORDER_CONTROL, 0, NO_LAST, true}, {"write => CPU", VISIBILITY_CONTROL, 0, NO_LAST}, {"write -> empty launch => CPU", VISIBILITY_CONTROL, 0, NO_WORD}, {"write weak => CPU", VARIANT, bw.weak, NO_LAST}, {"write strong => CPU", VARIANT, bw.strong, NO_LAST},
      {"write -> memory alone => CPU", VARIANT, 0, ALONE}, {"write weak -> memory alone => CPU", VARIANT, bw.weak, ALONE}, {"write strong -> memory alone => CPU", VARIANT, bw.strong, ALONE}, {"write -> empty launch, memory => CPU", VARIANT, 0, WITH_LAUNCH},
      {"write weak -> empty launch, memory => CPU", VARIANT, bw.weak, WITH_LAUNCH}, {"write strong -> empty launch, memory => CPU", VARIANT, bw.strong, WITH_LAUNCH}, {"write memory => CPU", REFERENCE, mem, NO_LAST}};
   uint32_t sync[2 * DEEP]; for (uint32_t i = 0; i < 2 * DEEP; i++) { struct drm_syncobj_create s_ = {0}; if (ioctl(r.fd, DRM_IOCTL_SYNCOBJ_CREATE, &s_)) DIE("SYNCOBJ_CREATE"); sync[i] = s_.handle; }
   static struct built render[LENGTHS]; const struct raw_mem t = raw_alloc(&r, SIDE * SIDE * 4, RAW_DATA); static const double lasts[LENGTHS] = {60e-6, 150e-6, 500e-6}; uint32_t turns = 8; /* one triangle, a slow shader, no depth */
   const bool renders = r.info.gpu_generation != 15 && r.info.hal_generation < 400; /* the others have no render code here */
   for (uint32_t i = 0; renders && i < LENGTHS; i++) for (double took = 0; took < lasts[i] && (turns < 1 << 20 || !took);) {
      if (turns < 1 << 20) turns *= 2;
      struct pass p = {.target = {.va = t.va, .w = SIDE, .h = SIDE, .bytes = 4, .pitch = SIDE * 4}, .tiles = {32, 32, 1, 4}, .layer_count = 1}; p.layers[0] = (struct layer){.grid = {1, 0, 0, 0, 0, 0, SIDE, SIDE}, .fragment = "rl_slow", .color = {1, turns}}; build_pass(&r, &p, &render[i]);
      took = 1; for (int n = 0; n < 4; n++) { const double t0 = raw_now(); raw_push_render(&q, &render[i].packet); go(); const double d = raw_now() - t0; if (d < took) took = d; }
   }
   static const uint32_t size[] = {16 << 10, 128 << 10, MOST}; uint32_t spin[N(size)]; for (uint32_t z = 0; z < N(size); z++) spin[z] = spins(size[z] / 4, 80);
   struct raw_mem b[N(host_map)]; for (uint32_t m = 0; m < N(host_map); m++) b[m] = raw_alloc_mapped(&r, DEEP * MOST, host_map[m].prot, host_map[m].gem);
   for (uint32_t beside = 0; beside <= renders; beside++) for (uint32_t z = 0; z < N(size); z++) for (uint32_t m = 0; m < N(host_map); m++) for (uint32_t k = 0; k < stores(); k++) {
      const uint32_t bytes = size[z], words = bytes / 4, some = words < TAIL ? words : TAIL; uint64_t looks = 0, ran = 0; static uint32_t copy[TAIL];
      struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role}; const double stop = raw_now() + share(beside ? 32 : 8) / (N(size) * N(host_map) * stores());
      do for (uint32_t i = 0; i < N(v); i++) {
         if (v[i].last == ALONE && !word_only()) continue;
         uint32_t value[DEEP];
         for (uint32_t j = 0; j < DEEP; j++) {
            value[j] = next_value(); begin(); put(store[k], b[m].va + j * bytes, words, value[j], spin[z], 1); word(v[i].tail); end(&q, true, v[i].tail == mem ? flag : 0); if (v[i].last) last_packet(v[i].last, flag);
            q.syncobj = sync[j]; check(raw_kick(&q)); if (beside) { struct raw_render p = render[rand() % LENGTHS].packet; if (r.info.hal_generation >= 300) p.pkt.ta_prior_render = p.pkt.frag_prior_render = 1; raw_push_render(&q, &p); q.syncobj = sync[DEEP + j]; check(raw_kick(&q)); }
         }
         for (uint32_t j = 0; j < DEEP; j++) {
            struct raw_mem place = b[m]; place.cpu = (char *)place.cpu + j * bytes; q.syncobj = sync[j]; if (!v[i].at_once) signalled(&q);
            uint32_t bad = wrong_words(&place, words, value[j]); memcpy(copy, (uint32_t *)place.cpu + words - some, some * 4ull); for (uint32_t x = 0; x < some; x++) bad += (copy[x] ^ (words - some + x)) != value[j];
            if (beside && !v[i].at_once) { q.syncobj = sync[DEEP + j]; looks++; ran += running(&q); }
            tried(&c[i]); c[i].bad += bad != 0; c[i].words += bad;
         }
         for (uint32_t j = 0; j < (beside ? 2 : 1) * DEEP; j++) { q.syncobj = sync[j]; check(raw_wait(&q, 10)); }
         cs_used = 0;
      } while (raw_now() < stop);
      SETUP(setup, "\"mapping\":\"%s\",\"store\":\"%s\",\"beside\":\"%s\",\"render_still_ran\":%.2f,\"visible_completion\":%s", host_map[m].name, k ? "coherent" : "plain", beside ? "renders on the same queue" : "nothing", looks ? (double)ran / looks : 0, flag ? "true" : "false"); report("C7 last", setup, bytes, c, N(v), VISIBILITY_CONTROL);
   }
   q.syncobj = own;
}

static void
last_word_mark(void)
{
   const uint32_t mem = bw.strong_memory; const struct { const char *name; enum role role; uint32_t tail; enum last last; } v[] = {{"write -> mark", VISIBILITY_CONTROL, 0, NO_LAST}, {"write strong -> mark", VARIANT, bw.strong, NO_LAST}, {"write -> empty launch -> mark", VISIBILITY_CONTROL, 0, NO_WORD}, {"write strong -> empty launch -> mark", VARIANT, bw.strong, NO_WORD}, {"write -> memory alone -> mark", VARIANT, 0, ALONE},
      {"write strong -> memory alone -> mark", VARIANT, bw.strong, ALONE}, {"write -> empty launch, memory -> mark", VARIANT, 0, WITH_LAUNCH}, {"write strong -> empty launch, memory -> mark", VARIANT, bw.strong, WITH_LAUNCH}, {"write strong -> memory, mark", VARIANT, bw.strong, NEXT_STARTS}, {"write memory -> mark", REFERENCE, mem, NO_LAST}};
   struct raw_mem marker = raw_alloc(&r, RAW_PAGE, RAW_DATA); volatile uint64_t *seen = marker.cpu; const uint32_t spin = spins(crowd(), 500);
   for (uint32_t pass = 0; pass < passes(6); pass++) for (uint32_t m = 0; m < N(host_map); m++) for (uint32_t bytes = 16 << 10; bytes <= 4 << 20; bytes *= 16) {
      struct raw_mem b = raw_alloc_mapped(&r, bytes, host_map[m].prot, host_map[m].gem); const uint32_t words = bytes / 4;
      for (uint32_t k = 0; k < stores(); k++) {
         struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role}; uint64_t late = 0; const double stop = raw_now() + 0.25;
         do for (uint32_t i = 0; i < N(v); i++) {
            if (v[i].last == ALONE && !word_only()) continue;
            const uint32_t value = next_value(); *seen = 0; __atomic_thread_fence(__ATOMIC_SEQ_CST);
            begin(); put(store[k], b.va, words, value, 1, 1); word(v[i].tail); end(&q, true, 0); if (v[i].last && v[i].last != NEXT_STARTS) last_packet(v[i].last, 0);
            begin(); if (v[i].last == NEXT_STARTS) word(mem); put(PUT, marker.va, 1, 1, 1, 0); word(mem); crowd_for(spin); end(&q, true, 0); check(raw_kick(&q)); wait_change(seen, "mark");
            const uint32_t bad = wrong_words(&b, words, value); const bool valid = running(&q); done(&q); if (!valid) { late++; continue; }
            tried(&c[i]); c[i].bad += bad != 0; c[i].words += bad;
         } while (raw_now() < stop);
         SETUP(setup, "\"mapping\":\"%s\",\"store\":\"%s\",\"pass\":%u,\"looked_too_late\":%llu", host_map[m].name, k ? "coherent" : "plain", pass, (unsigned long long)late); report("C7 last mark", setup, bytes, c, N(v), VISIBILITY_CONTROL);
      }
   }
}

/* ---- C9: does a barrier wait for work outside its own packet? As C3, but the flags are set by a packet that begins with the word
 * under test, on another queue or as the next packet of the same one, which is not told to wait. A flag seen set proves that both ran
 * at once, so here "fails" says that the word does not reach that far, and "passes" that something held the later packet back. ---- */
static void
c9(void)
{
   enum { REGIONS = 4, STRIDE = 32, MOST = 32768 }; two_queues(); struct raw_mem flags = raw_alloc(&r, (uint64_t)REGIONS * MOST * STRIDE * 4, RAW_DATA); const uint32_t cores = r.info.num_cores_total;
   const struct { const char *name; enum role role; bool other; uint32_t word; } v[] = {{"another queue, none", ORDER_CONTROL, true, 0}, {"another queue, weak", VARIANT, true, bw.weak}, {"another queue, strong", VARIANT, true, bw.strong}, {"another queue, memory", VARIANT, true, bw.strong_memory}, {"next packet, none", VARIANT, false, 0}, {"next packet, weak", VARIANT, false, bw.weak}};
   for (int pass = 0; pass < 4; pass++) for (uint32_t per = 64; per <= 1024; per *= 4) {
      const uint32_t th = cores * per < MOST ? cores * per : MOST, spin = spins(th, 1500); struct count c[N(v)]; for (uint32_t i = 0; i < N(v); i++) c[i] = (struct count){.name = v[i].name, .role = v[i].role};
      const double stop = raw_now() + 1.2;
      while (c[0].rounds < ROUNDS && raw_now() < stop) for (uint32_t i = 0; i < N(v); i++) {
         const uint32_t region = turn % REGIONS, value = 1 + turn / REGIONS % VALUES; const uint64_t at = flags.va + (uint64_t)region * MOST * STRIDE * 4; turn++; struct raw_queue *to = v[i].other ? second : first;
         begin(); LAUNCH(GET, th, 0, at, out.va, spin, STRIDE | 0xffffffffull << 32); word(bw.strong_memory); end(first, false, 0); if (v[i].other) check(raw_kick(first));
         begin(); word(v[i].word); put(PUT, at, th, value, 1, STRIDE); word(bw.strong_memory); end(to, false, 0); check(raw_kick(to));
         if (v[i].other) check(raw_wait(second, 10));
         done(first); const uint32_t *o = out.cpu; uint32_t saw = 0; for (uint32_t t = 0; t < th; t++) saw += o[t] == value;
         tried(&c[i]); c[i].bad += saw != 0; c[i].words += saw;
      }
      SETUP(setup, "\"mapping\":\"uncached\",\"store\":\"plain\",\"threads\":%u,\"spin_ops\":%u", th, spin * 16); report("C9", setup, (uint64_t)th * STRIDE * 4, c, N(v), ORDER_CONTROL);
      if (cores * per >= MOST) break;
   }
}

/* ---- BARRIERONLY: a packet with a word and no launch, then a normal one. Says what it is about to do, because a hang ends the program. ---- */
static void
barrier_only(void)
{
   const struct { const char *name; uint32_t word; } v[] = {{"weak alone", bw.weak}, {"strong alone", bw.strong}, {"memory alone", bw.strong_memory}}; enum { TIMES = 32, WORDS = 4096 };
   for (uint32_t i = 0; i < N(v); i++) {
      uint32_t finished = 0; const char *text[] = {"about to run", "finished"};
      for (int after = 0; after < 2; after++) {
         if (after) for (; finished < TIMES; finished++) {
            const uint32_t value = next_value(); begin(); word(v[i].word); end(&q, false, 0); begin(); put(PUT, out.va, WORDS, value, 1, 1); word(bw.strong_memory); end(&q, true, 0); go();
            for (uint32_t j = 0; j < WORDS; j++) if ((((uint32_t *)out.cpu)[j] ^ j) != value) DIE("the packet behind it did not run");
         }
         printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"barrier only\",\"case\":\"%s\",\"packets\":%u,\"result\":\"%s\"}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, v[i].name, finished, text[after]); fflush(stdout);
      }
   }
}

/* ---- CPUs that write and read more memory than their caches hold, all but one of them; that one is for the test. ---- */
static volatile bool load_stop;
static void *
load_thread(void *mine)
{
   const size_t n = ((size_t)load_mb << 20) / 8; volatile uint64_t *const a = mine;
   for (uint64_t v = 1; !load_stop; v++) { for (size_t i = 0; i < n && !load_stop; i++) a[i] = v ^ i; uint64_t sum = 0; for (size_t i = 0; i < n && !load_stop; i++) sum += a[i]; if (sum == 1) fputc('.', stderr); }
   free((void *)a); return NULL;
}
static void
load(bool on)
{
   enum { CPUS = 256 }; static pthread_t t[CPUS]; const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
   if (!on) { load_stop = true; while (cpu_threads) pthread_join(t[--cpu_threads], NULL); return; }
   const uint32_t want = cpus < 2 ? 1 : cpus > CPUS ? CPUS : cpus - 1; load_mb = LOAD_MB / want; if (load_mb > 64) load_mb = 64; /* not by what is free now: small buffers would stay in the caches, and gpu_collect.c has made sure of LOAD_MB */
   load_stop = false; while (cpu_threads < want) { void *mine = malloc((size_t)load_mb << 20); if (!mine || pthread_create(&t[cpu_threads], NULL, load_thread, mine)) DIE("no thread or no memory to keep the CPUs busy"); cpu_threads++; }
   usleep(50000);
}

/* ---- which tests may hang this GPU? What is known to finish or to hang is in ASSUMPTIONS.md; what nobody has tried counts as a risk. ---- */
static bool never_risky(void) { return false; }
static bool only_risky(void) { return r.info.sched_tier == DRM_AURORA_TIER_CLASSIC || r.info.gpu_generation > 18; } /* hung an M3 and an M4; the M1 and M2 have firmware of the same kind and never tried */

int
main(int argc, char **argv)
{
   struct utsname u; uname(&u); snprintf(kernel, sizeof(kernel), "%.*s", (int)strspn(u.release, "0123456789."), u.release); /* the rest may be a name somebody gave the build */
   raw_open(&r); raw_queue_open(&r, &q); bw = enc_barrier_words(&r); if (bw.weak == bw.strong) bw.weak = NO_SUCH_WORD;
   cs = raw_alloc(&r, 1 << 20, RAW_DATA); out = raw_alloc(&r, MAX_LEN, RAW_READBACK); trash = raw_alloc(&r, MAX_LEN, RAW_DATA);
   static const struct { const char *name; void (*run)(void); bool (*risky)(void); } tests[] = {{"C1", c1}, {"C1kit", c1_kit}, {"C1read", c1_read}, {"C2", c2}, {"C3", c3}, {"C3parts", c3parts}, {"C4", c4}, {"C5", c5}, {"C6", c6}, {"C7", c7}, {"C8", c8}, {"C9", c9},
      {"C2ends", c2_ends}, {"C4fresh", c4_fresh}, {"C4image", c4_image}, {"C5far", c5_far}, {"C6image", c6_image}, {"C4same", c4_same}, {"C4weak", c4_weak}, {"C4halves", c4_halves}, {"C1beside", c1_beside}, {"C1chain", c1_chain}, {"C4store", c4_store}, {"C7mark", c7_mark}, {"C7image", c7_image}, {"CPUwrites", cpu_writes}, {"atomics", atomics}, {"streamorder", stream_order}, {"C4step", c4_step}, {"C4bound", c4_bound}, {"C7weak", c7_weak}, {"wordcost", word_cost}, {"C7inside", c7_inside}, {"lastwait", last_wait}, {"C7last", last_word}, {"C7lastmark", last_word_mark}, {"BARRIERONLY", barrier_only, only_risky}};
   if (argc == 2 && !strcmp(argv[1], "list")) { for (uint32_t t = 0; t < N(tests); t++) printf("%s%s\n", tests[t].name, (tests[t].risky ? tests[t].risky : never_risky)() ? "  may hang this GPU" : ""); return 0; }
   bool allowed = false; for (int i = 1; i < argc; i++) allowed |= !strcmp(argv[i], "may-hang");
   for (int late = 0; late < 2; late++) for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "may-hang")) continue;
      const size_t len = strcspn(argv[i], ":+"); int at = 0; run_no = run_n = 1; /* NAME[:RUN/RUNS][+load] */
      if (argv[i][len] == ':' && (sscanf(argv[i] + len, ":%u/%u%n", &run_no, &run_n, &at) != 2 || !run_no || run_no > run_n || run_n > 100)) DIE("unknown test %s", argv[i]);
      const char *const how = argv[i] + len + at; const bool loaded = !strcmp(how, "+load"); if (*how && !loaded) DIE("unknown test %s", argv[i]); srand(run_no);
      uint32_t t = 0; while (t < N(tests) && (strncmp(argv[i], tests[t].name, len) || tests[t].name[len])) t++; if (t == N(tests)) DIE("unknown test %s", argv[i]);
      if ((tests[t].risky ? tests[t].risky : never_risky)() != late) continue;
      if (late && !allowed) raw_refuse(&r, "a test that may hang it, without the word may-hang,");
      const double start = raw_now(); if (loaded) load(true); tests[t].run(); if (loaded) load(false); fprintf(stderr, "%s took %.1f s\n", argv[i], raw_now() - start);
   }
   return 0;
}
